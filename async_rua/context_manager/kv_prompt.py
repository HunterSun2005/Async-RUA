"""Three-Section KV-Cache-Friendly Prompt Context Manager for Async-RUA v1.2.

Prompt layout optimized for vLLM/SGLang Automatic Prefix Caching (APC) and valid
Qwen3/Qwen3.5/Qwen3.8 & OpenAI Jinja chat templates (NEVER emitting illegal
`system -> assistant -> user` role transitions):
- Section 1 (Immutable Static Prefix): Single `system` message containing the
  system prompt, primitive schema (`primitives_doc`), and immutable task goal
  (`task_instruction`). Bit-for-bit identical across all turns and flushes.
- Section 2 (Append-Only Compressed RCR History): Strictly append-only concise
  single-line RCR entries for settled commands, folded summaries of older visual
  turns (`[folded_frame ...]`), and explicit `ABORTED_BY_FLUSH(...)` entries.
  Never mutates earlier lines in place, never deletes from the front, and never
  stores raw JPEG payloads.
- Section 3 (Dynamic Latest Tail): Latest time-aligned `WorldSnapshot` ONLY
  (resolution/byte-budgeted camera frames, persistent 3D `scene_objects` table,
  proprioception, ghost-filtered `in_flight_cmd`, `epoch_id`, and `trigger_reason`).

Supported valid message layouts (`message_layout`):
- `"system_user"` (default): `[system, user]` where the `user` turn places the
  append-only Section 2 RCR log first followed by Section 3 latest snapshot &
  images so Section 1 + all prior Section 2 bytes stay 100% prefix-cacheable.
- `"multi_turn_tool"`: `[system, user(anchor), assistant(tool_call), tool, ..., user(snapshot)]`
  with strictly valid alternating OpenAI/Qwen tool-calling roles and append-only
  history turns.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import threading
from dataclasses import dataclass
from typing import Any, Literal, Optional, Union

import cv2
import numpy as np

from async_rua.contracts.types import (
    ActionCommand,
    CommandResult,
    FlushEvent,
    InFlightStatus,
    SceneObject,
    TriggerReason,
    WorldSnapshot,
)

MessageLayout = Literal["system_user", "multi_turn_tool"]

_FALLBACK_MOCK_VISUAL_TOKENS: int = 128
_QWEN_VL_PATCH_STRIDE_PX: float = 28.0
_BYTES_PER_TOKEN_ESTIMATE: int = 4
_MULTI_TURN_ANCHOR_TEXT: str = (
    "[EPISODE_START] Execute the task step-by-step using the declared control primitives."
)

DEFAULT_SYSTEM_PREAMBLE = """You are the Async-RUA real-time robotic manipulation policy.
Coordinate frame: right-handed world/base frame in metres (x, y, z) and unit quaternions (qx, qy, qz, qw); 6D wrench in [fx, fy, fz, tx, ty, tz] (N, N*m).

Rules:
1. Output concise JSON for the next single primitive action:
   {"name": "<primitive>", "args": {...}, "tier": "<T0_READONLY|T1_BLENDABLE|T2_BARRIER>", "blend_radius_m": 0.025, "stop_on_force_n": 8.0}
2. Respect safety tiers:
   - T0_READONLY: keep_going, wait, done (non-actuating)
   - T1_BLENDABLE: move_to, approach_object, lift, transport_to (smooth corner blending)
   - T2_BARRIER: grasp, release, place_on, compliant_insert (requires full velocity settle <= 0.03 m/s before execution)
3. Never blindly move toward an occluded object; emit wait if the required target is occluded.
4. When ABORTED_BY_FLUSH(...) appears in history, treat the aborted command as cancelled and replan strictly from the latest actual_eef_pose and latest perceived scene_objects.
5. During heartbeat triggers, if the current in_flight_cmd is progressing cleanly toward an unchanged target, emit {"name": "keep_going", "args": {}, "tier": "T0_READONLY"}."""

DEFAULT_PRIMITIVES_DOC = """Primitives:
- move_to(target_xyz=[x,y,z], yaw_rad=float?, speed_mps=float?) [T1_BLENDABLE]: Move EEF smoothly to target world position with optional corner blend_radius_m.
- approach_object(target_xyz=[x,y,z], z_offset_m=float?, object_label=str?, yaw_rad=float?, speed_mps=float?) [T1_BLENDABLE]: Move smoothly to a pre-grasp/approach waypoint above or near an object.
- lift(delta_z=float?, target_z=float?, speed_mps=float?) [T1_BLENDABLE]: Lift EEF vertically to clear table or obstacles.
- transport_to(target_xyz=[x,y,z], clearance_z=float?, yaw_rad=float?, speed_mps=float?) [T1_BLENDABLE]: Transport EEF (and held object) smoothly to destination with optional obstacle clearance_z.
- grasp(target_xyz=[x,y,z]?, width_m=float?, object_label=str?, speed_mps=float?) [T2_BARRIER]: Execution-barrier grasp: descend gently if target_xyz given and close fingers.
- release(width_m=float?) [T2_BARRIER]: Execution-barrier release: open fingers and let held object settle.
- place_on(target_xyz=[x,y,z], z_offset_m=float?, release=bool?, width_m=float?, speed_mps=float?) [T2_BARRIER]: Execution-barrier placement onto a zone or block.
- compliant_insert(target_xyz=[x,y,z]?, delta_z=float?, speed_mps=float?) [T2_BARRIER]: Slow contact-guarded insertion stopping gently on force contact.
- keep_going(note=str?) [T0_READONLY]: Continue current in-flight motion without modification.
- wait(duration_s=float?) [T0_READONLY]: Hold pose steady briefly (e.g. while target is occluded).
- done(summary=str?) [T0_READONLY]: Signal that the task goal is achieved."""


@dataclass(slots=True)
class _RCREntry:
    cmd_id: Optional[str]
    line: str
    settled: bool = True
    tool_name: str = "rcr_event"
    tool_args_json: str = "{}"


@dataclass(slots=True)
class _VisualTurn:
    turn: int
    epoch_id: int
    cams: list[str]
    obj_count: int


def _compact_value(val: Any) -> str:
    if isinstance(val, float):
        return f"{val:.4f}"
    if isinstance(val, (list, tuple)):
        return "[" + ",".join(_compact_value(v) for v in val) + "]"
    if isinstance(val, dict):
        items = ",".join(f"{k}={_compact_value(v)}" for k, v in sorted(val.items()))
        return "{" + items + "}"
    return str(val)


def _compact_args(args: dict[str, Any]) -> str:
    if not args:
        return ""
    return ", ".join(f"{k}={_compact_value(v)}" for k, v in sorted(args.items()))


def _format_vec(vec: Optional[list[float]], precision: int = 4) -> str:
    if vec is None:
        return "none"
    fmt = f"{{:.{precision}f}}"
    return "[" + ",".join(fmt.format(float(v)) for v in vec) + "]"


def _decode_image_bytes(raw_bytes: bytes) -> Optional[np.ndarray]:
    if not raw_bytes:
        return None
    try:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        if arr.size == 0:
            return None
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            return None
        return img
    except Exception:
        return None


def apply_image_budget(
    raw_bytes: bytes,
    *,
    max_image_dim: Optional[int] = None,
    max_image_bytes: Optional[int] = None,
    jpeg_quality: int = 85,
) -> bytes:
    """Downscale/recompress a camera JPEG to fit within `max_image_dim` and `max_image_bytes`.

    Gracefully returns `raw_bytes` unchanged if decoding fails (e.g. mock test bytes)
    or if the image already satisfies both dimension and byte budgets.
    """
    if not raw_bytes or (max_image_dim is None and max_image_bytes is None):
        return raw_bytes

    img = _decode_image_bytes(raw_bytes)
    if img is None:
        # Gracefully skip invalid / synthetic mock JPEG bytes.
        return raw_bytes

    h, w = img.shape[:2]
    resized = False
    if max_image_dim is not None and max_image_dim > 0 and max(h, w) > max_image_dim:
        scale = float(max_image_dim) / float(max(h, w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        resized = True

    if not resized and (max_image_bytes is None or max_image_bytes <= 0 or len(raw_bytes) <= max_image_bytes):
        return raw_bytes

    base_q = max(25, min(95, int(jpeg_quality)))
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), base_q])
    if not ok:
        return raw_bytes
    out_bytes = enc.tobytes()

    if max_image_bytes is None or max_image_bytes <= 0 or len(out_bytes) <= max_image_bytes:
        return out_bytes

    # Step 1: reduce JPEG quality before shrinking resolution further.
    for q in (70, 55, 40, 28):
        if q >= base_q:
            continue
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            out_bytes = enc.tobytes()
            if len(out_bytes) <= max_image_bytes:
                return out_bytes

    # Step 2: iteratively downscale if quality reduction alone wasn't enough.
    cur_img = img
    for _ in range(6):
        ch, cw = cur_img.shape[:2]
        if max(ch, cw) <= 32:
            break
        cur_img = cv2.resize(
            cur_img,
            (max(16, int(round(cw * 0.75))), max(16, int(round(ch * 0.75)))),
            interpolation=cv2.INTER_AREA,
        )
        ok, enc = cv2.imencode(".jpg", cur_img, [int(cv2.IMWRITE_JPEG_QUALITY), 40])
        if ok:
            out_bytes = enc.tobytes()
            if len(out_bytes) <= max_image_bytes:
                return out_bytes

    return out_bytes


def estimate_image_visual_tokens(image_bytes_or_url: Union[bytes, str]) -> int:
    """Estimate Qwen3.5/3.8-VL patch-merged visual tokens: `ceil(W/28) * ceil(H/28)`.

    Falls back to `_FALLBACK_MOCK_VISUAL_TOKENS` (128) for tiny/non-decodable mock
    test bytes so unit tests remain realistic while real camera frames report exact
    resolution-dependent visual token costs.
    """
    raw_bytes: bytes
    if isinstance(image_bytes_or_url, bytes):
        raw_bytes = image_bytes_or_url
    elif isinstance(image_bytes_or_url, str):
        if image_bytes_or_url.startswith("data:") and "," in image_bytes_or_url:
            b64_part = image_bytes_or_url.split(",", 1)[1]
            try:
                raw_bytes = base64.b64decode(b64_part, validate=False)
            except Exception:
                return _FALLBACK_MOCK_VISUAL_TOKENS
        else:
            return _FALLBACK_MOCK_VISUAL_TOKENS
    else:
        return _FALLBACK_MOCK_VISUAL_TOKENS

    img = _decode_image_bytes(raw_bytes)
    if img is None:
        return _FALLBACK_MOCK_VISUAL_TOKENS
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        return _FALLBACK_MOCK_VISUAL_TOKENS
    return max(1, int(math.ceil(w / _QWEN_VL_PATCH_STRIDE_PX) * math.ceil(h / _QWEN_VL_PATCH_STRIDE_PX)))


def _serialize_messages_for_prefix(messages: list[dict[str, Any]]) -> bytes:
    """Canonical byte representation for KV prefix cache reuse estimation.

    Text segments and tool calls are compared byte-for-byte. Image data URIs are
    canonicalized into content-addressed tags weighted by exact Qwen3.5/3.8-VL
    patch-merged visual tokens (`ceil(W/28) * ceil(H/28) * 4` bytes, fallback
    128 tokens = 512 bytes for mock non-JPEG test payloads).
    """
    parts: list[bytes] = []
    for msg in messages:
        role = str(msg.get("role", ""))
        parts.append(f"<|{role}|>\n".encode("utf-8"))
        if msg.get("tool_call_id"):
            parts.append(f"tool_call_id={msg['tool_call_id']}\n".encode("utf-8"))
        content = msg.get("content", "")
        if isinstance(content, str):
            parts.append(content.encode("utf-8"))
        elif isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    parts.append(str(block).encode("utf-8"))
                    continue
                btype = block.get("type", "")
                if btype == "text":
                    parts.append(str(block.get("text", "")).encode("utf-8"))
                elif btype == "image_url":
                    img_obj = block.get("image_url") or {}
                    url = str(img_obj.get("url", "")) if isinstance(img_obj, dict) else str(img_obj)
                    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
                    vis_tokens = estimate_image_visual_tokens(url)
                    tag = f"<IMG:{digest}:tok={vis_tokens}:len={len(url)}>"
                    weight_bytes = max(len(tag), vis_tokens * _BYTES_PER_TOKEN_ESTIMATE)
                    padded = tag.ljust(weight_bytes, "_")[:weight_bytes]
                    parts.append(padded.encode("utf-8"))
                else:
                    parts.append(json.dumps(block, sort_keys=True, ensure_ascii=False).encode("utf-8"))
                parts.append(b"\n")
        else:
            parts.append(str(content).encode("utf-8"))
        if msg.get("tool_calls"):
            parts.append(b"\n<|tool_calls|>")
            parts.append(
                json.dumps(msg["tool_calls"], sort_keys=True, ensure_ascii=False).encode("utf-8")
            )
        parts.append(b"\n<|end|>\n")
    return b"".join(parts)


def _longest_common_prefix_len(a: bytes, b: bytes) -> int:
    limit = min(len(a), len(b))
    step = 256
    i = 0
    while i + step <= limit and a[i : i + step] == b[i : i + step]:
        i += step
    while i < limit and a[i] == b[i]:
        i += 1
    return i


class ThreeSectionContextManager:
    """Three-Segment KV-Cache-Friendly Prompt Manager conforming to `ContextManager`.

    Thread-safe: `record_flush()` may be invoked from a 200-500 Hz HAL or
    perception thread concurrently with `build_messages()` on the asyncio loop.
    """

    def __init__(
        self,
        *,
        max_image_turns: int = 2,
        include_images: bool = True,
        max_rcr_lines: int = 256,
        system_preamble: Optional[str] = None,
        message_layout: MessageLayout = "system_user",
        max_image_dim: Optional[int] = 640,
        max_image_bytes: Optional[int] = 150_000,
        jpeg_quality: int = 85,
    ) -> None:
        if max_image_turns < 1:
            raise ValueError("max_image_turns must be >= 1")
        if message_layout not in ("system_user", "multi_turn_tool"):
            raise ValueError(
                f"message_layout must be 'system_user' or 'multi_turn_tool', got {message_layout!r}"
            )
        self.max_image_turns = int(max_image_turns)
        self.include_images = bool(include_images)
        self.max_rcr_lines = int(max_rcr_lines)
        self.message_layout: MessageLayout = message_layout
        self.max_image_dim: Optional[int] = int(max_image_dim) if max_image_dim is not None else None
        self.max_image_bytes: Optional[int] = (
            int(max_image_bytes) if max_image_bytes is not None else None
        )
        self.jpeg_quality: int = int(jpeg_quality)
        self._system_preamble = system_preamble or DEFAULT_SYSTEM_PREAMBLE

        self._lock = threading.RLock()
        self._task_instruction: str = ""
        self._primitives_doc: str = ""
        self._static_system_prompt: str = ""
        self._static_prefix_hash: str = ""

        self._rcr_entries: list[_RCREntry] = []
        self._rcr_fold_count: int = 0
        self._rcr_folded_entries_total: int = 0
        self._rcr_folded_cmds_total: int = 0
        self._rcr_folded_flushes_total: int = 0
        self._pending_cmds: dict[str, ActionCommand] = {}
        self._aborted_cmd_ids: set[str] = set()
        self._unfolded_visual_turns: list[_VisualTurn] = []
        self._turn_count: int = 0
        self._min_valid_epoch: int = 0
        self._last_flush_event: Optional[FlushEvent] = None

        self._prev_turn_bytes: Optional[bytes] = None
        self._last_built_bytes: Optional[bytes] = None
        self._hit_rate_history: list[float] = []

        # Real vLLM usage tracking (populated via `record_vllm_usage`).
        self._real_prompt_tokens_total: int = 0
        self._real_cached_tokens_total: int = 0
        self._real_usage_history: list[tuple[int, int, float]] = []

    def reset(self, task_instruction: str, primitives_doc: str) -> None:
        """Initialize Section 1 immutable static prefix for a new episode."""
        with self._lock:
            self._task_instruction = str(task_instruction).strip()
            self._primitives_doc = str(primitives_doc or DEFAULT_PRIMITIVES_DOC).strip()
            self._static_system_prompt = (
                f"{self._system_preamble.strip()}\n\n"
                f"=== PRIMITIVE SCHEMA ===\n{self._primitives_doc}\n\n"
                f"=== IMMUTABLE TASK GOAL ===\n{self._task_instruction}"
            )
            self._static_prefix_hash = hashlib.sha256(
                self._static_system_prompt.encode("utf-8")
            ).hexdigest()

            self._rcr_entries.clear()
            self._rcr_fold_count = 0
            self._rcr_folded_entries_total = 0
            self._rcr_folded_cmds_total = 0
            self._rcr_folded_flushes_total = 0
            self._pending_cmds.clear()
            self._aborted_cmd_ids.clear()
            self._unfolded_visual_turns.clear()
            self._turn_count = 0
            self._min_valid_epoch = 0
            self._last_flush_event = None
            self._prev_turn_bytes = None
            self._last_built_bytes = None
            self._hit_rate_history.clear()
            self._real_prompt_tokens_total = 0
            self._real_cached_tokens_total = 0
            self._real_usage_history.clear()

    def get_static_prefix_hash(self) -> str:
        """Return deterministic SHA-256 hash of Section 1 static prefix."""
        with self._lock:
            return self._static_prefix_hash

    @property
    def task_instruction(self) -> str:
        with self._lock:
            return self._task_instruction

    @property
    def rcr_fold_count(self) -> int:
        """Number of milestone fold compactions performed to keep RCR bounded."""
        with self._lock:
            return self._rcr_fold_count

    def record_command_dispatched(self, cmd: ActionCommand) -> None:
        """Track a newly dispatched command pending settlement or flush."""
        with self._lock:
            if cmd.cmd_id in self._aborted_cmd_ids:
                return
            self._pending_cmds[cmd.cmd_id] = cmd

    def record_command_settled(self, result: CommandResult, summary: str = "") -> None:
        """Move a completed command into Section 2 append-only compressed RCR history."""
        with self._lock:
            if result.cmd_id in self._aborted_cmd_ids:
                # Never overwrite or duplicate an already-flushed command.
                self._pending_cmds.pop(result.cmd_id, None)
                return

            cmd = self._pending_cmds.pop(result.cmd_id, None)
            name = cmd.name if cmd is not None else "cmd"
            args_dict = dict(cmd.args) if cmd is not None else {}
            args_str = _compact_args(args_dict)
            epoch = cmd.epoch_id if cmd is not None else result.epoch_id
            dur_ms = max(0.0, float(result.duration_ms))

            line = f"[e{epoch}] {result.cmd_id} {name}({args_str}) -> {result.status} ({dur_ms:.0f}ms)"
            extra = summary.strip() or result.message.strip()
            if extra and extra != "ok":
                line = f"{line} | {extra}"

            self._append_rcr(
                _RCREntry(
                    cmd_id=result.cmd_id,
                    line=line,
                    settled=True,
                    tool_name=name,
                    tool_args_json=json.dumps(args_dict, sort_keys=True, ensure_ascii=False),
                ),
                force=True,
            )

    def record_flush(self, event: FlushEvent) -> None:
        """Append explicit `ABORTED_BY_FLUSH(...)` entries without mutating prior Section 2 lines.

        Strictly append-only so Section 1 + all prior Section 2 bytes remain 100%
        KV prefix-cacheable while clearing all pending ghosts.
        """
        with self._lock:
            self._last_flush_event = event
            self._min_valid_epoch = max(self._min_valid_epoch, int(event.new_epoch))

            # Preserve dispatch order for all pending commands, then any extra aborted_cmd_ids.
            target_ids: list[str] = list(self._pending_cmds.keys())
            for cid in event.aborted_cmd_ids:
                if cid and cid not in target_ids:
                    target_ids.append(cid)

            pose_str = _format_vec(event.actual_eef_pose, precision=4)
            wrench_str = _format_vec(event.contact_wrench_6d, precision=2)

            if not target_ids:
                line = (
                    f"ABORTED_BY_FLUSH(cmd_id=none, name=none, level={event.level}, "
                    f"reason={event.reason}, actual_pose={pose_str}, wrench={wrench_str})"
                )
                self._append_rcr(
                    _RCREntry(
                        cmd_id=None,
                        line=line,
                        settled=True,
                        tool_name="flush_event",
                        tool_args_json=json.dumps(
                            {"cmd_id": "none", "level": event.level, "reason": event.reason},
                            sort_keys=True,
                            ensure_ascii=False,
                        ),
                    ),
                    force=True,
                )
            else:
                for cid in target_ids:
                    cmd = self._pending_cmds.pop(cid, None)
                    self._aborted_cmd_ids.add(cid)
                    name = cmd.name if cmd is not None else self._find_cmd_name(cid)
                    line = (
                        f"ABORTED_BY_FLUSH(cmd_id={cid}, name={name}, level={event.level}, "
                        f"reason={event.reason}, actual_pose={pose_str}, wrench={wrench_str})"
                    )
                    # Strictly APPEND at tail — NEVER mutate or delete earlier entries!
                    self._append_rcr(
                        _RCREntry(
                            cmd_id=cid,
                            line=line,
                            settled=True,
                            tool_name="flush_event",
                            tool_args_json=json.dumps(
                                {
                                    "cmd_id": cid,
                                    "name": name,
                                    "level": event.level,
                                    "reason": event.reason,
                                },
                                sort_keys=True,
                                ensure_ascii=False,
                            ),
                        ),
                        force=True,
                    )

            # Guarantee zero pending ghosts remain.
            self._pending_cmds.clear()

    def has_pending_ghosts(self) -> bool:
        """Return True if any unsettled/pending command remains in tracked state or RCR."""
        with self._lock:
            if self._pending_cmds:
                return True
            for entry in self._rcr_entries:
                if not entry.settled:
                    return True
            return False

    def get_rcr_lines(self) -> list[str]:
        """Return all Section 2 compressed RCR history lines."""
        with self._lock:
            return [entry.line for entry in self._rcr_entries]

    def record_vllm_usage(self, prompt_tokens: int, cached_tokens: int) -> None:
        """Record actual vLLM `usage.prompt_tokens` and `prompt_tokens_details.cached_tokens`."""
        with self._lock:
            pt = int(prompt_tokens)
            if pt <= 0:
                return
            ct = max(0, min(int(cached_tokens), pt))
            self._real_prompt_tokens_total += pt
            self._real_cached_tokens_total += ct
            self._real_usage_history.append((pt, ct, ct / float(pt)))

    def get_real_prefix_cache_hit_rate(self) -> Optional[float]:
        """Return actual `cached_tokens / prompt_tokens` from recorded vLLM usage, or `None`."""
        with self._lock:
            if self._real_prompt_tokens_total <= 0:
                return None
            return round(self._real_cached_tokens_total / float(self._real_prompt_tokens_total), 4)

    def get_last_real_prefix_cache_hit_rate(self) -> Optional[float]:
        """Return the most recent turn's real vLLM `cached_tokens / prompt_tokens`, or `None`."""
        with self._lock:
            if not self._real_usage_history:
                return None
            return round(self._real_usage_history[-1][2], 4)

    def build_messages(
        self,
        snapshot: WorldSnapshot,
        trigger_reason: TriggerReason = "lookahead",
    ) -> list[dict[str, Any]]:
        """Build OpenAI/Qwen-compliant KV-cache-friendly chat messages for incremental prefill."""
        with self._lock:
            self._turn_count += 1

            # Track visual turn history and fold aged-out turns into AT MOST 1 compact RCR line
            # only once visual turns exceed `max_image_turns`.
            if snapshot.rgb_frames:
                self._unfolded_visual_turns.append(
                    _VisualTurn(
                        turn=self._turn_count,
                        epoch_id=int(snapshot.epoch_id),
                        cams=sorted(snapshot.rgb_frames.keys()),
                        obj_count=len(snapshot.scene_objects),
                    )
                )
                while len(self._unfolded_visual_turns) > self.max_image_turns:
                    oldest = self._unfolded_visual_turns.pop(0)
                    compact_line = " ".join(
                        f"[folded_frame turn={oldest.turn} cam={cam} objs={oldest.obj_count}]"
                        for cam in oldest.cams
                    )
                    self._append_rcr(
                        _RCREntry(
                            cmd_id=None,
                            line=compact_line,
                            settled=True,
                            tool_name="fold_frame",
                            tool_args_json=json.dumps(
                                {"turn": oldest.turn, "cams": oldest.cams},
                                sort_keys=True,
                                ensure_ascii=False,
                            ),
                        ),
                        force=False,
                    )

            # Section 1: 100% Immutable Static Prefix.
            sec1_msg: dict[str, Any] = {
                "role": "system",
                "content": self._static_system_prompt,
            }

            # Section 2: Strictly append-only text RCR history (ZERO raw JPEGs).
            if self._rcr_entries:
                rcr_content = "[RCR_HISTORY]\n" + "\n".join(e.line for e in self._rcr_entries)
            else:
                rcr_content = "[RCR_HISTORY]"

            # Section 3: Dynamic Latest Tail (single latest snapshot only, image-budgeted).
            sec3_text = self._format_dynamic_tail(snapshot, trigger_reason)
            image_blocks: list[dict[str, Any]] = []
            if self.include_images and snapshot.rgb_frames:
                for cam_name in sorted(snapshot.rgb_frames.keys()):
                    raw_jpeg = snapshot.rgb_frames[cam_name]
                    budgeted = apply_image_budget(
                        raw_jpeg,
                        max_image_dim=self.max_image_dim,
                        max_image_bytes=self.max_image_bytes,
                        jpeg_quality=self.jpeg_quality,
                    )
                    b64 = base64.b64encode(budgeted).decode("ascii")
                    image_blocks.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        }
                    )

            if self.message_layout == "system_user":
                if image_blocks:
                    user_content: Any = [
                        {"type": "text", "text": rcr_content},
                        {"type": "text", "text": sec3_text},
                        *image_blocks,
                    ]
                else:
                    user_content = f"{rcr_content}\n\n{sec3_text}"
                messages: list[dict[str, Any]] = [
                    sec1_msg,
                    {"role": "user", "content": user_content},
                ]
            else:
                # `"multi_turn_tool"`: strictly valid alternating OpenAI/Qwen roles:
                # [system, user(anchor), assistant(tool_call), tool, ..., user(snapshot)]
                # (or [system, user(snapshot)] on turn 1 when RCR is empty).
                messages = [sec1_msg]
                if self._rcr_entries:
                    messages.append({"role": "user", "content": _MULTI_TURN_ANCHOR_TEXT})
                    for idx, entry in enumerate(self._rcr_entries):
                        call_id = f"call_rcr_{idx}"
                        messages.append(
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": call_id,
                                        "type": "function",
                                        "function": {
                                            "name": entry.tool_name,
                                            "arguments": entry.tool_args_json,
                                        },
                                    }
                                ],
                            }
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call_id,
                                "content": entry.line,
                            }
                        )
                if image_blocks:
                    tail_content: Any = [{"type": "text", "text": sec3_text}, *image_blocks]
                else:
                    tail_content = sec3_text
                messages.append({"role": "user", "content": tail_content})

            # Update KV prefix tracking state cleanly.
            cur_bytes = _serialize_messages_for_prefix(messages)
            self._prev_turn_bytes = self._last_built_bytes
            self._last_built_bytes = cur_bytes
            if self._prev_turn_bytes is not None and len(cur_bytes) > 0:
                lcp = _longest_common_prefix_len(cur_bytes, self._prev_turn_bytes)
                self._hit_rate_history.append(lcp / len(cur_bytes))

            return messages

    def estimate_prefix_cache_hit_rate(
        self,
        messages: list[dict[str, Any]],
        *,
        update_baseline: bool = False,
    ) -> float:
        """Estimate KV Prefix Cache reuse by comparing message prefix bytes vs previous turn."""
        with self._lock:
            cur_bytes = _serialize_messages_for_prefix(messages)
            if not cur_bytes:
                return 0.0

            if self._last_built_bytes is None:
                self._last_built_bytes = cur_bytes
                return 0.0

            if cur_bytes == self._last_built_bytes:
                if self._prev_turn_bytes is None:
                    return 0.0
                lcp = _longest_common_prefix_len(cur_bytes, self._prev_turn_bytes)
                return round(lcp / len(cur_bytes), 4)

            lcp = _longest_common_prefix_len(cur_bytes, self._last_built_bytes)
            rate = round(lcp / len(cur_bytes), 4)
            if update_baseline:
                self._prev_turn_bytes = self._last_built_bytes
                self._last_built_bytes = cur_bytes
            return rate

    def get_mean_prefix_cache_hit_rate(self) -> float:
        """Return real vLLM prefix cache hit rate when recorded, else mean estimated hit rate."""
        with self._lock:
            if self._real_prompt_tokens_total > 0:
                return round(
                    self._real_cached_tokens_total / float(self._real_prompt_tokens_total), 4
                )
            if not self._hit_rate_history:
                return 0.0
            return round(sum(self._hit_rate_history) / len(self._hit_rate_history), 4)

    def _append_rcr(self, entry: _RCREntry, *, force: bool = True) -> None:
        """Append to RCR log while strictly respecting ``max_rcr_lines``.

        - Remains strictly append-only between fold boundaries (maximizing KV prefix reuse).
        - Non-forced entries (e.g. folded frame markers) are dropped once full without folding.
        - Forced entries (settled commands, flushes) trigger a milestone compaction when
          ``len(self._rcr_entries) >= self.max_rcr_lines``, folding the oldest half into a
          single compact ``[RCR_SUMMARY ...]`` header so context never overflows ``MAX_MODEL_LEN``.
        """
        if self.max_rcr_lines > 0 and len(self._rcr_entries) >= self.max_rcr_lines:
            if not force:
                return
            self._fold_oldest_half_for_append(entry)
            return
        self._rcr_entries.append(entry)

    def _fold_oldest_half_for_append(self, new_entry: _RCREntry) -> None:
        """Compact the oldest half of RCR entries into a single milestone header and append ``new_entry``."""
        self._rcr_fold_count += 1
        if self.max_rcr_lines <= 1:
            self._rcr_folded_entries_total += len(self._rcr_entries)
            self._rcr_entries = [new_entry]
            return

        n = len(self._rcr_entries)
        # Ensure `1 (summary) + (n - fold_n) + 1 (new_entry) <= max_rcr_lines`, folding at least half.
        fold_n = min(n, max(n // 2, n - self.max_rcr_lines + 2))
        folded = self._rcr_entries[:fold_n]
        kept = self._rcr_entries[fold_n:]

        for e in folded:
            if e.line.startswith("[RCR_SUMMARY "):
                continue
            self._rcr_folded_entries_total += 1
            if e.line.startswith("ABORTED_BY_FLUSH("):
                self._rcr_folded_flushes_total += 1
            elif e.cmd_id is not None:
                self._rcr_folded_cmds_total += 1

        summary_line = (
            f"[RCR_SUMMARY fold={self._rcr_fold_count} "
            f"folded_entries={self._rcr_folded_entries_total} "
            f"cmds={self._rcr_folded_cmds_total} "
            f"flushes={self._rcr_folded_flushes_total} "
            f"epoch={self._min_valid_epoch}]"
        )
        summary_entry = _RCREntry(
            cmd_id=None,
            line=summary_line,
            settled=True,
            tool_name="rcr_summary",
            tool_args_json=json.dumps(
                {
                    "fold": self._rcr_fold_count,
                    "folded_entries": self._rcr_folded_entries_total,
                    "cmds": self._rcr_folded_cmds_total,
                    "flushes": self._rcr_folded_flushes_total,
                },
                sort_keys=True,
                ensure_ascii=False,
            ),
        )
        self._rcr_entries = [summary_entry, *kept, new_entry]

    def _find_cmd_name(self, cmd_id: str) -> str:
        for entry in self._rcr_entries:
            if entry.cmd_id == cmd_id:
                tokens = entry.line.split()
                if len(tokens) >= 3:
                    return tokens[2].split("(")[0]
        return "unknown"

    def _filter_inflight(
        self, snapshot: WorldSnapshot
    ) -> Optional[InFlightStatus]:
        inflight = snapshot.in_flight_cmd
        if inflight is None:
            return None
        if inflight.cmd_id in self._aborted_cmd_ids:
            return None
        if inflight.epoch_id < self._min_valid_epoch:
            return None
        if inflight.epoch_id != snapshot.epoch_id:
            return None
        return inflight

    def _format_dynamic_tail(
        self,
        snapshot: WorldSnapshot,
        trigger_reason: TriggerReason,
    ) -> str:
        cams = sorted(snapshot.rgb_frames.keys()) if (self.include_images and snapshot.rgb_frames) else []
        lines: list[str] = [
            f"[DYNAMIC_STATE] turn={self._turn_count} epoch_id={snapshot.epoch_id} "
            f"trigger={trigger_reason} max_skew_ms={snapshot.max_skew_ms:.1f} "
            f"cameras={','.join(cams) if cams else 'none'}",
            (
                f"robot: eef_pose={_format_vec(snapshot.eef_pose, 4)} "
                f"eef_speed_mps={snapshot.eef_speed_mps:.4f} "
                f"gripper_width={snapshot.gripper_width:.4f} "
                f"wrench_6d={_format_vec(snapshot.wrench_6d, 2)} "
                f"is_holding_object={str(bool(snapshot.is_holding_object)).lower()}"
            ),
        ]

        inflight = self._filter_inflight(snapshot)
        if inflight is not None:
            lines.append(
                f"in_flight_cmd: cmd_id={inflight.cmd_id} name={inflight.name} "
                f"tier={inflight.tier} epoch_id={inflight.epoch_id} "
                f"remaining_time_ms={inflight.remaining_time_ms:.1f} "
                f"progress={inflight.progress:.2f} "
                f"planned_end_pose={_format_vec(inflight.planned_end_pose, 4)}"
            )
        else:
            lines.append("in_flight_cmd: none")

        lines.append("scene_objects (obj_id | label | pos_xyz | bbox_xyz | conf | age_ms | status):")
        if not snapshot.scene_objects:
            lines.append("  (none)")
        else:
            for obj in sorted(snapshot.scene_objects, key=lambda o: o.obj_id):
                lines.append(self._format_scene_object(obj))

        return "\n".join(lines)

    @staticmethod
    def _format_scene_object(obj: SceneObject) -> str:
        pos = _format_vec(list(obj.pos_xyz), 4)
        bbox = _format_vec(list(obj.bbox_xyz), 4)
        return (
            f"  {obj.obj_id} | {obj.label} | {pos} | {bbox} | "
            f"{obj.conf:.2f} | {int(obj.age_ms)}ms | {obj.status}"
        )
