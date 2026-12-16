"""Three-Section KV-Cache-Friendly Prompt Context Manager for Async-RUA v1.0.

Prompt layout optimized for vLLM/SGLang Automatic Prefix Caching (APC):
- Section 1 (Immutable Static Prefix): Single `system` message containing the
  system prompt, primitive schema (`primitives_doc`), and immutable task goal
  (`task_instruction`). Bit-for-bit identical across all turns and flushes.
- Section 2 (Settled Compressed RCR Middle): Strictly append-only `assistant`
  message containing concise single-line RCR (Compact History) entries for
  settled commands, folded summaries of older visual turns (`[folded_frame ...]`),
  and explicit `ABORTED_BY_FLUSH(...)` rewrites so zero ghost history remains.
  Never stores raw JPEG payloads.
- Section 3 (Dynamic Latest Tail): Single `user` message containing ONLY the
  latest time-aligned `WorldSnapshot` (latest camera frames, persistent 3D
  `scene_objects` table, proprioception, ghost-filtered `in_flight_cmd`,
  `epoch_id`, and `trigger_reason`).
"""

from __future__ import annotations

import base64
import hashlib
import json
import threading
from dataclasses import dataclass
from typing import Any, Optional

from async_rua.contracts.types import (
    ActionCommand,
    CommandResult,
    FlushEvent,
    InFlightStatus,
    SceneObject,
    TriggerReason,
    WorldSnapshot,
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


def _serialize_messages_for_prefix(messages: list[dict[str, Any]]) -> bytes:
    """Canonical byte representation for KV prefix cache reuse estimation.

    Text segments are compared byte-for-byte. Image data URIs are canonicalized
    into a deterministic fixed-size (256-byte, ~64 visual-token equivalent)
    content-addressed tag so that identical images match 100%, different images
    mismatch immediately at the image position, and raw JPEG byte sizes do not
    distort KV-token prefix hit ratios.
    """
    parts: list[bytes] = []
    for msg in messages:
        role = str(msg.get("role", ""))
        parts.append(f"<|{role}|>\n".encode("utf-8"))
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
                    tag = f"<IMG:{digest}:len={len(url)}>"
                    # Pad to 256 bytes (~64 visual tokens at 4 bytes/token) for realistic KV weighting.
                    padded = tag.ljust(256, "_")[:256]
                    parts.append(padded.encode("utf-8"))
                else:
                    parts.append(json.dumps(block, sort_keys=True, ensure_ascii=False).encode("utf-8"))
                parts.append(b"\n")
        else:
            parts.append(str(content).encode("utf-8"))
        parts.append(b"\n<|end|>\n")
    return b"".join(parts)


def _longest_common_prefix_len(a: bytes, b: bytes) -> int:
    limit = min(len(a), len(b))
    # Chunked scan keeps this fast even for multi-KB prompts.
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
    ) -> None:
        if max_image_turns < 1:
            raise ValueError("max_image_turns must be >= 1")
        self.max_image_turns = int(max_image_turns)
        self.include_images = bool(include_images)
        self.max_rcr_lines = int(max_rcr_lines)
        self._system_preamble = system_preamble or DEFAULT_SYSTEM_PREAMBLE

        self._lock = threading.RLock()
        self._task_instruction: str = ""
        self._primitives_doc: str = ""
        self._static_system_prompt: str = ""
        self._static_prefix_hash: str = ""

        self._rcr_entries: list[_RCREntry] = []
        self._pending_cmds: dict[str, ActionCommand] = {}
        self._aborted_cmd_ids: set[str] = set()
        self._unfolded_visual_turns: list[_VisualTurn] = []
        self._turn_count: int = 0
        self._min_valid_epoch: int = 0
        self._last_flush_event: Optional[FlushEvent] = None

        self._prev_turn_bytes: Optional[bytes] = None
        self._last_built_bytes: Optional[bytes] = None
        self._hit_rate_history: list[float] = []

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
            self._pending_cmds.clear()
            self._aborted_cmd_ids.clear()
            self._unfolded_visual_turns.clear()
            self._turn_count = 0
            self._min_valid_epoch = 0
            self._last_flush_event = None
            self._prev_turn_bytes = None
            self._last_built_bytes = None
            self._hit_rate_history.clear()

    def get_static_prefix_hash(self) -> str:
        """Return deterministic SHA-256 hash of Section 1 static prefix."""
        with self._lock:
            return self._static_prefix_hash

    @property
    def task_instruction(self) -> str:
        with self._lock:
            return self._task_instruction

    def record_command_dispatched(self, cmd: ActionCommand) -> None:
        """Track a newly dispatched command pending settlement or flush."""
        with self._lock:
            if cmd.cmd_id in self._aborted_cmd_ids:
                return
            self._pending_cmds[cmd.cmd_id] = cmd

    def record_command_settled(self, result: CommandResult, summary: str = "") -> None:
        """Move a completed command into Section 2 compressed RCR history."""
        with self._lock:
            if result.cmd_id in self._aborted_cmd_ids:
                # Never overwrite or duplicate an already-flushed command.
                self._pending_cmds.pop(result.cmd_id, None)
                return

            cmd = self._pending_cmds.pop(result.cmd_id, None)
            name = cmd.name if cmd is not None else "cmd"
            args_str = _compact_args(cmd.args) if cmd is not None else ""
            epoch = cmd.epoch_id if cmd is not None else result.epoch_id
            dur_ms = max(0.0, float(result.duration_ms))

            line = f"[e{epoch}] {result.cmd_id} {name}({args_str}) -> {result.status} ({dur_ms:.0f}ms)"
            extra = summary.strip() or result.message.strip()
            if extra and extra != "ok":
                line = f"{line} | {extra}"

            self._append_rcr(_RCREntry(cmd_id=result.cmd_id, line=line, settled=True))

    def record_flush(self, event: FlushEvent) -> None:
        """Rewrite all pending/aborted actions as ABORTED_BY_FLUSH(...) with zero ghosts."""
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
                self._append_rcr(_RCREntry(cmd_id=None, line=line, settled=True))
            else:
                for cid in target_ids:
                    cmd = self._pending_cmds.pop(cid, None)
                    self._aborted_cmd_ids.add(cid)
                    name = cmd.name if cmd is not None else self._find_cmd_name(cid)
                    line = (
                        f"ABORTED_BY_FLUSH(cmd_id={cid}, name={name}, level={event.level}, "
                        f"reason={event.reason}, actual_pose={pose_str}, wrench={wrench_str})"
                    )
                    # Overwrite in place if this cmd_id already had an entry; otherwise append.
                    replaced = False
                    for idx, entry in enumerate(self._rcr_entries):
                        if entry.cmd_id == cid:
                            self._rcr_entries[idx] = _RCREntry(cmd_id=cid, line=line, settled=True)
                            replaced = True
                            break
                    if not replaced:
                        self._append_rcr(_RCREntry(cmd_id=cid, line=line, settled=True))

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

    def build_messages(
        self,
        snapshot: WorldSnapshot,
        trigger_reason: TriggerReason = "lookahead",
    ) -> list[dict[str, Any]]:
        """Build OpenAI-compatible 3-section chat messages for incremental prefill."""
        with self._lock:
            self._turn_count += 1

            # Track visual turn history and fold turns older than `max_image_turns` into RCR text.
            if snapshot.rgb_frames:
                self._unfolded_visual_turns.append(
                    _VisualTurn(
                        turn=self._turn_count,
                        epoch_id=int(snapshot.epoch_id),
                        cams=sorted(snapshot.rgb_frames.keys()),
                        obj_count=len(snapshot.scene_objects),
                    )
                )
                while (
                    self._unfolded_visual_turns
                    and (self._turn_count - self._unfolded_visual_turns[0].turn) >= self.max_image_turns
                ):
                    oldest = self._unfolded_visual_turns.pop(0)
                    for cam in oldest.cams:
                        self._append_rcr(
                            _RCREntry(
                                cmd_id=None,
                                line=(
                                    f"[folded_frame turn={oldest.turn} "
                                    f"cam={cam} objs={oldest.obj_count}]"
                                ),
                                settled=True,
                            )
                        )

            # Section 1: 100% Immutable Static Prefix.
            sec1_msg: dict[str, Any] = {
                "role": "system",
                "content": self._static_system_prompt,
            }

            # Section 2: Settled Compressed RCR Middle (strictly text, zero raw JPEGs).
            if self._rcr_entries:
                rcr_content = "[RCR_HISTORY]\n" + "\n".join(e.line for e in self._rcr_entries)
            else:
                rcr_content = "[RCR_HISTORY]"
            sec2_msg: dict[str, Any] = {
                "role": "assistant",
                "content": rcr_content,
            }

            # Section 3: Dynamic Latest Tail (single latest snapshot only).
            sec3_text = self._format_dynamic_tail(snapshot, trigger_reason)
            if self.include_images and snapshot.rgb_frames:
                content_blocks: list[dict[str, Any]] = [{"type": "text", "text": sec3_text}]
                for cam_name in sorted(snapshot.rgb_frames.keys()):
                    jpeg_bytes = snapshot.rgb_frames[cam_name]
                    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
                    content_blocks.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        }
                    )
                sec3_msg: dict[str, Any] = {"role": "user", "content": content_blocks}
            else:
                sec3_msg = {"role": "user", "content": sec3_text}

            messages = [sec1_msg, sec2_msg, sec3_msg]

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
                # Matches the turn just produced by `build_messages`: compare vs previous turn.
                if self._prev_turn_bytes is None:
                    return 0.0
                lcp = _longest_common_prefix_len(cur_bytes, self._prev_turn_bytes)
                return round(lcp / len(cur_bytes), 4)

            # Arbitrary / external messages passed directly: compare against last known baseline.
            lcp = _longest_common_prefix_len(cur_bytes, self._last_built_bytes)
            rate = round(lcp / len(cur_bytes), 4)
            if update_baseline:
                self._prev_turn_bytes = self._last_built_bytes
                self._last_built_bytes = cur_bytes
            return rate

    def get_mean_prefix_cache_hit_rate(self) -> float:
        """Return average estimated KV prefix cache hit rate across turns 2..N."""
        with self._lock:
            if not self._hit_rate_history:
                return 0.0
            return round(sum(self._hit_rate_history) / len(self._hit_rate_history), 4)

    def _append_rcr(self, entry: _RCREntry) -> None:
        self._rcr_entries.append(entry)
        if len(self._rcr_entries) > self.max_rcr_lines:
            del self._rcr_entries[: len(self._rcr_entries) - self.max_rcr_lines]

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
