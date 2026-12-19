"""Authentic Fast-RUA Mode A multi-turn sandbox episode runner (Async-RUA v1.3).

Matches ``harness/src/rua_harness/runtime/episode.py`` and
``harness/src/rua_harness/runtime/conversation.py`` while integrating with
Async-RUA's real-time ``RobotHAL``, ``PerceptionSource``, ``EpochFlushGuard``,
``PreemptableVLLMClient``, and ``EventRecorder``:

- Loads real ``harness/prompts/libero_concise/system.md`` with placeholder
  rendering for gripper name, camera view, initial yaw, and image resolution.
- Runs every ``python(code)`` tool call inside a real persistent
  ``rua_harness.kernel.host.Kernel`` subprocess (via ``AsyncKernelSession``).
- Maintains a strict, OpenAI/Qwen-valid multi-turn conversation:
  ``system -> user(task_card + pinned images) -> assistant(content, tool_calls)
  -> tool(tool_call_id, real stdout/error/Move/Grip/Thing/ABORTED_BY_FLUSH)
  -> optional user(pictures from robot.look() + current snapshot)``.
- Enforces a sliding image retention window (``images_max=20, images_low=12``)
  replacing dropped old pictures in place with text placeholders.
- Uses NO 1 Hz heartbeat in Mode A (zero duplicate cell execution).
- Detects ``finish_reason == "length"`` and injects an explicit truncation
  notice requesting a shorter cell instead of silently dropping output.
- Subscribes to ``flush_guard.on_flush(...)`` to immediately abort in-flight
  vLLM streams on L1/L2/L3 flushes and halts cleanly on ``L3_HARD_ESTOP`` or
  ``hal.is_episode_over()``.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import httpx

from async_rua.contracts.interfaces import (
    EventRecorder,
    FlushController,
    PerceptionSource,
    RobotHAL,
)
from async_rua.contracts.types import (
    FlushEvent,
    RobotState,
    SceneObject,
    TaskEvalResult,
    TaskSpec,
    WorldSnapshot,
    make_id,
    now_ns,
)
from async_rua.scheduler.kernel_bridge import (
    AsyncKernelSession,
    AsyncRobotDispatch,
    DEFAULT_FINGER_STROKE_M,
    DEFAULT_LOOKAHEAD_SPEED_MPS,
    DEFAULT_LOOKAHEAD_T2_PROGRESS,
    DEFAULT_LOOKAHEAD_WINDOW_MS,
    DEFAULT_SANDBOX_PROXY,
    DEFAULT_STEP_S,
    SandboxCellOutcome,
)
from async_rua.scheduler.python_compiler import FAST_RUA_PYTHON_TOOLS
from async_rua.scheduler.vllm_client import PreemptableVLLMClient, RawInferenceReply

logger = logging.getLogger(__name__)

#: Default Fast-RUA LIBERO concise system prompt path relative to repo root.
DEFAULT_SYSTEM_PROMPT_REL_PATH = Path("harness/prompts/libero_concise/system.md")

#: Longest tool result kept verbatim in conversation (matching `episode.py:TOOL_TEXT_MAX`).
TOOL_TEXT_MAX: int = 16_000

#: Official Fast-RUA nudge when model replies without a tool call (`episode.py:NUDGE`).
FAST_RUA_NUDGE: str = (
    "The episode is still running, so the task is not complete yet (it ends by itself the moment it is). "
    "Continue with the python tool; call finish only if nothing you can still do would raise the score."
)

#: Explicit truncation recovery notice injected when `finish_reason == "length"`.
TRUNCATION_NOTICE: str = (
    "Your previous reply was truncated at max_tokens (finish_reason='length') before completing a valid tool call. "
    "Do not repeat long explanations — send a shorter, concise Python cell (or split the work across turns) "
    "using the python tool."
)

_UNRENDERED_PLACEHOLDER_RE = re.compile(r"\{\{[a-zA-Z0-9_]+\}\}")

#: Header of the grounded Turn-0 scene table rendered into the task card (v1.5).
INITIAL_SCENE_TABLE_HEADER: str = (
    "[INITIAL 3D SCENE TABLE (from persistent perception — you may act directly or call "
    "robot.find/measure to verify)]"
)
#: Marker prefix of the speculative tool preview sent while the final motion is landing (v1.5).
LOOKAHEAD_PREVIEW_MARKER: str = "[lookahead preview]"


def default_system_prompt_path() -> Path:
    """Resolve `<repo_root>/harness/prompts/libero_concise/system.md`."""
    return Path(__file__).resolve().parents[2] / DEFAULT_SYSTEM_PROMPT_REL_PATH


def load_fast_rua_system_prompt(
    *,
    prompt_path: Optional[str | Path] = None,
    custom_prompt: Optional[str] = None,
    gripper_name: str = "Panda",
    agentview_description: str = (
        "stands across the workspace, facing the robot and looking down at the table in front of it"
    ),
    initial_yaw_deg: float = 0.0,
    image_size: str = "320 x 240",
) -> tuple[str, str]:
    """Load and render `harness/prompts/libero_concise/system.md` (or custom prompt).

    Returns `(rendered_prompt, source_label)`.
    """
    if custom_prompt is not None:
        raw = str(custom_prompt)
        source = "custom"
    else:
        path = Path(prompt_path) if prompt_path is not None else default_system_prompt_path()
        raw = path.read_text(encoding="utf-8")
        source = str(path)

    yaw_int = round(float(initial_yaw_deg)) + 0  # +0 avoids "-0"
    replacements = {
        "{{gripper_name}}": str(gripper_name),
        "{{agentview_description}}": str(agentview_description),
        "{{initial_yaw}}": str(yaw_int),
        "{{image_size}}": str(image_size),
    }
    rendered = raw
    for token, value in replacements.items():
        rendered = rendered.replace(token, value)

    leftover = _UNRENDERED_PLACEHOLDER_RE.findall(rendered)
    if leftover:
        raise ValueError(f"Unrendered placeholders in Fast-RUA system prompt: {sorted(set(leftover))}")
    return rendered.strip() + "\n", source


def _clip_tool_text(text: str, limit: int = TOOL_TEXT_MAX) -> str:
    if len(text) <= limit:
        return text
    head = text[: limit * 5 // 8]
    tail = text[-limit * 3 // 8 :]
    return f"{head}\n[... {len(text) - len(head) - len(tail)} characters cut ...]\n{tail}"


def _format_scene_table(objects: Sequence[SceneObject]) -> str:
    if not objects:
        return "(no perceived objects yet; call robot.look() or robot.measure(...))"
    lines = ["id | label | center_xyz | bbox_xyz | conf | age_ms | status"]
    for obj in sorted(objects, key=lambda o: (o.label, o.obj_id)):
        px, py, pz = obj.pos_xyz
        bx, by, bz = obj.bbox_xyz
        lines.append(
            f"{obj.obj_id} | {obj.label} | [{px:.4f}, {py:.4f}, {pz:.4f}] | "
            f"[{bx:.4f}, {by:.4f}, {bz:.4f}] | {obj.conf:.2f} | {obj.age_ms}ms | {obj.status}"
        )
    return "\n".join(lines)


def _format_initial_grounded_scene_table(objects: Sequence[SceneObject]) -> Optional[str]:
    """Compact grounded 3D scene table for the Turn-0 task card (tracked objects only)."""
    tracked = [o for o in objects if str(o.status) == "tracked"]
    if not tracked:
        return None
    lines = [
        INITIAL_SCENE_TABLE_HEADER,
        "label | center (x, y, z) m | size (l, w, h) m | on_z m | conf",
    ]
    for obj in sorted(tracked, key=lambda o: (o.label, o.obj_id)):
        px, py, pz = (float(v) for v in obj.pos_xyz[:3])
        bx, by, bz = (float(v) for v in obj.bbox_xyz[:3])
        on_z = pz - 0.5 * bz
        lines.append(
            f"{obj.label} | ({px:.3f}, {py:.3f}, {pz:.3f}) | ({max(bx, by):.3f}, {min(bx, by):.3f}, {bz:.3f}) | "
            f"{on_z:.3f} | {float(obj.conf):.2f}"
        )
    return "\n".join(lines)


def _format_live_state_summary(
    *,
    epoch_id: int,
    state: RobotState,
    objects: Sequence[SceneObject],
    include_scene_table: bool = True,
) -> str:
    px, py, pz = (float(state.eef_pose[0]), float(state.eef_pose[1]), float(state.eef_pose[2]))
    lines = [
        f"Live state: epoch={epoch_id}, eef=({px:.4f}, {py:.4f}, {pz:.4f}), "
        f"gripper_width={state.gripper_width:.4f}m, holding={bool(state.is_holding_object)}, "
        f"mode={state.motion_mode}"
    ]
    if include_scene_table:
        lines.append("Perceived 3D scene objects (from RGB-D):")
        lines.append(_format_scene_table(objects))
    return "\n".join(lines)


def _infer_image_size_label(hal: RobotHAL) -> str:
    try:
        frames = hal.get_rgbd_frames()
    except Exception:
        frames = {}
    if not frames:
        return "320 x 240"
    sizes: dict[str, str] = {}
    for cam in sorted(frames):
        cal = frames[cam].calibration
        sizes[cam] = f"{int(cal.width)} x {int(cal.height)}"
    unique = set(sizes.values())
    if len(unique) == 1:
        return next(iter(unique))
    return "; ".join(f"{cam}: {sz}" for cam, sz in sizes.items())


@dataclass(slots=True)
class _TrackedPicture:
    number: int
    cam: str
    caption: str
    jpeg_bytes: bytes
    pinned: bool = False

    @property
    def data_url(self) -> str:
        return "data:image/jpeg;base64," + base64.b64encode(self.jpeg_bytes).decode("ascii")

    @property
    def wire_size(self) -> int:
        return 23 + 4 * ((len(self.jpeg_bytes) + 2) // 3)


class FastRUAConversation:
    """Multi-turn OpenAI conversation with Fast-RUA's sliding image retention window."""

    def __init__(
        self,
        system_prompt: str,
        *,
        images_max: int = 20,
        images_low: int = 12,
        images_bytes_max: int = 10_000_000,
    ) -> None:
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        self.images_max = max(1, int(images_max))
        self.images_low = max(0, min(int(images_low), self.images_max))
        self.images_bytes_max = max(10_000, int(images_bytes_max))
        self.pictures: dict[int, _TrackedPicture] = {}
        self._live: list[int] = []
        self._pic_counter: int = 0
        self.dropped_count: int = 0

    def _register_picture(
        self,
        cam: str,
        jpeg_bytes: bytes,
        caption: str,
        *,
        pinned: bool = False,
    ) -> _TrackedPicture:
        self._pic_counter += 1
        pic = _TrackedPicture(
            number=self._pic_counter,
            cam=cam,
            caption=caption,
            jpeg_bytes=jpeg_bytes,
            pinned=pinned,
        )
        self.pictures[pic.number] = pic
        return pic

    def add_user(
        self,
        text: str,
        pictures: Sequence[tuple[str, bytes]] = (),
        *,
        captions: Optional[Sequence[str]] = None,
        pinned: bool = False,
    ) -> None:
        """Append a `user` message (or merge into tail `user` message to preserve strict alternation)."""
        new_parts: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for idx, (cam, jpg) in enumerate(pictures):
            cap = (
                captions[idx]
                if (captions is not None and idx < len(captions) and captions[idx])
                else f"{cam}"
            )
            pic = self._register_picture(cam, jpg, cap, pinned=pinned)
            new_parts.append({"type": "text", "text": f"[picture {pic.number}: {pic.caption}]"})
            new_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": pic.data_url},
                    "_picture": pic.number,
                }
            )
            self._live.append(pic.number)

        # Preserve strict OpenAI/Qwen role validity if previous message is already an unanswered `user`.
        if self.messages and self.messages[-1]["role"] == "user":
            prev = self.messages[-1]
            prev_content = prev.get("content")
            if isinstance(prev_content, list):
                prev_content.extend(new_parts)
            elif not pictures:
                prev["content"] = f"{prev_content}\n\n{text}"
            else:
                prev["content"] = [{"type": "text", "text": str(prev_content)}] + new_parts
            return

        if not pictures:
            self.messages.append({"role": "user", "content": text})
        else:
            self.messages.append({"role": "user", "content": new_parts})

    def add_assistant(
        self,
        content: str,
        tool_calls: Sequence[dict[str, Any]] = (),
        *,
        reasoning: Optional[str] = None,
    ) -> None:
        msg: dict[str, Any] = {"role": "assistant", "content": content or ""}
        if reasoning:
            msg["reasoning"] = reasoning
        if tool_calls:
            msg["tool_calls"] = list(tool_calls)
        self.messages.append(msg)

    def add_tool(self, tool_call_id: str, content: str) -> None:
        self.messages.append(
            {
                "role": "tool",
                "tool_call_id": str(tool_call_id),
                "content": _clip_tool_text(str(content)),
            }
        )

    def live_counts(self) -> tuple[int, int]:
        return len(self._live), sum(self.pictures[n].wire_size for n in self._live)

    def compact_history(self) -> int:
        """Keep the task card and the newest half of complete assistant turns."""
        starts = [i for i, msg in enumerate(self.messages) if msg["role"] == "assistant"]
        if len(starts) < 2:
            return 0
        count = len(starts) // 2
        # Each assistant message owns all its tool results and follow-up pictures.
        del self.messages[starts[0]:starts[count]]
        retained = {part["_picture"] for msg in self.messages
                    if isinstance(msg.get("content"), list)
                    for part in msg["content"] if "_picture" in part}
        self.dropped_count += len(self._live) - len(retained)
        self._live = [n for n in self._live if n in retained]
        return count

    def trim(self) -> list[int]:
        """Drop oldest unpinned pictures when over `images_max` or `images_bytes_max`."""
        count, total_bytes = self.live_counts()
        if count <= self.images_max and total_bytes <= self.images_bytes_max:
            return []

        low_bytes = int(0.7 * self.images_bytes_max)
        dropped: list[int] = []
        for num in list(self._live):
            if count <= self.images_low and total_bytes <= low_bytes:
                break
            pic = self.pictures[num]
            if pic.pinned:
                continue
            dropped.append(num)
            count -= 1
            total_bytes -= pic.wire_size

        if dropped:
            gone = set(dropped)
            self._live = [n for n in self._live if n not in gone]
            for msg in self.messages:
                content = msg.get("content")
                if isinstance(content, list) and any(p.get("_picture") in gone for p in content):
                    msg["content"] = [
                        self._placeholder(p) if p.get("_picture") in gone else p
                        for p in content
                    ]
            self.dropped_count += len(dropped)
        return dropped

    def _placeholder(self, part: dict[str, Any]) -> dict[str, Any]:
        pic = self.pictures[int(part["_picture"])]
        return {
            "type": "text",
            "text": (
                f"[picture {pic.number} removed to keep the conversation small; "
                "call look() again for a current one]"
            ),
        }

    def wire(self) -> list[dict[str, Any]]:
        """Return OpenAI-wire messages with internal `_picture` bookkeeping stripped."""
        out: list[dict[str, Any]] = []
        for msg in self.messages:
            content = msg.get("content")
            if isinstance(content, list):
                copied = dict(msg)
                copied["content"] = [
                    {k: v for k, v in part.items() if not k.startswith("_")}
                    for part in content
                ]
                out.append(copied)
            else:
                out.append(dict(msg))
        return out


@dataclass(slots=True)
class FastRUASessionConfig:
    """Configuration for `FastRUASandboxRunner` (Mode A persistent sandbox runtime)."""

    mode: Literal["sync", "sync_fair", "async_m1", "async_m2"] = "async_m1"
    max_turns: int = 40
    timeout_s: float = 120.0
    nudges: int = 3
    max_truncation_retries: int = 4
    images_max: int = 20
    images_low: int = 12
    images_bytes_max: int = 10_000_000
    pictures_per_turn: int = 8
    include_initial_images: bool = True
    include_scene_table_summary: bool = True
    proxy: str = DEFAULT_SANDBOX_PROXY
    python_executable: Optional[str] = None
    workspace_dir: Optional[str] = None
    system_prompt_path: Optional[str] = None
    custom_system_prompt: Optional[str] = None
    gripper_name: str = "Panda"
    agentview_description: str = (
        "stands across the workspace, facing the robot and looking down at the table in front of it"
    )
    initial_yaw_deg: float = 0.0
    step_s: float = DEFAULT_STEP_S
    finger_stroke_m: float = DEFAULT_FINGER_STROKE_M
    step_limit: Optional[int] = 300
    cell_cpu_s: float = 120.0
    cell_idle_s: float = 150.0
    cell_total_s: float = 1800.0
    history_reasoning: bool = False
    jpeg_quality: int = 88
    table_z: float = 0.0
    poll_interval_s: float = 0.01
    pause_perception_during_inference: Optional[bool] = None
    #: v1.5 End-of-cell skydive lookahead: `None` auto-enables only for HALs reporting
    #: `clock_mode == "wallclock_realtime"`; `True`/`False` force it in any mode.
    enable_lookahead: Optional[bool] = None
    lookahead_window_ms: float = DEFAULT_LOOKAHEAD_WINDOW_MS
    lookahead_speed_mps: float = DEFAULT_LOOKAHEAD_SPEED_MPS
    lookahead_t2_progress: float = DEFAULT_LOOKAHEAD_T2_PROGRESS
    lookahead_max_per_cell: int = 3
    #: v1.5 Render a grounded `[INITIAL 3D SCENE TABLE ...]` from tracked objects on Turn 0.
    include_initial_scene_table: bool = True
    #: v1.5 Exclude held-object pixels when `robot.measure()` back-projects tabletop targets.
    held_object_masking: bool = True
    #: Optional per-session recorder for executed Mode A RPCs.
    dispatch_cls: type[AsyncRobotDispatch] | None = None
    compact_on_context_overflow: bool = False
    history_token_limit: int | None = None


@dataclass(slots=True)
class _SpecInference:
    """One speculative end-of-cell lookahead inference launched while the final motion lands."""

    seq: int
    request_id: str
    epoch_id: int
    call_id: str
    hint: dict[str, Any]
    messages: list[dict[str, Any]]
    launched_t: float
    task: Optional[asyncio.Task[Any]] = None
    done_t: Optional[float] = None
    cell_end_t: Optional[float] = None
    cancelled: bool = False
    consumed: bool = False
    included_pictures: bool = False


class FastRUASandboxRunner:
    """Fast-RUA-faithful Mode A multi-turn episode runner backed by `rua_harness` Kernel."""

    def __init__(
        self,
        *,
        hal: RobotHAL,
        perception: PerceptionSource,
        flush_guard: FlushController,
        vllm_client: PreemptableVLLMClient,
        recorder: Optional[EventRecorder] = None,
        config: Optional[FastRUASessionConfig] = None,
    ) -> None:
        self.hal = hal
        self.perception = perception
        self.flush_guard = flush_guard
        self.vllm_client = vllm_client
        self.recorder = recorder
        self.config = config or FastRUASessionConfig()

        self.last_conversation: Optional[FastRUAConversation] = None
        self.last_messages: list[dict[str, Any]] = []

    def _record(self, stream: Any, event_type: str, payload: dict[str, Any]) -> None:
        if self.recorder is not None:
            try:
                self.recorder.record(stream, event_type, int(self.flush_guard.epoch_id), payload)
            except Exception:
                logger.exception("Recorder failed for %s/%s", stream, event_type)

    def _is_estop_latched(self) -> bool:
        if bool(getattr(self.flush_guard, "estop_latched", False)):
            return True
        try:
            return self.hal.get_state().motion_mode == "estop"
        except Exception:
            return False

    def _is_episode_over(self) -> bool:
        fn = getattr(self.hal, "is_episode_over", None)
        if callable(fn):
            try:
                return bool(fn())
            except Exception:
                return False
        return False

    def _check_goal(self) -> tuple[bool, dict[str, Any]]:
        try:
            ok, info = self.hal.check_goal()
            return bool(ok), dict(info) if isinstance(info, dict) else {"info": info}
        except Exception as exc:
            return False, {"error": str(exc)}

    def _capture_snapshot_safe(self, epoch_id: int) -> Optional[WorldSnapshot]:
        try:
            return self.perception.get_snapshot(epoch_id)
        except Exception:
            return None

    def _should_pause_perception_during_inference(self) -> bool:
        """Determine whether to pause background perception during LLM inference."""
        if self.config.pause_perception_during_inference is not None:
            return bool(self.config.pause_perception_during_inference)
        return getattr(self.hal, "clock_mode", None) == "eval_pause_idle"

    def _should_enable_lookahead(self) -> bool:
        """End-of-cell lookahead: explicit config wins; `None` auto-enables in `wallclock_realtime`."""
        if self.config.enable_lookahead is not None:
            return bool(self.config.enable_lookahead)
        return getattr(self.hal, "clock_mode", None) == "wallclock_realtime"

    @staticmethod
    def _format_lookahead_preview(
        hint: dict[str, Any],
        *,
        epoch_id: int,
        turn: int,
        max_turns: int,
        objects: Sequence[SceneObject],
        include_scene_table: bool,
    ) -> str:
        """Speculative `tool` result shown to the model while the cell's final motion lands."""
        end = list(hint.get("planned_end_pose") or hint.get("eef_pose") or [])
        end_str = (
            f"({float(end[0]):.4f}, {float(end[1]):.4f}, {float(end[2]):.4f})" if len(end) >= 3 else "(unknown)"
        )
        lines = [
            f"{LOOKAHEAD_PREVIEW_MARKER} The cell ran to its final motion without errors; that motion "
            f"({hint.get('name', 'motion')}) is landing now: planned end pose {end_str}, "
            f"~{float(hint.get('remaining_time_ms', 0.0)):.0f} ms left, "
            f"gripper_width={float(hint.get('gripper_width', 0.0)):.4f}m, "
            f"holding={bool(hint.get('is_holding_object', False))}.",
            "Plan the next cell from this end state.",
        ]
        if include_scene_table:
            lines.append("Perceived 3D scene objects (live, from RGB-D):")
            lines.append(_format_scene_table(objects))
        lines.append(f"— epoch {epoch_id} · reply {turn} of {max_turns}")
        return "\n".join(lines)

    def _build_task_card(
        self,
        task_spec: TaskSpec,
        state: RobotState,
        snapshot: Optional[WorldSnapshot],
    ) -> tuple[str, list[tuple[str, bytes]], list[str]]:
        cfg = self.config
        px, py, pz = (float(state.eef_pose[0]), float(state.eef_pose[1]), float(state.eef_pose[2]))
        opening = max(0.0, min(1.0, float(state.gripper_width) / max(cfg.finger_stroke_m, 1e-6)))
        lines = [
            "# Task card",
            "",
            f"Instruction (from the benchmark; it is authoritative): {task_spec.instruction!r}",
            f"Task: {task_spec.task_id}",
        ]
        if cfg.step_limit is not None:
            lines.append(
                f"Step budget: {cfg.step_limit} steps ({cfg.step_limit * cfg.step_s:.0f} s of simulated time) "
                "for the whole episode (used so far: 0). The episode ends by itself the moment the task is done."
            )
        lines.extend(
            [
                f"Start pose of the hand (robot.home() returns to it): grasp point ({px:.3f}, {py:.3f}, {pz:.3f}), "
                f"pitch 90 yaw {round(cfg.initial_yaw_deg) + 0} roll 0, gripper opening {opening:.2f}.",
                "The arm frame has its origin at the arm's base plate, x forward (toward the workspace), "
                "y to the left, z up; the robot does not move.",
            ]
        )

        pictures: list[tuple[str, bytes]] = []
        captions: list[str] = []
        if cfg.include_initial_images:
            raw_frames: dict[str, bytes] = {}
            if snapshot is not None and snapshot.rgb_frames:
                raw_frames = dict(snapshot.rgb_frames)
            else:
                try:
                    for cname, fr in self.hal.get_rgbd_frames().items():
                        if fr.rgb_jpeg:
                            raw_frames[cname] = fr.rgb_jpeg
                except Exception:
                    pass
            cam_order = [c for c in ("agentview", "wrist") if c in raw_frames]
            cam_order += [c for c in sorted(raw_frames) if c not in cam_order]
            for cam in cam_order:
                pictures.append((cam, raw_frames[cam]))
                captions.append(f"{cam} at the start")
            if cam_order:
                lines.append(
                    f"Pictures 1-{len(cam_order)} below: {', '.join(cam_order)}, at the start; "
                    "they stay in the conversation."
                )

        if cfg.include_scene_table_summary or cfg.include_initial_scene_table:
            objs: Sequence[SceneObject] = ()
            if snapshot is not None:
                objs = snapshot.scene_objects
            else:
                try:
                    objs, _ = self.perception.get_scene_objects()
                except Exception:
                    objs = ()
            grounded = _format_initial_grounded_scene_table(objs) if cfg.include_initial_scene_table else None
            if grounded is not None:
                lines.extend(["", grounded])
            elif cfg.include_scene_table_summary:
                lines.extend(
                    [
                        "",
                        "## Initial perceived 3D scene table (RGB-D)",
                        _format_scene_table(objs),
                    ]
                )

        lines.append(
            f"\nYou have up to {cfg.max_turns} replies and {cfg.timeout_s / 60:.1f} minutes for this episode."
        )
        return "\n".join(lines) + "\n", pictures, captions

    @staticmethod
    def _format_cell_tool_result(
        outcome: SandboxCellOutcome,
        *,
        epoch_id: int,
        turn: int,
        max_turns: int,
    ) -> str:
        text = outcome.output
        if outcome.error:
            text = (text.rstrip("\n") + "\n" if text.strip() else "") + outcome.error
        text = _clip_tool_text(text.strip("\n") or "(no output)")
        status_parts = [f"epoch {epoch_id}", f"reply {turn} of {max_turns}"]
        if outcome.restarted:
            status_parts.append("the Python session was restarted")
        if outcome.flushed:
            status_parts.append("flushed")
        text += "\n— " + " · ".join(status_parts)
        if outcome.goal_reached:
            text += "\nThe episode is over: the environment reports SUCCESS: the task is complete."
        elif outcome.estop_latched:
            text += "\nThe episode is over: L3_HARD_ESTOP latched."
        elif outcome.stopped:
            text += "\nThe episode is over."
        return text

    @staticmethod
    def _format_flush_update(
        evt: Optional[FlushEvent],
        *,
        epoch_id: int,
        state: RobotState,
        objects: Sequence[SceneObject],
        include_scene_table: bool,
    ) -> str:
        if evt is not None:
            pose_str = "[" + ",".join(f"{float(v):.4f}" for v in evt.actual_eef_pose) + "]"
            head = (
                f"ABORTED_BY_FLUSH(level={evt.level}, reason={evt.reason}, "
                f"old_epoch={evt.old_epoch}, new_epoch={evt.new_epoch}, actual_pose={pose_str})"
            )
        else:
            head = f"ABORTED_BY_FLUSH(new_epoch={epoch_id})"
        return (
            f"{head}\n"
            "World state changed; re-evaluate before issuing the next Python cell.\n"
            + _format_live_state_summary(
                epoch_id=epoch_id,
                state=state,
                objects=objects,
                include_scene_table=include_scene_table,
            )
        )

    async def run_episode(self, task_spec: TaskSpec) -> TaskEvalResult:
        """Execute a complete multi-turn Fast-RUA Mode A episode inside the real Kernel sandbox."""
        cfg = self.config
        t_start = time.monotonic()
        timeout_s = float(task_spec.timeout_s or cfg.timeout_s)
        loop = asyncio.get_running_loop()

        # Render authentic system.md prompt (locked byte-for-byte for the entire episode).
        image_size_str = _infer_image_size_label(self.hal)
        system_prompt, prompt_source = load_fast_rua_system_prompt(
            prompt_path=cfg.system_prompt_path,
            custom_prompt=cfg.custom_system_prompt,
            gripper_name=cfg.gripper_name,
            agentview_description=cfg.agentview_description,
            initial_yaw_deg=cfg.initial_yaw_deg,
            image_size=image_size_str,
        )

        conv = FastRUAConversation(
            system_prompt,
            images_max=cfg.images_max,
            images_low=cfg.images_low,
            images_bytes_max=cfg.images_bytes_max,
        )
        self.last_conversation = conv

        init_state = self.hal.get_state()
        init_epoch = int(self.flush_guard.epoch_id)
        init_snapshot = self._capture_snapshot_safe(init_epoch)

        card_text, init_pics, init_caps = self._build_task_card(task_spec, init_state, init_snapshot)
        conv.add_user(card_text, init_pics, captions=init_caps, pinned=True)

        dispatch = (cfg.dispatch_cls or AsyncRobotDispatch)(
            hal=self.hal,
            perception=self.perception,
            flush_guard=self.flush_guard,
            recorder=self.recorder,
            task_instruction=task_spec.instruction,
            task_name=task_spec.task_id,
            step_s=cfg.step_s,
            finger_stroke_m=cfg.finger_stroke_m,
            step_limit=cfg.step_limit,
            home_xyz=(
                float(init_state.eef_pose[0]),
                float(init_state.eef_pose[1]),
                float(init_state.eef_pose[2]),
            ),
            home_angles=(90.0, float(cfg.initial_yaw_deg), 0.0),
            poll_interval_s=cfg.poll_interval_s,
            jpeg_quality=cfg.jpeg_quality,
            table_z=cfg.table_z,
            on_motion_lookahead=lambda hint: _on_motion_lookahead(hint),
            on_lookahead_invalidated=lambda payload: _on_lookahead_invalidated(payload),
            lookahead_window_ms=cfg.lookahead_window_ms,
            lookahead_speed_mps=cfg.lookahead_speed_mps,
            lookahead_t2_progress=cfg.lookahead_t2_progress,
            lookahead_max_per_cell=cfg.lookahead_max_per_cell,
            held_object_masking=cfg.held_object_masking,
        )
        kernel_session = AsyncKernelSession(
            dispatch,
            proxy=cfg.proxy,
            python=cfg.python_executable,
            workspace_dir=Path(cfg.workspace_dir) if cfg.workspace_dir else None,
            cpu_s=cfg.cell_cpu_s,
            idle_s=cfg.cell_idle_s,
            total_s=cfg.cell_total_s,
        )

        # Episode telemetry accumulators
        flush_count = 0
        latest_flush_event: Optional[FlushEvent] = None
        estop_seen = False
        aborted_inferences = 0
        total_commands = 0
        idle_gaps_ms: list[float] = []
        total_prompt_tokens = 0
        total_cached_tokens = 0
        total_completion_tokens = 0
        history_tokens = 0
        turns = 0
        cells_run = 0
        truncation_count = 0
        nudges_left = int(cfg.nudges)
        finish_info: Optional[dict[str, str]] = None
        gateway_error: Optional[str] = None
        end_reason = "unknown"
        goal_ok = False
        goal_info: dict[str, Any] = {}
        abort_tasks: set[asyncio.Task[Any]] = set()
        pause_perception_enabled = self._should_pause_perception_during_inference()
        can_pause_perception = bool(
            pause_perception_enabled
            and hasattr(self.perception, "pause")
            and callable(getattr(self.perception, "pause", None))
            and callable(getattr(self.perception, "resume", None))
        )

        def _schedule_abort(reason: str) -> None:
            def _launch() -> None:
                task = asyncio.create_task(self.vllm_client.abort_all(reason=reason))
                abort_tasks.add(task)
                task.add_done_callback(abort_tasks.discard)

            try:
                loop.call_soon_threadsafe(_launch)
            except RuntimeError:
                pass

        def _on_flush(event: FlushEvent) -> None:
            nonlocal flush_count, latest_flush_event, estop_seen
            flush_count += 1
            latest_flush_event = event
            if event.level == "L3_HARD_ESTOP":
                estop_seen = True
            _schedule_abort(f"flush:{event.level}:{event.reason}")
            try:
                loop.call_soon_threadsafe(_cancel_specs_on_flush, f"flush:{event.level}")
            except RuntimeError:
                pass

        # ------------------------------------------------------------------
        # v1.5 End-of-cell skydive lookahead (speculative overlap of inference & final motion)
        # ------------------------------------------------------------------
        lookahead_enabled = self._should_enable_lookahead()
        lookahead_triggers = 0
        lookahead_hits = 0
        lookahead_cancelled = 0
        overlapped_inference_ms = 0.0
        lookahead_cancel_reasons: dict[str, int] = {}
        active_spec: Optional[_SpecInference] = None
        carried_spec: Optional[_SpecInference] = None
        spec_tasks: set[asyncio.Task[Any]] = set()
        cell_ctx: dict[str, Any] = {"active": False, "epoch": -1, "call_id": "", "turn": 0}

        def _retrieve_task_exception(task: asyncio.Task[Any]) -> None:
            if not task.cancelled():
                task.exception()

        async def _run_spec(spec: _SpecInference) -> RawInferenceReply:
            try:
                return await self.vllm_client.generate_raw(
                    spec.messages,
                    epoch_id=spec.epoch_id,
                    request_id=spec.request_id,
                    tools=FAST_RUA_PYTHON_TOOLS,
                )
            finally:
                spec.done_t = time.monotonic()

        def _launch_spec(hint: dict[str, Any]) -> None:
            nonlocal active_spec, lookahead_triggers
            try:
                if not cell_ctx.get("active") or active_spec is not None:
                    return
                epoch = int(cell_ctx["epoch"])
                if int(hint.get("epoch_id", -1)) != epoch or int(self.flush_guard.epoch_id) != epoch:
                    return
                try:
                    objs, _ = self.perception.get_scene_objects()
                except Exception:
                    objs = ()
                preview = self._format_lookahead_preview(
                    hint,
                    epoch_id=epoch,
                    turn=int(cell_ctx["turn"]),
                    max_turns=cfg.max_turns,
                    objects=objs,
                    include_scene_table=cfg.include_scene_table_summary,
                )
                msgs = conv.wire()
                msgs.append({"role": "tool", "tool_call_id": str(cell_ctx["call_id"]), "content": preview})
                spec_pics: list[tuple[str, bytes]] = list(hint.get("lookahead_pictures") or ())
                if spec_pics and cfg.include_initial_images:
                    pic_parts: list[dict[str, Any]] = [
                        {
                            "type": "text",
                            "text": (
                                f"{LOOKAHEAD_PREVIEW_MARKER} Pictures from near-landing lookahead preview "
                                "(motion finishing now):\n"
                                + _format_scene_table(objs)
                                if cfg.include_scene_table_summary
                                else f"{LOOKAHEAD_PREVIEW_MARKER} Pictures from near-landing lookahead preview (motion finishing now):"
                            ),
                        }
                    ]
                    for idx_p, (cam_p, jpg_p) in enumerate(spec_pics[: cfg.pictures_per_turn], start=1):
                        url_p = "data:image/jpeg;base64," + base64.b64encode(jpg_p).decode("ascii")
                        pic_parts.append({"type": "text", "text": f"[lookahead picture {idx_p}: {cam_p}]"})
                        pic_parts.append({"type": "image_url", "image_url": {"url": url_p}})
                    msgs.append({"role": "user", "content": pic_parts})
                hint_meta = {k: v for k, v in hint.items() if k != "lookahead_pictures"}
                spec = _SpecInference(
                    seq=int(hint.get("seq", 0)),
                    request_id=make_id("req"),
                    epoch_id=epoch,
                    call_id=str(cell_ctx["call_id"]),
                    hint=hint_meta,
                    messages=msgs,
                    launched_t=time.monotonic(),
                    included_pictures=bool(spec_pics and cfg.include_initial_images),
                )
                spec.task = asyncio.create_task(_run_spec(spec), name=f"lookahead_{spec.request_id}")
                spec.task.add_done_callback(_retrieve_task_exception)
                spec_tasks.add(spec.task)
                spec.task.add_done_callback(spec_tasks.discard)
                active_spec = spec
                lookahead_triggers += 1
                self._record(
                    "scheduler",
                    "lookahead_triggered",
                    {
                        "request_id": spec.request_id,
                        "seq": spec.seq,
                        "turn": int(cell_ctx["turn"]),
                        "epoch_id": epoch,
                        "cmd": hint.get("name"),
                        "remaining_time_ms": hint.get("remaining_time_ms"),
                        "planned_end_pose": hint.get("planned_end_pose"),
                    },
                )
                self._record(
                    "inference",
                    "inference_started",
                    {
                        "request_id": spec.request_id,
                        "turn": int(cell_ctx["turn"]) + 1,
                        "message_count": len(msgs),
                        "epoch_id": epoch,
                        "lookahead": True,
                    },
                )
            except Exception:
                logger.exception("Failed to launch end-of-cell lookahead inference")

        def _cancel_spec(spec: Optional[_SpecInference], reason: str) -> None:
            nonlocal lookahead_cancelled
            if spec is None or spec.cancelled or spec.consumed:
                return
            spec.cancelled = True
            lookahead_cancelled += 1
            key = reason.split(":", 1)[0]
            lookahead_cancel_reasons[key] = lookahead_cancel_reasons.get(key, 0) + 1
            inflight_ms = round((time.monotonic() - spec.launched_t) * 1000.0, 2)
            self._record(
                "scheduler",
                "lookahead_cancelled",
                {"request_id": spec.request_id, "seq": spec.seq, "reason": reason, "inflight_ms": inflight_ms},
            )
            self._record(
                "inference",
                "inference_aborted",
                {"request_id": spec.request_id, "reason": f"lookahead_cancelled:{reason}", "latency_ms": inflight_ms},
            )

            async def _abort_spec() -> None:
                try:
                    await self.vllm_client.abort_request(spec.request_id, reason=f"lookahead_cancelled:{reason}")
                except Exception:
                    logger.debug("abort_request failed for lookahead %s", spec.request_id, exc_info=True)
                task = spec.task
                if task is not None and not task.done():
                    task.cancel()

            at = asyncio.create_task(_abort_spec())
            abort_tasks.add(at)
            at.add_done_callback(abort_tasks.discard)

        def _on_lookahead_invalidated_loop(payload: dict[str, Any]) -> None:
            nonlocal active_spec
            if active_spec is not None and active_spec.seq == int(payload.get("seq", -1)):
                sp = active_spec
                active_spec = None
                _cancel_spec(sp, str(payload.get("reason") or "invalidated"))

        def _cancel_specs_on_flush(reason: str) -> None:
            nonlocal active_spec, carried_spec
            if active_spec is not None:
                sp = active_spec
                active_spec = None
                _cancel_spec(sp, reason)
            if carried_spec is not None:
                sp = carried_spec
                carried_spec = None
                _cancel_spec(sp, reason)

        def _on_motion_lookahead(hint: dict[str, Any]) -> None:
            # Runs on the kernel RPC thread: hop onto the event loop.
            try:
                loop.call_soon_threadsafe(_launch_spec, dict(hint))
            except RuntimeError:
                pass

        def _on_lookahead_invalidated(payload: dict[str, Any]) -> None:
            try:
                loop.call_soon_threadsafe(_on_lookahead_invalidated_loop, dict(payload))
            except RuntimeError:
                pass

        async def _await_spec_reply(sp: _SpecInference) -> RawInferenceReply:
            task = sp.task
            assert task is not None
            await asyncio.wait({task})
            if task.cancelled():
                return RawInferenceReply(
                    request_id=sp.request_id,
                    epoch_id=sp.epoch_id,
                    content="",
                    aborted=True,
                    abort_reason="lookahead_task_cancelled",
                    latency_ms=(time.monotonic() - sp.launched_t) * 1000.0,
                )
            exc = task.exception()
            if exc is not None:
                raise exc
            return task.result()

        self.flush_guard.on_flush(_on_flush)

        self._record(
            "scheduler",
            "sandbox_episode_started",
            {
                "task_id": task_spec.task_id,
                "mode": cfg.mode,
                "proxy": cfg.proxy,
                "system_prompt_source": prompt_source,
            },
        )

        try:
            await asyncio.to_thread(kernel_session.start)
            while True:
                # 1. Episode termination checks
                if estop_seen or self._is_estop_latched():
                    end_reason = "estop"
                    break

                goal_ok, goal_info = self._check_goal()
                if goal_ok:
                    end_reason = "goal_reached"
                    break

                if self._is_episode_over():
                    goal_ok, goal_info = self._check_goal()
                    end_reason = "goal_reached" if goal_ok else "episode_over"
                    break

                if turns >= cfg.max_turns:
                    end_reason = "turn_limit"
                    break

                if (time.monotonic() - t_start) >= timeout_s:
                    end_reason = "timeout"
                    break

                # Reserve room for new tool output and images before a long offline turn.
                if (cfg.history_token_limit and history_tokens >= cfg.history_token_limit
                        and carried_spec is None):
                    removed = conv.compact_history()
                    if removed:
                        self._record("inference", "context_compacted", {
                            "turn": turns + 1, "removed_turns": removed, "history_tokens": history_tokens,
                        })
                    history_tokens = 0

                # 2. Enforce sliding picture window (`images_max=20, images_low=12`)
                dropped = conv.trim()
                if dropped:
                    self._record(
                        "scheduler",
                        "pictures_dropped",
                        {"numbers": dropped, "total_dropped": conv.dropped_count},
                    )

                # 3. Preemptable vLLM inference (NO 1 Hz heartbeat!) — or consume the
                #    end-of-cell lookahead inference that already overlapped the final motion.
                spec_used = carried_spec
                carried_spec = None
                turn_epoch = int(self.flush_guard.epoch_id)
                if spec_used is not None:
                    spec_used.consumed = True
                    turn_epoch = int(spec_used.epoch_id)
                    req_id = spec_used.request_id
                else:
                    req_id = make_id("req")
                wire_msgs = conv.wire()
                self.last_messages = wire_msgs

                if spec_used is None:
                    self._record(
                        "inference",
                        "inference_started",
                        {
                            "request_id": req_id,
                            "turn": turns + 1,
                            "message_count": len(wire_msgs),
                            "epoch_id": turn_epoch,
                        },
                    )
                did_pause_perception = False
                try:
                    if can_pause_perception:
                        self.perception.pause()  # type: ignore[attr-defined]
                        did_pause_perception = True
                    if spec_used is not None:
                        reply = await _await_spec_reply(spec_used)
                    else:
                        reply = await self.vllm_client.generate_raw(
                            wire_msgs,
                            epoch_id=turn_epoch,
                            request_id=req_id,
                            tools=FAST_RUA_PYTHON_TOOLS,
                        )
                except (httpx.HTTPError, asyncio.TimeoutError, OSError) as exc:
                    if (cfg.compact_on_context_overflow and spec_used is None
                            and isinstance(exc, httpx.HTTPStatusError)
                            and exc.response.status_code == 400
                            and exc.response.is_stream_consumed
                            and "maximum context length" in exc.response.text.lower()):
                        removed = conv.compact_history()
                        if removed:
                            self._record("inference", "context_compacted", {
                                "request_id": req_id, "turn": turns + 1, "removed_turns": removed,
                            })
                            continue
                    gateway_error = f"{type(exc).__name__}: {exc}"
                    self._record(
                        "inference",
                        "inference_error",
                        {
                            "request_id": req_id,
                            "turn": turns + 1,
                            "epoch_id": turn_epoch,
                            "error": gateway_error,
                        },
                    )
                    try:
                        self.hal.soft_hold(reason=f"inference_error:{type(exc).__name__}")
                    except Exception:
                        logger.exception("HAL soft_hold failed after inference error")
                    end_reason = "gateway_error"
                    break
                finally:
                    if did_pause_perception:
                        try:
                            self.perception.resume()  # type: ignore[attr-defined]
                        except Exception:
                            logger.exception("Perception resume() failed after inference")

                if spec_used is not None:
                    if reply.aborted or int(self.flush_guard.epoch_id) != turn_epoch:
                        lookahead_cancelled += 1
                        lookahead_cancel_reasons["aborted_while_consuming"] = (
                            lookahead_cancel_reasons.get("aborted_while_consuming", 0) + 1
                        )
                        self._record(
                            "scheduler",
                            "lookahead_cancelled",
                            {
                                "request_id": req_id,
                                "seq": spec_used.seq,
                                "reason": f"aborted_while_consuming:{reply.abort_reason}",
                            },
                        )
                    else:
                        cell_end_t = spec_used.cell_end_t or time.monotonic()
                        done_t = spec_used.done_t or time.monotonic()
                        overlap_ms = max(0.0, (min(done_t, cell_end_t) - spec_used.launched_t) * 1000.0)
                        wait_after_cell_ms = max(0.0, (done_t - cell_end_t) * 1000.0)
                        lookahead_hits += 1
                        overlapped_inference_ms += overlap_ms
                        self._record(
                            "scheduler",
                            "lookahead_hit",
                            {
                                "request_id": req_id,
                                "seq": spec_used.seq,
                                "turn": turns + 1,
                                "overlapped_inference_ms": round(overlap_ms, 2),
                                "wait_after_cell_ms": round(wait_after_cell_ms, 2),
                                "latency_ms": round(reply.latency_ms, 2),
                            },
                        )

                if reply.aborted or int(self.flush_guard.epoch_id) != turn_epoch:
                    aborted_inferences += 1
                    abort_reason = (
                        reply.abort_reason
                        if reply.aborted
                        else f"stale_epoch_after_inference({turn_epoch}->{self.flush_guard.epoch_id})"
                    )
                    self._record(
                        "inference",
                        "inference_aborted",
                        {
                            "request_id": req_id,
                            "reason": abort_reason,
                            "latency_ms": round(reply.latency_ms, 2),
                        },
                    )
                    if estop_seen or self._is_estop_latched():
                        end_reason = "estop"
                        break
                    goal_ok, goal_info = self._check_goal()
                    if goal_ok:
                        end_reason = "goal_reached"
                        break
                    if self._is_episode_over():
                        end_reason = "episode_over"
                        break

                    cur_epoch = int(self.flush_guard.epoch_id)
                    cur_state = self.hal.get_state()
                    snap_after = self._capture_snapshot_safe(cur_epoch)
                    objs_after = snap_after.scene_objects if snap_after is not None else ()
                    flush_text = self._format_flush_update(
                        latest_flush_event or getattr(self.flush_guard, "last_flush_event", None),
                        epoch_id=cur_epoch,
                        state=cur_state,
                        objects=objs_after,
                        include_scene_table=cfg.include_scene_table_summary,
                    )
                    conv.add_user(flush_text)
                    continue

                turns += 1
                total_prompt_tokens += int(reply.prompt_tokens)
                total_cached_tokens += int(reply.cached_tokens)
                total_completion_tokens += int(reply.completion_tokens)
                history_tokens = int(reply.prompt_tokens) + int(reply.completion_tokens)

                self._record(
                    "inference",
                    "inference_completed",
                    {
                        "request_id": req_id,
                        "turn": turns,
                        "finish_reason": reply.finish_reason,
                        "tool_calls": [c["function"]["name"] for c in reply.raw_tool_calls],
                        "prompt_tokens": reply.prompt_tokens,
                        "cached_tokens": reply.cached_tokens,
                        "completion_tokens": reply.completion_tokens,
                        "latency_ms": round(reply.latency_ms, 2),
                        "ttft_ms": round(reply.ttft_ms, 2),
                        "lookahead": spec_used is not None,
                    },
                )

                calls = list(reply.raw_tool_calls)
                reasoning_for_hist = reply.reasoning if cfg.history_reasoning else None

                # 4. Explicit `finish_reason == "length"` truncation handling
                if reply.finish_reason == "length" and not calls:
                    truncation_count += 1
                    self._record(
                        "scheduler",
                        "reply_truncated",
                        {"turn": turns, "truncation_count": truncation_count},
                    )
                    conv.add_assistant(
                        reply.content or "[response truncated at max_tokens]",
                        [],
                        reasoning=reasoning_for_hist,
                    )
                    if truncation_count > cfg.max_truncation_retries:
                        end_reason = "truncation_limit"
                        break
                    conv.add_user(TRUNCATION_NOTICE)
                    continue

                # 5. Plain text reply without tool call -> official Fast-RUA nudge
                if not calls:
                    conv.add_assistant(reply.content, [], reasoning=reasoning_for_hist)
                    if nudges_left <= 0:
                        end_reason = "no_tool_call"
                        break
                    nudges_left -= 1
                    conv.add_user(FAST_RUA_NUDGE)
                    continue

                # 6. Execute tool calls strictly in order with matching OpenAI `role="tool"` results
                conv.add_assistant(reply.content, calls, reasoning=reasoning_for_hist)

                turn_pictures: list[tuple[str, bytes]] = []
                turn_captions: list[str] = []
                stop_loop = False
                cell_flushed_this_turn = False
                cell_flush_event_this_turn: Optional[FlushEvent] = None
                truncated_args_this_turn = False
                last_cell_outcome: Optional[SandboxCellOutcome] = None
                last_cell_call_id: Optional[str] = None
                last_cell_end_t: Optional[float] = None

                for call in calls:
                    call_id = str(call["id"])
                    fn_name = str((call.get("function") or {}).get("name") or "").strip()
                    raw_args_str = (call.get("function") or {}).get("arguments") or "{}"

                    if finish_info is not None:
                        conv.add_tool(call_id, "Not run: finish was called earlier in this reply.")
                        continue
                    if stop_loop:
                        conv.add_tool(call_id, "Not run: the episode already ended.")
                        continue

                    try:
                        parsed_args = json.loads(raw_args_str)
                        if not isinstance(parsed_args, dict):
                            raise ValueError("arguments must be a JSON object")
                    except ValueError as exc:
                        if reply.finish_reason == "length":
                            truncated_args_this_turn = True
                        conv.add_tool(
                            call_id,
                            f"Could not read the arguments of {fn_name}: {exc}. Send them as a valid JSON object.",
                        )
                        continue

                    if fn_name == "finish":
                        finish_info = {
                            "status": str(parsed_args.get("status") or ""),
                            "summary": str(parsed_args.get("summary") or ""),
                        }
                        self._record("scheduler", "finish_called", dict(finish_info))
                        conv.add_tool(call_id, "Episode finished.")
                        continue

                    if fn_name == "python":
                        code = parsed_args.get("code")
                        if not isinstance(code, str) or not code.strip():
                            conv.add_tool(call_id, "python needs `code`: the Python source to run.")
                            continue

                        cells_run += 1
                        cell_lookahead = bool(
                            lookahead_enabled and call is calls[-1] and turns < cfg.max_turns
                        )
                        if cell_lookahead:
                            cell_ctx.update(active=True, epoch=turn_epoch, call_id=call_id, turn=turns)
                        try:
                            outcome = await kernel_session.run_cell(
                                code, epoch_id=turn_epoch, lookahead=cell_lookahead
                            )
                        finally:
                            cell_ctx["active"] = False
                        last_cell_outcome = outcome
                        last_cell_call_id = call_id
                        last_cell_end_t = time.monotonic()
                        total_commands += outcome.commands_dispatched
                        idle_gaps_ms.extend(outcome.idle_gaps_ms)
                        if outcome.pictures:
                            turn_pictures.extend(outcome.pictures)
                            turn_captions.extend(outcome.picture_captions)

                        if outcome.flushed:
                            cell_flushed_this_turn = True
                            cell_flush_event_this_turn = outcome.flush_event

                        tool_text = self._format_cell_tool_result(
                            outcome,
                            epoch_id=int(self.flush_guard.epoch_id),
                            turn=turns,
                            max_turns=cfg.max_turns,
                        )
                        conv.add_tool(call_id, tool_text)

                        if outcome.goal_reached:
                            goal_ok = True
                            _, goal_info = self._check_goal()
                            end_reason = "goal_reached"
                            stop_loop = True
                        elif outcome.estop_latched or self._is_estop_latched():
                            estop_seen = True
                            end_reason = "estop"
                            stop_loop = True
                        elif outcome.stopped:
                            goal_ok, goal_info = self._check_goal()
                            end_reason = "goal_reached" if goal_ok else "episode_over"
                            stop_loop = True
                        continue

                    conv.add_tool(call_id, f"There is no tool named {fn_name!r}; use python or finish.")

                if stop_loop:
                    break

                if finish_info is not None:
                    goal_ok, goal_info = self._check_goal()
                    end_reason = "finish"
                    break

                # Follow-up multimodal `user` message for `robot.look()` pictures, flush recovery, or truncation
                cur_epoch = int(self.flush_guard.epoch_id)
                if turn_pictures:
                    kept_pics = turn_pictures[-cfg.pictures_per_turn :]
                    kept_caps = turn_captions[-cfg.pictures_per_turn :]
                    skipped = len(turn_pictures) - len(kept_pics)
                    intro = "Pictures from robot.look() in this turn" + (
                        f" (the first {skipped} were left out: at most {cfg.pictures_per_turn} per turn)"
                        if skipped
                        else ""
                    )
                    cur_state = self.hal.get_state()
                    snap_now = self._capture_snapshot_safe(cur_epoch)
                    objs_now = snap_now.scene_objects if snap_now is not None else ()
                    user_text = (
                        intro
                        + ":\n"
                        + _format_live_state_summary(
                            epoch_id=cur_epoch,
                            state=cur_state,
                            objects=objs_now,
                            include_scene_table=cfg.include_scene_table_summary,
                        )
                    )
                    if cell_flushed_this_turn:
                        user_text += "\n\n" + self._format_flush_update(
                            cell_flush_event_this_turn or latest_flush_event,
                            epoch_id=cur_epoch,
                            state=cur_state,
                            objects=objs_now,
                            include_scene_table=False,
                        )
                    conv.add_user(user_text, kept_pics, captions=kept_caps, pinned=False)
                elif cell_flushed_this_turn:
                    cur_state = self.hal.get_state()
                    snap_now = self._capture_snapshot_safe(cur_epoch)
                    objs_now = snap_now.scene_objects if snap_now is not None else ()
                    flush_text = self._format_flush_update(
                        cell_flush_event_this_turn or latest_flush_event,
                        epoch_id=cur_epoch,
                        state=cur_state,
                        objects=objs_now,
                        include_scene_table=cfg.include_scene_table_summary,
                    )
                    flush_pics: list[tuple[str, bytes]] = []
                    flush_caps: list[str] = []
                    if snap_now is not None and snap_now.rgb_frames:
                        for cname in sorted(snap_now.rgb_frames):
                            flush_pics.append((cname, snap_now.rgb_frames[cname]))
                            flush_caps.append(f"{cname} after flush")
                    conv.add_user(flush_text, flush_pics, captions=flush_caps, pinned=False)

                if truncated_args_this_turn or reply.finish_reason == "length":
                    truncation_count += 1
                    self._record(
                        "scheduler",
                        "reply_truncated",
                        {"turn": turns, "truncation_count": truncation_count},
                    )
                    conv.add_user(TRUNCATION_NOTICE)
                    if truncation_count > cfg.max_truncation_retries:
                        end_reason = "truncation_limit"
                        break

                # 7. End-of-cell lookahead: keep the speculative reply only if it is provably current.
                if active_spec is not None:
                    sp = active_spec
                    active_spec = None
                    miss_reason: Optional[str] = None
                    if last_cell_outcome is None or last_cell_call_id != sp.call_id:
                        miss_reason = "not_last_cell"
                    elif last_cell_outcome.post_lookahead_rpc_called:
                        miss_reason = "post_lookahead_rpc"
                    elif last_cell_outcome.lookahead_valid_seq != sp.seq:
                        miss_reason = "invalidated"
                    elif last_cell_outcome.flushed or cell_flushed_this_turn:
                        miss_reason = "flush"
                    elif last_cell_outcome.error:
                        miss_reason = "cell_error"
                    elif (
                        last_cell_outcome.stopped
                        or last_cell_outcome.goal_reached
                        or last_cell_outcome.estop_latched
                        or last_cell_outcome.restarted
                    ):
                        miss_reason = "cell_stopped"
                    elif turn_pictures and not sp.included_pictures:
                        miss_reason = "new_pictures"
                    elif truncated_args_this_turn or reply.finish_reason == "length":
                        miss_reason = "truncation"
                    elif int(self.flush_guard.epoch_id) != sp.epoch_id:
                        miss_reason = "epoch_changed"
                    elif turns >= cfg.max_turns:
                        miss_reason = "turn_limit"
                    elif sp.task is None or (
                        sp.task.done() and (sp.task.cancelled() or sp.task.exception() is not None)
                    ):
                        miss_reason = "spec_failed"
                    elif sp.task.done() and bool(getattr(sp.task.result(), "aborted", False)):
                        miss_reason = "spec_aborted"
                    if miss_reason is not None:
                        _cancel_spec(sp, miss_reason)
                    elif not sp.cancelled:
                        sp.cell_end_t = last_cell_end_t
                        carried_spec = sp
        finally:
            if active_spec is not None:
                _cancel_spec(active_spec, "episode_end")
                active_spec = None
            if carried_spec is not None:
                _cancel_spec(carried_spec, "episode_end")
                carried_spec = None
            unsub = getattr(self.flush_guard, "unsubscribe_flush", None)
            if callable(unsub):
                unsub(_on_flush)
            if abort_tasks:
                await asyncio.gather(*list(abort_tasks), return_exceptions=True)
            for st in list(spec_tasks):
                if not st.done():
                    st.cancel()
            if spec_tasks:
                await asyncio.gather(*list(spec_tasks), return_exceptions=True)
            await asyncio.to_thread(kernel_session.close)
            self.last_messages = conv.wire()
            if self.recorder is not None:
                try:
                    self.recorder.flush()
                except Exception:
                    pass

        if not goal_ok:
            goal_ok, goal_info = self._check_goal()

        wall_time_s = round(time.monotonic() - t_start, 4)
        mean_gap = round(sum(idle_gaps_ms) / len(idle_gaps_ms), 3) if idle_gaps_ms else 0.0
        max_gap = round(max(idle_gaps_ms), 3) if idle_gaps_ms else 0.0
        hit_rate = (
            round(total_cached_tokens / float(total_prompt_tokens), 4)
            if total_prompt_tokens > 0
            else 0.0
        )
        rec_path = getattr(self.recorder, "output_path", None)

        self._record(
            "scheduler",
            "sandbox_episode_finished",
            {
                "task_id": task_spec.task_id,
                "success": bool(goal_ok),
                "end_reason": end_reason,
                "turns": turns,
                "cells": cells_run,
                "total_commands": total_commands,
                "flush_count": flush_count,
                "aborted_inferences": aborted_inferences,
                "prefix_cache_hit_rate": hit_rate,
                "lookahead_enabled": bool(lookahead_enabled),
                "lookahead_triggers": lookahead_triggers,
                "lookahead_hits": lookahead_hits,
                "lookahead_cancelled": lookahead_cancelled,
                "overlapped_inference_ms": round(overlapped_inference_ms, 2),
            },
        )
        if self.recorder is not None:
            try:
                self.recorder.flush()
            except Exception:
                pass

        details: dict[str, Any] = {
            "runtime": "fast_rua_sandbox_mode_a",
            "turns": turns,
            "cells": cells_run,
            "end_reason": end_reason,
            "finish": finish_info,
            "gateway_error": gateway_error,
            "prompt_tokens": total_prompt_tokens,
            "cached_tokens": total_cached_tokens,
            "completion_tokens": total_completion_tokens,
            "truncation_count": truncation_count,
            "pictures_shown": len(conv.pictures),
            "pictures_dropped": conv.dropped_count,
            "sandbox_note": kernel_session.sandbox_note,
            "system_prompt_source": prompt_source,
            "goal_info": goal_info,
            "estop_latched": bool(estop_seen or self._is_estop_latched()),
            "perception_paused_during_inference": bool(can_pause_perception),
            "conversation_roles": [m["role"] for m in self.last_messages],
            "lookahead_enabled": bool(lookahead_enabled),
            "lookahead_triggers": lookahead_triggers,
            "lookahead_hits": lookahead_hits,
            "lookahead_cancelled": lookahead_cancelled,
            "lookahead_cancel_reasons": dict(lookahead_cancel_reasons),
            "overlapped_inference_ms": round(overlapped_inference_ms, 2),
        }
        get_stats_fn = getattr(self.perception, "get_stats", None)
        if callable(get_stats_fn):
            try:
                p_stats = get_stats_fn()
                if isinstance(p_stats, dict) and "ticks" in p_stats:
                    details["sam3_ticks_total"] = int(p_stats["ticks"])
            except Exception:
                pass

        return TaskEvalResult(
            task_id=task_spec.task_id,
            mode=cfg.mode,
            success=bool(goal_ok),
            wall_time_s=wall_time_s,
            mean_idle_gap_ms=mean_gap,
            max_idle_gap_ms=max_gap,
            idle_gaps_ms=idle_gaps_ms,
            total_commands=total_commands,
            blended_commands=0,
            flush_count=flush_count,
            aborted_inferences=aborted_inferences,
            prefix_cache_hit_rate=hit_rate,
            record_path=str(rec_path) if rec_path is not None else None,
            details=details,
        )
