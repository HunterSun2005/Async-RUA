"""Frozen Protocol interfaces for Async-RUA v1.0 cross-module integration (Phase 0).

All module implementations in `sim_wallclock/`, `primitives/`, `perception_daemon/`,
`flush_guard/`, `recorder/`, `context_manager/`, and `scheduler/` MUST conform to
these Protocols so workers can develop and test in isolation against `mocks.py`.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Protocol, runtime_checkable

from .types import (
    ActionCommand,
    CommandResult,
    CoupledMotionResult,
    FlushEvent,
    FlushLevel,
    InferenceResponse,
    MultiArmState,
    RGBDFrame,
    RecordEvent,
    RecordStream,
    RobotState,
    SceneObject,
    TaskSpec,
    TriggerReason,
    WorldSnapshot,
)


@runtime_checkable
class RobotHAL(Protocol):
    """Unified asynchronous hardware/simulation abstraction layer (200-500 Hz loop)."""

    def start(self) -> None:
        """Start the independent real-time control / physics thread."""
        ...

    def stop(self) -> None:
        """Stop the real-time thread and release rendering/device resources."""
        ...

    def reset(self, task_spec: Optional[TaskSpec] = None) -> RobotState:
        """Reset robot and environment for a new episode."""
        ...

    def get_state(self) -> RobotState:
        """Return the latest non-blocking proprioceptive robot state."""
        ...

    def get_rgbd_frames(self) -> dict[str, RGBDFrame]:
        """Return the latest rendered/captured RGB-D frames per camera (no GT poses)."""
        ...

    def send_motion(self, cmd: ActionCommand) -> CommandResult:
        """Submit an ActionCommand (supports Tier 1 motion blending and Tier 2 barrier ops)."""
        ...

    def wait_for_cmd(self, cmd_id: str, timeout_s: float = 10.0) -> CommandResult:
        """Block until a submitted command finishes, blends away, or is aborted."""
        ...

    def soft_hold(self, reason: str = "") -> RobotState:
        """L1 response: smooth deceleration to zero velocity and hold current pose."""
        ...

    def compliant_retract(self, distance_m: float = 0.05, reason: str = "") -> RobotState:
        """L2 response: release stiffness and retract safely along retreat vector."""
        ...

    def hard_estop(self, reason: str = "") -> RobotState:
        """L3 response: immediate hard stop / brake lock."""
        ...

    def check_goal(self) -> tuple[bool, dict[str, Any]]:
        """Evaluate episode goal predicate (used ONLY by runner/verifier, never perception)."""
        ...


@runtime_checkable
class MultiArmHAL(Protocol):
    """Arms sharing a clock, camera set, command ID namespace and emergency stop."""

    @property
    def arm_ids(self) -> tuple[str, ...]: ...

    @property
    def default_arm_id(self) -> str: ...

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def reset(self, task_spec: Optional[TaskSpec] = None) -> RobotState: ...

    def get_arm_state(self, arm_id: str) -> RobotState: ...

    def get_arm_states(self) -> dict[str, RobotState]: ...

    def get_multi_arm_state(self) -> MultiArmState: ...

    def get_rgbd_frames(self, arm_id: Optional[str] = None) -> dict[str, RGBDFrame]: ...

    def send_arm_motion(self, arm_id: str, cmd: ActionCommand) -> CommandResult: ...

    def send_coupled_motion(
        self,
        arm_cmds: Mapping[str, ActionCommand],
        *,
        group_cmd_id: Optional[str] = None,
        allow_close_approach: bool = False,
    ) -> CoupledMotionResult: ...

    def wait_for_cmd(self, cmd_id: str, timeout_s: float = 10.0) -> CommandResult: ...

    def soft_hold_arm(self, arm_id: str, reason: str = "") -> RobotState: ...

    def compliant_retract_arm(
        self, arm_id: str, distance_m: float = 0.05, reason: str = ""
    ) -> RobotState: ...

    def hard_estop(self, reason: str = "") -> RobotState: ...

    def arm_view(self, arm_id: str, *, owns_parent: bool = False) -> RobotHAL: ...

    def check_goal(self) -> tuple[bool, dict[str, Any]]: ...


@runtime_checkable
class PerceptionSource(Protocol):
    """Persistent 10-30 Hz 3D perception daemon with anti-occlusion Re-ID and clock sync."""

    def start(self) -> None:
        """Start the background perception loop."""
        ...

    def stop(self) -> None:
        """Stop the background perception loop."""
        ...

    def get_scene_objects(self) -> tuple[list[SceneObject], int]:
        """Return latest tracked 3D scene objects and the perception monotonic_ns timestamp."""
        ...

    def get_snapshot(self, epoch_id: int) -> WorldSnapshot:
        """Assemble a <= 30 ms time-aligned atomic WorldSnapshot."""
        ...

    def register_target_moved_callback(
        self, callback: Callable[[SceneObject, float], None]
    ) -> None:
        """Register callback(obj, displacement_m) invoked when a tracked object jumps significantly."""
        ...


@runtime_checkable
class FlushController(Protocol):
    """Global atomic epoch_id guard, L1/L2/L3 flush FSM, and Tier 2 execution barrier."""

    @property
    def epoch_id(self) -> int:
        """Current monotonically increasing global epoch identifier."""
        ...

    def validate_command(self, cmd: ActionCommand, state: RobotState) -> tuple[bool, str]:
        """Verify epoch match and Tier 2 execution barrier safety constraints."""
        ...

    def trigger_flush(
        self,
        level: FlushLevel,
        reason: str,
        state: RobotState,
        aborted_cmd_ids: Optional[list[str]] = None,
    ) -> FlushEvent:
        """Atomically bump epoch_id, emit FlushEvent, and notify all subscribers."""
        ...

    def check_safety(
        self, state: RobotState, active_cmd: Optional[ActionCommand] = None
    ) -> Optional[FlushEvent]:
        """Inspect force/wrench/residual limits and trigger L1/L2/L3 flush if breached."""
        ...

    def on_flush(self, callback: Callable[[FlushEvent], None]) -> None:
        """Subscribe to FlushEvent notifications (e.g. scheduler abort & context rewrite)."""
        ...


@runtime_checkable
class ContextManager(Protocol):
    """Three-segment KV-cache-friendly Prompt Manager (Static + RCR + Dynamic Tail)."""

    def reset(self, task_instruction: str, primitives_doc: str) -> None:
        """Initialize Section 1 immutable static prefix for a new episode."""
        ...

    def get_static_prefix_hash(self) -> str:
        """Return deterministic hash of Section 1 static prefix (must stay constant across turns)."""
        ...

    def record_command_dispatched(self, cmd: ActionCommand) -> None:
        """Track a newly dispatched command pending settlement or flush."""
        ...

    def record_command_settled(self, result: CommandResult, summary: str = "") -> None:
        """Move a completed command into Section 2 compressed RCR history."""
        ...

    def record_flush(self, event: FlushEvent) -> None:
        """Rewrite aborted/in-flight actions as ABORTED_BY_FLUSH(...) so zero ghost history remains."""
        ...

    def build_messages(
        self,
        snapshot: WorldSnapshot,
        trigger_reason: TriggerReason = "lookahead",
    ) -> list[dict[str, Any]]:
        """Build OpenAI-compatible 3-section chat messages for incremental prefill."""
        ...


@runtime_checkable
class InferenceClient(Protocol):
    """Preemptable asynchronous inference client (vLLM/SGLang or realistic local simulator)."""

    async def generate(
        self,
        messages: list[dict[str, Any]],
        epoch_id: int,
        request_id: str,
        *,
        snapshot: Optional[WorldSnapshot] = None,
        task_instruction: str = "",
    ) -> InferenceResponse:
        """Run a streaming inference request that can be aborted mid-flight."""
        ...

    async def abort_request(self, request_id: str, reason: str = "epoch_changed") -> bool:
        """Cancel an in-flight generation request as quickly as possible."""
        ...

    async def abort_all(self, reason: str = "epoch_changed") -> int:
        """Cancel all currently active generation requests."""
        ...

    def get_ema_latency_ms(self) -> float:
        """Return exponential moving average of non-aborted inference latency in ms."""
        ...


@runtime_checkable
class EventRecorder(Protocol):
    """Unified monotonic_ns timeline recorder for offline multi-stream replay."""

    def record(
        self,
        stream: RecordStream,
        event_type: str,
        epoch_id: int,
        payload: dict[str, Any],
        monotonic_ns: Optional[int] = None,
    ) -> RecordEvent:
        """Append a single timestamped event to the timeline log."""
        ...

    def flush(self) -> None:
        """Flush buffered events to disk."""
        ...

    def close(self) -> None:
        """Flush and close underlying output files."""
        ...

    def get_events(self) -> list[RecordEvent]:
        """Return in-memory events recorded so far."""
        ...
