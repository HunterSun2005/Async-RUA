"""Frozen cross-module data contracts for Async-RUA v1.0 (Phase 0).

All spatial poses use the unified world/arm base frame:
- Positions: metres (x, y, z)
- Quaternions: (qx, qy, qz, qw) unit quaternion
- 7D poses (`eef_pose`, `planned_end_pose`, `actual_eef_pose`): [x, y, z, qx, qy, qz, qw]
- 6D wrenches (`wrench_6d`, `contact_wrench_6d`): [fx, fy, fz, tx, ty, tz] in N and N*m
- Timestamps: `monotonic_ns` from `time.monotonic_ns()` across all concurrent subsystems
"""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional

#: Canonical maximum EEF linear speed (m/s) allowed to enter a T2_BARRIER primitive.
#: Shared single source of truth across HAL, FlushGuard, Primitives, and Scheduler.
TIER2_BARRIER_MAX_SPEED_MPS: float = 0.03

ObjectStatus = Literal["tracked", "occluded", "stale"]
CommandTier = Literal["T0_READONLY", "T1_BLENDABLE", "T2_BARRIER"]
FlushLevel = Literal["L1_SOFT_HOLD", "L2_COMPLIANT_ABORT", "L3_HARD_ESTOP"]
MotionMode = Literal[
    "idle",
    "moving",
    "blending",
    "soft_hold",
    "compliant_retract",
    "estop",
]
CommandStatus = Literal[
    "accepted",
    "blended",
    "completed",
    "aborted",
    "rejected_stale_epoch",
    "rejected_barrier",
    "rejected_estop",
    "rejected_collision",
    "noop",
]
TriggerReason = Literal[
    "initial",
    "lookahead",
    "interrupt_flush",
    "interrupt_target_moved",
    "heartbeat",
    "motion_complete",
    "recovery",
]
RecordStream = Literal[
    "perception",
    "inference",
    "flush",
    "execution",
    "snapshot",
    "scheduler",
    "fault",
]


def now_ns() -> int:
    """Unified monotonic clock in nanoseconds shared across all Async-RUA threads."""
    return time.monotonic_ns()


def make_id(prefix: str) -> str:
    """Generate a compact unique identifier for commands or inference requests."""
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


@dataclass(slots=True)
class SceneObject:
    """Persistent 3D scene table entry maintained by the perception daemon."""

    obj_id: str
    label: str
    pos_xyz: tuple[float, float, float]
    quat_xyzw: tuple[float, float, float, float]
    bbox_xyz: tuple[float, float, float]
    conf: float
    age_ms: int
    status: ObjectStatus
    last_seen_ns: int = 0
    color_rgb: Optional[tuple[float, float, float]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "obj_id": self.obj_id,
            "label": self.label,
            "pos_xyz": [round(v, 4) for v in self.pos_xyz],
            "quat_xyzw": [round(v, 4) for v in self.quat_xyzw],
            "bbox_xyz": [round(v, 4) for v in self.bbox_xyz],
            "conf": round(float(self.conf), 3),
            "age_ms": int(self.age_ms),
            "status": self.status,
            "last_seen_ns": int(self.last_seen_ns),
            "color_rgb": [round(v, 3) for v in self.color_rgb] if self.color_rgb is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SceneObject":
        color = data.get("color_rgb")
        return cls(
            obj_id=str(data["obj_id"]),
            label=str(data["label"]),
            pos_xyz=tuple(float(v) for v in data["pos_xyz"]),  # type: ignore[arg-type]
            quat_xyzw=tuple(float(v) for v in data["quat_xyzw"]),  # type: ignore[arg-type]
            bbox_xyz=tuple(float(v) for v in data["bbox_xyz"]),  # type: ignore[arg-type]
            conf=float(data["conf"]),
            age_ms=int(data["age_ms"]),
            status=data["status"],
            last_seen_ns=int(data.get("last_seen_ns", 0)),
            color_rgb=tuple(float(v) for v in color) if color is not None else None,  # type: ignore[arg-type]
        )


@dataclass(slots=True)
class InFlightStatus:
    """Real-time progress of the currently executing low-level motion primitive."""

    cmd_id: str
    remaining_time_ms: float
    planned_end_pose: list[float]
    eef_speed_mps: float
    name: str = ""
    tier: CommandTier = "T1_BLENDABLE"
    epoch_id: int = 0
    progress: float = 0.0
    started_ns: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "cmd_id": self.cmd_id,
            "name": self.name,
            "tier": self.tier,
            "epoch_id": int(self.epoch_id),
            "remaining_time_ms": round(float(self.remaining_time_ms), 2),
            "planned_end_pose": [round(float(v), 4) for v in self.planned_end_pose],
            "eef_speed_mps": round(float(self.eef_speed_mps), 4),
            "progress": round(float(self.progress), 3),
            "started_ns": int(self.started_ns),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InFlightStatus":
        return cls(
            cmd_id=str(data["cmd_id"]),
            remaining_time_ms=float(data["remaining_time_ms"]),
            planned_end_pose=[float(v) for v in data["planned_end_pose"]],
            eef_speed_mps=float(data["eef_speed_mps"]),
            name=str(data.get("name", "")),
            tier=data.get("tier", "T1_BLENDABLE"),
            epoch_id=int(data.get("epoch_id", 0)),
            progress=float(data.get("progress", 0.0)),
            started_ns=int(data.get("started_ns", 0)),
        )


@dataclass(slots=True)
class CameraCalibration:
    """Pinhole camera model in world frame (camera looks along -z, +y up, matching rua_harness)."""

    name: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    extrinsic_c2w: list[list[float]]  # 4x4 camera-to-world homogeneous transform

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RGBDFrame:
    """Single camera RGB-D reading emitted by simulation/real HAL (never contains GT poses)."""

    cam_name: str
    monotonic_ns: int
    rgb: Any  # np.ndarray (H, W, 3) uint8
    depth: Any  # np.ndarray (H, W) float32 metres along optical axis
    rgb_jpeg: bytes
    calibration: CameraCalibration
    frame_seq: int = 0
    robot_mask: Optional[Any] = None  # np.ndarray (H, W) bool: robot's own pixels


@dataclass(slots=True)
class RobotState:
    """Proprioceptive state sampled by the 200-500 Hz HAL loop."""

    monotonic_ns: int
    eef_pose: list[float]  # [x, y, z, qx, qy, qz, qw]
    eef_vel: list[float]  # [vx, vy, vz, wx, wy, wz]
    eef_speed_mps: float
    gripper_width: float  # metres: 0.0 closed .. 0.08 open
    wrench_6d: list[float]  # [fx, fy, fz, tx, ty, tz]
    joint_pos: list[float] = field(default_factory=list)
    joint_vel: list[float] = field(default_factory=list)
    in_flight_cmd: Optional[InFlightStatus] = None
    is_holding_object: bool = False
    motion_mode: MotionMode = "idle"
    # Paused LIBERO only. Distinct from the monotonic time of the state query.
    force_sample_sim_ns: Optional[int] = None

    def force_norm_n(self) -> float:
        fx, fy, fz = self.wrench_6d[0], self.wrench_6d[1], self.wrench_6d[2]
        return float((fx * fx + fy * fy + fz * fz) ** 0.5)

    def to_dict(self) -> dict[str, Any]:
        return {
            "monotonic_ns": int(self.monotonic_ns),
            "eef_pose": [round(float(v), 4) for v in self.eef_pose],
            "eef_vel": [round(float(v), 4) for v in self.eef_vel],
            "eef_speed_mps": round(float(self.eef_speed_mps), 4),
            "gripper_width": round(float(self.gripper_width), 4),
            "wrench_6d": [round(float(v), 3) for v in self.wrench_6d],
            "in_flight_cmd": self.in_flight_cmd.to_dict() if self.in_flight_cmd else None,
            "is_holding_object": bool(self.is_holding_object),
            "motion_mode": self.motion_mode,
        }


@dataclass(slots=True)
class MultiArmState:
    """Consistent snapshot of the arms and their shared safety state."""

    monotonic_ns: int
    arms: dict[str, RobotState]
    coupled_cmd_id: Optional[str] = None
    coupled_arm_ids: tuple[str, ...] = ()
    min_inter_arm_dist_m: Optional[float] = None
    estop_latched: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "monotonic_ns": self.monotonic_ns,
            "arms": {arm: state.to_dict() for arm, state in self.arms.items()},
            "coupled_cmd_id": self.coupled_cmd_id,
            "coupled_arm_ids": list(self.coupled_arm_ids),
            "min_inter_arm_dist_m": self.min_inter_arm_dist_m,
            "estop_latched": self.estop_latched,
        }


@dataclass(slots=True)
class WorldSnapshot:
    """Time-aligned atomic world snapshot (<= 30 ms multi-modal alignment tolerance)."""

    monotonic_ns: int
    epoch_id: int
    rgb_frames: dict[str, bytes]
    scene_objects: list[SceneObject]
    eef_pose: list[float]
    gripper_width: float
    wrench_6d: list[float]
    in_flight_cmd: Optional[InFlightStatus]
    frame_timestamps_ns: dict[str, int] = field(default_factory=dict)
    max_skew_ms: float = 0.0
    eef_speed_mps: float = 0.0
    is_holding_object: bool = False

    def to_summary_dict(self) -> dict[str, Any]:
        """JSON-serializable summary omitting raw JPEG bytes (for recorder / prompts)."""
        return {
            "monotonic_ns": int(self.monotonic_ns),
            "epoch_id": int(self.epoch_id),
            "cameras": {k: len(v) for k, v in self.rgb_frames.items()},
            "frame_timestamps_ns": {k: int(v) for k, v in self.frame_timestamps_ns.items()},
            "max_skew_ms": round(float(self.max_skew_ms), 2),
            "scene_objects": [obj.to_dict() for obj in self.scene_objects],
            "eef_pose": [round(float(v), 4) for v in self.eef_pose],
            "eef_speed_mps": round(float(self.eef_speed_mps), 4),
            "gripper_width": round(float(self.gripper_width), 4),
            "wrench_6d": [round(float(v), 3) for v in self.wrench_6d],
            "is_holding_object": bool(self.is_holding_object),
            "in_flight_cmd": self.in_flight_cmd.to_dict() if self.in_flight_cmd else None,
        }


@dataclass(slots=True)
class ActionCommand:
    """Tiered safety-aware short primitive command emitted by the LLM policy."""

    cmd_id: str
    epoch_id: int
    tier: CommandTier
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    blend_radius_m: float = 0.0
    stop_on_force_n: float = 8.0
    created_ns: int = field(default_factory=now_ns)
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "cmd_id": self.cmd_id,
            "epoch_id": int(self.epoch_id),
            "tier": self.tier,
            "name": self.name,
            "args": self.args,
            "blend_radius_m": round(float(self.blend_radius_m), 4),
            "stop_on_force_n": round(float(self.stop_on_force_n), 2),
            "created_ns": int(self.created_ns),
            "rationale": self.rationale,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ActionCommand":
        return cls(
            cmd_id=str(data.get("cmd_id") or make_id("cmd")),
            epoch_id=int(data["epoch_id"]),
            tier=data["tier"],
            name=str(data["name"]),
            args=dict(data.get("args") or {}),
            blend_radius_m=float(data.get("blend_radius_m", 0.0)),
            stop_on_force_n=float(data.get("stop_on_force_n", 8.0)),
            created_ns=int(data.get("created_ns") or now_ns()),
            rationale=str(data.get("rationale", "")),
        )


@dataclass(slots=True)
class FlushEvent:
    """Tiered epoch-bump & pipeline flush event (L1 soft hold / L2 compliant abort / L3 e-stop)."""

    old_epoch: int
    new_epoch: int
    level: FlushLevel
    reason: str
    actual_eef_pose: list[float]
    contact_wrench_6d: Optional[list[float]]
    aborted_cmd_ids: list[str]
    monotonic_ns: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "old_epoch": int(self.old_epoch),
            "new_epoch": int(self.new_epoch),
            "level": self.level,
            "reason": self.reason,
            "actual_eef_pose": [round(float(v), 4) for v in self.actual_eef_pose],
            "contact_wrench_6d": (
                [round(float(v), 3) for v in self.contact_wrench_6d]
                if self.contact_wrench_6d is not None
                else None
            ),
            "aborted_cmd_ids": list(self.aborted_cmd_ids),
            "monotonic_ns": int(self.monotonic_ns),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FlushEvent":
        wrench = data.get("contact_wrench_6d")
        return cls(
            old_epoch=int(data["old_epoch"]),
            new_epoch=int(data["new_epoch"]),
            level=data["level"],
            reason=str(data["reason"]),
            actual_eef_pose=[float(v) for v in data["actual_eef_pose"]],
            contact_wrench_6d=[float(v) for v in wrench] if wrench is not None else None,
            aborted_cmd_ids=[str(c) for c in data.get("aborted_cmd_ids", [])],
            monotonic_ns=int(data["monotonic_ns"]),
        )


@dataclass(slots=True)
class CommandResult:
    """Outcome of dispatching or executing an ActionCommand."""

    cmd_id: str
    epoch_id: int
    status: CommandStatus
    message: str = ""
    actual_eef_pose: Optional[list[float]] = None
    duration_ms: float = 0.0
    monotonic_ns: int = field(default_factory=now_ns)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cmd_id": self.cmd_id,
            "epoch_id": int(self.epoch_id),
            "status": self.status,
            "message": self.message,
            "actual_eef_pose": (
                [round(float(v), 4) for v in self.actual_eef_pose]
                if self.actual_eef_pose is not None
                else None
            ),
            "duration_ms": round(float(self.duration_ms), 2),
            "monotonic_ns": int(self.monotonic_ns),
        }


@dataclass(slots=True)
class CoupledMotionResult:
    """Atomic dispatch outcome, including the result for each member command."""

    group_cmd_id: str
    arm_ids: tuple[str, ...]
    epoch_ids: dict[str, int]
    status: CommandStatus
    message: str = ""
    arm_results: dict[str, CommandResult] = field(default_factory=dict)
    duration_ms: float = 0.0
    monotonic_ns: int = field(default_factory=now_ns)

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_cmd_id": self.group_cmd_id,
            "arm_ids": list(self.arm_ids),
            "epoch_ids": dict(self.epoch_ids),
            "status": self.status,
            "message": self.message,
            "arm_results": {arm: result.to_dict() for arm, result in self.arm_results.items()},
            "duration_ms": round(float(self.duration_ms), 2),
            "monotonic_ns": self.monotonic_ns,
        }


@dataclass(slots=True)
class InferenceResponse:
    """Structured response from a preemptable LLM inference engine."""

    request_id: str
    epoch_id: int
    commands: list[ActionCommand]
    raw_text: str
    latency_ms: float
    ttft_ms: float = 0.0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    aborted: bool = False
    abort_reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "epoch_id": int(self.epoch_id),
            "commands": [c.to_dict() for c in self.commands],
            "raw_text": self.raw_text,
            "latency_ms": round(float(self.latency_ms), 2),
            "ttft_ms": round(float(self.ttft_ms), 2),
            "prompt_tokens": int(self.prompt_tokens),
            "cached_tokens": int(self.cached_tokens),
            "completion_tokens": int(self.completion_tokens),
            "aborted": bool(self.aborted),
            "abort_reason": self.abort_reason,
        }


@dataclass(slots=True)
class RecordEvent:
    """Single timestamped record on one of the concurrent execution timelines."""

    monotonic_ns: int
    stream: RecordStream
    event_type: str
    epoch_id: int
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "monotonic_ns": int(self.monotonic_ns),
            "stream": self.stream,
            "event_type": self.event_type,
            "epoch_id": int(self.epoch_id),
            "payload": self.payload,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RecordEvent":
        return cls(
            monotonic_ns=int(data["monotonic_ns"]),
            stream=data["stream"],
            event_type=str(data["event_type"]),
            epoch_id=int(data["epoch_id"]),
            payload=dict(data.get("payload") or {}),
        )


@dataclass(slots=True)
class TaskSpec:
    """Declarative benchmark task specification shared by sim, runner, and verifier."""

    task_id: str
    instruction: str
    objects: list[dict[str, Any]]
    goal: dict[str, Any]
    timeout_s: float = 35.0
    seed: int = 0


@dataclass(slots=True)
class TaskEvalResult:
    """Quantitative metrics captured from a single sync or async benchmark episode."""

    task_id: str
    mode: Literal["sync", "sync_fair", "async_m1", "async_m2"]
    success: bool
    wall_time_s: float
    mean_idle_gap_ms: float
    max_idle_gap_ms: float
    idle_gaps_ms: list[float] = field(default_factory=list)
    total_commands: int = 0
    blended_commands: int = 0
    flush_count: int = 0
    aborted_inferences: int = 0
    prefix_cache_hit_rate: float = 0.0
    record_path: Optional[str] = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
