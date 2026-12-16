"""Lightweight deterministic Mock implementations of all Phase 0 Protocols.

Allows every Swarm worker (`sim-hal`, `perception`, `safety-flush`, `inference-sched`,
`verifier`) to unit-test its own module cleanly without importing unfinished sibling packages.
"""

from __future__ import annotations

import asyncio
import hashlib
from typing import Any, Callable, Optional

import numpy as np

from .types import (
    ActionCommand,
    CameraCalibration,
    CommandResult,
    FlushEvent,
    FlushLevel,
    InFlightStatus,
    InferenceResponse,
    RGBDFrame,
    RecordEvent,
    RecordStream,
    RobotState,
    SceneObject,
    TaskSpec,
    TriggerReason,
    WorldSnapshot,
    make_id,
    now_ns,
)


def _dummy_jpeg() -> bytes:
    # Minimal valid-looking placeholder bytes for unit tests.
    return b"\xff\xd8\xff\xe0MOCK_JPEG\xff\xd9"


class MockRobotHAL:
    """In-memory RobotHAL mock satisfying `interfaces.RobotHAL`."""

    def __init__(self) -> None:
        self.running = False
        self.eef_pose = [0.35, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0]
        self.gripper_width = 0.08
        self.wrench_6d = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.motion_mode: Any = "idle"
        self.in_flight: Optional[InFlightStatus] = None
        self.dispatched: list[ActionCommand] = []
        self.goal_reached = False

    def start(self) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False

    def reset(self, task_spec: Optional[TaskSpec] = None) -> RobotState:
        self.eef_pose = [0.35, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0]
        self.gripper_width = 0.08
        self.wrench_6d = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.motion_mode = "idle"
        self.in_flight = None
        self.dispatched.clear()
        self.goal_reached = False
        return self.get_state()

    def get_state(self) -> RobotState:
        return RobotState(
            monotonic_ns=now_ns(),
            eef_pose=list(self.eef_pose),
            eef_vel=[0.0] * 6,
            eef_speed_mps=0.0 if self.in_flight is None else self.in_flight.eef_speed_mps,
            gripper_width=self.gripper_width,
            wrench_6d=list(self.wrench_6d),
            in_flight_cmd=self.in_flight,
            motion_mode=self.motion_mode,
        )

    def get_rgbd_frames(self) -> dict[str, RGBDFrame]:
        ts = now_ns()
        cal = CameraCalibration(
            name="agentview",
            width=64,
            height=64,
            fx=60.0,
            fy=60.0,
            cx=31.5,
            cy=31.5,
            extrinsic_c2w=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]],
        )
        return {
            "agentview": RGBDFrame(
                cam_name="agentview",
                monotonic_ns=ts,
                rgb=np.zeros((64, 64, 3), dtype=np.uint8),
                depth=np.ones((64, 64), dtype=np.float32),
                rgb_jpeg=_dummy_jpeg(),
                calibration=cal,
            )
        }

    def send_motion(self, cmd: ActionCommand) -> CommandResult:
        self.dispatched.append(cmd)
        if cmd.name in ("keep_going", "wait"):
            return CommandResult(cmd_id=cmd.cmd_id, epoch_id=cmd.epoch_id, status="noop")
        if "target_xyz" in cmd.args:
            tx, ty, tz = cmd.args["target_xyz"]
            self.eef_pose[0], self.eef_pose[1], self.eef_pose[2] = float(tx), float(ty), float(tz)
        if cmd.name == "grasp":
            self.gripper_width = 0.02
        elif cmd.name == "release":
            self.gripper_width = 0.08
        return CommandResult(
            cmd_id=cmd.cmd_id,
            epoch_id=cmd.epoch_id,
            status="accepted",
            actual_eef_pose=list(self.eef_pose),
        )

    def wait_for_cmd(self, cmd_id: str, timeout_s: float = 10.0) -> CommandResult:
        return CommandResult(
            cmd_id=cmd_id,
            epoch_id=0,
            status="completed",
            actual_eef_pose=list(self.eef_pose),
        )

    def soft_hold(self, reason: str = "") -> RobotState:
        self.motion_mode = "soft_hold"
        self.in_flight = None
        return self.get_state()

    def compliant_retract(self, distance_m: float = 0.05, reason: str = "") -> RobotState:
        self.motion_mode = "compliant_retract"
        self.eef_pose[2] += distance_m
        self.in_flight = None
        return self.get_state()

    def hard_estop(self, reason: str = "") -> RobotState:
        self.motion_mode = "estop"
        self.in_flight = None
        return self.get_state()

    def check_goal(self) -> tuple[bool, dict[str, Any]]:
        return self.goal_reached, {"mock": True}


class MockPerceptionSource:
    """In-memory PerceptionSource mock satisfying `interfaces.PerceptionSource`."""

    def __init__(self, objects: Optional[list[SceneObject]] = None) -> None:
        self.running = False
        self.objects = objects or [
            SceneObject(
                obj_id="track_red_cube_1",
                label="red_cube",
                pos_xyz=(0.45, 0.05, 0.03),
                quat_xyzw=(0.0, 0.0, 0.0, 1.0),
                bbox_xyz=(0.05, 0.05, 0.05),
                conf=0.95,
                age_ms=10,
                status="tracked",
                last_seen_ns=now_ns(),
            )
        ]
        self._callbacks: list[Callable[[SceneObject, float], None]] = []

    def start(self) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False

    def get_scene_objects(self) -> tuple[list[SceneObject], int]:
        return list(self.objects), now_ns()

    def get_snapshot(self, epoch_id: int) -> WorldSnapshot:
        ts = now_ns()
        return WorldSnapshot(
            monotonic_ns=ts,
            epoch_id=epoch_id,
            rgb_frames={"agentview": _dummy_jpeg(), "wrist": _dummy_jpeg()},
            scene_objects=list(self.objects),
            eef_pose=[0.35, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0],
            gripper_width=0.08,
            wrench_6d=[0.0] * 6,
            in_flight_cmd=None,
            frame_timestamps_ns={"agentview": ts, "wrist": ts},
            max_skew_ms=0.0,
            eef_speed_mps=0.0,
        )

    def register_target_moved_callback(
        self, callback: Callable[[SceneObject, float], None]
    ) -> None:
        self._callbacks.append(callback)


class MockFlushController:
    """In-memory FlushController mock satisfying `interfaces.FlushController`."""

    def __init__(self, initial_epoch: int = 1) -> None:
        self._epoch_id = initial_epoch
        self._callbacks: list[Callable[[FlushEvent], None]] = []
        self.events: list[FlushEvent] = []

    @property
    def epoch_id(self) -> int:
        return self._epoch_id

    def validate_command(self, cmd: ActionCommand, state: RobotState) -> tuple[bool, str]:
        if cmd.epoch_id != self._epoch_id:
            return False, f"stale epoch {cmd.epoch_id} != {self._epoch_id}"
        return True, "ok"

    def trigger_flush(
        self,
        level: FlushLevel,
        reason: str,
        state: RobotState,
        aborted_cmd_ids: Optional[list[str]] = None,
    ) -> FlushEvent:
        old_epoch = self._epoch_id
        self._epoch_id += 1
        evt = FlushEvent(
            old_epoch=old_epoch,
            new_epoch=self._epoch_id,
            level=level,
            reason=reason,
            actual_eef_pose=list(state.eef_pose),
            contact_wrench_6d=list(state.wrench_6d),
            aborted_cmd_ids=list(aborted_cmd_ids or []),
            monotonic_ns=now_ns(),
        )
        self.events.append(evt)
        for cb in self._callbacks:
            cb(evt)
        return evt

    def check_safety(
        self, state: RobotState, active_cmd: Optional[ActionCommand] = None
    ) -> Optional[FlushEvent]:
        limit = active_cmd.stop_on_force_n if active_cmd else 10.0
        if state.force_norm_n() > limit:
            return self.trigger_flush("L2_COMPLIANT_ABORT", "force_limit_exceeded", state)
        return None

    def on_flush(self, callback: Callable[[FlushEvent], None]) -> None:
        self._callbacks.append(callback)


class MockContextManager:
    """In-memory ContextManager mock satisfying `interfaces.ContextManager`."""

    def __init__(self) -> None:
        self._system = ""
        self._history: list[str] = []

    def reset(self, task_instruction: str, primitives_doc: str) -> None:
        self._system = f"TASK: {task_instruction}\nPRIMITIVES:\n{primitives_doc}"
        self._history.clear()

    def get_static_prefix_hash(self) -> str:
        return hashlib.sha256(self._system.encode("utf-8")).hexdigest()

    def record_command_dispatched(self, cmd: ActionCommand) -> None:
        self._history.append(f"DISPATCHED {cmd.cmd_id} {cmd.name}")

    def record_command_settled(self, result: CommandResult, summary: str = "") -> None:
        self._history.append(f"SETTLED {result.cmd_id} {result.status} {summary}".strip())

    def record_flush(self, event: FlushEvent) -> None:
        self._history.append(
            f"ABORTED_BY_FLUSH(reason={event.reason}, actual_pose={event.actual_eef_pose})"
        )

    def build_messages(
        self,
        snapshot: WorldSnapshot,
        trigger_reason: TriggerReason = "lookahead",
    ) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": self._system},
            {"role": "assistant", "content": "\n".join(self._history) or "(empty)"},
            {
                "role": "user",
                "content": f"trigger={trigger_reason} epoch={snapshot.epoch_id} objects={len(snapshot.scene_objects)}",
            },
        ]


class MockInferenceClient:
    """In-memory InferenceClient mock satisfying `interfaces.InferenceClient`."""

    def __init__(self, latency_ms: float = 50.0) -> None:
        self.latency_ms = latency_ms
        self._aborted: set[str] = set()

    async def generate(
        self,
        messages: list[dict[str, Any]],
        epoch_id: int,
        request_id: str,
        *,
        snapshot: Optional[WorldSnapshot] = None,
        task_instruction: str = "",
    ) -> InferenceResponse:
        await asyncio.sleep(self.latency_ms / 1000.0)
        if request_id in self._aborted:
            return InferenceResponse(
                request_id=request_id,
                epoch_id=epoch_id,
                commands=[],
                raw_text="",
                latency_ms=self.latency_ms,
                aborted=True,
                abort_reason="aborted",
            )
        cmd = ActionCommand(
            cmd_id=make_id("cmd"),
            epoch_id=epoch_id,
            tier="T0_READONLY",
            name="keep_going",
        )
        return InferenceResponse(
            request_id=request_id,
            epoch_id=epoch_id,
            commands=[cmd],
            raw_text='{"name":"keep_going"}',
            latency_ms=self.latency_ms,
            prompt_tokens=100,
            cached_tokens=80,
            completion_tokens=12,
        )

    async def abort_request(self, request_id: str, reason: str = "epoch_changed") -> bool:
        self._aborted.add(request_id)
        return True

    async def abort_all(self, reason: str = "epoch_changed") -> int:
        return 0

    def get_ema_latency_ms(self) -> float:
        return self.latency_ms


class MockEventRecorder:
    """In-memory EventRecorder mock satisfying `interfaces.EventRecorder`."""

    def __init__(self) -> None:
        self._events: list[RecordEvent] = []

    def record(
        self,
        stream: RecordStream,
        event_type: str,
        epoch_id: int,
        payload: dict[str, Any],
        monotonic_ns: Optional[int] = None,
    ) -> RecordEvent:
        evt = RecordEvent(
            monotonic_ns=now_ns() if monotonic_ns is None else monotonic_ns,
            stream=stream,
            event_type=event_type,
            epoch_id=epoch_id,
            payload=dict(payload),
        )
        self._events.append(evt)
        return evt

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass

    def get_events(self) -> list[RecordEvent]:
        return list(self._events)
