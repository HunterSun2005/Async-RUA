"""Shared command lifecycle and fixed-step trajectory clock for the mock and FR3."""

from __future__ import annotations

import math
import threading
from abc import ABC, abstractmethod
from concurrent.futures import Future, TimeoutError
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, Mapping, Optional, Sequence, TypeVar

import numpy as np

from async_rua.contracts import (
    ActionCommand,
    CommandResult,
    CommandStatus,
    CoupledMotionResult,
    InFlightStatus,
    MotionMode,
    MultiArmState,
    RobotState,
    make_id,
    now_ns,
)
from .multi_arm_view import MultiArmView


@dataclass
class _ActiveMotion:
    cmd: ActionCommand
    started_ns: int
    seg_start_pos: np.ndarray
    waypoints_tcp: list[np.ndarray]
    target_rot: np.ndarray
    planned_end_pose: list[float]
    phase: Literal["traj", "verify", "pre_grip_settle", "grip", "settle", "wait"] = "traj"
    phase_limit_steps: int = 4
    phase_steps: int = 0
    post_grip: Optional[float] = None
    pre_open: bool = False
    pre_grip_settle_steps: int = 0
    segment_speed_scales: list[float] = field(default_factory=list)
    insert_state: Optional[dict[str, Any]] = None
    seg_idx: int = 0
    seg_progress_steps: int = 0
    segment_steps: list[int] = field(default_factory=list)
    total_est_steps: int = 0
    elapsed_steps: int = 0

    @property
    def seg_total_steps(self) -> int:
        return self.segment_steps[self.seg_idx] if self.phase == "traj" else 0


@dataclass(kw_only=True)
class _Channel:
    arm_id: str
    min_epoch_id: int = 1
    motion_mode: MotionMode = "idle"
    grip_goal: float = 1.0
    active: Optional[_ActiveMotion] = None
    queued_blend: Optional[ActionCommand] = None
    prev_tcp_pos: Optional[np.ndarray] = None
    eef_vel: np.ndarray = field(default_factory=lambda: np.zeros(6))
    latest_state: Optional[RobotState] = None


@dataclass
class _CoupledMotion:
    group_cmd_id: str
    arm_ids: tuple[str, ...]
    epoch_ids: dict[str, int]
    started_ns: int
    allow_close_approach: bool


_C = TypeVar("_C", bound=_Channel)


class _MultiArmControl(ABC, Generic[_C]):
    """One lock serializes dispatch, control ticks and safety responses across arms."""

    def __init__(
        self,
        channels: dict[str, _C],
        default_arm: str,
        control_dt: float,
        speed_mps: float,
        min_inter_arm_dist_m: float,
        close_approach_dist_m: float,
    ) -> None:
        if default_arm not in channels:
            raise KeyError(default_arm)
        self._lock = threading.RLock()
        self._channels = channels
        self._default_arm_id = default_arm
        self._control_dt = control_dt
        self._step_distance = control_dt * speed_mps
        self.min_inter_arm_dist_m = min_inter_arm_dist_m
        self.close_approach_dist_m = close_approach_dist_m
        self._last_distance: Optional[float] = None
        self._estop_latched = False
        self._coupled_group: Optional[_CoupledMotion] = None
        self._commands: dict[str, Future[CommandResult]] = {}

    @property
    def arm_ids(self) -> tuple[str, ...]:
        return tuple(self._channels)

    @property
    def default_arm_id(self) -> str:
        return self._default_arm_id

    def arm_view(self, arm_id: str, *, owns_parent: bool = False) -> MultiArmView:
        return MultiArmView(self, arm_id, owns_parent=owns_parent)

    @abstractmethod
    def _plan_motion_locked(self, ch: _C, cmd: ActionCommand, ts: int) -> _ActiveMotion:
        """Construct a plan without altering the arm or its command queue."""

    @abstractmethod
    def _measured_tip(self, arm_id: str) -> tuple[np.ndarray, np.ndarray]: ...

    @abstractmethod
    def _inter_arm_distance(self) -> Optional[float]: ...

    @abstractmethod
    def _build_state_locked(self, ch: _C, ts: int) -> RobotState: ...

    @abstractmethod
    def _apply_control_locked(self, ch: _C, goal: Optional[np.ndarray]) -> None: ...

    def _park_locked(self, ch: _C) -> None:
        ch.eef_vel.fill(0)

    def _clamp_tcp(self, arm_id: str, xyz: np.ndarray) -> np.ndarray:
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError("Expected a finite XYZ position")
        return xyz.copy()

    def _flight(self, ch: _C) -> Optional[InFlightStatus]:
        plan = ch.active
        if plan is None:
            return None
        return InFlightStatus(
            cmd_id=plan.cmd.cmd_id,
            name=plan.cmd.name,
            tier=plan.cmd.tier,
            epoch_id=plan.cmd.epoch_id,
            started_ns=plan.started_ns,
            remaining_time_ms=max(0.0, (plan.total_est_steps - plan.elapsed_steps) * self._control_dt * 1000),
            progress=min(1.0, plan.elapsed_steps / max(1, plan.total_est_steps)),
            planned_end_pose=list(plan.planned_end_pose),
            eef_speed_mps=float(np.linalg.norm(ch.eef_vel[:3])),
        )

    def get_arm_state(self, arm_id: str) -> RobotState:
        with self._lock:
            ch = self._channels[arm_id]
            if ch.latest_state is None:
                ch.latest_state = self._build_state_locked(ch, now_ns())
            return deepcopy(ch.latest_state)

    def get_state(self) -> RobotState:
        return self.get_arm_state(self.default_arm_id)

    def get_arm_states(self) -> dict[str, RobotState]:
        with self._lock:
            return {arm: self.get_arm_state(arm) for arm in self.arm_ids}

    def get_multi_arm_state(self) -> MultiArmState:
        with self._lock:
            group = self._coupled_group
            return MultiArmState(
                now_ns(),
                self.get_arm_states(),
                group.group_cmd_id if group else None,
                group.arm_ids if group else (),
                self._last_distance,
                self._estop_latched,
            )

    def get_arm_min_epoch(self, arm_id: str) -> int:
        with self._lock:
            return self._channels[arm_id].min_epoch_id

    @property
    def min_epoch_id(self) -> int:
        return self.get_arm_min_epoch(self.default_arm_id)

    def bump_arm_min_epoch(self, arm_id: str, new_epoch: int) -> int:
        with self._lock:
            ch = self._channels[arm_id]
            self.reset_arm_min_epoch(arm_id, max(ch.min_epoch_id, int(new_epoch)))
            return ch.min_epoch_id

    def bump_min_epoch(self, new_epoch: int) -> int:
        return self.bump_arm_min_epoch(self.default_arm_id, new_epoch)

    def reset_arm_min_epoch(self, arm_id: str, epoch: int = 1) -> None:
        with self._lock:
            ch = self._channels[arm_id]
            ch.min_epoch_id = max(1, int(epoch))
            if ch.queued_blend and ch.queued_blend.epoch_id < ch.min_epoch_id:
                self._abort_queued_locked(ch, "stale_epoch")

    def reset_min_epoch(self, epoch: int = 1) -> None:
        self.reset_arm_min_epoch(self.default_arm_id, epoch)

    def _align_plans(self, plans: Sequence[_ActiveMotion]) -> None:
        """Give each segment a common clock, then align grip/settle and stationary plans."""
        moving = [p for p in plans if p.phase == "traj"]
        count = max((len(p.waypoints_tcp) for p in moving), default=0)
        durations = [2] * count
        for p in moving:
            # Split a direct move when its partner has an intermediate clearance waypoint.
            if len(p.waypoints_tcp) < count:
                p.waypoints_tcp = list(np.linspace(p.seg_start_pos, p.waypoints_tcp[-1], count + 1)[1:])
            prev = p.seg_start_pos
            for i, target in enumerate(p.waypoints_tcp):
                scale = p.segment_speed_scales[i] if i < len(p.segment_speed_scales) else 1.0
                step_dist = max(1e-6, self._step_distance * max(0.05, float(scale)))
                durations[i] = max(durations[i], math.ceil(np.linalg.norm(target - prev) / step_dist))
                prev = target
        travel = sum(durations)
        total = max(p.phase_limit_steps + (travel if p.phase == "traj" else 0) for p in plans)
        for p in plans:
            p.segment_steps = durations
            p.total_est_steps = total
            p.phase_limit_steps = total - travel if p.phase == "traj" else total

    def _activate(self, ch: _C, plan: _ActiveMotion) -> None:
        ch.active = plan
        ch.motion_mode = "moving"
        ch.latest_state = None
        if plan.pre_open or plan.cmd.name == "release":
            ch.grip_goal = 1.0

    def _is_coupled(self, arm_id: str) -> bool:
        return self._coupled_group is not None and arm_id in self._coupled_group.arm_ids

    def _should_blend_now_locked(self, ch: _C) -> bool:
        plan = ch.active
        if not plan or plan.cmd.tier != "T1_BLENDABLE" or plan.phase != "traj":
            return False
        tip, _ = self._measured_tip(ch.arm_id)
        return (plan.total_est_steps - plan.elapsed_steps) * self._control_dt <= 0.240 or np.linalg.norm(
            tip - plan.waypoints_tcp[-1]
        ) <= max(plan.cmd.blend_radius_m, 0.025)

    def _check_ids(self, ids: Sequence[str]) -> None:
        if len(set(ids)) != len(ids) or any(i in self._commands and not self._commands[i].done() for i in ids):
            raise ValueError("Command and group IDs must be distinct while in flight")

    def _resolve(self, result: CommandResult) -> CommandResult:
        self._commands[result.cmd_id].set_result(result)
        return result

    def send_motion(self, cmd: ActionCommand) -> CommandResult:
        return self.send_arm_motion((cmd.args or {}).get("arm", self.default_arm_id), cmd)

    def send_arm_motion(self, arm_id: str, cmd: ActionCommand) -> CommandResult:
        with self._lock:
            ch = self._channels[arm_id]
            self._check_ids([cmd.cmd_id])
            pose = self.get_arm_state(arm_id).eef_pose
            ts = now_ns()

            def result(status: CommandStatus, message: str) -> CommandResult:
                return CommandResult(cmd.cmd_id, cmd.epoch_id, status, message, pose, monotonic_ns=ts)

            if self._estop_latched:
                immediate = result("rejected_estop", "estop latched")
            elif cmd.epoch_id < ch.min_epoch_id:
                immediate = result("rejected_stale_epoch", "stale epoch")
            elif cmd.name in ("keep_going", "done"):
                immediate = result("noop", "noop")
            elif self._is_coupled(arm_id):
                immediate = result("rejected_barrier", "coupled motion active")
            else:
                immediate = None
            if immediate is not None:
                self._commands[cmd.cmd_id] = Future()
                return self._resolve(immediate)

            plan = self._plan_motion_locked(ch, cmd, ts)
            self._align_plans([plan])
            self._commands[cmd.cmd_id] = Future()
            prev = ch.active
            blend = prev is not None and prev.cmd.tier == cmd.tier == "T1_BLENDABLE"
            self._abort_queued_locked(ch, f"replaced_by:{cmd.cmd_id}")
            if blend and not self._should_blend_now_locked(ch):
                ch.queued_blend = cmd
                return result("blended", "queued_for_corner_blend")
            if prev:
                message = f"blended_into:{cmd.cmd_id}" if blend else f"transitioned_to:{cmd.name}"
                self._finish_locked(ch, "completed", message, park=not blend)
            self._activate(ch, plan)
            if prev and blend:
                return result("blended", f"blended_from:{prev.cmd.cmd_id}")
            return result("accepted", f"{cmd.name} executing")

    def send_coupled_motion(
        self,
        arm_cmds: Mapping[str, ActionCommand],
        *,
        group_cmd_id: Optional[str] = None,
        allow_close_approach: bool = False,
    ) -> CoupledMotionResult:
        with self._lock:
            if not arm_cmds:
                raise ValueError("A coupled motion needs at least one arm")
            arms = tuple(arm_cmds)
            group_id = group_cmd_id or make_id("group")
            epochs = {arm: cmd.epoch_id for arm, cmd in arm_cmds.items()}
            self._check_ids([group_id, *(c.cmd_id for c in arm_cmds.values())])
            channels = {arm: self._channels[arm] for arm in arms}
            ts = now_ns()
            status: CommandStatus = "accepted"
            message = "coupled motion executing"
            if self._estop_latched:
                status, message = "rejected_estop", "estop latched"
            elif any(epochs[a] < ch.min_epoch_id for a, ch in channels.items()):
                status, message = "rejected_stale_epoch", "stale epoch"
            elif self._coupled_group:
                status, message = "rejected_barrier", "coupled motion active"
            else:
                # Complete all planning before preempting even the first arm.
                plans = {a: self._plan_motion_locked(ch, arm_cmds[a], ts) for a, ch in channels.items()}
                self._align_plans(list(plans.values()))
                for arm, ch in channels.items():
                    self._abort_channel_locked(ch, f"superseded_by:{group_id}")
                    self._activate(ch, plans[arm])
                self._coupled_group = _CoupledMotion(group_id, arms, epochs, ts, allow_close_approach)

            self._commands[group_id] = Future()
            results = {}
            for arm, cmd in arm_cmds.items():
                self._commands[cmd.cmd_id] = Future()
                results[arm] = CommandResult(cmd.cmd_id, cmd.epoch_id, status, message, monotonic_ns=ts)
                if status != "accepted":
                    self._resolve(results[arm])
            if status != "accepted":
                self._resolve(CommandResult(group_id, max(epochs.values()), status, message, monotonic_ns=ts))
            return CoupledMotionResult(group_id, arms, dict(epochs), status, message, results, monotonic_ns=ts)

    def wait_for_cmd(self, cmd_id: str, timeout_s: float = 10.0) -> CommandResult:
        with self._lock:
            future = self._commands.get(cmd_id)
        if future:
            try:
                return future.result(timeout=timeout_s)
            except TimeoutError:
                pass
        return CommandResult(cmd_id, self.min_epoch_id, "aborted", "pending_or_unknown")

    def retarget(self, cmd_id: str, new_target_xyz: Sequence[float]) -> bool:
        return self.retarget_arm(self.default_arm_id, cmd_id, new_target_xyz)

    def retarget_arm(self, arm_id: str, cmd_id: str, new_target_xyz: Sequence[float]) -> bool:
        with self._lock:
            ch = self._channels[arm_id]
            plan = ch.active
            if (
                not plan
                or plan.cmd.cmd_id != cmd_id
                or plan.cmd.tier != "T1_BLENDABLE"
                or plan.phase != "traj"
                or self._estop_latched
                or self._is_coupled(arm_id)
            ):
                return False
            try:
                target = self._clamp_tcp(arm_id, np.asarray(new_target_xyz, dtype=float))
            except (ValueError, TypeError):
                return False
            if np.linalg.norm(target - plan.waypoints_tcp[-1]) > 0.05:
                return False
            plan.waypoints_tcp[-1] = target
            plan.planned_end_pose[:3] = target.tolist()
            plan.waypoints_tcp = plan.waypoints_tcp[plan.seg_idx :]
            plan.seg_start_pos = self._measured_tip(arm_id)[0].copy()
            plan.seg_idx = plan.seg_progress_steps = 0
            self._align_plans([plan])
            plan.total_est_steps += plan.elapsed_steps
            ch.latest_state = None
            return True

    def _finish_locked(self, ch: _C, status: CommandStatus, message: str, *, park: bool = True) -> None:
        plan = ch.active
        if plan is None:
            return
        pose = self._build_state_locked(ch, now_ns()).eef_pose
        ch.active = None
        ch.motion_mode = "idle"
        ch.latest_state = None
        if park:
            self._park_locked(ch)
        self._resolve(
            CommandResult(
                plan.cmd.cmd_id,
                plan.cmd.epoch_id,
                status,
                message,
                pose,
                duration_ms=(now_ns() - plan.started_ns) / 1e6,
            )
        )

    def _finish_group_locked(self, status: CommandStatus, message: str) -> None:
        group = self._coupled_group
        if group is None:
            return
        for arm in group.arm_ids:
            self._finish_locked(self._channels[arm], status, message)
        self._coupled_group = None
        self._resolve(
            CommandResult(
                group.group_cmd_id,
                max(group.epoch_ids.values()),
                status,
                message,
                duration_ms=(now_ns() - group.started_ns) / 1e6,
            )
        )

    def _abort_queued_locked(self, ch: _C, reason: str) -> None:
        cmd = ch.queued_blend
        if cmd:
            ch.queued_blend = None
            self._resolve(CommandResult(cmd.cmd_id, cmd.epoch_id, "aborted", reason))

    def _abort_channel_locked(self, ch: _C, reason: str) -> None:
        self._finish_locked(ch, "aborted", reason)
        self._abort_queued_locked(ch, reason)

    def _abort_all_locked(self, reason: str) -> None:
        self._finish_group_locked("aborted", reason)
        for ch in self._channels.values():
            self._abort_channel_locked(ch, reason)

    def _launch_queued_locked(self, ch: _C) -> None:
        cmd = ch.queued_blend
        if cmd is None:
            return
        ch.queued_blend = None
        self._finish_locked(ch, "completed", f"blended_into:{cmd.cmd_id}", park=False)
        plan = self._plan_motion_locked(ch, cmd, now_ns())
        self._align_plans([plan])
        self._activate(ch, plan)

    def _advance_control_locked(self) -> None:
        """Issue all targets before either arm advances in the simulator."""
        for ch in self._channels.values():
            if ch.queued_blend and self._should_blend_now_locked(ch):
                self._launch_queued_locked(ch)
            p = ch.active
            goal = None
            if p is not None:
                p.elapsed_steps += 1
                if p.phase == "traj":
                    p.seg_progress_steps += 1
                    t = p.seg_progress_steps / p.seg_total_steps
                    s = t**3 * (10 - 15 * t + 6 * t * t)  # minimum jerk
                    target = p.waypoints_tcp[p.seg_idx]
                    goal = p.seg_start_pos + s * (target - p.seg_start_pos)
                else:
                    p.phase_steps += 1
            self._apply_control_locked(ch, goal)

    def _on_traj_finished_locked(self, ch: _C, p: _ActiveMotion) -> bool:
        """Optional hook when trajectory waypoints finish; return True if phase transition handled."""
        return False

    def _on_verify_finished_locked(self, ch: _C, p: _ActiveMotion) -> None:
        """Optional hook when a 'verify' dwell completes."""
        p.phase = "settle"
        p.phase_steps = 0

    def _complete_tick_locked(self) -> None:
        """Check measured separation before publishing any successful completions."""
        for ch in self._channels.values():
            tip, _ = self._measured_tip(ch.arm_id)
            if ch.prev_tcp_pos is not None:
                ch.eef_vel[:3] = (tip - ch.prev_tcp_pos) / self._control_dt
            ch.prev_tcp_pos = tip.copy()
            ch.latest_state = None

        previous, distance = self._last_distance, self._inter_arm_distance()
        self._last_distance = distance
        group = self._coupled_group
        threshold = self.close_approach_dist_m if group and group.allow_close_approach else self.min_inter_arm_dist_m
        if (
            distance is not None
            and distance < threshold
            and (distance < 0.85 * threshold or (previous is not None and distance < previous))
        ):
            moving = [ch for ch in self._channels.values() if ch.active]
            reason = "inter_arm_collision_guard"
            self._finish_group_locked("aborted", reason)
            for ch in moving:
                self._abort_channel_locked(ch, reason)
                ch.motion_mode = "soft_hold"
            return

        for ch in self._channels.values():
            p = ch.active
            if p is None:
                continue
            if p.phase == "traj" and p.seg_progress_steps >= p.seg_total_steps:
                p.seg_idx += 1
                p.seg_progress_steps = 0
                p.seg_start_pos = ch.prev_tcp_pos.copy()
                if p.seg_idx == len(p.waypoints_tcp):
                    if self._on_traj_finished_locked(ch, p):
                        continue
                    if p.post_grip is not None and p.pre_grip_settle_steps > 0:
                        p.phase = "pre_grip_settle"
                        p.phase_steps = 0
                    else:
                        p.phase = "settle" if p.post_grip is None else "grip"
                        p.phase_steps = 0
                        if p.post_grip is not None:
                            ch.grip_goal = p.post_grip
            elif p.phase == "pre_grip_settle" and p.phase_steps >= p.pre_grip_settle_steps:
                p.phase = "grip"
                p.phase_steps = 0
                if p.post_grip is not None:
                    ch.grip_goal = p.post_grip
            elif p.phase == "verify" and p.phase_steps >= p.phase_limit_steps:
                self._on_verify_finished_locked(ch, p)
            elif p.phase not in ("traj", "verify", "pre_grip_settle") and p.phase_steps >= p.phase_limit_steps:
                if not self._is_coupled(ch.arm_id):
                    self._finish_locked(ch, "completed", "motion complete")
                    self._launch_queued_locked(ch)

        if group and all(
            (p := self._channels[a].active) is not None
            and p.phase not in ("traj", "verify", "pre_grip_settle")
            and p.phase_steps >= p.phase_limit_steps
            for a in group.arm_ids
        ):
            self._finish_group_locked("completed", "coupled motion complete")

    def soft_hold(self, reason: str = "") -> RobotState:
        return self.soft_hold_arm(self.default_arm_id, reason)

    def soft_hold_arm(self, arm_id: str, reason: str = "") -> RobotState:
        return self._flush_locked(arm_id, f"soft_hold:{reason}", None)

    def compliant_retract(self, distance_m: float = 0.05, reason: str = "") -> RobotState:
        return self.compliant_retract_arm(self.default_arm_id, distance_m, reason)

    def compliant_retract_arm(self, arm_id: str, distance_m: float = 0.05, reason: str = "") -> RobotState:
        return self._flush_locked(arm_id, f"compliant_retract:{reason}", abs(distance_m))

    def _flush_locked(self, arm_id: str, reason: str, distance_m: Optional[float]) -> RobotState:
        with self._lock:
            if self._estop_latched:
                return self.get_arm_state(arm_id)
            group = self._coupled_group
            arms = (arm_id,)
            if group and arm_id in group.arm_ids:
                arms = group.arm_ids
                for arm in arms:
                    # EpochFlushGuard may have advanced the initiating arm already.
                    self.bump_arm_min_epoch(arm, group.epoch_ids[arm] + 1)
                self._finish_group_locked("aborted", reason)
            for arm in arms:
                ch = self._channels[arm]
                self._abort_channel_locked(ch, reason)
                self._park_locked(ch)
                ch.motion_mode = "soft_hold"
                ch.latest_state = None
                if distance_m is not None:
                    self._retract_locked(ch, distance_m)
            return self.get_arm_state(arm_id)

    def _retract_locked(self, ch: _C, distance_m: float) -> None:
        tip, _ = self._measured_tip(ch.arm_id)
        cmd = ActionCommand(
            make_id("retract"),
            ch.min_epoch_id,
            "T1_BLENDABLE",
            "move_to",
            {"target_xyz": (tip + [0, 0, distance_m]).tolist()},
        )
        self.send_arm_motion(ch.arm_id, cmd)
        ch.motion_mode = "compliant_retract"

    def hard_estop(self, reason: str = "") -> RobotState:
        with self._lock:
            self._estop_latched = True
            self._abort_all_locked(f"hard_estop:{reason}")
            for ch in self._channels.values():
                self._park_locked(ch)
                ch.motion_mode = "estop"
                ch.latest_state = None
            return self.get_state()
