"""3W-specific motion and milestone handling on the shared FR3 physics clock."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from async_rua.contracts import ActionCommand, CommandResult, RGBDFrame, RobotState, TaskSpec, make_id
from async_rua.sim_wallclock import MultiArmView
from async_rua.sim_wallclock._multi_arm_control import _ActiveMotion
from async_rua.sim_wallclock.fr3_workcell_adapter import Fr3WorkcellWallClockHAL, _ArmChannel


@dataclass(kw_only=True)
class _StagedMotion(_ActiveMotion):
    """Keep rotation state with the command through blending and cancellation."""

    start_rot: np.ndarray
    slerp: Slerp = field(init=False)

    def __post_init__(self) -> None:
        self.start_rotation(self.start_rot)

    def start_rotation(self, rot: np.ndarray) -> None:
        self.start_rot = rot.copy()
        rotations = Rotation.from_matrix(np.stack([self.start_rot, self.target_rot]))
        self.slerp = Slerp([0, 1], rotations)


def _step_count(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("Expected a nonnegative integer step count")
    return value


class Experimental3WMultiArmHAL(Fr3WorkcellWallClockHAL):
    def __init__(self, *, render_all_wrists: bool = True, **kwargs: Any) -> None:
        super().__init__(render_all_wrists=render_all_wrists, **kwargs)
        self._task = None
        self._latest_progress: dict[str, Any] = {}
        self._stage_goal_fn: Callable[[dict], bool] | None = None
        self._pressed_hold = False
        self.cover_grasp_tcp_left_base: tuple[float, float, float] | None = None
        self.stage_steps: dict[str, int] = {}
        self._frame_ready = threading.Condition(self._frame_lock)
        self._rendered_step = -1

    def _reset_channels_locked(self) -> None:
        # Workcell imports only become available on simulator initialization.
        import task_3w_seal

        super()._reset_channels_locked()
        self._task = task_3w_seal
        self._pressed_hold = False
        self.cover_grasp_tcp_left_base = None
        self.stage_steps.clear()
        self._rendered_step = -1
        # The parent calls this hook once after mj_forward and command completion,
        # still under the control lock. Reuse that pass over the contacts.
        self._task_metrics_fn = self._update_progress
        self._update_progress(self._env.model, self._env.data)

    def _update_progress(self, model, data) -> dict[str, Any]:
        metrics = self._task.update_progress(model, data)
        index = self._task.STAGES.index(metrics["stage"])
        self._latest_progress = dict(metrics, stage_idx=index)
        if self.cover_grasp_tcp_left_base is None and metrics.get("cover_held"):
            tip_lb, _ = self._measured_tip("left", "left_base")
            self.cover_grasp_tcp_left_base = (float(tip_lb[0]), float(tip_lb[1]), float(tip_lb[2]))
        # Several consecutive official milestones can be reached on a single tick.
        for stage in self._task.STAGES[: index + 1]:
            self.stage_steps.setdefault(stage, self._steps)
        if self._stage_goal_fn is not None:
            self._stage_goal_locked()
        return metrics

    @property
    def progress(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._latest_progress, steps=self._steps, min_inter_arm_dist_m=self._last_distance)

    def is_seal_success(self) -> bool:
        with self._lock:
            return bool(self._task and self._task.seal_success(self._env.model, self._env.data))

    def set_stage_goal_fn(self, fn: Callable[[dict], bool] | None) -> None:
        with self._lock:
            self._stage_goal_fn = fn
            self._pressed_hold = False

    def _stage_goal_locked(self) -> bool:
        if self._stage_goal_fn is None:
            return self.is_seal_success()
        m = self._latest_progress
        reached = bool(self._stage_goal_fn(m.copy()))
        if (
            reached
            and not self._pressed_hold
            and m.get("cover_held")
            and m.get("cover_in_fixture")
            and m.get("seal_in_groove")
        ):
            # place_on can schedule opening at the end of this very tick.
            self._channels["left"].grip_goal = 0.0
            self._pressed_hold = True
            self.soft_hold_arm("left", "stage_goal_reached")
        return reached

    def check_goal(self) -> tuple[bool, dict[str, Any]]:
        with self._lock:
            if self._thread_error is not None:
                raise RuntimeError(f"3W simulation stopped: {self._thread_error}") from self._thread_error
            return self._stage_goal_locked(), self.progress

    def send_arm_motion(self, arm_id: str, cmd: ActionCommand) -> CommandResult:
        with self._lock:
            # A streaming dispatch may already be in progress when the press lands.
            if arm_id == "left" and self._pressed_hold:
                return CommandResult(cmd.cmd_id, cmd.epoch_id, "rejected_barrier", "pressed_hold")
            return super().send_arm_motion(arm_id, cmd)

    def _plan_motion_locked(self, ch: _ArmChannel, cmd: ActionCommand, ts: int) -> _ActiveMotion:
        plan = super()._plan_motion_locked(ch, cmd, ts)
        if cmd.name == "move_to":
            args = cmd.args
            if args.get("grip") is not None:
                grip = float(args["grip"])
                if not 0.0 <= grip <= 1.0:
                    raise ValueError("grip must be in [0, 1]")
                plan.post_grip = grip
                # The shared trajectory clock has one post-motion phase. Both
                # intervals hold the last IK setpoint with the new grip goal.
                grip_steps = _step_count(args.get("grip_steps", 22 if grip < 0.5 else 12))
                plan.phase_limit_steps = grip_steps + _step_count(args.get("settle_steps", 0))
            elif "settle_steps" in args:
                plan.phase_limit_steps = _step_count(args["settle_steps"])
        if plan.phase != "traj":
            return plan
        return _StagedMotion(**vars(plan), start_rot=self._measured_tip(ch.arm_id)[1])

    def retarget_arm(self, arm_id: str, cmd_id: str, new_target_xyz: Sequence[float]) -> bool:
        with self._lock:
            if not super().retarget_arm(arm_id, cmd_id, new_target_xyz):
                return False
            # Wrist servo corrections restart the parent's position clock.
            plan = self._channels[arm_id].active
            if isinstance(plan, _StagedMotion):
                plan.start_rotation(self._measured_tip(arm_id)[1])
            return True

    def _apply_control_locked(self, ch: _ArmChannel, goal: np.ndarray | None) -> None:
        plan = ch.active
        if goal is None or not isinstance(plan, _StagedMotion) or plan.seg_idx > 0:
            return super()._apply_control_locked(ch, goal)
        # Finish tilting during the first (clearance) segment. Match the
        # minimum-jerk position clock while retaining the final pose for IK.
        t = plan.seg_progress_steps / plan.seg_total_steps
        s = t**3 * (10 - 15 * t + 6 * t * t)
        target = plan.target_rot
        try:
            plan.target_rot = plan.slerp(s).as_matrix()
            super()._apply_control_locked(ch, goal)
        finally:
            plan.target_rot = target

    def _inter_arm_distance(self) -> float:
        left = self._channels["left"].arm_bodies
        right = self._channels["right"].arm_bodies
        model, data = self._env.model, self._env.data
        for contact in data.contact:
            a, b = contact.geom
            if contact.efc_address < 0 or a < 0 or b < 0:
                continue  # In particular, a flex contact can have geom -1.
            first, second = model.geom_bodyid[a], model.geom_bodyid[b]
            if (first in left and second in right) or (first in right and second in left):
                return 0.0
        return float(np.linalg.norm(data.site("gripper_pinch").xpos - data.site("right_gripper_pinch").xpos))

    def resume_arm(self, arm_id: str) -> None:
        with self._lock:
            ch = self._channels[arm_id]
            if ch.motion_mode == "soft_hold" and not self._estop_latched:
                ch.motion_mode = "idle"
                ch.latest_state = None

    def advance_dwell_steps(self, n_steps: int = 8) -> None:
        if not _step_count(n_steps):
            return
        self.resume_arm("left")
        # The base wait planner rounds up. Avoid a spurious extra tick for
        # products such as 3 * 0.05 = 0.15000000000000002.
        duration = math.nextafter(n_steps * self._control_dt, 0.0)
        cmd = ActionCommand(
            make_id("dwell"), self.get_arm_min_epoch("left"), "T2_BARRIER", "wait", {"duration_s": duration}
        )
        result = self.send_arm_motion("left", cmd)
        if result.status == "accepted":
            result = self.wait_for_cmd(cmd.cmd_id, timeout_s=max(10.0, n_steps * self._control_dt * 5))
        if result.status != "completed":
            raise RuntimeError(f"Dwell failed ({result.status}) {result.message}")

    def _capture_frames_on_thread(self) -> None:
        super()._capture_frames_on_thread()
        with self._frame_ready:
            self._rendered_step = self._steps
            self._frame_ready.notify_all()

    def current_agentview(self) -> RGBDFrame:
        """Wait for rendering, which follows command completion on the physics thread."""
        with self._lock:
            step = self._steps
        with self._frame_ready:
            if not self._frame_ready.wait_for(lambda: self._rendered_step >= step, timeout=10):
                raise TimeoutError(f"Missing agentview at step {step}") from self._thread_error
            return self._latest_frames["agentview"]


class NoResetArmView(MultiArmView):
    """Begin a new policy episode without disturbing physics, grips or recordings."""

    def __init__(
        self,
        parent,
        arm_id: str,
        *,
        owns_parent: bool = False,
        frame: Literal["shared", "arm_base"] = "arm_base",
        guard_overrides_override: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(parent, arm_id, owns_parent=owns_parent, frame=frame)
        self._overrides = guard_overrides_override or {}

    def reset(self, task_spec: TaskSpec | None = None) -> RobotState:
        self._closed = False
        self.reset_min_epoch()
        resume = getattr(self.parent, "resume_arm", None)
        if resume is not None:
            resume(self.arm_id)
        return self.get_state()

    @property
    def guard_overrides(self) -> dict[str, Any]:
        return {**(super().guard_overrides or {}), **self._overrides}
