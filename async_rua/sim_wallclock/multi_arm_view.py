"""Single-arm RobotHAL views of a shared multi-arm controller."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Literal, Optional, Sequence

from async_rua.contracts import (
    ActionCommand,
    CommandResult,
    MultiArmHAL,
    RGBDFrame,
    RobotState,
    TaskSpec,
)


def _wrist_alias(frame: RGBDFrame) -> RGBDFrame:
    """Keep the original named camera and its image buffers intact."""
    if frame.cam_name == frame.calibration.name == "wrist":
        return frame
    return replace(frame, cam_name="wrist", calibration=replace(frame.calibration, name="wrist"))


def _select_frames(frames: dict[str, RGBDFrame], arm_id: str) -> dict[str, RGBDFrame]:
    selected = {}
    if "agentview" in frames:
        selected["agentview"] = frames["agentview"]
    wrist = frames.get(f"{arm_id}_wrist", frames.get("wrist"))
    if wrist is not None:
        selected["wrist"] = _wrist_alias(wrist)
    return selected


class MultiArmView:
    """Expose one arm to a RobotHAL caller. Reset and emergency stop are global."""

    def __init__(
        self,
        parent: MultiArmHAL,
        arm_id: str,
        *,
        owns_parent: bool = False,
        frame: Literal["shared", "arm_base"] = "shared",
    ) -> None:
        self.parent = parent
        self._arm_id = self._validate(arm_id)
        self.owns_parent = owns_parent
        self.frame = frame
        self._started = False
        self._closed = False

    def _validate(self, arm_id: str) -> str:
        if arm_id not in self.parent.arm_ids:
            raise KeyError(arm_id)
        return arm_id

    @property
    def arm_id(self) -> str:
        return self._arm_id

    def start(self) -> None:
        if not self._started:
            self.parent.start()
            self._started = True
            self._closed = False

    def stop(self) -> None:
        if self.owns_parent and not self._closed:
            self.parent.stop()
        self._started = False
        self._closed = True

    def close(self) -> None:
        self.stop()

    def reset(self, task_spec: Optional[TaskSpec] = None) -> RobotState:
        self.parent.reset(task_spec)
        self._closed = False
        return self.get_state()

    def get_state(self) -> RobotState:
        if self.frame == "arm_base":
            hook = getattr(self.parent, "get_arm_state_in_frame", None)
            if hook is not None:
                return hook(self.arm_id, frame=self.frame)
        return self.parent.get_arm_state(self.arm_id)

    def get_rgbd_frames(self) -> dict[str, RGBDFrame]:
        arm_id = self.arm_id
        get_frames = getattr(self.parent, "get_rgbd_frames_for_arm", None)
        if self.frame == "arm_base" and get_frames is not None:
            frames = get_frames(arm_id, frame=self.frame)
        else:
            frames = self.parent.get_rgbd_frames(arm_id=arm_id)
        return _select_frames(frames, arm_id)

    def send_motion(self, cmd: ActionCommand) -> CommandResult:
        if self.frame == "arm_base":
            hook = getattr(self.parent, "send_arm_motion_in_frame", None)
            if hook is not None:
                return hook(self.arm_id, cmd, frame=self.frame)
        return self.parent.send_arm_motion(self.arm_id, cmd)

    def wait_for_cmd(self, cmd_id: str, timeout_s: float = 10.0) -> CommandResult:
        return self.parent.wait_for_cmd(cmd_id, timeout_s=timeout_s)

    def soft_hold(self, reason: str = "") -> RobotState:
        return self.parent.soft_hold_arm(self.arm_id, reason=reason)

    def compliant_retract(self, distance_m: float = 0.05, reason: str = "") -> RobotState:
        return self.parent.compliant_retract_arm(self.arm_id, distance_m=distance_m, reason=reason)

    def hard_estop(self, reason: str = "") -> RobotState:
        arm_id = self.arm_id
        self.parent.hard_estop(reason=reason)
        return self.parent.get_arm_state(arm_id)

    def check_goal(self) -> tuple[bool, dict[str, Any]]:
        return self.parent.check_goal()

    def retarget(self, cmd_id: str, new_target_xyz: Sequence[float]) -> bool:
        if self.frame == "arm_base":
            hook = getattr(self.parent, "retarget_arm_in_frame", None)
            if hook is not None:
                return bool(hook(self.arm_id, cmd_id, new_target_xyz, frame=self.frame))
        hook = getattr(self.parent, "retarget_arm", None)
        return bool(hook and hook(self.arm_id, cmd_id, new_target_xyz))

    @property
    def min_epoch_id(self) -> int:
        hook = getattr(self.parent, "get_arm_min_epoch", None)
        return hook(self.arm_id) if hook else getattr(self.parent, "min_epoch_id", 1)

    def bump_min_epoch(self, new_epoch: int) -> int:
        hook = getattr(self.parent, "bump_arm_min_epoch", None)
        if hook:
            return hook(self.arm_id, new_epoch)
        return self.min_epoch_id

    def reset_min_epoch(self, epoch: int = 1) -> None:
        hook = getattr(self.parent, "reset_arm_min_epoch", None)
        if hook:
            hook(self.arm_id, epoch)

    @property
    def workspace_bounds(self) -> Any:
        hook = getattr(self.parent, "get_arm_workspace_bounds", None)
        if hook:
            if self.frame == "arm_base":
                try:
                    return hook(self.arm_id, frame=self.frame)
                except TypeError:
                    pass
            return hook(self.arm_id)
        return getattr(self.parent, "workspace_bounds", None)

    @property
    def guard_overrides(self) -> Optional[dict[str, Any]]:
        hook = getattr(self.parent, "get_arm_guard_overrides", None)
        if hook:
            if self.frame == "arm_base":
                try:
                    return hook(self.arm_id, frame=self.frame)
                except TypeError:
                    pass
            return hook(self.arm_id)
        return getattr(self.parent, "guard_overrides", None)

    def is_episode_over(self) -> bool:
        hook = getattr(self.parent, "is_episode_over", None)
        return bool(hook and hook())

    @property
    def clock_mode(self) -> str:
        return getattr(self.parent, "clock_mode", "eval_pause_idle")


class SwitchingArmView(MultiArmView):
    """Switch the arm used by subsequent calls between task phases."""

    @property
    def active_arm_id(self) -> str:
        return self.arm_id

    def set_active_arm(self, arm_id: str) -> None:
        self._arm_id = self._validate(arm_id)
