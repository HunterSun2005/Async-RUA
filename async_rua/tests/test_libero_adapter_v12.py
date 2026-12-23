"""Async-RUA v1.2 verification tests for the preemptable 20 Hz LiberoRuaHarnessAdapter.

Uses a faithful ``FakeLiberoSim`` + ``FakeLiberoRobot`` matching the exact
verified signatures and return conventions of:
- ``harness/src/rua_harness/benches/libero/sim.py``
- ``harness/src/rua_harness/benches/libero/control.py``
- ``harness/src/rua_harness/benches/libero/cameras.py``
- ``harness/src/rua_harness/benches/arm.py``

Enforces:
- Strict sim-thread affinity (ZERO cross-thread calls into ``sim`` or ``robot`` while running).
- Zero calls to blocking multi-step methods (``follow``, ``goto``, ``move``, ``grip``, ``wait``).
- Zero reliance on non-existent APIs (no ``sim.hand_pose``, ``sim.gripper_width``, ``sim.check_success``).
"""

from __future__ import annotations

import sys
import threading
import time
import types
from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np
import pytest

from async_rua.contracts import (
    CameraCalibration,
    RGBDFrame,
    RobotHAL,
    TIER2_BARRIER_MAX_SPEED_MPS,
    TaskSpec,
)
from async_rua.flush_guard import EpochFlushGuard
from async_rua.primitives import make_command
from async_rua.sim_wallclock import (
    LIBERO_CONTROL_DT,
    LIBERO_CONTROL_HZ,
    LiberoRuaHarnessAdapter,
    depth_view_to_rgbd_frame,
    libero_camera_dict_to_calibration,
)
from async_rua.sim_wallclock.libero_adapter import (
    CV_TO_GL,
    PANDA_SITE_TO_TOOL,
    _make_rgbd_frame,
    _rotation_from_rotvec,
    _rotvec,
    _topdown_tool_rot,
)


# ----------------------------------------------------------------------
# Faithful FakeLiberoSim + FakeLiberoRobot Matching Real rua_harness API
# ----------------------------------------------------------------------
# Real calibrated FR3 extrinsics & K from harness/config/libero.fr3.cameras.json
_FR3_EXTERNAL_K = np.array(
    [[535.759033203125, 0.0, 624.95556640625], [0.0, 535.759033203125, 336.7320556640625], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
_FR3_EXTERNAL_T_BASE_CAM_CV = np.array(
    [
        [0.9981590508136042, 0.03643938639247749, 0.04848381583811698, 0.35438903088675416],
        [-0.017223783131358014, -0.5961772860230162, 0.8026680415494781, -0.4930658723186863],
        [0.05815368065332292, -0.8020254452008181, -0.5944521298447006, 0.5933092248043623],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
_FR3_WRIST_K = np.array(
    [[716.3695678710938, 0.0, 623.37841796875], [0.0, 716.3695678710938, 358.43450927734375], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
_FR3_WRIST_T_TCP_CAM_CV = np.array(
    [
        [-0.0273143163858795, 0.9434526949948461, 0.3303799939877321, -0.07348554547699998],
        [-0.9996259243527226, -0.02531891060690722, -0.010342346331673274, 0.035196504829126424],
        [-0.0013926529851012448, -0.3305389009975094, 0.9437913410521532, 0.018587782039694786],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


class _FakeMuJoCoData:
    """Minimal MuJoCo data container exposing ``ctrl`` and ``qvel`` like real LiberoSim.data."""

    def __init__(self) -> None:
        self.ctrl = np.zeros(8, dtype=np.float64)
        self.qvel = np.zeros(9, dtype=np.float64)
        self.ncon = 0


class _FakeLiberoEnv:
    """Matches ``LiberoSim.env`` exposing ``check_success()`` and ``close()``."""

    def __init__(self, sim: "FakeLiberoSim") -> None:
        self._sim = sim
        self.closed = False

    def check_success(self) -> bool:
        self._sim._assert_thread("env.check_success")
        if self._sim._held_object is not None:
            return False
        xy_dist = float(np.linalg.norm(self._sim.bowl_pos[:2] - self._sim.plate_pos[:2]))
        z_ok = abs(float(self._sim.bowl_pos[2]) - float(self._sim.plate_pos[2])) <= 0.06
        return xy_dist <= 0.065 and z_ok

    def close(self) -> None:
        self.closed = True


class FakeLiberoSim:
    """Faithful offline replica of ``rua_harness.benches.libero.sim.LiberoSim``.

    Intentionally omits non-existent methods (``hand_pose``, ``gripper_width``,
    ``check_success``) and enforces strict single-thread affinity while running.
    """

    def __init__(
        self,
        *,
        task: str = "libero_spatial_t0",
        horizon: int = 400,
        img_w: int = 80,
        img_h: int = 60,
    ) -> None:
        self.task = task
        self.suite = "libero_spatial"
        self.index = 0
        self.horizon = int(horizon)
        self.size = img_w
        self._img_w = img_w
        self._img_h = img_h

        self.steps: int = 0
        self.success: bool = False
        self.facts: dict[str, Any] = {}
        self.timings = {"physics_s": 0.0, "observation_s": 0.0}
        self.env = _FakeLiberoEnv(self)
        self.data = _FakeMuJoCoData()
        self.arm_dof = list(range(7))
        self.to_start = np.eye(4, dtype=np.float64)

        # Non-identity robot0_link0 transform in arm frame
        self._link0_pose = np.eye(4, dtype=np.float64)
        self._link0_pose[:3, 3] = np.array([0.0, 0.0, 0.02], dtype=np.float64)

        # Scene objects for pick-and-place test: black_bowl -> plate
        self.bowl_init_pos = np.array([0.44, -0.14, 0.04], dtype=np.float64)
        self.plate_pos = np.array([0.50, 0.14, 0.04], dtype=np.float64)
        self.bowl_pos = self.bowl_init_pos.copy()
        self._held_object: Optional[str] = None

        # Arm & gripper kinematics
        self._tcp_pos = np.array([0.34, 0.0, 0.28], dtype=np.float64)
        self._tcp_rot = _topdown_tool_rot(0.0)
        self._tcp_lin_vel = np.zeros(3, dtype=np.float64)
        self._tcp_ang_vel = np.zeros(3, dtype=np.float64)
        self._joints = np.array([0.0, -0.45, 0.0, -2.15, 0.0, 1.75, 0.78], dtype=np.float64)
        self._grip_level = -1.0  # -1.0 open .. +1.0 closed
        self._finger_w = 0.08
        self._finger_spd = 0.0

        # Simulated strain / FT sensor state
        self._sim_wrench = np.zeros(6, dtype=np.float64)
        self._sim_strain = False

        # Strict thread-affinity tracking
        self._owner_thread_id: Optional[int] = None
        self.access_thread_ids: set[int] = set()
        self.cross_thread_violations: list[tuple[str, int, int]] = []
        self.observe_calls: int = 0
        self.step_actions: list[np.ndarray] = []

    def _assert_thread(self, op: str) -> None:
        tid = threading.get_ident()
        self.access_thread_ids.add(tid)
        if self._owner_thread_id is not None and tid != self._owner_thread_id:
            self.cross_thread_violations.append((op, self._owner_thread_id, tid))

    def bind_owner_thread(self, tid: Optional[int]) -> None:
        self._owner_thread_id = tid

    @property
    def over(self) -> bool:
        return self.success or self.steps >= self.horizon

    def reset(self, seed: int = 0) -> dict[str, Any]:
        self._assert_thread("reset")
        self.steps = 0
        self.success = False
        self._tcp_pos = np.array([0.34, 0.0, 0.28], dtype=np.float64)
        self._tcp_rot = _topdown_tool_rot(0.0)
        self._tcp_lin_vel[:] = 0.0
        self._tcp_ang_vel[:] = 0.0
        self._grip_level = -1.0
        self._finger_w = 0.08
        self._finger_spd = 0.0
        self.bowl_pos = self.bowl_init_pos.copy()
        self._held_object = None
        self._sim_wrench[:] = 0.0
        self._sim_strain = False
        self.data.ctrl[:] = 0.0
        self.data.qvel[:] = 0.0
        self.facts = {
            "task": self.task,
            "suite": self.suite,
            "task_index": self.index,
            "seed": int(seed),
            "instruction": "pick up the black bowl and place it on the plate",
            "horizon": self.horizon,
            "step_s": LIBERO_CONTROL_DT,
        }
        return self.facts

    def link0(self) -> np.ndarray:
        self._assert_thread("link0")
        return self._link0_pose.copy()

    def shoulder(self) -> np.ndarray:
        self._assert_thread("shoulder")
        return np.array([0.0, 0.0, 0.35], dtype=np.float64)

    def tcp(self) -> np.ndarray:
        self._assert_thread("tcp")
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = self._tcp_rot
        mat[:3, 3] = self._tcp_pos
        return mat

    def site_pose(self) -> np.ndarray:
        self._assert_thread("site_pose")
        mat = self.tcp()
        mat[:3, :3] = mat[:3, :3] @ PANDA_SITE_TO_TOOL.T
        return mat

    def finger_width(self) -> float:
        self._assert_thread("finger_width")
        return float(self._finger_w)

    def finger_speed(self) -> float:
        self._assert_thread("finger_speed")
        return float(self._finger_spd)

    def arm_joints(self) -> np.ndarray:
        self._assert_thread("arm_joints")
        return self._joints.copy()

    def proprio(self) -> dict[str, Any]:
        self._assert_thread("proprio")
        return {"tcp": self.tcp(), "width": self.finger_width(), "joints": self.arm_joints()}

    def wrench_6d(self) -> np.ndarray:
        self._assert_thread("wrench_6d")
        return self._sim_wrench.copy()

    def camera(self, cam: str) -> dict[str, Any]:
        self._assert_thread("camera")
        sx = self._img_w / 1280.0
        sy = self._img_h / 720.0
        if cam == "agentview":
            k = _FR3_EXTERNAL_K.copy()
            k[0, 0] *= sx
            k[0, 2] *= sx
            k[1, 1] *= sy
            k[1, 2] *= sy
            pose_gl = self._link0_pose @ _FR3_EXTERNAL_T_BASE_CAM_CV @ CV_TO_GL
            return {
                "pose": pose_gl,
                "k": k,
                "focal": float(k[0, 0]),
                "width": self._img_w,
                "height": self._img_h,
            }
        if cam == "wrist":
            k = _FR3_WRIST_K.copy()
            k[0, 0] *= sx
            k[0, 2] *= sx
            k[1, 1] *= sy
            k[1, 2] *= sy
            pose_gl = self.tcp() @ _FR3_WRIST_T_TCP_CAM_CV @ CV_TO_GL
            return {
                "pose": pose_gl,
                "k": k,
                "focal": float(k[0, 0]),
                "width": self._img_w,
                "height": self._img_h,
            }
        raise KeyError(f"Unknown camera {cam!r}")

    def observe(self, cams: Optional[list[str]] = None, robot_mask: bool = True) -> dict[str, Any]:
        self._assert_thread("observe")
        self.observe_calls += 1
        cam_list = list(cams) if cams is not None else ["agentview", "wrist"]
        out: dict[str, Any] = {
            "step": self.steps,
            "images": {},
            "depth": {},
            "robot": {},
            "cameras": {},
        }
        for cam in cam_list:
            rgb = np.full((self._img_h, self._img_w, 3), 90 if cam == "agentview" else 130, dtype=np.uint8)
            rgb[10:25, 20:40] = (200, 50, 40)
            depth = np.full((self._img_h, self._img_w), 0.85 if cam == "agentview" else 0.32, dtype=np.float32)
            out["images"][cam] = rgb
            out["depth"][cam] = depth
            if robot_mask:
                mask = np.zeros((self._img_h, self._img_w), dtype=bool)
                # Paint realistic non-empty robot mask region in bottom-left / gripper edge
                mask[-18:, :24] = True
                out["robot"][cam] = mask
            out["cameras"][cam] = self.camera(cam)
        out["proprio"] = self.proprio()
        return out

    def step(self, action: np.ndarray) -> bool:
        self._assert_thread("step")
        if self.over:
            return False
        act = np.asarray(action, dtype=np.float64).reshape(7)
        self.step_actions.append(act.copy())

        # OSC_POSE delta scaling: ±1.0 maps to ±0.05 m / ±0.5 rad per 50 ms step
        dp = np.clip(act[0:3], -1.0, 1.0) * 0.05
        dr = np.clip(act[3:6], -1.0, 1.0) * 0.5

        prev_pos = self._tcp_pos.copy()
        prev_rot = self._tcp_rot.copy()
        self._tcp_pos = self._tcp_pos + dp
        self._tcp_rot = _rotation_from_rotvec(dr) @ self._tcp_rot

        self._tcp_lin_vel = (self._tcp_pos - prev_pos) / LIBERO_CONTROL_DT
        self._tcp_ang_vel = _rotvec(self._tcp_rot @ prev_rot.T) / LIBERO_CONTROL_DT
        self._joints[0] = float(self._tcp_pos[1])
        self._joints[1] = float(self._tcp_pos[0] - 0.5)
        self.data.qvel[:3] = self._tcp_lin_vel

        # Gripper level dynamics: ±0.2 per step (matches arm.GRIP_STEP = 0.2)
        grip_sign = float(np.clip(act[6], -1.0, 1.0))
        if grip_sign > 0.1:
            self._grip_level = min(1.0, self._grip_level + 0.2)
        elif grip_sign < -0.1:
            self._grip_level = max(-1.0, self._grip_level - 0.2)

        desired_w = 0.08 * (1.0 - self._grip_level) * 0.5
        prev_w = self._finger_w

        # Engage grasp if closing near the black bowl
        if self._held_object is None and grip_sign > 0.1 and desired_w <= 0.044:
            if float(np.linalg.norm(self._tcp_pos - self.bowl_pos)) <= 0.045:
                self._held_object = "black_bowl"

        if self._held_object is not None:
            if grip_sign < -0.1 and desired_w >= 0.055:
                # Release bowl onto surface at current XY
                self._held_object = None
                self.bowl_pos = np.array([self._tcp_pos[0], self._tcp_pos[1], 0.04], dtype=np.float64)
                self._finger_w = desired_w
            else:
                # Fingers stop snugly on 4.2 cm bowl rim (real proprioceptive grasp signal!)
                self._finger_w = max(0.042, desired_w)
                self.bowl_pos = self._tcp_pos.copy()
        else:
            self._finger_w = desired_w

        self._finger_spd = abs(self._finger_w - prev_w) / LIBERO_CONTROL_DT

        # Update step count & check LIBERO goal via env.check_success()
        self.steps += 1
        if bool(self.env.check_success()):
            self.success = True
        return not self.over

    def status(self) -> dict[str, Any]:
        return {
            "step": self.steps,
            "horizon": self.horizon,
            "success": self.success,
            "over": self.over,
            "timing": dict(self.timings),
        }

    def close(self) -> None:
        self.env.close()


class FakeLiberoRobot:
    """Faithful offline replica of ``rua_harness.benches.libero.control.Robot`` (subclass of ``Arm``).

    Explicitly traps any call to blocking multi-step methods (``follow``, ``goto``,
    ``move``, ``grip``, ``wait``) so tests prove strictly single-step preemption.
    """

    def __init__(self, sim: FakeLiberoSim) -> None:
        self.sim = sim
        self.integral = np.zeros(6, dtype=np.float64)
        self.motors = np.arange(7, dtype=np.int64)
        self.torque_max = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0], dtype=np.float64)
        self.grip_goal: float = -1.0
        _, site = self.site_now()
        self.hold: np.ndarray = site.copy()
        self.arm_command_calls: int = 0
        self.step_calls: int = 0

    def site_now(self) -> tuple[np.ndarray, np.ndarray]:
        link0 = self.sim.link0()
        return link0, np.linalg.inv(link0) @ self.sim.site_pose()

    def velocity(self) -> tuple[np.ndarray, np.ndarray]:
        self.sim._assert_thread("robot.velocity")
        link0_r = self.sim._link0_pose[:3, :3]
        return link0_r.T @ self.sim._tcp_lin_vel, link0_r.T @ self.sim._tcp_ang_vel

    def level(self) -> float:
        self.sim._assert_thread("robot.level")
        return float(self.sim._grip_level)

    def set_grip(self, opening: float) -> None:
        self.sim._assert_thread("robot.set_grip")
        level = 1.0 - 2.0 * float(np.clip(opening, 0.0, 1.0))
        self.grip_goal = float(np.clip(round(level / 0.2) * 0.2, -1.0, 1.0))

    def _grip_sign(self) -> float:
        lvl = self.level()
        if self.grip_goal > lvl + 1e-6:
            return 1.0
        if self.grip_goal < lvl - 1e-6:
            return -1.0
        return 0.0

    def straining(self) -> bool:
        self.sim._assert_thread("robot.straining")
        torque = np.abs(self.sim.data.ctrl[self.motors]) / self.torque_max
        return bool(self.sim._sim_strain or float(torque.max()) >= 0.99)

    def arm_command(self, previous: np.ndarray, target: np.ndarray, following: np.ndarray) -> np.ndarray:
        self.sim._assert_thread("robot.arm_command")
        self.arm_command_calls += 1
        link0, now = self.site_now()
        dp_l0 = target[:3, 3] - now[:3, 3]
        dr_l0 = _rotvec(target[:3, :3] @ now[:3, :3].T)
        # Transform link0 deltas to arm/world frame for OSC_POSE delta action
        dp_world = link0[:3, :3] @ dp_l0
        dr_world = link0[:3, :3] @ dr_l0
        out = np.zeros(6, dtype=np.float64)
        out[0:3] = np.clip(dp_world / 0.05, -1.0, 1.0)
        out[3:6] = np.clip(dr_world / 0.5, -1.0, 1.0)
        return out

    def action(self, arm6: np.ndarray, grip: float, **extra: Any) -> np.ndarray:
        out = np.zeros(7, dtype=np.float64)
        out[0:6] = arm6
        out[6] = grip
        return out

    def step(self, arm6: np.ndarray, **extra: Any) -> bool:
        self.sim._assert_thread("robot.step")
        self.step_calls += 1
        return self.sim.step(self.action(np.asarray(arm6, dtype=np.float64), self._grip_sign(), **extra))

    # Trap blocking multi-step methods so tests prove single-step preemptable execution!
    def follow(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Blocking Arm.follow() must NEVER be called by async 20 Hz adapter!")

    def goto(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Blocking goto() must NEVER be called by async 20 Hz adapter!")

    def move(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Blocking Arm.move() must NEVER be called by async 20 Hz adapter!")

    def grip(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Blocking Arm.grip() must NEVER be called by async 20 Hz adapter!")

    def wait(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Blocking Arm.wait() must NEVER be called by async 20 Hz adapter!")


# ----------------------------------------------------------------------
# 1. Protocol Conformance, Zero Import-Time Deps, & 20 Hz Wall-Clock Stepping
# ----------------------------------------------------------------------
def test_protocol_conformance_and_20hz_wallclock_never_freezes() -> None:
    # Detached adapter conforms without importing libero/robosuite
    detached = LiberoRuaHarnessAdapter()
    assert isinstance(detached, RobotHAL)
    assert LIBERO_CONTROL_DT == pytest.approx(0.05)
    assert LIBERO_CONTROL_HZ == pytest.approx(20.0)
    assert "liberopro" not in sys.modules
    assert "robosuite" not in sys.modules

    sim = FakeLiberoSim()
    robot = FakeLiberoRobot(sim)
    adapter = LiberoRuaHarnessAdapter(sim=sim, robot=robot, robot_factory=FakeLiberoRobot)
    assert isinstance(adapter, RobotHAL)

    with adapter:
        # Bind thread affinity check to the running background thread
        assert adapter._thread is not None and adapter._thread.ident is not None
        sim_tid = adapter._thread.ident
        sim.bind_owner_thread(sim_tid)

        steps_0 = adapter.sim_step_count
        t_0 = adapter.sim_time_s
        # Simulate LLM thinking latency on caller thread — 20 Hz sim MUST keep stepping!
        time.sleep(0.35)
        steps_1 = adapter.sim_step_count
        t_1 = adapter.sim_time_s

        delta_steps = steps_1 - steps_0
        assert delta_steps >= 4, f"expected >= 4 steps at 20 Hz in 0.35s, got {delta_steps}"
        assert (t_1 - t_0) == pytest.approx(delta_steps * 0.05, abs=1e-6)
        assert robot.step_calls >= delta_steps
        assert robot.arm_command_calls >= delta_steps
        assert sim.cross_thread_violations == [], f"cross-thread sim access: {sim.cross_thread_violations}"

    # After stop(), background thread must be dead and no further steps advance
    assert not adapter.is_running
    stopped = adapter.sim_step_count
    time.sleep(0.12)
    assert adapter.sim_step_count == stopped


def test_from_libero_task_clear_import_error_when_libero_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    # Ensure missing rua_harness/liberopro raises a clear ImportError (not AttributeError/RuntimeError)
    monkeypatch.setitem(sys.modules, "rua_harness", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "rua_harness.benches.libero.sim", None)  # type: ignore[arg-type]
    with pytest.raises(ImportError, match="LIBERO"):
        LiberoRuaHarnessAdapter.from_libero_task("libero_spatial", 0, seed=0)


def test_from_libero_task_wires_real_libero_sim_and_control_robot_signatures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructed: dict[str, Any] = {}

    class _StubLiberoSim(FakeLiberoSim):
        def __init__(
            self,
            task: str,
            size: int = 512,
            embodiment: Optional[str] = None,
            profile: Any = None,
            camera_config: Any = None,
            camera_view: Any = None,
            camera_seed: Any = None,
        ) -> None:
            super().__init__(task=task, img_w=64, img_h=48)
            constructed["sim_init"] = {
                "task": task,
                "size": size,
                "embodiment": embodiment,
                "profile": profile,
                "camera_config": camera_config,
                "camera_view": camera_view,
                "camera_seed": camera_seed,
            }

        def reset(self, seed: int = 0) -> dict[str, Any]:
            constructed["reset_seed"] = seed
            return super().reset(seed)

    class _StubRobot(FakeLiberoRobot):
        def __init__(self, sim: _StubLiberoSim, log: Any = None) -> None:
            super().__init__(sim)
            constructed["robot_sim"] = sim

    mod_pkg = types.ModuleType("rua_harness")
    mod_benches = types.ModuleType("rua_harness.benches")
    mod_libero = types.ModuleType("rua_harness.benches.libero")
    mod_proto = types.ModuleType("rua_harness.benches.libero.protocol")
    mod_sim = types.ModuleType("rua_harness.benches.libero.sim")
    mod_ctrl = types.ModuleType("rua_harness.benches.libero.control")

    mod_proto.task_name = lambda suite, idx: f"{suite}_t{int(idx)}"  # type: ignore[attr-defined]
    mod_proto.parse_task = lambda task: (task.rsplit("_t", 1)[0], int(task.rsplit("_t", 1)[1]))  # type: ignore[attr-defined]
    mod_sim.LiberoSim = _StubLiberoSim  # type: ignore[attr-defined]
    mod_ctrl.Robot = _StubRobot  # type: ignore[attr-defined]
    mod_libero.protocol = mod_proto  # type: ignore[attr-defined]
    mod_libero.sim = mod_sim  # type: ignore[attr-defined]
    mod_libero.control = mod_ctrl  # type: ignore[attr-defined]

    for name, mod in (
        ("rua_harness", mod_pkg),
        ("rua_harness.benches", mod_benches),
        ("rua_harness.benches.libero", mod_libero),
        ("rua_harness.benches.libero.protocol", mod_proto),
        ("rua_harness.benches.libero.sim", mod_sim),
        ("rua_harness.benches.libero.control", mod_ctrl),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    adapter = LiberoRuaHarnessAdapter.from_libero_task(
        "libero_spatial",
        3,
        seed=11,
        size=256,
        embodiment="panda",
        camera_config="native",
    )
    assert isinstance(adapter, RobotHAL)
    # Construction is strictly deferred to the background wall-clock thread for EGL affinity.
    assert "sim_init" not in constructed
    assert adapter.sim is None
    assert adapter.robot is None

    with adapter:
        assert constructed["sim_init"]["task"] == "libero_spatial_t3"
        assert constructed["sim_init"]["size"] == 256
        assert constructed["sim_init"]["embodiment"] == "panda"
        assert constructed["sim_init"]["camera_config"] == "native"
        assert constructed["reset_seed"] == 11
        assert constructed["robot_sim"] is adapter._sim
        assert adapter._sim.env.closed is False

    # Exiting the wall-clock thread closes the owned sim on that exact same thread.
    assert adapter._sim.env.closed is True
    adapter.close()
    assert adapter._sim.env.closed is True


# ----------------------------------------------------------------------
# 2. Accurate Per-Step InFlightStatus & Tier 1 Zero-Stop Corner Blending
# ----------------------------------------------------------------------
def test_in_flight_status_monotonic_and_real_eef_speed() -> None:
    sim = FakeLiberoSim()
    robot = FakeLiberoRobot(sim)
    with LiberoRuaHarnessAdapter(sim=sim, robot=robot, robot_factory=FakeLiberoRobot) as adapter:
        sim.bind_owner_thread(adapter._thread.ident)  # type: ignore[union-attr]

        target = [0.56, 0.18, 0.16]
        cmd = make_command("move_to", 1, {"target_xyz": target, "speed_mps": 0.22})
        sub = adapter.send_motion(cmd)
        assert sub.status == "accepted"

        rem_samples: list[float] = []
        prog_samples: list[float] = []
        speed_samples: list[float] = []
        planned_end: Optional[list[float]] = None

        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            st = adapter.get_state()
            inf = st.in_flight_cmd
            if inf is None:
                break
            assert inf.cmd_id == cmd.cmd_id
            assert inf.name == "move_to"
            assert inf.tier == "T1_BLENDABLE"
            assert inf.epoch_id == 1
            planned_end = inf.planned_end_pose
            rem_samples.append(inf.remaining_time_ms)
            prog_samples.append(inf.progress)
            speed_samples.append(inf.eef_speed_mps)
            time.sleep(0.03)

        res = adapter.wait_for_cmd(cmd.cmd_id, timeout_s=3.0)
        assert res.status == "completed"
        assert planned_end is not None
        assert np.allclose(planned_end[:3], target, atol=1e-3)

        assert len(rem_samples) >= 8, f"expected >= 8 InFlightStatus samples, got {len(rem_samples)}"
        # remaining_time_ms must be monotonically non-increasing and strictly decrease overall
        for a, b in zip(rem_samples, rem_samples[1:]):
            assert b <= a + 1e-6, f"remaining_time_ms increased: {a} -> {b}"
        assert rem_samples[0] > rem_samples[-1] + 200.0

        # progress must be monotonically non-decreasing from near 0 toward 1
        for a, b in zip(prog_samples, prog_samples[1:]):
            assert b >= a - 1e-6, f"progress decreased: {a} -> {b}"
        assert prog_samples[0] < 0.35 and prog_samples[-1] > 0.70

        # Real measured EEF speed > 0.14 m/s during cruise and settled <= 0.03 m/s after completion
        assert max(speed_samples) >= 0.14, f"expected real cruise speed >= 0.14 m/s, saw {max(speed_samples):.3f}"
        st_end = adapter.get_state()
        assert st_end.eef_speed_mps <= TIER2_BARRIER_MAX_SPEED_MPS
        assert np.linalg.norm(np.array(st_end.eef_pose[:3]) - np.array(target)) < 0.015
        assert sim.cross_thread_violations == []


def test_tier1_corner_blending_without_stopping_to_zero() -> None:
    sim = FakeLiberoSim()
    robot = FakeLiberoRobot(sim)
    with LiberoRuaHarnessAdapter(sim=sim, robot=robot, robot_factory=FakeLiberoRobot) as adapter:
        sim.bind_owner_thread(adapter._thread.ident)  # type: ignore[union-attr]

        pt_a = [0.54, -0.16, 0.18]
        pt_b = [0.54, 0.18, 0.18]
        cmd_a = make_command("move_to", 1, {"target_xyz": pt_a}, blend_radius_m=0.04)
        cmd_b = make_command("move_to", 1, {"target_xyz": pt_b}, blend_radius_m=0.04)

        assert adapter.send_motion(cmd_a).status == "accepted"
        time.sleep(0.25)
        rb = adapter.send_motion(cmd_b)
        assert rb.status == "blended"
        assert rb.message == "queued_for_corner_blend"

        corner_speeds: list[float] = []
        entered_cruise = False
        saw_b = False
        b_since = 0.0
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            st = adapter.get_state()
            inf = st.in_flight_cmd
            if inf is None:
                break
            if inf.cmd_id == cmd_a.cmd_id and st.eef_speed_mps > 0.12:
                entered_cruise = True
            if inf.cmd_id == cmd_b.cmd_id and not saw_b:
                saw_b = True
                b_since = time.monotonic()
            if entered_cruise and (not saw_b or (time.monotonic() - b_since) <= 0.35):
                corner_speeds.append(st.eef_speed_mps)
            time.sleep(0.025)

        res_a = adapter.wait_for_cmd(cmd_a.cmd_id, timeout_s=3.0)
        res_b = adapter.wait_for_cmd(cmd_b.cmd_id, timeout_s=4.0)
        assert res_a.status == "completed"
        assert res_a.message == f"blended_into:{cmd_b.cmd_id}"
        assert res_b.status == "completed"
        assert saw_b and len(corner_speeds) >= 6
        assert min(corner_speeds) > 0.02, f"corner speed dropped near zero: {corner_speeds}"
        assert np.linalg.norm(np.array(res_b.actual_eef_pose[:3]) - np.array(pt_b)) < 0.015
        assert sim.cross_thread_violations == []


# ----------------------------------------------------------------------
# 3. Real Non-Identity CameraCalibration, robot_mask, & DepthView Conversion
# ----------------------------------------------------------------------
def test_real_camera_calibration_robot_mask_and_depth_view_conversion() -> None:
    sim = FakeLiberoSim()
    robot = FakeLiberoRobot(sim)
    with LiberoRuaHarnessAdapter(sim=sim, robot=robot, robot_factory=FakeLiberoRobot) as adapter:
        sim.bind_owner_thread(adapter._thread.ident)  # type: ignore[union-attr]
        time.sleep(0.12)

        frames = adapter.get_rgbd_frames()
        masks = adapter.get_robot_masks()
        assert set(frames.keys()) == {"agentview", "wrist"}
        assert set(masks.keys()) == {"agentview", "wrist"}

        eye4 = np.eye(4, dtype=np.float64)
        for cam_name in ("agentview", "wrist"):
            f = frames[cam_name]
            assert f.rgb.shape == (60, 80, 3)
            assert f.rgb.dtype == np.uint8
            assert f.depth.shape == (60, 80)
            assert f.depth.dtype == np.float32
            assert f.rgb_jpeg[:2] == b"\xff\xd8"
            decoded = cv2.imdecode(np.frombuffer(f.rgb_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert decoded is not None and decoded.shape == (60, 80, 3)

            # Verify non-identity real calibrated extrinsics & intrinsics (not hardcoded identity!)
            ext = np.asarray(f.calibration.extrinsic_c2w, dtype=np.float64)
            assert ext.shape == (4, 4)
            assert not np.allclose(ext, eye4, atol=1e-2), f"{cam_name} extrinsic must not be Identity"
            assert np.allclose(ext[:3, :3].T @ ext[:3, :3], np.eye(3), atol=1e-5)
            assert np.isclose(np.linalg.det(ext[:3, :3]), 1.0, atol=1e-5)
            assert f.calibration.fx > 10.0 and f.calibration.fy > 10.0

            # Verify robot_mask exposure via get_robot_masks() (and RGBDFrame.robot_mask if present)
            rmask = masks[cam_name]
            assert rmask.shape == (60, 80)
            assert rmask.dtype == bool
            assert int(np.count_nonzero(rmask)) == 18 * 24
            if "robot_mask" in getattr(RGBDFrame, "__dataclass_fields__", {}):
                assert getattr(f, "robot_mask") is not None
                assert np.array_equal(getattr(f, "robot_mask"), rmask)

        assert sim.observe_calls >= 2
        assert sim.cross_thread_violations == []

    # Verify libero_camera_dict_to_calibration rejects missing pose (never defaults to Identity)
    with pytest.raises(ValueError, match="pose"):
        libero_camera_dict_to_calibration("agentview", {"width": 80, "height": 60, "focal": 50.0})

    # Verify _make_rgbd_frame attaches robot_mask cleanly when RGBDFrame defines robot_mask (v1.2 merge)
    @dataclass(slots=True)
    class _RGBDFrameWithMask:
        cam_name: str
        monotonic_ns: int
        rgb: Any
        depth: Any
        rgb_jpeg: bytes
        calibration: CameraCalibration
        frame_seq: int = 0
        robot_mask: Optional[Any] = None

    sample_mask = np.zeros((16, 20), dtype=bool)
    sample_mask[2:6, 3:9] = True
    cal = libero_camera_dict_to_calibration("agentview", sim.camera("agentview"))
    f_masked = _make_rgbd_frame(
        cam_name="agentview",
        monotonic_ns=1234,
        rgb=np.zeros((16, 20, 3), dtype=np.uint8),
        depth=np.ones((16, 20), dtype=np.float32),
        rgb_jpeg=b"\xff\xd8\xff\xd9",
        calibration=cal,
        frame_seq=7,
        robot_mask=sample_mask,
        frame_cls=_RGBDFrameWithMask,
    )
    assert f_masked.robot_mask is not None
    assert np.array_equal(f_masked.robot_mask, sample_mask)

    # Verify depth_view_to_rgbd_frame converts real DepthView (with non-identity pose & .robot mask)
    @dataclass
    class _FakeCamera:
        name: str
        width: int
        height: int
        fx: float
        fy: float
        cx: float
        cy: float
        pose: np.ndarray

    @dataclass
    class _FakeDepthView:
        cam: str
        image: np.ndarray
        depth: np.ndarray
        camera: _FakeCamera
        robot: np.ndarray

    cam_dict = sim.camera("agentview")
    view = _FakeDepthView(
        cam="agentview",
        image=np.full((16, 20, 3), 110, dtype=np.uint8),
        depth=np.full((16, 20), 0.72, dtype=np.float32),
        camera=_FakeCamera(
            name="agentview",
            width=20,
            height=16,
            fx=float(cam_dict["k"][0, 0]),
            fy=float(cam_dict["k"][1, 1]),
            cx=float(cam_dict["k"][0, 2]),
            cy=float(cam_dict["k"][1, 2]),
            pose=cam_dict["pose"],
        ),
        robot=sample_mask,
    )
    conv_std = depth_view_to_rgbd_frame(view)
    assert conv_std.cam_name == "agentview"
    assert not np.allclose(np.asarray(conv_std.calibration.extrinsic_c2w), np.eye(4), atol=1e-2)
    assert conv_std.rgb_jpeg[:2] == b"\xff\xd8"

    conv_with_mask = depth_view_to_rgbd_frame(view, frame_cls=_RGBDFrameWithMask)
    assert conv_with_mask.robot_mask is not None
    assert np.array_equal(conv_with_mask.robot_mask, sample_mask)


# ----------------------------------------------------------------------
# 4. Single-Step Preemption (<= 100 ms), Thread Safety, & Non-Downgradable E-stop
# ----------------------------------------------------------------------
def test_single_step_preemption_soft_hold_compliant_retract_and_non_downgradable_estop() -> None:
    sim = FakeLiberoSim()
    robot = FakeLiberoRobot(sim)
    with LiberoRuaHarnessAdapter(sim=sim, robot=robot, robot_factory=FakeLiberoRobot) as adapter:
        sim.bind_owner_thread(adapter._thread.ident)  # type: ignore[union-attr]

        # 1. L1 soft_hold preempts in-flight motion AND queued blend within <= 100 ms
        cmd_a = make_command("move_to", 1, {"target_xyz": [0.60, 0.24, 0.14]}, blend_radius_m=0.03)
        cmd_b = make_command("move_to", 1, {"target_xyz": [0.60, -0.24, 0.14]}, blend_radius_m=0.03)
        assert adapter.send_motion(cmd_a).status == "accepted"
        time.sleep(0.18)
        assert adapter.send_motion(cmd_b).status == "blended"

        t0_preempt = time.monotonic()
        st_hold = adapter.soft_hold("target_moved", new_epoch=3)
        res_a = adapter.wait_for_cmd(cmd_a.cmd_id, timeout_s=0.5)
        res_b = adapter.wait_for_cmd(cmd_b.cmd_id, timeout_s=0.5)
        preempt_ms = (time.monotonic() - t0_preempt) * 1000.0

        assert preempt_ms <= 100.0, f"soft_hold preemption took {preempt_ms:.1f} ms (> 100 ms)"
        assert st_hold.motion_mode == "soft_hold"
        assert st_hold.in_flight_cmd is None
        assert adapter.min_epoch_id == 3
        assert res_a.status == "aborted"
        assert res_b.status == "aborted"

        # Wait 2 ticks (100 ms): arm must have stopped moving and stay in soft_hold
        time.sleep(0.15)
        st_settled = adapter.get_state()
        assert st_settled.motion_mode == "soft_hold"
        assert st_settled.eef_speed_mps < 0.02
        pos_held = np.array(st_settled.eef_pose[:3])
        time.sleep(0.15)
        assert np.linalg.norm(np.array(adapter.get_state().eef_pose[:3]) - pos_held) < 0.005

        # 2. L2 compliant_retract preempts within <= 100 ms and retracts +z / -x ON SIM THREAD!
        cmd_c = make_command("move_to", 3, {"target_xyz": [0.58, 0.22, 0.10]})
        assert adapter.send_motion(cmd_c).status == "accepted"
        time.sleep(0.20)
        st_before_ret = adapter.get_state()
        x_before, z_before = st_before_ret.eef_pose[0], st_before_ret.eef_pose[2]

        t0_ret = time.monotonic()
        st_ret = adapter.compliant_retract(distance_m=0.06, reason="contact_spike", new_epoch=4)
        res_c = adapter.wait_for_cmd(cmd_c.cmd_id, timeout_s=0.5)
        ret_preempt_ms = (time.monotonic() - t0_ret) * 1000.0

        assert ret_preempt_ms <= 100.0, f"compliant_retract preemption took {ret_preempt_ms:.1f} ms"
        assert st_ret.motion_mode == "compliant_retract"
        assert res_c.status == "aborted"
        assert adapter.min_epoch_id == 4

        time.sleep(0.55)
        st_after_ret = adapter.get_state()
        assert st_after_ret.eef_pose[2] >= z_before + 0.045, (z_before, st_after_ret.eef_pose[2])
        assert st_after_ret.eef_pose[0] <= x_before - 0.010, (x_before, st_after_ret.eef_pose[0])

        # 3. L3 hard_estop preempts immediately and CANNOT be downgraded by L1/L2
        cmd_d = make_command("move_to", 4, {"target_xyz": [0.36, -0.20, 0.26]})
        assert adapter.send_motion(cmd_d).status == "accepted"
        time.sleep(0.20)

        t0_estop = time.monotonic()
        st_estop = adapter.hard_estop("critical_collision", new_epoch=5)
        res_d = adapter.wait_for_cmd(cmd_d.cmd_id, timeout_s=0.5)
        assert (time.monotonic() - t0_estop) * 1000.0 <= 100.0
        assert st_estop.motion_mode == "estop"
        assert st_estop.eef_speed_mps == pytest.approx(0.0, abs=1e-6)
        assert res_d.status == "aborted"
        assert adapter.min_epoch_id == 5

        # Wait 1 tick for lock to settle, then snapshot locked pose
        time.sleep(0.08)
        locked_xyz = np.array(adapter.get_state().eef_pose[:3])

        # Attempt L1 soft_hold & L2 compliant_retract -> MUST NOT downgrade estop or move!
        st_l1 = adapter.soft_hold("stale_l1", new_epoch=6)
        assert st_l1.motion_mode == "estop"
        assert adapter.min_epoch_id == 6

        st_l2 = adapter.compliant_retract(distance_m=0.08, reason="stale_l2", new_epoch=7)
        assert st_l2.motion_mode == "estop"
        assert adapter.min_epoch_id == 7

        # Even fresh-epoch command rejected while estop latched
        rej = adapter.send_motion(make_command("move_to", 7, {"target_xyz": [0.42, 0.0, 0.24]}))
        assert rej.status == "rejected_barrier"
        assert rej.message == "hal_in_estop"

        time.sleep(0.20)
        assert adapter.get_state().motion_mode == "estop"
        assert np.linalg.norm(np.array(adapter.get_state().eef_pose[:3]) - locked_xyz) < 1e-3

        # Explicit clear_estop() releases lock
        st_cleared = adapter.clear_estop()
        assert st_cleared.motion_mode == "idle"
        ok_cmd = make_command("move_to", 7, {"target_xyz": [0.42, 0.0, 0.24]})
        assert adapter.send_motion(ok_cmd).status == "accepted"
        assert adapter.wait_for_cmd(ok_cmd.cmd_id, timeout_s=4.0).status == "completed"

        # CRITICAL: ZERO cross-thread simulator accesses across the entire test!
        assert sim.cross_thread_violations == [], f"cross-thread sim access: {sim.cross_thread_violations}"


# ----------------------------------------------------------------------
# 5. Atomic _min_epoch_id, Tier 2 Barrier (0.03 m/s), Strain/Wrench, & Pruning
# ----------------------------------------------------------------------
def test_atomic_min_epoch_tier2_barrier_and_bounded_cmd_history() -> None:
    sim = FakeLiberoSim()
    robot = FakeLiberoRobot(sim)
    with LiberoRuaHarnessAdapter(sim=sim, robot=robot, robot_factory=FakeLiberoRobot, enable_rendering=False) as adapter:
        sim.bind_owner_thread(adapter._thread.ident)  # type: ignore[union-attr]
        assert adapter.min_epoch_id == 1

        # 1. Tier 2 barrier rejects grasp while EEF speed > TIER2_BARRIER_MAX_SPEED_MPS (0.03 m/s)
        move_cmd = make_command("move_to", 1, {"target_xyz": [0.60, 0.22, 0.16], "speed_mps": 0.22})
        assert adapter.send_motion(move_cmd).status == "accepted"
        time.sleep(0.28)
        assert adapter.get_state().eef_speed_mps > TIER2_BARRIER_MAX_SPEED_MPS

        rej = adapter.send_motion(make_command("grasp", 1, {"width_m": 0.0}))
        assert rej.status == "rejected_barrier"
        assert f"{TIER2_BARRIER_MAX_SPEED_MPS:.2f}" in rej.message

        # After motion completes & settles <= 0.03 m/s, grasp is cleanly accepted
        assert adapter.wait_for_cmd(move_cmd.cmd_id, timeout_s=5.0).status == "completed"
        assert adapter.get_state().eef_speed_mps <= TIER2_BARRIER_MAX_SPEED_MPS
        ok_grasp = make_command("grasp", 1, {"width_m": 0.0})
        assert adapter.send_motion(ok_grasp).status == "accepted"
        assert adapter.wait_for_cmd(ok_grasp.cmd_id, timeout_s=4.0).status == "completed"

        # 2. Atomic _min_epoch_id rejects stale epochs without clearing soft_hold
        adapter.soft_hold("flush_epoch", new_epoch=5)
        assert adapter.min_epoch_id == 5
        stale = adapter.send_motion(make_command("move_to", 4, {"target_xyz": [0.40, 0.0, 0.24]}))
        assert stale.status == "rejected_stale_epoch"
        assert stale.message == "hal_stale_epoch:4<5"
        assert adapter.get_state().motion_mode == "soft_hold"

        assert adapter.bump_min_epoch(3) == 5
        assert adapter.bump_min_epoch(8) == 8
        adapter.reset_min_epoch(2)
        assert adapter.min_epoch_id == 2

        # 3. Bounded _cmd_results & _cmd_events pruning (<= 512 entries)
        for _ in range(540):
            adapter.send_motion(make_command("keep_going", 2))
        assert len(adapter._cmd_results) <= 512
        assert len(adapter._cmd_events) <= 512
        assert sim.cross_thread_violations == []


def test_real_strain_and_contact_wrench_estimation_and_flush_guard_integration() -> None:
    sim = FakeLiberoSim()
    robot = FakeLiberoRobot(sim)
    with LiberoRuaHarnessAdapter(sim=sim, robot=robot, robot_factory=FakeLiberoRobot, enable_rendering=False) as adapter:
        sim.bind_owner_thread(adapter._thread.ident)  # type: ignore[union-attr]
        time.sleep(0.10)
        assert adapter.get_state().force_norm_n() < 0.5

        # 1. Simulate motor torque saturation -> robot.straining() == True -> wrench_6d reflects real strain!
        sim.data.ctrl[0] = 86.5  # > 0.99 * 87.0 torque_max
        time.sleep(0.12)
        st_strain = adapter.get_state()
        assert st_strain.force_norm_n() >= 12.0, f"expected >= 12 N on motor strain, got {st_strain.force_norm_n()}"

        # Verify EpochFlushGuard automatically triggers L2 compliant_retract from strain wrench!
        guard = EpochFlushGuard(hal=adapter, default_l2_force_limit_n=8.0)
        ev = guard.check_safety(st_strain)
        assert ev is not None and ev.level == "L2_COMPLIANT_ABORT"
        assert adapter.get_state().motion_mode == "compliant_retract"
        assert adapter.min_epoch_id == guard.epoch_id

        # Clear strain and verify compliant_insert halts cleanly on real FT contact force
        sim.data.ctrl[:] = 0.0
        time.sleep(0.50)
        ins_cmd = make_command(
            "compliant_insert",
            guard.epoch_id,
            {"delta_z": -0.08, "speed_mps": 0.06, "force_limit_n": 4.5},
        )
        assert adapter.send_motion(ins_cmd).status == "accepted"
        time.sleep(0.15)
        sim._sim_wrench = np.array([0.0, 0.0, 6.2, 0.0, 0.0, 0.0], dtype=np.float64)
        ins_res = adapter.wait_for_cmd(ins_cmd.cmd_id, timeout_s=3.0)
        assert ins_res.status == "completed"
        assert "halted on contact" in ins_res.message
        assert sim.cross_thread_violations == []


# ----------------------------------------------------------------------
# 6. Full Pick-and-Place Episode, check_goal(), & Thread-Safe Hot Reset
# ----------------------------------------------------------------------
def test_full_pick_and_place_sequence_check_goal_and_thread_safe_reset() -> None:
    sim = FakeLiberoSim()
    robot = FakeLiberoRobot(sim)
    with LiberoRuaHarnessAdapter(sim=sim, robot=robot, robot_factory=FakeLiberoRobot) as adapter:
        sim.bind_owner_thread(adapter._thread.ident)  # type: ignore[union-attr]

        ok0, info0 = adapter.check_goal()
        assert not ok0
        assert info0["backend"] == "libero"

        seq = [
            make_command("approach_object", 1, {"target_xyz": [0.44, -0.14, 0.04], "z_offset_m": 0.09}),
            make_command("grasp", 1, {"target_xyz": [0.44, -0.14, 0.04], "width_m": 0.0}),
            make_command("lift", 1, {"delta_z": 0.14}),
            make_command("transport_to", 1, {"target_xyz": [0.50, 0.14, 0.16], "clearance_z": 0.22}),
            make_command("place_on", 1, {"target_xyz": [0.50, 0.14, 0.05], "release": True}),
            make_command("done", 1, {"summary": "black bowl placed on plate"}),
        ]

        for cmd in seq:
            res = adapter.execute_sync(cmd, timeout_s=6.0)
            assert res.status == "completed", (cmd.name, res)
            if cmd.name == "grasp":
                assert adapter.get_state().is_holding_object, "expected proprioceptive grasp detection"
            if cmd.name == "place_on":
                assert not adapter.get_state().is_holding_object

        ok_done, info_done = adapter.check_goal()
        assert ok_done, f"expected LIBERO goal success after pick-and-place, got {info_done}"
        assert info_done["backend"] == "libero"
        assert info_done["success"] is True

        # Hot reset on the SAME live 20 Hz sim thread (verifying zero cross-thread sim access!)
        spec = TaskSpec(
            task_id="libero_spatial_t0",
            instruction="pick up the black bowl and place it on the plate",
            objects=[],
            goal={},
            seed=7,
        )
        st_reset = adapter.reset(spec, use_standard_trapezoid=True)
        assert st_reset.motion_mode == "idle"
        assert adapter.min_epoch_id == 1
        assert not adapter.check_goal()[0]
        assert sim.facts["seed"] == 7
        assert sim.cross_thread_violations == [], f"cross-thread sim access: {sim.cross_thread_violations}"


def test_explicit_xyzw_rotation_takes_precedence_over_yaw():
    rot = LiberoRuaHarnessAdapter._resolve_cmd_target_rot(
        {"quat_xyzw": [0, 0, 2, 2], "yaw_rad": 0.0}, np.eye(3)
    )
    np.testing.assert_allclose(rot, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)
