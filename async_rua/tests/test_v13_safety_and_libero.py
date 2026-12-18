"""Async-RUA v1.3 safety, LIBERO step-budget, FT tare, workspace-box, and scheduler tests."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
from aiohttp import web

from async_rua.context_manager.kv_prompt import (
    DEFAULT_PRIMITIVES_DOC,
    ThreeSectionContextManager,
    _longest_common_prefix_len,
    _serialize_messages_for_prefix,
)
from async_rua.contracts import (
    ActionCommand,
    CommandResult,
    FlushEvent,
    InFlightStatus,
    InferenceResponse,
    RobotState,
    SceneObject,
    TaskSpec,
    WorldSnapshot,
    make_id,
    now_ns,
)
from async_rua.contracts.mocks import (
    MockEventRecorder,
    MockPerceptionSource,
    MockRobotHAL,
)
from async_rua.flush_guard.epoch_guard import EpochFlushGuard
from async_rua.primitives.library import make_command, validate_primitive_args
from async_rua.scheduler.hybrid_scheduler import (
    AsyncScheduler,
    SchedulerConfig,
    _STATIC_FIXTURE_KEYWORDS,
)
from async_rua.scheduler.vllm_client import PreemptableVLLMClient
from async_rua.sim_wallclock.libero_adapter import (
    LIBERO_WORKSPACE_BOUNDS,
    LiberoRuaHarnessAdapter,
    _mat_to_quat_xyzw,
    _topdown_tool_rot,
)
from async_rua.tests.test_libero_adapter_v12 import FakeLiberoRobot, FakeLiberoSim


def _make_state(
    *,
    eef_pose: Optional[list[float]] = None,
    eef_speed_mps: float = 0.0,
    wrench_6d: Optional[list[float]] = None,
    motion_mode: Any = "idle",
    in_flight_cmd: Optional[InFlightStatus] = None,
    is_holding_object: bool = False,
) -> RobotState:
    return RobotState(
        monotonic_ns=now_ns(),
        eef_pose=eef_pose or [0.40, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0],
        eef_vel=[eef_speed_mps, 0.0, 0.0, 0.0, 0.0, 0.0],
        eef_speed_mps=eef_speed_mps,
        gripper_width=0.08,
        wrench_6d=wrench_6d or [0.0] * 6,
        in_flight_cmd=in_flight_cmd,
        is_holding_object=is_holding_object,
        motion_mode=motion_mode,
    )


def _make_snapshot(
    *,
    epoch_id: int = 1,
    turn_tag: int = 1,
    cams: tuple[str, ...] = ("agentview", "wrist"),
) -> WorldSnapshot:
    ts = now_ns()
    frames = {cam: f"\xff\xd8{cam.upper()}_{turn_tag}\xff\xd9".encode("latin1") for cam in cams}
    return WorldSnapshot(
        monotonic_ns=ts,
        epoch_id=epoch_id,
        rgb_frames=frames,
        scene_objects=[
            SceneObject(
                obj_id="obj_1",
                label="black_bowl",
                pos_xyz=(0.44, -0.14, 0.04),
                quat_xyzw=(0.0, 0.0, 0.0, 1.0),
                bbox_xyz=(0.08, 0.08, 0.05),
                conf=0.95,
                age_ms=5,
                status="tracked",
                last_seen_ns=ts,
            )
        ],
        eef_pose=[0.35, 0.0, 0.28, 0.0, 0.0, 0.0, 1.0],
        gripper_width=0.08,
        wrench_6d=[0.0] * 6,
        in_flight_cmd=None,
        frame_timestamps_ns={cam: ts for cam in cams},
        max_skew_ms=1.5,
        eef_speed_mps=0.0,
        is_holding_object=False,
    )


# ----------------------------------------------------------------------
# 1. LIBERO Step-Budget-Safe Clock Mode (`eval_pause_idle`) & Resolution
# ----------------------------------------------------------------------


def test_eval_pause_idle_preserves_step_budget_while_idle_and_steps_during_motion() -> None:
    sim = FakeLiberoSim(horizon=220)
    robot = FakeLiberoRobot(sim)
    adapter = LiberoRuaHarnessAdapter(
        sim=sim,
        robot=robot,
        robot_factory=FakeLiberoRobot,
        clock_mode="eval_pause_idle",
    )
    assert adapter.clock_mode == "eval_pause_idle"

    with adapter:
        sim.bind_owner_thread(adapter._thread.ident)  # type: ignore[union-attr]

        # Simulate long LLM thinking pause while idle -> ZERO LIBERO steps burned!
        time.sleep(0.35)
        assert sim.steps == 0, f"eval_pause_idle burned {sim.steps} steps during idle"
        assert robot.step_calls == 0
        assert adapter.sim_step_count == 0
        assert adapter.sim_time_s == pytest.approx(0.0)

        # Dispatch real motion -> steps accurately at 20 Hz to reach target.
        target = [0.46, -0.10, 0.18]
        cmd = make_command("move_to", 1, {"target_xyz": target, "speed_mps": 0.22})
        res = adapter.execute_sync(cmd, timeout_s=5.0)
        assert res.status == "completed"
        steps_after_motion = sim.steps
        assert steps_after_motion >= 5
        assert adapter.sim_step_count == steps_after_motion
        assert np.linalg.norm(np.array(adapter.get_state().eef_pose[:3]) - np.array(target)) < 0.015

        # Once settled & idle again -> ZERO additional steps burned while LLM thinks!
        time.sleep(0.30)
        assert sim.steps == steps_after_motion, (
            f"eval_pause_idle kept stepping after motion settled: {steps_after_motion} -> {sim.steps}"
        )
        assert robot.step_calls == steps_after_motion
        assert sim.cross_thread_violations == []


def test_from_libero_task_defaults_image_size_512_and_eval_pause_idle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class _StubSim(FakeLiberoSim):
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
            # Return smaller 64x48 frames from observe() to verify smaller test frames are preserved
            super().__init__(task=task, img_w=64, img_h=48)
            captured["size"] = size

    mod_pkg = types.ModuleType("rua_harness")
    mod_benches = types.ModuleType("rua_harness.benches")
    mod_libero = types.ModuleType("rua_harness.benches.libero")
    mod_proto = types.ModuleType("rua_harness.benches.libero.protocol")
    mod_sim = types.ModuleType("rua_harness.benches.libero.sim")
    mod_ctrl = types.ModuleType("rua_harness.benches.libero.control")
    mod_proto.task_name = lambda suite, idx: f"{suite}_t{int(idx)}"  # type: ignore[attr-defined]
    mod_proto.parse_task = lambda task: (task.rsplit("_t", 1)[0], int(task.rsplit("_t", 1)[1]))  # type: ignore[attr-defined]
    mod_sim.LiberoSim = _StubSim  # type: ignore[attr-defined]
    mod_ctrl.Robot = FakeLiberoRobot  # type: ignore[attr-defined]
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

    adapter = LiberoRuaHarnessAdapter.from_libero_task("libero_spatial", 0, seed=0)
    try:
        # LiberoSim construction is deferred until start() so EGL stays thread-affine.
        assert "size" not in captured
        assert adapter.clock_mode == "eval_pause_idle"
        assert LIBERO_WORKSPACE_BOUNDS == {
            "x": (0.05, 0.90),
            "y": (-0.55, 0.55),
            "z": (-0.05, 0.80),
        }
        with adapter:
            assert captured["size"] == 512
            time.sleep(0.10)
            frames = adapter.get_rgbd_frames()
            assert frames["agentview"].rgb.shape == (48, 64, 3)
    finally:
        adapter.close()


# ----------------------------------------------------------------------
# 2. `is_episode_over()` Stops Stepping & Terminates AsyncScheduler Cleanly
# ----------------------------------------------------------------------


def test_is_episode_over_stops_stepping_and_rejects_new_motions() -> None:
    sim = FakeLiberoSim(horizon=4)
    robot = FakeLiberoRobot(sim)
    with LiberoRuaHarnessAdapter(sim=sim, robot=robot, enable_rendering=False) as adapter:
        sim.bind_owner_thread(adapter._thread.ident)  # type: ignore[union-attr]
        assert adapter.is_episode_over() is False

        # Wait until the 4-step horizon expires
        deadline = time.monotonic() + 2.0
        while not adapter.is_episode_over() and time.monotonic() < deadline:
            time.sleep(0.02)

        assert adapter.is_episode_over() is True
        frozen_steps = sim.steps
        assert frozen_steps == 4

        # Stepping must stop completely once over == True
        time.sleep(0.20)
        assert sim.steps == frozen_steps

        # New motions must be rejected cleanly with status="aborted", message="episode_over"
        rej = adapter.send_motion(make_command("move_to", 1, {"target_xyz": [0.45, 0.0, 0.20]}))
        assert rej.status == "aborted"
        assert rej.message == "episode_over"
        assert sim.cross_thread_violations == []


@pytest.mark.parametrize("mode", ["m1_sequential", "m2_lookahead"])
def test_scheduler_terminates_cleanly_when_is_episode_over_true(mode: Any) -> None:
    class _LoopingMoveClient:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(
            self,
            messages: Any,
            *,
            epoch_id: int,
            request_id: str,
            **kwargs: Any,
        ) -> InferenceResponse:
            self.calls += 1
            await asyncio.sleep(0.01)
            cmd = make_command("move_to", epoch_id, {"target_xyz": [0.55, 0.12, 0.18]})
            return InferenceResponse(
                request_id=request_id,
                epoch_id=epoch_id,
                commands=[cmd],
                raw_text="{}",
                latency_ms=10.0,
            )

        async def abort_request(self, request_id: str, reason: str = "") -> bool:
            return False

        async def abort_all(self, reason: str = "") -> int:
            return 0

        def get_ema_latency_ms(self) -> float:
            return 10.0

    async def _run() -> None:
        sim = FakeLiberoSim(horizon=5)
        robot = FakeLiberoRobot(sim)
        with LiberoRuaHarnessAdapter(
            sim=sim,
            robot=robot,
            enable_rendering=False,
            clock_mode="wallclock_realtime",
        ) as hal:
            guard = EpochFlushGuard.for_libero(hal=hal)
            ctx = ThreeSectionContextManager(include_images=False)
            client = _LoopingMoveClient()
            perception = MockPerceptionSource()
            recorder = MockEventRecorder()
            sched = AsyncScheduler(
                hal=hal,
                perception=perception,
                flush_guard=guard,
                context_manager=ctx,
                inference_client=client,  # type: ignore[arg-type]
                recorder=recorder,
                config=SchedulerConfig(mode=mode, max_steps=30, timeout_s=4.0, poll_interval_ms=10.0),
            )
            spec = TaskSpec(
                task_id="libero_horizon_test",
                instruction="move repeatedly until horizon",
                objects=[],
                goal={},
                timeout_s=4.0,
            )
            t0 = time.monotonic()
            result = await sched.run_episode(spec)
            elapsed = time.monotonic() - t0

            assert elapsed < 2.5, f"Scheduler hung instead of exiting on episode_over ({elapsed:.2f}s)"
            assert result.details["episode_over"] is True
            assert hal.is_episode_over() is True
            assert result.success is False

    asyncio.run(_run())


# ----------------------------------------------------------------------
# 3. Sim-Thread Exception Watchdog (Never Hang Silently!)
# ----------------------------------------------------------------------


def test_sim_thread_exception_watchdog_aborts_waiters_and_exposes_error() -> None:
    class _CrashingRobot(FakeLiberoRobot):
        def __init__(self, sim: FakeLiberoSim, crash_on_step: int = 3) -> None:
            super().__init__(sim)
            self._crash_on_step = crash_on_step

        def step(self, arm6: np.ndarray, **extra: Any) -> bool:
            if self.step_calls >= self._crash_on_step:
                raise RuntimeError("mujoco_nan_explosion")
            return super().step(arm6, **extra)

    sim = FakeLiberoSim()
    robot = _CrashingRobot(sim, crash_on_step=3)
    adapter = LiberoRuaHarnessAdapter(
        sim=sim,
        robot=robot,
        enable_rendering=False,
        clock_mode="eval_pause_idle",
    )
    adapter.start()
    try:
        assert adapter.is_running is True
        assert adapter.thread_error is None

        cmd = make_command("move_to", 1, {"target_xyz": [0.60, 0.20, 0.14], "speed_mps": 0.15})
        sub = adapter.send_motion(cmd)
        assert sub.status == "accepted"

        # wait_for_cmd() MUST wake promptly with status="aborted" & sim_thread_error (never hang 10s!)
        t0 = time.monotonic()
        res = adapter.wait_for_cmd(cmd.cmd_id, timeout_s=8.0)
        wait_s = time.monotonic() - t0

        assert wait_s < 2.0, f"wait_for_cmd hung for {wait_s:.2f}s on sim thread crash"
        assert res.status == "aborted"
        assert "sim_thread_error" in res.message
        assert "mujoco_nan_explosion" in res.message
        assert isinstance(adapter.thread_error, RuntimeError)
        assert adapter.is_running is False

        # get_state() must still return cleanly without hanging, and new motions fail fast.
        st = adapter.get_state()
        assert len(st.eef_pose) == 7
        rej = adapter.send_motion(make_command("move_to", 1, {"target_xyz": [0.42, 0.0, 0.24]}))
        assert rej.status == "aborted"
        assert "sim_thread_error" in rej.message
    finally:
        adapter.stop()


# ----------------------------------------------------------------------
# 4. FT Sensor Rotation + Gravity Tare, Arm.history Drain, Quat Fallback, Retract Guard
# ----------------------------------------------------------------------


def test_ft_sensor_gravity_tare_and_robosuite_frame_rotation() -> None:
    # Part A: Static gripper weight bias [0, 0, -9.8, 0, 0, 0] via explicit sim wrench -> ~0 N idle,
    #         while real +10 N contact still triggers L2 compliant retract!
    sim = FakeLiberoSim()
    sim._sim_wrench = np.array([0.0, 0.0, -9.8, 0.0, 0.0, 0.0], dtype=np.float64)
    robot = FakeLiberoRobot(sim)
    with LiberoRuaHarnessAdapter(sim=sim, robot=robot, enable_rendering=False) as adapter:
        sim.bind_owner_thread(adapter._thread.ident)  # type: ignore[union-attr]
        time.sleep(0.10)

        # Auto-tared at startup: idle force norm is ~0 N (no false 8 N L2 flush storm!)
        assert np.allclose(adapter.ft_bias_6d, [0.0, 0.0, -9.8, 0.0, 0.0, 0.0], atol=1e-6)
        st_idle = adapter.get_state()
        assert st_idle.force_norm_n() < 0.2

        guard = EpochFlushGuard.for_libero(hal=adapter, default_l2_force_limit_n=8.0)
        assert guard.check_safety(st_idle) is None

        # Real +10 N contact on top of -9.8 N static weight -> +0.2 N raw -> +10.0 N tared -> triggers L2!
        sim._sim_wrench = np.array([0.0, 0.0, -9.8 + 10.0, 0.0, 0.0, 0.0], dtype=np.float64)
        time.sleep(0.12)
        st_contact = adapter.get_state()
        assert st_contact.force_norm_n() == pytest.approx(10.0, abs=0.2)
        ev = guard.check_safety(st_contact)
        assert ev is not None and ev.level == "L2_COMPLIANT_ABORT"
        assert adapter.get_state().motion_mode == "compliant_retract"

        # Explicit tare_wrench() re-zeros cleanly on the sim thread without cross-thread violation.
        sim._sim_wrench = np.array([0.0, 0.0, -7.5, 0.0, 0.0, 0.0], dtype=np.float64)
        bias = adapter.tare_wrench()
        assert bias[2] == pytest.approx(-7.5, abs=1e-5)
        assert adapter.get_state().force_norm_n() < 0.2
        assert sim.cross_thread_violations == []

    # Part B: MuJoCo named sensor `gripper0_right_force_ee` rotated from sensor site frame into arm frame!
    @dataclass
    class _SensorHandle:
        id: int

    class _FakeMuJoCoModel:
        def __init__(self) -> None:
            self._sensors = {"gripper0_right_force_ee": 0, "gripper0_right_torque_ee": 1}
            self.sensor_adr = np.array([0, 3], dtype=np.int64)
            self.sensor_objid = np.array([0, 0], dtype=np.int64)

        def sensor(self, name: str) -> _SensorHandle:
            if name not in self._sensors:
                raise KeyError(name)
            return _SensorHandle(id=self._sensors[name])

    sim_mj = FakeLiberoSim()
    sim_mj.model = _FakeMuJoCoModel()  # type: ignore[attr-defined]
    sim_mj.site_id = 0  # type: ignore[attr-defined]
    # Sensor site points +z straight down in world (R_world_site = diag(-1, 1, -1))
    r_site_0 = np.diag([-1.0, 1.0, -1.0])
    sim_mj.data.site_xmat = np.array([r_site_0.reshape(-1)], dtype=np.float64)  # type: ignore[attr-defined]
    # MuJoCo mjSENS_FORCE reports parent-on-child force: holding gripper against -9.8 N gravity
    # exerts +9.8 N world (+z_world), which is -9.8 N along downward-pointing local site +z.
    # Negated into external-reaction-on-hand frame: -(R @ [0, 0, -9.8]) = [0, 0, -9.8] N!
    sim_mj.data.sensordata = np.array([0.0, 0.0, -9.8, 0.0, 0.0, 0.0], dtype=np.float64)  # type: ignore[attr-defined]

    robot_mj = FakeLiberoRobot(sim_mj)
    with LiberoRuaHarnessAdapter(sim=sim_mj, robot=robot_mj, enable_rendering=False) as adapter_mj:
        time.sleep(0.10)
        # Rotated & negated into reaction-on-hand arm frame: -(R @ [0, 0, -9.8]) = [0, 0, -9.8]!
        assert adapter_mj.ft_bias_6d[:3] == pytest.approx([0.0, 0.0, -9.8], abs=1e-5)
        assert adapter_mj.get_state().force_norm_n() < 0.2

        # Rotate site by 90 deg around arm Z (yaw) — local gravity still maps to arm [0, 0, -9.8]!
        r_yaw90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        sim_mj.data.site_xmat[0] = (r_yaw90 @ r_site_0).reshape(-1)  # type: ignore[attr-defined]
        time.sleep(0.10)
        assert adapter_mj.get_state().force_norm_n() < 0.2

        # Apply +10 N arm-frame +x reaction force on hand (parent-on-child = -10 N x, +9.8 N z)
        r_cur = r_yaw90 @ r_site_0
        f_arm_parent_on_child = np.array([-10.0, 0.0, 9.8], dtype=np.float64)
        sim_mj.data.sensordata[:3] = r_cur.T @ f_arm_parent_on_child  # type: ignore[attr-defined]
        time.sleep(0.10)
        st_rot = adapter_mj.get_state()
        assert st_rot.wrench_6d[:3] == pytest.approx([10.0, 0.0, 0.0], abs=0.2)
        assert st_rot.force_norm_n() == pytest.approx(10.0, abs=0.2)


def test_arm_history_drained_via_take_history_on_sim_thread() -> None:
    class _HistoryRobot(FakeLiberoRobot):
        def __init__(self, sim: FakeLiberoSim) -> None:
            super().__init__(sim)
            self.history: list[np.ndarray] = []
            self.take_history_calls: int = 0
            self.max_history_len_seen: int = 0

        def step(self, arm6: np.ndarray, **extra: Any) -> bool:
            alive = super().step(arm6, **extra)
            self.history.append(np.zeros(8, dtype=np.float32))
            self.max_history_len_seen = max(self.max_history_len_seen, len(self.history))
            return alive

        def take_history(self) -> np.ndarray:
            self.sim._assert_thread("robot.take_history")
            self.take_history_calls += 1
            rows = np.stack(self.history) if self.history else np.zeros((0, 8), np.float32)
            self.history = []
            return rows

    sim = FakeLiberoSim()
    robot = _HistoryRobot(sim)
    with LiberoRuaHarnessAdapter(sim=sim, robot=robot, enable_rendering=False) as adapter:
        sim.bind_owner_thread(adapter._thread.ident)  # type: ignore[union-attr]
        time.sleep(0.55)  # ~11 steps at 20 Hz
        assert robot.step_calls >= 8
        assert robot.take_history_calls >= 1
        assert len(robot.history) < 10
        assert robot.max_history_len_seen <= 6
        assert sim.cross_thread_violations == []


def test_identity_quaternion_fallback_is_xyzw_0001(monkeypatch: pytest.MonkeyPatch) -> None:
    import async_rua.sim_wallclock.libero_adapter as adapter_mod

    # Regular identity matrix produces [0, 0, 0, 1] (xyzw)
    assert _mat_to_quat_xyzw(np.eye(3, dtype=np.float64)) == pytest.approx([0.0, 0.0, 0.0, 1.0])
    # Non-finite matrix returns identity xyzw [0, 0, 0, 1]
    assert _mat_to_quat_xyzw(np.full((3, 3), np.nan, dtype=np.float64)) == [0.0, 0.0, 0.0, 1.0]

    # Directly exercise the `norm < 1e-12` fallback branch -> MUST return [0, 0, 0, 1] (NOT [1, 0, 0, 0]!)
    real_sqrt = adapter_mod.math.sqrt
    calls = {"n": 0}

    def _sqrt_zero_on_norm(val: float) -> float:
        calls["n"] += 1
        return 0.0 if calls["n"] >= 2 else real_sqrt(val)

    monkeypatch.setattr(adapter_mod.math, "sqrt", _sqrt_zero_on_norm)
    assert _mat_to_quat_xyzw(np.eye(3, dtype=np.float64)) == [0.0, 0.0, 0.0, 1.0]


def test_wait_and_keep_going_do_not_cancel_active_compliant_retract() -> None:
    sim = FakeLiberoSim()
    robot = FakeLiberoRobot(sim)
    with LiberoRuaHarnessAdapter(sim=sim, robot=robot, enable_rendering=False) as adapter:
        sim.bind_owner_thread(adapter._thread.ident)  # type: ignore[union-attr]

        move_cmd = make_command("move_to", 1, {"target_xyz": [0.55, 0.16, 0.12]})
        assert adapter.send_motion(move_cmd).status == "accepted"
        time.sleep(0.15)
        z_before = adapter.get_state().eef_pose[2]

        st_ret = adapter.compliant_retract(distance_m=0.06, reason="contact_spike", new_epoch=2)
        assert st_ret.motion_mode == "compliant_retract"
        assert adapter._retract_traj is not None

        # Sending wait AND keep_going MUST NOT cancel _retract_traj or clear _motion_mode!
        res_kg = adapter.send_motion(make_command("keep_going", 2))
        assert res_kg.status == "noop"
        assert adapter._motion_mode == "compliant_retract"
        assert adapter._retract_traj is not None

        res_wait = adapter.send_motion(make_command("wait", 2, {"duration_s": 0.25}))
        assert res_wait.status == "noop"
        assert adapter._motion_mode == "compliant_retract"
        assert adapter._retract_traj is not None

        # A rejected T2_BARRIER command arriving during active compliant_retract MUST NOT cancel it!
        res_t2 = adapter.send_motion(make_command("grasp", 2, {"width_m": 0.0}))
        assert res_t2.status == "rejected_barrier"
        assert adapter._motion_mode == "compliant_retract"
        assert adapter._retract_traj is not None

        # Retract must proceed to completion (+z lift) uninterrupted, then settle cleanly to idle
        time.sleep(0.55)
        st_after = adapter.get_state()
        assert st_after.motion_mode == "idle"
        assert st_after.eef_speed_mps <= 0.025
        assert st_after.eef_pose[2] >= z_before + 0.045
        assert sim.cross_thread_violations == []


def test_eval_pause_idle_soft_hold_escalated_to_retract_or_estop_never_leaks_steps() -> None:
    """Regression: soft_hold -> compliant_retract / hard_estop must clear _soft_hold_brake_steps."""
    sim = FakeLiberoSim(horizon=220)
    robot = FakeLiberoRobot(sim)
    with LiberoRuaHarnessAdapter(
        sim=sim,
        robot=robot,
        enable_rendering=False,
        clock_mode="eval_pause_idle",
    ) as adapter:
        sim.bind_owner_thread(adapter._thread.ident)  # type: ignore[union-attr]

        # 1. Start moving -> soft_hold (sets _soft_hold_brake_steps=2) -> escalate to compliant_retract
        assert adapter.send_motion(make_command("move_to", 1, {"target_xyz": [0.60, 0.20, 0.14]})).status == "accepted"
        time.sleep(0.15)
        adapter.soft_hold("l1_preempt", new_epoch=2)
        assert adapter._soft_hold_brake_steps == 2

        adapter.compliant_retract(distance_m=0.04, reason="l2_escalate", new_epoch=3)
        assert adapter._soft_hold_brake_steps == 0

        # Wait for retract trajectory to finish, then confirm stepping pauses completely!
        time.sleep(0.45)
        steps_after_retract = sim.steps
        time.sleep(0.30)
        assert sim.steps == steps_after_retract, (
            f"Steps leaked after soft_hold->compliant_retract in eval_pause_idle: "
            f"{steps_after_retract} -> {sim.steps}"
        )

        # 2. Start moving -> soft_hold (sets _soft_hold_brake_steps=2) -> escalate to hard_estop
        assert adapter.send_motion(make_command("move_to", 3, {"target_xyz": [0.42, -0.18, 0.22]})).status == "accepted"
        time.sleep(0.15)
        adapter.soft_hold("l1_preempt_2", new_epoch=4)
        assert adapter._soft_hold_brake_steps == 2

        adapter.hard_estop("l3_escalate", new_epoch=5)
        assert adapter._soft_hold_brake_steps == 0
        time.sleep(0.08)
        steps_at_estop = sim.steps
        time.sleep(0.30)
        assert sim.steps == steps_at_estop, (
            f"Steps leaked after soft_hold->hard_estop in eval_pause_idle: "
            f"{steps_at_estop} -> {sim.steps}"
        )
        assert sim.cross_thread_violations == []


# ----------------------------------------------------------------------
# 5. EpochFlushGuard Target-Point Validation & `for_libero()` Workspace Box
# ----------------------------------------------------------------------


def test_epoch_guard_target_xyz_validation_and_for_libero_bounds() -> None:
    recorder = MockEventRecorder()
    default_guard = EpochFlushGuard(recorder=recorder)
    libero_guard = EpochFlushGuard.for_libero(recorder=recorder)
    idle = _make_state(motion_mode="idle", eef_speed_mps=0.0)

    # Public workspace_bounds property matches canonical LIBERO bounds
    assert libero_guard.workspace_bounds == (
        LIBERO_WORKSPACE_BOUNDS["x"],
        LIBERO_WORKSPACE_BOUNDS["y"],
        LIBERO_WORKSPACE_BOUNDS["z"],
    )

    # Out-of-bounds target_xyz is rejected cleanly BEFORE dispatch (prevents L3 breach!)
    bad_x = ActionCommand(
        cmd_id="cmd_bad_x",
        epoch_id=1,
        tier="T1_BLENDABLE",
        name="move_to",
        args={"target_xyz": [1.20, 0.0, 0.20]},
    )
    ok, reason = default_guard.validate_command(bad_x, idle)
    assert not ok
    assert reason.startswith("target_out_of_workspace:")

    # 3-element numpy arrays are accepted (valid inside bounds, rejected outside bounds)
    ok_np, reason_np = libero_guard.validate_command(
        ActionCommand(
            cmd_id="cmd_np_ok",
            epoch_id=1,
            tier="T1_BLENDABLE",
            name="move_to",
            args={"target_xyz": np.array([0.45, 0.0, -0.04], dtype=np.float64)},
        ),
        idle,
    )
    assert ok_np, reason_np

    ok_np_bad, reason_np_bad = libero_guard.validate_command(
        ActionCommand(
            cmd_id="cmd_np_bad",
            epoch_id=1,
            tier="T1_BLENDABLE",
            name="move_to",
            args={"target_xyz": np.array([1.50, 0.0, 0.10], dtype=np.float64)},
        ),
        idle,
    )
    assert not ok_np_bad
    assert reason_np_bad.startswith("target_out_of_workspace:")

    # Non-sequence / string target_xyz is cleanly rejected
    ok_str, reason_str = libero_guard.validate_command(
        ActionCommand(
            cmd_id="cmd_str_bad",
            epoch_id=1,
            tier="T1_BLENDABLE",
            name="move_to",
            args={"target_xyz": "0.45,0.0,0.2"},
        ),
        idle,
    )
    assert not ok_str
    assert reason_str.startswith("target_out_of_workspace:")

    bad_z_default = ActionCommand(
        cmd_id="cmd_low_z",
        epoch_id=1,
        tier="T1_BLENDABLE",
        name="move_to",
        args={"target_xyz": [0.45, 0.0, -0.04]},
    )
    ok_def, reason_def = default_guard.validate_command(bad_z_default, idle)
    assert not ok_def
    assert reason_def.startswith("target_out_of_workspace:")

    # EpochFlushGuard.for_libero() matches FLOOR_Z = -0.05 -> allows z = -0.04!
    ok_lib, reason_lib = libero_guard.validate_command(bad_z_default, idle)
    assert ok_lib, reason_lib
    assert libero_guard.check_workspace_bounds([0.45, 0.0, -0.04])[0] is True

    # Below LIBERO FLOOR_Z (-0.06 < -0.05) is still rejected!
    below_floor = ActionCommand(
        cmd_id="cmd_below_floor",
        epoch_id=1,
        tier="T2_BARRIER",
        name="place_on",
        args={"target_xyz": [0.45, 0.0, -0.06]},
    )
    ok_floor, reason_floor = libero_guard.validate_command(below_floor, idle)
    assert not ok_floor
    assert reason_floor.startswith("target_out_of_workspace:")

    # z_offset_m pushing effective target above z_max is also rejected!
    high_offset = ActionCommand(
        cmd_id="cmd_high_off",
        epoch_id=1,
        tier="T1_BLENDABLE",
        name="approach_object",
        args={"target_xyz": [0.45, 0.0, 0.72], "z_offset_m": 0.15},
    )
    ok_off, reason_off = libero_guard.validate_command(high_offset, idle)
    assert not ok_off
    assert reason_off.startswith("target_out_of_workspace:")


# ----------------------------------------------------------------------
# 6. Prompt-Legal Minimum Speed (`speed_mps = 0.01`)
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,args",
    [
        ("move_to", {"target_xyz": [0.45, 0.0, 0.18], "speed_mps": 0.01}),
        ("approach_object", {"target_xyz": [0.45, 0.0, 0.05], "z_offset_m": 0.08, "speed_mps": 0.01}),
        ("lift", {"delta_z": 0.10, "speed_mps": 0.01}),
        ("transport_to", {"target_xyz": [0.50, 0.10, 0.15], "speed_mps": 0.01}),
        ("grasp", {"target_xyz": [0.45, 0.0, 0.04], "speed_mps": 0.01}),
        ("place_on", {"target_xyz": [0.50, 0.10, 0.05], "speed_mps": 0.01}),
        ("compliant_insert", {"delta_z": -0.03, "speed_mps": 0.01}),
    ],
)
def test_speed_mps_0_01_passes_validate_primitive_args(name: str, args: dict[str, Any]) -> None:
    ok, reason = validate_primitive_args(name, args)
    assert ok, f"{name} with speed_mps=0.01 failed: {reason}"

    bad_args = dict(args, speed_mps=0.005)
    ok_bad, reason_bad = validate_primitive_args(name, bad_args)
    assert not ok_bad
    assert "below minimum 0.01" in reason_bad


# ----------------------------------------------------------------------
# 7. Bounded RCR Folding Under `force=True` Flushes & Compact Frame Notes
# ----------------------------------------------------------------------


def test_bounded_rcr_fold_caps_lines_under_force_flushes_and_preserves_prefix_between_folds() -> None:
    ctx = ThreeSectionContextManager(
        max_image_turns=2,
        include_images=False,
        max_rcr_lines=8,
    )
    ctx.reset("Long multi-flush LIBERO task.", DEFAULT_PRIMITIVES_DOC)

    # First 7 settled commands stay strictly append-only (0 folds yet)
    for i in range(1, 8):
        cmd = make_command("move_to", 1, {"target_xyz": [0.45, 0.0, 0.15]}, cmd_id=f"c_{i}")
        ctx.record_command_dispatched(cmd)
        ctx.record_command_settled(CommandResult(cmd_id=cmd.cmd_id, epoch_id=1, status="completed", duration_ms=50.0))

    assert len(ctx.get_rcr_lines()) == 7
    assert ctx.rcr_fold_count == 0
    prev_bytes = _serialize_messages_for_prefix(ctx.build_messages(_make_snapshot(epoch_id=1, turn_tag=1)))

    # 8th entry stays strictly append-only (hits exact cap=8 without folding yet)
    cmd8 = make_command("move_to", 1, {"target_xyz": [0.45, 0.0, 0.12]}, cmd_id="c_8")
    ctx.record_command_dispatched(cmd8)
    ctx.record_command_settled(CommandResult(cmd_id="c_8", epoch_id=1, status="completed", duration_ms=50.0))
    assert len(ctx.get_rcr_lines()) == 8
    assert ctx.rcr_fold_count == 0
    b8 = _serialize_messages_for_prefix(ctx.build_messages(_make_snapshot(epoch_id=1, turn_tag=2)))
    marker = ctx.get_rcr_lines()[6].encode("utf-8")
    assert _longest_common_prefix_len(prev_bytes, b8) >= prev_bytes.index(marker) + len(marker)

    # Now fire 20 forced flushes + settled commands -> MUST NEVER exceed max_rcr_lines=8!
    for ep in range(2, 22):
        cid = f"c_flush_{ep}"
        ctx.record_command_dispatched(
            make_command("move_to", ep - 1, {"target_xyz": [0.45, 0.0, 0.10]}, cmd_id=cid)
        )
        ctx.record_flush(
            FlushEvent(
                old_epoch=ep - 1,
                new_epoch=ep,
                level="L2_COMPLIANT_ABORT",
                reason="force_spike",
                actual_eef_pose=[0.44, 0.0, 0.12, 0.0, 0.0, 0.0, 1.0],
                contact_wrench_6d=[0.0, 0.0, 10.5, 0.0, 0.0, 0.0],
                aborted_cmd_ids=[cid],
                monotonic_ns=now_ns(),
            )
        )
        lines = ctx.get_rcr_lines()
        assert len(lines) <= 8, f"RCR exceeded max_rcr_lines=8: got {len(lines)}"
        assert lines[0].startswith("[RCR_SUMMARY ")

    assert ctx.rcr_fold_count >= 3
    assert not ctx.has_pending_ghosts()

    # Verify visual turn folding emits AT MOST 1 compact line per aged-out turn (NOT 2 lines for 2 cams!)
    ctx_vis = ThreeSectionContextManager(max_image_turns=2, include_images=True, max_rcr_lines=64)
    ctx_vis.reset("Visual folding compactness check.", DEFAULT_PRIMITIVES_DOC)
    for t in range(1, 6):
        ctx_vis.build_messages(_make_snapshot(epoch_id=1, turn_tag=t, cams=("agentview", "wrist")))
    vis_lines = ctx_vis.get_rcr_lines()
    # 5 turns with max_image_turns=2 -> turns 1, 2, 3 aged out -> exactly 3 compact lines (NOT 6!)
    assert len(vis_lines) == 3, f"Expected 3 compact lines (1/aged-out turn), got {len(vis_lines)}: {vis_lines}"


# ----------------------------------------------------------------------
# 8. Scheduler Hardening: M1 Failed-Grasp Queue Purge, Fixtures, & M2 Blend Guard
# ----------------------------------------------------------------------


def test_m1_failed_grasp_purges_remaining_transport_and_release_commands() -> None:
    class _MultiCmdClient:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(
            self,
            messages: Any,
            *,
            epoch_id: int,
            request_id: str,
            **kwargs: Any,
        ) -> InferenceResponse:
            self.calls += 1
            if self.calls == 1:
                cmds = [
                    make_command("grasp", epoch_id, {"width_m": 0.0}, cmd_id="cmd_grasp_miss"),
                    make_command("lift", epoch_id, {"delta_z": 0.14}, cmd_id="cmd_lift_skip"),
                    make_command("transport_to", epoch_id, {"target_xyz": [0.52, 0.12, 0.15]}, cmd_id="cmd_trans_skip"),
                    make_command("release", epoch_id, {"width_m": 0.08}, cmd_id="cmd_rel_skip"),
                ]
            else:
                cmds = [make_command("done", epoch_id, {"summary": "recovered"}, cmd_id="cmd_done")]
            return InferenceResponse(
                request_id=request_id,
                epoch_id=epoch_id,
                commands=cmds,
                raw_text="{}",
                latency_ms=5.0,
            )

        async def abort_request(self, request_id: str, reason: str = "") -> bool:
            return False

        async def abort_all(self, reason: str = "") -> int:
            return 0

        def get_ema_latency_ms(self) -> float:
            return 5.0

    class _EmptyGraspHAL(MockRobotHAL):
        def __init__(self) -> None:
            super().__init__()
            self.dispatched_names: list[str] = []

        def send_motion(self, cmd: ActionCommand) -> CommandResult:
            self.dispatched_names.append(cmd.name)
            res = super().send_motion(cmd)
            # Simulate missed grasp -> gripper closes empty, NOT holding!
            if cmd.name == "grasp":
                self.is_holding_object = False
                self.gripper_width = 0.0
            return CommandResult(
                cmd_id=cmd.cmd_id,
                epoch_id=cmd.epoch_id,
                status="completed",
                message="ok",
                actual_eef_pose=list(self.eef_pose),
                duration_ms=20.0,
                monotonic_ns=now_ns(),
            )

    async def _run() -> None:
        hal = _EmptyGraspHAL()
        guard = EpochFlushGuard(hal=hal)
        ctx = ThreeSectionContextManager(include_images=False)
        client = _MultiCmdClient()
        perception = MockPerceptionSource()
        recorder = MockEventRecorder()
        sched = AsyncScheduler(
            hal=hal,
            perception=perception,
            flush_guard=guard,
            context_manager=ctx,
            inference_client=client,  # type: ignore[arg-type]
            recorder=recorder,
            config=SchedulerConfig(mode="m1_sequential", max_steps=10, timeout_s=5.0),
        )
        spec = TaskSpec(
            task_id="m1_failed_grasp_purge",
            instruction="grasp bowl and place on plate",
            objects=[],
            goal={},
            timeout_s=5.0,
        )
        await sched.run_episode(spec)

        # Only `grasp` should have been dispatched — lift/transport/release MUST have been purged!
        assert hal.dispatched_names == ["grasp"], f"Unexpected commands after failed grasp: {hal.dispatched_names}"
        assert client.calls == 2
        discarded = [e for e in recorder.get_events() if e.event_type == "speculative_discarded"]
        assert len(discarded) == 1
        assert discarded[0].payload["reason"] == "grasp_not_holding"
        assert discarded[0].payload["cmd_ids"] == ["cmd_lift_skip", "cmd_trans_skip", "cmd_rel_skip"]

    asyncio.run(_run())


def test_static_fixture_keywords_ignore_libero_fixtures_but_flush_movable_objects() -> None:
    for kw in ("cabinet", "stove", "drawer", "microwave", "counter", "table", "shelf", "caddy", "rack", "sink"):
        assert kw in _STATIC_FIXTURE_KEYWORDS

    hal = MockRobotHAL()
    guard = EpochFlushGuard(hal=hal)
    ctx = ThreeSectionContextManager(include_images=False)
    perception = MockPerceptionSource()
    sched = AsyncScheduler(
        hal=hal,
        perception=perception,
        flush_guard=guard,
        context_manager=ctx,
        inference_client=None,  # type: ignore[arg-type]
        config=SchedulerConfig(auto_register_flush=False, auto_register_perception=False),
    )

    # Static LIBERO fixtures must NOT trigger L1 soft hold on perception jitter
    for fixture_label in ("wooden_cabinet_1", "flat_stove", "top_drawer", "microwave", "wooden_caddy", "kitchen_sink"):
        obj = SceneObject(
            obj_id=f"id_{fixture_label}",
            label=fixture_label,
            pos_xyz=(0.55, 0.20, 0.10),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            bbox_xyz=(0.20, 0.20, 0.20),
            conf=0.9,
            age_ms=10,
            status="tracked",
        )
        sched.on_target_moved(obj, 0.05)
    assert guard.epoch_id == 1

    # Movable LIBERO target (`plate` or `black_bowl`) moving > 2 cm MUST trigger L1 soft hold!
    plate = SceneObject(
        obj_id="id_plate",
        label="plate",
        pos_xyz=(0.55, 0.20, 0.04),
        quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        bbox_xyz=(0.18, 0.18, 0.03),
        conf=0.95,
        age_ms=10,
        status="tracked",
    )
    sched.on_target_moved(plate, 0.05)
    assert guard.epoch_id == 2


def test_m2_t1_response_respects_queued_blend_and_settles_without_orphaning() -> None:
    """Verify Section C defers T1 dispatch when queued_blend_cmd_id is active, leaving zero ghosts."""

    class _DeferredBlendHAL(MockRobotHAL):
        def __init__(self) -> None:
            super().__init__()
            self._active: Optional[ActionCommand] = None
            self._queued: Optional[ActionCommand] = None
            self._active_polls: int = 0
            self.dispatched_ids: list[str] = []
            self.results: dict[str, CommandResult] = {}

        def send_motion(self, cmd: ActionCommand) -> CommandResult:
            self.dispatched_ids.append(cmd.cmd_id)
            if self._active is None:
                self._active = cmd
                self._active_polls = 0
                self.motion_mode = "moving"
                return CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=cmd.epoch_id,
                    status="accepted",
                    message="started",
                    actual_eef_pose=list(self.eef_pose),
                    monotonic_ns=now_ns(),
                )
            # Queue cmd for deferred corner blend while self._active stays in-flight
            self._queued = cmd
            return CommandResult(
                cmd_id=cmd.cmd_id,
                epoch_id=cmd.epoch_id,
                status="blended",
                message="queued_for_corner_blend",
                actual_eef_pose=list(self.eef_pose),
                monotonic_ns=now_ns(),
            )

        def get_state(self) -> RobotState:
            if self._active is not None:
                self._active_polls += 1
                if self._active_polls >= 4:
                    done_cmd = self._active
                    self.results[done_cmd.cmd_id] = CommandResult(
                        cmd_id=done_cmd.cmd_id,
                        epoch_id=done_cmd.epoch_id,
                        status="completed",
                        message="blended_into_next" if self._queued else "completed",
                        actual_eef_pose=list(self.eef_pose),
                        duration_ms=40.0,
                        monotonic_ns=now_ns(),
                    )
                    self._active = self._queued
                    self._queued = None
                    self._active_polls = 0
                    if self._active is None:
                        self.motion_mode = "idle"
            inflight = (
                InFlightStatus(
                    cmd_id=self._active.cmd_id,
                    remaining_time_ms=max(10.0, 120.0 - 30.0 * self._active_polls),
                    planned_end_pose=list(self.eef_pose),
                    eef_speed_mps=0.10,
                    name=self._active.name,
                    tier=self._active.tier,
                    epoch_id=self._active.epoch_id,
                    progress=min(0.95, 0.25 * self._active_polls),
                )
                if self._active is not None
                else None
            )
            return RobotState(
                monotonic_ns=now_ns(),
                eef_pose=list(self.eef_pose),
                eef_vel=[0.0] * 6,
                eef_speed_mps=0.10 if inflight is not None else 0.0,
                gripper_width=0.08,
                wrench_6d=[0.0] * 6,
                in_flight_cmd=inflight,
                is_holding_object=False,
                motion_mode=self.motion_mode,
            )

        def wait_for_cmd(self, cmd_id: str, timeout_s: float = 10.0) -> CommandResult:
            return self.results.get(
                cmd_id,
                CommandResult(
                    cmd_id=cmd_id,
                    epoch_id=1,
                    status="completed",
                    message="ok",
                    actual_eef_pose=list(self.eef_pose),
                    duration_ms=40.0,
                    monotonic_ns=now_ns(),
                ),
            )

    class _ThreeMoveClient:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(
            self,
            messages: Any,
            *,
            epoch_id: int,
            request_id: str,
            **kwargs: Any,
        ) -> InferenceResponse:
            self.calls += 1
            if self.calls == 1:
                cmds = [
                    make_command("move_to", epoch_id, {"target_xyz": [0.45, -0.10, 0.18]}, cmd_id="m_1"),
                    make_command("move_to", epoch_id, {"target_xyz": [0.45, 0.00, 0.18]}, cmd_id="m_2"),
                    make_command("move_to", epoch_id, {"target_xyz": [0.45, 0.10, 0.18]}, cmd_id="m_3"),
                ]
            else:
                cmds = [make_command("done", epoch_id, {"summary": "all_blended"}, cmd_id="m_done")]
            return InferenceResponse(
                request_id=request_id,
                epoch_id=epoch_id,
                commands=cmds,
                raw_text="{}",
                latency_ms=5.0,
            )

        async def abort_request(self, request_id: str, reason: str = "") -> bool:
            return False

        async def abort_all(self, reason: str = "") -> int:
            return 0

        def get_ema_latency_ms(self) -> float:
            return 5.0

    async def _run() -> None:
        hal = _DeferredBlendHAL()
        guard = EpochFlushGuard(hal=hal)
        ctx = ThreeSectionContextManager(include_images=False)
        client = _ThreeMoveClient()
        sched = AsyncScheduler(
            hal=hal,
            perception=MockPerceptionSource(),
            flush_guard=guard,
            context_manager=ctx,
            inference_client=client,  # type: ignore[arg-type]
            config=SchedulerConfig(mode="m2_lookahead", max_steps=10, timeout_s=4.0, poll_interval_ms=8.0),
        )
        res = await sched.run_episode(
            TaskSpec(task_id="m2_blend_no_orphan", instruction="blend 3 moves", objects=[], goal={}, timeout_s=4.0)
        )
        assert res.details["done_signaled"] is True
        assert hal.dispatched_ids == ["m_1", "m_2", "m_3"]
        assert not ctx.has_pending_ghosts()
        rcr = ctx.get_rcr_lines()
        for cid in ("m_1", "m_2", "m_3"):
            assert any(cid in ln for ln in rcr), f"{cid} missing from RCR (orphaned!): {rcr}"

    asyncio.run(_run())


# ----------------------------------------------------------------------
# 9. Live LIBERO Regression Tests (Post-Retract Deadlock, Native Profile,
#    14 N L2 Threshold, and vLLM /metrics Prefix Cache Fallback)
# ----------------------------------------------------------------------


def test_eval_pause_idle_retract_settles_to_idle_and_allows_recovery_without_deadlock() -> None:
    """Regression (#55 P0): eval_pause_idle after L2 retract must settle to idle with speed <= 0.02."""

    class _ResidualVelocityRobot(FakeLiberoRobot):
        """Simulates MuJoCo residual inertia (~0.0375 m/s) right as retract finishes."""

        def __init__(self, sim: FakeLiberoSim, *, sticky_residual: bool = False) -> None:
            super().__init__(sim)
            self._sticky_residual = sticky_residual
            self._hold_steps_in_a_row = 0
            self._last_tcp = sim.tcp()[:3, 3].copy()

        def step(self, arm6: np.ndarray, **extra: Any) -> bool:
            prev = self.sim.tcp()[:3, 3].copy()
            alive = super().step(arm6, **extra)
            cur = self.sim.tcp()[:3, 3].copy()
            moved = float(np.linalg.norm(cur - prev))
            if moved < 0.002:
                self._hold_steps_in_a_row += 1
            else:
                self._hold_steps_in_a_row = 0
            self._last_tcp = cur
            return alive

        def velocity(self) -> tuple[np.ndarray, np.ndarray]:
            v, w = super().velocity()
            speed = float(np.linalg.norm(v))
            if self._sticky_residual:
                # Worst case: MuJoCo still reports 0.0375 m/s even after hold steps.
                if speed < 0.0375:
                    return np.array([0.0375, 0.0, 0.0], dtype=np.float64), w
                return v, w
            # Realistic case: 0.0375 m/s at end of retract, then damps below 0.025 after 1 hold step.
            if self._hold_steps_in_a_row == 0 and speed < 0.0375:
                return np.array([0.0375, 0.0, 0.0], dtype=np.float64), w
            if self._hold_steps_in_a_row == 1:
                return np.array([0.015, 0.0, 0.0], dtype=np.float64), w
            return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    for sticky in (False, True):
        sim = FakeLiberoSim(horizon=220)
        robot = _ResidualVelocityRobot(sim, sticky_residual=sticky)
        with LiberoRuaHarnessAdapter(
            sim=sim,
            robot=robot,
            enable_rendering=False,
            clock_mode="eval_pause_idle",
        ) as adapter:
            sim.bind_owner_thread(adapter._thread.ident)  # type: ignore[union-attr]
            guard = EpochFlushGuard.for_libero(hal=adapter, l2_debounce_ms=40.0)

            move_cmd = make_command("move_to", guard.epoch_id, {"target_xyz": [0.56, 0.14, 0.12]})
            assert adapter.send_motion(move_cmd).status == "accepted"
            time.sleep(0.15)
            z_before_retract = adapter.get_state().eef_pose[2]

            # Trigger L2 compliant_retract through EpochFlushGuard (16 N > 14 N LIBERO limit).
            adapter.inject_force_spike([0.0, 0.0, 16.0, 0.0, 0.0, 0.0], duration_ms=500.0)
            time.sleep(0.08)
            evt = guard.check_safety(adapter.get_state(), active_cmd=move_cmd)
            assert evt is not None and evt.level == "L2_COMPLIANT_ABORT"
            assert adapter.get_state().motion_mode == "compliant_retract"

            # Wait for retract trajectory + up to 2 settle steps to complete.
            deadline = time.monotonic() + 2.5
            while time.monotonic() < deadline:
                st = adapter.get_state()
                if st.motion_mode == "idle":
                    break
                time.sleep(0.025)

            st_settled = adapter.get_state()
            assert st_settled.motion_mode == "idle", (
                f"sticky={sticky}: expected idle after retract, got {st_settled.motion_mode}"
            )
            assert st_settled.eef_speed_mps <= 0.02, (
                f"sticky={sticky}: eef_speed_mps frozen at {st_settled.eef_speed_mps}"
            )
            assert st_settled.eef_pose[2] >= z_before_retract + 0.035
            assert adapter._retract_traj is None
            assert adapter._retract_settle_steps == 0

            # Pause-idle must not burn additional steps after retract settles.
            steps_settled = sim.steps
            time.sleep(0.25)
            assert sim.steps == steps_settled
            assert adapter.get_state().eef_speed_mps <= 0.02

            # Recovery move_to AND grasp MUST both pass EpochFlushGuard.validate_command() cleanly!
            rec_move = make_command(
                "move_to",
                guard.epoch_id,
                {"target_xyz": [0.46, -0.05, 0.18], "speed_mps": 0.22},
            )
            ok_move, reason_move = guard.validate_command(rec_move, adapter.get_state())
            assert ok_move, f"sticky={sticky}: recovery move_to rejected: {reason_move}"
            res_move = adapter.execute_sync(rec_move, timeout_s=4.0)
            assert res_move.status == "completed"

            # Let pause_idle zero speed if sticky residual velocity is active, then validate grasp.
            time.sleep(0.10)
            st_ready_grasp = adapter.get_state()
            rec_grasp = make_command("grasp", guard.epoch_id, {"width_m": 0.0})
            ok_grasp, reason_grasp = guard.validate_command(rec_grasp, st_ready_grasp)
            assert ok_grasp, f"sticky={sticky}: recovery grasp rejected: {reason_grasp}"
            res_grasp = adapter.execute_sync(rec_grasp, timeout_s=4.0)
            assert res_grasp.status == "completed"
            assert sim.cross_thread_violations == []


def test_from_libero_task_resolves_libero_profile_native_512_and_honors_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression (#55 P1): from_libero_task defaults to profile='libero' native 512x512 cameras."""
    import importlib.util

    repo_root = Path(__file__).resolve().parents[2]
    profiles_path = repo_root / "harness" / "src" / "rua_harness" / "benches" / "libero" / "profiles.py"
    spec = importlib.util.spec_from_file_location("rua_harness.benches.libero.profiles", profiles_path)
    assert spec is not None and spec.loader is not None
    real_profiles = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(real_profiles)

    captured_calls: list[dict[str, Any]] = []

    class _StubSim(FakeLiberoSim):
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
            captured_calls.append(
                {
                    "task": task,
                    "size": size,
                    "embodiment": embodiment,
                    "profile": profile,
                    "camera_config": camera_config,
                    "camera_view": camera_view,
                    "camera_seed": camera_seed,
                }
            )

    mod_pkg = types.ModuleType("rua_harness")
    mod_benches = types.ModuleType("rua_harness.benches")
    mod_libero = types.ModuleType("rua_harness.benches.libero")
    mod_proto = types.ModuleType("rua_harness.benches.libero.protocol")
    mod_sim = types.ModuleType("rua_harness.benches.libero.sim")
    mod_ctrl = types.ModuleType("rua_harness.benches.libero.control")
    mod_proto.task_name = lambda suite, idx: f"{suite}_t{int(idx)}"  # type: ignore[attr-defined]
    mod_proto.parse_task = lambda task: (task.rsplit("_t", 1)[0], int(task.rsplit("_t", 1)[1]))  # type: ignore[attr-defined]
    mod_sim.LiberoSim = _StubSim  # type: ignore[attr-defined]
    mod_ctrl.Robot = FakeLiberoRobot  # type: ignore[attr-defined]
    mod_libero.protocol = mod_proto  # type: ignore[attr-defined]
    mod_libero.profiles = real_profiles  # type: ignore[attr-defined]
    mod_libero.sim = mod_sim  # type: ignore[attr-defined]
    mod_libero.control = mod_ctrl  # type: ignore[attr-defined]

    for name, mod in (
        ("rua_harness", mod_pkg),
        ("rua_harness.benches", mod_benches),
        ("rua_harness.benches.libero", mod_libero),
        ("rua_harness.benches.libero.protocol", mod_proto),
        ("rua_harness.benches.libero.profiles", real_profiles),
        ("rua_harness.benches.libero.sim", mod_sim),
        ("rua_harness.benches.libero.control", mod_ctrl),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    # 1. Default profile="libero" -> native 512x512 LIBERO view (NOT calibrated FR3 1280x720!)
    a_default = LiberoRuaHarnessAdapter.from_libero_task("libero_spatial", 0, seed=0)
    with a_default:
        pass
    a_default.close()
    assert captured_calls[-1] == {
        "task": "libero_spatial_t0",
        "size": 512,
        "embodiment": "panda",
        "profile": "libero",
        "camera_config": "native",
        "camera_view": "native",
        "camera_seed": 0,
    }

    # 2. Explicit image_size override honored while retaining native camera config/view.
    a_img = LiberoRuaHarnessAdapter.from_libero_task("libero_spatial", 0, seed=0, image_size=256)
    with a_img:
        pass
    a_img.close()
    assert captured_calls[-1]["size"] == 256
    assert captured_calls[-1]["camera_config"] == "native"
    assert captured_calls[-1]["camera_view"] == "native"

    # 3. Explicit calibrated camera_config override clears incompatible camera_view="native".
    a_cal = LiberoRuaHarnessAdapter.from_libero_task(
        "libero_spatial", 0, seed=0, camera_config="/tmp/custom.cameras.json"
    )
    with a_cal:
        pass
    a_cal.close()
    assert captured_calls[-1]["camera_config"] == "/tmp/custom.cameras.json"
    assert captured_calls[-1]["camera_view"] is None

    # 4. Explicit camera_config + camera_view override honored together.
    a_cal_view = LiberoRuaHarnessAdapter.from_libero_task(
        "libero_spatial", 0, seed=0, camera_config="/tmp/custom.cameras.json", camera_view="front"
    )
    with a_cal_view:
        pass
    a_cal_view.close()
    assert captured_calls[-1]["camera_config"] == "/tmp/custom.cameras.json"
    assert captured_calls[-1]["camera_view"] == "front"

    # 5. Alternate profile="libero_robotiq" delegates to real profiles.resolve_profile.
    a_rob = LiberoRuaHarnessAdapter.from_libero_task(
        "libero_spatial", 0, seed=0, profile="libero_robotiq"
    )
    with a_rob:
        pass
    a_rob.close()
    assert captured_calls[-1]["profile"] == "libero_robotiq"
    assert captured_calls[-1]["camera_config"] != "native"
    assert captured_calls[-1]["camera_view"] == "random"


def test_epoch_guard_for_libero_l2_force_limit_14n_and_explicit_tightening() -> None:
    """Regression (#55 P2): LIBERO guard defaults to 14.0 N while preserving MuJoCo 8.0 N & explicit limits."""
    std_hal = MockRobotHAL()
    std_guard = EpochFlushGuard(hal=std_hal)
    assert std_guard.l2_force_limit_n == pytest.approx(8.0)

    libero_hal = MockRobotHAL()
    libero_guard = EpochFlushGuard.for_libero(hal=libero_hal)
    assert libero_guard.l2_force_limit_n == pytest.approx(14.0)

    graze_state = _make_state(wrench_6d=[0.0, 0.0, 8.5, 0.0, 0.0, 0.0], motion_mode="moving")
    heavy_state = _make_state(wrench_6d=[0.0, 0.0, 15.0, 0.0, 0.0, 0.0], motion_mode="moving")

    # Standard MuJoCo guard STILL trips L2 on 8.5 N!
    std_evt = std_guard.check_safety(graze_state)
    assert std_evt is not None and std_evt.level == "L2_COMPLIANT_ABORT"

    # LIBERO guard allows 8.5 N bowl-rim graze (no active_cmd, default stop_on_force_n=8.0, or explicit 14.0 N).
    assert libero_guard.check_safety(graze_state) is None
    default_move = ActionCommand(
        cmd_id="cmd_move_default",
        epoch_id=libero_guard.epoch_id,
        tier="T1_BLENDABLE",
        name="move_to",
    )
    assert default_move.stop_on_force_n == pytest.approx(8.0)
    assert libero_guard.check_safety(graze_state, active_cmd=default_move) is None

    grasp_passthrough = ActionCommand(
        cmd_id="cmd_grasp_libero",
        epoch_id=libero_guard.epoch_id,
        tier="T2_BARRIER",
        name="grasp",
        stop_on_force_n=libero_guard.l2_force_limit_n,
    )
    assert libero_guard.check_safety(graze_state, active_cmd=grasp_passthrough) is None

    # LIBERO guard STILL trips L2 cleanly at 15.0 N (> 14.0 N)!
    evt_15 = libero_guard.check_safety(heavy_state, active_cmd=default_move)
    assert evt_15 is not None and evt_15.level == "L2_COMPLIANT_ABORT"
    assert libero_guard.epoch_id == 2

    # Explicitly tightened compliant_insert (5.0 N) or move_to (6.0 N) STILL trips at 8.5 N!
    libero_guard_tight = EpochFlushGuard.for_libero(hal=MockRobotHAL())
    tight_insert = ActionCommand(
        cmd_id="cmd_insert_5n",
        epoch_id=libero_guard_tight.epoch_id,
        tier="T2_BARRIER",
        name="compliant_insert",
        stop_on_force_n=5.0,
    )
    evt_tight = libero_guard_tight.check_safety(graze_state, active_cmd=tight_insert)
    assert evt_tight is not None and evt_tight.level == "L2_COMPLIANT_ABORT"


def test_vllm_client_metrics_prefix_cache_fallback_when_usage_details_null() -> None:
    """Regression (#55 P2): fallback to GET /metrics prefix cache delta when prompt_tokens_details is null."""

    async def _run() -> None:
        state: dict[str, Any] = {
            "hits": 0.0,
            "queries": 0.0,
            "prompt_tokens": 1500,
            "prompt_tokens_details": None,
            "metrics_status": 200,
            "metrics_calls": 0,
        }

        async def handle_completions(request: web.Request) -> web.StreamResponse:
            await request.json()
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream; charset=utf-8"},
            )
            await resp.prepare(request)
            events = [
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": '{"name":"keep_going","args":{}}'},
                            "finish_reason": "stop",
                        }
                    ]
                },
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": state["prompt_tokens"],
                        "completion_tokens": 12,
                        "prompt_tokens_details": state["prompt_tokens_details"],
                    },
                },
            ]
            for ev in events:
                await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        async def handle_metrics(request: web.Request) -> web.Response:
            del request
            state["metrics_calls"] += 1
            if state["metrics_status"] != 200:
                return web.Response(status=state["metrics_status"], text="not found")
            body = (
                "# HELP vllm:prefix_cache_queries_total Queried prompt tokens.\n"
                "# TYPE vllm:prefix_cache_queries_total counter\n"
                f'vllm:prefix_cache_queries_total{{engine="0",model_name="fast-rua-qwen27b"}} {state["queries"]:.1f}\n'
                "# HELP vllm:prefix_cache_hits_total Hit prompt tokens.\n"
                "# TYPE vllm:prefix_cache_hits_total counter\n"
                f'vllm:prefix_cache_hits_total{{engine="0",model_name="fast-rua-qwen27b"}} {state["hits"]:.1f}\n'
            )
            return web.Response(status=200, text=body, content_type="text/plain")

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_completions)
        app.router.add_get("/metrics", handle_metrics)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        msgs = [
            {"role": "system", "content": "Static system prompt"},
            {"role": "user", "content": "Inspect workspace"},
        ]

        client = PreemptableVLLMClient(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="fast-rua-qwen27b",
            scrape_metrics_prefix_cache=True,
        )
        warm_client = PreemptableVLLMClient(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="fast-rua-qwen27b",
            scrape_metrics_prefix_cache=True,
        )
        disabled_client = PreemptableVLLMClient(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="fast-rua-qwen27b",
            scrape_metrics_prefix_cache=False,
        )
        try:
            # 1. Cold Turn 1 (`prompt_tokens_details: null`): 0 hits / 1500 queries -> cached_tokens == 0.
            state["prompt_tokens"] = 1500
            state["queries"] = 1500.0
            state["hits"] = 0.0
            r1 = await client.generate_raw(msgs, epoch_id=1, request_id="m_t1")
            assert r1.prompt_tokens == 1500
            assert r1.cached_tokens == 0

            # 2. Warm Turn 2 (`prompt_tokens_details: null`): +1440 hits / +1800 queries -> cached_tokens == 1440!
            state["prompt_tokens"] = 1800
            state["queries"] = 3300.0
            state["hits"] = 1440.0
            r2 = await client.generate_raw(msgs, epoch_id=1, request_id="m_t2")
            assert r2.prompt_tokens == 1800
            assert r2.cached_tokens == 1440

            # 3. Warm Turn 3 via `generate()` (not just `generate_raw()`): +1900 hits / +2100 queries -> 1900!
            state["prompt_tokens"] = 2100
            state["queries"] = 5400.0
            state["hits"] = 3340.0
            r3 = await client.generate(msgs, epoch_id=1, request_id="m_t3")
            assert r3.prompt_tokens == 2100
            assert r3.cached_tokens == 1900

            # 4. Warm server with pre-existing counters before client attaches (61,936 / 76,500):
            #    Turn 1 establishes baseline without fabricating prior hits; Turn 2 gets exact delta!
            state["prompt_tokens"] = 2000
            state["queries"] = 78500.0
            state["hits"] = 61936.0
            w1 = await warm_client.generate_raw(msgs, epoch_id=1, request_id="w_t1")
            assert w1.cached_tokens == 0

            state["prompt_tokens"] = 2200
            state["queries"] = 80700.0
            state["hits"] = 63936.0
            w2 = await warm_client.generate_raw(msgs, epoch_id=1, request_id="w_t2")
            assert w2.cached_tokens == 2000

            # 5. When usage already reports prompt_tokens_details.cached_tokens, /metrics is NOT scraped.
            calls_before = state["metrics_calls"]
            state["prompt_tokens"] = 1800
            state["prompt_tokens_details"] = {"cached_tokens": 1234}
            r_explicit = await client.generate_raw(msgs, epoch_id=1, request_id="m_explicit")
            assert r_explicit.cached_tokens == 1234
            assert state["metrics_calls"] == calls_before

            # 6. Completely silent on 404 from /metrics, and skipped when scrape_metrics_prefix_cache=False.
            state["prompt_tokens_details"] = None
            state["metrics_status"] = 404
            r_404 = await client.generate_raw(msgs, epoch_id=1, request_id="m_404")
            assert not r_404.aborted
            assert r_404.cached_tokens == 0

            calls_before_disabled = state["metrics_calls"]
            state["metrics_status"] = 200
            r_disabled = await disabled_client.generate_raw(msgs, epoch_id=1, request_id="m_dis")
            assert r_disabled.cached_tokens == 0
            assert state["metrics_calls"] == calls_before_disabled
        finally:
            await client.aclose()
            await warm_client.aclose()
            await disabled_client.aclose()
            await runner.cleanup()

    asyncio.run(_run())


def test_sim_factory_enforces_strict_sim_thread_egl_affinity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression (#64): EGL context creation, observe, step, reset, and close stay on ONE sim thread."""
    main_tid = threading.get_ident()
    op_tids: dict[str, list[int]] = {
        "init": [],
        "observe": [],
        "step": [],
        "reset": [],
        "close": [],
    }

    class _ThreadRecordingSim(FakeLiberoSim):
        def __init__(
            self,
            task: str = "libero_spatial_t0",
            size: int = 512,
            embodiment: Optional[str] = None,
            profile: Any = None,
            camera_config: Any = None,
            camera_view: Any = None,
            camera_seed: Any = None,
        ) -> None:
            del size, embodiment, profile, camera_config, camera_view, camera_seed
            super().__init__(task=task, img_w=64, img_h=48)
            tid = threading.get_ident()
            op_tids["init"].append(tid)
            self.bind_owner_thread(tid)

        def observe(self, cams: Optional[list[str]] = None, robot_mask: bool = True) -> dict[str, Any]:
            op_tids["observe"].append(threading.get_ident())
            return super().observe(cams=cams, robot_mask=robot_mask)

        def step(self, action: np.ndarray) -> bool:
            op_tids["step"].append(threading.get_ident())
            return super().step(action)

        def reset(self, seed: int = 0) -> dict[str, Any]:
            op_tids["reset"].append(threading.get_ident())
            return super().reset(seed)

        def close(self) -> None:
            op_tids["close"].append(threading.get_ident())
            self._assert_thread("close")
            super().close()

    # 1. Direct sim_factory path: init, observe, step, reset, and close ALL run on ONE background thread.
    def _factory() -> tuple[_ThreadRecordingSim, FakeLiberoRobot]:
        s = _ThreadRecordingSim()
        s.reset(0)
        return s, FakeLiberoRobot(s)

    adapter = LiberoRuaHarnessAdapter(
        sim=None,
        robot=None,
        sim_factory=_factory,
        robot_factory=FakeLiberoRobot,
        owns_sim=True,
        clock_mode="eval_pause_idle",
        task_instruction="deferred instruction",
        task_horizon=220,
    )
    # Properties remain safe before start(), and factory has NOT run on the main thread.
    assert adapter.sim is None
    assert adapter.robot is None
    assert adapter.instruction == "deferred instruction"
    assert adapter.horizon == 220
    assert adapter.is_episode_over() is False
    assert op_tids["init"] == []

    # Calling reset() before start() defers the seed cleanly without constructing sim on the main thread.
    adapter.reset(
        TaskSpec(
            task_id="libero_spatial_t0",
            instruction="pre-start reset instruction",
            objects=[],
            goal={},
            seed=9,
        )
    )
    assert adapter.sim is None
    assert op_tids["init"] == []
    assert op_tids["reset"] == []

    adapter.start()
    try:
        assert adapter._thread is not None and adapter._thread.ident is not None
        sim_tid = adapter._thread.ident
        assert sim_tid != main_tid
        assert adapter.sim is not None and adapter.robot is not None
        assert adapter.sim.facts["seed"] == 9
        assert adapter.instruction == "pick up the black bowl and place it on the plate"
        assert adapter.horizon == 400

        frames = adapter.get_rgbd_frames()
        assert set(frames.keys()) == {"agentview", "wrist"}

        res = adapter.execute_sync(
            make_command("move_to", 1, {"target_xyz": [0.40, 0.0, 0.24], "speed_mps": 0.22}),
            timeout_s=4.0,
        )
        assert res.status == "completed"

        adapter.reset(
            TaskSpec(
                task_id="libero_spatial_t0",
                instruction="hot reset",
                objects=[],
                goal={},
                seed=13,
            )
        )
        assert adapter.sim.facts["seed"] == 13
    finally:
        adapter.stop()

    # Calling close() after stop() must NOT re-close on the main thread!
    adapter.close()

    for op in ("init", "observe", "step", "reset", "close"):
        assert len(op_tids[op]) >= 1, f"Expected >= 1 call for {op}, got {op_tids}"
        assert set(op_tids[op]) == {sim_tid}, f"{op} ran on wrong thread(s): {op_tids[op]} != {sim_tid}"
    assert len(op_tids["close"]) == 1
    assert adapter.sim.cross_thread_violations == []

    # 2. sim_factory failure during start() captures thread_error and re-raises cleanly in start().
    def _failing_factory() -> tuple[Any, Any]:
        raise RuntimeError("egl_init_boom")

    bad_adapter = LiberoRuaHarnessAdapter(sim_factory=_failing_factory, owns_sim=True)
    with pytest.raises(RuntimeError, match="egl_init_boom"):
        bad_adapter.start()
    assert isinstance(bad_adapter.thread_error, RuntimeError)
    assert bad_adapter.is_running is False

    # 3. from_libero_task defers LiberoSim construction until start(), while eagerly validating imports!
    from_task_tids: list[int] = []

    class _FromTaskSim(_ThreadRecordingSim):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            from_task_tids.append(threading.get_ident())
            super().__init__(*args, **kwargs)

    mod_pkg = types.ModuleType("rua_harness")
    mod_benches = types.ModuleType("rua_harness.benches")
    mod_libero = types.ModuleType("rua_harness.benches.libero")
    mod_proto = types.ModuleType("rua_harness.benches.libero.protocol")
    mod_sim = types.ModuleType("rua_harness.benches.libero.sim")
    mod_ctrl = types.ModuleType("rua_harness.benches.libero.control")
    mod_proto.task_name = lambda suite, idx: f"{suite}_t{int(idx)}"  # type: ignore[attr-defined]
    mod_proto.parse_task = lambda task: (task.rsplit("_t", 1)[0], int(task.rsplit("_t", 1)[1]))  # type: ignore[attr-defined]
    mod_proto.official_steps = lambda task: 220  # type: ignore[attr-defined]
    mod_sim.LiberoSim = _FromTaskSim  # type: ignore[attr-defined]
    mod_ctrl.Robot = FakeLiberoRobot  # type: ignore[attr-defined]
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

    deferred_adapter = LiberoRuaHarnessAdapter.from_libero_task("libero_spatial", 0, seed=2)
    assert from_task_tids == [], "from_libero_task must NOT construct LiberoSim on the main thread!"
    assert deferred_adapter.sim is None
    assert deferred_adapter.horizon == 220
    with deferred_adapter:
        assert deferred_adapter._thread is not None
        assert from_task_tids == [deferred_adapter._thread.ident]
        assert from_task_tids[0] != main_tid
        assert deferred_adapter.sim is not None
        assert deferred_adapter.sim.facts["seed"] == 2
    assert deferred_adapter.sim.env.closed is True

    # Eager ImportError validation still fires immediately at from_libero_task() call time!
    monkeypatch.setitem(sys.modules, "rua_harness.benches.libero.sim", None)  # type: ignore[arg-type]
    with pytest.raises(ImportError, match="LIBERO"):
        LiberoRuaHarnessAdapter.from_libero_task("libero_spatial", 0, seed=0)

