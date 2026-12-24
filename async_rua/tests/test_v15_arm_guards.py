"""Async-RUA v1.5: per-step ``Arm.follow``-equivalent dynamics guards for ``LiberoRuaHarnessAdapter``.

Covers (mirroring ``rua_harness.benches.arm``):
- Reachability preflight (workspace bounds + ``REACH_M = 0.95`` shoulder ball + optional IK hooks).
- Elbow stretch slowdown (``SLOW_ROOM = 50 deg`` -> ``SLOWEST = 0.4``) and stop + give-way (``15 deg``).
- Tracking-lag ``BLOCKED`` detection (``BEHIND`` / ``VERY_FAR`` / ``KEEP_UP`` / ``BLOCKED_STEPS``).
- Sustained joint-motor strain (``robot.straining()``) abort + give-way.
- Wrench-normal directed ``compliant_retract``.
- ``EpochFlushGuard`` primitive-aware L2 force profiles & contact-wrench forwarding.

The adapter is stepped deterministically on the test thread via ``_step_once_on_sim_thread()`` (the
wall-clock thread is never started), so every assertion is tick-exact and timing-independent.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import pytest

from async_rua.contracts import InFlightStatus, RobotState, now_ns
from async_rua.contracts.mocks import MockRobotHAL
from async_rua.contracts.types import ActionCommand
from async_rua.flush_guard import EpochFlushGuard
from async_rua.flush_guard.epoch_guard import GuardedRobotHAL, LIBERO_PRIMITIVE_FORCE_LIMITS
from async_rua.primitives import make_command
from async_rua.sim_wallclock import LIBERO_CONTROL_DT, LiberoRuaHarnessAdapter
from async_rua.sim_wallclock.libero_adapter import (
    BLOCKED_STEPS,
    GIVE_WAY_M,
    RETRACT_MIN_Z,
    SLOWEST,
    STRETCH_STOP_RAD,
    VERY_FAR_M,
)
from async_rua.tests.test_libero_adapter_v12 import FakeLiberoRobot, FakeLiberoSim

SHOULDER = np.array([0.0, 0.0, 0.35], dtype=np.float64)  # FakeLiberoSim.shoulder()


# ----------------------------------------------------------------------
# Deterministic manual-stepping helpers
# ----------------------------------------------------------------------
def _make_adapter(sim: FakeLiberoSim, robot: Optional[Any] = None, **kwargs: Any) -> LiberoRuaHarnessAdapter:
    robot = robot if robot is not None else FakeLiberoRobot(sim)
    adapter = LiberoRuaHarnessAdapter(sim=sim, robot=robot, enable_rendering=False, **kwargs)
    adapter._sync_proprio_from_sim_thread(reset_prev=True, tare=True)
    with adapter._lock:
        adapter._hold_pose_4x4 = adapter._tcp_pose_4x4.copy()
        adapter._latest_state = adapter._build_robot_state_locked(now_ns())
    return adapter


def _tick(adapter: LiberoRuaHarnessAdapter, n: int = 1) -> None:
    for _ in range(n):
        adapter._step_once_on_sim_thread()


def _result(adapter: LiberoRuaHarnessAdapter, cmd_id: str):
    with adapter._lock:
        return adapter._cmd_results.get(cmd_id)


def _run_until_done(adapter: LiberoRuaHarnessAdapter, cmd_id: str, max_ticks: int = 400):
    for _ in range(max_ticks):
        res = _result(adapter, cmd_id)
        if res is not None:
            return res
        _tick(adapter)
    raise AssertionError(f"command {cmd_id} did not finish within {max_ticks} ticks")


def _run_until_mode(adapter: LiberoRuaHarnessAdapter, mode: str, max_ticks: int = 80) -> int:
    for k in range(max_ticks):
        if adapter.get_state().motion_mode == mode:
            return k
        _tick(adapter)
    raise AssertionError(f"adapter never reached motion_mode={mode!r} (now {adapter.get_state().motion_mode})")


def _xyz(adapter: LiberoRuaHarnessAdapter) -> np.ndarray:
    return np.array(adapter.get_state().eef_pose[:3], dtype=np.float64)


def _state(wrench: list[float], motion_mode: Any = "moving") -> RobotState:
    return RobotState(
        monotonic_ns=now_ns(),
        eef_pose=[0.45, 0.0, 0.20, 0.0, 0.0, 0.0, 1.0],
        eef_vel=[0.0] * 6,
        eef_speed_mps=0.0,
        gripper_width=0.08,
        wrench_6d=list(wrench),
        motion_mode=motion_mode,
    )


# ----------------------------------------------------------------------
# Scenario simulators
# ----------------------------------------------------------------------
class _ElbowSim(FakeLiberoSim):
    """Panda elbow (joint 4) straightens toward 0 rad as the hand reaches out along +x.

    room = |q4| = max(0, (STRAIGHT_X - x) * GAIN): 50 deg at x~0.509, 40 deg at x~0.567, 15 deg at x~0.713.
    """

    STRAIGHT_X = 0.80
    GAIN = 3.0

    def __init__(self, start_xyz: Optional[list[float]] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if start_xyz is not None:
            self._tcp_pos = np.asarray(start_xyz, dtype=np.float64).copy()
        self._apply_elbow()

    def room(self) -> float:
        return max(0.0, (self.STRAIGHT_X - float(self._tcp_pos[0])) * self.GAIN)

    def _apply_elbow(self) -> None:
        self._joints[3] = -self.room()

    def step(self, action: np.ndarray) -> bool:
        alive = super().step(action)
        self._apply_elbow()
        return alive


class _WallSim(FakeLiberoSim):
    """Immovable cabinet wall at ``x = wall_x``: the hand stops dead; reaction force -k * commanded overshoot."""

    def __init__(self, wall_x: float = 0.52, stiffness_n_per_m: float = 300.0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.wall_x = float(wall_x)
        self.k = float(stiffness_n_per_m)
        self.contact_steps: list[int] = []
        self.peak_force_n = 0.0

    def step(self, action: np.ndarray) -> bool:
        prev = self._tcp_pos.copy()
        alive = super().step(action)
        desired_x = float(self._tcp_pos[0])
        if desired_x > self.wall_x - 1e-9:
            overshoot = max(0.0, desired_x - self.wall_x)
            self._tcp_pos[0] = self.wall_x
            self._tcp_lin_vel = (self._tcp_pos - prev) / LIBERO_CONTROL_DT
            self.data.qvel[:3] = self._tcp_lin_vel
            self._sim_wrench = np.array([-self.k * overshoot, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            self.contact_steps.append(self.steps)
        else:
            self._sim_wrench = np.zeros(6, dtype=np.float64)
        self.peak_force_n = max(self.peak_force_n, float(np.linalg.norm(self._sim_wrench[:3])))
        return alive


class _ReachableRobot(FakeLiberoRobot):
    """Exposes an IK-style ``reachable(target)`` hook (rejects y < -0.30)."""

    def __init__(self, sim: FakeLiberoSim) -> None:
        super().__init__(sim)
        self.reachable_calls: list[list[float]] = []

    def reachable(self, target: np.ndarray) -> bool:
        self.reachable_calls.append([float(v) for v in target])
        return float(target[1]) >= -0.30


# ----------------------------------------------------------------------
# 1. Reachability preflight
# ----------------------------------------------------------------------
def test_reachability_preflight_rejects_out_of_reach_target() -> None:
    sim = FakeLiberoSim()
    adapter = _make_adapter(sim)
    np.testing.assert_allclose(adapter.shoulder_xyz, SHOULDER.tolist())

    # Inside the validated primitive ranges, but 0.951 m from the shoulder (> REACH_M = 0.95).
    far = make_command("move_to", 1, {"target_xyz": [0.78, -0.42, 0.005]})
    res_far = adapter.send_motion(far)
    assert res_far.status == "rejected_barrier"
    assert res_far.message.startswith("unreachable_target:")
    assert "reach" in res_far.message
    assert adapter.get_state().in_flight_cmd is None

    # Effective target outside the workspace bounds (approach z + offset = 0.83 > 0.80).
    res_appr = adapter.send_motion(
        make_command("approach_object", 1, {"target_xyz": [0.45, 0.0, 0.48], "z_offset_m": 0.35})
    )
    assert res_appr.status == "rejected_barrier" and res_appr.message.startswith("unreachable_target:")
    assert "outside workspace" in res_appr.message
    # Tier 2 grasp beyond the reach ball is rejected too (bounds are clamped by design for T2).
    res_grasp = adapter.send_motion(make_command("grasp", 1, {"target_xyz": [0.78, 0.42, 0.005]}))
    assert res_grasp.status == "rejected_barrier" and "reach" in res_grasp.message
    assert adapter.guard_counts["unreachable_target"] == 3

    # Configurable reach ball / workspace box (e.g. a shorter arm or a tighter cell).
    short = _make_adapter(FakeLiberoSim(), reach_m=0.60)
    res_short = short.send_motion(make_command("move_to", 1, {"target_xyz": [0.60, 0.30, 0.10]}))
    assert res_short.status == "rejected_barrier" and "reach 0.60 m" in res_short.message
    boxed = _make_adapter(FakeLiberoSim(), workspace_bounds={"x": (0.1, 0.7), "y": (-0.4, 0.4), "z": (0.0, 0.40)})
    res_lift = boxed.send_motion(make_command("lift", 1, {"delta_z": 0.20}))
    assert res_lift.status == "rejected_barrier" and "outside workspace z" in res_lift.message
    assert boxed.send_motion(make_command("lift", 1, {"delta_z": 0.10})).status == "accepted"

    # A rejected target never cancels an active soft_hold.
    adapter.soft_hold("operator_pause")
    assert adapter.send_motion(far).status == "rejected_barrier"
    assert adapter.get_state().motion_mode == "soft_hold"

    # Reachable targets are accepted and complete without any guard tripping.
    ok_cmd = make_command("move_to", 1, {"target_xyz": [0.50, 0.10, 0.20]})
    assert adapter.send_motion(ok_cmd).status == "accepted"
    assert _run_until_done(adapter, ok_cmd.cmd_id).status == "completed"
    np.testing.assert_allclose(_xyz(adapter), [0.50, 0.10, 0.20], atol=0.012)

    # Optional robot.reachable(target) IK hook (consulted while the sim thread is not running).
    sim2 = FakeLiberoSim()
    robot2 = _ReachableRobot(sim2)
    adapter2 = _make_adapter(sim2, robot2)
    res_ik = adapter2.send_motion(make_command("move_to", 1, {"target_xyz": [0.45, -0.40, 0.20]}))
    assert res_ik.status == "rejected_barrier" and "robot.reachable" in res_ik.message
    assert robot2.reachable_calls
    assert adapter2.send_motion(make_command("move_to", 1, {"target_xyz": [0.45, -0.20, 0.20]})).status == "accepted"

    # Thread-safe reachability_fn hook + preflight can be disabled explicitly.
    adapter3 = _make_adapter(FakeLiberoSim(), reachability_fn=lambda p: float(p[2]) >= 0.10)
    res_fn = adapter3.send_motion(make_command("move_to", 1, {"target_xyz": [0.45, 0.0, 0.05]}))
    assert res_fn.status == "rejected_barrier" and "reachability_fn" in res_fn.message
    adapter4 = _make_adapter(FakeLiberoSim(), reachability_preflight=False)
    assert adapter4.send_motion(far).status == "accepted"


# ----------------------------------------------------------------------
# 2. Elbow stretch slowdown + stop & give-way
# ----------------------------------------------------------------------
def test_elbow_stretch_slowdown_and_giveway_abort() -> None:
    sim = _ElbowSim()
    adapter = _make_adapter(sim)
    assert adapter.elbow_room_rad == pytest.approx(sim.room(), abs=1e-9)

    cmd = make_command("move_to", 1, {"target_xyz": [0.78, 0.0, 0.28], "speed_mps": 0.22})
    assert adapter.send_motion(cmd).status == "accepted"

    samples: list[tuple[float, float, float, float]] = []  # (x, room_rad, scale, speed)
    res = None
    for _ in range(200):
        _tick(adapter)
        st = adapter.get_state()
        samples.append((st.eef_pose[0], float(adapter.elbow_room_rad), adapter.elbow_speed_scale, st.eef_speed_mps))
        res = _result(adapter, cmd.cmd_id)
        if res is not None:
            break
    assert res is not None
    assert res.status == "aborted"
    assert res.message == "elbow_stretch_limit"

    roomy = [s for s in samples if s[1] > math.radians(52.0)]
    tight = [s for s in samples[:-1] if s[1] < math.radians(38.0)]
    assert roomy and tight
    # Full planned speed while the elbow has room (> SLOW_ROOM = 50 deg).
    assert all(s[2] == pytest.approx(1.0) for s in roomy)
    assert max(s[3] for s in roomy) >= 0.20
    # Below SLOWEST_ROOM the plan runs at SLOWEST (0.4x) of its speed: <= 0.4 * 0.22 m/s.
    assert all(s[2] == pytest.approx(SLOWEST) for s in tight)
    assert max(s[3] for s in tight) <= SLOWEST * 0.22 + 0.006
    # The slowdown is smooth (bounded speed-scale change per 20 Hz tick).
    scales = [s[2] for s in samples]
    assert max(abs(b - a) for a, b in zip(scales, scales[1:])) <= 0.30 + 1e-9

    # Stopped within one slowed step past 15 deg short of straight -- never through the singularity.
    abort_room = samples[-1][1]
    assert math.radians(12.0) < abort_room < STRETCH_STOP_RAD
    evt = adapter.last_guard_event
    assert evt is not None and evt["guard"] == "elbow_stretch_limit" and evt["give_way"] is True
    assert evt["elbow_room_deg"] < 15.0

    # Give-way: the hand is pulled GIVE_WAY_M toward the shoulder, then the arm rests (idle).
    abort_xyz = _xyz(adapter)
    assert adapter.get_state().motion_mode == "compliant_retract"
    _run_until_mode(adapter, "idle", max_ticks=60)
    end_xyz = _xyz(adapter)
    pulled = float(np.linalg.norm(abort_xyz - SHOULDER) - np.linalg.norm(end_xyz - SHOULDER))
    assert pulled == pytest.approx(GIVE_WAY_M, abs=0.006)
    assert sim.room() > abort_room + math.radians(4.0)
    assert min(s[1] for s in samples) > math.radians(12.0)

    # From an already-stretched pose (room ~10 deg): straightening further stops at once and gives way ...
    sim_out = _ElbowSim(start_xyz=[0.74, 0.0, 0.28])
    adapter_out = _make_adapter(sim_out)
    assert adapter_out.elbow_room_rad < STRETCH_STOP_RAD
    out_cmd = make_command("move_to", 1, {"target_xyz": [0.78, 0.0, 0.28]})
    assert adapter_out.send_motion(out_cmd).status == "accepted"
    out_res = _run_until_done(adapter_out, out_cmd.cmd_id, max_ticks=5)
    assert out_res.status == "aborted" and out_res.message == "elbow_stretch_limit"

    # ... while bending it back (moving inward) is allowed, slowed, and completes.
    sim_in = _ElbowSim(start_xyz=[0.74, 0.0, 0.28])
    adapter_in = _make_adapter(sim_in)
    in_cmd = make_command("move_to", 1, {"target_xyz": [0.48, 0.0, 0.28]})
    assert adapter_in.send_motion(in_cmd).status == "accepted"
    _tick(adapter_in, 3)
    assert adapter_in.elbow_speed_scale < 1.0
    assert _run_until_done(adapter_in, in_cmd.cmd_id).status == "completed"
    np.testing.assert_allclose(_xyz(adapter_in), [0.48, 0.0, 0.28], atol=0.012)


# ----------------------------------------------------------------------
# 3. Tracking-lag BLOCKED detection
# ----------------------------------------------------------------------
def test_tracking_lag_blocked_detection_halts_before_catastrophic_collision() -> None:
    sim = _WallSim(wall_x=0.52, stiffness_n_per_m=300.0)
    adapter = _make_adapter(sim)

    # Nominal free-space motions (incl. a corner blend and a clearance transport) never trip BLOCKED.
    seq = [
        make_command("move_to", 1, {"target_xyz": [0.45, -0.10, 0.22]}),
        make_command("transport_to", 1, {"target_xyz": [0.40, 0.15, 0.18], "clearance_z": 0.26}),
        make_command("lift", 1, {"delta_z": 0.06}),
    ]
    for cmd in seq:
        assert adapter.send_motion(cmd).status == "accepted"
        assert _run_until_done(adapter, cmd.cmd_id).status == "completed", cmd.name
    blend_a = make_command("move_to", 1, {"target_xyz": [0.36, -0.12, 0.22]}, blend_radius_m=0.03)
    blend_b = make_command("move_to", 1, {"target_xyz": [0.46, -0.10, 0.22]}, blend_radius_m=0.03)
    assert adapter.send_motion(blend_a).status == "accepted"
    _tick(adapter, 3)
    assert adapter.send_motion(blend_b).status == "blended"
    assert _run_until_done(adapter, blend_a.cmd_id).status == "completed"
    assert _run_until_done(adapter, blend_b.cmd_id).status == "completed"
    assert adapter.guard_counts["blocked_by_contact"] == 0
    assert adapter.last_guard_event is None
    assert not sim.contact_steps

    # Drive straight into the immovable cabinet wall at x = 0.52.
    push = make_command("move_to", 1, {"target_xyz": [0.66, -0.10, 0.22], "speed_mps": 0.22})
    assert adapter.send_motion(push).status == "accepted"
    res = _run_until_done(adapter, push.cmd_id, max_ticks=120)
    assert res.status == "aborted"
    assert res.message == "blocked_by_contact"
    assert sim.contact_steps, "the hand never reached the wall"

    # BLOCKED fires BLOCKED_STEPS ticks after the hand falls BEHIND -- within ~8 ticks of first contact.
    ticks_in_contact = sim.steps - sim.contact_steps[0] + 1
    assert BLOCKED_STEPS <= ticks_in_contact <= BLOCKED_STEPS + 3, ticks_in_contact
    evt = adapter.last_guard_event
    assert evt is not None and evt["guard"] == "blocked_by_contact" and evt["give_way"] is False
    assert evt["behind_steps"] == BLOCKED_STEPS
    assert evt["lag_m"] < VERY_FAR_M
    # Halted long before a catastrophic (~39 N) collision and below the L3 25 N e-stop.
    assert sim.peak_force_n < 25.0, sim.peak_force_n

    # Soft-hold exactly where the hand IS: the arm stops grinding into the wall.
    assert adapter.get_state().motion_mode == "soft_hold"
    _tick(adapter, 4)
    assert adapter.get_state().force_norm_n() < 1.0
    assert abs(_xyz(adapter)[0] - 0.52) < 1e-6

    # Recovery: a motion away from the wall is accepted and completes cleanly.
    back = make_command("move_to", 1, {"target_xyz": [0.42, -0.10, 0.24]})
    assert adapter.send_motion(back).status == "accepted"
    assert _run_until_done(adapter, back.cmd_id).status == "completed"
    assert adapter.guard_counts["blocked_by_contact"] == 1


# ----------------------------------------------------------------------
# 4. Joint motor strain guard
# ----------------------------------------------------------------------
def test_motor_strain_guard_triggers_clean_abort() -> None:
    sim = FakeLiberoSim()
    adapter = _make_adapter(sim)

    # A single-tick strain blip is reflected into wrench_6d but does not abort the motion.
    blip = make_command("move_to", 1, {"target_xyz": [0.48, 0.10, 0.22]})
    assert adapter.send_motion(blip).status == "accepted"
    _tick(adapter, 3)
    sim._sim_strain = True
    _tick(adapter)
    assert adapter.strain_detected
    assert adapter.get_state().force_norm_n() >= 12.0
    assert _result(adapter, blip.cmd_id) is None
    sim._sim_strain = False
    assert _run_until_done(adapter, blip.cmd_id).status == "completed"
    assert adapter.guard_counts["motor_strain_limit"] == 0

    # Sustained free-space strain (>= 4 consecutive 20 Hz ticks when force < 10 N)
    # aborts cleanly and gives way toward the shoulder.
    cmd = make_command("move_to", 1, {"target_xyz": [0.62, -0.10, 0.18]})
    assert adapter.send_motion(cmd).status == "accepted"
    _tick(adapter, 4)
    sim._sim_strain = True
    _tick(adapter, 3)
    assert _result(adapter, cmd.cmd_id) is None
    _tick(adapter)
    res = _result(adapter, cmd.cmd_id)
    assert res is not None and res.status == "aborted" and res.message == "motor_strain_limit"
    st = adapter.get_state()
    assert st.motion_mode == "compliant_retract"
    assert st.force_norm_n() >= 12.0
    evt = adapter.last_guard_event
    assert evt is not None and evt["guard"] == "motor_strain_limit" and evt["strain_steps"] == 4

    abort_xyz = _xyz(adapter)
    sim._sim_strain = False
    _run_until_mode(adapter, "idle", max_ticks=60)
    pulled = float(np.linalg.norm(abort_xyz - SHOULDER) - np.linalg.norm(_xyz(adapter) - SHOULDER))
    assert pulled == pytest.approx(GIVE_WAY_M, abs=0.008)
    assert adapter.guard_counts["motor_strain_limit"] == 1

    # strain_guard=False keeps legacy behaviour (strain only reflected into the wrench).
    sim2 = FakeLiberoSim()
    adapter2 = _make_adapter(sim2, strain_guard=False)
    cmd2 = make_command("move_to", 1, {"target_xyz": [0.48, 0.05, 0.22]})
    assert adapter2.send_motion(cmd2).status == "accepted"
    sim2._sim_strain = True
    assert _run_until_done(adapter2, cmd2.cmd_id).status == "completed"


# ----------------------------------------------------------------------
# 5. Wrench-normal directed compliant retract
# ----------------------------------------------------------------------
def test_wrench_normal_directed_compliant_retract() -> None:
    # (a) +x wall contact: reaction fx = -12 N -> retract straight back along -x.
    sim = FakeLiberoSim()
    sim._tcp_pos = np.array([0.50, 0.05, 0.20], dtype=np.float64)
    adapter = _make_adapter(sim)
    st = adapter.compliant_retract(0.05, "wall_contact", contact_wrench_6d=[-12.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert st.motion_mode == "compliant_retract"
    info = adapter.last_retract_info
    assert info is not None and info["mode"] == "contact_wrench"
    np.testing.assert_allclose(info["target_xyz"], [0.45, 0.05, 0.20], atol=1e-9)
    _run_until_mode(adapter, "idle")
    np.testing.assert_allclose(_xyz(adapter), [0.45, 0.05, 0.20], atol=0.004)

    # (b) Overhead cabinet contact: fz = -12 N -> retract DOWN (-z), never slamming harder upward.
    sim_b = FakeLiberoSim()
    sim_b._tcp_pos = np.array([0.45, 0.0, 0.30], dtype=np.float64)
    adapter_b = _make_adapter(sim_b)
    adapter_b.compliant_retract(0.05, "overhead_contact", contact_wrench_6d=[0.0, 0.0, -12.0, 0.0, 0.0, 0.0])
    _run_until_mode(adapter_b, "idle")
    np.testing.assert_allclose(_xyz(adapter_b), [0.45, 0.0, 0.25], atol=0.004)

    # ... clamped above the table: near the floor it never dives below RETRACT_MIN_Z (-0.03).
    assert RETRACT_MIN_Z == pytest.approx(-0.03)
    sim_c = FakeLiberoSim()
    sim_c._tcp_pos = np.array([0.45, 0.0, 0.0], dtype=np.float64)
    adapter_c = _make_adapter(sim_c)
    adapter_c.compliant_retract(0.05, "overhead_low", contact_wrench_6d=[0.0, 0.0, -12.0, 0.0, 0.0, 0.0])
    assert adapter_c.last_retract_info["target_xyz"][2] == pytest.approx(RETRACT_MIN_Z)
    _run_until_mode(adapter_c, "idle")
    assert _xyz(adapter_c)[2] >= RETRACT_MIN_Z - 1e-6

    # (c) < 2 N (no measurable contact): legacy [-0.3 d, 0, +d] back-and-up retreat.
    sim_d = FakeLiberoSim()
    sim_d._tcp_pos = np.array([0.50, 0.0, 0.20], dtype=np.float64)
    adapter_d = _make_adapter(sim_d)
    adapter_d.compliant_retract(0.05, "weak", contact_wrench_6d=[1.2, 0.0, -0.8, 0.0, 0.0, 0.0])
    assert adapter_d.last_retract_info["mode"] == "fallback_back_up"
    _run_until_mode(adapter_d, "idle")
    np.testing.assert_allclose(_xyz(adapter_d), [0.485, 0.0, 0.25], atol=0.004)

    # (d) No explicit wrench: falls back to the latest tared wrench_6d (here a -y side push).
    sim_e = FakeLiberoSim()
    sim_e._tcp_pos = np.array([0.45, 0.10, 0.20], dtype=np.float64)
    adapter_e = _make_adapter(sim_e)
    adapter_e.inject_force_spike([0.0, -9.0, 0.0, 0.0, 0.0, 0.0], duration_ms=2000.0)
    adapter_e.compliant_retract(0.04, "side_push")
    assert adapter_e.last_retract_info["mode"] == "measured_wrench"
    np.testing.assert_allclose(adapter_e.last_retract_info["target_xyz"], [0.45, 0.06, 0.20], atol=1e-9)

    # (e) 100% backward compatible positional RobotHAL.compliant_retract(distance_m, reason) callers.
    sim_f = FakeLiberoSim()
    adapter_f = _make_adapter(sim_f)
    start = _xyz(adapter_f)
    st_f = adapter_f.compliant_retract(0.05, "legacy_caller")
    assert st_f.motion_mode == "compliant_retract"
    _run_until_mode(adapter_f, "idle")
    np.testing.assert_allclose(_xyz(adapter_f) - start, [-0.015, 0.0, 0.05], atol=0.004)

    # Pure helper: direction follows F / ||F|| for oblique contacts too.
    tgt, mode = adapter.compute_retract_target([0.5, 0.0, 0.3], 0.05, [-6.0, 0.0, 8.0, 0, 0, 0])
    assert mode == "contact_wrench"
    np.testing.assert_allclose(tgt, [0.5 - 0.03, 0.0, 0.3 + 0.04], atol=1e-9)


# ----------------------------------------------------------------------
# 6. EpochFlushGuard primitive force profiles & wrench forwarding
# ----------------------------------------------------------------------
class _WrenchAwareHAL(MockRobotHAL):
    def __init__(self) -> None:
        super().__init__()
        self.retract_calls: list[dict[str, Any]] = []

    def compliant_retract(
        self,
        distance_m: float = 0.05,
        reason: str = "",
        *,
        new_epoch: Optional[int] = None,
        contact_wrench_6d: Optional[list[float]] = None,
    ) -> RobotState:
        self.retract_calls.append(
            {"distance_m": distance_m, "reason": reason, "new_epoch": new_epoch, "wrench": contact_wrench_6d}
        )
        return super().compliant_retract(distance_m=distance_m, reason=reason)


class _LegacyHAL(MockRobotHAL):
    def __init__(self) -> None:
        super().__init__()
        self.retract_calls: list[tuple[float, str]] = []

    def compliant_retract(self, distance_m: float = 0.05, reason: str = "") -> RobotState:
        self.retract_calls.append((distance_m, reason))
        return super().compliant_retract(distance_m=distance_m, reason=reason)


def _cmd(name: str, tier: str, stop_on_force_n: float = 8.0) -> ActionCommand:
    return ActionCommand(cmd_id=f"cmd_{name}_{stop_on_force_n}", epoch_id=1, tier=tier, name=name,
                         stop_on_force_n=stop_on_force_n)


def test_epoch_guard_primitive_force_profiles_and_wrench_forwarding() -> None:
    # Profiles: LIBERO default stays 14 N; primitive limits apply when a command keeps the 8 N default.
    g = EpochFlushGuard.for_libero(hal=MockRobotHAL())
    assert g.l2_force_limit_n == pytest.approx(14.0)
    prims = g.primitive_force_limits
    assert prims["grasp"] == pytest.approx(35.0)
    assert prims["release"] == pytest.approx(25.0)
    assert prims["arc"] == pytest.approx(22.0)
    assert prims["place_on"] == pytest.approx(22.0)
    assert prims["compliant_insert"] == pytest.approx(6.0)
    assert prims == LIBERO_PRIMITIVE_FORCE_LIMITS
    assert EpochFlushGuard(hal=MockRobotHAL()).primitive_force_limits == {}

    grasp = _cmd("grasp", "T2_BARRIER")
    move = _cmd("move_to", "T1_BLENDABLE")
    insert = _cmd("compliant_insert", "T2_BARRIER")
    place = _cmd("place_on", "T2_BARRIER")
    assert g.l2_force_limit_for(None) == pytest.approx(14.0)
    assert g.l2_force_limit_for(move) == pytest.approx(14.0)
    assert g.l2_force_limit_for(grasp) == pytest.approx(35.0)
    assert g.l2_force_limit_for(place) == pytest.approx(22.0)
    assert g.l2_force_limit_for(insert) == pytest.approx(6.0)
    # Explicit tightening (< 8 N) always wins (never looser than the primitive profile).
    assert g.l2_force_limit_for(_cmd("grasp", "T2_BARRIER", 5.0)) == pytest.approx(5.0)
    assert g.l2_force_limit_for(_cmd("compliant_insert", "T2_BARRIER", 7.0)) == pytest.approx(6.0)
    # Explicit command values above the default are honoured as before (#55 P2 passthrough).
    assert g.l2_force_limit_for(_cmd("grasp", "T2_BARRIER", 14.0)) == pytest.approx(14.0)

    graze_15 = _state([0.0, 0.0, 15.0, 0.0, 0.0, 0.0])
    assert g.check_safety(graze_15, active_cmd=grasp) is None  # 15 N < 16 N grasp profile
    # Background watchdog path (active_cmd=None) also honors state.in_flight_cmd.name!
    in_flight_grasp = RobotState(
        monotonic_ns=now_ns(),
        eef_pose=[0.45, 0.0, 0.20, 0.0, 0.0, 0.0, 1.0],
        eef_vel=[0.0] * 6,
        eef_speed_mps=0.0,
        gripper_width=0.08,
        wrench_6d=[0.0, 0.0, 15.0, 0.0, 0.0, 0.0],
        in_flight_cmd=InFlightStatus(
            cmd_id="cmd_if_grasp",
            remaining_time_ms=100.0,
            planned_end_pose=[0.45, 0.0, 0.20, 0.0, 0.0, 0.0, 1.0],
            eef_speed_mps=0.0,
            name="grasp",
            tier="T2_BARRIER",
            epoch_id=1,
        ),
        motion_mode="moving",
    )
    assert g.check_safety(in_flight_grasp) is None
    evt_move = g.check_safety(graze_15, active_cmd=move)  # 15 N > 14 N free-space default
    assert evt_move is not None and evt_move.level == "L2_COMPLIANT_ABORT"
    g2 = EpochFlushGuard.for_libero(hal=MockRobotHAL(), l2_debounce_ms=0.0)
    assert g2.check_safety(_state([0.0, 0.0, 7.0, 0.0, 0.0, 0.0]), active_cmd=move) is None
    evt_ins = g2.check_safety(_state([0.0, 0.0, 7.0, 0.0, 0.0, 0.0]), active_cmd=insert)
    assert evt_ins is not None and "6.00N" in evt_ins.reason
    tight = _cmd("grasp", "T2_BARRIER", 5.0)
    evt_tight = g2.check_safety(_state([0.0, 0.0, 6.0, 0.0, 0.0, 0.0]), active_cmd=tight)
    assert evt_tight is not None and evt_tight.level == "L2_COMPLIANT_ABORT"
    # Overrides merge on top of the LIBERO profiles; invalid limits are rejected.
    g3 = EpochFlushGuard.for_libero(hal=MockRobotHAL(), primitive_force_limits={"grasp": 20.0})
    assert g3.l2_force_limit_for(grasp) == pytest.approx(20.0)
    assert g3.l2_force_limit_for(place) == pytest.approx(22.0)
    with pytest.raises(ValueError):
        EpochFlushGuard(hal=MockRobotHAL(), primitive_force_limits={"grasp": -1.0})

    # Wrench forwarding: HALs whose compliant_retract accepts contact_wrench_6d receive state.wrench_6d.
    hal = _WrenchAwareHAL()
    gw = EpochFlushGuard.for_libero(hal=hal)
    wrench = [-15.5, 1.0, 2.0, 0.1, 0.0, 0.0]
    evt = gw.check_safety(_state(wrench), active_cmd=move)
    assert evt is not None and evt.level == "L2_COMPLIANT_ABORT"
    assert len(hal.retract_calls) == 1
    call = hal.retract_calls[0]
    assert call["wrench"] == pytest.approx(wrench)
    assert call["new_epoch"] == evt.new_epoch
    assert call["distance_m"] == pytest.approx(0.05)

    # Legacy HALs (MockRobotHAL-style signature) keep working untouched.
    legacy = _LegacyHAL()
    gl = EpochFlushGuard.for_libero(hal=legacy)
    evt_l = gl.check_safety(_state(wrench), active_cmd=move)
    assert evt_l is not None and legacy.retract_calls == [(0.05, evt_l.reason)]
    assert legacy.motion_mode == "compliant_retract"

    # GuardedRobotHAL forwards the wrench only to HALs that accept it.
    guarded = GuardedRobotHAL(_WrenchAwareHAL(), gw)
    guarded.compliant_retract(0.04, "wrapped", new_epoch=gw.epoch_id + 1, contact_wrench_6d=wrench)
    assert guarded.wrapped_hal.retract_calls[-1]["wrench"] == pytest.approx(wrench)  # type: ignore[attr-defined]
    guarded_legacy = GuardedRobotHAL(_LegacyHAL(), gl)
    guarded_legacy.compliant_retract(0.04, "wrapped_legacy", contact_wrench_6d=wrench)
    assert guarded_legacy.wrapped_hal.retract_calls[-1] == (0.04, "wrapped_legacy")  # type: ignore[attr-defined]

    # End-to-end with the LIBERO adapter: L2 on a +x wall contact retracts along -x (wrench-normal).
    sim = FakeLiberoSim()
    sim._tcp_pos = np.array([0.50, 0.0, 0.20], dtype=np.float64)
    adapter = _make_adapter(sim)
    ga = EpochFlushGuard.for_libero(hal=adapter, l2_debounce_ms=40.0)
    push = make_command("move_to", ga.epoch_id, {"target_xyz": [0.60, 0.0, 0.20]})
    assert adapter.send_motion(push).status == "accepted"
    _tick(adapter, 3)
    adapter.inject_force_spike([-16.0, 0.0, 0.0, 0.0, 0.0, 0.0], duration_ms=5000.0)
    start = _xyz(adapter)
    evt_a = ga.check_safety(adapter.get_state(), active_cmd=push)
    assert evt_a is not None and evt_a.level == "L2_COMPLIANT_ABORT"
    assert adapter.min_epoch_id == ga.epoch_id
    info = adapter.last_retract_info
    assert info is not None and info["mode"] == "contact_wrench"
    target = np.array(info["target_xyz"])
    np.testing.assert_allclose(target - start, [-0.05, 0.0, 0.0], atol=1e-6)
    assert _result(adapter, push.cmd_id).status == "aborted"


def test_for_libero_l3_55n_and_3tick_debounce() -> None:
    """v1.5.2: transient 30 N rigid-rim contact triggers recoverable L2, not instant L3 E-stop;
    3 distinct ticks sustained >= 150 ms > 55 N escalate cleanly to L3 (and L2 sustain filters
    single-tick 50 ms rim grazes without blocking sustained collisions)."""
    hal = MockRobotHAL()
    now_holder = [1_000_000_000]
    g = EpochFlushGuard.for_libero(
        hal=hal,
        l2_debounce_ms=0.0,
        l3_sustain_ms=150.0,
        clock_ns=lambda: now_holder[0],
    )
    move = make_command("move_to", g.epoch_id, {"target_xyz": [0.5, 0.0, 0.05]})

    def _s(fz: float, ts_ns: int) -> RobotState:
        return RobotState(
            monotonic_ns=ts_ns,
            eef_pose=[0.46, 0.28, 0.04, 0.0, 0.707, 0.0, 0.707],
            eef_vel=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            eef_speed_mps=0.0,
            gripper_width=0.08,
            wrench_6d=[0.0, 0.0, fz, 0.0, 0.0, 0.0],
        )

    # 30.5 N rim graze (previously killed t1/t4 at 25 N) -> recoverable L2, NOT L3.
    evt_rim = g.check_safety(_s(30.5, 1_000_000), active_cmd=move)
    assert evt_rim is not None and evt_rim.level == "L2_COMPLIANT_ABORT"
    assert not g.estop_latched

    # Fast 100 Hz watchdog polls (10 ms apart, < 150 ms sustain) > 55 N must NOT escalate to L3!
    for i in range(4):
        now_holder[0] += 10_000_000  # +10 ms
        evt_fast = g.check_safety(_s(60.0, 2_000_000 + i * 10_000_000), active_cmd=move)
        assert not g.estop_latched
        assert evt_fast is not None and evt_fast.level == "L2_COMPLIANT_ABORT"

    # Force drops during retract -> streak & timer reset.
    now_holder[0] += 50_000_000
    g.check_safety(_s(5.0, 99_000_000), active_cmd=move)

    # 3 distinct consecutive 20 Hz physics ticks (60 ms apart -> 180 ms >= 150 ms) > 55 N -> L3!
    now_holder[0] += 60_000_000
    g.check_safety(_s(60.0, 100_000_000), active_cmd=move)
    assert not g.estop_latched
    now_holder[0] += 60_000_000
    g.check_safety(_s(60.0, 160_000_000), active_cmd=move)
    assert not g.estop_latched
    now_holder[0] += 60_000_000
    g.check_safety(_s(60.0, 220_000_000), active_cmd=move)
    assert not g.estop_latched  # only 120 ms elapsed since first breach
    now_holder[0] += 60_000_000
    evt_l3 = g.check_safety(_s(60.0, 280_000_000), active_cmd=move)
    assert evt_l3 is not None and evt_l3.level == "L3_HARD_ESTOP"
    assert g.estop_latched

    # L2 sustain window: ignores single 50 ms rim graze, triggers L2 at >= 100 ms sustained contact.
    t2 = [5_000_000_000]
    g_l2 = EpochFlushGuard.for_libero(
        hal=MockRobotHAL(),
        l2_sustain_ms=100.0,
        l2_debounce_ms=0.0,
        clock_ns=lambda: t2[0],
    )
    assert g_l2.check_safety(_s(25.0, 10), active_cmd=move) is None
    t2[0] += 50_000_000
    assert g_l2.check_safety(_s(25.0, 20), active_cmd=move) is None
    t2[0] += 60_000_000  # 110 ms >= 100 ms
    evt_sustained = g_l2.check_safety(_s(25.0, 30), active_cmd=move)
    assert evt_sustained is not None and evt_sustained.level == "L2_COMPLIANT_ABORT"


def test_paused_libero_force_clock_tracks_physics_not_polls() -> None:
    adapter = _make_adapter(FakeLiberoSim(), clock_mode="eval_pause_idle")
    before = adapter.get_state()
    _tick(adapter, 4)
    assert adapter.get_state().force_sample_sim_ns == before.force_sample_sim_ns == 0
    cmd = ActionCommand("pause_test", 1, "T2_BARRIER", "wait", {"duration_s": .25})
    assert adapter.send_motion(cmd).status == "accepted"
    _tick(adapter, 2)
    assert adapter.get_state().force_sample_sim_ns == 100_000_000
    _run_until_done(adapter, cmd.cmd_id)
    settled = adapter.get_state()
    _tick(adapter, 5)
    assert adapter.get_state().force_sample_sim_ns == settled.force_sample_sim_ns
    assert _make_adapter(FakeLiberoSim(), clock_mode="wallclock_realtime").get_state().force_sample_sim_ns is None


def test_paused_teacher_force_sustain_and_estop() -> None:
    clock = [1_000_000_000]
    guard = EpochFlushGuard.for_libero(
        l2_sustain_ms=100, use_sim_force_time=True, clock_ns=lambda: clock[0],
    )
    state = _state([0, 0, 21, 0, 0, 0])
    state.force_sample_sim_ns = 0
    for _ in range(50):
        clock[0] += 10_000_000
        state.monotonic_ns = clock[0]
        assert guard.check_safety(state) is None
    state.force_sample_sim_ns = 50_000_000
    assert guard.check_safety(state) is None
    state.force_sample_sim_ns = 100_000_000
    assert guard.check_safety(state).level == "L2_COMPLIANT_ABORT"

    state.wrench_6d[2] = 80
    state.force_sample_sim_ns = 150_000_000
    clock[0] += 200_000_000
    # Above the critical limit, L2 is immediate, even on the very first sample.
    assert guard.check_safety(state).level == "L2_COMPLIANT_ABORT"
    state.motion_mode = "compliant_retract"
    for _ in range(50):
        clock[0] += 10_000_000
        state.monotonic_ns = clock[0]
        assert guard.check_safety(state) is None
    for tick in (4, 5):
        state.force_sample_sim_ns = tick * 50_000_000
        assert guard.check_safety(state) is None
    state.force_sample_sim_ns = 300_000_000
    assert guard.check_safety(state).level == "L3_HARD_ESTOP"
    assert guard.estop_latched


def test_paused_teacher_immediate_faults_and_default_guard() -> None:
    state = _state([0, 0, 21, 0, 0, 0])
    state.force_sample_sim_ns = 0
    clock = [0]
    original = EpochFlushGuard.for_libero(l2_sustain_ms=100, clock_ns=lambda: clock[0])
    assert original.check_safety(state) is None
    clock[0] += 110_000_000
    assert original.check_safety(state).level == "L2_COMPLIANT_ABORT"
    paused = EpochFlushGuard.for_libero(l2_sustain_ms=100, use_sim_force_time=True)
    assert paused.check_safety(state) is None
    state.eef_pose[0] = 1.2
    assert paused.check_safety(state).level == "L3_HARD_ESTOP"
    state.eef_pose[0] = .4
    state.wrench_6d[2] = float("nan")
    assert EpochFlushGuard.for_libero(use_sim_force_time=True).check_safety(state).level == "L3_HARD_ESTOP"


def test_paused_libero_move_bounds_are_opt_in_and_keep_reachability() -> None:
    def move(xyz):
        return ActionCommand("edge", 1, "T1_BLENDABLE", "move_to", {"target_xyz": xyz})

    target = [.15, -.53, .185]
    default = _make_adapter(FakeLiberoSim(), clock_mode="eval_pause_idle")
    assert default.move_bounds is None
    assert "outside safe y" in default.send_motion(move(target)).message
    opts = dict(clock_mode="eval_pause_idle", use_libero_move_bounds=True)
    adapter = _make_adapter(FakeLiberoSim(), **opts)
    assert adapter.send_motion(move(target)).status == "accepted"
    assert "outside safe y" in _make_adapter(FakeLiberoSim(), **opts).send_motion(move([.15, -.56, .185])).message
    assert "finite" in _make_adapter(FakeLiberoSim(), **opts).send_motion(move([.15, math.nan, .185])).message
    assert adapter.workspace_bounds[0] == (.05, .90)
    assert adapter.move_bounds[0] == pytest.approx((.055, .895))
    assert "outside safe x" in adapter.send_motion(move([.05, -.25, .1])).message
    assert _make_adapter(FakeLiberoSim(), **opts).send_motion(move([.88, .50, .75])).status == "rejected_barrier"
    custom = _make_adapter(FakeLiberoSim(), workspace_bounds=((.1, .8), (-.5, .5), (0, .5)), **opts)
    assert "outside safe y" in custom.send_motion(move(target)).message
    grasp = ActionCommand("grasp", 1, "T2_BARRIER", "grasp", {"target_xyz": target})
    assert "outside safe y" in adapter.send_motion(grasp).message
    with pytest.raises(ValueError, match="paused evaluation"):
        _make_adapter(FakeLiberoSim(), use_libero_move_bounds=True, clock_mode="wallclock_realtime")
    with pytest.raises(ValueError, match="reachability"):
        _make_adapter(FakeLiberoSim(), reachability_preflight=False, **opts)
    with pytest.raises(ValueError, match="inside"):
        _make_adapter(FakeLiberoSim(), workspace_bounds=((0, 1), (-.5, .5), (0, .5)), **opts)
