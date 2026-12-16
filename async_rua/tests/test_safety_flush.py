"""Unit and concurrency tests for Milestone 1 safety flush guard and timeline recorder."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from async_rua.contracts import (
    ActionCommand,
    EventRecorder,
    FlushController,
    FlushEvent,
    InFlightStatus,
    RecordEvent,
    RobotHAL,
    RobotState,
    SceneObject,
    TIER2_BARRIER_MAX_SPEED_MPS,
    make_id,
    now_ns,
)
from async_rua.contracts.mocks import MockRobotHAL
from async_rua.flush_guard import (
    BarrierGate,
    BarrierQueue,
    EpochFlushGuard,
    GuardedRobotHAL,
)
from async_rua.recorder import (
    CORE_STREAMS,
    MCAP_SCHEMA_VERSION,
    TimelineRecorder,
    TimelineReplayer,
)


def _make_state(
    *,
    eef_pose: list[float] | None = None,
    eef_speed_mps: float = 0.0,
    wrench_6d: list[float] | None = None,
    motion_mode: Any = "idle",
    in_flight_cmd: InFlightStatus | None = None,
) -> RobotState:
    return RobotState(
        monotonic_ns=now_ns(),
        eef_pose=eef_pose or [0.40, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0],
        eef_vel=[eef_speed_mps, 0.0, 0.0, 0.0, 0.0, 0.0],
        eef_speed_mps=eef_speed_mps,
        gripper_width=0.08,
        wrench_6d=wrench_6d or [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        in_flight_cmd=in_flight_cmd,
        motion_mode=motion_mode,
    )


class _SpyRobotHAL(MockRobotHAL):
    """MockRobotHAL subclass tracking safety callback counts."""

    def __init__(self) -> None:
        super().__init__()
        self.soft_hold_calls: list[str] = []
        self.retract_calls: list[tuple[float, str]] = []
        self.estop_calls: list[str] = []

    def soft_hold(self, reason: str = "") -> RobotState:
        self.soft_hold_calls.append(reason)
        return super().soft_hold(reason=reason)

    def compliant_retract(
        self, distance_m: float = 0.05, reason: str = ""
    ) -> RobotState:
        self.retract_calls.append((distance_m, reason))
        return super().compliant_retract(distance_m=distance_m, reason=reason)

    def hard_estop(self, reason: str = "") -> RobotState:
        self.estop_calls.append(reason)
        return super().hard_estop(reason=reason)


class _ManualClock:
    """Deterministic nanosecond clock for testing debounce windows without sleeping."""

    def __init__(self, start_ns: int = 1_000_000_000_000) -> None:
        self._now = start_ns

    def __call__(self) -> int:
        return self._now

    def advance_ms(self, delta_ms: float) -> int:
        self._now += int(round(delta_ms * 1_000_000.0))
        return self._now


# ======================================================================
# Protocol conformance
# ======================================================================


def test_protocol_conformance(tmp_path: Path) -> None:
    guard = EpochFlushGuard()
    guarded_hal = GuardedRobotHAL(MockRobotHAL(), guard)
    recorder = TimelineRecorder(tmp_path / "conformance.jsonl")
    try:
        assert isinstance(guard, FlushController)
        assert isinstance(guarded_hal, RobotHAL)
        assert isinstance(recorder, EventRecorder)
        assert guard.epoch_id == 1
        assert TIER2_BARRIER_MAX_SPEED_MPS == pytest.approx(0.03)
        assert guard._barrier_max_speed_mps == pytest.approx(TIER2_BARRIER_MAX_SPEED_MPS)
        assert BarrierQueue is BarrierGate
    finally:
        recorder.close()


# ======================================================================
# Atomic epoch_id under concurrency
# ======================================================================


def test_atomic_epoch_increment_under_concurrent_flushes() -> None:
    guard = EpochFlushGuard(initial_epoch=1)
    num_threads = 10
    flushes_per_thread = 25
    start_barrier = threading.Barrier(num_threads)
    collected: list[FlushEvent] = []
    collect_lock = threading.Lock()
    state = _make_state()

    def _worker(tid: int) -> None:
        start_barrier.wait()
        local_events: list[FlushEvent] = []
        for idx in range(flushes_per_thread):
            evt = guard.trigger_flush(
                "L1_SOFT_HOLD",
                f"concurrent_t{tid}_{idx}",
                state,
                aborted_cmd_ids=[f"cmd_{tid}_{idx}"],
            )
            local_events.append(evt)
        with collect_lock:
            collected.extend(local_events)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()

    expected_total = num_threads * flushes_per_thread
    assert guard.epoch_id == 1 + expected_total
    assert len(collected) == expected_total
    assert guard.flush_count == expected_total

    # Every single flush must form a gap-free strictly monotonic epoch chain.
    ordered = sorted(collected, key=lambda e: e.new_epoch)
    assert [e.old_epoch for e in ordered] == list(range(1, 1 + expected_total))
    assert [e.new_epoch for e in ordered] == list(range(2, 2 + expected_total))


def test_concurrent_l2_flushes_coalesce_to_single_retract() -> None:
    hal = _SpyRobotHAL()
    clock = _ManualClock()
    guard = EpochFlushGuard(
        hal=hal, l2_debounce_ms=150.0, clock_ns=clock, initial_epoch=1
    )
    num_threads = 8
    start_barrier = threading.Barrier(num_threads)
    results: list[FlushEvent] = []
    res_lock = threading.Lock()
    state = _make_state(wrench_6d=[0.0, 0.0, 11.0, 0.0, 0.0, 0.0], motion_mode="moving")

    def _worker() -> None:
        start_barrier.wait()
        evt = guard.trigger_flush("L2_COMPLIANT_ABORT", "simultaneous_collision", state)
        with res_lock:
            results.append(evt)

    threads = [threading.Thread(target=_worker) for _ in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert guard.epoch_id == 2
    assert len(hal.retract_calls) == 1
    assert guard.debounced_flush_count == num_threads - 1
    assert all(evt.new_epoch == 2 for evt in results)


# ======================================================================
# Stale epoch rejection across L1 / L2 / L3
# ======================================================================


@pytest.mark.parametrize("level", ["L1_SOFT_HOLD", "L2_COMPLIANT_ABORT", "L3_HARD_ESTOP"])
def test_stale_epoch_commands_rejected_100_percent_after_flush(
    level: Any, tmp_path: Path
) -> None:
    hal = _SpyRobotHAL()
    recorder = TimelineRecorder(tmp_path / f"stale_{level}.jsonl")
    guard = EpochFlushGuard(hal=hal, recorder=recorder, initial_epoch=1)

    stale_epoch = guard.epoch_id
    stale_cmds = [
        ActionCommand(cmd_id=make_id("cmd"), epoch_id=stale_epoch, tier="T0_READONLY", name="keep_going"),
        ActionCommand(cmd_id=make_id("cmd"), epoch_id=stale_epoch, tier="T1_BLENDABLE", name="move_to"),
        ActionCommand(cmd_id=make_id("cmd"), epoch_id=stale_epoch, tier="T2_BARRIER", name="grasp"),
    ]
    idle_state = _make_state(motion_mode="idle", eef_speed_mps=0.0)

    # Before flush, all commands at epoch 1 are valid.
    for cmd in stale_cmds:
        ok, reason = guard.validate_command(cmd, idle_state)
        assert ok, reason

    # Trigger L1 / L2 / L3 flush.
    evt = guard.trigger_flush(level, f"test_{level}", idle_state)
    assert evt.old_epoch == 1
    assert evt.new_epoch == 2
    assert guard.epoch_id == 2

    # 100% of stale-epoch commands MUST be rejected.
    for cmd in stale_cmds:
        ok, reason = guard.validate_command(cmd, idle_state)
        assert not ok
        assert "stale_epoch" in reason

    # Fresh-epoch command succeeds after L1/L2 (and after reset_estop for L3).
    fresh_cmd = ActionCommand(
        cmd_id=make_id("cmd"),
        epoch_id=guard.epoch_id,
        tier="T1_BLENDABLE",
        name="move_to",
    )
    if level == "L3_HARD_ESTOP":
        ok, reason = guard.validate_command(fresh_cmd, idle_state)
        assert not ok
        assert "estop" in reason
        assert guard.reset_estop() is True
        ok, reason = guard.validate_command(fresh_cmd, idle_state)
        assert ok, reason
    else:
        ok, reason = guard.validate_command(fresh_cmd, idle_state)
        assert ok, reason

    recorder.close()
    flush_log = recorder.get_events("flush")
    assert any(e.event_type == "flush_triggered" for e in flush_log)
    assert sum(1 for e in flush_log if e.event_type == "epoch_rejected") == len(stale_cmds)


# ======================================================================
# Tier 2 Execution Barrier & BarrierGate
# ======================================================================


def test_tier2_execution_barrier_rejects_moving_and_allows_settled(
    tmp_path: Path,
) -> None:
    recorder = TimelineRecorder(tmp_path / "barrier.jsonl")
    guard = EpochFlushGuard(
        recorder=recorder,
        barrier_max_speed_mps=0.03,
        barrier_max_remaining_ms=40.0,
    )

    grasp_cmd = ActionCommand(
        cmd_id=make_id("cmd"),
        epoch_id=guard.epoch_id,
        tier="T2_BARRIER",
        name="grasp",
    )

    # Moving fast (0.15 m/s) -> rejected.
    moving_state = _make_state(eef_speed_mps=0.15, motion_mode="moving")
    assert guard.can_release_barrier(moving_state) is False
    ok, reason = guard.validate_command(grasp_cmd, moving_state)
    assert not ok
    assert "barrier" in reason
    assert "eef_speed_mps" in reason

    # Slow speed, but conflicting T1_BLENDABLE still has 120 ms remaining -> rejected.
    inflight_far = InFlightStatus(
        cmd_id="cmd_move_1",
        remaining_time_ms=120.0,
        planned_end_pose=[0.42, 0.0, 0.15, 1.0, 0.0, 0.0, 0.0],
        eef_speed_mps=0.01,
        name="move_to",
        tier="T1_BLENDABLE",
        epoch_id=guard.epoch_id,
    )
    inflight_state = _make_state(
        eef_speed_mps=0.01, motion_mode="moving", in_flight_cmd=inflight_far
    )
    assert guard.can_release_barrier(inflight_state) is False
    ok, reason = guard.validate_command(grasp_cmd, inflight_state)
    assert not ok
    assert "remaining_time_ms" in reason

    # Forbidden mode compliant_retract -> rejected even at speed 0.
    retract_state = _make_state(eef_speed_mps=0.0, motion_mode="compliant_retract")
    assert guard.can_release_barrier(retract_state) is False
    ok, reason = guard.validate_command(grasp_cmd, retract_state)
    assert not ok
    assert "compliant_retract" in reason

    # Settled state (eef_speed_mps = 0.01, remaining <= 40ms / none) -> allowed!
    settled_state = _make_state(eef_speed_mps=0.01, motion_mode="idle")
    assert guard.can_release_barrier(settled_state) is True
    ok, reason = guard.validate_command(grasp_cmd, settled_state)
    assert ok, reason

    # Also allowed when in-flight T1 is nearly complete (<= 40 ms) and speed <= 0.03 m/s.
    inflight_near = InFlightStatus(
        cmd_id="cmd_move_1",
        remaining_time_ms=25.0,
        planned_end_pose=[0.42, 0.0, 0.15, 1.0, 0.0, 0.0, 0.0],
        eef_speed_mps=0.01,
        name="move_to",
        tier="T1_BLENDABLE",
        epoch_id=guard.epoch_id,
    )
    near_done_state = _make_state(
        eef_speed_mps=0.01, motion_mode="moving", in_flight_cmd=inflight_near
    )
    assert guard.can_release_barrier(near_done_state) is True
    ok, reason = guard.validate_command(grasp_cmd, near_done_state)
    assert ok, reason

    # Verify barrier rejections were logged to the "flush" stream.
    recorder.close()
    barrier_logs = [
        e for e in recorder.get_events("flush") if e.event_type == "barrier_rejected"
    ]
    assert len(barrier_logs) == 3


def test_barrier_gate_queues_releases_and_purges_on_flush() -> None:
    guard = EpochFlushGuard()
    gate = BarrierGate(guard)

    grasp_cmd = ActionCommand(
        cmd_id="cmd_grasp_1",
        epoch_id=guard.epoch_id,
        tier="T2_BARRIER",
        name="grasp",
    )
    ok, msg = gate.enqueue(grasp_cmd)
    assert ok and msg == "queued_at_barrier"
    assert gate.pending_count == 1

    # Not settled yet -> stays queued.
    moving = _make_state(eef_speed_mps=0.12, motion_mode="moving")
    assert gate.can_release_barrier(moving) is False
    assert gate.poll_ready(moving) is None
    assert gate.pending_count == 1

    # Settled -> pops and releases the command!
    settled = _make_state(eef_speed_mps=0.01, motion_mode="idle")
    assert gate.can_release_barrier(settled) is True
    released = gate.poll_ready(settled)
    assert released is not None
    assert released.cmd_id == "cmd_grasp_1"
    assert gate.pending_count == 0

    # Queue another grasp, then trigger a flush -> must purge queued command immediately!
    grasp_cmd_2 = ActionCommand(
        cmd_id="cmd_grasp_2",
        epoch_id=guard.epoch_id,
        tier="T2_BARRIER",
        name="grasp",
    )
    ok, _ = gate.enqueue(grasp_cmd_2)
    assert ok
    assert gate.pending_count == 1

    guard.trigger_flush("L1_SOFT_HOLD", "target_moved", moving)
    assert gate.pending_count == 0
    assert gate.poll_ready(settled) is None


# ======================================================================
# L2 Force Spike, Compliant Retract, Subscribers, and Debounce
# ======================================================================


def test_l2_force_spike_retract_subscribers_and_debounce(tmp_path: Path) -> None:
    hal = _SpyRobotHAL()
    clock = _ManualClock()
    recorder = TimelineRecorder(tmp_path / "l2_force.jsonl")
    guard = EpochFlushGuard(
        hal=hal,
        recorder=recorder,
        initial_epoch=1,
        default_l2_force_limit_n=8.0,
        l2_debounce_ms=150.0,
        retract_distance_m=0.05,
        clock_ns=clock,
    )

    received: list[FlushEvent] = []

    def _broken_subscriber(evt: FlushEvent) -> None:
        raise RuntimeError(f"boom on epoch {evt.new_epoch}")

    def _healthy_subscriber(evt: FlushEvent) -> None:
        received.append(evt)

    guard.on_flush(_broken_subscriber)
    guard.on_flush(_healthy_subscriber)

    # Set force spike on MockRobotHAL.
    initial_z = hal.eef_pose[2]
    hal.wrench_6d = [0.0, 0.0, 10.5, 0.0, 0.0, 0.0]
    hal.motion_mode = "moving"
    active_cmd = ActionCommand(
        cmd_id="cmd_push_1",
        epoch_id=guard.epoch_id,
        tier="T1_BLENDABLE",
        name="move_to",
        stop_on_force_n=8.0,
    )

    # 1. Force spike triggers L2_COMPLIANT_ABORT + compliant_retract + epoch bump.
    evt1 = guard.check_safety(hal.get_state(), active_cmd=active_cmd)
    assert evt1 is not None
    assert evt1.level == "L2_COMPLIANT_ABORT"
    assert evt1.old_epoch == 1
    assert evt1.new_epoch == 2
    assert evt1.aborted_cmd_ids == ["cmd_push_1"]
    assert evt1.contact_wrench_6d == [0.0, 0.0, 10.5, 0.0, 0.0, 0.0]
    assert hal.motion_mode == "compliant_retract"
    assert pytest.approx(hal.eef_pose[2], abs=1e-6) == initial_z + 0.05
    assert pytest.approx(evt1.actual_eef_pose[2], abs=1e-6) == initial_z + 0.05
    assert len(hal.retract_calls) == 1
    assert hal.retract_calls[0][0] == pytest.approx(0.05)
    assert len(received) == 1
    assert received[0].new_epoch == 2

    # 2. Duplicate force ticks within 150 ms retract window are debounced!
    for step_ms in (10.0, 40.0, 50.0, 40.0):  # total +140 ms < 150 ms
        clock.advance_ms(step_ms)
        dup = guard.check_safety(hal.get_state(), active_cmd=active_cmd)
        assert dup is None

    assert guard.epoch_id == 2
    assert len(hal.retract_calls) == 1
    assert len(received) == 1
    assert guard.debounced_flush_count == 4

    # 2b. Even past 150 ms, while motion_mode is still "compliant_retract", L2 remains suppressed!
    clock.advance_ms(20.0)  # total +160 ms >= 150 ms
    assert hal.motion_mode == "compliant_retract"
    assert guard.check_safety(hal.get_state(), active_cmd=active_cmd) is None
    assert guard.epoch_id == 2
    assert len(hal.retract_calls) == 1

    # 3. Once retract completes (motion_mode returns to "moving") and debounce elapsed,
    #    a new overload triggers a fresh L2 flush.
    hal.motion_mode = "moving"
    evt2 = guard.check_safety(hal.get_state(), active_cmd=active_cmd)
    assert evt2 is not None
    assert evt2.old_epoch == 2
    assert evt2.new_epoch == 3
    assert len(hal.retract_calls) == 2
    assert len(received) == 2

    # 4. Command-specific lower stop_on_force_n overrides default 8.0 N.
    clock.advance_ms(200.0)
    hal.motion_mode = "moving"
    hal.wrench_6d = [0.0, 0.0, 5.5, 0.0, 0.0, 0.0]
    gentle_cmd = ActionCommand(
        cmd_id="cmd_gentle",
        epoch_id=guard.epoch_id,
        tier="T2_BARRIER",
        name="compliant_insert",
        stop_on_force_n=4.0,
    )
    evt3 = guard.check_safety(hal.get_state(), active_cmd=gentle_cmd)
    assert evt3 is not None
    assert evt3.level == "L2_COMPLIANT_ABORT"
    assert evt3.new_epoch == 4

    recorder.close()


# ======================================================================
# L3 Hard E-Stop Latch, Escalation, and Workspace Safety Box
# ======================================================================


def test_l3_estop_latches_escalates_and_checks_workspace() -> None:
    hal = _SpyRobotHAL()
    clock = _ManualClock()
    guard = EpochFlushGuard(
        hal=hal, l2_debounce_ms=150.0, l3_force_limit_n=25.0, clock_ns=clock
    )

    # First trigger L2 so L2 debounce window is active.
    hal.wrench_6d = [0.0, 0.0, 10.5, 0.0, 0.0, 0.0]
    evt_l2 = guard.check_safety(hal.get_state())
    assert evt_l2 is not None and evt_l2.level == "L2_COMPLIANT_ABORT"
    assert guard.epoch_id == 2

    # 5 ms later, critical force (> 25 N) MUST escalate immediately to L3!
    clock.advance_ms(5.0)
    hal.wrench_6d = [0.0, 0.0, 27.0, 0.0, 0.0, 0.0]
    evt_l3 = guard.check_safety(hal.get_state())
    assert evt_l3 is not None
    assert evt_l3.level == "L3_HARD_ESTOP"
    assert evt_l3.new_epoch == 3
    assert hal.motion_mode == "estop"
    assert len(hal.estop_calls) == 1
    assert guard.estop_latched is True

    # Repeated check_safety ticks while latched do NOT storm additional L3 flushes.
    assert guard.check_safety(hal.get_state()) is None
    assert guard.epoch_id == 3

    # ALL commands (even on current epoch 3) are rejected while latched.
    cmd_e3 = ActionCommand(
        cmd_id="cmd_after_estop",
        epoch_id=guard.epoch_id,
        tier="T0_READONLY",
        name="keep_going",
    )
    clean_state = _make_state(motion_mode="idle")
    ok, reason = guard.validate_command(cmd_e3, clean_state)
    assert not ok
    assert "estop_latched" in reason

    # Explicit reset_estop() unlatches and allows commands again.
    assert guard.reset_estop("operator_cleared") is True
    assert guard.estop_latched is False
    assert guard.reset_estop() is False
    ok, reason = guard.validate_command(cmd_e3, clean_state)
    assert ok, reason

    # Workspace boundary breach also triggers L3_HARD_ESTOP.
    oob_state = _make_state(eef_pose=[0.95, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0])
    evt_ws = guard.check_safety(oob_state)
    assert evt_ws is not None
    assert evt_ws.level == "L3_HARD_ESTOP"
    assert "workspace_boundary_breach" in evt_ws.reason
    assert guard.estop_latched is True


# ======================================================================
# L1 Target Displacement, Tracking Residual, and Background Watchdog
# ======================================================================


def test_l1_target_displacement_and_tracking_residual() -> None:
    hal = _SpyRobotHAL()
    guard = EpochFlushGuard(hal=hal, l2_debounce_ms=0.0)
    state = hal.get_state()

    # Target displacement <= 2 cm -> no flush.
    assert guard.check_target_displacement(0.015, state, label="red_cube") is None
    assert guard.epoch_id == 1

    # Target displacement > 2 cm -> L1_SOFT_HOLD.
    evt_l1 = guard.check_target_displacement(0.035, state, label="red_cube")
    assert evt_l1 is not None
    assert evt_l1.level == "L1_SOFT_HOLD"
    assert evt_l1.contact_wrench_6d is None
    assert hal.motion_mode == "soft_hold"
    assert len(hal.soft_hold_calls) == 1

    # Target moved callback bridge for PerceptionSource.
    cb = guard.make_target_moved_callback()
    obj = SceneObject(
        obj_id="track_cube_1",
        label="red_cube",
        pos_xyz=(0.45, 0.05, 0.03),
        quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        bbox_xyz=(0.05, 0.05, 0.05),
        conf=0.95,
        age_ms=10,
        status="tracked",
    )
    cb(obj, 0.04)
    assert guard.epoch_id == 3
    assert len(hal.soft_hold_calls) == 2

    # Tracking residual <= 6 cm -> no flush; > 6 cm -> L2_COMPLIANT_ABORT.
    assert (
        guard.check_displacement_residual([0.40, 0.0, 0.25], [0.43, 0.0, 0.25], state)
        is None
    )
    evt_res = guard.check_displacement_residual(
        [0.40, 0.0, 0.25], [0.50, 0.0, 0.25], state
    )
    assert evt_res is not None
    assert evt_res.level == "L2_COMPLIANT_ABORT"
    assert len(hal.retract_calls) == 1


def test_background_safety_watchdog_triggers_retract() -> None:
    hal = _SpyRobotHAL()
    guard = EpochFlushGuard(hal=hal, default_l2_force_limit_n=8.0)
    triggered = threading.Event()
    guard.on_flush(lambda evt: triggered.set() if evt.level == "L2_COMPLIANT_ABORT" else None)

    guard.start_watchdog(poll_hz=200.0)
    try:
        hal.wrench_6d = [0.0, 0.0, 12.5, 0.0, 0.0, 0.0]
        assert triggered.wait(timeout=1.0), "Watchdog did not detect force spike in time"
        assert hal.motion_mode == "compliant_retract"
        assert guard.epoch_id >= 2
    finally:
        guard.stop_watchdog()


# ======================================================================
# TimelineRecorder & TimelineReplayer (JSONL + MCAP + 4 Concurrent Streams)
# ======================================================================


def test_timeline_recorder_and_replayer_four_concurrent_streams(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "episode_01.jsonl"
    mcap_path = tmp_path / "episode_01.mcap.json"

    t0 = 10_000_000_000  # 10 s monotonic base
    ms = 1_000_000

    with TimelineRecorder(
        jsonl_path,
        episode_id="ep_test_01",
        metadata={"task_id": "pick_red_cube", "mode": "async_m1"},
        flush_every=4,
        mcap_export_path=mcap_path,
    ) as rec:
        # 1. Perception ticks (epoch 1)
        rec.record("perception", "scene_updated", 1, {"obj_id": "red_cube", "count": 1}, monotonic_ns=t0 + 0 * ms)
        # 2. Execution starts cmd_1
        rec.record("execution", "cmd_started", 1, {"cmd_id": "cmd_1", "name": "move_to", "status": "accepted"}, monotonic_ns=t0 + 20 * ms)
        # 3. Inference lookahead starts during cmd_1
        rec.record("inference", "request_started", 1, {"request_id": "req_1"}, monotonic_ns=t0 + 100 * ms)
        rec.record("perception", "scene_updated", 1, {"obj_id": "red_cube", "count": 1}, monotonic_ns=t0 + 150 * ms)
        rec.record("inference", "request_completed", 1, {"request_id": "req_1", "latency_ms": 180.0, "aborted": False}, monotonic_ns=t0 + 280 * ms)
        # 4. cmd_2 blends into cmd_1 before cmd_1 ends -> 0.0 ms idle gap!
        rec.record("execution", "cmd_started", 1, {"cmd_id": "cmd_2", "name": "approach", "status": "blended"}, monotonic_ns=t0 + 300 * ms)
        rec.record("execution", "cmd_completed", 1, {"cmd_id": "cmd_1", "status": "completed", "duration_ms": 300.0}, monotonic_ns=t0 + 320 * ms)
        # 5. Another inference req_2 starts, then L2 flush interrupts it!
        rec.record("inference", "request_started", 1, {"request_id": "req_2"}, monotonic_ns=t0 + 350 * ms)
        rec.record(
            "flush",
            "flush_triggered",
            2,
            {
                "old_epoch": 1,
                "new_epoch": 2,
                "level": "L2_COMPLIANT_ABORT",
                "reason": "force_limit_exceeded",
                "aborted_cmd_ids": ["cmd_2"],
            },
            monotonic_ns=t0 + 400 * ms,
        )
        rec.record("execution", "cmd_aborted", 2, {"cmd_id": "cmd_2", "status": "aborted"}, monotonic_ns=t0 + 405 * ms)
        rec.record("inference", "request_aborted", 2, {"request_id": "req_2", "aborted": True, "reason": "epoch_changed"}, monotonic_ns=t0 + 410 * ms)
        # 6. Recovery cmd_3 starts after a 145 ms pause -> idle gap = 145.0 ms!
        rec.record("perception", "scene_updated", 2, {"obj_id": "red_cube", "count": 1}, monotonic_ns=t0 + 500 * ms)
        rec.record("execution", "cmd_started", 2, {"cmd_id": "cmd_3", "name": "grasp", "status": "accepted"}, monotonic_ns=t0 + 550 * ms)
        rec.record("execution", "cmd_completed", 2, {"cmd_id": "cmd_3", "status": "completed", "duration_ms": 200.0}, monotonic_ns=t0 + 750 * ms)

    assert jsonl_path.exists()
    assert mcap_path.exists()

    # Reload from JSONL and verify everything faithfully.
    replayer = TimelineReplayer.from_jsonl(jsonl_path)
    validation = replayer.validate()
    assert validation.is_valid is True
    assert validation.is_monotonic is True
    assert validation.is_per_stream_monotonic is True
    assert validation.schema_errors == []
    assert validation.total_events == 14

    timelines = replayer.get_parallel_timelines()
    for stream_name in CORE_STREAMS:
        assert stream_name in timelines
        assert len(timelines[stream_name]) >= 1

    assert len(timelines["perception"]) == 3
    assert len(timelines["inference"]) == 4
    assert len(timelines["flush"]) == 1
    assert len(timelines["execution"]) == 6

    analytics = replayer.compute_analytics()
    assert analytics.total_events == 14
    assert pytest.approx(analytics.duration_s, abs=1e-6) == 0.75
    assert analytics.epoch_ids == [1, 2]
    assert analytics.flush_count == 1
    assert analytics.aborted_request_count == 1
    assert len(analytics.epoch_transitions) == 1
    assert analytics.epoch_transitions[0]["old_epoch"] == 1
    assert analytics.epoch_transitions[0]["new_epoch"] == 2
    assert analytics.epoch_transitions[0]["level"] == "L2_COMPLIANT_ABORT"

    # Idle gaps: cmd_1 (20..320) -> cmd_2 (300..405) = 0.0 ms (blended),
    #            cmd_2 (300..405) -> cmd_3 (550..750) = 145.0 ms!
    gaps = replayer.compute_idle_gaps_ms()
    assert gaps == [0.0, 145.0]
    assert analytics.mean_idle_gap_ms == pytest.approx(72.5)
    assert analytics.max_idle_gap_ms == pytest.approx(145.0)

    # Render ASCII Gantt timeline summary.
    summary = replayer.render_timeline_summary(width=50)
    for stream_name in CORE_STREAMS:
        assert stream_name in summary
    assert "Async-RUA Multi-Stream Timeline Summary" in summary
    assert "L2_COMPLIANT_ABORT" in summary

    # Deterministic offline step-by-step callback replay.
    replayed_by_stream: dict[str, list[RecordEvent]] = {s: [] for s in CORE_STREAMS}
    all_replayed: list[RecordEvent] = []
    count = replayer.replay(
        {
            "perception": replayed_by_stream["perception"].append,
            "inference": replayed_by_stream["inference"].append,
            "flush": replayed_by_stream["flush"].append,
            "execution": replayed_by_stream["execution"].append,
            "*": all_replayed.append,
        },
        speed=0.0,
    )
    assert count == 14
    assert len(all_replayed) == 14
    assert [e.monotonic_ns for e in all_replayed] == sorted(
        e.monotonic_ns for e in all_replayed
    )
    assert len(replayed_by_stream["perception"]) == 3
    assert len(replayed_by_stream["inference"]) == 4
    assert len(replayed_by_stream["flush"]) == 1
    assert len(replayed_by_stream["execution"]) == 6

    # Verify MCAP JSON envelope structure & reload parity.
    mcap_doc = json.loads(mcap_path.read_text(encoding="utf-8"))
    assert mcap_doc["format"] == "mcap-json-envelope"
    assert mcap_doc["schema_version"] == MCAP_SCHEMA_VERSION
    assert mcap_doc["episode_id"] == "ep_test_01"
    assert len(mcap_doc["channels"]) >= 4
    assert mcap_doc["statistics"]["message_count"] == 14

    mcap_replayer = TimelineReplayer.from_mcap_json(mcap_path)
    assert len(mcap_replayer.events) == 14
    assert [e.to_dict() for e in mcap_replayer.events] == [
        e.to_dict() for e in replayer.events
    ]


def test_timeline_recorder_thread_safety_and_monotonic_auto_timestamps(
    tmp_path: Path,
) -> None:
    jsonl_path = tmp_path / "mt_recording.jsonl"
    rec = TimelineRecorder(jsonl_path, flush_every=16)
    streams = list(CORE_STREAMS)
    per_thread = 40
    start_barrier = threading.Barrier(len(streams))

    def _writer(stream_name: Any) -> None:
        start_barrier.wait()
        for i in range(per_thread):
            rec.record(stream_name, f"tick_{i}", 1, {"seq": i})

    threads = [threading.Thread(target=_writer, args=(s,)) for s in streams]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    rec.close()

    replayer = TimelineReplayer.from_jsonl(jsonl_path)
    val = replayer.validate()
    assert val.is_valid is True
    assert val.is_monotonic is True
    assert val.total_events == len(streams) * per_thread
    for s in streams:
        assert len(replayer.get_stream(s)) == per_thread


def test_replayer_validates_ordering_and_schema_errors(tmp_path: Path) -> None:
    bad_order_path = tmp_path / "out_of_order.jsonl"
    lines = [
        json.dumps({"monotonic_ns": 2000, "stream": "perception", "event_type": "a", "epoch_id": 1, "payload": {}}),
        json.dumps({"monotonic_ns": 1000, "stream": "execution", "event_type": "b", "epoch_id": 1, "payload": {}}),
    ]
    bad_order_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    replayer = TimelineReplayer.from_jsonl(bad_order_path)
    val = replayer.validate()
    assert val.is_monotonic is False
    assert val.is_valid is False
    assert val.out_of_order_indices == [1]
    # Replayer still replays deterministically in sorted monotonic_ns order.
    seen_ts: list[int] = []
    replayer.replay(lambda e: seen_ts.append(e.monotonic_ns), speed=0.0)
    assert seen_ts == [1000, 2000]

    # Malformed schema line raises in strict mode and is reported in non-strict mode.
    bad_schema_path = tmp_path / "bad_schema.jsonl"
    bad_schema_path.write_text(
        json.dumps({"monotonic_ns": 1000, "stream": "unknown_stream", "event_type": "x", "epoch_id": 1, "payload": {}})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        TimelineReplayer.from_jsonl(bad_schema_path, strict=True)

    non_strict = TimelineReplayer.from_jsonl(bad_schema_path, strict=False)
    val2 = non_strict.validate()
    assert val2.is_valid is False
    assert len(val2.schema_errors) >= 1


# ======================================================================
# Milestone 2: Watchdog Auto-Extraction, Tier 1 Blending, & 4-Stream Overlap
# ======================================================================


def test_watchdog_auto_extracts_inflight_and_purges_barrier_without_retrigger_during_retract(
    tmp_path: Path,
) -> None:
    import time

    hal = _SpyRobotHAL()
    recorder = TimelineRecorder(tmp_path / "m2_watchdog.jsonl", flush_every=1)
    guard = EpochFlushGuard(
        hal=hal,
        recorder=recorder,
        default_l2_force_limit_n=8.0,
        l3_force_limit_n=25.0,
        l2_debounce_ms=40.0,
    )
    gate = BarrierGate(guard, auto_subscribe=False)
    guard.attach_barrier_gate(gate)

    # Active in-flight T1 motion + queued T2 grasp in BarrierGate.
    hal.motion_mode = "moving"
    hal.in_flight = InFlightStatus(
        cmd_id="cmd_inflight_move",
        remaining_time_ms=260.0,
        planned_end_pose=[0.45, 0.0, 0.12, 1.0, 0.0, 0.0, 0.0],
        eef_speed_mps=0.16,
        name="move_to",
        tier="T1_BLENDABLE",
        epoch_id=guard.epoch_id,
    )
    queued_grasp = ActionCommand(
        cmd_id="cmd_queued_grasp",
        epoch_id=guard.epoch_id,
        tier="T2_BARRIER",
        name="grasp",
    )
    ok, msg = gate.enqueue(queued_grasp)
    assert ok and msg == "queued_at_barrier"
    assert gate.pending_count == 1

    l2_events: list[FlushEvent] = []
    l3_events: list[FlushEvent] = []
    l2_done = threading.Event()
    l3_done = threading.Event()

    def _sub(evt: FlushEvent) -> None:
        if evt.level == "L2_COMPLIANT_ABORT":
            l2_events.append(evt)
            l2_done.set()
        elif evt.level == "L3_HARD_ESTOP":
            l3_events.append(evt)
            l3_done.set()

    guard.on_flush(_sub)
    guard.start_watchdog(poll_hz=200.0)
    try:
        # Inject 10 N force spike -> watchdog triggers L2, extracts both cmd_ids, purges gate.
        hal.wrench_6d = [0.0, 0.0, 10.0, 0.0, 0.0, 0.0]
        assert l2_done.wait(timeout=1.0), "Watchdog missed 10 N spike"
        assert len(l2_events) == 1
        assert l2_events[0].aborted_cmd_ids == ["cmd_inflight_move", "cmd_queued_grasp"]
        assert gate.pending_count == 0
        assert hal.motion_mode == "compliant_retract"
        assert guard.epoch_id == 2

        # Keep 10 N force active well past l2_debounce_ms (40 ms) while still in compliant_retract:
        # watchdog MUST NOT re-trigger L2!
        time.sleep(0.12)
        assert guard.epoch_id == 2
        assert len(hal.retract_calls) == 1
        assert len(l2_events) == 1

        # Critical force (> 25 N) DURING compliant_retract MUST still escalate to L3 immediately!
        hal.wrench_6d = [0.0, 0.0, 28.0, 0.0, 0.0, 0.0]
        assert l3_done.wait(timeout=1.0), "Watchdog failed to escalate L3 during retract"
        assert guard.estop_latched is True
        assert hal.motion_mode == "estop"
        assert len(l3_events) == 1
        assert guard.epoch_id == 3
    finally:
        guard.stop_watchdog()
        recorder.close()

    flush_types = [e.event_type for e in recorder.get_events("flush")]
    assert "barrier_queued" in flush_types
    assert "barrier_purged" in flush_types
    assert "flush_triggered" in flush_types


def test_tier1_blending_allowed_in_flight_while_tier2_blocked_until_settled(
    tmp_path: Path,
) -> None:
    clock = _ManualClock()
    recorder = TimelineRecorder(tmp_path / "m2_blending.jsonl", flush_every=1)
    guard = EpochFlushGuard(
        recorder=recorder,
        barrier_max_speed_mps=0.03,
        barrier_max_remaining_ms=40.0,
        l2_debounce_ms=150.0,
        clock_ns=clock,
    )
    gate = BarrierGate(guard)

    # Robot actively moving on a T1_BLENDABLE trajectory at 0.18 m/s.
    inflight_t1 = InFlightStatus(
        cmd_id="cmd_t1_1",
        remaining_time_ms=220.0,
        planned_end_pose=[0.44, 0.02, 0.18, 1.0, 0.0, 0.0, 0.0],
        eef_speed_mps=0.18,
        name="move_to",
        tier="T1_BLENDABLE",
        epoch_id=guard.epoch_id,
    )
    moving_state = _make_state(
        eef_speed_mps=0.18, motion_mode="moving", in_flight_cmd=inflight_t1
    )

    # Tier 1 blendable command MUST be accepted while another T1 is in-flight!
    blend_cmd = ActionCommand(
        cmd_id="cmd_t1_2",
        epoch_id=guard.epoch_id,
        tier="T1_BLENDABLE",
        name="approach",
        blend_radius_m=0.03,
    )
    ok, reason = guard.validate_command(blend_cmd, moving_state)
    assert ok, reason

    # Tier 2 barrier command MUST be blocked while moving at 0.18 m/s (and held in BarrierGate).
    grasp_cmd = ActionCommand(
        cmd_id="cmd_t2_grasp",
        epoch_id=guard.epoch_id,
        tier="T2_BARRIER",
        name="grasp",
    )
    ok, reason = guard.validate_command(grasp_cmd, moving_state)
    assert not ok
    assert "barrier" in reason

    ok, _ = gate.enqueue(grasp_cmd)
    assert ok
    assert gate.poll_ready(moving_state) is None

    # Once settled (eef_speed_mps <= 0.03, no long in-flight T1), BarrierGate releases grasp!
    settled_state = _make_state(eef_speed_mps=0.02, motion_mode="idle", in_flight_cmd=None)
    assert guard.can_release_barrier(settled_state) is True
    released = gate.poll_ready(settled_state)
    assert released is not None and released.cmd_id == "cmd_t2_grasp"

    # Active compliant_retract blocks T1_BLENDABLE until retract settles & debounce elapses.
    guard.trigger_flush("L2_COMPLIANT_ABORT", "contact", moving_state)
    fresh_t1 = ActionCommand(
        cmd_id="cmd_t1_recover",
        epoch_id=guard.epoch_id,
        tier="T1_BLENDABLE",
        name="move_to",
    )
    active_retract = _make_state(eef_speed_mps=0.15, motion_mode="compliant_retract")
    ok, reason = guard.validate_command(fresh_t1, active_retract)
    assert not ok
    assert "compliant_retract" in reason

    # Once retract finishes (speed <= 0.03 & past debounce), recovery T1 is allowed.
    clock.advance_ms(200.0)
    finished_retract = _make_state(eef_speed_mps=0.005, motion_mode="compliant_retract")
    ok, reason = guard.validate_command(fresh_t1, finished_retract)
    assert ok, reason

    recorder.close()
    flush_types = [e.event_type for e in recorder.get_events("flush")]
    assert "barrier_queued" in flush_types
    assert "barrier_released" in flush_types
    assert "retract_rejected" in flush_types


def test_replayer_four_timelines_overlap_metrics_and_blended_idle_gaps(
    tmp_path: Path,
) -> None:
    jsonl_path = tmp_path / "async_m2_run.jsonl"
    mcap_path = tmp_path / "async_m2_run.mcap.json"
    t0 = 50_000_000_000
    ms = 1_000_000

    with TimelineRecorder(
        jsonl_path,
        episode_id="ep_async_m2",
        metadata={"mode": "async_m2"},
        mcap_export_path=mcap_path,
    ) as rec:
        # Initial perception & non-overlapping initial inference req_0 [0..150 ms].
        rec.record("perception", "scene_updated", 1, {"num_objects": 2}, monotonic_ns=t0 + 0 * ms)
        rec.record("inference", "started", 1, {"request_id": "req_0", "trigger": "initial"}, monotonic_ns=t0 + 10 * ms)
        rec.record("inference", "finished", 1, {"request_id": "req_0", "aborted": False, "latency_ms": 140.0}, monotonic_ns=t0 + 150 * ms)

        # cmd_1 starts at 160 ms, runs to 500 ms.
        rec.record("execution", "dispatched", 1, {"cmd_id": "cmd_1", "name": "move_to", "tier": "T1_BLENDABLE", "status": "accepted"}, monotonic_ns=t0 + 160 * ms)

        # Lookahead inference req_1 runs [220..440 ms] -> OVERLAPS cmd_1 [160..500 ms] (220 ms)!
        rec.record("perception", "scene_updated", 1, {"num_objects": 2}, monotonic_ns=t0 + 200 * ms)
        rec.record("inference", "started", 1, {"request_id": "req_1", "trigger": "lookahead"}, monotonic_ns=t0 + 220 * ms)
        rec.record("inference", "finished", 1, {"request_id": "req_1", "aborted": False, "latency_ms": 220.0}, monotonic_ns=t0 + 440 * ms)

        # cmd_2 dispatches as a genuine overlapping blend at 498 ms while cmd_1 finishes at 500 ms -> 0.0 ms gap!
        rec.record("execution", "dispatched", 1, {"cmd_id": "cmd_2", "name": "approach", "tier": "T1_BLENDABLE", "status": "blended"}, monotonic_ns=t0 + 498 * ms)
        rec.record("execution", "settled", 1, {"cmd_id": "cmd_1", "status": "blended", "duration_ms": 340.0}, monotonic_ns=t0 + 500 * ms)

        # Control-only keep_going event should be ignored by idle gap & span metrics.
        rec.record("execution", "keep_going", 1, {"cmd_id": "cmd_noop_1"}, monotonic_ns=t0 + 550 * ms)

        # Lookahead inference req_2 runs [580..760 ms] -> OVERLAPS cmd_2 [498..800 ms] (180 ms)!
        rec.record("inference", "started", 1, {"request_id": "req_2", "trigger": "lookahead"}, monotonic_ns=t0 + 580 * ms)
        rec.record("inference", "finished", 1, {"request_id": "req_2", "aborted": False, "latency_ms": 180.0}, monotonic_ns=t0 + 760 * ms)

        # cmd_3 blends in at 799 ms while cmd_2 finishes at 800 ms -> genuine 0.0 ms gap!
        rec.record("execution", "blended", 1, {"cmd_id": "cmd_3", "name": "descend", "status": "blended"}, monotonic_ns=t0 + 799 * ms)
        rec.record("execution", "settled", 1, {"cmd_id": "cmd_2", "status": "completed", "duration_ms": 302.0}, monotonic_ns=t0 + 800 * ms)
        rec.record("execution", "settled", 1, {"cmd_id": "cmd_3", "status": "completed", "duration_ms": 201.0}, monotonic_ns=t0 + 1000 * ms)

        # Flush event + 120 ms non-blended recovery gap before cmd_4.
        rec.record("flush", "flush_triggered", 2, {"old_epoch": 1, "new_epoch": 2, "level": "L1_SOFT_HOLD", "reason": "target_moved"}, monotonic_ns=t0 + 1050 * ms)
        rec.record("execution", "dispatched", 2, {"cmd_id": "cmd_4", "name": "grasp", "tier": "T2_BARRIER", "status": "accepted"}, monotonic_ns=t0 + 1120 * ms)
        rec.record("execution", "settled", 2, {"cmd_id": "cmd_4", "status": "completed", "duration_ms": 180.0}, monotonic_ns=t0 + 1300 * ms)
        rec.record("execution", "done_signaled", 2, {"cmd_id": "cmd_done"}, monotonic_ns=t0 + 1310 * ms)

    replayer = TimelineReplayer.from_jsonl(jsonl_path)

    # 1. Reconstruct exact 4 concurrent timelines sorted by monotonic_ns.
    four = replayer.reconstruct_four_timelines()
    assert list(four.keys()) == list(CORE_STREAMS)
    assert len(four["perception"]) == 2
    assert len(four["inference"]) == 6
    assert len(four["flush"]) == 1
    assert len(four["execution"]) == 10
    for stream_events in four.values():
        ts_list = [e.monotonic_ns for e in stream_events]
        assert ts_list == sorted(ts_list)

    # 2. Verify completeness, disk round-trip parity, blended 0.0 ms idle gaps, and parallel overlap!
    report = replayer.verify_replay_completeness()
    assert report["complete"] is True
    assert report["is_valid"] is True
    assert report["is_monotonic"] is True
    assert report["all_timestamps_non_negative"] is True
    assert report["jsonl_roundtrip_ok"] is True
    assert report["mcap_roundtrip_ok"] is True
    assert report["disk_jsonl_parity_ok"] is True
    assert report["disk_mcap_parity_ok"] is True
    assert report["total_inference_spans"] == 3
    assert report["total_execution_spans"] == 4
    assert report["inference_overlapped_with_execution_count"] == 2
    assert report["overlapped_request_ids"] == ["req_1", "req_2"]
    assert report["total_overlap_ms"] == pytest.approx(400.0)  # 220 ms + 180 ms
    assert report["idle_gaps_ms"] == [0.0, 0.0, 120.0]
    assert report["mean_idle_gap_ms"] == pytest.approx(40.0)
    assert report["max_idle_gap_ms"] == pytest.approx(120.0)

    # Analytics and ASCII summary reflect overlap count too.
    analytics = replayer.compute_analytics()
    assert analytics.inference_overlapped_with_execution_count == 2
    assert analytics.total_overlap_ms == pytest.approx(400.0)
    assert "Overlapped Inf: 2" in replayer.render_timeline_summary()

    # 3. Synchronous baseline episode must report 0 overlapped inferences.
    sync_path = tmp_path / "sync_run.jsonl"
    with TimelineRecorder(sync_path) as sync_rec:
        sync_rec.record("inference", "started", 1, {"request_id": "s1"}, monotonic_ns=t0 + 0 * ms)
        sync_rec.record("inference", "finished", 1, {"request_id": "s1", "latency_ms": 200.0}, monotonic_ns=t0 + 200 * ms)
        sync_rec.record("execution", "dispatched", 1, {"cmd_id": "c1", "status": "accepted"}, monotonic_ns=t0 + 205 * ms)
        sync_rec.record("execution", "settled", 1, {"cmd_id": "c1", "status": "completed", "duration_ms": 300.0}, monotonic_ns=t0 + 505 * ms)
        sync_rec.record("inference", "started", 1, {"request_id": "s2"}, monotonic_ns=t0 + 510 * ms)
        sync_rec.record("inference", "finished", 1, {"request_id": "s2", "latency_ms": 200.0}, monotonic_ns=t0 + 710 * ms)
        sync_rec.record("execution", "dispatched", 1, {"cmd_id": "c2", "status": "accepted"}, monotonic_ns=t0 + 715 * ms)
        sync_rec.record("execution", "settled", 1, {"cmd_id": "c2", "status": "completed", "duration_ms": 300.0}, monotonic_ns=t0 + 1015 * ms)

    sync_report = TimelineReplayer.from_jsonl(sync_path).verify_replay_completeness()
    assert sync_report["complete"] is True
    assert sync_report["inference_overlapped_with_execution_count"] == 0
    assert sync_report["total_overlap_ms"] == 0.0
    assert sync_report["idle_gaps_ms"] == [210.0]


# ======================================================================
# Phase v1.1: Non-Downgradable L3 Race, TOCTOU GuardedHAL, Honest Gaps, Bounded RAM
# ======================================================================


def test_racing_l2_cannot_overwrite_l3_estop() -> None:
    import time

    # --- Scenario A: L2 enters Phase 1 first, pauses before Phase 2b HAL call while L3 wins ---
    class _EpochAwareSpyHAL(_SpyRobotHAL):
        def __init__(self) -> None:
            super().__init__()
            self.call_order: list[tuple[str, int | None]] = []
            self.bumped_epochs: list[int] = []
            self.retract_delay_s: float = 0.0
            self.retract_entered = threading.Event()
            self.allow_retract_finish = threading.Event()
            self.allow_retract_finish.set()

        def bump_min_epoch(self, new_epoch: int) -> None:
            self.bumped_epochs.append(new_epoch)

        def compliant_retract(
            self,
            distance_m: float = 0.05,
            reason: str = "",
            *,
            new_epoch: int | None = None,
        ) -> RobotState:
            self.retract_entered.set()
            if self.retract_delay_s > 0:
                time.sleep(self.retract_delay_s)
            self.allow_retract_finish.wait(timeout=2.0)
            self.call_order.append(("compliant_retract", new_epoch))
            return super().compliant_retract(distance_m=distance_m, reason=reason)

        def hard_estop(
            self, reason: str = "", *, new_epoch: int | None = None
        ) -> RobotState:
            self.call_order.append(("hard_estop", new_epoch))
            return super().hard_estop(reason=reason)

    # Gate hook deterministically pauses L2 in Phase 2a right before Phase 2b HAL execution.
    l2_paused_before_hal = threading.Event()
    release_l2 = threading.Event()

    class _PausingBarrierGate(BarrierGate):
        def purge_stale(self, min_epoch: int, reason: str = "flush") -> list[str]:
            if "L2_COMPLIANT_ABORT" in reason:
                l2_paused_before_hal.set()
                release_l2.wait(timeout=2.0)
            return super().purge_stale(min_epoch, reason=reason)

    hal_a = _EpochAwareSpyHAL()
    guard_a = EpochFlushGuard(hal=hal_a, initial_epoch=1)
    _PausingBarrierGate(guard_a)

    l2_state = _make_state(wrench_6d=[0.0, 0.0, 11.0, 0.0, 0.0, 0.0], motion_mode="moving")
    l3_state = _make_state(wrench_6d=[0.0, 0.0, 30.0, 0.0, 0.0, 0.0], motion_mode="moving")
    l2_result: list[FlushEvent] = []
    l3_result: list[FlushEvent] = []

    t_l2 = threading.Thread(
        target=lambda: l2_result.append(
            guard_a.trigger_flush("L2_COMPLIANT_ABORT", "slow_l2_contact", l2_state)
        )
    )
    t_l2.start()
    assert l2_paused_before_hal.wait(timeout=2.0)

    # Now L3 escalates immediately while L2 is stalled before HAL execution.
    t_l3 = threading.Thread(
        target=lambda: l3_result.append(
            guard_a.trigger_flush("L3_HARD_ESTOP", "immediate_l3_overload", l3_state)
        )
    )
    t_l3.start()
    t_l3.join(timeout=2.0)
    assert len(l3_result) == 1
    assert guard_a.estop_latched is True
    assert hal_a.motion_mode == "estop"

    # Unblock the slow L2 thread: it MUST skip compliant_retract and NOT overwrite last_flush_event!
    release_l2.set()
    t_l2.join(timeout=2.0)
    assert len(l2_result) == 1
    assert guard_a.estop_latched is True
    assert hal_a.motion_mode == "estop"
    assert len(hal_a.retract_calls) == 0
    assert len(hal_a.estop_calls) == 1
    assert hal_a.call_order == [("hard_estop", 3)]
    assert guard_a.last_flush_event is not None
    assert guard_a.last_flush_event.level == "L3_HARD_ESTOP"
    assert guard_a.last_flush_event.new_epoch == 3
    assert 2 in hal_a.bumped_epochs and 3 in hal_a.bumped_epochs

    # --- Scenario B: L2 is already executing inside a slow HAL retract when L3 escalates ---
    hal_b = _EpochAwareSpyHAL()
    hal_b.allow_retract_finish.clear()
    guard_b = EpochFlushGuard(hal=hal_b, initial_epoch=1)

    t_l2_b = threading.Thread(
        target=lambda: guard_b.trigger_flush("L2_COMPLIANT_ABORT", "in_hal_l2", l2_state)
    )
    t_l2_b.start()
    assert hal_b.retract_entered.wait(timeout=2.0)

    t_l3_b = threading.Thread(
        target=lambda: guard_b.trigger_flush("L3_HARD_ESTOP", "escalated_l3", l3_state)
    )
    t_l3_b.start()

    # Wait briefly for L3 Phase 1 to latch estop before letting slow retract finish.
    deadline = time.monotonic() + 2.0
    while not guard_b.estop_latched and time.monotonic() < deadline:
        time.sleep(0.002)
    assert guard_b.estop_latched is True
    assert 3 in hal_b.bumped_epochs

    hal_b.allow_retract_finish.set()
    t_l2_b.join(timeout=2.0)
    t_l3_b.join(timeout=2.0)

    # hard_estop MUST run strictly AFTER compliant_retract; final mode and last_flush_event are L3!
    assert [name for name, _ in hal_b.call_order] == ["compliant_retract", "hard_estop"]
    assert hal_b.motion_mode == "estop"
    assert guard_b.estop_latched is True
    assert guard_b.last_flush_event is not None
    assert guard_b.last_flush_event.level == "L3_HARD_ESTOP"
    assert guard_b.last_flush_event.new_epoch == 3


def test_toctou_guarded_hal_zero_stale_dispatches() -> None:
    raw_hal = MockRobotHAL()
    guard = EpochFlushGuard(initial_epoch=1)
    guarded_hal = GuardedRobotHAL(raw_hal, guard)
    guard.attach_hal(guarded_hal)

    iterations = 200
    state = _make_state(motion_mode="moving")
    start_barrier = threading.Barrier(3)
    stop_flag = threading.Event()

    stale_accepted: list[tuple[int, int, str]] = []
    accepted_count = 0
    rejected_count = 0
    stats_lock = threading.Lock()

    def _flusher() -> None:
        start_barrier.wait()
        for i in range(iterations):
            guard.trigger_flush("L1_SOFT_HOLD", f"race_flush_{i}", state)
        stop_flag.set()

    def _dispatcher(worker_id: int) -> None:
        nonlocal accepted_count, rejected_count
        start_barrier.wait()
        seq = 0
        while not stop_flag.is_set() or seq < iterations:
            # Sample epoch before dispatch (creating a classic TOCTOU window) and also
            # deliberately send explicitly stale epoch-1 commands every 4th iteration.
            sampled_epoch = guard.epoch_id
            cmd_epoch = 1 if (seq % 4 == 0 and sampled_epoch > 1) else sampled_epoch
            cmd = ActionCommand(
                cmd_id=f"cmd_w{worker_id}_{seq}",
                epoch_id=cmd_epoch,
                tier="T1_BLENDABLE",
                name="move_to",
                args={"target_xyz": [0.40, 0.0, 0.25]},
            )
            # Capture epoch strictly before send_motion; if epoch was already > cmd_epoch,
            # this command is provably stale and MUST NEVER be accepted.
            pre_epoch = guard.epoch_id
            res = guarded_hal.send_motion(cmd)
            with stats_lock:
                if res.status in ("accepted", "blended", "completed"):
                    accepted_count += 1
                    if cmd_epoch < pre_epoch:
                        stale_accepted.append((cmd_epoch, pre_epoch, res.status))
                else:
                    rejected_count += 1
            seq += 1
            if seq >= iterations * 2 and stop_flag.is_set():
                break

    threads = [
        threading.Thread(target=_flusher),
        threading.Thread(target=_dispatcher, args=(1,)),
        threading.Thread(target=_dispatcher, args=(2,)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive()

    assert guard.epoch_id == 1 + iterations
    assert guarded_hal.min_epoch_id == guard.epoch_id
    assert stale_accepted == [], f"Stale commands accepted during TOCTOU race: {stale_accepted}"
    assert rejected_count > 0
    assert guarded_hal.rejected_stale_count > 0

    # Verify explicitly stale command after all flushes is rejected with rejected_stale_epoch.
    stale_cmd = ActionCommand(
        cmd_id="cmd_post_stale",
        epoch_id=guard.epoch_id - 1,
        tier="T1_BLENDABLE",
        name="move_to",
    )
    res_stale = guarded_hal.send_motion(stale_cmd)
    assert res_stale.status == "rejected_stale_epoch"

    # Verify L3 e-stop causes GuardedRobotHAL to abort even current-epoch commands.
    guard.trigger_flush("L3_HARD_ESTOP", "hard_stop_check", state)
    fresh_during_estop = ActionCommand(
        cmd_id="cmd_during_estop",
        epoch_id=guard.epoch_id,
        tier="T1_BLENDABLE",
        name="move_to",
    )
    res_estop = guarded_hal.send_motion(fresh_during_estop)
    assert res_estop.status == "aborted"
    assert "estop" in res_estop.message


def test_timeline_replayer_honest_gap_measurement_on_blends(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "honest_blends.jsonl"
    t0 = 20_000_000_000
    ms = 1_000_000

    with TimelineRecorder(jsonl_path) as rec:
        # cmd_1: [0..500 ms]
        rec.record("execution", "dispatched", 1, {"cmd_id": "cmd_1", "status": "accepted"}, monotonic_ns=t0 + 0 * ms)
        # cmd_2: genuinely overlaps cmd_1 [490..800 ms] -> real overlap yields 0.0 ms!
        rec.record("execution", "dispatched", 1, {"cmd_id": "cmd_2", "status": "blended"}, monotonic_ns=t0 + 490 * ms)
        rec.record("execution", "settled", 1, {"cmd_id": "cmd_1", "status": "blended", "duration_ms": 500.0}, monotonic_ns=t0 + 500 * ms)
        rec.record("execution", "settled", 1, {"cmd_id": "cmd_2", "status": "completed", "duration_ms": 310.0}, monotonic_ns=t0 + 800 * ms)
        # cmd_3: exact zero-gap timestamp handoff [800..1000 ms] -> 0.0 ms!
        rec.record("execution", "blended", 1, {"cmd_id": "cmd_3", "status": "blended"}, monotonic_ns=t0 + 800 * ms)
        rec.record("execution", "settled", 1, {"cmd_id": "cmd_3", "status": "completed", "duration_ms": 200.0}, monotonic_ns=t0 + 1000 * ms)
        # cmd_4: FAKE "blended" tag (both event_type="blended" and status="blended")
        #        after a REAL 50 ms idle gap [1050..1250 ms] -> MUST honestly report 50.0 ms!
        rec.record("execution", "blended", 1, {"cmd_id": "cmd_4", "status": "blended"}, monotonic_ns=t0 + 1050 * ms)
        rec.record("execution", "settled", 1, {"cmd_id": "cmd_4", "status": "completed", "duration_ms": 200.0}, monotonic_ns=t0 + 1250 * ms)

    replayer = TimelineReplayer.from_jsonl(jsonl_path)
    gaps = replayer.compute_idle_gaps_ms()
    assert gaps == [0.0, 0.0, 50.0]


def test_timeline_recorder_bounded_memory_streams_all_events_to_disk(
    tmp_path: Path,
) -> None:
    jsonl_path = tmp_path / "bounded.jsonl"
    mcap_path = tmp_path / "bounded.mcap.json"
    t0 = 30_000_000_000
    ms = 1_000_000

    with TimelineRecorder(
        jsonl_path,
        max_memory_events=20,
        flush_every=10,
        mcap_export_path=mcap_path,
    ) as rec:
        for i in range(75):
            rec.record("perception", "tick", 1, {"seq": i}, monotonic_ns=t0 + i * ms)

        assert rec.event_count == 75
        assert rec.max_memory_events == 20
        in_mem = rec.get_events()
        assert len(in_mem) == 20
        # Bounded deque keeps the 20 most recent events (seq 55..74).
        assert [e.payload["seq"] for e in in_mem] == list(range(55, 75))

    # Full disk JSONL and MCAP envelope contain ALL 75 events without loss!
    jsonl_replayer = TimelineReplayer.from_jsonl(jsonl_path)
    mcap_replayer = TimelineReplayer.from_mcap_json(mcap_path)
    assert len(jsonl_replayer.events) == 75
    assert len(mcap_replayer.events) == 75
    assert [e.payload["seq"] for e in jsonl_replayer.events] == list(range(75))
    assert [e.payload["seq"] for e in mcap_replayer.events] == list(range(75))


