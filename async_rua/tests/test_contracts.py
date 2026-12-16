"""Phase 0 contract validation tests for frozen types, protocols, and mocks."""

from __future__ import annotations

import asyncio

import pytest

from async_rua.contracts import (
    ActionCommand,
    CommandResult,
    ContextManager,
    EventRecorder,
    FlushController,
    FlushEvent,
    InFlightStatus,
    InferenceClient,
    PerceptionSource,
    RecordEvent,
    RobotHAL,
    SceneObject,
    WorldSnapshot,
    make_id,
    now_ns,
)
from async_rua.contracts.mocks import (
    MockContextManager,
    MockEventRecorder,
    MockFlushController,
    MockInferenceClient,
    MockPerceptionSource,
    MockRobotHAL,
)


def test_protocol_conformance_of_mocks() -> None:
    assert isinstance(MockRobotHAL(), RobotHAL)
    assert isinstance(MockPerceptionSource(), PerceptionSource)
    assert isinstance(MockFlushController(), FlushController)
    assert isinstance(MockContextManager(), ContextManager)
    assert isinstance(MockInferenceClient(), InferenceClient)
    assert isinstance(MockEventRecorder(), EventRecorder)


def test_contract_serialization_roundtrips() -> None:
    ts = now_ns()
    obj = SceneObject(
        obj_id="track_red_cube_01",
        label="red_cube",
        pos_xyz=(0.42, -0.10, 0.03),
        quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        bbox_xyz=(0.05, 0.05, 0.05),
        conf=0.96,
        age_ms=12,
        status="tracked",
        last_seen_ns=ts,
        color_rgb=(0.9, 0.1, 0.1),
    )
    assert SceneObject.from_dict(obj.to_dict()).obj_id == obj.obj_id
    assert SceneObject.from_dict(obj.to_dict()).status == "tracked"

    inflight = InFlightStatus(
        cmd_id="cmd_1",
        remaining_time_ms=180.5,
        planned_end_pose=[0.42, -0.10, 0.15, 1.0, 0.0, 0.0, 0.0],
        eef_speed_mps=0.05,
        name="move_to",
        tier="T1_BLENDABLE",
        epoch_id=2,
        progress=0.75,
        started_ns=ts,
    )
    assert InFlightStatus.from_dict(inflight.to_dict()).cmd_id == "cmd_1"

    cmd = ActionCommand(
        cmd_id=make_id("cmd"),
        epoch_id=2,
        tier="T1_BLENDABLE",
        name="move_to",
        args={"target_xyz": [0.42, -0.10, 0.15]},
        blend_radius_m=0.02,
        stop_on_force_n=8.0,
    )
    assert ActionCommand.from_dict(cmd.to_dict()).name == "move_to"

    flush = FlushEvent(
        old_epoch=2,
        new_epoch=3,
        level="L2_COMPLIANT_ABORT",
        reason="force_spike_10n",
        actual_eef_pose=[0.40, -0.09, 0.16, 1.0, 0.0, 0.0, 0.0],
        contact_wrench_6d=[0.0, 0.0, 10.5, 0.0, 0.0, 0.0],
        aborted_cmd_ids=[cmd.cmd_id],
        monotonic_ns=ts,
    )
    restored_flush = FlushEvent.from_dict(flush.to_dict())
    assert restored_flush.new_epoch == 3
    assert restored_flush.level == "L2_COMPLIANT_ABORT"

    rec = RecordEvent(
        monotonic_ns=ts,
        stream="flush",
        event_type="flush_triggered",
        epoch_id=3,
        payload=flush.to_dict(),
    )
    assert RecordEvent.from_dict(rec.to_dict()).stream == "flush"


def test_mock_end_to_end_smoke() -> None:
    hal = MockRobotHAL()
    perc = MockPerceptionSource()
    guard = MockFlushController(initial_epoch=1)
    ctx = MockContextManager()
    client = MockInferenceClient(latency_ms=10.0)
    recorder = MockEventRecorder()

    hal.start()
    perc.start()
    ctx.reset("Pick red cube", "move_to, grasp, release, keep_going")
    h1 = ctx.get_static_prefix_hash()

    snap = perc.get_snapshot(epoch_id=guard.epoch_id)
    assert isinstance(snap, WorldSnapshot)
    assert snap.max_skew_ms <= 30.0
    msgs = ctx.build_messages(snap)
    resp = asyncio.run(client.generate(msgs, epoch_id=guard.epoch_id, request_id="req_1"))
    assert not resp.aborted
    assert len(resp.commands) == 1
    cmd = resp.commands[0]
    ok, _ = guard.validate_command(cmd, hal.get_state())
    assert ok
    res = hal.send_motion(cmd)
    assert isinstance(res, CommandResult)
    recorder.record("execution", "dispatched", guard.epoch_id, res.to_dict())
    assert len(recorder.get_events()) == 1
    assert ctx.get_static_prefix_hash() == h1
