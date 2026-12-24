"""Phase A scheduler guards at the binding, HAL and policy boundaries."""
from __future__ import annotations

import asyncio
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from async_rua.context_manager.kv_prompt_v3 import AppendOnlyContextManagerV3
from async_rua.contracts import CommandResult, InFlightStatus, TaskSpec
from async_rua.contracts.mocks import MockEventRecorder, MockPerceptionSource, MockRobotHAL
from async_rua.contracts.types_v3 import PlanSegment, RefSpec, SceneObjectV3
from async_rua.flush_guard.epoch_guard_v3 import EpochFlushGuardV3
from async_rua.runner import RunnerConfig
from async_rua.scheduler.episode_v3 import StreamingEpisode
from async_rua.scheduler.streaming_engine import DeadlineTrigger, LateBinder, StreamingEngineV3
from async_rua.scheduler.vllm_client import RawInferenceReply


def _object(**updates):
    obj = SceneObjectV3(obj_id="track-1", short_id="o1", label="bowl", pos_xyz=(.44, 0., .04),
                        quat_xyzw=(0., 0., 0., 1.), bbox_xyz=(.12, .12, .08),
                        top_z=.08, conf=.9, age_ms=0)
    return replace(obj, **updates)


class _HAL(MockRobotHAL):
    """Keep commands in flight until the test supplies the settled gripper state."""

    def __init__(self, holding=False):
        super().__init__()
        self.holding = holding

    def get_state(self):
        return replace(super().get_state(), is_holding_object=self.holding)

    def send_motion(self, cmd):
        result = super().send_motion(cmd)
        if result.status == "accepted":
            self.in_flight = InFlightStatus(cmd.cmd_id, 200., self.eef_pose[:], .1, cmd.name,
                                            cmd.tier, cmd.epoch_id)
        return result

    def settle(self, holding):
        self.in_flight = None
        self.holding = holding
        self.gripper_width = .025 if holding else .08


def _send(engine, text):
    return engine.feed(engine.begin_turn(), text, complete=True)


@pytest.mark.parametrize("initial_only", [True, False])
def test_pre_grasp_center_survives_55mm_occlusion(initial_only):
    hal, recorder = _HAL(), MockEventRecorder()
    obj = _object()
    binder = LateBinder([obj])
    engine = StreamingEngineV3(hal, binder=binder, recorder=recorder)
    if not initial_only:
        # A later unobstructed approach should supersede the S2 bootstrap position.
        obj.pos_xyz = (.46, 0., .04)
        _send(engine, "approach(o1.top)")
        hal.eef_pose[2] = .16
        hal.settle(False)
        engine.tick()
    x = obj.pos_xyz[0]
    hal.eef_pose[:3] = [x, 0., .10]
    _send(engine, "grasp(o1)")
    binder.registry = [replace(obj, pos_xyz=(x + .055, 0., .04), bbox_xyz=(.05, .05, .02))]
    hal.eef_pose[:3] = [x - .006, .002, .04]
    hal.settle(True)
    engine.tick()
    assert binder.held_track_id == obj.obj_id
    assert binder.held_height_m == .08
    assert binder.held_delta_xy == pytest.approx((.006, -.002))
    event, = [ev.payload for ev in recorder.get_events() if ev.event_type == "held_geometry"]
    assert event["pre_contact_center_xy"] == (x, 0.)
    assert event["settled_tcp_xyz"] == hal.eef_pose[:3]
    assert event["held_delta_xy"] == binder.held_delta_xy
    assert engine.guard.l2_force_limit_for(None, hal.get_state()) == 28.
    _send(engine, "place(xyz(500,50,100),release=1)")
    assert hal.dispatched[-1].args["target_xyz"] == pytest.approx([.494, .052, .1])
    hal.settle(False)
    engine.tick()
    assert binder.held_delta_xy is binder.held_track_id is binder.held_height_m is None


@pytest.mark.parametrize("release", [True, False])
def test_held_geometry_is_bounded_and_cleared_on_release_or_drop(release):
    hal = _HAL()
    binder = LateBinder([_object(bbox_xyz=(.04, .03, .01))])
    engine = StreamingEngineV3(hal, binder=binder)
    _send(engine, "grasp(o1)")
    hal.eef_pose[:2] = [.38, -.08]
    hal.settle(True)
    engine.tick()
    assert binder.held_delta_xy == pytest.approx((.021, .028))
    assert binder.held_height_m == .02
    if release:
        _send(engine, "release()")
    hal.settle(False)
    engine.tick()
    assert binder.held_delta_xy is binder.held_track_id is binder.held_height_m is None


@pytest.mark.parametrize("top_z", [.08, None])
@pytest.mark.parametrize("blended", [False, True])
def test_container_move_clamped_and_soft_without_release(top_z, blended):
    hal, recorder = _HAL(holding=True), MockEventRecorder()
    binder = LateBinder([_object(label="Blue Basket", top_z=top_z)])
    binder.held_height_m = .10
    engine = StreamingEngineV3(hal, binder=binder, recorder=recorder, enable_blending=blended)
    _send(engine, ("lift()\n" if blended else "") + "move(o1.center)")
    cmd = hal.dispatched[-1]
    assert cmd.name == "move_to" and cmd.args["target_xyz"] == pytest.approx([.44, 0., .115])
    assert cmd.args["stop_on_contact"] is True and cmd.args["stop_on_force_n"] == 10.
    event = [ev.payload for ev in recorder.get_events() if ev.event_type == "dispatched"][-1]
    assert event["container_z_clamped"] is True
    assert (event["orig_z_mm"], event["clamped_z_mm"]) == pytest.approx((40, 115))
    hal.settle(True)
    engine.tick()
    assert not engine.queue and all(c.name != "release" for c in hal.dispatched)


@pytest.mark.parametrize("line,holding,enabled,z", [
    ("insert(o1.center,depth=10)", True, True, .03),
    ("move(o1.center)", False, True, .04),
    ("move(o1.center)", True, False, .04),
    ("move(o1.top)", True, True, .08),
    ("move(o1.center,off=(0,0,90))", True, True, .13),
])
def test_container_guard_exclusions(line, holding, enabled, z):
    hal = _HAL(holding)
    engine = StreamingEngineV3(hal, binder=LateBinder([_object(label="basket")]),
                               enable_container_clearance_guard=enabled)
    _send(engine, line)
    cmd, = hal.dispatched
    assert cmd.args["target_xyz"][2] == pytest.approx(z)
    assert "stop_on_contact" not in cmd.args
    if line.startswith("insert"):
        assert cmd.name == "compliant_insert"


@pytest.mark.parametrize("name", ["approach", "grasp"])
def test_yaw_uses_only_eligible_obb_and_respects_policy(name):
    obj = _object(label="flat box", bbox_xyz=(.12, .10, .04), obb_size_xy=(.12, .035),
                  obb_yaw_rad=.8, grasp_yaw=-.7, grasp_yaw_conf=1.)
    state = _HAL().get_state()

    def bind(item, **args):
        seg = PlanSegment("s", "p", 1, 0, name, "T2_BARRIER", RefSpec("anchor", "o1"), args)
        return LateBinder([item]).bind(seg, state)

    assert bind(obj).yaw_rad == .8
    assert bind(obj, yaw=0).yaw_rad == 0.
    assert bind(obj, q=(0., 0., 0., 1.)).yaw_rad is None
    for change in (dict(obb_size_xy=None), dict(obb_yaw_rad=None), dict(obb_size_xy=(.05, .05)),
                   dict(obb_size_xy=(.12, .07)), dict(bbox_xyz=(.12, .10, .08)),
                   dict(obb_yaw_rad=.05, bbox_xyz=(.12, .04, .04))):
        assert bind(replace(obj, **change)).yaw_rad is None
    assert bind(replace(obj, obb_yaw_rad=.25)).yaw_rad == .25


@pytest.mark.parametrize("block", ["holding", "parent"])
def test_blend_checks_readiness_before_rebinding(monkeypatch, block):
    hal = _HAL()
    engine = StreamingEngineV3(hal, binder=LateBinder([_object()]))
    active, nxt = _send(engine, "lift()\nmove(o1)")
    assert nxt.state == "bound"
    engine._enable_blending = True
    if block == "holding":
        nxt.requirements.require_holding = True
    else:
        nxt.requirements.parent_seg_id = "pending"
    bind = Mock(side_effect=AssertionError("unready segment was rebound"))
    monkeypatch.setattr(engine, "_bind", bind)
    engine._try_blend_next(active, hal.in_flight, hal.get_state())
    bind.assert_not_called()


@pytest.mark.parametrize("late", [True, False])
def test_bare_speculative_release_rejected_even_if_decoding_finishes_late(late):
    hal = _HAL()
    engine = StreamingEngineV3(hal, binder=LateBinder([_object()]))
    _send(engine, "grasp(o1)")
    turn = engine.begin_turn()
    if not late:
        engine.feed(turn, "release()", complete=True)
    hal.settle(True)
    engine.tick()
    if late:
        engine.feed(turn, "release()", complete=True)
    event = engine.guard.last_flush_event
    assert (event.level, event.reason) == ("L0_REPLAN", "speculative_release_after_grasp")
    assert [cmd.name for cmd in hal.dispatched] == ["grasp"]
    assert not engine.queue and engine.metrics.spec_discarded == 1


def test_speculative_move_then_release_is_permitted():
    hal = _HAL()
    engine = StreamingEngineV3(hal, binder=LateBinder([_object()]))
    _send(engine, "grasp(o1)")
    _send(engine, "move(o1.top)\nrelease()")
    for _ in range(2):
        hal.settle(True)
        engine.tick()
    assert [cmd.name for cmd in hal.dispatched] == ["grasp", "move_to", "release"]


def test_l2_budget_survives_unrelated_settlements_and_renumbered_track():
    hal = _HAL()
    binder = LateBinder([_object()])
    guard = EpochFlushGuardV3(hal, l2_debounce_ms=0, retry_budget=1)
    engine = StreamingEngineV3(hal, guard=guard, binder=binder, handlers={
        "look": lambda seg, cmd: CommandResult(cmd.cmd_id, cmd.epoch_id, "completed")})
    for sid in ["o1", "o2"]:
        binder.registry = [_object(short_id=sid)]
        _send(engine, f"grasp({sid})")
        assert engine.queue.active.name == "grasp"
        guard.trigger_flush("L2_COMPLIANT_ABORT", "contact", hal.get_state(), force=True)
        hal.motion_mode = "idle"
        _send(engine, 'look("wrist")\nkeep()\nlift()')
        hal.settle(False)
        engine.tick()
        _send(engine, f"approach({sid}.top)")
        hal.eef_pose[2] += .08
        hal.settle(False)
        engine.tick()
        assert guard.last_flush_event.reason == "contact"
    _send(engine, "grasp(o2)")
    assert guard.last_flush_event.reason == "retry_budget_exceeded"
    assert len([c for c in hal.dispatched if c.name == "grasp"]) == 2
    binder.registry = [_object(obj_id="track-2", short_id="o2")]
    _send(engine, "grasp(o2)")
    hal.settle(True)
    engine.tick()
    assert not guard.retries.exhausted(("track-1", "grasp"))


def test_post_grasp_grace_is_idle_only_and_never_masks_estop():
    ts = 0
    hal = _HAL(holding=True)
    state = replace(hal.get_state(), wrench_6d=[22., 0., 0., 0., 0., 0.])
    guard = EpochFlushGuardV3(hal, clock_ns=lambda: ts, l2_sustain_ms=0)
    guard.notify_grasp_settled()
    ts = 349_999_999
    assert guard.check_safety(state) is None
    flight = InFlightStatus("s", 10, hal.eef_pose, .1, "compliant_insert")
    assert guard.l2_force_limit_for(None, replace(state, in_flight_cmd=flight)) == 6.
    ts += 1
    assert guard.check_safety(state).level == "L2_COMPLIANT_ABORT"
    guard = EpochFlushGuardV3(hal, clock_ns=lambda: ts, l3_sustain_ms=0, l3_consecutive_breaches=1)
    guard.notify_grasp_settled()
    state.wrench_6d[0] = 56.
    assert guard.check_safety(state).level == "L3_HARD_ESTOP"


def test_verified_progress_clears_only_the_matching_subgoal():
    hal = _HAL()
    engine = StreamingEngineV3(hal, binder=LateBinder([_object()]))
    retries = engine.guard.retries
    retries.record("track-1", "grasp")
    retries.record("track-1", "place")
    _send(engine, "grasp(o1)")
    hal.settle(True)
    engine.tick()
    assert retries.record("track-1", "grasp").count == 1
    assert retries.record("track-1", "place").count == 2


def test_deadline_cold_priors_and_scalar_fallback():
    trigger = StreamingEngineV3(_HAL()).deadline
    assert [trigger.latency_p90(k) for k in ("S0", "S1", "S2", "recovery")] == [950, 1250, 1450, 1500]
    trigger.latencies["S1"].append(620)
    assert trigger.latency_p90("S1") == 620
    trigger = DeadlineTrigger(initial_ms=700, initial_by_category_ms={"S1": 800})
    assert trigger.latency_p90("S0") == 700 and trigger.latency_p90("S1") == 800


def test_static_rows_refresh_status_and_bindability_only_on_commit():
    obj = _object(id_conf=.31)
    context = AppendOnlyContextManagerV3("pick", [obj], min_id_conf=.30)
    assert "o1" not in context.state_delta([obj], [], 0)
    for updated in (replace(obj, status="held"), replace(obj, status="held", id_conf=.29),
                    replace(obj, status="held", id_conf=.30), obj):
        preview, rows = context.prepare_delta([updated], [], 0)
        assert "o1 bowl" in preview and updated.status in preview
        assert context.state_delta([updated], [], 0) == preview
        context.append_turn(preview, "keep()", positions=rows)
        assert "o1" not in context.state_delta([updated], [], 0)
    assert "o1" not in context.state_delta([replace(obj, id_conf=.75)], [], 0)


def _episode(hal, responses, *, task="pick the red cube", after_line=None):
    perception = MockPerceptionSource()
    perception.latest_perception_ns = 1
    frame = hal.get_rgbd_frames()["agentview"]
    perception.latest_frames = lambda: {"agentview": frame, "wrist": replace(frame, cam_name="wrist")}
    perception.wait_until_seeded = AsyncMock(return_value=True)
    perception.request_keyframe = Mock()
    perception.wait_for_keyframe = AsyncMock(return_value=True)
    recorder = MockEventRecorder()
    guard = EpochFlushGuardV3(hal, recorder)
    lines = iter(responses)

    async def stream(messages, *, request_id, epoch_id, on_text_chunk):
        line = next(lines)
        on_text_chunk(line + "\n")
        if after_line:
            after_line(line)
        return RawInferenceReply(request_id, epoch_id, content=line, raw_text=line, prompt_tokens=10)

    client = SimpleNamespace(stream_action_lines=stream, abort_request=AsyncMock())
    cfg = RunnerConfig(engine_version="v3", include_images_in_prompt=True, enable_lookahead=True,
                       max_steps=len(responses), timeout_s=2)
    return StreamingEpisode(hal, guard, perception, client, recorder, TaskSpec("test", task, [], {}), cfg)


def _requests(episode):
    return [event.payload for event in episode.recorder.get_events() if event.event_type == "started"]


def test_turn_one_wrist_only_and_episode_local_held_then_released_row():
    hal = _HAL()

    def settle(line):
        hal.settle(line == "grasp(o1)")

    episode = _episode(hal, ["grasp(o1)", "release()", "keep()"], after_line=settle)
    assert episode.vision == "S1"
    asyncio.run(episode.run("sync"))
    first, held, released = _requests(episode)
    assert first["vision_tier"] == "S1" and first["n_images"] == 1
    messages = episode.engine.context.build_messages()
    assert messages[1]["content"][0]["text"].startswith("Task ")
    assert messages[2]["content"][0]["text"].startswith("S1 ")
    assert len(messages[2]["content"]) == 2
    assert messages[2]["content"][1] != messages[1]["content"][1]  # 256px wrist vs 384px task card
    assert "holding=1" in held["delta_text"] and " held id=" in held["delta_text"]
    assert "holding=0" in released["delta_text"] and " tracked id=" in released["delta_text"]
    assert episode.scene[0].status == episode.binder.registry[0].status == "tracked"


def test_ref_ambiguous_waits_for_requested_keyframe_before_s2():
    episode = _episode(_HAL(), ["move(o99)", "keep()"])
    wait = episode.perception.wait_for_keyframe = Mock(return_value=True)
    with closing(asyncio.new_event_loop()) as loop:
        loop.run_until_complete(episode.run("sync"))
    episode.perception.request_keyframe.assert_called_once()
    wait.assert_called_once_with(timeout_s=1.2)
    recovery = _requests(episode)[1]
    assert recovery["vision_tier"] == "S2"
    assert "valid_ids=[o1:red_cube]" in recovery["delta_text"]


def test_recovery_without_keyframe_api_has_bounded_fallback(monkeypatch):
    episode = _episode(_HAL(), [])
    del episode.perception.wait_for_keyframe
    episode.scene_ns = episode.perception.latest_perception_ns
    clock = iter([0, 0, 350_000_000])
    monkeypatch.setattr("async_rua.scheduler.episode_v3.now_ns", lambda: next(clock))
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    asyncio.run(episode._wait_for_recovery())
    sleep.assert_awaited_once()


@pytest.mark.parametrize("barrier", ["place(o1.top)", "release()"])
def test_speculative_done_requires_exactly_one_post_barrier_s2(barrier):
    hal = _HAL(holding=True)

    def settle(line):
        if line == "done()":
            hal.settle(False)

    episode = _episode(hal, [barrier, "done()", "done()"], after_line=settle)
    asyncio.run(episode.run("async_m2"))
    first, prediction, verification = _requests(episode)
    assert not first["speculative"] and prediction["speculative"]
    assert "holding=1" in prediction["delta_text"]
    assert not verification["speculative"] and verification["vision_tier"] == "S2"
    assert "holding=0" in verification["delta_text"]
    assert verification["n_images"] == 2 and episode._done_requested_ns is not None
    episode.perception.wait_for_keyframe.assert_awaited_once_with(timeout_s=1.2)
    event, = episode.guard.get_flush_history()
    assert (event.level, event.reason) == ("L0_REPLAN", "speculative_done_after_barrier")


def test_press_hold_insert_can_finish_without_release_or_verification():
    hal = _HAL(holding=True)

    def settle(line):
        if line == "done()":
            hal.settle(True)

    episode = _episode(hal, ["insert(o1.top,depth=10)", "done()"],
                       task="Insert and keep holding under pressure", after_line=settle)
    asyncio.run(episode.run("async_m2"))
    assert _requests(episode)[1]["speculative"]
    assert not episode.guard.flush_count and episode._done_requested_ns is not None
    assert hal.holding
