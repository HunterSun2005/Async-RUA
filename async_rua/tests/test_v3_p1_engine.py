"""P1-A protocol, epoch, and wall-clock overlap regression tests."""
from __future__ import annotations

import asyncio
import math
import random
import time
from collections import Counter
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from async_rua.context_manager.kv_prompt_v3 import PROTOCOL, AppendOnlyContextManagerV3
from async_rua.contracts.mocks import MockEventRecorder, MockInferenceClient, MockRobotHAL
from async_rua.contracts.types import ActionCommand, CommandResult, InFlightStatus, SceneObject, TaskSpec, now_ns
from async_rua.contracts.types_v3 import BoundTarget, CommitConditions, PlanSegment, SceneObjectV3
from async_rua.flush_guard.epoch_guard_v3 import (
    EpochFlushGuardV3, PredicateBarrierGate, format_aggregated_flush,
)
from async_rua.perception_daemon import Detection2D, PerceptionDaemon, Sam3Segmenter
from async_rua.perception_daemon.geometry_3d import FusedObservation3D
from async_rua.perception_daemon.object_registry import ObjectRegistry
from async_rua.primitives.library import validate_primitive_args
from async_rua.runner import RunnerConfig
from async_rua.scheduler.action_line_parser import (
    ActionLineParseError, StreamingActionLineAccumulator, parse_action_line, parse_action_lines,
)
from async_rua.scheduler.episode_v3 import StreamingEpisode
from async_rua.scheduler.streaming_engine import BindingError, DeadlineTrigger, LateBinder, StreamingEngineV3


def _object(key="o1", x=.44):
    obj = SceneObject(f"track_{key}", "cup", (x, 0., .045), (0., 0., 0., 1.),
                      (.06, .06, .06), .9, 0, "tracked")
    scene = SceneObjectV3.from_v1(obj, short_id=key)
    scene.rim_z = .075
    return scene


class _StepHAL(MockRobotHAL):
    """Commands take explicit ticks. Model gripper contact independently of HAL acceptance."""

    def __init__(self, duration_ms=900):
        super().__init__()
        self.duration_ms = duration_ms
        self.holding = False
        self.min_epoch_id = 1
        self.results = {}
        self.settled = {}
        self.retracts = []
        self.starts = []
        self.guard = None
        self.obj = [.44, 0., .075]

    def bump_min_epoch(self, epoch):
        self.min_epoch_id = max(epoch, self.min_epoch_id)

    def get_state(self):
        return replace(super().get_state(), is_holding_object=self.holding)

    def send_motion(self, cmd):
        assert not self.guard.estop_latched
        assert cmd.epoch_id == self.guard.epoch_id == self.min_epoch_id
        assert self.in_flight is None, "unauthorized cross-barrier blend"
        assert validate_primitive_args(cmd.name, cmd.args)[0], cmd
        if cmd.name in ("lift", "transport_to", "place_on"):
            assert self.holding, "executed across failed grasp"
        self.dispatched.append(cmd)
        self.starts.append(time.monotonic())
        self.in_flight = InFlightStatus(cmd.cmd_id, self.duration_ms, self.eef_pose[:], .12,
                                        cmd.name, cmd.tier, cmd.epoch_id, started_ns=now_ns())
        self.motion_mode = "moving"
        return CommandResult(cmd.cmd_id, cmd.epoch_id, "accepted")

    def step(self, ms=50, grasp_ok=True):
        f = self.in_flight
        if not f:
            return
        f.remaining_time_ms -= ms
        f.progress = 1 - f.remaining_time_ms / self.duration_ms
        if f.remaining_time_ms > 0:
            return
        cmd = self.dispatched[-1]
        if "target_xyz" in cmd.args:
            self.eef_pose[:3] = list(cmd.args["target_xyz"])
            self.eef_pose[2] += cmd.args.get("z_offset_m", 0.)
        if f.name == "lift":
            self.eef_pose[2] += cmd.args["delta_z"]
        if f.name == "grasp":
            self.holding = grasp_ok and math.dist(self.eef_pose[:3], self.obj) < .01
            self.gripper_width = .025 if self.holding else 0
        if self.holding:
            self.obj[:] = self.eef_pose[:3]
        if f.name in ("place_on", "release"):
            self.gripper_width, self.holding = .08, False
        self.in_flight = None
        self.motion_mode = "idle"
        self.results[f.cmd_id] = CommandResult(f.cmd_id, f.epoch_id, "completed")
        self.settled[f.cmd_id] = time.monotonic()

    def wait_for_cmd(self, cmd_id, timeout_s=10):
        assert timeout_s == 0
        return self.results[cmd_id]

    def compliant_retract(self, distance_m=.05, reason="", *, contact_wrench_6d=None):
        self.retracts.append((distance_m, contact_wrench_6d))
        return super().compliant_retract(distance_m, reason)


def _engine(hal, **kwargs):
    engine = StreamingEngineV3(hal, **kwargs)
    hal.guard = engine.guard
    return engine


def test_action_line_parser_and_streaming_dispatch():
    examples = [
        "keep()", "look(wrist,roi=(1,2,3,4))", 'probe(q="cup")', "wait(100)", "done(ok)",
        "approach(o1.rim, dz=80, yaw=900, servo=1)", "move(o1.rim+(0,-15,70)@obj)",
        "lift(dz=120)", "carry(g7,dz=100)", 'arc(mid(o3,o4),90,axis="z")',
        "grasp(px(wrist,428,316), mode=rim)", "place(xyz(443,-129,60),release=1)",
        "insert(here,depth=25,f=6)", "push_pull(o5.handle,(0,-20,0),f=18)",
        "release(w=80)", 'py("measure(42)")',
    ]
    parsed = list(map(parse_action_line, examples))
    assert [p.name for p in parsed] == [s.split("(")[0] for s in examples]
    assert [p.tier[:2] for p in parsed] == ["T0"]*5 + ["T1"]*5 + ["T2"]*6
    assert [p.ref.kind for p in parsed if p.ref] == [
        "anchor", "offset", "geom", "geom", "pixel", "absolute", "here", "anchor"]
    assert parsed[6].ref.frame == "obj" and parsed[6].ref.offset_mm == (0, -15, 70)
    assert parse_action_line("move(px(wrist,428,316,f=19))").ref.frame_seq == 19
    assert parse_action_line("move(o1.rim+(0,-15,70))").ref.frame == "base"
    assert len(parse_action_lines("replan()\n" + "lift()\n"*6, max_lines=6)) == 7
    for bad in ("", "replan()", "lift()\nreplan()", "replan()\nreplan()\nkeep()", "lift()\n"*4,
                "if x: lift()", "for x in y: keep()", "while True: lift()", "def f(): pass",
                "import os", "x=grasp(o1)", "move((x:=o1))", "move(mid(mid(o1,o2),o3))",
                "grasp(o1.__class__)", "move(g7,epoch_id=2)", "grasp(o1,stop_on_force_n=100)",
                "move(o1,speed_mps=10)", "go faster", "lift();done()", "move(o1) # ok",
                "move(xyz(0,1e999,2))", "move(px(wrist,1,2,f=-1))", "move(xyz(4,",
                "lift(dz=True)", "lift(dz=2**50)", "grasp(**kw)", "lift(dz=1,dz=2)",
                "lift(__import__('os'))", 'py("__import__(\'os\')")', 'py("while True: pass")'):
        with pytest.raises(ActionLineParseError) as error:
            parse_action_lines(bad)
        assert error.value.reason
    with pytest.raises(ActionLineParseError):
        parse_action_lines("keep()\n"*7, max_lines=7)
    stream = StreamingActionLineAccumulator()
    assert stream.feed("appro") == []
    assert stream.feed("ach(o1.rim)\ngra")[0].name == "approach"
    assert stream.feed("sp(o1.rim)\nlift(")[0].name == "grasp"
    with pytest.raises(ActionLineParseError):
        stream.finish()

    hal = _StepHAL()
    engine = _engine(hal, binder=LateBinder([_object()]))
    turn = engine.begin_turn()
    assert not engine.feed(turn, "replan()\napproach(o1")
    first, = engine.feed(turn, ".rim,yaw=900)\ngra")
    assert first.state == "active" and first.epoch_id == 2 and engine.inflight is turn
    assert hal.dispatched[0].args == {"target_xyz": [.44, 0, .075], "z_offset_m": .08,
                                      "yaw_rad": math.pi/2}
    second, = engine.feed(turn, "sp(o1.rim)\nli")
    third, = engine.feed(turn, "ft()", complete=True)
    assert second.state == third.state == "proposed" and third.conditioned_on == second.seg_id
    hal.step(600)
    engine.tick()
    assert second.state == "bound" and len(hal.dispatched) == 1
    hal.step(300)
    assert engine.tick() is second
    hal.step(900)
    assert engine.tick() is third and hal.holding
    assert hal.dispatched[-1].args == {"delta_z": .12}


def test_append_only_kv_v3_prefix_immutability():
    assert "xyz(443,-129,60)" not in PROTOCOL
    assert "Never guess raw xyz() coordinates" in PROTOCOL
    obj = _object()
    ctx = AppendOnlyContextManagerV3("pick cup A", [obj], [b"first"])
    other = AppendOnlyContextManagerV3("stack cube B", [], [b"second"])
    assert ctx.prefix_bytes("S1") == other.prefix_bytes("S1")
    assert b"pick cup A" not in ctx.prefix_bytes("S1")
    assert b"pick cup A" in ctx.prefix_bytes("S2")
    assert ctx.prefix_bytes("S2") != other.prefix_bytes("S2")
    seg = PlanSegment("s1", "p", 1, 0, "lift", "T1_BLENDABLE", state="done")
    evt = EpochFlushGuardV3().trigger_flush("L2_COMPLIANT_ABORT", "contact\nobject", MockRobotHAL().get_state())
    sections = (None, "S1", "S2", "S3", "S4")
    for append in (lambda: ctx.append_turn("H_ms=500", "lift()", "S1", [b"roi"]),
                   lambda: ctx.record_settled(seg),
                   lambda: ctx.append_turn("moving", "keep()"),
                   lambda: ctx.record_flush(evt, ["s2", "s3"], ["o1 +18mm"]),
                   lambda: ctx.append_turn("recover", "look(wrist)", "S2", [b"a", b"b"])):
        before = {k: ctx.prefix_bytes(k) for k in sections}
        fork = ctx.build_speculative_messages("imagined", "S1", [b"fake"])
        assert fork[:-1] == ctx.build_messages()
        fork[1]["content"][1]["image_url"]["url"] = "corrupt"
        assert ctx.prefix_bytes() == before[None]
        append()
        for k in sections:
            assert ctx.prefix_bytes(k).startswith(before[k])
    flush = ctx.get_rcr_lines()[-1]
    assert flush == format_aggregated_flush(evt, ["s2", "s3"], ["o1 +18mm"], 1, 2)
    assert flush.count("!FLUSH") == 1 and len(flush.splitlines()) == 1 and "purged=[s2,s3]" in flush
    assert "o1" not in ctx.state_delta([_object(x=.45)], [], 0)
    new = _object(x=.451)
    preview = ctx.state_delta([new], [seg], 460, "GRASP_HOLDING")
    assert "o1" in preview and "H_ms=460" in preview and "predict_next_on=GRASP_HOLDING" in preview
    assert preview == ctx.state_delta([new], [seg], 460, "GRASP_HOLDING", commit=True)
    assert "o1" not in ctx.state_delta([new], [], 0)
    assert not ctx.fold_at_milestone("no fold")
    ctx.fold_threshold_tokens = ctx.estimated_tokens
    assert not ctx.fold_at_milestone("equal threshold")
    ctx.append_turn("extra", "keep()")
    assert ctx.fold_at_milestone("released")
    assert ctx.prefix_bytes().startswith(before["S1"] + before["S2"])
    assert ctx.get_rcr_lines() == ["Milestone released"]


def test_epoch_guard_v3_l0_replan_and_retry_budget():
    hal = _StepHAL()
    clock = [0]
    guard = hal.guard = EpochFlushGuardV3(hal, clock_ns=lambda: clock[0])
    gate = PredicateBarrierGate(guard)
    events = []
    guard.on_flush(events.append)
    hal.send_motion(ActionCommand("a", 1, "T1_BLENDABLE", "move_to", {"target_xyz": [.4, 0., .2]}))
    active = hal.in_flight
    t2 = PlanSegment("s1", "p", 1, 1, "grasp", "T2_BARRIER")
    assert gate.stage(t2)
    assert not gate.try_pop_ready(hal.get_state(), 1)
    evt = guard.trigger_flush("L0_REPLAN", "moved", hal.get_state())
    assert events == [evt] and evt.aborted_cmd_ids == ["s1"]
    assert hal.in_flight is active and hal.motion_mode == "moving" and not hal.retracts
    assert guard.epoch_id == hal.min_epoch_id == 2 and t2.state == "purged"
    hal.step(900)
    assert gate.stage(replace(t2, epoch_id=2, conditions=CommitConditions(2), state="bound"))
    assert gate.try_pop_ready(hal.get_state(), 2).seg_id == "s1"
    for holding in (True, False):
        child = PlanSegment("lift", "p", 2, 2, "lift", "T1_BLENDABLE",
                            conditions=CommitConditions(2, "s1", "done", True), conditioned_on="s1")
        assert gate.stage(child)
        state = replace(hal.get_state(), is_holding_object=holding)
        assert gate.try_pop_ready(state, 2) is None and gate.pending_count == 1
        result = gate.try_pop_ready(state, 2, parent_outcomes={"s1": "done"})
        assert result is (child if holding else None)
        assert (child.state == "purged") == (not holding)
        assert not gate.pending_count
    failed = replace(child, state="bound")
    assert gate.stage(failed)
    assert not gate.try_pop_ready(state, 2, parent_outcomes={"s1": "failed"})
    assert failed.state == "purged"

    a, b, c = (guard.retries.record("cup", "grasp") for _ in range(3))
    assert a.allowed and a.vision_tier == "S1" and a.count == 1
    assert b.allowed and b.vision_tier == "S2" and b.count == b.budget == 2
    assert not c.allowed and c.reason == "REJECT_RETRY_BUDGET"
    assert guard.retries.record("cup", "place").count == guard.retries.record("plate", "grasp").count == 1
    hal.wrench_6d[2] = 18
    for ms in (0, 99):
        clock[0] = ms * 10**6
        assert not guard.check_safety(hal.get_state())
    clock[0] += 10**6
    assert guard.check_safety(hal.get_state()).level == "L2_COMPLIANT_ABORT"
    assert hal.retracts == [(.025, hal.wrench_6d)]
    hal.wrench_6d[2] = 56
    for ms in (100, 150, 249):
        clock[0] = ms * 10**6
        assert not guard.check_safety(hal.get_state())
    clock[0] += 10**6
    estop = guard.check_safety(hal.get_state())
    assert estop.level == "L3_HARD_ESTOP"
    for level in ("L0_REPLAN", "L1_SOFT_HOLD", "L2_COMPLIANT_ABORT"):
        assert guard.trigger_flush(level, "late", hal.get_state(), force=True) is estop
        assert guard.estop_latched and hal.motion_mode == "estop" and events[-1] is estop


def test_deadline_quantiles_and_late_binding():
    d = DeadlineTrigger()
    d.latencies["S0"].extend(range(681, 702))
    assert d.latency_p90("S0") == 699
    for cat in ("S1", "S2", "recovery"):
        assert d.latency_p90(cat) == 770
    ready = dict(no_inflight=True, epoch_stable=True)
    assert d.should_fire(829, "S0", **ready)
    assert not d.should_fire(830, "S0", **ready)
    assert d.should_fire(1099, "S0", blend_ms=270, **ready)
    assert d.should_fire(5000, "S0", heartbeat_s=2, **ready)
    for event in ("L0_REPLAN", "L1_SOFT_HOLD", "L2_COMPLIANT_ABORT", "queue_empty", "look_ready"):
        assert d.should_fire(5000, "S0", event=event, **ready)
        assert not d.should_fire(1, "S0", event=event, no_inflight=False, epoch_stable=True)
        assert not d.should_fire(1, "S0", event=event, no_inflight=True, epoch_stable=False)
    hal = _StepHAL()
    a, b = _object(), _object("o2", .54)
    a.grasp_yaw = math.pi / 2
    frame = hal.get_rgbd_frames()["agentview"]
    frame.frame_seq = 19
    binder = LateBinder([a, b], geometry={"g7": BoundTarget((.45, .08, .05))},
                        frames={("agentview", 19): frame})
    seg = PlanSegment("s", "p", 1, 0, "move", "T1_BLENDABLE")
    d.durations["move"].extend(range(700, 900, 10))
    assert d.remaining_q10(seg, hal.get_state(), 200_000_000) == 510
    for expression, expected in [
        ("o1.top", (.44, 0, .075)), ("o1.rim+(0,-15,70)@feature", (.455, 0, .145)),
        ("o1.rim+(0,-15,70)@tool", (.44, .015, .005)), ("mid(o1,o2)", (.49, 0, .045)),
        ("g7", (.45, .08, .05)), ("xyz(443,-129,60)", (.443, -.129, .06)),
        ("here", hal.eef_pose[:3]), ("px(agentview,32,32,f=19)", (1/120, -1/120, 0)),
    ]:
        seg.ref = parse_action_line(f"move({expression})").ref
        seg.conditions = CommitConditions(1)
        assert binder.bind(seg, hal.get_state()).xyz_m == pytest.approx(expected)
    engine = _engine(hal, binder=binder)
    a.id_conf = .44
    engine.feed(engine.begin_turn(), "move(o1)", complete=True)
    assert engine.guard.last_flush_event.reason == "ref_ambiguous" and not hal.dispatched
    a.id_conf = .45
    engine.feed(engine.begin_turn(), "move(o1)\ngrasp(o2)", complete=True)
    hal.step(650)
    engine.tick()
    assert engine.queue.items[-1].state == "bound"
    b.pos_xyz = b.anchors["center"] = (.61, 0., .045)
    hal.step(250)
    engine.tick()
    assert engine.guard.last_flush_event.level == "L1_SOFT_HOLD" and len(hal.dispatched) == 1


def _agent_frame_512():
    frame = MockRobotHAL().get_rgbd_frames()["agentview"]
    cal = replace(frame.calibration, width=512, height=512, fx=512., fy=512., cx=255.5, cy=255.5)
    return replace(frame, calibration=cal, frame_seq=19, rgb=np.zeros((512, 512, 3), np.uint8),
                   depth=np.ones((512, 512), np.float32), robot_mask=np.zeros((512, 512), bool))


@pytest.mark.parametrize("cam", ["agentview", "agent"])
def test_pixel_binding_uses_sent_pixel_centers_and_bounds(cam):
    frame = _agent_frame_512()
    key = ("agentview", 19)
    sizes = {key: (384, 384)}
    binder = LateBinder(frames={key: frame}, frame_sizes=sizes)
    ref = parse_action_line(f"move(px({cam},100,200,f=19))").ref
    target = binder._pixel(ref, frame.monotonic_ns)
    assert target.xyz_m == pytest.approx(((134-255.5)/512, (255.5-267)/512, 0.))
    edge = binder._pixel(replace(ref, u=383, v=383), frame.monotonic_ns)
    assert edge.xyz_m == pytest.approx((255.5/512, -255.5/512, 0.))
    for invalid in (replace(ref, u=384), replace(ref, v=384), replace(ref, frame_seq=20)):
        with pytest.raises(BindingError, match="ref_ambiguous"):
            binder._pixel(invalid, frame.monotonic_ns)
    frame.robot_mask[267, 134] = True
    with pytest.raises(BindingError, match="ref_ambiguous"):
        binder._pixel(ref, frame.monotonic_ns)
    sizes[key] = (512, 512)
    native = binder._pixel(ref, frame.monotonic_ns)
    assert native.xyz_m == pytest.approx(((100-255.5)/512, (255.5-200)/512, 0.))
    sizes.clear()
    assert binder._pixel(ref, frame.monotonic_ns) == native


@pytest.fixture
def probe_episode():
    hal = _StepHAL()
    sam = Mock(spec=Sam3Segmenter, default_prompts=[])
    frame = _agent_frame_512()
    daemon = PerceptionDaemon(hal, segmenter=sam)
    daemon.latest_frames = Mock(return_value={"agentview": frame})
    episode = StreamingEpisode(hal, EpochFlushGuardV3(hal), daemon, MockInferenceClient(),
                               MockEventRecorder(), TaskSpec("test", "find bowl", [], {}), RunnerConfig())
    engine = _engine(hal, guard=episode.guard, binder=episode.binder, handlers={"probe": episode._observe})
    return episode, engine, sam, frame


def test_episode_probe_refreshes_scene_and_binder_from_text_and_cached_pixel(probe_episode):
    episode, engine, sam, frame = probe_episode
    cup = np.zeros_like(frame.depth, bool)
    cup[230:270, 100:140] = True
    bowl = np.zeros_like(frame.depth, bool)
    bowl[247:287, 354:394] = True
    frame.depth[cup | bowl] = .94
    sam.segment_prompt.return_value = [Detection2D("cup", cup, .95, (1., 0., 0.))]
    _, seqs = episode._images("S2", initial=True)
    assert seqs == {"agentview": 19} and episode.frame_sizes == {("agentview", 19): (384, 384)}
    engine.feed(engine.begin_turn(), 'probe(q="cup")', complete=True)
    sam.segment_prompt.assert_called_once_with(frame, text="cup")
    assert [(o.short_id, o.label) for o in episode.scene] == [("o1", "cup")]
    engine.feed(engine.begin_turn(), "probe(o1.rim)", complete=True)
    sam.segment_prompt.assert_called_with(frame, text="cup")
    assert sam.segment_prompt.call_count == 2

    # The current camera has advanced, but the click refers to the image sent earlier.
    episode.perception.latest_frames.return_value = {"agentview": replace(frame, frame_seq=20)}
    sam.segment_prompt.return_value = [Detection2D("point", bowl, .93, (0., 0., 1.))]
    engine.feed(engine.begin_turn(), 'probe(px(agent,280,200,f=19),q="bowl")', complete=True)
    sam.segment_prompt.assert_called_with(frame, points=[(374, 267)], labels=[1])
    assert episode.vision == "S2" and episode.binder.registry is episode.scene
    assert {o.short_id: o.label for o in episode.scene} == {"o1": "cup", "o2": "bowl"}
    assert all(o.status == "tracked" for o in episode.scene)
    move = PlanSegment("s", "p", 1, 0, "move", "T1_BLENDABLE", parse_action_line("move(o2.top)").ref)
    target = episode.binder.bind(move, episode.hal.get_state())
    assert episode.ids[target.target_id] == "o2"
    assert target.xyz_m[2] == pytest.approx(.06)

    engine.feed(engine.begin_turn(), "probe(o99)", complete=True)
    assert episode.perception.get_stats()["keyframe_requests"] == 1


def test_episode_probe_pixel_falls_back_to_latest_after_cache_eviction(probe_episode):
    episode, engine, sam, frame = probe_episode
    sam.segment_prompt.return_value = []
    for seq in range(19, 44):
        latest = replace(frame, frame_seq=seq)
        episode.perception.latest_frames.return_value = {"agentview": latest}
        episode._images("S1")
    assert episode.frames.keys() == episode.frame_sizes.keys()
    assert len(episode.frames) == 24 and ("agentview", 19) not in episode.frame_sizes
    assert episode.frame_sizes["agentview", 27] == (256, 256)
    engine.feed(engine.begin_turn(), "probe(px(agent,100,200,f=19))", complete=True)
    sam.segment_prompt.assert_called_once_with(latest, points=[(200, 400)], labels=[1])
    turn = engine.begin_turn(frame_seqs={"agentview": 26})
    engine.feed(turn, "probe(px(agent,100,200))", complete=True)
    assert sam.segment_prompt.call_args.args[0] is episode.frames["agentview", 26]
    engine.feed(engine.begin_turn(), "probe(px(agent,256,200,f=27))", complete=True)
    assert sam.segment_prompt.call_count == 2
    assert episode.perception.get_stats()["keyframe_requests"] == 1


def test_discarded_inference_is_excluded_and_never_committed():
    recorder = MockEventRecorder()
    ctx = AppendOnlyContextManagerV3("pick")
    hal = _StepHAL()
    ts = [0]
    e = _engine(hal, recorder=recorder, context=ctx, clock_ns=lambda: ts[0])
    request = e.begin_turn()
    ts[0] += 700_000_000
    e.feed(request, "grasp(xyz(440,0,75))", complete=True)
    moved = _object()
    fork = e.begin_turn(delta_text="speculative-only", objects=[moved], predict_next_on="GRASP_HOLDING")
    assert fork.messages[:-1] == ctx.build_messages()
    assert "GRASP_HOLDING" in fork.messages[-1]["content"]
    ts[0] += 700_000_000
    child, = e.feed(fork, "lift()", complete=True)
    assert e.metrics.spec_hits == 0
    hal.step(900, grasp_ok=False)
    e.tick()
    assert child.state == "purged" and len(hal.dispatched) == 1
    assert b"speculative-only" not in ctx.prefix_bytes() and b"lift()" not in ctx.prefix_bytes()
    assert "o1" in ctx.state_delta([moved], [], 0)
    assert len(ctx.get_rcr_lines()) == 2 and ctx.get_rcr_lines()[0].endswith("grasp failed")
    assert e.metrics.spec_discarded == 1 and e.metrics.wasted_infer_ms == 700
    assert e.metrics.consumed_infer_wall_s == .7 and e.metrics.overlap == 0
    assert "spec_miss" in {ev.event_type for ev in recorder.get_events()}


def test_registry_commit_revalidation_and_sandbox_barrier():
    registry = ObjectRegistry()
    obj = _object()
    obs = FusedObservation3D("cup", obj.pos_xyz, obj.quat_xyzw, obj.bbox_xyz, .92, (1., 0., 0.), 100)
    registry.update([obs], now_ns())
    track = registry.get_objects()[0]
    binder = LateBinder(registry, aliases={"o1": track.obj_id})
    hal = _StepHAL()
    context = AppendOnlyContextManagerV3("move")
    e = _engine(hal, binder=binder, context=context)
    t = e.begin_turn(objects=[obj])
    e.feed(t, "move(o1.top)\ngrasp(o1.top)", complete=True)
    assert "o1" not in context.state_delta([obj], [], 0)
    assert e.queue.active.binding.target_id == track.obj_id
    hal.step(650)
    e.tick()
    assert e.gate.pending_count == 1
    registry.reset()
    hal.step(250)
    e.tick()
    assert len(hal.dispatched) == 1 and not e.gate.pending_count and not e.queue
    assert e.guard.last_flush_event.reason == "ref_ambiguous"
    e.feed(e.begin_turn(), 'py("measure(42)")', complete=True)
    assert len(hal.dispatched) == 1 and e.guard.last_flush_event.reason == "missing_handler_py"


def test_engine_retry_escalation_and_inflight_abort():
    hal = _StepHAL()
    ctx = AppendOnlyContextManagerV3("pick")
    e = _engine(hal, context=ctx)
    for i in range(1, 4):
        request = e.begin_turn("recovery")
        assert request.vision_tier == ("S2" if i == 3 else "S1")
        e.feed(request, "grasp(xyz(440,0,75))", complete=True)
        e.guard.trigger_flush("L2_COMPLIANT_ABORT", "contact", hal.get_state(), force=True)
        assert f"try={i}/2" in ctx.get_rcr_lines()[-1]
        hal.motion_mode = "idle"
    with pytest.raises(ActionLineParseError, match="REJECT_RETRY_BUDGET"):
        e.feed(e.begin_turn(), "grasp(xyz(440,0,75))", complete=True)
    assert len(hal.dispatched) == 3
    request = e.begin_turn()
    e.feed(request, "move(xyz(450,")
    e.abort_turn(request)
    assert not e.feed(request, "0,50))", complete=True)
    assert not e.queue and len(hal.dispatched) == 3


def test_v3_10000_randomized_scheduler_interleavings():
    rng = random.Random(3107)
    coverage = Counter()
    levels = ["L0_REPLAN", "L1_SOFT_HOLD", "L2_COMPLIANT_ABORT", "L3_HARD_ESTOP"]
    for _ in range(10_000):
        hal = _StepHAL()
        ctx = AppendOnlyContextManagerV3("pick")
        e = _engine(hal, context=ctx)
        initial = e.begin_turn()
        e.feed(initial, "approach(xyz(440,0,75))\ngrasp(xyz(440,0,75))", complete=True)
        future = e.begin_turn(delta_text="prediction")
        grasp_ok = rng.random() > .35
        events = ["finish", "commit", "commit", "tick", "tick", "tick", "tick", "late"]
        if rng.random() < .8:
            events.append(rng.choice(levels))
        rng.shuffle(events)
        latched = False
        for event in events:
            if event in levels:
                e.guard.trigger_flush(event, "fault", hal.get_state(), force=True)
                latched |= event == "L3_HARD_ESTOP"
                coverage[event] += 1
            elif event == "finish":
                stale = future.epoch_id != e.guard.epoch_id
                proposed = e.feed(future, "lift(dz=100)", complete=True)
                if stale:
                    coverage["stale"] += 1
                    assert not proposed
            elif event == "late":
                assert not e.feed(initial, "release()", complete=True)
                if latched:
                    coverage["downgrade_attempt"] += 1
                    e.guard.trigger_flush(rng.choice(levels[:3]), "late", hal.get_state())
            else:
                if event == "tick":
                    hal.step(rng.choice([650, 900]), grasp_ok)
                e.tick()
            if latched:
                assert hal.motion_mode == "estop" and e.guard.last_flush_event.level == "L3_HARD_ESTOP"
            assert len(e.queue) <= 3
        for _ in range(3):
            hal.step(900, grasp_ok)
            e.tick()
        assert not e.queue and not e.gate.pending_count
        # Independent oracle: only actually finished HAL IDs may appear as settlements.
        rows = [r.split() for r in ctx.get_rcr_lines() if not r.startswith("!FLUSH")]
        assert len(rows) == len(hal.settled) and {r[0] for r in rows} == set(hal.settled)
        coverage["failed"] += sum(r[-1] == "failed" for r in rows)
        coverage["lift"] += sum(cmd.name == "lift" for cmd in hal.dispatched)
        assert (b"prediction" in ctx.prefix_bytes("S4")) == any(cmd.name == "lift" for cmd in hal.dispatched)
    assert all(coverage[k] > 100 for k in [*levels, "failed", "lift", "stale", "downgrade_attempt"])


def test_v3_streaming_engine_wallclock_overlap_700ms():
    async def episode():
        objects = [_object(), _object("o2", .56)]
        hal = _StepHAL()
        recorder = MockEventRecorder()
        ctx = AppendOnlyContextManagerV3("put cup on pad", objects)
        engine = _engine(hal, context=ctx, recorder=recorder, binder=LateBinder(objects))
        replies = ["approach(o1.rim)", "grasp(o1.rim)", "lift()", "carry(o2.top)", "place(o2.top)"]
        intervals = []

        async def infer(line):
            start = time.monotonic()
            request = engine.begin_turn(objects=objects)
            await asyncio.sleep(.55)
            engine.feed(request, line + "\n")
            await asyncio.sleep(.15)
            engine.feed(request, "", complete=True)
            intervals.append((start, time.monotonic()))

        jobs = []
        start = time.monotonic()
        tick = 0
        while len(hal.settled) < len(replies):
            assert time.monotonic() - start < 9
            hal.step()
            engine.tick()
            if len(jobs) < len(replies) and engine.should_lookahead():
                jobs.append(asyncio.create_task(infer(replies[len(jobs)])))
            tick += 1
            await asyncio.sleep(max(0., start + tick / 20 - time.monotonic()))
        await asyncio.gather(*jobs)
        assert hal.obj == pytest.approx([.56, 0., .085]) and not hal.holding
        assert [cmd.name for cmd in hal.dispatched] == [
            "approach_object", "grasp", "lift", "transport_to", "place_on"]
        assert all(cmd.epoch_id == 1 for cmd in hal.dispatched)
        metrics = engine.metrics
        assert metrics.ttfa_s <= 1.3 and metrics.spec_hit_rate >= .75
        assert metrics.spec_hits == 4 and metrics.spec_discarded == 0
        assert metrics.consumed_infer_wall_s >= 3.5
        # Verify actual intersection of HAL and inference wall intervals independently.
        active = list(zip(hal.starts, hal.settled.values()))
        covered = sum(max(0., min(b, y)-max(a, x)) for a, b in intervals for x, y in active)
        measured = covered / sum(b-a for a, b in intervals)
        print(f"overlap={metrics.overlap:.3%} measured={measured:.3%} "
              f"spec_hit_rate={metrics.spec_hit_rate:.0%} TTFA={metrics.ttfa_s:.3f}s")
        assert min(metrics.overlap, measured) >= .65
        assert {"seg_lifecycle", "spec_hit", "bind_target"} <= {ev.event_type for ev in recorder.get_events()}
        assert len(ctx.get_rcr_lines()) == 5

    asyncio.run(episode())


def test_tier1_blending_and_ref_ambiguous_recovery():
    class _BlendHAL(_StepHAL):
        def __init__(self, mode="immediate"):
            super().__init__(duration_ms=400)
            self.mode = mode
            self.queued = None

        def send_motion(self, cmd):
            assert not self.guard.estop_latched
            assert cmd.epoch_id == self.guard.epoch_id == self.min_epoch_id
            if self.in_flight is not None:
                assert self.in_flight.tier == "T1_BLENDABLE" and cmd.tier == "T1_BLENDABLE"
                prev_id = self.in_flight.cmd_id
                if self.mode == "immediate":
                    self.dispatched.append(cmd)
                    self.starts.append(time.monotonic())
                    self.results[prev_id] = CommandResult(prev_id, self.in_flight.epoch_id, "completed")
                    self.settled[prev_id] = time.monotonic()
                    self.in_flight = InFlightStatus(cmd.cmd_id, self.duration_ms, self.eef_pose[:], .12,
                                                    cmd.name, cmd.tier, cmd.epoch_id, started_ns=now_ns())
                    return CommandResult(cmd.cmd_id, cmd.epoch_id, "blended", message=f"blended_from:{prev_id}")
                self.queued = cmd
                return CommandResult(cmd.cmd_id, cmd.epoch_id, "blended", message="queued_for_corner_blend")
            return super().send_motion(cmd)

        def step(self, ms=50, grasp_ok=True):
            super().step(ms=ms, grasp_ok=grasp_ok)
            if self.in_flight is None and self.queued is not None:
                cmd = self.queued
                self.queued = None
                self.dispatched.append(cmd)
                self.starts.append(time.monotonic())
                self.in_flight = InFlightStatus(cmd.cmd_id, self.duration_ms, self.eef_pose[:], .12,
                                                cmd.name, cmd.tier, cmd.epoch_id, started_ns=now_ns())
                self.motion_mode = "moving"

    # 1. ref_ambiguous upgrades recovery tier to S2 and records available IDs in !FLUSH.
    obj = _object("o1", .44)
    ctx = AppendOnlyContextManagerV3("pick", [obj])
    hal_ref = _StepHAL()
    eng_ref = _engine(hal_ref, context=ctx, binder=LateBinder([obj]))
    eng_ref.feed(eng_ref.begin_turn(), "approach(o9.top)", complete=True)
    assert eng_ref.guard.last_flush_event.reason == "ref_ambiguous"
    assert eng_ref.recovery_tier == "S2"
    assert "obj=o1:cup" in ctx.get_rcr_lines()[-1]

    # 2. Tier 1 -> Tier 1 blending works in both immediate and queued HAL handoff modes.
    for mode in ("immediate", "queued"):
        hal = _BlendHAL(mode=mode)
        hal.holding = True
        eng = _engine(hal, binder=LateBinder([obj]), enable_blending=True, blend_window_ms=260.0)
        turn = eng.begin_turn()
        eng.feed(turn, "lift(dz=80)\ncarry(o1.top,dz=100)", complete=True)
        assert len(hal.dispatched) == 1 and hal.dispatched[0].name == "lift"
        assert hal.dispatched[0].blend_radius_m == pytest.approx(0.025)
        hal.step(200)  # remaining_time_ms=200 <= 260 -> triggers corner blend
        eng.tick()
        if mode == "queued":
            assert eng.metrics.blended_commands == 0
            hal.step(200)  # lift finishes -> HAL launches queued carry
            eng.tick()
        assert eng.metrics.blended_commands == 1
        assert eng.queue.active is not None and eng.queue.active.name == "carry"
        assert eng.metrics.idle_gaps_ms[-1] == 0.0
        hal.step(400)
        eng.tick()
        assert not eng.queue and len(hal.dispatched) == 2

    # 3. Approach postcondition tolerance accepts 15 mm OSC settling without spurious failure.
    hal_tol = _StepHAL()
    eng_tol = _engine(hal_tol, binder=LateBinder([obj]))
    eng_tol.feed(eng_tol.begin_turn(), "approach(o1.top,dz=80)", complete=True)
    hal_tol.step(900)
    hal_tol.eef_pose[0] += 0.015  # 15 mm offset (within 22 mm tolerance)
    eng_tol.tick()
    assert eng_tol.guard.flush_count == 0
