"""Batch 1A telemetry, timeline and LIBERO fault-injection regressions."""
from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from async_rua.contracts import CommandResult, InFlightStatus, TaskSpec
from async_rua.contracts.mocks import MockPerceptionSource, MockRobotHAL
from async_rua.flush_guard.epoch_guard_v3 import EpochFlushGuardV3
from async_rua.recorder import ALL_STREAMS, TimelineRecorder, TimelineReplayer
from async_rua.runner import AsyncRUARunner, RunnerConfig
from async_rua.scheduler import episode_v3
from async_rua.scheduler.streaming_engine import OverlapMetrics, StreamingEngineV3
from async_rua.scheduler.vllm_client import PreemptableVLLMClient, RawInferenceReply
from async_rua.sim_wallclock import LiberoRuaHarnessAdapter, libero_adapter
from async_rua.tests.test_libero_adapter_v12 import FakeLiberoSim


MOVE = "move(xyz(440,0,150))\n"
SECOND = 1_000_000_000


def test_overlap_excludes_aborts_and_merges_intervals():
    ts = 0
    engine = StreamingEngineV3(MockRobotHAL(), clock_ns=lambda: ts)
    for _ in range(12):
        turn = engine.begin_turn()
        ts += SECOND
        engine.abort_turn(turn)
    turn = engine.begin_turn()
    ts += SECOND // 2
    engine.feed(turn, MOVE)
    ts += SECOND // 2
    engine.feed(turn, "", complete=True)
    engine.tick()
    m = engine.metrics
    assert len(m.infer_spans) == 13
    assert m.overlap_legacy < 0
    assert m.overlap == m.overlap_v2 == .5
    assert m.overlapped_infer_s == .5
    assert m.consumed_infer_span_s == 1
    assert m.total_infer_span_s == 13
    assert m.total_infer_overlap == pytest.approx(.5 / 13)
    m.exec_spans.extend([(0, 13 * SECOND), (0, 11 * SECOND)])
    m.infer_spans.extend([(12 * SECOND, 13 * SECOND, True), (0, 0, True)])
    assert m.total_infer_overlap == m.overlap_v2 == 1.0
    assert m.consumed_infer_span_s == 1
    assert OverlapMetrics(consumed_infer_wall_s=1, idle_gap_s=2).overlap == 0
    assert OverlapMetrics(consumed_infer_wall_s=1, idle_gap_s=.25).overlap == .75


def test_speculative_dispatch_preserves_decode_end():
    ts = 0
    hal = MockRobotHAL()
    engine = StreamingEngineV3(hal, clock_ns=lambda: ts)
    first, = engine.feed(engine.begin_turn(), MOVE, complete=True)
    hal.in_flight = InFlightStatus(first.seg_id, 700, hal.eef_pose, .1, epoch_id=1)
    prediction = engine.begin_turn()
    ts = SECOND
    engine.feed(prediction, MOVE, complete=True)
    assert engine.metrics.infer_spans[-1] == (0, SECOND, False)
    ts += SECOND
    hal.in_flight = None
    engine.tick()
    assert engine.metrics.infer_spans[-1] == (0, SECOND, True)
    assert engine.metrics.overlap_v2 == 1.0


def test_mark_loop_ready_resets_clock_and_skips_t0():
    ts = 0
    engine = StreamingEngineV3(MockRobotHAL(), clock_ns=lambda: ts)
    ts = SECOND
    engine.mark_loop_ready()
    ts += SECOND // 4
    engine.feed(engine.begin_turn(), "keep()", complete=True)
    assert engine.metrics.ttfa_s is None
    ts += SECOND // 4
    engine.feed(engine.begin_turn(), MOVE, complete=True)
    assert engine.metrics.ttfa_s == .5


def _episode(usage=((1800, 0),), *, text=MOVE, images=False):
    hal = MockRobotHAL()
    recorder = TimelineRecorder()
    guard = EpochFlushGuardV3(hal, recorder)
    perception = MockPerceptionSource()
    perception.latest_perception_ns = 1
    perception.latest_frames = hal.get_rgbd_frames
    perception.wait_until_seeded = AsyncMock(return_value=True)
    perception.request_keyframe = Mock()
    tokens = iter(usage)

    async def stream(messages, *, request_id, epoch_id, on_text_chunk):
        prompt, cached = next(tokens)
        on_text_chunk(text)
        return RawInferenceReply(request_id, epoch_id, content=text, raw_text=text, latency_ms=15,
                                 ttft_ms=3, prompt_tokens=prompt, cached_tokens=cached,
                                 completion_tokens=10, finish_reason="stop")

    client = SimpleNamespace(stream_action_lines=stream, abort_request=AsyncMock())
    cfg = RunnerConfig(engine_version="v3", include_images_in_prompt=images, max_steps=len(usage), timeout_s=3)
    task = TaskSpec("test", "move the red cube", [], {}, seed=13)
    return episode_v3.StreamingEpisode(hal, guard, perception, client, recorder, task, cfg)


def test_bootstrap_policy_ttfa_and_single_turn_cache(monkeypatch):
    episode = _episode()
    ts = 0
    monkeypatch.setattr(episode_v3, "now_ns", lambda: ts)
    stream = episode.client.stream_action_lines
    get_scene = episode.perception.get_scene_objects

    async def seed(timeout):
        nonlocal ts
        ts += 750_000_000
        return True

    def scene():
        nonlocal ts
        ts += 125_000_000
        return get_scene()[0], 1

    async def delayed(*args, **kwargs):
        nonlocal ts
        ts += 250_000_000
        return await stream(*args, **kwargs)

    episode.perception.wait_until_seeded = seed
    episode.perception.get_scene_objects = scene
    episode.client.stream_action_lines = delayed
    details = asyncio.run(episode.run("sync")).details
    assert details["perception_seed_s"] == .75
    assert details["bootstrap_s"] == .875
    assert details["ttfa_s"] == details["policy_ttfa_s"] == .25
    assert details["e2e_ttfa_s"] == 1.125
    assert details["n_warm_turns"] == 0
    assert details["warm_prefix_cache_hit_rate"] is None
    assert details["aligned_cache_efficiency"] is None


def test_warm_cache_and_896_alignment():
    episode = _episode(((1792, 400), (2800, 896), (4096, 896)))
    result = asyncio.run(episode.run("sync"))
    d = result.details
    assert d["prefix_intact"] and d["n_warm_turns"] == 2
    assert result.prefix_cache_hit_rate == pytest.approx(2192 / (1792 + 2800 + 4096))
    assert d["warm_prefix_cache_hit_rate"] == pytest.approx(1792 / (2800 + 4096))
    assert d["aligned_cache_efficiency"] == pytest.approx(1792 / (896 + 1792))
    assert d["overlap"] == d["overlap_v2"]
    assert d["exit_reason"] == "max_steps"
    assert all(d[key] == 0 for key in ("stale_commands", "ghosts", "l2_attempts", "l2_recovered",
                                      "l3_triggers", "l3_false_triggers", "late_chunks_ignored"))


def test_safety_counters_recover_once_and_report_stale_acceptance():
    hal = MockRobotHAL()
    engine = StreamingEngineV3(hal)
    guard, m = engine.guard, engine.metrics
    turn = engine.begin_turn()
    engine.feed(turn, MOVE)
    guard.trigger_flush("L2_COMPLIANT_ABORT", "contact", hal.get_state())
    assert not engine.feed(turn, MOVE)
    assert m.late_chunks_ignored == 1 and m.ghosts == 0
    assert guard.l2_count == m.l2_attempts == 1 and not m.l2_recovered
    hal.motion_mode = "idle"
    engine.feed(engine.begin_turn(), "keep()", complete=True)
    assert not m.exec_spans and not m.l2_recovered
    for _ in range(2):
        engine.feed(engine.begin_turn("recovery"), MOVE, complete=True)
        engine.tick()
        assert m.l2_recovered == m.l2_attempts == 1
    hal.send_motion = lambda cmd: CommandResult(cmd.cmd_id, cmd.epoch_id - 1, "accepted")
    engine.feed(engine.begin_turn(), MOVE, complete=True)
    assert m.ghosts == m.stale_commands == 1
    guard.trigger_flush("L0_REPLAN", "retry_budget_exceeded", hal.get_state())
    guard.trigger_flush("L3_HARD_ESTOP", "stop", hal.get_state())
    stats = guard.telemetry()
    assert stats["l2_count"] == stats["l3_count"] == guard.l3_count == 1
    assert stats["flushes_by_level"]["L0_REPLAN"] == 2
    assert stats["flushes_by_reason"]["contact"] == stats["retry_budget_exceeded"] == 1


def test_native_timeline_replays_without_images():
    episode = _episode(images=True)
    asyncio.run(episode.run("sync"))
    events = episode.recorder.get_events()
    replay = TimelineReplayer(events, strict=True)
    assert replay.validate().is_valid
    assert all(e.stream in ALL_STREAMS for e in events)
    assert "base64" not in json.dumps([e.to_dict() for e in events])
    payload = {(e.stream, e.event_type): e.payload for e in events}
    start = payload["scheduler", "episode_start"]
    assert start["timeline_schema"] == "v3.1" and start["seed"] == 13
    assert "red_cube" in start["s2_text"] and start["s2_scene"][0]["id"] == "o1"
    assert payload["perception", "seeded"]["n_objects"] == 1
    request = payload["inference", "started"]
    reply = payload["inference", "finished"]
    assert request["n_images"] == 1 and request["frame_seqs"] == {"agentview": 0}
    assert reply["raw_text"] == MOVE and reply["finish_reason"] == "stop"
    sent, settled = payload["execution", "dispatched"], payload["execution", "settled"]
    assert sent["seg_id"] == settled["seg_id"] and settled["outcome"] == "done"
    assert sent["plan_id"] == request["request_id"] == reply["request_id"]
    assert sent["target_xyz_mm"] == settled["eef_mm"] == [440, 0, 150]
    assert payload["scheduler", "episode_end"]["exit_reason"] == "max_steps"
    assert replay.compute_parallel_overlap_metrics()["total_execution_spans"] == 1
    assert len(episode.engine.metrics.exec_spans) == 1


def test_goal_exit_collects_final_settlement_without_dispatching_again():
    episode = _episode()
    episode.hal.check_goal = lambda: (bool(episode.hal.dispatched), {})
    result = asyncio.run(episode.run("sync"))
    assert result.success and result.details["exit_reason"] == "goal_reached"
    assert len(episode.hal.dispatched) == len(episode.engine.metrics.exec_spans) == 1
    assert [e.event_type for e in episode.recorder.get_events("execution")] == ["dispatched", "settled"]


def test_aborted_reply_counted_once():
    async def aborted(messages, *, request_id, epoch_id, on_text_chunk):
        return RawInferenceReply(request_id, epoch_id, content="", aborted=True, abort_reason="preempted")

    episode = _episode()
    episode.client.stream_action_lines = aborted
    result = asyncio.run(episode.run("sync"))
    assert result.aborted_inferences == len(episode.engine.metrics.infer_spans) == 1
    assert episode.engine.metrics.infer_spans[0][2] is False
    aborted_event, = [e for e in episode.recorder.get_events("inference") if e.event_type == "aborted"]
    assert aborted_event.payload["reason"] == "preempted"


def test_abort_parse_and_binding_events():
    episode = _episode(text="invalid()\n")
    d = asyncio.run(episode.run("sync")).details
    assert d["policy_ttfa_s"] is d["e2e_ttfa_s"] is None
    assert any(e.event_type == "parse_error" for e in episode.recorder.get_events("scheduler"))
    episode = _episode(text="move(o99)\n")
    asyncio.run(episode.run("sync"))
    assert any(e.event_type == "bind_failed" for e in episode.recorder.get_events("scheduler"))
    episode = _episode(text="done(ok)\n")
    state = replace(episode.hal.get_state(), is_holding_object=True)
    episode.hal.get_state = lambda: state
    asyncio.run(episode.run("sync"))
    assert any(e.event_type == "done_guard_rejected" for e in episode.recorder.get_events("scheduler"))

    async def pending(*args, **kwargs):
        episode.hal.goal_reached = True
        await asyncio.Event().wait()

    episode = _episode()
    episode.client.stream_action_lines = pending
    result = asyncio.run(episode.run("sync"))
    assert result.aborted_inferences == 1 and result.details["exit_reason"] == "goal_reached"
    assert [e.event_type for e in episode.recorder.get_events("inference")] == ["started", "aborted"]


def test_libero_lazy_jpeg(monkeypatch):
    encode = Mock(return_value=b"encoded")
    monkeypatch.setattr(libero_adapter, "_encode_jpeg", encode)
    sim = FakeLiberoSim()
    lazy = LiberoRuaHarnessAdapter(sim=sim, lazy_jpeg=True)
    lazy._capture_observations_on_sim_thread()
    frames = lazy.get_rgbd_frames()
    assert set(frames) == {"agentview", "wrist"}
    assert all(frame.rgb_jpeg == b"" and frame.rgb.size for frame in frames.values())
    camera = SimpleNamespace(width=4, height=4, fx=1, fy=1, cx=2, cy=2, pose=np.eye(4))
    view = SimpleNamespace(camera=camera, image=np.zeros((4, 4, 3), np.uint8), depth=np.ones((4, 4)))
    views = LiberoRuaHarnessAdapter(view_provider=lambda: {"agentview": view}, lazy_jpeg=True)
    views._capture_observations_on_sim_thread()
    assert views.get_rgbd_frames()["agentview"].rgb_jpeg == b""
    encode.assert_not_called()
    eager = LiberoRuaHarnessAdapter(sim=sim)
    eager._capture_observations_on_sim_thread()
    assert encode.call_count == 2
    assert eager.get_rgbd_frames()["wrist"].rgb_jpeg == b"encoded"


def test_libero_injections_use_sim_thread_and_free_joint():
    import mujoco

    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <body name="table"><geom type="plane" size="1 1 .01"/></body>
          <body name="black_bowl_1_main" pos=".35 0 .28">
            <freejoint/><geom type="sphere" size=".02"/>
          </body>
        </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    data.qvel[:] = 1.
    threads = []

    def forward():
        threads.append(threading.get_ident())
        mujoco.mj_forward(model, data)

    sim = SimpleNamespace(model=model, data=data, rs=SimpleNamespace(sim=SimpleNamespace(forward=forward)),
                          finger_width=lambda: .02)
    robot = SimpleNamespace(set_grip=Mock())
    with LiberoRuaHarnessAdapter(sim, robot, enable_rendering=False, clock_mode="eval_pause_idle") as hal:
        owner = hal._thread.ident
        assert not hal.inject_object_teleport("table", (0, 0, .05))
        assert hal.inject_object_teleport("black bowl", (.01, 0, 0))
        assert not hal.inject_object_drop()
        with hal._lock:
            hal._is_holding = True
        assert hal.inject_object_drop()
        assert not hal.get_state().is_holding_object and hal.sim_step_count == 0
        robot.set_grip.assert_called_once_with(1.0)
    assert threads == [owner, owner] and owner != threading.get_ident()
    assert data.qpos[:3] == pytest.approx((.36, 0, .24))
    assert data.qpos[3:] == pytest.approx((1, 0, 0, 0))
    assert not np.any(data.qvel)


def test_libero_teleport_disambiguates_duplicate_labels_with_near_xyz():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <body name="akita_black_bowl_1_main" pos=".60 .20 .02">
            <freejoint/><geom type="sphere" size=".02"/>
          </body>
          <body name="akita_black_bowl_2_main" pos=".47 .32 .02">
            <freejoint/><geom type="sphere" size=".02"/>
          </body>
        </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    sim = SimpleNamespace(model=model, data=data, rs=SimpleNamespace(sim=SimpleNamespace(forward=lambda: mujoco.mj_forward(model, data))),
                          finger_width=lambda: .08)
    robot = SimpleNamespace(set_grip=Mock())
    with LiberoRuaHarnessAdapter(sim, robot, enable_rendering=False, clock_mode="eval_pause_idle") as hal:
        assert not hal.inject_object_teleport("akita black bowl", (.075, 0, 0))
        assert not hal.inject_object_teleport("akita black bowl", (.075, 0, 0), near_xyz_m=(.0, .0, .0))
        assert hal.inject_object_teleport("akita black bowl", (.075, 0, 0), near_xyz_m=(.59, .21, .02))
    assert data.qpos[:3] == pytest.approx((.675, .20, .02))
    assert data.qpos[7:10] == pytest.approx((.47, .32, .02))


def test_runner_defaults_and_metrics_teardown(monkeypatch):
    factory = Mock(return_value=MockRobotHAL())
    monkeypatch.setattr(LiberoRuaHarnessAdapter, "from_libero_task", factory)
    for version, override, expected in (("v1", None, True), ("v3", None, False), ("v3", True, True)):
        cfg = RunnerConfig(engine_version=version, hal_backend="libero", llm_backend="vllm",
                           vllm_scrape_metrics=override)
        runner = AsyncRUARunner(cfg)
        client, _ = runner._build_inference_client()
        assert client.scrape_metrics_prefix_cache is expected
        assert factory.call_args.kwargs["lazy_jpeg"] == (version == "v3")

    async def check():
        client = PreemptableVLLMClient()
        client._metrics_task = asyncio.create_task(asyncio.sleep(.005))
        await client.aclose()
        assert client._metrics_task.done() and not client._metrics_task.cancelled()

    asyncio.run(check())
