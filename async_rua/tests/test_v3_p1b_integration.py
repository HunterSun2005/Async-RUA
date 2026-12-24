"""P1-B integration coverage using synthetic RGB-D, manual LIBERO ticks and MuJoCo."""
import asyncio
import json
import math
import time
from dataclasses import replace

import httpx
import numpy as np
import pytest

from async_rua.contracts import CameraCalibration, RGBDFrame, SceneObject, now_ns
from async_rua.contracts.mocks import MockRobotHAL
from async_rua.flush_guard.epoch_guard_v3 import EpochFlushGuardV3
from async_rua.perception_daemon.affordance import compute_affordances, enrich_scene
from async_rua.perception_daemon.daemon import PerceptionDaemon
from async_rua.perception_daemon.gpu_lease import GpuLease
from async_rua.perception_daemon.spatial_graph import LIBERO_FRAME, TABLE_XY_FRAME, annotate_relations
from async_rua.perception_daemon.wrist_refiner import WristRefiner
from async_rua.primitives import make_command
from async_rua.primitives.local import Articulation, GuardedDescent, Insertion, RimCompliance
from async_rua.runner import AsyncRUARunner, RunnerConfig
from async_rua.scheduler.streaming_engine import StreamingEngineV3
from async_rua.scheduler.vllm_client import PreemptableVLLMClient
from async_rua.sim_wallclock import get_benchmark_tasks
from async_rua.tests.test_v15_arm_guards import FakeLiberoSim, _make_adapter, _run_until_done, _tick


def bowl(key, x, y=0.):
    return SceneObject(key, "bowl", (x, y, .06), (0., 0., 0., 1.), (.10, .10, .08),
                       .95, 0, "tracked")


def test_multi_bowl_support_and_anchors():
    objects = [bowl("a", .26), bowl("b", .4), bowl("c", .54), bowl("d", .4, .2),
               replace(bowl("e", .4), label="tray", pos_xyz=(.4, 0, .01), bbox_xyz=(.6, .6, .02))]
    ids = {}
    timings = []
    for _ in range(10):
        start = time.perf_counter_ns()
        scene = enrich_scene(reversed(objects), ids=ids, tcp_xyz=(.4, -.1, .2))
        mid = time.perf_counter_ns()
        annotate_relations(scene, frame=TABLE_XY_FRAME)
        end = time.perf_counter_ns()
        timings.append((end-start, end-mid))
    total_ns, graph_ns = np.median(timings, axis=0)
    assert total_ns < 5e6 and graph_ns < 2e6
    center = scene[1]
    assert set(center.relations) >= {"between(o1,o3)", "on:o5", "front_of:o4", "left_of:o3"}
    assert "left_of:o2" in scene[0].relations
    assert center.top_z == pytest.approx(.10) and center.rim_z == pytest.approx(.088)
    assert center.anchors["rim"] == center.anchors["rim_nearest"] == center.anchors["rim_south"]
    assert center.anchors["rim_west"] == pytest.approx((.354, 0, .088))
    assert center.anchors["rim_east"] == pytest.approx((.446, 0, .088))
    assert center.anchors["rim_north"] == pytest.approx((.4, .046, .088))
    assert enrich_scene(objects[1:2], ids=ids)[0].short_id == "o2"
    assert compute_affordances(replace(objects[0], label="door handle")).anchors["handle"] == objects[0].pos_xyz


def wrist():
    pose = np.eye(4)
    pose[2, 3] = .6
    cal = CameraCalibration("wrist", 240, 200, 400., 400., 120., 100., pose.tolist())
    depth = np.full((200, 240), .9, np.float32)
    depth[80:121, 132:141] = .5
    depth[80:121, 100:110] = .5
    mask = np.zeros_like(depth, bool)
    mask[:, :120] = True
    return RGBDFrame("wrist", now_ns(), np.full((200, 240, 3), 128, np.uint8),
                     depth, b"", cal, robot_mask=mask)


def test_wrist_mask_gain_yaw_and_clamp():
    frame = wrist()
    obj = bowl("a", 0)
    target = compute_affordances(obj)
    refiner = WristRefiner()
    delta = refiner.refine(frame, target)
    assert delta.quality == 1 and delta.n_pixels == 41*9
    assert delta.dxyz_m == pytest.approx((.006, 0., 0.), abs=1e-6)
    assert abs(delta.dyaw_rad) == pytest.approx(math.radians(15))
    assert compute_affordances(obj, frame=frame).top_z == pytest.approx(.1)
    frame.robot_mask[:] = True
    hidden = refiner.refine(frame, target)
    assert hidden.quality == hidden.n_pixels == hidden.dyaw_rad == 0
    assert hidden.dxyz_m == (0, 0, 0)
    frame.robot_mask[:] = False
    frame.depth[:] = .58  # table, with no visible object
    assert refiner.refine(frame, target).quality == 0
    frame.depth[:] = .5
    dense = refiner.refine(frame, target)
    assert 0 < dense.n_pixels <= 12_000 and dense.quality == 1.
    frame.depth[:] = 0
    frame.depth[90:110, 210:220] = .5
    wide = compute_affordances(replace(obj, bbox_xyz=(.3, .2, .08)))
    assert math.hypot(*refiner.refine(frame, wide).dxyz_m) == pytest.approx(.03)


def test_retarget_same_execution_and_velocity():
    hal = _make_adapter(FakeLiberoSim())
    cmd = make_command("move_to", 1, {"target_xyz": [.56, .15, .20]})
    assert hal.send_motion(cmd).status == "accepted"
    _tick(hal, 4)
    before = hal.get_state()
    old = hal._active_exec.traj
    assert not hal.retarget("stale", [.56, .19, .20])
    assert not hal.retarget(cmd.cmd_id, [.56, .201, .20])
    assert not hal.retarget(cmd.cmd_id, [.56, math.nan, .20])
    assert hal.retarget(cmd.cmd_id, [.56, .20, .20])
    assert hal._active_exec.traj is old
    _tick(hal)
    after = hal.get_state()
    assert after.in_flight_cmd.cmd_id == cmd.cmd_id
    assert after.in_flight_cmd.started_ns == before.in_flight_cmd.started_ns
    assert after.in_flight_cmd.epoch_id == hal.min_epoch_id == 1
    assert hal._active_exec.traj.v0 == pytest.approx(before.eef_vel[:3])
    assert np.linalg.norm(hal._active_exec.traj.v0) > 0
    assert _run_until_done(hal, cmd.cmd_id).status == "completed"
    assert hal.get_state().eef_pose[:3] == pytest.approx([.56, .20, .20], abs=.004)
    assert not hal.retarget(cmd.cmd_id, [.56, .18, .20])
    lift = make_command("lift", 1, {"delta_z": .02})
    assert hal.send_motion(lift).status == "accepted"
    assert not hal.retarget(lift.cmd_id, [.56, .20, .22])
    hal.hard_estop()
    assert not hal.retarget(lift.cmd_id, [.56, .20, .22])


def test_pointcloud_obb_yaw_confidence_and_late_binder_gating():
    from async_rua.contracts import RobotState
    from async_rua.contracts.types_v3 import PlanSegment, RefSpec
    from async_rua.scheduler.streaming_engine import LateBinder

    # 1. Elongated box rotated by +35 deg: high anisotropy confidence, wrapped continuous yaw.
    theta = math.radians(35.0)
    u = np.linspace(-0.06, 0.06, 12)
    v = np.linspace(-0.015, 0.015, 4)
    uu, vv = np.meshgrid(u, v)
    x = uu * math.cos(theta) - vv * math.sin(theta)
    y = uu * math.sin(theta) + vv * math.cos(theta)
    z = np.full_like(x, 0.02)
    pts_long = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    long_box = SceneObject("box_1", "butter", (0.0, 0.0, 0.02), (0.0, 0.0, 0.0, 1.0), (0.14, 0.14, 0.04), 0.9, 0, "tracked")
    v3_long = compute_affordances(long_box, "o1", points=pts_long)
    assert v3_long.grasp_yaw == pytest.approx(theta, abs=math.radians(2.0))
    assert v3_long.grasp_yaw_conf >= 0.70

    # 2. Isotropic disk: confidence must be 0.0 so LateBinder never injects spurious yaw.
    ang = np.linspace(0, 2 * math.pi, 32, endpoint=False)
    pts_round = np.column_stack([0.04 * np.cos(ang), 0.04 * np.sin(ang), np.full_like(ang, 0.02)])
    round_obj = SceneObject("bowl_1", "bowl", (0.0, 0.0, 0.02), (0.0, 0.0, 0.0, 1.0), (0.09, 0.09, 0.04), 0.9, 0, "tracked")
    v3_round = compute_affordances(round_obj, "o2", points=pts_round)
    assert v3_round.grasp_yaw_conf == 0.0

    # 3. LateBinder injects yaw for grasp/approach on elongated box, NOT on place/carry/round/rim/explicit yaw.
    binder = LateBinder([v3_long, v3_round])
    state = RobotState(now_ns(), [0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0], [0.0] * 6, 0.0, 0.08, [0.0] * 6, None, "idle", False)

    def _seg(name, ref, args=None):
        return PlanSegment("s", "p", 1, 0, name, "T2_BARRIER", ref, args or {})

    assert binder.bind(_seg("grasp", RefSpec("anchor", "o1", "grip")), state).yaw_rad == pytest.approx(v3_long.grasp_yaw)
    assert binder.bind(_seg("approach", RefSpec("anchor", "o1", "grip")), state).yaw_rad == pytest.approx(v3_long.grasp_yaw)
    assert binder.bind(_seg("grasp", RefSpec("anchor", "o1", "grip"), {"yaw": 0}), state).yaw_rad == pytest.approx(0.0)
    assert binder.bind(_seg("place", RefSpec("anchor", "o1", "top")), state).yaw_rad is None
    assert binder.bind(_seg("carry", RefSpec("anchor", "o1", "top")), state).yaw_rad is None
    assert binder.bind(_seg("grasp", RefSpec("anchor", "o2", "grip")), state).yaw_rad is None
    assert binder.bind(_seg("grasp", RefSpec("anchor", "o2", "rim_nearest")), state).yaw_rad is None


def test_lease_blocks_regular_sam3_and_permits_urgent():
    lease = GpuLease(decode_limit=1)
    lease.set_phase("DECODE", "a")
    assert lease.may_submit(reserve=True) and not lease.may_submit()
    lease.release()
    lease.set_phase("PREFILL", "b")
    assert not lease.may_submit() and not lease.may_submit(urgent=True)
    assert lease.may_submit(urgent=True, allow_during_prefill=True)
    lease.set_phase("URGENT")
    assert lease.may_submit()
    lease.set_phase("IDLE")
    assert not lease.may_submit()

    class Segmenter:
        calls = 0

        def segment(self, *args, **kwargs):
            self.calls += 1
            return []

    segmenter = Segmenter()
    daemon = PerceptionDaemon(MockRobotHAL(), gpu_lease=lease, segmenter_backend="sam3",
                              segmenter=segmenter, keyframe_interval_s=0)
    daemon.config.seed_agentview_only = False
    try:
        assert not asyncio.run(daemon.wait_until_seeded(.001))
        frames = {"wrist": wrist()}
        daemon._maybe_submit_keyframe(frames, [], False)
        assert daemon._keyframe_future is None
        daemon.request_keyframe()
        daemon._process_frames(frames, MockRobotHAL().get_state(), allow_fast=True)
        assert segmenter.calls == 1
        lease.set_phase("IDLE", "b")
        lease.set_phase("IDLE", "a")
        assert lease.may_submit()
        daemon._maybe_submit_keyframe(frames, [], False)
        daemon._keyframe_future.result(timeout=1.)
        assert segmenter.calls == 2
    finally:
        daemon.close()


def test_descent_and_two_graze_recovery():
    control = GuardedDescent(.05, force_limit_n=3.)
    assert control.step(.09, 0).delta_xyz[2] == pytest.approx(-.006)
    assert control.step(.069, 0).delta_xyz[2] == pytest.approx(-.0015)
    assert control.step(.06, 3.).phase == "contact"
    assert control.step(.06, 0).delta_xyz == (0., 0., 0.)
    assert GuardedDescent(.05).step(.05, 0).phase == "done"
    for recover in (True, False):
        rim = RimCompliance(.05)
        for sign in (1., -1.):
            assert rim.step(.075, (0., sign, 5.)).delta_xyz == (0., 0., .008)
            assert rim.step(.083, (0., 0., 0.)).delta_xyz == (0., .006*sign, 0.)
            assert rim.step(.083, (0., 0., 0.)).phase == "descend"
        assert rim.retries == 2
        if recover:
            assert rim.step(.05, (0., 0., 0.)).phase == "done"
        else:
            assert rim.step(.075, (0., 1., 5.)).phase == "L2"


def test_insertion_force_plane_and_bounded_spiral():
    insert = Insertion((1., 0., 0.))
    dx, dy, dz = insert.step(.02, (0., 1., 0.)).delta_xyz
    assert dx > 0 and dy > 0 and dz == 0
    pos = np.array([0., dy, dz])
    for _ in range(40):
        step = insert.step(.02, (-3., 0., 0.))
        assert step.phase == "search" and step.delta_xyz[0] == 0
        pos += step.delta_xyz
        assert np.linalg.norm(pos) <= .006 + 1e-9
    assert insert.step(.02, (-6., 0., 0.)).phase == "L2"


def test_articulation_five_degree_error():
    control = Articulation()
    angle = math.radians(5)
    pos = np.array([.2, 0., 0.])
    hinge = (0., 0., 0.)
    # Misaligned hinge plane rises by tan(5 degrees) per metre of tangential travel.
    forces = []
    for _ in range(30):
        fz = 1000 * (math.tan(angle)*pos[1] - pos[2])
        forces.append(fz)
        step = control.arc(tuple(pos), hinge, .7, (0., 0., fz))
        pos += step.delta_xyz
    assert pos[1] > .1 and max(map(abs, forces)) < 1.
    assert control.push_pull((1., 0., 0.), .02, (0., -2., 0.)).delta_xyz == pytest.approx((.004, -.001, 0.))


def test_action_line_chunks_and_lease_skip_or_defer_metrics():
    asyncio.run(_stream_checks())


async def _stream_checks():
    lease = GpuLease()
    requested = asyncio.Event()
    chunks = []

    async def handle(request):
        if request.method == "GET":
            requested.set()
            await asyncio.Event().wait()
        assert lease.phase == "PREFILL"
        assert "tools" not in json.loads(request.content)
        usage = {"prompt_tokens": 100}
        if not chunks:
            usage["prompt_tokens_details"] = {"cached_tokens": 0}
        events = [{"choices": [{"delta": {"content": s}}]} for s in ("lift(", ")\n")]
        events.append({"usage": usage, "choices": []})
        body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    client = PreemptableVLLMClient(protocol_mode="action_line_v3", gpu_lease=lease)
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    try:
        for i in range(2):
            result = await asyncio.wait_for(client.stream_action_lines(
                [], epoch_id=1, request_id=str(i), on_text_chunk=lambda text: chunks.append((text, lease.phase))
            ), .5)
            assert result.content == "lift()\n" and lease.phase == "IDLE"
            assert chunks[-2:] == [("lift(", "DECODE"), (")\n", "DECODE")]
            await asyncio.sleep(0)
            assert requested.is_set() == bool(i)
    finally:
        await client.aclose()


def test_libero_feedback_and_local_l2():
    hal = _make_adapter(FakeLiberoSim())
    guard = EpochFlushGuardV3.for_libero(hal)

    def local(seg, cmd):
        return hal.send_local_motion(cmd, rim=seg.args.get("mode") == "rim")

    engine = StreamingEngineV3(hal, guard=guard, handlers=dict.fromkeys(
        ("arc", "push_pull", "insert", "grasp"), local))
    for line in ("arc(xyz(240,0,280),25)", "push_pull(here,(0,30,0))", "insert(here,20)"):
        seg, = engine.feed(engine.begin_turn(), line, complete=True)
        assert seg.state == "active"
        assert _run_until_done(hal, seg.seg_id).status == "completed"
        engine.tick()
        assert seg.state == "done"
    xyz = hal.get_state().eef_pose[:3]
    assert xyz == pytest.approx((.331, .073, .26), abs=.002)
    seg, = engine.feed(engine.begin_turn(), "grasp(xyz(331,73,210),mode=rim)", complete=True)
    hal.inject_force_spike([1, 0, 5, 0, 0, 0], duration_ms=1000)
    _tick(hal, 4)
    engine.tick()
    assert guard.flush_count == 0
    assert hal.get_state().eef_pose[:3] == pytest.approx((xyz[0]+.012, xyz[1], xyz[2]+.016))
    _tick(hal)
    engine.tick()
    assert guard.last_flush_event.level == "L2_COMPLIANT_ABORT"
    assert hal.min_epoch_id == 2 and seg.state == "purged"


def test_runner_v3_sim_streaming_mujoco():
    assert RunnerConfig().engine_version == "v1"
    cfg = RunnerConfig(engine_version="v3", include_images_in_prompt=False,
                       sim_prefill_hit_ms=30, sim_prefill_miss_ms=40, sim_decode_ms=60,
                       sim_jitter_ms=0, max_steps=18, timeout_s=14)
    with AsyncRUARunner(cfg) as runner:
        result = runner.run_task(get_benchmark_tasks()[0])
    assert result.success and result.details["seeded"], result
    assert result.total_commands >= 7
    assert result.details["overlap"] >= .65
    assert result.details["spec_hits"] >= 4
    assert result.details["ttfa_s"] > 0
    assert result.details["stale_commands"] == result.flush_count == 0


def test_runner_vllm_dispatches_first_line_before_usage(monkeypatch):
    class Table(MockRobotHAL):
        def check_goal(self):
            return math.dist(self.eef_pose[:3], (.44, 0, .05)) < .002, {}

        def get_rgbd_frames(self):
            frame = wrist()
            frame.calibration.extrinsic_c2w[0][3] = .4
            frame.depth[:] = .6
            frame.depth[80:120, 130:170] = .55
            frame.rgb[80:120, 130:170] = (255, 0, 0)
            return {"wrist": frame}

    hal = Table()

    class Reply(httpx.AsyncByteStream):
        async def __aiter__(self):
            for piece in ("move(o", "1.top)\n"):
                packet = {"choices": [{"delta": {"content": piece}}]}
                yield f"data: {json.dumps(packet)}\n\n".encode()
            assert len(hal.dispatched) == 1
            assert hal.dispatched[0].args["target_xyz"] == pytest.approx((.44, 0., .05), abs=.002)
            usage = {"prompt_tokens": 200, "prompt_tokens_details": {"cached_tokens": 100}}
            yield f"data: {json.dumps({'usage': usage})}\n\ndata: [DONE]\n\n".encode()

    async def handle(request):
        assert request.method == "POST"
        assert "o1 red_cube" in json.loads(request.content)["messages"][1]["content"]
        return httpx.Response(200, stream=Reply(), headers={"content-type": "text/event-stream"})

    def http(client):
        assert client.protocol_mode == "action_line_v3"
        assert client.gpu_lease.phase == "PREFILL"
        client._http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        return client._http

    monkeypatch.setattr(PreemptableVLLMClient, "_get_http", http)
    cfg = RunnerConfig(engine_version="v3", llm_backend="vllm", include_images_in_prompt=False,
                       max_steps=1, timeout_s=2)
    try:
        result = AsyncRUARunner(cfg, hal=hal).run_task(get_benchmark_tasks()[0])
        assert result.success and result.total_commands == 1
        assert result.prefix_cache_hit_rate == .5
    finally:
        hal.stop()
