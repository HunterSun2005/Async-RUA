"""Offline regressions for the v2.6 decision, translation and replay pipeline."""
from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from async_rua.scheduler.action_line_parser import parse_action_line
from async_rua.scheduler.streaming_engine import BindingError
from async_rua.tests.test_tier2_v2_dataset import _goto, _obj, _trace
from async_rua.tools import reannotate_v2 as ground, replay_official as replay
from async_rua.tools.official_cells import Decisions, Unsupported
from async_rua.tools.transpile_trace import transpile_episode


def test_door_decision_and_bounded_reductions():
    calls = []

    def motion(name, args, kw):
        calls.append((name, args, kw))
        return dict(blocked=len(calls) == 2)

    cells = Decisions(motion, None)
    cells.run(dict(code="""
hx, hy = 0.492, 0.269
a = -math.degrees(math.atan2(0.023-hy, 0.441-hx))
t = math.radians(-a)
P = (hx+0.20*math.cos(t)+0.05*math.sin(t), hy+0.20*math.sin(t)-0.05*math.cos(t))
robot.arc((hx,hy,0.15), a+19, axis='z')
for i in range(2, 8, 2):
    r = robot.goto((*P, 0.01*i))
    if r.blocked: break
v = (min(abs(i) for i in range(-3,2)), max(i for i in range(3)), sum(i*i for i in range(4)))
n = round(math.sqrt(2), 3)
b = max(1, min([math.hypot(3,4), 6]))
""", output=""))
    assert cells.env["v"] == (0, 2, 14)
    assert cells.env["n"] == 1.414 and cells.env["b"] == 5
    assert cells.env["i"] == 2
    assert calls[0][0] == "arc" and calls[0][2] == {"axis": "z"}
    assert calls[0][1][1] == pytest.approx(19-math.degrees(math.atan2(-.246, -.051)))
    assert len(calls) == 2 and calls[1][1][0][2] == .02


@pytest.mark.parametrize("code", [
    "math.__dict__", "math.log(2)", "math.sqrt(-1)", "math.degrees(1000000)",
    "range(33)", "range(0,1,0)", "range(3.0)", "range(True)", "max([1,2],key=abs)",
    "min([1,2],key=lambda n: n)", "min([1,2],key=lambda t: t.top)",
    "sum(robot.wait(i) for i in range(3))",
    "sum(i for i in range(3) if i)", "max(i for i in range(3) for j in range(4))",
    "x = (i for i in range(4))", "for i in range(32):\n for j in range(32): x=i+j",
])
def test_numeric_subset_stays_closed(code):
    cells = Decisions(lambda *a: pytest.fail("unexpected motion"), None)
    with pytest.raises(Unsupported):
        cells.run(dict(code=code, output=""))


def _contact(*, arc=False):
    start = [.4, 0., .15]
    end = [.3, .1, .15] if arc else [.425, -.005, .15]
    rpc = dict(_goto(.5, .15), status="interrupted", stop=dict(blocked=True))
    if arc:
        rpc.update(name="arc", args=dict(center=[.3, 0., .15], axis=[0, 0, 1], deg=130),
                   stop=dict(stalled=True))
    snaps = [dict(rpc_index=i, eef_pose=xyz+[0, 0, 0, 1], holding=False, objects=[_obj(1, "knob", .3)])
             for i, xyz in enumerate((start, end))]
    return dict(suite="libero_90", episode_id="contact", success=True, rpcs=[rpc], snapshots=snaps)


@pytest.mark.parametrize("arc", [False, True])
@pytest.mark.parametrize("exact", [False, True])
def test_interrupted_contact_uses_measured_endpoints(arc, exact):
    trace = _contact(arc=arc)
    if arc:
        trace.update(suite="libero_10_lan", source=replay.SOURCE)
        trace["rpcs"][0]["args"]["center"][2] = .05
    original = copy.deepcopy(trace)
    ep = transpile_episode(trace, preserve_waypoints=exact, verify_replay=True)
    assert ep.replay_verified, ep.error
    assert trace == original and ep.trace["rpcs"] == original["rpcs"]
    action = parse_action_line(ep.lines[0])
    adjustment, = ep.to_dict()["adjustments"]
    assert adjustment["index"] == 0 and adjustment["action"] == action.name
    assert adjustment["end_xyz"] == trace["snapshots"][1]["eef_pose"][:3]
    if arc:
        assert action.name == "arc" and action.args["deg"] == pytest.approx(90)
    else:
        assert action.name == "push_pull" and action.args["dxyz"] == (25, -5, 0)
    replay.check_translation(ep)
    view = ground.reground_episode_v25(ep.to_dict(), None)
    assert view["adjustments"] == [adjustment]
    assert view["geometry_audit"]["max_err_m"] < 1e-9
    assert view["geometry_audit"]["needs_physics_replay"]
    ep.lines[0] = "arc(o1.center,deg=130)" if arc else "push_pull(here,dxyz=(100,0,0))"
    with pytest.raises(Unsupported, match="contact .* mismatch"):
        replay.check_translation(ep)


@pytest.mark.parametrize("reason", [
    "jammed", "stretched", "at_limit", "unknown_stop", "grip_change", "drop", "unknown",
    "short", "missing_snapshot", "failed", "other_suite", "gripper",
])
def test_contact_rejects_unsafe_or_unobserved_stops(reason):
    trace = _contact()
    rpc = trace["rpcs"][0]
    if reason in ("jammed", "stretched", "at_limit"):
        rpc["stop"][reason] = True
    elif reason == "unknown_stop":
        rpc.pop("stop")
    elif reason == "grip_change":
        rpc["args"]["grip_change"] = True
    elif reason == "drop":
        trace["snapshots"][0]["holding"] = True
    elif reason == "unknown":
        rpc["holding"] = None
    elif reason == "short":
        trace["snapshots"][1]["eef_pose"][:2] = [.40499, 0]
    elif reason == "missing_snapshot":
        trace["snapshots"][1]["rpc_index"] = 2
    elif reason == "failed":
        trace["success"] = False
    elif reason == "other_suite":
        trace["suite"] = "mujoco"
    else:
        rpc.update(name="gripper", args=dict(opening=1))
    assert transpile_episode(trace).error == "unsettled RPC 0"


def test_contact_threshold_and_reconstruction_dry_run():
    trace = _contact()
    trace["snapshots"][1]["eef_pose"][:2] = [.405, 0]
    assert transpile_episode(trace).lines == ["push_pull(here,dxyz=(5,0,0))"]
    rec = replay.Reconstruction.__new__(replay.Reconstruction)
    rec.trace = dict(rpcs=[], dry_runs=0)
    rec.sim = SimpleNamespace(steps=1, over=False, success=False)
    rec.turn = 0
    rec.snapshot = lambda: None

    def dispatch(name, args, kw):
        rec.host.log(dict(kind=name, center=args[0], axis=[0, 0, 1], angle=args[1],
                          speed=None, grip=None, result=dict(blocked=True, err_deg=.1)))
        return SimpleNamespace(ok=False, blocked=True)

    rec.host = SimpleNamespace(holding=False, dispatch=dispatch, grip_goal=1)
    for dry in (True, False):
        assert rec.motion("arc", [(.3, 0, .15), 120], dict(dry_run=dry))["blocked"]
    rpc, = rec.trace["rpcs"]
    assert rec.trace["dry_runs"] == 1 and rpc["stop"]["blocked"]
    assert rpc["args"]["deg"] == 120 and rpc["status"] == "interrupted"


def test_already_recovered_waypoint_keeps_its_encoding():
    trace = _contact()
    rpc = trace["rpcs"][0]
    rpc.update(status="ok", source_status="interrupted")
    rpc["args"]["xyz"] = trace["snapshots"][1]["eef_pose"][:3]
    trace["adjustments"] = [dict(kind="observed_endpoint", index=0)]
    ep = transpile_episode(trace, preserve_waypoints=True)
    assert ep.lines == ["move(xyz(425,-5,150),yaw=120)"]
    assert ep.trace["adjustments"] == trace["adjustments"]


def _host(start, result):
    tcp = np.eye(4)
    tcp[:3, 3] = start
    calls = []

    def dispatch(name, args, kw):
        calls.append((name, args, kw))
        return result

    return SimpleNamespace(proprio=dict(tcp=tcp), dispatch=dispatch, calls=calls)


@pytest.mark.parametrize("offset,valid", [(.2, True), (.201, False)])
def test_normalized_quaternion_geodesic_threshold(offset, valid):
    rpc = _goto(.4, .1, pitch=65)
    q = -1.005*Rotation.from_euler("ZYX", [12+offset, 65, 0], degrees=True).as_quat()
    ep = SimpleNamespace(trace=dict(rpcs=[rpc]), snapshot_indices=[0],
                         lines=[f"move(here,q={tuple(q.tolist())})"])
    if valid:
        replay.check_translation(ep)
    else:
        with pytest.raises(Unsupported, match="quaternion"):
            replay.check_translation(ep)
    host = _host([.4, 0, .2], SimpleNamespace(ok=True))
    replay._execute_line(host, SimpleNamespace(name="move_to", args=dict(target_xyz=[.4, 0, .1], quat_xyzw=q)))
    assert host.calls[0][2]["pitch"] == pytest.approx(65)
    assert host.calls[0][2]["yaw"] == pytest.approx(12+offset, abs=.005)


@pytest.mark.parametrize("pitch,valid", [(89.9, True), (89.7, False)])
def test_controller_vertical_folding_checks_true_rotation_angle(pitch, valid):
    q = Rotation.from_euler("ZYX", [0, pitch, 90], degrees=True).as_quat()
    host = _host([.4, 0, .2], SimpleNamespace(ok=True))
    cmd = SimpleNamespace(name="move_to", args=dict(target_xyz=[.4, 0, .1], quat_xyzw=q))
    if valid:
        replay._execute_line(host, cmd)
        assert len(host.calls) == 1
    else:
        with pytest.raises(Unsupported, match="controller cannot represent"):
            replay._execute_line(host, cmd)


@pytest.mark.parametrize("error,blocked,valid", [(.015, True, True), (.0151, True, False), (0, False, False)])
def test_physical_push_measures_error_from_live_tcp(error, blocked, valid):
    host = _host([.4, .01, .1], SimpleNamespace(ok=False, blocked=blocked, at=(.45-error, .01, .1)))
    cmd = SimpleNamespace(name="push_pull", args=dict(target_xyz=[0, 0, 0], delta_xyz=[.05, 0, 0]))
    if valid:
        replay._execute_line(host, cmd)
    else:
        with pytest.raises(replay.NoRetry):
            replay._execute_line(host, cmd)
    assert host.calls[0][0] == "goto" and host.calls[0][1][0] == pytest.approx((.45, .01, .1))


def test_physical_arc_keeps_axis_and_partial_last_step():
    host = _host([.4, .1, .15], SimpleNamespace(ok=True))
    cmd = SimpleNamespace(name="arc", args=dict(target_xyz=[.2, 0., .15], axis="x", deg=-12))
    replay._execute_line(host, cmd)
    for (name, (xyz,), _), deg in zip(host.calls, [-5, -10, -12], strict=True):
        angle = math.radians(deg)
        assert name == "goto" and xyz == pytest.approx([.4, .1*math.cos(angle), .15+.1*math.sin(angle)])
    with pytest.raises(replay.NoRetry):
        replay._execute_line(_host([.4, .1, .15], SimpleNamespace(ok=False)), cmd)


@pytest.mark.parametrize("lines,success,accepted", [
    (["place(o2.top)"], True, True),
    (["move(here)", "release(w=80)"], True, True),
    (["move(here)", "wait(50)"], True, False),
    (["move(here)", "release()", "release()"], True, False),
    (["place(o2.top)"], False, False),
])
def test_only_terminal_success_can_skip_release(lines, success, accepted, monkeypatch):
    from rua_harness.kernel.host import Stop

    host = SimpleNamespace(holding=True)
    sim = SimpleNamespace(success=success, finger_width=lambda: .02)
    monkeypatch.setattr(replay, "_reset", lambda *a: (host, "start"))
    monkeypatch.setattr(replay, "_pose", lambda sim: [.4, 0, .1, 0, 0, 0, 1])
    calls = []

    def dispatch(name, *args):
        calls.append(name)
        raise Stop("over")

    host.dispatch = dispatch
    snap = dict(holding=True, objects=[_obj(2, "plate", .55)])
    trace = dict(init_state_sha256="start", snapshots=[snap]*(len(lines)+1), rpcs=[{}]*len(lines))
    ep = SimpleNamespace(trace=trace, lines=lines, snapshot_indices=list(range(len(lines))))
    assert replay.physical_replay(SimpleNamespace(sim=sim), ep) is accepted
    assert calls == ["goto"]


@pytest.mark.parametrize("terminal_release", [True, False])
def test_bilateral_contact_inside_folded_span_and_release(monkeypatch, terminal_release):
    from rua_harness.kernel.host import Stop

    host = SimpleNamespace(holding=True, grip_goal=0)
    sim = SimpleNamespace(success=False, finger_width=lambda: .004)
    monkeypatch.setattr(replay, "_reset", lambda *a: (host, "start"))
    lines = ["carry(o1.top)", "move(o1.top)", "place(o1.top)"]
    trace = dict(init_state_sha256="start", snapshots=[dict(holding=True)]*6+[dict(holding=None if terminal_release else False)],
                 rpcs=[{}]*6, adjustments=[dict(index=j, kind="bilateral_contact") for j in (1, 3, 5)])
    indices = [0, 2, 4]
    if not terminal_release:
        lines.append("wait(50)")
        indices.append(6)
        trace["rpcs"].append(dict(name="wait"))
        trace["snapshots"].append(dict(holding=False))

    def execute(host, cmd):
        host.holding = False
        if cmd.name == ("place_on" if terminal_release else "wait"):
            sim.success = True
            raise Stop("over")

    def bind(sim, text, snap, holding, i):
        assert holding is (i < 3)
        return SimpleNamespace(name=("transport_to", "move_to", "place_on", "wait")[i])

    def run(contacts):
        sim.success = False
        host.holding = True
        monkeypatch.setattr(replay, "pinched_body", lambda sim: next(contacts))
        return replay._replay_commands(SimpleNamespace(sim=sim), trace, lines, indices, bind)

    monkeypatch.setattr(replay, "_execute_line", execute)
    assert run(iter([7, 7]))
    for ids in ([None], [7, 8], [7, None]):
        with pytest.raises(Unsupported, match="contact lost"):
            run(iter(ids))


@pytest.mark.parametrize("failure", ["binding", "unresolved", "unbound", "empty"])
def test_parallel_l0_failures_reenter_real_ladder(monkeypatch, failure):
    from rua_harness.benches.libero import server

    calls = []

    def reground(ep, entry, *, seed, ladder_level):
        calls.append(ladder_level)
        first = ladder_level == "L0"
        if first and failure == "binding":
            raise BindingError("retry")
        return dict(ep, ladder_level=ladder_level, lines=[] if first and failure == "empty" else ["move(o1)"],
                    unresolved_grasps=[0] if first and failure == "unresolved" else [],
                    geometry_audit=dict(max_err_m=0, unbound_indices=[0] if first and failure == "unbound" else [],
                                        needs_physics_replay=False))

    monkeypatch.setattr(server, "Server", lambda: SimpleNamespace(op_close=lambda: None))
    monkeypatch.setattr(replay, "reground_episode_v25", reground)
    views, hist = replay.run_parallel_ladder_v25([dict(episode_id="e", task_id="t")], {}, workers=1)
    assert calls == ["L0", "L0", "L1"]
    assert hist == {"L1": 1} and views[0]["episode_id"] == "e"


@pytest.mark.parametrize("label", ["bowl", "mug", "cup", "pot"])
def test_cardinal_rim_shared_by_approach_and_grasp(label, tmp_path):
    ep = _trace(tmp_path)
    obj = _obj(1, label, .4)
    p = obj["anchors"]["rim_west"]
    obj["anchors"].update(rim=p, rim_nearest=p)
    ep["snapshots"][0]["objects"][0] = obj
    ep["rpcs"][0]["args"]["xyz"][:2] = p[:2]
    ep["rpcs"][1]["args"]["xyz"] = list(p)
    view = ground.reground_episode_v25(ep, None)
    approach, grasp = map(parse_action_line, view["lines"][:2])
    assert approach.ref == grasp.ref
    assert grasp.ref.anchor == "rim_west" and grasp.args["mode"] == "rim"
    for motion in ("move", "carry", "place"):
        ref, _ = ground.resolve_ref_v25(p, [obj], motion=motion, holding=True)
        assert ref.startswith(("o1.top", "o1.center"))


@pytest.mark.parametrize("build_scene", [ground.persistent_scene, ground.persistent_scene_v25])
def test_gt_fallback_rebuilds_v26_affordances_and_discards_dirty_labels(tmp_path, build_scene):
    ep = _trace(tmp_path)
    bowl, plate = _obj(1, "bowl", .4), _obj(2, "plate", .55)
    for obj in (bowl, plate):
        obj["anchors"] = {"rim_west": (.38, 0, .07)}
        obj["rim_z"] = .07
    ep["snapshots"][0]["objects"] = [bowl, plate, _obj(3, "mug (points + box)", .7)]
    cache = dict(sam3_objects=[_obj(4, "Points + Box: cup", .4)])
    original = copy.deepcopy(ep)
    view = build_scene(ep, cache)
    assert ep == original
    for snap in view["snapshots"]:
        b, p = ground.scene_objects(snap)
        assert [b.label, p.label] == ["bowl", "plate"]
        assert b.anchors["grip"] == pytest.approx(b.pos_xyz)
        assert b.rim_z == pytest.approx(b.top_z-.010)
        assert b.anchors["rim_west"][2] == pytest.approx(b.rim_z)
        assert "grip" in p.anchors and p.rim_z is None and "rim_west" not in p.anchors


def test_move_cylinder_and_lookahead(tmp_path):
    obj = _obj(1, "cube", .4)
    assert ground.resolve_ref_v25((.55, 0, .32), [obj]) == ("o1.top+(150,0,250)", 0)
    assert ground.resolve_ref_v25((.55, 0, .32001), [obj]) is None
    assert ground.resolve_ref_v25((.55, .001, .32), [obj]) is None
    assert ground.resolve_ref_v25((.4, 0, .05), [obj], motion="grasp") == ("o1.grip", 0)
    ep = _trace(tmp_path)
    ep["snapshots"][0]["objects"].append(_obj(4, "book", .25))
    ep["rpcs"][3]["args"]["xyz"][0] = .25
    view = ground.reground_episode_v25(ep, None)
    assert view["lines"][2].startswith("move(o2.top+(-300,0,110)")
    ep["rpcs"][3]["args"]["xyz"][0] = .249
    view = ground.reground_episode_v25(ep, None)
    assert view["lines"][2].startswith("move(o4.top+")


@pytest.mark.parametrize("holding,pitch", [(False, 90), (False, 60), (True, 60)])
def test_lift_without_vertical_or_grip_requirement(tmp_path, holding, pitch):
    ep = _trace(tmp_path)
    ep["snapshots"][0]["holding"] = holding
    ep["rpcs"] = [_goto(.38, .32, holding, pitch)]
    assert ground.reground_episode_v25(ep, None)["lines"] == ["lift(dz=120)"]
    assert ground.reground_episode_v25(ep, None, ladder_level="L2")["lines"][0].startswith("move(")


def test_object_frame_and_live_grasp_settlement(tmp_path, monkeypatch):
    from rua_harness.kernel.host import Stop

    ep = _trace(tmp_path)
    # Fingers close 30 mm left of center. TCP must stay 30 mm left of the plate center.
    for i, x in ((0, .37), (1, .37), (3, .52), (4, .52)):
        ep["rpcs"][i]["args"]["xyz"][0] = x
    for i in range(1, 7):
        ep["snapshots"][i]["eef_pose"][0] = .37 if i <= 3 else .52
    view = ground.reground_episode_v25(ep, None)
    assert view["lines"][2:] == ["carry(o2.top,dz=110)", "place(o2.top,dz=10)"]
    assert view["geometry_audit"]["max_err_m"] < 1e-9
    tcp_view = ground.reground_episode_v25(ep, None, place_frame="tcp")
    assert tcp_view["lines"][2] == "carry(o2.top+(-30,0,0),dz=110)"
    assert tcp_view["geometry_audit"]["max_err_m"] < 1e-9
    sim = SimpleNamespace(x=.38, success=False, finger_width=lambda: .025)
    host = SimpleNamespace(holding=False)
    monkeypatch.setattr(replay, "_reset", lambda *a: (host, ep["init_state_sha256"]))
    monkeypatch.setattr(replay, "_pose", lambda sim: [sim.x, 0, .07, 0, 0, 0, 1])
    goals = []

    def execute(host, cmd):
        if cmd.name == "grasp":
            assert "yaw_rad" not in cmd.args
            host.holding, sim.x = True, .365
        if cmd.name in ("transport_to", "place_on"):
            goals.append(cmd.args["target_xyz"][0])
            sim.x = .515
        if cmd.name == "place_on":
            sim.success = True
            raise Stop("over")

    monkeypatch.setattr(replay, "_execute_line", execute)
    assert replay.physical_replay_v25(SimpleNamespace(sim=sim), view)
    assert goals == pytest.approx([.515, .515])


def test_pixel_grasp_then_controlled_here_requires_physics(tmp_path, monkeypatch):
    ep = _trace(tmp_path)
    ep["snapshots"][0]["objects"] = [_obj(3, "book", .51)]
    hit = dict(u=123, v=4, xy_err_mm=20, dz_mm=-25, bp_xyz=[.42, 0, .095])
    cache = dict(rpc_pixel_hits={"1": hit})
    view = ground.reground_episode_v25(ep, cache)
    assert view["lines"][0].startswith("approach(px(agentview,123,4)")
    assert view["lines"][1].startswith("grasp(px(agentview,123,4)")
    assert not view["unresolved_grasps"] and not view["soft_unresolved_grasp"]
    assert view["geometry_audit"]["max_grasp_place_err_m"] == pytest.approx(math.hypot(.02, .025))
    hit["dz_mm"] = -26
    soft = ground.reground_episode_v25(ep, cache)
    assert soft["lines"][1].startswith("move(o3.") and soft["lines"][2] == "grasp(here,w=0)"
    assert soft["soft_unresolved_grasp"] == [2] and not soft["unresolved_grasps"]
    assert soft["geometry_audit"]["needs_physics_replay"]
    with pytest.raises(replay.LadderRejected):
        replay.resolve_ladder_v25(ep, cache)
    calls = []

    def verify(server, candidate):
        calls.append(candidate["ladder_level"])
        return len(calls) == 2

    monkeypatch.setattr(replay, "physical_replay_v25", verify)
    chosen = replay.resolve_ladder_v25(ep, cache, server=object())
    assert calls == ["L0", "L1"] and chosen["v25_physics_verified"]
    ep["rpcs"][1] = dict(name="wait", args=dict(ms=50), holding=False)
    hard = ground.reground_episode_v25(ep, cache)
    assert hard["unresolved_grasps"] == [2] and not hard["soft_unresolved_grasp"]


@pytest.mark.parametrize("profile", ["v26", "legacy"])
def test_cache_profile_and_no_suggested_yaw(tmp_path, monkeypatch, profile):
    obj = _obj(1, "plate", .4)
    frame = SimpleNamespace(calibration=SimpleNamespace(extrinsic_c2w=np.eye(4)))
    monkeypatch.setattr(ground, "_initial_frame", lambda ep: frame)
    monkeypatch.setattr(ground, "frame_from_calibration", lambda cal: ground.LIBERO_FRAME)
    monkeypatch.setattr(ground, "_pixel_hit", lambda *args: None)
    monkeypatch.setattr(ground, "fuse_multiview_detections", lambda views: [SimpleNamespace(**obj)])
    segmenter = SimpleNamespace(segment=lambda *a, **kw: [])
    kwargs = dict(affordance_profile=profile) if profile == "legacy" else {}
    row = ground._cache_row(_trace(tmp_path), segmenter, **kwargs)
    cached, = row["sam3_objects"]
    assert row["affordance_profile"] == profile
    assert ("rim_north" in cached["anchors"]) == (profile == "legacy")
    assert "grip" in cached["anchors"] and cached["grasp_yaw"] is None
