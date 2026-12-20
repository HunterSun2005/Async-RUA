"""Offline contracts for importing released decision prefixes. No LIBERO install required."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from async_rua.tools import check_metadata, read_jsonl, write_row
from async_rua.tools.augment_async import augment_dataset, augment_episode
from async_rua.tools.import_official import SOURCE, import_file, normalize
from async_rua.tools.official_cells import Decisions, Unsupported
from async_rua.tools.replay_official import check_translation, summarize

THING = ("Thing#1 'cup'  center (0.450, -0.100, 0.030)  top 0.060  "
         "size 0.067×0.066×0.060 round  grip_yaw any")


def prefixes(number=1, seed=0):
    episode = f"libero/libero/ep{number:05d}"
    task = "libero_object_swap_t3"
    meta = dict(episode=episode, task=task, seed=seed, benchmark="libero", suite="libero",
                episode_success=True)
    messages = [dict(role="system"), dict(role="user", content=[dict(text=f"Task: {task} (LIBERO-PRO)")])]
    rows = []
    for i, code in enumerate(["c = robot.measure('cup'); print(c)", "robot.goto(c.center)"]):
        function = dict(name="python", arguments=json.dumps(dict(code=code)))
        messages.append(dict(role="assistant", tool_calls=[dict(id=f"call{i}", function=function)]))
        rows.append(dict(id=f"{episode}/t{i:03d}", meta=dict(meta, turn_index=i), messages=copy.deepcopy(messages)))
        messages.append(dict(role="tool", tool_call_id=f"call{i}", content=THING))
    return rows


def test_prefix_reconstruction_and_eval_isolation(tmp_path):
    source, target = tmp_path/"source", tmp_path/"episodes"
    invalid = prefixes(2, 1)
    invalid[1]["messages"][-3]["tool_calls"][0]["id"] = "skipped"
    with source.open("w") as stream:
        for row in [*prefixes(), *invalid, *prefixes(3, 0)]:
            write_row(stream, row)
    stats = import_file(source, target, "rev")
    assert stats == dict(episodes=1, turns=2, rejected=2, suites={"libero_object_swap": 1})
    ep, = read_jsonl(target)
    assert ep["source"] == SOURCE and ep["split"] == "eval" and ep["revision"] == "rev"
    assert [x["output"] for x in ep["decisions"]] == [THING, None]
    assert len(ep["source_sha256"]) == 64
    assert [r["reason"] for r in read_jsonl(str(target)+".rejects.jsonl")] == [
        "history mismatch", "duplicate task and seed"]
    ep.update(init_state_sha256="0"*64, success=True, transpile_valid=True, replay_verified=True)
    check_metadata(ep)
    with pytest.raises(ValueError, match="held-out"):
        check_metadata(dict(ep, split="train"), train=True)
    with pytest.raises(ValueError, match="replay-verified"):
        augment_episode(ep, "longtail_robustness")
    with source.open("w") as stream:
        write_row(stream, ep)
    assert augment_dataset(source, tmp_path/"packs")["skipped"] == 1


@pytest.mark.parametrize("change", [dict(seed=True), dict(seed=10), dict(episode_success=False),
                                    dict(suite="libero_90"), dict(task="libero_90_t3"),
                                    dict(turn_index=2), dict(episode="not-a-path")])
def test_inconsistent_identity(change):
    rows = prefixes()
    rows[1]["meta"].update(change)
    with pytest.raises(ValueError):
        normalize(rows, "rev")


def test_missing_tool_call_and_interleaved_source_do_not_publish(tmp_path):
    rows = prefixes()
    rows[1]["messages"][-2]["tool_call_id"] = "different"
    with pytest.raises(ValueError, match="reply mismatch"):
        normalize(rows, "rev")
    target = tmp_path/"output"
    target.write_text("prior")
    with (tmp_path/"source").open("w") as stream:
        for row in [*prefixes(), *prefixes(2, 1), *prefixes()]:
            write_row(stream, row)
    with pytest.raises(ValueError, match="non-contiguous"):
        import_file(tmp_path/"source", target, "rev")
    assert target.read_text() == "prior"


def test_measures_and_conditional_moves_in_execution_order():
    events = []

    def motion(name, args, kw):
        events.append((name, args, kw))
        return dict(ok=False, holding=False)

    cells = Decisions(motion, lambda t: events.append(t["label"]))
    output = "Thing 'soup'  NOT FOUND: no outline\n" + THING.replace("  center", "  ⚠ uncertain  center")
    cells.run(dict(code="""robot.wait(1)
s = robot.measure('soup')
c = robot.measure('cup')
print(s, c)
""", output=output))
    cells.run(dict(code="""a = robot.goto(c.center, dry_run=True)
if a.ok:
    robot.gripper('close')
for z in [0.1, 0.2]:
    robot.goto((*c.center[:2], z))
""", output=None))
    assert events == [("wait", [1], {}), "cup", ("goto", [(.45, -.1, .03)], {"dry_run": True}),
                      ("goto", [(.45, -.1, .1)], {}), ("goto", [(.45, -.1, .2)], {})]


def test_find_and_spot_matching():
    observations = []
    cells = Decisions(None, observations.append)
    cells.run(dict(code="""a = robot.find('wrist', 'plate')
b = robot.find('agentview', 'cup')
if a: robot.gripper('close')
cs = [robot.measure(m) for m in b]
p = robot.to_world('wrist', (3, 7))
""", output="[] (nothing found) Mask#5 agentview 'cup' score 0.91\n"+THING+
                   "\nSpot (0.48, -0.07, 0.01) from wrist (3, 7)"))
    assert observations[0]["id"] == "1" and cells.env["p"]["xyz"] == (.48, -.07, .01)
    with pytest.raises(Unsupported, match="ID mismatch"):
        cells.run(dict(code="robot.measure(cs[0])", output=THING.replace("#1", "#2")))
    with pytest.raises(Unsupported, match="missing Mask"):
        cells.run(dict(code="robot.find('agentview', 'cup')", output=None))


@pytest.mark.parametrize("code,output", [
    ("import os", None), ("__import__('os').system('exit')", None), ("open('/tmp/test')", None),
    ("robot.__dict__", None), ("np.load('/tmp/test')", None), ("if robot.look('wrist'): robot.wait(1)", None),
    ("robot.measure('apple')", THING), ("robot.measure('cup')", None),
    ("robot.measure('cup')", THING+"\n"+THING), ("robot.wait(2)", "Traceback (cell lines):"),
    ("robot.to_world('wrist',(1,2))", "Spot (0.1, 0.2, 0.3) from wrist (1, 3)"),
    ("x = 1e309", None), ("for x in ["+"0,"*33+"]: robot.wait(1)", None),
])
def test_no_arbitrary_execution_or_invented_observations(code, output):
    with pytest.raises(Unsupported):
        Decisions(lambda *a: pytest.fail("unexpected motion"), lambda t: None).run(dict(code=code, output=output))


@pytest.mark.parametrize("loss", [dict(speed=.1), dict(grip_change=True), dict(roll=-90),
                                  dict(pitch=45), dict(yaw=60)])
def test_lossy_control_in_merged_pair(loss):
    args = dict(pitch=90., roll=0., yaw=0., speed=None)
    rpcs = [dict(name="goto", args=args.copy(), holding=False) for _ in range(2)]
    rpcs.append(dict(name="gripper", args=dict(opening=0.), holding=True))
    ep = SimpleNamespace(trace=dict(rpcs=rpcs), snapshot_indices=[0, 1],
                         lines=["approach(xyz(450,0,40),dz=100,yaw=0)", 'grasp(xyz(450,0,40),mode="center")'])
    check_translation(ep)
    rpcs[1]["args"].update(loss)
    with pytest.raises(Unsupported):
        check_translation(ep)


def test_summary_has_distinct_denominators():
    row = dict(task="t", seed=0, turns=2, steps=36, actions=1, source_replayed=True,
               transpiled=True, kinematic=True)
    s = summarize([dict(row, stage="verified"), dict(row, stage="source_goal", source_replayed=False),
                   dict(row, stage="physical"), dict(task="b", seed=1, turns=3, stage="reconstruct")])
    assert (s["episodes"], s["reconstructed"], s["transpiled"], s["source_goal"],
            s["source_goal_and_kinematic"], s["physical_attempts"], s["verified"]) == (4, 3, 3, 2, 2, 2, 1)


def test_index_detects_truncated_tail(tmp_path):
    source, target, index = (tmp_path/name for name in ("source", "episodes", "index"))
    with source.open("w") as rows, index.open("w") as entries:
        for row in [*prefixes(), *prefixes(2, 1)]:
            write_row(entries, dict(id=row["id"]))
            if row["id"] != "libero/libero/ep00002/t001":
                write_row(rows, row)
    result = import_file(source, target, "rev", index=index)
    assert result["episodes"] == result["rejected"] == 1
    assert "incomplete episode" in (tmp_path/"episodes.rejects.jsonl").read_text()


def test_dry_run_is_not_an_executed_rpc(monkeypatch):
    import sys

    from async_rua.tools.replay_official import Reconstruction

    monkeypatch.setitem(sys.modules, "rua_harness.kernel.host", SimpleNamespace(Stop=Exception))
    recorder = Reconstruction.__new__(Reconstruction)
    recorder.sim = SimpleNamespace(steps=12, over=False)
    recorder.host = SimpleNamespace(grip_goal=1., dispatch=lambda *a: SimpleNamespace(ok=True))
    recorder.trace = dict(dry_runs=0, snapshots=[], rpcs=[])
    assert recorder.motion("goto", [(0.4, 0., 0.2)], dict(dry_run=True)) == {"ok": True}
    assert recorder.trace == dict(dry_runs=1, snapshots=[], rpcs=[])


def test_physical_replay_requires_same_reset_and_last_action(monkeypatch):
    import sys

    import async_rua.tools.replay_official as replay

    class Stop(Exception):
        pass

    def complete(*args):
        raise Stop

    monkeypatch.setitem(sys.modules, "rua_harness.kernel.host", SimpleNamespace(Stop=Stop))
    monkeypatch.setattr(replay, "_pose", lambda sim: [.4, 0., .1, 0., 0., 0., 1.])
    host = SimpleNamespace(holding=False, dispatch=complete)
    monkeypatch.setattr(replay, "_reset", lambda *a: (host, "start"))
    server = SimpleNamespace(sim=SimpleNamespace(success=True, finger_width=lambda: .08))
    ep = SimpleNamespace(trace=dict(init_state_sha256="wrong", snapshots=[{}]),
                         lines=["move(xyz(450,0,100),yaw=0)"], snapshot_indices=[0])
    with pytest.raises(ValueError, match="initial state"):
        replay.physical_replay(server, ep)
    ep.trace["init_state_sha256"] = "start"
    assert replay.physical_replay(server, ep)
    server.sim.success = False
    assert not replay.physical_replay(server, ep)
    server.sim.success = True
    ep.lines.append("release(w=80)")
    ep.snapshot_indices.append(0)
    assert not replay.physical_replay(server, ep)


def test_terminal_diagnostics_do_not_supply_motion_inputs():
    motions = []
    cells = Decisions(lambda name, args, kw: motions.append(name), lambda x: pytest.fail("invented observation"))
    cells.run(dict(code="""wb = robot.find('wrist', 'basket')
if wb:
    print(robot.measure(wb[0]))
for p in [(1,2),(3,4)]:
    print(robot.to_world('wrist', p))
robot.goto((.41, .03, .12))
""", output=None))
    assert motions == ["goto"]
    for code in ("x=robot.measure('cup')\nrobot.goto(x.center)",
                 "x=robot.find('wrist','cup')\nif x: robot.gripper('close')",
                 "robot.goto(robot.to_world('agentview',(1,2)).xyz)"):
        with pytest.raises(Unsupported):
            cells.run(dict(code=code, output=None))
    assert motions == ["goto"]


def test_mask_query_uses_printed_measurement_only():
    observations = []
    cells = Decisions(None, observations.append)
    cells.run(dict(code="""m=robot.find('agentview','cup')[0]
c=robot.measure(m)
print(c)""", output=THING))
    assert observations == [cells.env["c"]]
    cells.run(dict(code="print(c)", output=THING))
    assert len(observations) == 1
    with pytest.raises(Unsupported, match="Mask count"):
        cells.run(dict(code="ms=robot.find('agentview','cup')\nif ms: print(robot.measure(ms[0]))", output=THING))
    with pytest.raises(Unsupported, match="missing Mask"):
        cells.run(dict(code="robot.measure(robot.find('agentview','plate')[0])", output=THING))


def test_known_exception_prefix_keeps_only_executed_statements():
    motions = []
    cells = Decisions(lambda name, args, kw: motions.append(name), lambda x: None)
    cells.run(dict(code="""robot.wait(2)
robot.goto((.99,.1,.3))
robot.gripper('close')""",
                   output="Traceback (cell lines):\n  line 2:  robot.goto((.99,.1,.3))\nNotExecuted: Move: NOT executed"))
    assert motions == ["wait"]
    with pytest.raises(Unsupported, match="exception"):
        cells.run(dict(code="robot.wait(1)", output="Traceback (cell lines):\n  line 1:  robot.wait(1)\nRuntimeError"))
    assert motions == ["wait"]


def test_precise_waypoints_keep_orientation_and_intermediate_xy():
    from async_rua.scheduler.action_line_parser import parse_action_line
    from async_rua.tools.transpile_trace import transpile_episode

    args = dict(pitch=0, roll=-90, yaw=-90, speed=None)
    rpcs = [dict(name="goto", args=dict(args, xyz=pos), holding=False)
            for pos in [[.41234, -.042, .202], [.413, -.042, .10]]]
    rpcs.append(dict(name="gripper", args=dict(opening=0, width_m=0), holding=True))
    trace = dict(rpcs=rpcs, snapshots=[dict(rpc_index=i, eef_pose=[.42, 0, .1]) for i in range(4)])
    compact = transpile_episode(trace)
    with pytest.raises(Unsupported, match="non-vertical"):
        check_translation(compact)
    exact = transpile_episode(trace, preserve_waypoints=True)
    check_translation(exact)
    assert exact.snapshot_indices == [0, 1, 2]
    first = parse_action_line(exact.lines[0])
    assert first.ref.xyz_mm == (412.34, -42, 202)
    assert first.args["q"] == pytest.approx((-.5, .5, -.5, .5))
    exact.lines[0] = "move(xyz(412.34,-42,202),q=(0,0,0,1))"
    with pytest.raises(Unsupported, match="quaternion"):
        check_translation(exact)


def _soft_stop():
    stop = dict(stalled=True, blocked=False, jammed=False, stretched=False, at_limit=False, err_deg=2)
    args = dict(xyz=[.4, 0., .1], by=[0., 0., -.1], pitch=90., yaw=0., roll=0., speed=None)
    rpc = dict(name="goto", args=args, stop=stop, status="interrupted", start_step=1, end_step=15, holding=True)
    snap = dict(holding=True, pinched_body=3, opening=0., gripper_width=.005)
    return dict(snapshots=[dict(snap, eef_pose=[.4, 0., .2]), dict(snap, eef_pose=[.4, 0., .118])], rpcs=[rpc])


def test_stall_recovery_retargets_achieved_position_without_rewriting_source():
    from async_rua.tools.official_recovery import recover_trace

    raw = _soft_stop()
    fixed = recover_trace(raw)
    assert raw == _soft_stop()
    rpc, = fixed["rpcs"]
    assert rpc["status"] == "ok" and rpc["source_status"] == "interrupted"
    assert rpc["args"]["xyz"] == [.4, 0., .118] and "by" not in rpc["args"]
    assert rpc["source_args"] == raw["rpcs"][0]["args"]
    assert fixed["adjustments"][0]["distance_m"] == pytest.approx(.018)


@pytest.mark.parametrize("stop", [dict(jammed=True), dict(blocked=True), dict(stretched=True),
                                  dict(at_limit=True), dict(stalled=False), dict(err_deg=3.01)])
def test_stall_recovery_does_not_discard_protective_stops(stop):
    from async_rua.tools.official_recovery import recover_trace

    raw = _soft_stop()
    raw["rpcs"][0]["stop"].update(stop)
    assert not recover_trace(raw)["adjustments"]
    raw = _soft_stop()
    raw["snapshots"][1]["eef_pose"][2] = .121
    assert not recover_trace(raw)["adjustments"]


@pytest.mark.parametrize("width,opening,body,allowed", [
    (.0035, 0., 3, True), (.00339, 0., 3, False), (.0035, 0., 5, False),
    (.0035, .1, 3, False), (.0035, 0., None, False), (.078, 0., 3, False),
])
def test_thin_contact_requires_an_existing_grasp_and_the_same_body(width, opening, body, allowed):
    from async_rua.tools.official_recovery import recover_trace

    raw = _soft_stop()
    raw["rpcs"][0].update(status="completed", holding=False)
    raw["snapshots"][1].update(gripper_width=width, opening=opening, holding=False, pinched_body=body)
    fixed = recover_trace(raw)
    assert fixed["rpcs"][0]["holding"] is allowed
    assert fixed["snapshots"][1]["holding"] is allowed
    raw["snapshots"][0]["holding"] = False
    assert not recover_trace(raw)["adjustments"]


def test_pad_evidence_excludes_static_and_unilateral_contacts(monkeypatch):
    import sys

    import numpy as np

    from async_rua.tools.official_recovery import pinched_body

    monkeypatch.setitem(sys.modules, "rua_harness.benches.arm", SimpleNamespace(PANDA_PADS=("a", "b")))
    model = SimpleNamespace(geom=lambda name: SimpleNamespace(id="ab".index(name)),
                            geom_bodyid=np.array([1, 2, 3, 3, 4, 5]), body_dofnum=[0, 1, 1, 6, 0, 6])
    sim = SimpleNamespace(model=model, data=SimpleNamespace(contact=[]))

    def contact(a, b, dist=-1e-4):
        return SimpleNamespace(geom1=a, geom2=b, dist=dist)

    sim.data.contact = [contact(2, 0), contact(1, 5), contact(1, 3, .0001), contact(4, 0), contact(4, 1)]
    assert pinched_body(sim) is None
    sim.data.contact.append(contact(1, 3))
    assert pinched_body(sim) == 3


def test_final_adjusted_grasp_must_still_have_contact(monkeypatch):
    import sys

    import async_rua.tools.replay_official as replay

    class Stop(Exception):
        pass

    monkeypatch.setitem(sys.modules, "rua_harness.kernel.host", SimpleNamespace(Stop=Stop))
    monkeypatch.setattr(replay, "_pose", lambda sim: [.4, 0., .1, 0., 0., 0., 1.])
    host = SimpleNamespace(holding=False, grip_goal=0.)
    monkeypatch.setattr(replay, "_reset", lambda *a: (host, "start"))
    sim = SimpleNamespace(success=True, finger_width=lambda: .0037, body=3)

    def dispatch(host, cmd):
        host.holding = cmd.name == "grasp"
        if cmd.name == "move_to":
            sim.body = sim.after
            raise Stop

    monkeypatch.setattr(replay, "_execute_line", dispatch)
    monkeypatch.setattr(replay, "pinched_body", lambda sim: sim.body)
    server = SimpleNamespace(sim=sim)
    ep = SimpleNamespace(trace=dict(init_state_sha256="start",
                                    snapshots=[{}, {"holding": True}, {"holding": True}],
                                    adjustments=[dict(index=1, kind="bilateral_contact")]),
                         lines=["grasp(here,w=0)", "move(xyz(445,0,120),yaw=0)"], snapshot_indices=[0, 1])
    sim.after = 3
    assert replay.physical_replay(server, ep)
    sim.after = None
    with pytest.raises(Unsupported, match="contact lost"):
        replay.physical_replay(server, ep)


def test_fractional_mm_targets_roundtrip_without_truncation():
    from async_rua.scheduler.action_line_parser import parse_action_line
    from async_rua.tools.transpile_trace import transpile_episode

    xyz = [.6083520925902891, .15840373672814076, .13184636476701506]
    rpc = dict(name="goto", args=dict(xyz=xyz, pitch=90, yaw=0, roll=0))
    ep = transpile_episode(dict(snapshots=[dict(rpc_index=0)], rpcs=[rpc]), preserve_waypoints=True)
    assert [v/1000 for v in parse_action_line(ep.lines[0]).ref.xyz_mm] == xyz
