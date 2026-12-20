"""Offline tests for repaired paths and observed recovery turns."""
import copy
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

from async_rua.tools import official_corrections as corrections
from async_rua.tools.import_official import SOURCE
from async_rua.tools.official_cells import Decisions, Unsupported
from async_rua.tools.official_recovery import plan_repair, run_repair
from async_rua.tools.train_qlora_v3 import build_assistant_loss_mask, validate_pack

THING = ("Thing#1 'black bowl'  center (0.6, 0.3, 0.01)  top 0.060  "
         "size 0.067×0.066×0.060 round  grip_yaw any")


def test_printed_center_requires_consistent_grasp_and_does_not_create_a_track():
    observations = []
    cells = Decisions(None, observations.append)
    first = dict(code="bowl=robot.measure('black bowl')", output=THING)
    cells.run(first)
    code = """bowl=robot.things[0] if False else robot.measure(bowl)
bc=np.array(bowl.center)
pick=(bc[0]-0.039,bc[1],0.024)
print('bowl center',bc,'grasp',pick)"""
    turn = dict(code=code, output="bowl center [0.6661 0.3214 0.0159] grasp (0.6271, 0.3214, 0.024)")
    with pytest.raises(Unsupported, match="missing Thing"):
        cells.run(turn)
    cells.run(turn, recover_missing=True)
    assert cells.env["pick"] == pytest.approx((.6271, .3214, .024))
    assert "bowl" not in cells.env and len(observations) == 1
    cells.run(first)
    with pytest.raises(Unsupported, match="grasp mismatch"):
        cells.run(dict(turn, output=turn["output"].replace("0.6271", "0.5271")), recover_missing=True)
    cells.run(first)
    with pytest.raises(Unsupported, match="missing Thing"):
        cells.run(dict(turn, output=turn["output"].replace("bowl", "cup")), recover_missing=True)


@pytest.mark.parametrize("use", ["robot.goto(x.center)", "if x: robot.wait(1)", "robot.goto(x)", "x=1"])
def test_missing_label_cannot_use_stale_data(use):
    observed = []
    cells = Decisions(lambda *a: pytest.fail("unexpected motion"), observed.append)
    cells.run(dict(code="x=robot.measure('black bowl')", output=THING))
    cells.run(dict(code="x=robot.measure('black bowl')", output="reply 2"), recover_missing=True)
    assert "x" not in cells.env and len(observed) == 1
    with pytest.raises(Unsupported):
        cells.run(dict(code=use, output=""), recover_missing=True)
    cells.run(dict(code="if True:\n x=robot.measure(x)\n print(x)", output=THING.replace("#1", "#3")),
              recover_missing=True)
    assert cells.env["x"]["id"] == "3" and not cells.pending and len(observed) == 2


def test_missing_label_rejects_ambiguous_or_absent_measurement():
    for output in (None, THING+"\n"+THING):
        cells = Decisions(None, lambda t: pytest.fail("guessed measurement"))
        cells.run(dict(code="x=robot.measure('black bowl')", output="reply"), recover_missing=True)
        with pytest.raises(Unsupported):
            cells.run(dict(code="x=robot.measure(x)\nrobot.goto(x.center)", output=output), recover_missing=True)
    with pytest.raises(Unsupported):
        Decisions(None, None).run(dict(code="robot.measure('cup')", output=None), recover_missing=True)


def _raw():
    stop = dict(stalled=True, blocked=False, jammed=False, stretched=False, at_limit=False, err_deg=.5)
    a = dict(xyz=[.4, 0, .1], yaw=0, pitch=90, roll=0, grip=None, speed=None)
    failed = dict(name="goto", args=a, turn=2, start_step=1, end_step=7, status="interrupted",
                  stop=stop, holding=True)
    release = dict(name="gripper", args=dict(opening=.8, width_m=.064), turn=3,
                   start_step=7, end_step=11, status="completed", holding=False)
    snaps = [dict(eef_pose=[.4, 0., z, 0., 0., 0., 1.], step=step, holding=step < 11,
                  gripper_width=.04, opening=0., pinched_body=12345)
             for step, z in ((1, .25), (7, .135), (11, .136))]
    return dict(rpcs=[failed, release], snapshots=snaps, source_success=True, success=True, source=SOURCE,
                split="eval", source_recoveries=[], revision="test", init_state_sha256="0"*64,
                source_sha256="1"*64, task_id="libero_10_object_t0", suite="libero_10_object",
                episode_id="libero/libero/ep00123", seed=0, instruction="put food into basket",
                frame_source="local_simulator")


def test_separate_release_candidates_and_observed_recovery():
    trace = _raw()
    actions, edits = plan_repair(trace)
    assert edits[0]["kind"] == "retarget_release" and actions[0][2][0][-1] == .135
    assert corrections.correction_pair(trace, 0) == ("move(xyz(400,0,100),yaw=0)", "release(w=64)")
    assert trace == _raw()
    trace["rpcs"][0]["stop"].update(stalled=False, blocked=True)
    actions, edits = plan_repair(trace)
    assert edits[0]["kind"] == "clearance_release" and actions[0][2][0][-1] == .171
    trace["rpcs"].append(dict(trace["rpcs"][0], status="completed", args=dict(
        trace["rpcs"][0]["args"], xyz=[.4, 0., .25])))
    trace["snapshots"].append(dict(trace["snapshots"][-1]))
    actions, edits = plan_repair(trace)
    assert len(actions) == 2 and edits[-1]["kind"] == "omit_final_retreat"


@pytest.mark.parametrize("flag", ["jammed", "stretched", "at_limit"])
def test_protective_stop_never_becomes_recovery(flag):
    trace = _raw()
    trace["rpcs"][0]["stop"][flag] = True
    assert plan_repair(trace) is None
    with pytest.raises(Unsupported):
        corrections.correction_pair(trace, 0)


def test_skip_only_when_followed_by_an_absolute_reorientation():
    trace = _raw()
    first, second = trace["rpcs"]
    second.update(name="goto", args=dict(first["args"], pitch=75), holding=True)
    trace["snapshots"][-1]["holding"] = True
    actions, edits = plan_repair(trace)
    assert len(actions) == 1 and actions[0][0] == 1 and actions[0][3]["pitch"] == 75
    assert edits == [dict(index=0, kind="skip_before_reorientation")]
    assert "q=" in corrections.correction_pair(trace, 0)[1]
    second["args"]["by"] = [0, 0, .1]
    assert plan_repair(trace) is None
    second["status"] = "interrupted"
    with pytest.raises(Unsupported):
        corrections.correction_pair(trace, 0)


def test_split_open_and_prove_redundant_close(monkeypatch):
    trace = _raw()
    trace["rpcs"].pop()
    rpc, = trace["rpcs"]
    rpc.update(status="completed", holding=False)
    rpc["args"].update(grip=1., grip_change=True)
    actions, edits = plan_repair(trace)
    assert [a[1] for a in actions] == ["gripper", "goto"]
    assert actions[1][-1]["grip"] is None
    for change in (dict(speed=.1), dict(grip=.32), dict(grip=0)):
        rpc["args"].update(speed=None, grip=1.)
        rpc["args"].update(change)
        assert plan_repair(trace) is None
    rpc["args"].pop("grip_change")
    rpc.update(holding=None)
    plan = plan_repair(trace)
    assert plan[1][0]["kind"] == "omit_redundant_close"
    monkeypatch.setitem(sys.modules, "rua_harness.kernel.host", SimpleNamespace(Stop=Exception))
    rec = SimpleNamespace(trace=dict(init_state_sha256="0"*64), host=SimpleNamespace(grip_goal=0., holding=False))
    with pytest.raises(Unsupported, match="confirmed grasp"):
        run_repair(rec, trace, plan)


def test_observed_recovery_mask_and_feedback(tmp_path):
    trace = _raw()
    for i, snap in enumerate(trace["snapshots"][:2]):
        path = tmp_path/f"{i}.jpg"
        Image.new("RGB", (384, 384), ("red", "blue")[i]).save(path)
        snap["frames"] = dict(wrist=str(path), agentview=str(path))
    lines = corrections.correction_pair(trace, 0)
    row = corrections.recovery_pack(trace, 0, lines)
    assert row["loss_mask"] == [0]*6+[1, 0]
    assert row["parent_physics_verified"] is False and row["recovery_verified"]
    messages = row["messages"]
    assert messages[2]["content"][1] != messages[5]["content"][1]
    feedback = messages[5]["content"][0]["text"]
    assert "reason=stalled" in feedback and "holding=1" in feedback and "135" in feedback
    assert "pinched_body" not in feedback and "release" not in feedback
    with pytest.raises(ValueError, match="held-out"):
        validate_pack(row)
    with pytest.raises(ValueError, match="mask"):
        validate_pack(dict(row, loss_mask=[0, 0, 0, 1, 0, 0, 1, 0]), train=False)
    with pytest.raises(ValueError, match="unmasked"):
        validate_pack(dict(row, augmentation="other"), train=False)
    with pytest.raises(ValueError):
        validate_pack(dict(row, recovery_verified=False), train=False)
    vocab = {"<|im_end|>": [99], lines[0]: [17, 18], lines[1]: [21]}
    ids = []
    for msg in messages:
        ids.extend([0, *(vocab[msg["content"]] if msg["role"] == "assistant" else [5]), 99])
    labels = build_assistant_loss_mask(ids, messages, vocab.__getitem__, row["loss_mask"])
    assert [n for n in labels if n != -100] == [21, 99]
    ids[ids.index(17)] = 20
    with pytest.raises(ValueError, match="align"):
        build_assistant_loss_mask(ids, messages, vocab.__getitem__, row["loss_mask"])


def test_corrective_replay_rejects_wrong_failure_or_state(monkeypatch):
    class Stop(Exception):
        pass

    monkeypatch.setitem(sys.modules, "rua_harness.kernel.host", SimpleNamespace(Stop=Stop))
    trace = _raw()
    lines = corrections.correction_pair(trace, 0)
    sim = SimpleNamespace(success=False, finger_width=lambda: .04)
    host = SimpleNamespace(holding=True)
    monkeypatch.setattr(corrections, "_reset", lambda *_: (host, trace["init_state_sha256"]))
    monkeypatch.setattr(corrections, "bind_line", lambda sim, line, *_: line)
    monkeypatch.setattr(corrections, "_pose", lambda sim: sim.pose)

    def dispatch(host, line):
        if line == lines[0]:
            sim.steps, sim.pose = 7, trace["snapshots"][1]["eef_pose"]
            host.log(dict(kind="goto", result=stop))
            raise corrections.NoRetry("translated motion interrupted")
        sim.steps, sim.pose = 11, trace["snapshots"][2]["eef_pose"]
        host.holding, sim.success = False, True
        raise Stop

    monkeypatch.setattr(corrections, "_execute_line", dispatch)
    stop = copy.deepcopy(trace["rpcs"][0]["stop"])
    server = SimpleNamespace(sim=sim)
    stop["blocked"] = True
    with pytest.raises(Unsupported, match="stop reason"):
        corrections.verify_pair(server, trace, 0, lines)
    stop["blocked"] = False
    corrections.verify_pair(server, trace, 0, lines)
    host.holding = False
    with pytest.raises(Unsupported, match="state mismatch"):
        corrections.verify_pair(server, trace, 0, lines)
