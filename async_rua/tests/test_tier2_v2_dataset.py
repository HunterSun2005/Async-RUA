"""Offline tests only. No simulator reset or network access."""
import hashlib
import json
import math
from dataclasses import asdict, replace

import numpy as np
import pytest

from async_rua.contracts.mocks import MockRobotHAL
from async_rua.contracts.types import CameraCalibration, RGBDFrame, SceneObject
from async_rua.contracts.types_v3 import PlanSegment
from async_rua.perception_daemon.affordance import compute_affordances
from async_rua.perception_daemon.segmenters import Detection2D
from async_rua.scheduler.action_line_parser import parse_action_line, parse_action_lines
from async_rua.scheduler.streaming_engine import LateBinder
from async_rua.tests.test_official_export import _audit, _ep, _meta
from async_rua.tools import export_official, read_jsonl, reannotate_v2 as v2, scene_objects, write_row
from async_rua.tools.augment_async import _eligible, augment_episode
from async_rua.tools.import_official import V2_SFT_DATASET
from async_rua.tools.official_corrections import correction_pair, recovery_pack
from async_rua.tools.train_qlora_v3 import validate_pack
from async_rua.tools.transpile_trace import transpile_episode


def _obj(i, label, x):
    obj = SceneObject(str(i), label, (x, 0, .05), (0, 0, 0, 1), (.05, .05, .04), 1., 0, "tracked")
    return asdict(compute_affordances(obj, f"o{i}"))


def _goto(x, z, holding=False, pitch=90):
    return dict(name="goto", turn=1, holding=holding, status="completed",
                args=dict(xyz=[x, 0, z], yaw=12, pitch=pitch, roll=0, speed=None, grip=None))


def _trace(tmp_path, encoding="compact"):
    ep = _ep(tmp_path)
    ep.update(encoding=encoding, rpcs=[
        _goto(.4, .15), _goto(.4, .07),
        dict(name="gripper", turn=1, args=dict(opening=0), holding=True),
        _goto(.55, .18, True), _goto(.55, .08, True),
        dict(name="gripper", turn=1, args=dict(opening=1), holding=False)])
    ep["snapshots"] = [dict(ep["snapshots"][0], step=i, rpc_index=i, holding=3 <= i <= 5,
                            eef_pose=[x, 0, z, 0, 0, 0, 1]) for i, (x, z) in enumerate(
        [(.38, .2), (.4, .15), (.4, .07), (.4, .07), (.55, .18), (.55, .08), (.55, .08)])]
    ep["snapshots"][0]["objects"] = [_obj(1, "cube", .4), _obj(2, "plate", .55), _obj(3, "at (3, 4)", .3)]
    return ep


def _cache(ep):
    return dict(episode_id=ep["episode_id"], init_state_sha256=ep["init_state_sha256"],
                sam3_objects=[dict(_obj(1, "cube", .4), id_conf=.83, conf=.83)],
                obj_pixels={"o1": [10, 20]}, rpc_pixel_hits={})


def _bind(line, snap):
    a = parse_action_line(line)
    seg = PlanSegment("s1", "p1", 1, 0, a.name, a.tier, a.ref, a.args)
    state = replace(MockRobotHAL().get_state(), eef_pose=snap["eef_pose"])
    target = LateBinder(scene_objects(snap), clock_ns=lambda: 0).bind(seg, state)
    x, y, z = target.xyz_m
    return x, y, z+a.args.get("dz", 0)/1000


@pytest.mark.parametrize("encoding", ["compact", "waypoints"])
def test_persistent_scene_roundtrip(tmp_path, encoding):
    ep = _trace(tmp_path, encoding)
    if encoding == "waypoints":
        ep["rpcs"][3]["args"]["pitch"] = 65
    view = v2.reground_episode_v2(ep, _cache(ep))
    assert not ep["snapshots"][1]["objects"]
    scenes = [scene_objects(s) for s in view["snapshots"]]
    for i, scene in enumerate(scenes):
        assert [o.label for o in scene] == ["cube", "plate"]
        assert scene[0].id_conf == .83 and .55 <= scene[1].id_conf <= .92
        assert all(10 <= o.age_ms <= 45 for o in scene)
        assert scene[0].status == ("held" if 3 <= i <= 5 else "tracked")
        if i >= 3:
            assert list(scene[0].pos_xyz) == ep["snapshots"][i]["eef_pose"][:3]
    assert scenes[-1][0].anchors["top"][2] == pytest.approx(.10)
    assert all(parse_action_lines(turn) for turn in view["turns"])
    assert "xyz(" not in "".join(view["lines"])
    if encoding == "compact":
        assert [parse_action_line(l).name for l in view["lines"]] == ["approach", "grasp", "carry", "place"]
    else:
        assert "yaw=120" in view["lines"][0] and "q=(" in view["lines"][3]
    for line, s in zip(view["lines"], view["snapshot_indices"]):
        if ep["rpcs"][s]["name"] == "goto":
            assert math.dist(_bind(line, view["snapshots"][s]), ep["rpcs"][s]["args"]["xyz"]) <= .002


def test_empty_and_pixel_fallback(tmp_path):
    ep = _trace(tmp_path, "waypoints")
    ep["snapshots"][0]["objects"] = []
    hit = dict(u=97, v=35, xy_err_mm=15, dz_mm=15)
    view = v2.reground_episode_v2(ep, dict(rpc_pixel_hits={"0": hit, "1": dict(hit, dz_mm=16)}))
    assert view["lines"][:2] == ["move(px(agentview,97,35,f=0),yaw=120)", "move(here,off=(0,0,-80),yaw=120)"]
    assert view["lines"][3] == "move(here,off=(150,0,110),yaw=120)"
    empty = v2.reground_episode_v2(dict(ep, encoding="compact"), None)
    assert len(empty["lines"]) == 6 and "grasp(here,w=0)" in empty["lines"]
    for kind in ("longtail_robustness", "heartbeat_keep", "flush_recovery"):
        for variant in (1, 2):
            row = augment_episode(view, kind, variant=variant)
            validate_pack(row, train=False)
            assert "xyz(" not in _answers(row)


def test_corrections(tmp_path):
    ep = _trace(tmp_path)
    raw = v2.persistent_scene(ep, _cache(ep))
    a = "move(xyz(400,0,70),yaw=120)"
    for b in ("move(xyz(401,0,70),yaw=120)", "move(xyz(400,0,70),q=(0.0,0.0,0.0,1.0))", "release(w=70)"):
        first, second = v2.reground_correction_lines_v2(raw, 0, (a, b))
        assert "xyz(" not in first+second and first != second
        assert parse_action_line(first).args["yaw"] == 120
        assert parse_action_line(second).args == parse_action_line(b).args


def _answers(row):
    return "\n".join(m["content"] for m in row["messages"] if m["role"] == "assistant")


@pytest.mark.parametrize("kind,variant,expected", [
    ("px_missing_target", 0, "approach(px(agentview,10,20,f=0),dz=80,yaw=120)"),
    ("probe_missing_target", 0, 'probe(q="cube")'),
    ("probe_missing_target", 1, 'probe(px(agentview,10,20,f=0),q="cube")')])
def test_masked_slices(tmp_path, kind, variant, expected):
    ep = _trace(tmp_path)
    cache = _cache(ep)
    cache["sam3_objects"].append(_obj(2, "plate", .3))
    view = v2.reground_episode_v2(ep, cache)
    actions = [parse_action_line(l) for l in view["lines"]]
    assert kind not in _eligible(actions) and kind in _eligible(actions, ep=view, include_v2=True)
    row = augment_episode(view, kind, variant=variant)
    validate_pack(row, train=False)
    assert row["turns"][0]["vision_tier"] == "S2"
    assert expected in _answers(row) and "xyz(" not in _answers(row)
    for m in row["messages"][1:3]:
        assert "o1" not in m["content"][0]["text"]
    if kind == "probe_missing_target":
        delta = row["messages"][5]["content"][0]["text"]
        assert "probe discovered o1" in delta and "o1 cube" in delta
    else:
        assert "o1" not in _answers(row) and 'grasp(px(agentview,10,20,f=0),mode="center")' in _answers(row)


def _write(path, rows):
    with path.open("w") as stream:
        for row in rows:
            write_row(stream, row)


def test_cache_resume_real_geometry(tmp_path, monkeypatch):
    pose = np.eye(4)
    pose[2, 3] = 1
    cal = CameraCalibration("agentview", 64, 64, 64, 64, 32, 32, pose.tolist())
    frame = RGBDFrame("agentview", 0, np.zeros((64, 64, 3), np.uint8), np.ones((64, 64)), b"", cal,
                      robot_mask=np.zeros((64, 64), bool))
    mask = np.zeros((64, 64), bool)
    mask[25:40, 25:40] = True
    calls = []

    def segment(self, frame, *, expected_labels):
        assert self.prompt_fallback
        calls.append(expected_labels)
        return [Detection2D("cube", mask, .85, (.1, .2, .3), area=225)]

    monkeypatch.setattr(v2, "_initial_frame", lambda ep: frame)
    monkeypatch.setattr(v2.Sam3Segmenter, "segment", segment)
    source, out = tmp_path/"in", tmp_path/"out"
    _write(source, [dict(_meta(i), snapshots=[dict(eef_pose=[0, 0, 0])], rpcs=[_goto(0, 0)]) for i in range(2)])
    assert v2.build_sam3_v2_cache(source, out, limit=1)["written"] == 1
    assert v2.build_sam3_v2_cache(source, out)["written"] == 1
    assert len(calls) == 2
    first, second = read_jsonl(out)
    assert first["episode_id"] != second["episode_id"]
    assert first["rpc_pixel_hits"]["0"]["bp_xyz"] == [0, 0, 0]
    assert first["sam3_objects"][0]["label"] == "cube"
    assert first["obj_pixels"]["o1"] == [194, 194]
    frame.robot_mask[32, 32] = True
    assert v2._pixel_hit(frame, (0, 0, 0)) is None
    frame.robot_mask[:] = False
    frame.depth[31, 31] += .03
    assert v2._pixel_hit(frame, (0, 0, 0)) is None


def test_export(tmp_path, monkeypatch):
    source, index, cache = (tmp_path/name for name in ("source", "index", "cache"))
    episodes, reports, corrections, audit = [], [], [], []
    for i in range(3):
        ep = dict(_trace(tmp_path, "waypoints"), **_meta(i), decisions=[{}])
        ep = transpile_episode(ep, preserve_waypoints=True, verify_replay=True).to_dict()
        assert ep["replay_verified"], ep["error"]
        episodes.append(ep)
        folder = tmp_path/str(i)
        folder.mkdir()
        _write(folder/"verified.jsonl", [ep])
        reports.append(dict(ep, stage="verified", physical=True, directory=str(i), task=ep["task_id"], reason=""))
        raw = dict(ep, frame_source="mock", rpcs=[
            dict(_goto(.4, .13), status="interrupted", start_step=0, end_step=1,
                 stop=dict(blocked=True, stalled=False, jammed=False, stretched=False, at_limit=False, err_deg=0)),
            dict(_goto(.4, .14), turn=2, start_step=1, end_step=2)])
        _write(folder/"raw.jsonl", [raw])
        lines = correction_pair(raw, 0)
        corrections.append(recovery_pack(raw, 0, lines))
        audit.append(dict(episode_id=ep["episode_id"], index=0, verified=True, steps=[0, 1, 2], lines=lines))
    _write(source, episodes)
    _write(index, [dict(id=e["episode_id"]+"/t000") for e in episodes])
    _write(cache, [_cache(e) for e in episodes])
    _write(tmp_path/"audit.jsonl", reports)
    _write(tmp_path/"verified.jsonl", episodes)
    _write(tmp_path/"corrections.jsonl", corrections)
    (tmp_path/"corrections.jsonl.stats.json").write_text(json.dumps(dict(audit=audit, verified=len(audit))))
    (tmp_path/"input.json").write_text(json.dumps(dict(mode="p0", sha256=hashlib.sha256(source.read_bytes()).hexdigest())))
    for name in ("tokenizer.json", "chat_template.jinja"):
        (tmp_path/name).write_text("")
    monkeypatch.setattr(export_official, "_token_auditor", lambda model: _audit)
    out = tmp_path/"result"
    export_official.export(tmp_path, source, index, out, tmp_path, no_xyz=True, v2_slices=True,
                           sam3_v2_cache=cache, async_aug_per_episode=7)
    manifest = json.loads((out/"manifest.json").read_text())
    assert manifest["dataset"] == V2_SFT_DATASET
    assignments = export_official.partition(episodes, corrections={e["episode_id"]: [1] for e in episodes})
    for split, stats in manifest["splits"].items():
        refs = stats["ref_breakdown"]
        assert refs["xyz"] == 0 and refs["px"] > 0 and refs["probe_calls"] > 0
        assert stats["observed_recovery"] > 0
        for row in read_jsonl(out/f"{split}.jsonl"):
            assert assignments[row["episode_id"]] == split
            assert "xyz(" not in _answers(row)
            validate_pack(row, train=split == "train", official_sft=True)


def test_initial_frame_checks_digest_and_closes(monkeypatch):
    from rua_harness.benches.libero import server

    closed = []
    state = [1., 2., 3.]

    class FakeServer:
        init_states = [state]

        def open(self, task, seed, profile):
            assert (task, seed, profile) == ("libero_goal_swap_t0", 0, "libero")
            self.sim = self
            return {"facts": {"init_state": 0}}

        def observe(self, cams, robot_mask):
            assert cams == ["agentview"] and robot_mask is True
            return dict(cameras=dict(agentview=dict(width=4, height=4, focal=5, pose=np.eye(4))),
                        images=dict(agentview=np.zeros((4, 4, 3), np.uint8)),
                        depth=dict(agentview=np.ones((4, 4))), robot=dict(agentview=np.zeros((4, 4), bool)))

        def op_close(self):
            closed.append(True)

    monkeypatch.setattr(server, "Server", FakeServer)
    with pytest.raises(ValueError, match="initial state mismatch"):
        v2._initial_frame(_meta())
    digest = hashlib.sha256(np.asarray(state, dtype="<f8").tobytes()).hexdigest()
    frame = v2._initial_frame(dict(_meta(), init_state_sha256=digest))
    assert frame.calibration.fx == 5 and frame.frame_seq == 0
    assert len(closed) == 2


def test_relative_correction_same_delta(tmp_path):
    raw = _trace(tmp_path)
    raw["snapshots"][0]["objects"] = []
    a, b = v2.reground_correction_lines_v2(raw, 0, [
        "move(xyz(480,0,200),yaw=120)", "move(xyz(500,0,150),yaw=120)"])
    assert a != b and "xyz(" not in a+b
    assert _bind(a, raw["snapshots"][0]) == pytest.approx((.48, 0, .2))
    assert _bind(b, raw["snapshots"][1]) == pytest.approx((.5, 0, .15))


def test_pixel_offset_and_rpc_eligibility(tmp_path):
    ep = _trace(tmp_path, "waypoints")
    view = v2.reground_episode_v2(ep, _cache(ep))
    row = augment_episode(view, "px_missing_target")
    first = parse_action_line(_answers(row).splitlines()[0])
    assert first.ref.kind == "pixel" and first.args == dict(off=(0, 0, 80), yaw=120)
    hit = dict(u=70, v=92, xy_err_mm=2, dz_mm=0)
    view = v2.reground_episode_v2(ep, dict(rpc_pixel_hits={"1": hit}))
    assert "px(agentview,70,92,f=0)" in _answers(augment_episode(view, "px_missing_target"))
