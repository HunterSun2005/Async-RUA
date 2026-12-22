"""Offline v2.5 dataset tests. Exercise real binding, message rendering and export gates."""
from __future__ import annotations

import copy
import json
import re
from types import SimpleNamespace

import pytest

from async_rua.scheduler.action_line_parser import parse_action_line
from async_rua.tests.test_official_export import _audit
from async_rua.tests.test_tier2_v2_dataset import _answers, _cache, _goto, _obj, _trace, _write
from async_rua.tools import export_official as export, replay_official as replay, scene_objects
from async_rua.tools.augment_async import (
    RATIOS_V2, _eligible, _missing_classes, _pixel_line, augment_episode, canonical_turns,
)
from async_rua.tools.eval_gates_v3 import evaluate_g0
from async_rua.tools.import_official import V2_SFT_DATASET, V25_SFT_DATASET
from async_rua.tools.reannotate_v2 import (
    persistent_scene_v25, reground_episode_v25, resolve_ref_v25, verify_reground_geometry,
)
from async_rua.tools.train_qlora_v3 import validate_pack


@pytest.fixture
def parent(tmp_path):
    return _trace(tmp_path, "waypoints")


@pytest.fixture
def view(parent):
    cache = _cache(parent)
    cache["rpc_pixel_hits"]["1"] = dict(u=101, v=79, xy_err_mm=3, dz_mm=0, bp_xyz=[.4, 0, .07])
    return reground_episode_v25(parent, cache)


def _text(message):
    content = message["content"]
    return content if isinstance(content, str) else content[0]["text"]


def _path(view, seed=0):
    row, = export.clean_packs(view, _audit, 6000, profile="v25", seed=seed)
    return row


def _supervised(row):
    return [_text(m) for m, learn in zip(row["messages"], row["loss_mask"], strict=True) if learn]


def test_scene_all_snapshots_rigid_and_deterministic(parent):
    cache = _cache(parent)
    cache["sam3_objects"].append(_obj(8, "stove", .425))
    later = _obj(1, "book", .73)
    later["obj_id"] = "book"
    parent["snapshots"][4]["objects"] = [later]
    parent["snapshots"][5]["objects"] = [later]
    parent["snapshots"][3]["eef_pose"][0] = .43  # Closer to the stove than the GT-matched cube.
    original = copy.deepcopy(parent)
    scene = persistent_scene_v25(parent, cache)
    assert scene == persistent_scene_v25(parent, cache, seed=99)
    assert parent == original
    tables = [{o.label: o for o in scene_objects(s)} for s in scene["snapshots"]]
    for objects in tables:
        assert set(objects) == {"cube", "plate", "book", "stove"}
        assert len({o.short_id for o in objects.values()}) == 4
        assert objects["book"].id_conf == objects["book"].conf == .80
        assert objects["cube"].id_conf == .83
        assert objects["stove"].status == "tracked"
    assert tables[3]["cube"].status == "held"
    assert tables[4]["cube"].pos_xyz == pytest.approx((.52, 0, .16))
    assert tables[4]["cube"].anchors["top"] == pytest.approx((.52, 0, .18))
    assert tables[-1]["cube"].status == "tracked"
    assert tables[-1]["cube"].pos_xyz == pytest.approx((.52, 0, .06))
    assert "front_of:o1" in tables[0]["plate"].relations
    with pytest.raises(ValueError, match="mismatch"):
        persistent_scene_v25(parent, dict(cache, episode_id="wrong"))


@pytest.mark.parametrize("motion", ["move", "approach", "grasp", "arc", "carry", "place"])
def test_bounded_ref_no_fallthrough(motion):
    objects = [_obj(1, "cube", 0)]
    radius = .14 if motion in ("carry", "place") else .15 if motion == "move" else .08
    point = (radius+.0001, 0, .07)
    assert resolve_ref_v25((radius, 0, .07), objects, motion=motion)
    assert resolve_ref_v25(point, objects, motion=motion) is None
    hit = dict(u=25, v=92, xy_err_mm=15, dz_mm=-15)
    assert resolve_ref_v25(point, objects, motion=motion, pixel_hit=hit) == ("px(agentview,25,92)", 0)
    limit = 20 if motion in ("grasp", "approach") else 15
    assert resolve_ref_v25(point, objects, motion=motion, pixel_hit=dict(hit, xy_err_mm=limit+1)) is None
    deep = resolve_ref_v25(point, objects, motion=motion, pixel_hit=dict(hit, dz_mm=16))
    assert bool(deep) == (motion != "move")


def test_roles_quantization_and_surface_clearance():
    objects = [_obj(1, "cube", 0), _obj(2, "stove", .03)]
    assert resolve_ref_v25((.02, 0, .07), objects, role_oid="o1") == ("o1.top", 0)
    assert resolve_ref_v25((.033, -.011, .077), objects, role_oid="o1") == ("o1.top+(35,-10,5)", 0)
    assert resolve_ref_v25((.033, 0, .07), objects, role_oid="o1", offset_quant_mm=1)[0] == "o1.top+(33,0,0)"
    assert resolve_ref_v25((.09, 0, .07), objects, role_oid="o1") == ("o1.top+(90,0,0)", 0)
    assert resolve_ref_v25((.151, 0, .07), objects, role_oid="o1") is None
    assert resolve_ref_v25((0, 0, .064), objects, motion="place") == ("o1.center", 14)
    assert resolve_ref_v25((0, 0, .01), objects, motion="place")[1] == 0
    assert resolve_ref_v25((.04, 0, .9), objects[:1], motion="carry") == ("o1.top+(40,0,0)", 830)


def test_waypoint_fold_and_geometry(view, parent):
    assert view["lines"] == ["approach(o1.top,dz=80,yaw=120)", 'grasp(o1.top,mode="center")',
                             "carry(o2.top,dz=110)", "place(o2.top,dz=10)"]
    assert view["snapshot_indices"] == [0, 1, 3, 4]
    audit = view["geometry_audit"]
    assert audit["needs_physics_replay"] and audit["max_err_m"] < 1e-9
    assert audit["p90_err_m"] < 1e-9 and not audit["unbound_indices"]
    view["lines"][-1] = "place(o2.top,dz=41)"
    assert verify_reground_geometry(view)["max_grasp_place_err_m"] == pytest.approx(.031)
    parent["rpcs"][4]["args"]["xyz"][2] = .04
    low = reground_episode_v25(parent, _cache(parent))
    assert low["lines"][-1] == "place(o2.top,dz=0)"
    assert low["geometry_audit"]["max_grasp_place_err_m"] == pytest.approx(.03)
    assert low["geometry_audit"]["needs_physics_replay"]
    deeper = reground_episode_v25(parent, _cache(parent), ladder_level="L1")
    assert deeper["lines"][-1] == "place(o2.center,dz=0)"
    assert deeper["geometry_audit"]["max_grasp_place_err_m"] == pytest.approx(.01)


@pytest.mark.parametrize("explicit", [True, False])
def test_lift_and_nonvertical_segments(parent, explicit):
    up = _goto(.4, .19, holding=True)
    if explicit:
        up["args"]["by"] = [0, 0, .12]
    parent["rpcs"].insert(3, up)
    snaps = parent["snapshots"]
    snaps.insert(4, dict(snaps[3], eef_pose=[.4, 0., .19, 0, 0, 0, 1]))
    for i, snap in enumerate(snaps):
        snap["rpc_index"] = i
    parent["rpcs"][4]["args"]["pitch"] = 65
    result = reground_episode_v25(parent, _cache(parent))
    assert result["lines"][2] == "lift(dz=120)"
    assert "q=(" in result["lines"][3]
    assert result["lines"][3].startswith("move(o2.top+(0,0,110),q=")
    assert result["lines"][-1] == "release(w=80)"
    assert not any("xyz(" in line or re.search(r"move\(o.*off=", line) for line in result["lines"])


def test_encoding_ladder_and_physical_replay(parent, monkeypatch):
    cache = _cache(parent)
    cache["sam3_objects"][0] = _obj(1, "cube", .413)
    view = replay.resolve_ladder_v25(parent, cache)
    assert view["ladder_level"] == "L1"
    assert not view["v25_physics_verified"] and "(-13,0,0)" in view["lines"][0]
    calls = []

    def run(server, candidate):
        calls.append(candidate["ladder_level"])
        return len(calls) == 3

    monkeypatch.setattr(replay, "physical_replay_v25", run)
    chosen = replay.resolve_ladder_v25(parent, cache, server=object())
    assert calls == ["L0", "L1", "L2"] and chosen["v25_physics_verified"]
    assert [parse_action_line(line).name for line in chosen["lines"]] == [
        "move", "move", "grasp", "move", "move", "release"]
    assert chosen["lines"][2].startswith("grasp(o1.")
    assert "xyz(" not in "".join(chosen["lines"])
    views, hist = replay.run_parallel_ladder_v25([parent], {parent["episode_id"]: cache}, workers=0)
    assert hist == {"L1": 1} and views == [view]


def test_replay_dispatches_and_requires_terminal_success(view, monkeypatch):
    from rua_harness.kernel.host import Stop

    host = SimpleNamespace(holding=False)
    sim = SimpleNamespace(finger_width=lambda: .08, success=False)
    monkeypatch.setattr(replay, "_reset", lambda server, ep: (host, ep["init_state_sha256"]))
    monkeypatch.setattr(replay, "_pose", lambda sim: view["snapshots"][0]["eef_pose"])
    called = []

    def execute(host, cmd):
        called.append(cmd.name)
        if cmd.name == "grasp":
            host.holding = True
        if cmd.name == "place_on":
            host.holding = False
            raise Stop("over")

    monkeypatch.setattr(replay, "_execute_line", execute)
    assert not replay.physical_replay_v25(SimpleNamespace(sim=sim), view)
    assert called == ["approach_object", "grasp", "transport_to", "place_on"]
    sim.success = True
    assert replay.physical_replay_v25(SimpleNamespace(sim=sim), view)


def test_canonical_boundaries():
    lines = ["move(o1)", "move(o2)", "move(o3)", "approach(o4)", "grasp(o4)",
             "lift()", "keep()", 'look("wrist")', "carry(o5)", "place(o5)"]
    assert canonical_turns(lines, range(len(lines)), []) == [
        (0, 3), (3, 5), (5, 6), (6, 7), (7, 8), (8, 10)]
    with pytest.raises(ValueError):
        canonical_turns(lines, [], [])


def test_prefixes_and_inflight(view):
    path = _path(view)
    replies = {}
    for row in [path, *(augment_episode(view, k, profile="v25", variant=v) for k in RATIOS_V2 for v in (0, 1))]:
        validate_pack(row, train=False)
        masks = []
        for i, message in enumerate(row["messages"]):
            text = _text(message)
            if message["role"] == "assistant":
                key = json.dumps(row["messages"][:i], sort_keys=True)
                assert replies.setdefault(key, text) == text
                masks.append(row["loss_mask"][i])
                if not masks[-1]:
                    assert row["messages"][:i+1] == path["messages"][:i+1]
            elif "[IN_FLIGHT]" in text:
                assert re.search(r"\[IN_FLIGHT\] s_[0-9a-f]{10}:\w+ progress=(0|10|28|41|60)%", text)
                assert re.search(r"\ntcp=\(.*\) holding=[01] width=\d+", text)
        assert masks == sorted(masks) and masks[-1] == 1
        if row["augmentation"] in ("lookahead_resample", "post_t2_spec", "heartbeat_keep"):
            assert any("[IN_FLIGHT]" in _text(m) for m in row["messages"])
            assert masks[0] == 0


def test_grasp_miss_retry_and_loss_mask(view):
    row = augment_episode(view, "post_t2_spec", variant=1, v25=True)
    assert row["augmentation"] == "grasp_miss_retry"
    assert _supervised(row)[:2] == ["release(w=80)", 'approach(o1.top,dz=95)\ngrasp(o1.top,mode="center")']
    messages = list(map(_text, row["messages"]))
    i = messages.index("release(w=80)")
    assert "grasp failed" in messages[i-3]
    assert "!FLUSH " in messages[i-2] and "L0 why=grasp_failed" in messages[i-2]
    assert "holding=0 width=2" in messages[i-1] and "holding=0 width=80" in messages[i+2]
    assert "approach(here" not in _answers(row)
    assert row["dataset"] == V25_SFT_DATASET
    validate_pack(dict(row, split="train", p2_split="eval", source_split="train", source_success=True),
                  official_sft=True)
    for mask in [[0]*len(messages), [1, *row["loss_mask"][1:]]]:
        with pytest.raises(ValueError, match="mask"):
            validate_pack(dict(row, loss_mask=mask), train=False)
    with pytest.raises(ValueError, match="mask"):
        validate_pack(dict(row, dataset=V2_SFT_DATASET), train=False)
    view["lines"][1] = "grasp(here)"
    with pytest.raises(ValueError, match="eligible"):
        augment_episode(view, "post_t2_spec", variant=1, v25=True)


def test_pixel_and_probe_are_mutually_exclusive(view):
    actions = list(map(parse_action_line, view["lines"]))
    px, probe, _ = _missing_classes(actions, view)
    assert set(px) == {"o1"} and set(probe) == {"o2"}
    forms = set()
    for variant in range(12):
        row = augment_episode(view, "px_missing_target", variant=variant, profile="v25")
        assert "o1" not in _text(row["messages"][1]) and "o1" not in _answers(row)
        assert "target not in scene table" not in str(row)
        first = parse_action_line(_answers(row).splitlines()[0])
        assert first.ref.kind == "pixel"
        seq = first.ref.frame_seq
        forms.add(seq is None)
        if seq is not None:
            assert 1 <= seq <= 180 and f"imgs=[agentview:{seq}]" in _text(row["messages"][2]).splitlines()[0]
    assert forms == {True, False}
    line = "move(o1.top+(1,2,3),off=(1,2,3),yaw=50)"
    assert _pixel_line(line, parse_action_line(line), "px(agentview,1,2)", v25=True) == "move(px(agentview,1,2),yaw=50)"
    probe = augment_episode(view, "probe_missing_target", profile="v25")
    assert _supervised(probe)[0] == 'probe(q="plate")'
    assert "occluded" in _text(probe["messages"][1])
    view["snapshots"][0]["objects"].append(_obj(3, "cube", .21))
    assert "px_missing_target" not in _eligible(actions, ep=view, v25=True)
    assert _supervised(augment_episode(view, "probe_missing_target", v25=True))[0] == 'probe(q="cube")'


def test_terminal_done_and_tiers(view):
    forms, tiers, post_t2 = set(), set(), set()
    for seed in range(16):
        row = _path(view, seed)
        tiers.add(row["turns"][0]["vision_tier"])
        post_t2.add(row["turns"][1]["vision_tier"])
        done = _supervised(row)[-1] == 'done("ok")'
        forms.add(done)
        if done:
            assert row["turns"][-1]["vision_tier"] == "S2"
            assert row["launch_steps"][-1] == view["snapshots"][-1]["step"]
            assert "holding=0" in _text(row["messages"][row["turns"][-1]["assistant_index"]-1])
    assert tiers == {"S1", "S2"} and post_t2 == {"S0", "S1", "S2"} and forms == {True, False}
    first = export._path_pack(view, [(0, 2)], profile="v25")
    assert not first["complete"] and 'done("ok")' not in _answers(first)


def _audit_rows():
    return [dict(episode_id=str(i), augmentation="verified_path", turns=[dict(vision_tier="S2")],
                 messages=[dict(role="user", content="state"),
                           dict(role="assistant", content='done("ok")' if i < 7 else "keep()")])
            for i in range(10)]


@pytest.mark.parametrize("line,gate", [
    ("move(xyz(0,1,2))", "xyz"), ("approach(here)", "approach_here_count"),
    ("move(o1.top,off=(1,2,3))", "move_anchor_with_off_count"),
    ("place(o1,dz=-1)", "negative_place_dz_count"), ("grasp(here)", "grasp_here_ratio"),
    ("move(px(agentview,1,2,f=0))", "px_f0_ratio"),
])
def test_audit_action_gates(tmp_path, line, gate):
    train, val = tmp_path/"train", tmp_path/"val"
    rows = _audit_rows()
    _write(train, rows)
    _write(val, [])
    report = export.audit_v25_dataset(train, val)
    assert report["passed"] and report["done_pack_ratio"] == .7
    assert report["tier_distribution"]["S2"] == 10
    rows[-1]["messages"][-1]["content"] = line
    _write(val, rows[-1:])
    with pytest.raises(AssertionError, match=gate):
        export.audit_v25_dataset(train, val)


def test_audit_conflicts_and_events(tmp_path):
    train, val = tmp_path/"train", tmp_path/"val"
    _write(val, [])
    for gate in ("prompt_label_conflicts", "inflight_tcp_ratio", "grasp_miss_release_first_ratio", "done_pack_ratio"):
        rows = _audit_rows()
        if gate == "prompt_label_conflicts":
            rows[-1].update(episode_id="0", loss_mask=[0, 0])
        elif gate == "inflight_tcp_ratio":
            rows[-1]["messages"][0]["content"] = "[IN_FLIGHT]\n[PREDICTED_END] tcp=(0,0,0)"
        elif gate == "grasp_miss_release_first_ratio":
            rows[-1]["messages"][0]["content"] = "!FLUSH e1->2 L0 why=grasp_failed"
        else:
            rows = rows[:7]
        _write(train, rows)
        with pytest.raises(AssertionError, match=gate):
            export.audit_v25_dataset(train, val)


def test_g0_bound_geometry_and_done():
    rows = [dict(ground_truth="move(o1.center)", prediction="move(o1.top)", objects=[_obj(1, "cup", .4)],
                 eef_pose=[.4, 0, .07, 0, 0, 0, 1]),
            dict(ground_truth='done("ok")', prediction='done("ok")'),
            dict(ground_truth="keep()", prediction='done("ok")')]
    metrics = evaluate_g0(rows)["metrics"]
    assert metrics["ref_obj_acc"] == 1 and metrics["ref_acc"] == 0
    assert metrics["geom_err_bound_p90_cm"] == pytest.approx(2.)
    assert metrics["done_f1"] == pytest.approx(2/3)


def test_export_v25_checks_staged_files_and_keeps_only_accepted_views(parent, tmp_path, monkeypatch):
    from async_rua.tests.test_official_export import _meta
    from async_rua.tools import read_jsonl

    episodes = {ep["episode_id"]: ep for ep in (dict(parent, **_meta(i)) for i in range(9))}
    rejected = list(episodes)[-1]
    reports = {eid: dict(ep, task=ep["task_id"], stage="verified", reason="") for eid, ep in episodes.items()}
    monkeypatch.setattr(export, "_load", lambda *args: (episodes, reports))
    monkeypatch.setattr(export, "_corrections", lambda *args, **kwargs: {})
    monkeypatch.setattr(export, "_token_auditor", lambda model: _audit)

    def ladder(episodes, cache, *, workers, seed):
        assert workers == 2
        accepted = [dict(reground_episode_v25(ep, cache[eid]), v25_physics_verified=True)
                    for eid, ep in episodes.items() if eid != rejected]
        return accepted, {"L0": len(accepted), "rejected": 1}

    monkeypatch.setattr(export, "run_parallel_ladder_v25", ladder)
    cache = tmp_path/"cache"
    _write(cache, [_cache(ep) for ep in episodes.values()])
    for field in ("source", "index", "tokenizer.json", "chat_template.jinja"):
        (tmp_path/field).touch()

    def run(out):
        return export.export(tmp_path, tmp_path/"source", tmp_path/"index", out, tmp_path,
                             profile="v25", physics_workers=2, async_aug_per_episode=5, sam3_v2_cache=cache)

    out = tmp_path/"published"
    summary = run(out)
    assert json.loads((out/"manifest.json").read_text()) == summary
    assert summary["v25_audit"]["passed"] and summary["ladder_histogram"]["rejected"] == 1
    for split in ("train", "validation"):
        rows = list(read_jsonl(out/f"{split}.jsonl"))
        assert rows and all(r["dataset"] == V25_SFT_DATASET and r["episode_id"] != rejected for r in rows)
        for row in rows:
            validate_pack(row, train=split == "train", official_sft=True)

    def fail(train_path, val_path):
        assert train_path.exists() and val_path.exists()
        raise AssertionError("failed staged audit")

    monkeypatch.setattr(export, "audit_v25_dataset", fail)
    with pytest.raises(AssertionError, match="failed staged audit"):
        run(tmp_path/"blocked")
    assert not (tmp_path/"blocked").exists()


def test_worker_reuses_server_and_skips_clean_geometry(parent, monkeypatch):
    from rua_harness.benches.libero import server

    opened, closed, calls = [], [], []

    class FakeServer:
        def __init__(self):
            opened.append(self)

        def op_close(self):
            closed.append(self)

    def replay_once(srv, candidate):
        calls.append((srv, candidate["episode_id"]))
        return True

    monkeypatch.setattr(server, "Server", FakeServer)
    monkeypatch.setattr(replay, "physical_replay_v25", replay_once)
    clean = dict(parent, episode_id="clean", encoding="compact")
    other = dict(parent, episode_id="same_task")
    episodes = [parent, clean, other]
    views, histogram = replay.run_parallel_ladder_v25(
        episodes, {ep["episode_id"]: _cache(ep) for ep in episodes}, workers=1)
    assert histogram == {"L0": 3}
    assert [v["v25_physics_verified"] for v in views] == [True, False, True]
    assert len(opened) == 1 and opened == closed
    assert calls == [(opened[0], parent["episode_id"]), (opened[0], other["episode_id"])]


def test_unresolvable_vertical_grasp_does_not_reenter_ladder(parent):
    parent["snapshots"][0]["objects"] = []
    views, hist = replay.run_parallel_ladder_v25([parent], {}, workers=0)
    assert not views and hist == {"rejected": 1}


def test_dirty_pixel_depth_and_stale_tracks_are_probe_only(view):
    snap = view["snapshots"][0]
    actions = list(map(parse_action_line, view["lines"]))
    for change in (dict(status="stale"), dict(status="occluded"), dict(id_conf=.24)):
        original = snap["objects"][0]
        snap["objects"][0] = dict(original, **change)
        px, probe, _ = _missing_classes(actions, view)
        assert not px and "o1" in probe
        snap["objects"][0] = original
    snap["rpc_pixel_hits"]["1"]["xy_err_mm"] = 16
    assert not _missing_classes(actions, view)[0]
