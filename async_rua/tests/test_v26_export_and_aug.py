"""Regression tests for the frozen split, masked recovery and measured 3W data."""
from __future__ import annotations

import copy
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from async_rua.perception_daemon.spatial_graph import annotate_relations
from async_rua.scheduler.action_line_parser import parse_action_line
from async_rua.tests.test_official_export import _audit, _meta
from async_rua.tests.test_tier2_v2_dataset import _cache, _obj, _trace, _write
from async_rua.tools import collect_3w_press as press, export_official as ex, read_jsonl, scene_objects
from async_rua.tools.augment_async import RATIOS_V2, V26_SLICES, augment_episode, terminal_eligible
from async_rua.tools.reannotate_v2 import reground_episode_v25
from async_rua.tools.train_qlora_v3 import _images, validate_pack


@pytest.fixture
def view(tmp_path):
    parent = _trace(tmp_path)
    # Keep the release height distinct from the protocol default.
    parent["rpcs"][4]["args"]["xyz"][2] = .093
    for snap in parent["snapshots"][5:]:
        snap["eef_pose"][2] = .093
    return reground_episode_v25(parent, _cache(parent))


def _labels(row):
    return [m["content"] for m, learn in zip(row["messages"], row["loss_mask"], strict=True) if learn]


def _decision(row, tier="S2"):
    validate_pack(row, train=False)
    masks = [row["loss_mask"][t["assistant_index"]] for t in row["turns"]]
    assert masks == sorted(masks) and set(masks) == {0, 1}
    turn = row["turns"][masks.index(1)]
    assert turn["vision_tier"] == tier
    return ex._text(row["messages"][turn["assistant_index"]-1])


@pytest.mark.parametrize("holding", [None, 1, True, "false"])
def test_terminal_v25_requires_settled_empty_hand(view, holding):
    assert terminal_eligible(view)
    view["snapshots"][-1]["holding"] = holding
    for profile in ("v25", "v26"):
        ep = dict(view, _include_done=True)
        row, = ex.clean_packs(ep, _audit, 6000, profile=profile)
        assert press.DONE not in _labels(row)
        aug = augment_episode(ep, "heartbeat_keep", profile=profile)
        assert press.DONE not in _labels(aug)
    view["metadata"] = dict(allow_holding_done=True)
    assert not terminal_eligible(view)
    view["lines"][-1] = press.INSERT
    assert terminal_eligible(view) == (holding == 1)


def test_terminal_never_uses_launch_or_negative_outcome(view):
    assert not terminal_eligible(dict(view, success=False))
    assert not terminal_eligible(dict(view, snapshots=view["snapshots"][:view["snapshot_indices"][-1]+1]))
    for key in ("success", "terminal", "settled", "goal_reached"):
        final = dict(view["snapshots"][-1], **{key: False})
        assert not terminal_eligible(dict(view, snapshots=[*view["snapshots"][:-1], final]))
    ep = dict(view, _include_done=True)
    row, = ex.clean_packs(ep, _audit, 6000, profile="v26")
    assert _labels(row)[-1] == press.DONE
    assert "holding=0" in ex._text(row["messages"][row["turns"][-1]["assistant_index"]-1])
    assert row["turns"][-1]["vision_tier"] == "S2"


@pytest.mark.parametrize("last", ["move(o2.top+(0,0,23))", "carry(o2.top,dz=23)"])
def test_synthetic_release_uses_distinct_scene_and_no_terminal_images(view, last):
    view["snapshots"].pop()
    view["lines"][-1] = last
    view["_include_done"] = True
    launch = view["snapshots"][-1]
    original = copy.deepcopy(launch)
    assert launch["holding"] and launch["objects"][0]["status"] == "held"
    ex._normalize_terminal_v26(view)
    post = view["snapshots"][-1]
    assert launch == original and "_synthetic_release" not in launch
    assert post["_synthetic_release"] and not post["holding"] and post["gripper_width"] == .08
    assert post["objects"][0]["anchors"] is not launch["objects"][0]["anchors"]
    assert all(o.status == "tracked" for o in scene_objects(post))
    assert view["lines"][-1] == "release(w=80)" and view["snapshot_indices"][-1] == len(view["snapshots"])-2
    post["frames"] = {}  # No post-open image exists.
    row, = ex.clean_packs(view, _audit, 6000, profile="v26")
    for pack in (row, augment_episode(view, "heartbeat_keep", profile="v26")):
        validate_pack(pack, train=False)
        assert _labels(pack)[-1] == press.DONE
        terminal = pack["turns"][-1]
        assert terminal["vision_tier"] == "S0"
        state = pack["messages"][terminal["assistant_index"]-1]["content"]
        assert isinstance(state, str) and "holding=0 width=80" in state and " held " not in state


def test_a1_next_subgoal_after_first_release(view):
    second = copy.deepcopy(view["snapshots"])
    for snap in second:
        snap["objects"][0]["short_id"] = "o3"
    view["snapshot_indices"] += [len(view["snapshots"])+i for i in view["snapshot_indices"]]
    view["snapshots"] += second
    view["lines"] += [line.replace("o1.", "o3.") for line in view["lines"]]
    row = augment_episode(view, "premature_done_guard", profile="v26", subtype="A1")
    assert row["subtype"] == "A1"
    assert "holding=0" in _decision(row)
    assert _labels(row) == ["\n".join(view["lines"][4:6])]
    assert "o3.top" in _labels(row)[0]


@pytest.mark.parametrize("subtype", ["A2", "A3"])
def test_drop_guard_corrects_without_terminal(view, subtype):
    view["snapshots"][-1]["frames"] = {}
    initial = copy.deepcopy(view)
    row = augment_episode(view, "premature_done_guard", profile="v26", subtype=subtype)
    state = _decision(row, "S0")
    assert view == initial and not row["complete"]
    assert "holding=0 width=80" in state and "on:" not in state and "in:" not in state
    assert _labels(row)[0].startswith("approach(o1.") and "grasp(o1." in _labels(row)[0]
    assert _labels(row)[1:] == ["\n".join(view["lines"][2:])]
    assert "place(o2.top,dz=23)" in _labels(row)[1]
    assert all(t["vision_tier"] == "S0" for t in row["turns"][row["counterfactual_turn"]:])
    text = [ex._text(m) for m in row["messages"]]
    if subtype == "A2":
        flush = next(i for i, m in enumerate(text) if m.startswith("!FLUSH"))
        assert "L2 why=force_limit_exceeded" in text[flush] and "back=2.5cm" in text[flush]
        assert text[flush+2] == "release(w=80)" and not row["loss_mask"][flush+2]
        assert text[flush+4] == state
    else:
        assert not any(m.startswith("!FLUSH") for m in text)
        obj, goal = scene_objects(view["snapshots"][-1])
        xyz = tuple(map(int, re.search(r"o1 cube \((.*?)\)", state)[1].split(",")))
        assert 55 <= row["offset_mm"] <= 80
        assert math.dist(xyz, [round(x*1000) for x in obj.pos_xyz]) == row["offset_mm"]
        assert any(abs(xyz[k]/1000-goal.pos_xyz[k]) > goal.bbox_xyz[k]/2 for k in (0, 1))


@pytest.mark.parametrize("subtype", ["A2", "A3"])
def test_guard_replays_waypoints_and_never_aborts_release(view, subtype):
    suffix = ["lift(dz=90)", "move(o2.top+(5,0,110),yaw=120)", "move(o2.top+(5,0,33))", "release(w=80)"]
    view["lines"][2:] = suffix
    view["snapshot_indices"][2:] = [3, 3, 4, 5]
    row = augment_episode(view, "premature_done_guard", subtype=subtype)
    _decision(row, "S0")
    assert "\n".join(_labels(row)[1:]).splitlines() == suffix
    if subtype == "A2":
        flush = next(i for i, m in enumerate(row["messages"]) if ex._text(m).startswith("!FLUSH "))
        before = [ex._text(m) for m in row["messages"][:flush] if m["role"] == "assistant"]
        assert before[-1].endswith(suffix[-2]) and "release" not in "".join(before)


def test_guard_never_marks_a_wide_tray_as_missed_for_a_short_shift(view):
    view["snapshots"][-1]["objects"][1]["bbox_xyz"] = (.31, .30, .03)
    with pytest.raises(ValueError, match="80 mm"):
        augment_episode(view, "premature_done_guard", profile="v26", subtype="A3")
    row = augment_episode(view, "premature_done_guard", profile="v26", variant=1)
    assert row["subtype"] == "A2" and "holding=0" in _decision(row, "S0")


def test_v26_plan_balances_done_and_keeps_validation_constant(view, tmp_path):
    views = {str(i): dict(view, episode_id=str(i)) for i in range(100)}
    assignments = {k: "validation" if int(k) < 10 else "train" for k in views}
    for i in range(75, 100):
        views[str(i)]["snapshots"] = [*view["snapshots"][:-1], dict(view["snapshots"][-1], holding=True)]
    plan, selected = ex._plan_v26(views, assignments, 3, [], 7)
    assert plan["0"] == []
    assert all(len(kinds) == 3 and len(set(kinds) & set(V26_SLICES)) == 1
               for eid, kinds in plan.items() if assignments[eid] == "train")
    assert len(selected) == round(.58*280) and all(int(eid) < 75 for eid, _ in selected)
    _write(tmp_path/"extras", [_fixture_row(i, "extra", press.DONE) for i in range(20)])
    _, with_extras = ex._plan_v26(views, assignments, 3, [tmp_path/"extras"], 7)
    assert .50 <= (len(with_extras)+20)/300 <= .65
    assert all(assignments[eid] == "train" for eid, _ in selected ^ with_extras)


@pytest.mark.parametrize("count", [2, 3])
def test_v26_stratified_train_quota(view, count):
    # Only a subset have a clean pixel projection. The second target needs a probe.
    pixel = copy.deepcopy(view)
    pixel["snapshots"][0]["rpc_pixel_hits"]["1"] = dict(u=107, v=66, xy_err_mm=2, dz_mm=0)
    views = {str(i): dict(pixel if i < 80 else view, episode_id=str(i)) for i in range(675)}
    splits = dict.fromkeys(views, "train")
    plan, done = ex._plan_v26(views, splits, count, [], 0)
    assert ex._plan_v26(dict(reversed(views.items())), splits, count, [], 0) == (plan, done)
    totals = Counter()
    for eid, kinds in plan.items():
        assert len(kinds) == len(set(kinds)) == count
        assert len(set(kinds) & set(V26_SLICES)) == 1
        assert len(set(kinds) & (set(RATIOS_V2) | {"grasp_miss_retry"})) == count-1
        assert "px_missing_target" not in kinds or int(eid) < 80
        totals.update(kinds)
    assert [totals[k]/len(views) for k in V26_SLICES] == pytest.approx([.45, .35, .20], abs=.002)
    assert all(totals[k] >= n for k, n in ex.V26_SLICE_TARGETS.items())
    assert totals["grasp_miss_retry"] > 0
    for k in ("grasp_miss_retry", "post_t2_spec"):
        assert augment_episode(view, k, profile="v26", variant=1)["augmentation"] == k


def test_v26_short_trajectory_fills_unused_slots_with_classic_variants(view):
    ep = dict(view, lines=["move(here,off=(0,0,15))"], snapshot_indices=[0])
    views = {str(i): dict(ep, episode_id=str(i)) for i in range(20)}
    plan, selected = ex._plan_v26(views, dict.fromkeys(views, "train"), 3, [], 0)
    for kinds in plan.values():
        assert len(kinds) == 3 and set(kinds) == {"heartbeat_keep", "flush_recovery"}
    assert len(selected) == round(.58 * 80)


@pytest.mark.parametrize("kind,reasons", [
    ("l2_replan_retry", ["L2 why=force_limit_exceeded", "L0 why=retry_budget_exceeded", "L0 why=commit_need_holding"]),
    ("dispatch_rejected_recovery", ["L0 why=dispatch_rejected:unreachable_target",
                                    "L0 why=dispatch_rejected:invalid_arg_"]),
])
def test_real_flush_and_grounded_retry(view, kind, reasons):
    for snap in view["snapshots"]:
        snap["objects"][0] = _obj(1, "bowl", .4)
    view["lines"][:2] = ["approach(o1.rim_west,dz=80)", 'grasp(o1.rim_west,mode="rim")']
    for i, reason in enumerate(reasons):
        row = augment_episode(view, kind, profile="v26", variant=i)
        assert "holding=0" in _decision(row)
        flush, = [ex._text(m) for m in row["messages"] if ex._text(m).startswith("!FLUSH ")]
        assert flush.startswith("!FLUSH e1->2 ") and reason in flush and "purged=[" in flush
        assert ("back=2.5cm" in flush) == reason.startswith("L2")
        assert ("try=2/2" if reason.startswith("L2") else "try=0/2") in flush
        assert all(parse_action_line(s).ref.obj_id == "o1" for s in _labels(row)[0].splitlines())
        assert ("o1.rim_east" if kind.startswith("l2") else "o1.rim_west") in _labels(row)[0]
        validate_pack(dict(row, split="train", source_success=True, p2_split="eval", source_split="train"),
                      official_sft=True)


@pytest.mark.parametrize("anchor,retry", [
    ("grip", "center"), ("center", "grip"), ("top", "grip"),
    ("rim_west", "rim_east"), ("rim_east", "rim_west"),
    ("rim_north", "rim_south"), ("rim_south", "rim_north"), ("handle", "handle"),
])
def test_retry_contacts_and_dispatch_anchors(view, anchor, retry):
    label = "drawer" if anchor == "handle" else "cup" if anchor.startswith("rim") else "bottle"
    for snap in view["snapshots"]:
        snap["objects"][0] = _obj(1, label, .4)
    view["lines"][:2] = ["move(o1.top+(0,0,88))", f"grasp(o1.{anchor},w=28)"]
    row = augment_episode(view, "l2_replan_retry", profile="v26")
    actions = [parse_action_line(line) for line in _labels(row)[0].splitlines()]
    assert [a.ref.anchor for a in actions] == [retry, retry]
    assert actions[1].args["w"] == 28
    row = augment_episode(view, "dispatch_rejected_recovery", profile="v26")
    assert _labels(row) == [f"approach(o1.{anchor},dz=90)"]


@pytest.mark.parametrize("label", ["drawer", "bowl", "mug"])
def test_dispatch_without_grasp_uses_safe_affordance(view, label):
    view["snapshots"][0]["objects"][0] = _obj(1, label, .4)
    view["lines"] = ["move(o1.top+(0,0,80))"]
    view["snapshot_indices"] = [0]
    row = augment_episode(view, "dispatch_rejected_recovery")
    action = parse_action_line(_labels(row)[0])
    assert action.ref.anchor == ("handle" if label == "drawer" else "rim_nearest")


def test_missing_target_eligibility_survives_jitter(view):
    for snap in view["snapshots"]:
        snap["objects"][0]["id_conf"] = .35
        snap["objects"][1]["id_conf"] = .349
    for variant in range(10):
        jitter = ex._jitter_episode(view, split="train", augmentation="px_missing_target", variant=variant)
        for snap in jitter["snapshots"]:
            first, second = scene_objects(snap)
            assert first.id_conf >= .35 > second.id_conf


def test_jitter_train_copies_only(view):
    original = copy.deepcopy(view)
    for split, kind in (("validation", V26_SLICES[0]), ("train", "verified_path")):
        assert ex._jitter_episode(view, split=split, augmentation=kind) == view
    kwargs = dict(split="train", augmentation="heartbeat_keep", variant=3)
    jitter = ex._jitter_episode(view, **kwargs)
    assert view == original and jitter == ex._jitter_episode(view, **kwargs) and jitter != view
    assert jitter["lines"] == view["lines"]
    deltas = {}
    for s, j in zip(view["snapshots"], jitter["snapshots"], strict=True):
        objects = scene_objects(j)
        for before, after in zip(scene_objects(s), objects, strict=True):
            delta = np.subtract(after.pos_xyz, before.pos_xyz)
            assert np.all(abs(delta) <= np.array([.006, .006, .004])+1e-12)
            assert np.allclose(deltas.setdefault(before.short_id, delta), delta)
            for name, val in before.anchors.items():
                assert np.subtract(after.anchors[name], val) == pytest.approx(delta)
            assert after.top_z == pytest.approx(before.top_z+delta[2])
            assert abs(after.id_conf-before.id_conf) <= .025 and abs(after.age_ms-before.age_ms) <= 5
            scale = np.divide(after.bbox_xyz, before.bbox_xyz)
            assert np.all((.96 <= scale) & (scale <= 1.04))
        assert objects == annotate_relations(copy.deepcopy(objects))


def test_transitive_fixed_family_assignment():
    rows = [_meta(i) for i in range(5)]
    rows[0]["task_id"] = "libero_goal_lan_t8"
    rows[1]["instruction"] = " TASK   0 "
    rows[2]["init_state_sha256"] = rows[1]["init_state_sha256"]
    result = ex.partition(rows, frozen_val_families=ex.FIXED_VAL_FAMILIES_V1)
    assert [result[r["episode_id"]] for r in rows] == ["validation"]*3+["train"]*2
    assert result == ex.partition(rows[::-1], frozen_val_families=ex.FIXED_VAL_FAMILIES_V1)


def _fixture_row(i, task, label, *, guard=False, split="train"):
    tier = "S0" if guard else "S2"
    messages = [dict(role="system", content="protocol"),
                dict(role="user", content=f"Task instruction {i}\nS2 scene mm\n"),
                dict(role="user", content="S2 queue=[] holding=0"), dict(role="assistant", content="release(w=80)"),
                dict(role="user", content=f"{tier} queue=[] holding=0"), dict(role="assistant", content=label)]
    return dict(episode_id=str(i), task_id=task, split=split, init_state_sha256=f"{i:064x}",
                complete=not guard, loss_mask=[0, 0, 0, int(not guard), 0, 1], messages=messages,
                augmentation=V26_SLICES[0] if guard else "verified_path", subtype="A2")


@pytest.mark.parametrize("gate", ["ladder_retention_rate", "move_here_ratio", "surface_place_rim_ratio",
                                  "xyz_count", "pick_place_holding_done_count", "premature_done_guard",
                                  "val_families", "prompt_label_conflicts", "done_pack_ratio", "guard_done_count",
                                  "held_status_with_holding0", "s2_done_guard_image_conflicts", "place_dz10_ratio",
                                  "invalid_guard_review"])
def test_v26_hard_gates(tmp_path, gate):
    train = [_fixture_row(i, "train", "grasp(o1.top)", guard=True) for i in range(150)]
    labels = [press.DONE, "insert(o2.top,depth=25,f=80)", "arc(o1.top,deg=30)",
              "push_pull(here,dxyz=(1,0,0))", "move(o1.top)"]
    train += [_fixture_row(150+i, "train", label) for i, label in enumerate(labels)]
    val = [_fixture_row(200+i, family, press.DONE, split="validation")
           for i, family in enumerate(sorted(ex.FIXED_VAL_FAMILIES_V1))]
    manifest = dict(ladder_retention_rate=.9)

    def audit():
        _write(tmp_path/"t", train)
        _write(tmp_path/"v", val)
        return ex.audit_v26_dataset(tmp_path/"t", tmp_path/"v", manifest)

    stats = audit()
    assert stats["passed"] and stats["done_pack_ratio"] == .6 and stats["premature_done_guard"] == 150
    assert stats["push_pull_arc_count"] == 2 and stats["insert_count"] == 1
    if gate == "ladder_retention_rate":
        manifest[gate] = .899
    elif gate == "pick_place_holding_done_count":
        val[0]["messages"][-2]["content"] = "holding=1"
    elif gate == "premature_done_guard":
        train.pop(0)
    elif gate == "val_families":
        val[0]["task_id"] = "wrong"
    elif gate == "prompt_label_conflicts":
        duplicate = copy.deepcopy(train[0])
        duplicate["episode_id"] = "different"
        duplicate["messages"][-1]["content"] = "keep()"
        train.append(duplicate)
    elif gate == "done_pack_ratio":
        train[-1]["messages"][-1]["content"] = press.DONE
    elif gate == "held_status_with_holding0":
        train[0]["messages"][-2]["content"] += "\no1 white cover (20,30,10) held id=0.93 grip,top"
    elif gate == "s2_done_guard_image_conflicts":
        train[0]["subtype"] = "A1"
        for row in (train[0], train[150]):
            row["messages"][-2]["content"] = [
                dict(type="text", text="S2 queue=[] holding=0"),
                dict(type="image_url", image_url=dict(url="data:image/jpeg;base64,AAAA")),
                dict(type="image_url", image_url=dict(url="data:image/jpeg;base64,BBBB")),
            ]
    elif gate == "place_dz10_ratio":
        for row in train[:5]:
            row["messages"][-1]["content"] = "place(o2.top,dz=35)"
        train[0]["messages"][-1]["content"] = "place(o2.top,dz=10)"
        assert audit()[gate] == .20
        train[1]["messages"][-1]["content"] = "place(o2.top,dz=10)"
    elif gate == "invalid_guard_review":
        train[0]["messages"][-2]["content"] = "S2 queue=[] holding=0"
    else:
        train[0]["messages"][-1]["content"] = dict(move_here_ratio="move(here)", guard_done_count=press.DONE,
            surface_place_rim_ratio="place(o2.rim_west)", xyz_count="move(xyz(400,0,90))")[gate]
    with pytest.raises(AssertionError, match=gate):
        audit()


def test_v26_classic_gates_use_actual_train_pack_count(tmp_path):
    train = [_fixture_row(i, "train", "grasp(o1.grip)", guard=True) for i in range(150)]
    thresholds = dict(lookahead_resample=150, heartbeat_keep=60, flush_recovery=60,
                      probe_missing_target=50, px_missing_target=30)
    first = {}
    for kind, n in thresholds.items():
        first[kind] = len(train)
        for _ in range(n):
            train.append(dict(_fixture_row(len(train), "train", "keep()"), augmentation=kind))
    train.extend(_fixture_row(i, "train", press.DONE) for i in range(len(train), 1000))
    val = [_fixture_row(2000+i, family, press.DONE, split="validation")
           for i, family in enumerate(sorted(ex.FIXED_VAL_FAMILIES_V1))]
    _write(tmp_path/"val", val)

    def audit(rows):
        _write(tmp_path/"train", rows)
        return ex.audit_v26_dataset(tmp_path/"train", tmp_path/"val", dict(ladder_retention_rate=.91))

    stats = audit(train)
    assert stats["train_packs"] == 1000
    assert all(stats[k] == n and stats["checks"][k] for k, n in thresholds.items())
    for kind, index in first.items():
        train[index]["augmentation"] = "verified_path"
        with pytest.raises(AssertionError, match=kind):
            audit(train)
        train[index]["augmentation"] = kind
    assert audit(train[0:150]+train[151:])["passed"]


@pytest.mark.parametrize("field", ["task_id", "instruction", "init_state_sha256", "episode_id", "split"])
def test_external_leaks_are_rejected(field):
    held = dict(_meta(), split="validation")
    other = dict(_meta(1), split="train")
    owners = {}
    ex._check_split(held, "validation", owners)
    other[field] = held[field]
    with pytest.raises(ValueError, match="overlap|unexpected"):
        ex._check_split(other, "train", owners)


def test_v26_publication_and_external_packs(view, tmp_path, monkeypatch):
    families = sorted(ex.FIXED_VAL_FAMILIES_V1)
    episodes = {}
    for i in range(156):
        family = families[i] if i < 5 else "libero_goal_t1"
        base, number = family.rsplit("_", 1)
        ep = dict(view, **_meta(i))
        ep.update(task_id=base+"_swap_"+number, suite=base+"_swap", v25_physics_verified=True)
        episodes[ep["episode_id"]] = ep
    reports = {eid: dict(ep, task=ep["task_id"], stage="verified", reason="") for eid, ep in episodes.items()}
    rejected = list(episodes)[-1]
    monkeypatch.setattr(ex, "_load", lambda *args: (episodes, reports))
    monkeypatch.setattr(ex, "_corrections", lambda *args, **kwargs: {})
    monkeypatch.setattr(ex, "_token_auditor", lambda model: _audit)
    ordering = []
    partition = ex.partition

    def freeze(*args, **kwargs):
        ordering.append("split")
        return partition(*args, **kwargs)

    def ladder(*args, **kwargs):
        ordering.append("ladder")
        return list(episodes.values())[:-1], {"L0": 155, "rejected": 1}

    monkeypatch.setattr(ex, "partition", freeze)
    monkeypatch.setattr(ex, "run_parallel_ladder_v25", ladder)
    for field in ("source", "index", "tokenizer.json", "chat_template.jinja"):
        (tmp_path/field).touch()
    extra, = ex.clean_packs(dict(view, source="teacher", task_id="libero_90_t19", episode_id="additional",
                                 init_state_sha256="d"*64, suite="libero_90", instruction="extra", split="train"),
                            _audit, 6000, profile="v26")
    _write(tmp_path/"extra", [extra])

    def publish(out):
        return ex.export(tmp_path, tmp_path/"source", tmp_path/"index", out, tmp_path,
                         async_aug_per_episode=1, profile="v26", extra_train_packs=[tmp_path/"extra"])

    out = tmp_path/"published"
    report = publish(out)
    assert ordering == ["split", "ladder"] and report["v26_audit"]["passed"]
    assert report["v26_audit"]["ladder_retention_rate"] == pytest.approx(155/156)
    assert report["v26_audit"]["guard_subtypes"] == dict(A2=75, A3=75)
    assert report == json.loads((out/"manifest.json").read_text())
    train = list(read_jsonl(out/"train.jsonl"))
    val = list(read_jsonl(out/"validation.jsonl"))
    assert train[-1]["messages"] == extra["messages"] and len(train) == 301
    assert len(val) == 5 and {r["augmentation"] for r in val} == {"verified_path"}
    assert all(r["episode_id"] != rejected for r in train+val)
    assert all(r["episode_id"] != "additional" for r in val)
    _write(tmp_path/"extra", [dict(extra, split="validation")])
    with pytest.raises(ValueError, match="train"):
        publish(tmp_path/"blocked")
    assert not (tmp_path/"blocked").exists()


def test_3w_domain_and_masked_repress(view):
    for seed in range(100):
        domain = press._domain(seed)
        assert domain == press._domain(seed)
        for key, bound in (("cover_xy_m", .020), ("fixture_xy_m", .012), ("left_xyz_m", .025)):
            assert max(map(abs, domain[key])) <= bound
        assert abs(domain["yaw_deg"]) <= 3
    snaps = view["snapshots"]
    metadata = dict(view, suite="mujoco", source="mujoco_3w_press", split="train", domain=press._domain(0),
                    seal_success=True, press_force_n=15., groove_max_error_m=.001, perception="geometry")
    assert not list(press._packs(dict(metadata, seal_success=False), [], [], press.PRESS_HOLD))
    stages = [snaps[i] for i in (0, 3, 4, 5)]
    with pytest.raises(ValueError, match="press-hold"):
        list(press._packs(metadata, stages, snaps[4:], "pick up the white cover and place it on the fixture"))
    rows = list(press._packs(metadata, stages, snaps[4:], press.PRESS_HOLD))
    assert len(rows) == 3 and _labels(rows[1]) == [press.INSERT, press.DONE]
    assert "holding=1" in _decision(rows[1])
    for row in rows:
        validate_pack(row, official_sft=True)
        assert row["split"] == "train"
    assert rows[0]["metadata"]["allow_holding_done"] and "metadata" not in rows[2]
    assert press.PRESS_HOLD in ex._text(rows[0]["messages"][1])
    assert _labels(rows[0])[0] == 'approach(o2.grip,dz=90,yaw=0)\ngrasp(o2.grip+(0,0,-3),mode="center",w=32)'


def test_3w_snapshot_and_runtime_binding(monkeypatch):
    cover = np.array([.42, -.02, .012])
    state = SimpleNamespace(eef_pose=[.4, .01, .10, 0, 0, 0, 1], gripper_width=.08, is_holding_object=False)
    data = SimpleNamespace(site=lambda name: SimpleNamespace(xpos=cover))
    hal = SimpleNamespace(_frame_transform=lambda *args: (np.zeros(3), np.eye(3)),
                          _env=SimpleNamespace(data=data), progress=dict(steps=123))
    view = SimpleNamespace(parent=hal, get_state=lambda: state, min_epoch_id=1, get_rgbd_frames=lambda: {})
    commands = []
    fixture = [.55, .10, .0662]
    initial = press._snapshot(view, fixture)
    target, lid = initial["objects"]
    assert all(.85 <= o.id_conf <= .96 and {"top", "grip"} <= o.anchors.keys() for o in (target, lid))
    assert target.relations or lid.relations
    assert lid.anchors["grip"] == pytest.approx(cover)
    assert lid.top_z == pytest.approx(.024) and target.top_z == pytest.approx(.0662)

    def motion(view, cmd):
        commands.append(cmd)
        if cmd.name == "grasp":
            state.is_holding_object = True

    monkeypatch.setattr(press, "_motion", motion)
    binder = press._execute(view, initial, press.PICK)
    assert commands[0].args["target_xyz"] == pytest.approx(cover)
    assert commands[1].args["target_xyz"] == pytest.approx(cover - np.array([0., 0., .003]))
    assert commands[0].args["z_offset_m"] == .09 and commands[1].args["width_m"] == .032

    # The held centre is 20 mm right and 30 mm back. Its z offset is deliberately large.
    held = press._snapshot(view, fixture)
    press._execute(view, held, press.TRANSFER, binder=binder)
    assert commands[-1].args["target_xyz"] == pytest.approx([.53, .13, .1612])
    # A later noisy observation must not re-estimate the rigid grasp offset.
    pre_insert = press._snapshot(view, fixture, initial_cover=cover+[.005, -.005, 0])
    press._execute(view, pre_insert, [press.INSERT], binder=binder)
    assert commands[-1].args["target_xyz"] == pytest.approx([.53, .13, .0412])
    home = press._snapshot(view, [.30, .08, .012], home=True)
    spot, lid = home["objects"]
    assert lid.status == "held" and spot.pos_xyz[2] == .012 and spot.bbox_xyz == (.044, .054, .024)
    assert spot.anchors["top"] == pytest.approx([.30, .08, .024])
    binder = press._execute(view, home, [press.PLACE])
    assert commands[-1].args["target_xyz"] == pytest.approx([.28, .11, .024])
    assert commands[-1].args["z_offset_m"] == .001
    assert binder.held_delta_xy is None


def test_3w_batch_discards_failed_trials_and_counts_only_successes(monkeypatch, tmp_path):
    monkeypatch.setattr(press, "_prepare_workcell", lambda *args: (None, None))
    stopped = []
    monkeypatch.setattr(press, "_CollectorHAL", lambda **kw: SimpleNamespace(
        start=lambda: None, stop=lambda: stopped.append(1), progress={"stage": "returned"}))

    def episode(hal, seed, url, instruction):
        assert url == "http://127.0.0.1:18301"
        if seed == 1:
            raise press._TrialFailed("motion failed")
        return [] if seed == 2 else [dict(seed=seed, instruction=instruction)]

    monkeypatch.setattr(press, "_episode", episode)
    stats = press.collect(7, tmp_path/"packs")
    assert stats["successes"] == 5 and len(stopped) == 7
    tasks = [r["instruction"] for r in read_jsonl(tmp_path/"packs")]
    assert set(tasks) == set(press.PRESS_INSTRUCTIONS)
    assert all(any(k in task for k in ("keep holding", "under pressure", "without releasing"))
               and "place it on the fixture" not in task for task in tasks)
    with pytest.raises(RuntimeError, match="no measured seal_success"):
        press.collect(1, tmp_path/"failed", seed=2)
    assert not (tmp_path/"failed").exists()


def test_3w_mujoco_smoke(tmp_path):
    # Keep the workcell's MuJoCo and harness imports isolated from LIBERO.
    # Seed 12 reaches the measured press and return with the v26 grip anchor.
    # Seed 0 loses alignment and is correctly discarded by the collector.
    out = tmp_path/"press.jsonl"
    proc = subprocess.run([sys.executable, "-m", "async_rua.tools.collect_3w_press", "--no-sam3",
                           "--seed", "12", "--episodes", "1", "--output", str(out)],
                          cwd=Path(__file__).resolve().parents[2],
                          env=dict(os.environ, LP_NUM_THREADS="2"), capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["successes"] == 1
    a, retry, b = read_jsonl(out)
    assert press.PRESS_HOLD in ex._text(a["messages"][1]) and press.PRESS_HOLD in ex._text(retry["messages"][1])
    assert "o2 white cover" in ex._text(a["messages"][1]) and "center,grip,top" in ex._text(a["messages"][1])
    assert _labels(a) == ["\n".join(press.PICK), "\n".join(press.TRANSFER), press.INSERT, press.DONE]
    assert _labels(retry) == [press.INSERT, press.DONE]
    assert "holding=1" in ex._text(a["messages"][-3]) and "holding=0" in ex._text(b["messages"][-3])
    for row in (a, retry, b):
        validate_pack(row, official_sft=True)
        assert row["seal_success"] is True and row["press_force_n"] >= 5 and row["groove_max_error_m"] < .003
        images = list(_images(row["messages"]))
        assert len(images) >= 5 and all(np.asarray(image).std() > 1 for image in images)
