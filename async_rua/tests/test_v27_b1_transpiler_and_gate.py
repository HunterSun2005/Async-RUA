from __future__ import annotations

import copy
from dataclasses import asdict

import pytest

from async_rua.tests.test_official_export import _meta
from async_rua.tests.test_tier2_v2_dataset import _cache, _obj, _trace, _write
from async_rua.tools import export_official as export, scene_objects
from async_rua.tools.augment_async import RATIOS_V27
from async_rua.tools.import_official import V27_SLICES
from async_rua.tools.reannotate_v2 import (
    _anchors,
    extract_placement_landmark,
    is_oow_object,
    reground_episode_v25,
    resolve_ref_v25,
)


def _basket_episode(tmp_path):
    ep = _trace(tmp_path, "waypoints")
    ep["instruction"] = "pick up the chocolate pudding and place it in the basket"
    ep["success"] = True
    ep["snapshots"] = ep["snapshots"][:6]
    ep["rpcs"] = ep["rpcs"][:5]
    ep["snapshots"][-1]["holding"] = True
    ep["snapshots"][-1]["eef_pose"] = [.55, .05, .165, 0, 0, 0, 1]
    ep["rpcs"][3]["args"]["xyz"] = [.55, 0, .18]
    ep["rpcs"][4]["args"]["xyz"] = [.55, .05, .165]
    ep["snapshots"][4]["eef_pose"] = [.55, 0, .18, 0, 0, 0, 1]
    ep["snapshots"][5]["eef_pose"] = [.55, .05, .165, 0, 0, 0, 1]
    ep["snapshots"][0]["objects"] = [_obj(1, "basket", .55), _obj(2, "chocolate pudding", .4)]
    cache = dict(_cache(ep), sam3_objects=ep["snapshots"][0]["objects"])
    return ep, cache


def test_terminal_pair_folds_without_open_and_legacy_stays_legacy(tmp_path):
    ep, cache = _basket_episode(tmp_path)
    v27 = reground_episode_v25(ep, cache, v27=True)
    assert any(line.startswith("carry(o1.top") for line in v27["lines"])
    assert any(line.startswith("place(o1.top") for line in v27["lines"])
    assert not any("o1.center" in line for line in v27["lines"])
    assert v27["lines"][-1].startswith("place(o1.top")
    legacy = reground_episode_v25(ep, cache, v27=False)
    assert not any(line.startswith("carry(") for line in legacy["lines"])
    assert any(line.startswith("move(") for line in legacy["lines"])


def test_container_top_is_required_for_deep_holding_targets():
    basket = _obj(1, "basket", .5)
    objects = [basket]
    top = basket["top_z"]
    point = (.5, 0, top - .06)
    for motion in ("move", "carry", "place"):
        ref = resolve_ref_v25(point, objects, motion=motion, holding=True, v27=True)
        assert ref and ref[0].startswith("o1.top")
        assert ".center" not in ref[0]


def test_landmark_resolution_uses_xy_and_plate_wins_over_mug():
    plate = _obj(1, "plate", .5)
    mug = _obj(2, "white mug", .5)
    plate["pos_xyz"] = [.5, 0, .01]
    plate["top_z"] = .02
    plate["anchors"]["top"] = (.5, 0, .02)
    mug["pos_xyz"] = [.5, 0, .09]
    mug["top_z"] = .11
    mug["anchors"]["top"] = (.5, 0, .11)
    point = (.5, .11, .08)
    ref = resolve_ref_v25(point, [plate, mug], motion="move", holding=True, v27=True,
                          landmark_label=extract_placement_landmark(
                              "put the chocolate pudding to the right of the plate"))
    assert ref and ref[0].startswith("o1.top")
    assert not ref[0].startswith("o2.")


@pytest.mark.parametrize("instruction, expected", [
    ("pick up the mug on the plate and put it to the left of the bowl", "bowl"),
    ("put the cream cheese box in the basket and close the cabinet", "basket"),
    ("put the chocolate pudding to the right of the plate", "plate"),
    ("put the bowl in the bottom drawer of the cabinet", "drawer"),
])
def test_placement_landmark_scopes_to_final_placement_clause(instruction, expected):
    assert extract_placement_landmark(instruction) == expected


def test_v27_slice_ratios_are_normalized_and_all_slices_positive():
    weight_sum = sum(RATIOS_V27[k] for k in V27_SLICES)
    targets = {k: round(1000 * RATIOS_V27[k] / weight_sum) for k in V27_SLICES}
    targets[V27_SLICES[-1]] += 1000 - sum(targets.values())
    assert sum(targets.values()) == 1000
    assert all(targets[k] > 0 for k in V27_SLICES)
    assert targets["second_object_reacquire"] > 0


def test_deep_basket_drop_carry_targets_demonstrated_hover(tmp_path):
    ep, cache = _basket_episode(tmp_path)
    basket = ep["snapshots"][0]["objects"][0]
    basket["top_z"] = .07
    basket["anchors"]["top"] = (.55, 0, .07)
    ep["snapshots"][-1]["eef_pose"] = [.55, .05, .18, 0, 0, 0, 1]
    ep["rpcs"][3]["args"]["xyz"] = [.55, 0, .18]
    ep["rpcs"][4]["args"]["xyz"] = [.55, .05, .03]
    ep["snapshots"][4]["eef_pose"] = [.55, 0, .18, 0, 0, 0, 1]
    ep["snapshots"][5]["eef_pose"] = [.55, .05, .03, 0, 0, 0, 1]
    cache["sam3_objects"] = ep["snapshots"][0]["objects"]
    view = reground_episode_v25(ep, cache, v27=True)
    assert any(line.startswith("carry(") and "dz=110" in line for line in view["lines"])


def test_v27_camera_relative_rims_take_priority():
    bowl = _obj(1, "blue bowl", .5)
    bowl["anchors"].update({
        "rim_north": (.5, .02, .07), "rim_south": (.5, -.02, .07),
        "rim_east": (.52, 0, .07), "rim_west": (.48, 0, .07),
        "rim_front": (.5, .02, .07), "rim_back": (.5, -.02, .07),
        "rim_left": (.48, 0, .07), "rim_right": (.52, 0, .07),
    })
    obj = scene_objects({"objects": [bowl]})[0]
    names = [name for name, _ in _anchors(obj, "approach", v27=True)]
    assert names == ["rim_front", "rim_back", "rim_left", "rim_right"]
    ref = resolve_ref_v25((.5, .02, .07), [bowl], motion="grasp", v27=True)
    assert ref and ".rim_front" in ref[0]
    assert not any(cardinal in ref[0] for cardinal in ("north", "south", "east", "west"))


def test_workspace_oow_filter_keeps_fixtures_and_held_objects():
    assert is_oow_object({"label": "ghost", "pos_xyz": (.022, 0, .02), "status": "tracked"})
    assert is_oow_object({"label": "ghost", "pos_xyz": (-.854, 0, .02), "status": "tracked"})
    assert is_oow_object({"label": "ghost", "pos_xyz": (.5, 0, .429), "status": "tracked"})
    assert not is_oow_object({"label": "cabinet", "pos_xyz": (.5, 0, .35), "status": "tracked"})
    assert not is_oow_object({"label": "microwave", "pos_xyz": (.5, 0, .35), "status": "tracked"})
    assert not is_oow_object({"label": "ghost", "pos_xyz": (.022, 0, .429), "status": "held"})


def _fixture_row(i, label, *, guard=False, split="train"):
    tier = "S0" if guard else "S2"
    return dict(
        episode_id=f"libero/libero/ep{i:05d}", task_id=label if split == "validation" else "train",
        suite=label if split == "validation" else "train", seed=0,
        source="Haodong082399/Fast-RUA-SFT-Action", split=split,
        init_state_sha256=f"{i:064x}", complete=not guard,
        loss_mask=[0, 0, 0, int(not guard), 0, 1],
        messages=[dict(role="system", content="protocol"),
                  dict(role="user", content=f"Task instruction {i}\nS2 scene mm\n"),
                  dict(role="user", content="S2 queue=[] holding=0"),
                  dict(role="assistant", content="release(w=80)"),
                  dict(role="user", content=f"{tier} queue=[] holding=0"),
                  dict(role="assistant", content="grasp(o1.top)" if guard else "move(o1.top)")],
        augmentation=V27_SLICES[0] if guard else "verified_path", subtype="A2",
    )


def _dataset(tmp_path, mutation=None):
    train = [_fixture_row(i, "train", guard=True) for i in range(150)]
    train += [_fixture_row(150+i, "train", guard=False) for i in range(5)]
    for row in train[150:155]:
        row["messages"][-1]["content"] = 'done("ok")'
    val = [_fixture_row(200+i, family, split="validation")
           for i, family in enumerate(sorted(export.FIXED_VAL_FAMILIES_V1))]
    val[0]["messages"][-1]["content"] = 'done("ok")'
    if mutation:
        mutation(train, val)
    train_path, val_path = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    _write(train_path, train)
    _write(val_path, val)
    return train_path, val_path


def test_audit_v27_clean_dataset_passes(tmp_path):
    train, val = _dataset(tmp_path)
    result = export.audit_v27_dataset(train, val, {"ladder_retention_rate": .9})
    assert result["passed"] is True


def _center_move(train, val):
    train[-1]["messages"][-2]["content"] = "S2 queue=[] holding=1\no1 basket (500,0,50) tracked"
    train[-1]["messages"][-1].update(content="move(o1.center)")


def _center_place(train, val):
    train[-1]["messages"][-2]["content"] = "S2 queue=[] holding=1\no1 basket (500,0,50) tracked"
    train[-1]["messages"][-1].update(content="place(o1.center,dz=20)")


def _move_release(train, val):
    for row in train[-3:]:
        row["messages"][-1].update(content="move(o1.top)\nrelease(w=80)")


def _oow(train, val):
    train[0]["messages"][1].update(content="Task\nS2 scene mm\no9 microwave (22,0,20) tracked")


def _dirty_label(train, val):
    train[0]["messages"][1].update(content="Task\nS2 scene mm\no9 stove’ (500,0,20) tracked")


def _move_here(train, val):
    train[-1]["messages"][-1].update(content="move(here)")
    train[-2]["messages"][-1].update(content="move(here)")


def _speculative_guard_mismatch(train, val):
    train[-1].update(
        augmentation="speculative_done_guard",
        complete=False,
        loss_mask=[0, 0, 0, 0, 0, 0, 1],
        messages=[
            dict(role="system", content="protocol"),
            dict(role="user", content="Task x\nS2 scene mm\n"),
            dict(role="user", content="S0 queue=[] holding=1"),
            dict(role="assistant", content="place(o1.top,dz=10)"),
            dict(role="user", content="!FLUSH e1->2 L0 why=speculative_done_after_barrier tcp=(0,0,0) purged=[s1] try=0/2"),
            dict(role="user", content="S1 queue=[] holding=1"),
            dict(role="assistant", content="place(o1.top,dz=10)"),
        ],
    )


def _perception_tcp_jump(train, val):
    train[-1].update(
        complete=False,
        loss_mask=[0, 0, 0, 1, 0, 0, 1],
        messages=[
            dict(role="system", content="protocol"),
            dict(role="user", content="Task x\nS2 scene mm\n"),
            dict(role="user", content="S1 queue=[] H_ms=0\ntcp=(100,100,100) holding=0 width=80"),
            dict(role="assistant", content="probe(o1)"),
            dict(role="user", content="s1 probe done"),
            dict(role="user", content="S2 queue=[] H_ms=0\ntcp=(450,100,100) holding=0 width=80"),
            dict(role="assistant", content='approach(o1.top,dz=80)'),
        ],
    )


def _second_target_missing_approach(train, val):
    train[-1].update(
        augmentation="second_object_reacquire",
        complete=False,
        loss_mask=[0, 0, 0, 1, 0, 1],
        messages=[
            dict(role="system", content="protocol"),
            dict(role="user", content="Task x\nS2 scene mm\n"),
            dict(role="user", content="S2 queue=[] holding=0"),
            dict(role="assistant", content="probe(o2)"),
            dict(role="user", content="S2 queue=[] holding=0"),
            dict(role="assistant", content='grasp(o2.top,mode="center")'),
        ],
    )


def _synthetic_hint_leak(train, val):
    train[-1]["messages"][-2]["content"] = "S2 queue=[] holding=0\nverify placement settled"


def _dangling_post_release_look(train, val):
    train[-1].update(
        augmentation="post_release_verify",
        complete=False,
        loss_mask=[0, 0, 0, 0, 0, 1],
    )
    train[-1]["messages"][-1]["content"] = 'look("agent")'


def _external_missing_sz(train, val):
    train[-1]["dataset"] = export.V27_SFT_DATASET
    train[-1]["messages"][1]["content"] = "Task x\nS2 scene mm\no1 fixture (406,-470,33) tracked id=0.90 center,grip,top"


@pytest.mark.parametrize("mutation", [
    _center_move,
    _center_place,
    _move_release,
    _oow,
    _dirty_label,
    _move_here,
    _speculative_guard_mismatch,
    _perception_tcp_jump,
    _second_target_missing_approach,
    _synthetic_hint_leak,
    _dangling_post_release_look,
    _external_missing_sz,
], ids=[
    "center-move", "center-place", "move-release", "oow", "dirty-label", "move-here",
    "spec-guard-mismatch", "tcp-jump", "missing-approach", "hint-leak", "dangling-look", "missing-sz",
])
def test_audit_v27_negative_cases_fail(tmp_path, mutation):
    train, val = _dataset(tmp_path, mutation)
    with pytest.raises(AssertionError, match="v27 dataset gate failed"):
        export.audit_v27_dataset(train, val, {"ladder_retention_rate": .9})


def test_upgrade_extra_3w_pack_adds_sz_and_recomputes_prefix_hashes():
    import hashlib
    import json
    from async_rua.context_manager.kv_prompt_v3 import PROTOCOL, PROTOCOL_V27

    msgs = [
        dict(role="system", content=PROTOCOL),
        dict(role="user", content=[dict(type="text", text=(
            "Task pick up the white cover and press it onto the fixture without releasing it\n"
            "S2 scene mm\n"
            "o1 fixture (406,-470,33) tracked id=0.90 center,grip,top left_of:o2\n"
            "o2 white cover (483,-184,12) tracked id=0.86 center,grip,top front_of:o1"
        ))]),
        dict(role="user", content="S0 queue=[] H_ms=0 predict_next_on=-\ntcp=(500,0,300) holding=0 width=85"),
        dict(role="assistant", content='approach(o2.grip,dz=90,yaw=0)\ngrasp(o2.grip+(0,0,-3),mode="center",w=32)'),
    ]
    row = dict(source="mujoco_3w_press", s1_sha256="old", messages=msgs,
               turns=[dict(assistant_index=3, vision_tier="S0", prefix_sha256="old")])
    export._upgrade_extra_pack_v27(row)
    assert row["messages"][0]["content"] == PROTOCOL_V27
    s2_txt = row["messages"][1]["content"][0]["text"]
    assert "o1 fixture (406,-470,33) tracked id=0.90 sz=44x68x66 " in s2_txt
    assert "o2 white cover (483,-184,12) tracked id=0.86 sz=46x56x24 " in s2_txt
    digest = hashlib.sha256()
    for m in row["messages"]:
        digest.update(json.dumps(m, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
    assert row["turns"][0]["prefix_sha256"] == digest.hexdigest()
