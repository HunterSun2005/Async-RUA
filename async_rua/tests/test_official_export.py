"""The dedicated SFT experiment must leave the P2 held-out split intact."""
from __future__ import annotations

import hashlib
import json

import pytest
from PIL import Image

from async_rua.scheduler.action_line_parser import parse_action_line
from async_rua.tools import batch_official, check_metadata, read_jsonl, write_row
from async_rua.tools.augment_async import RATIOS, _eligible, augment_episode
from async_rua.tools.export_official import (
    _apply_sam3_noise,
    _prepare_episode,
    _select_async_slices,
    _turns,
    clean_packs,
    partition,
)
from async_rua.tools.import_official import ASYNC_SFT_DATASET, SFT_DATASET, SOURCE
from async_rua.tools.train_qlora_v3 import dry_run, validate_pack
from async_rua.tools.transpile_trace import compact_action_line


def _meta(i=0):
    return dict(episode_id=f"libero/libero/ep{i:05d}", task_id=f"libero_goal_swap_t{i}", seed=0,
                suite="libero_goal_swap", source=SOURCE, source_success=True, source_sha256=f"{i:064x}",
                init_state_sha256=f"{100+i:064x}", revision="c"*40, instruction=f"task {i}", split="eval")


def _ep(tmp_path):
    snaps = []
    for i in range(5):
        frame = tmp_path/f"{i}.jpg"
        Image.new("RGB", (384, 384), (i*40, 10, 0)).save(frame)
        snaps.append(dict(frames=dict(wrist=str(frame), agentview=str(frame)), step=i, objects=[],
                          holding=i == 2, gripper_width=.03, eef_pose=[.4, 0., .15, 0., 0., 0., 1.]))
    return dict(_meta(), snapshots=snaps, snapshot_indices=list(range(4)),
                encoding="waypoints", rpcs=[dict(turn=1)]*4, physics_verified=True, success=True,
                transpile_valid=True, replay_verified=True,
                lines=["move(xyz(400,0,40),yaw=0)", "grasp(here,w=0)", "lift(dz=110)", "release(w=80)"])


def _audit(messages, images, mask):
    return len(images)*100, sum(mask)


def _sft_row(tmp_path):
    ep = _ep(tmp_path)
    row, = clean_packs(ep, _audit, 600)
    row.update(split="train", p2_split=ep["split"], source_success=True, source_split="train", dataset=SFT_DATASET)
    return row


def test_groups_are_transitive_and_order_independent():
    data = [_meta(i) for i in range(7)]
    data[1].update(task_id="libero_goal_lan_t0", suite="libero_goal_lan")
    data[2]["instruction"] = " TASK  1 "
    data[3]["init_state_sha256"] = data[2]["init_state_sha256"]
    folds = partition(data)
    assert folds == partition(list(reversed(data)))
    assert set(folds.values()) == {"train", "validation"}
    assert len({folds[ep["episode_id"]] for ep in data[:4]}) == 1
    with pytest.raises(ValueError, match="independent"):
        partition(data[:4])


def test_partition_prefers_variant_coverage_to_a_closer_fraction():
    data = [_meta(i) for i in range(4)]
    for i in (2, 3):
        data.append(dict(_meta(i), episode_id=f"libero/libero/ep0001{i}", suite="libero_goal_lan",
                         task_id=f"libero_goal_lan_t{i}", init_state_sha256=f"{200+i:064x}"))
    assignment = partition(data)
    for split in ("train", "validation"):
        assert {ep["suite"] for ep in data if assignment[ep["episode_id"]] == split} == {
            "libero_goal_swap", "libero_goal_lan"}


def test_action_windows_rebase_at_barriers_and_observation_changes(tmp_path):
    ep = _ep(tmp_path)
    assert list(_turns(ep)) == [(0, 2), (2, 4)]
    rows = list(clean_packs(ep, _audit, 300))
    assert [r["action_range"] for r in rows] == [[0, 2], [2, 4]]
    assert [r["launch_steps"] for r in rows] == [[0], [2]]
    assert rows[0]["messages"][1]["content"][1] != rows[1]["messages"][1]["content"][1]
    assert [line for r in rows for line in r["messages"][3]["content"].splitlines()] == ep["lines"]
    assert all(r["split"] == "eval" for r in rows)
    with pytest.raises(ValueError, match="exceeds"):
        list(clean_packs(ep, _audit, 299))
    ep["rpcs"][1] = dict(turn=2)
    assert list(_turns(ep))[:2] == [(0, 1), (1, 2)]
    ep["lines"][0] = 'py("x = 1")'
    with pytest.raises(ValueError):
        list(_turns(ep))


def test_training_requires_the_dedicated_profile(tmp_path):
    row = _sft_row(tmp_path)
    validate_pack(row, official_sft=True)
    with pytest.raises(ValueError, match="held-out"):
        validate_pack(row)
    with pytest.raises(ValueError, match="held-out"):
        validate_pack(dict(row, suite="libero_90"))
    with pytest.raises(ValueError, match="held-out"):
        validate_pack(dict(row, split="validation"), official_sft=True)
    with (tmp_path/"dataset").open("w") as stream:
        write_row(stream, row)
    assert dry_run(tmp_path/"dataset", official_sft=True)["packs"] == 1
    with pytest.raises(ValueError, match="held-out"):
        dry_run(tmp_path/"dataset")


@pytest.mark.parametrize("change", [
    dict(source_split="validation"), dict(p2_split="train"), dict(source="other"), dict(augmentation="heartbeat_keep"),
    dict(suite="libero_90"), dict(dataset="arbitrary"), dict(revision=""), dict(source_sha256="a"),
    dict(parent_physics_verified=False), dict(source_success=False), dict(recovery_verified=False,
                                                                        augmentation="observed_recovery"),
])
def test_official_metadata_cannot_use_other_inputs(tmp_path, change):
    with pytest.raises(ValueError):
        check_metadata(dict(_sft_row(tmp_path), **change), train=True, official_sft=True)


def test_resuming_batch_verifies_source_and_keeps_order(tmp_path):
    source = tmp_path/"episodes.jsonl"
    root = tmp_path/"run"
    episodes = [_meta(1), _meta(0)]
    with source.open("w") as stream:
        for ep in episodes:
            write_row(stream, ep)
    root.mkdir()
    (root/"input.json").write_text(json.dumps(dict(
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(), mode="p0")))
    for i, ep in enumerate(episodes):
        folder = root/f"{i:05d}"
        folder.mkdir()
        report = dict(directory=folder.name, stage="reconstruct", source_sha256=ep["source_sha256"],
                      episode_id=ep["episode_id"], task=ep["task_id"], seed=0, turns=2)
        (folder/"report.json").write_text(json.dumps(report))
    assert batch_official.batch(source, root, 1)["episodes"] == 2
    assert [r["episode_id"] for r in read_jsonl(root/"audit.jsonl")] == [e["episode_id"] for e in episodes]
    source.write_text("{}\n")
    with pytest.raises(ValueError, match="input mismatch"):
        batch_official.batch(source, root, 1)


def test_compact_action_line_rounds_floats_and_preserves_geometry():
    raw = (
        "move(xyz(414.66554863160854,-14.539359343811647,109.9999),"
        "q=(-0.500000000,0.500000000,-0.500000000,0.500000000))"
    )
    out = compact_action_line(raw)
    assert out == "move(xyz(414.7,-14.5,110),q=(-0.5,0.5,-0.5,0.5))"
    parsed = parse_action_line(out)
    assert parsed.ref.xyz_mm == (414.7, -14.5, 110)
    assert parsed.args["q"] == (-0.5, 0.5, -0.5, 0.5)

    diag = "move(xyz(415,-0.0000001,108),q=(-0.707106781,0.707106781,-0.000000000,0.000000000))"
    assert compact_action_line(diag) == "move(xyz(415,0,108),q=(-0.7071,0.7071,0,0))"

    integer_line = 'approach(o1.top+(-7,-1,-17),dz=155,yaw=0)'
    assert compact_action_line(integer_line) == integer_line
    py_line = 'py("robot.goto((0.4146655, 0.0, 0.1))")'
    assert compact_action_line(py_line) == py_line


def test_waypoints_async_augmentation_sam3_noise_and_v3_profile(tmp_path):
    ep = _ep(tmp_path)
    obj = dict(
        obj_id="thing_1", label="bowl", pos_xyz=[0.4, 0.0, 0.05], quat_xyzw=[0.0, 0.0, 0.0, 1.0],
        bbox_xyz=[0.08, 0.08, 0.05], conf=1.0, age_ms=0, status="tracked", last_seen_ns=0,
        color_rgb=None, short_id="o1", top_z=0.075, rim_z=None, grasp_yaw=None, grasp_width=0.04,
        anchors={"center": [0.4, 0.0, 0.05], "top": [0.4, 0.0, 0.075]}, relations=[],
        vel_xyz=[0.0, 0.0, 0.0], id_conf=1.0, version=0,
    )
    ep["snapshots"] = [dict(s, objects=[dict(obj)]) for s in ep["snapshots"]]
    ep["lines"] = [
        "move(xyz(414.66554863160854,-14.539359343811647,109.22229126394878),q=(-0.500000000,0.500000000,-0.500000000,0.500000000))",
        "grasp(here,w=0)",
        "move(xyz(415.0,25.0,150.0),q=(-0.500000000,0.500000000,-0.500000000,0.500000000))",
        "release(w=80)",
    ]

    view = _prepare_episode(ep, compact_floats=True, sam3_noise=True, seed=7)
    assert view == _prepare_episode(ep, compact_floats=True, sam3_noise=True, seed=7)
    assert view["lines"][0] == "move(xyz(414.7,-14.5,109.2),q=(-0.5,0.5,-0.5,0.5))"
    noisy_objs = [s["objects"][0] for s in view["snapshots"]]
    assert all(0.50 <= o["id_conf"] <= 0.96 and o["id_conf"] != 1.0 for o in noisy_objs)
    assert all(o["pos_xyz"] == [0.4, 0.0, 0.05] for o in noisy_objs)

    actions = [parse_action_line(l) for l in view["lines"]]
    assert set(_eligible(actions)) == set(RATIOS)
    chosen = _select_async_slices(actions, 2, seed=7, split="train", episode_id=ep["episode_id"])
    assert len(chosen) == 2 and len(set(chosen)) == 2

    for kind in RATIOS:
        for variant in (0, 1):
            row = augment_episode(view, kind, seed=7, variant=variant)
            row.update(
                dataset=ASYNC_SFT_DATASET,
                source_split="train",
                p2_split=ep["split"],
                source_success=True,
                split="train",
                async_augmented=True,
            )
            validate_pack(row, train=True, official_sft=True)
            with pytest.raises(ValueError, match="held-out"):
                validate_pack(row, train=True, official_sft=False)
            with pytest.raises(ValueError, match="unverified"):
                check_metadata(dict(row, async_augmented=False), train=True, official_sft=True)
            with pytest.raises(ValueError, match="unverified"):
                check_metadata(dict(row, dataset=SFT_DATASET), train=True, official_sft=True)
