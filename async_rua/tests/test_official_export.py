"""The dedicated SFT experiment must leave the P2 held-out split intact."""
from __future__ import annotations

import hashlib
import json

import pytest
from PIL import Image

from async_rua.tools import batch_official, check_metadata, read_jsonl, write_row
from async_rua.tools.export_official import _turns, clean_packs, partition
from async_rua.tools.import_official import SFT_DATASET, SOURCE
from async_rua.tools.train_qlora_v3 import dry_run, validate_pack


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
