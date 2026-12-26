from __future__ import annotations

import random
from pathlib import Path

from PIL import Image

from async_rua.eval.cli import _parser
from async_rua.eval.runners.g0_offline import score_diagnostic_slices
from async_rua.scheduler.action_line_parser import parse_action_line
from async_rua.tools.augment_async import (_Pack, _dispatch_retry, augment_episode,
                                           permute_episode_object_ids)
from async_rua.tools.import_official import (SOURCE, V27_NEW_SLICES, V27_SFT_DATASET,
                                              V27_SLICES, check_sft_metadata, identity)


def _official(**extra):
    row = dict(episode_id="libero_90/libero_90/ep00000", suite="libero_90",
               task_id="libero_90_t0", seed=0, source=SOURCE, split="train",
               source_success=True, p2_split="eval", source_split="train",
               revision="a" * 40, source_sha256="b" * 64,
               dataset=V27_SFT_DATASET, augmentation="verified_path",
               parent_physics_verified=True)
    row.update(extra)
    return row


def test_libero90_identity_and_v27_metadata():
    assert identity(dict(task="libero_90_t0", episode="libero_90/libero_90/ep00000",
                         seed=0, benchmark="libero", episode_success=True))[0] == "libero_90"
    assert identity(dict(task="libero_90_t89", episode="libero_90/libero_90/ep00089",
                         seed=89, benchmark="libero", episode_success=True))[2] == 89
    for task in ("libero_90_t90", "libero_goal_swap_t10"):
        try:
            identity(dict(task=task, episode="libero/libero/ep00000", seed=0,
                          benchmark="libero", episode_success=True))
        except ValueError:
            pass
        else:
            raise AssertionError(task)
    for kind in V27_SLICES:
        check_sft_metadata(_official(augmentation=kind, async_augmented=True))
    for suite, source, task in (("libero_90", "p2", "libero_90_t0"),
                                ("mujoco", "mujoco_3w_press", "mujoco_3w_press_t0")):
        check_sft_metadata(dict(_official(augmentation="x", source=source, suite=suite,
                                         task_id=task, split="train", p2_split="train",
                                         source_split="train", seal_success=True,
                                         init_state_sha256="c" * 64)))


def test_permutation_remaps_relations_and_action_tokens():
    ep = dict(snapshots=[dict(objects=[dict(short_id="o1", relations=["on:o2", "between(o1,o2)"]),
                                      dict(short_id="o2", relations=["near:o1", "left_of:o2"])])],
             lines=["approach(o1.top)", "move(mid(o1,o2))", "probe(o1)", 'probe(q="o1")'])
    out = permute_episode_object_ids(ep, random.Random(4))
    assert out["o_perm"] and set(out["o_perm_map"]) == {"o1", "o2"}
    assert out["lines"][-1] == 'probe(q="o1")'
    for line in out["lines"][:3]:
        parse_action_line(line)
    assert out["snapshots"][0]["objects"][0]["short_id"] == out["o_perm_map"]["o1"]
    assert out["snapshots"][0]["objects"][0]["relations"][0] == "on:" + out["o_perm_map"]["o2"]


def test_permutation_remaps_pixels_together_with_object_ids():
    ep = dict(snapshots=[dict(objects=[dict(short_id="o1", relations=[]), dict(short_id="o2", relations=[])],
                         pixels={"agentview": {"o1": [100, 100], "o2": [200, 200]}})],
             lines=["approach(o1.top)", "approach(o2.top)"])
    out = permute_episode_object_ids(ep, random.Random(4))
    assert out["snapshots"][0]["pixels"]["agentview"] == {
        out["o_perm_map"]["o1"]: [100, 100], out["o_perm_map"]["o2"]: [200, 200]
    }


def test_v27_force_retry_is_probe_only_before_regrasp(tmp_path: Path):
    image = tmp_path / "frame.png"
    Image.new("RGB", (32, 32), "white").save(image)
    obj = dict(short_id="o1", obj_id="o1", label="cube", pos_xyz=(0, 0, 1),
               bbox_xyz=(.1, .1, .1), quat_xyzw=(0, 0, 0, 1), conf=1.0, age_ms=0,
               anchors={"top": (0, 0, 1.05)}, relations=[], status="tracked", id_conf=1.0)
    snap = dict(frames={"agentview": str(image), "wrist": str(image)}, objects=[obj],
                eef_pose=[0, 0, 0, 0, 0, 0, 1], holding=False, gripper_width=.08)
    ep = dict(episode_id="force", instruction="pick", snapshots=[snap, dict(snap, terminal=True)],
              snapshot_indices=[0, 0], lines=['approach(o1.top,dz=80)', 'grasp(o1.top,mode="center")'],
              source="teacher", split="eval", suite="libero_90", task_id="libero_90_t0", seed=0,
              init_state_sha256="c" * 64, success=True, transpile_valid=True, replay_verified=True)
    row = augment_episode(ep, "l2_replan_retry", profile="v27", variant=0)
    assistant = [m["content"] for m in row["messages"] if m["role"] == "assistant"]
    assert assistant[row["counterfactual_turn"]] == "probe(o1)"
    assert "grasp(" not in assistant[row["counterfactual_turn"]]
    assert "dz=120" in assistant[row["counterfactual_turn"] + 1]
    scored = score_diagnostic_slices([{
        "augmentation": "l2_replan_retry", "diagnostic_turn": True,
        "ground_truth": "probe(o1)\ngrasp(o1.grip,mode=\"center\")",
        "prediction": "probe(o1)\ngrasp(o1.grip,mode=\"center\")",
        "previous_action": "grasp(o1.top,mode=\"center\")",
    }])
    assert scored["l2_replan_retry"]["strategy_change_acc"] == 1.0


def test_dispatch_retry_prefers_camera_relative_rim():
    snap = {"holding": False, "objects": [{"short_id": "o1", "obj_id": "o1", "label": "basket",
            "pos_xyz": (0, 0, 1), "bbox_xyz": (.2, .2, .1), "quat_xyzw": (0, 0, 0, 1),
            "conf": 1.0, "age_ms": 0, "anchors": {"rim_front": (0, 0, 1),
            "rim_north": (0, 0, 1)}, "relations": [], "status": "tracked", "id_conf": 1.0}]}
    action = parse_action_line("approach(o1.top)")
    assert "rim_front" in _dispatch_retry([action], 0, snap, profile="v27")


def test_eval_cli_v27_prompt_flags():
    args = _parser().parse_args(["rollout", "--som-mode", "id_pill", "--prompt-profile", "v27",
                                 "--seed-distractor-prompts"])
    assert (args.som_mode, args.prompt_profile, args.seed_distractor_prompts) == ("id_pill", "v27", True)


def test_v27_pack_uses_protocol_and_shared_som_encoder(tmp_path: Path):
    image = tmp_path / "frame.png"
    Image.new("RGB", (32, 32), "white").save(image)
    obj = dict(short_id="o1", obj_id="o1", label="cube", pos_xyz=(0.0, 0.0, 1.0),
               bbox_xyz=(.1, .1, .1), quat_xyzw=(0, 0, 0, 1), conf=1.0, age_ms=0,
               anchors={"top": (0.0, 0.0, 1.05)}, relations=[], status="tracked", id_conf=1.0)
    ep = dict(episode_id="e", instruction="pick", snapshots=[dict(frames={"agentview": str(image), "wrist": str(image)},
             objects=[obj], eef_pose=[0, 0, 0, 0, 0, 0, 1], holding=False, gripper_width=.08)],
             source="x", split="eval", suite="libero_90", task_id="libero_90_t0", seed=0)
    pack = _Pack(ep, [__import__("async_rua.tools", fromlist=["scene_objects"]).scene_objects(ep["snapshots"][0])[0]],
                 v25=True, prompt_profile="v27", som_mode="id_pill")
    assert "Camera-relative rim anchors" in pack.ctx.build_messages()[0]["content"]
    assert "sz=" in pack.ctx.build_messages()[1]["content"][0]["text"]


def test_new_v27_slices_emit_parseable_recovery(tmp_path: Path):
    image = tmp_path / "frame.png"
    Image.new("RGB", (32, 32), "white").save(image)
    def obj(sid, x):
        return dict(short_id=sid, obj_id=sid, label="cube", pos_xyz=(x, 0, 1),
                    bbox_xyz=(.1, .1, .1), quat_xyzw=(0, 0, 0, 1), conf=1.0, age_ms=0,
                    anchors={"top": (x, 0, 1.05)}, relations=[], status="tracked", id_conf=1.0)
    scene = [obj("o1", 0), obj("o2", .2)]
    snap = dict(frames={"agentview": str(image), "wrist": str(image)}, objects=scene,
                eef_pose=[0, 0, 0, 0, 0, 0, 1], holding=False, gripper_width=.08)
    ep = dict(episode_id="e", instruction="move two cubes", snapshots=[snap, dict(snap, terminal=True)],
              snapshot_indices=[0] * 6,
              lines=['approach(o1.top,dz=80)', 'grasp(o1.top,mode="center")',
                     'place(o1.top,dz=10)', 'approach(o2.top,dz=80)',
                     'grasp(o2.top,mode="center")', 'place(o2.top,dz=10)'],
              source="teacher", split="eval", suite="libero_90", task_id="libero_90_t0", seed=0,
              init_state_sha256="c" * 64, success=True, transpile_valid=True, replay_verified=True)
    for kind in V27_NEW_SLICES:
        for variant in range(4):
            row = augment_episode(ep, kind, profile="v27", variant=variant)
            for message in row["messages"]:
                if message["role"] == "assistant":
                    for line in message["content"].splitlines():
                        parse_action_line(line)
            assert not any(
                'done("ok")' in message["content"]
                and "holding=1" in (previous["content"][0]["text"] if isinstance(previous["content"], list) else previous["content"])
                for previous, message, learn in zip(row["messages"], row["messages"][1:], row["loss_mask"][1:])
                if message["role"] == "assistant" and learn == 1
            )
            for message in row["messages"]:
                if message["role"] == "user":
                    txt = message["content"][0]["text"] if isinstance(message["content"], list) else message["content"]
                    for banned in ("verify placement settled", "complete release before done",
                                   "first object placed; second target remains", "camera-relative rim retry"):
                        assert banned not in txt


def test_v271_slice_semantics_and_zero_tcp_jump(tmp_path: Path):
    import math
    import re
    from async_rua.tools.train_qlora_v3 import validate_pack

    image = tmp_path / "frame.png"
    Image.new("RGB", (64, 64), "white").save(image)

    def obj(sid, label, x):
        return dict(short_id=sid, obj_id=sid, label=label, pos_xyz=(x, 0.0, 0.05),
                    bbox_xyz=(.08, .08, .06), quat_xyzw=(0, 0, 0, 1), conf=0.95, age_ms=0,
                    anchors={"top": (x, 0.0, 0.08), "grip": (x, 0.0, 0.05)},
                    relations=[], status="tracked", id_conf=0.95)

    scene = [obj("o1", "cube", 0.35), obj("o2", "mug", 0.55), obj("o3", "plate", 0.45)]
    s0 = dict(frames={"agentview": str(image), "wrist": str(image)}, objects=scene,
              eef_pose=[0.35, 0.0, 0.18, 0, 0, 0, 1], holding=False, gripper_width=.08)
    s_hold1 = dict(s0, eef_pose=[0.45, 0.0, 0.16, 0, 0, 0, 1], holding=True, gripper_width=.02)
    s_post1 = dict(s0, eef_pose=[0.45, 0.0, 0.12, 0, 0, 0, 1], holding=False, gripper_width=.08)
    s_grasp2 = dict(s0, eef_pose=[0.55, 0.0, 0.13, 0, 0, 0, 1], holding=False, gripper_width=.08)
    s_hold2 = dict(s0, eef_pose=[0.45, 0.02, 0.16, 0, 0, 0, 1], holding=True, gripper_width=.02)
    s_term = dict(s0, eef_pose=[0.45, 0.02, 0.12, 0, 0, 0, 1], holding=False, gripper_width=.08, terminal=True)
    ep = dict(
        episode_id="libero_90/libero_90/ep00001", instruction="place cube and mug on plate",
        snapshots=[s0, s_hold1, s_post1, s_grasp2, s_hold2, s_term],
        snapshot_indices=[0, 0, 1, 2, 3, 4],
        lines=[
            "approach(o1.grip,dz=80)", 'grasp(o1.grip,mode="center")', "place(o3.top,dz=15)",
            "approach(o2.grip,dz=80)", 'grasp(o2.grip,mode="center")', "place(o3.top,dz=15)",
        ],
        source="teacher", split="eval", suite="libero_90", task_id="libero_90_t1", seed=0,
        init_state_sha256="d" * 64, success=True, transpile_valid=True, replay_verified=True,
    )

    # 1. speculative_done_guard: after-barrier (variant=0 -> S2, holding=0) vs while-holding (variant=1 -> S1, holding=1)
    r_after = augment_episode(ep, "speculative_done_guard", profile="v27", variant=0)
    validate_pack(dict(r_after, split="train"), train=False)
    idx0 = next(i for i, l in enumerate(r_after["loss_mask"]) if l == 1)
    u0 = r_after["messages"][idx0 - 1]["content"][0]["text"]
    assert r_after["subtype"] == "speculative_done_after_barrier"
    assert u0.startswith("S2 ") and "holding=0" in u0

    r_hold = augment_episode(ep, "speculative_done_guard", profile="v27", variant=1)
    validate_pack(dict(r_hold, split="train"), train=False)
    idx1 = next(i for i, l in enumerate(r_hold["loss_mask"]) if l == 1)
    u1 = r_hold["messages"][idx1 - 1]["content"][0]["text"]
    assert r_hold["subtype"] == "done_while_holding"
    assert u1.startswith("S1 ") and "holding=1" in u1
    assert r_hold["messages"][idx1]["content"].startswith("place(")

    # 2. second_object_reacquire: 0.0 mm TCP jump across look/probe and approach preserved before second grasp
    r_reacq = augment_episode(ep, "second_object_reacquire", profile="v27", variant=0)
    validate_pack(dict(r_reacq, split="train"), train=False)
    sup_actions = [parse_action_line(line).name
                   for m, l in zip(r_reacq["messages"], r_reacq["loss_mask"])
                   if m["role"] == "assistant" and l == 1
                   for line in m["content"].splitlines()]
    first_grasp = sup_actions.index("grasp")
    assert "approach" in sup_actions[:first_grasp]
    msgs = r_reacq["messages"]
    for i, (m, l) in enumerate(zip(msgs, r_reacq["loss_mask"])):
        if m["role"] == "assistant" and l == 1 and parse_action_line(m["content"].splitlines()[0]).name in ("look", "probe"):
            prev_u = msgs[i - 1]["content"]
            prev_txt = prev_u[0]["text"] if isinstance(prev_u, list) else prev_u
            next_txt = next(
                (mm["content"][0]["text"] if isinstance(mm["content"], list) else mm["content"])
                for mm in msgs[i + 1:]
                if mm["role"] == "user" and (isinstance(mm["content"], list) or mm["content"].startswith(("S0 ", "S1 ", "S2 ")))
            )
            p1 = tuple(map(int, re.search(r"tcp=\(([-0-9]+),\s*([-0-9]+),\s*([-0-9]+)\)", prev_txt).groups()))
            p2 = tuple(map(int, re.search(r"tcp=\(([-0-9]+),\s*([-0-9]+),\s*([-0-9]+)\)", next_txt).groups()))
            assert math.dist(p1, p2) == 0.0

    # 3. post_release_verify: verified_done (variant=0), missed_regrasp (variant=2), continue_next_target (variant=3)
    outcomes = {}
    for v in (0, 2, 3):
        rv = augment_episode(ep, "post_release_verify", profile="v27", variant=v)
        validate_pack(dict(rv, split="train"), train=False)
        outcomes[v] = rv["verify_outcome"]
        sup_turns = [m["content"] for m, l in zip(rv["messages"], rv["loss_mask"]) if m["role"] == "assistant" and l == 1]
        assert len(sup_turns) >= 2 and not sup_turns[-1].startswith("look(")
    assert outcomes == {0: "verified_done", 2: "missed_regrasp", 3: "continue_next_target"}
