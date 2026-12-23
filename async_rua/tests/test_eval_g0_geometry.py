"""Geometry, rollout telemetry and held-out export regression tests."""
from __future__ import annotations

import json

import pytest

from async_rua.eval.datasets.build_geom_sidecar import build_geom_sidecar
from async_rua.eval.datasets.build_val_diagnostic import build_val_diagnostic
from async_rua.eval.datasets.text_scene import reconstruct_turn_context_from_messages
from async_rua.scheduler.action_line_parser import parse_action_line
from async_rua.tests.test_official_export import _meta
from async_rua.tests.test_tier2_v2_dataset import _cache, _obj, _trace, _write
from async_rua.tools import export_official as ex, read_jsonl, scene_objects
from async_rua.tools.augment_async import RATIOS_V26, _Pack, augment_episode, build_clean_pack
from async_rua.tools.eval_gates_v3 import (
    G0_LIMITS, G0_LIMITS_V26, _bound_position, _geom_error, evaluate_g0, evaluate_g2, evaluate_g3,
)
from async_rua.tools.reannotate_v2 import reground_episode_v25
from async_rua.tools.train_qlora_v3 import validate_pack


@pytest.mark.parametrize("line,z", [
    ("place(o1.center)", .060), ("carry(o1.center)", .150), ("insert(o1.center,depth=20)", .030),
])
def test_object_frame_compensates_only_held_placement(line, z):
    row = dict(objects=[_obj(1, "cup", .4)], holding=True, place_frame="obj",
               eef_pose=[.5, .1, .2, 0, 0, 0, 1], held_delta_xy=[.025, -.015])
    action = parse_action_line(line)
    assert _bound_position(action, row) == pytest.approx((.375, .015, z))
    for change in (dict(holding=False), dict(place_frame="tcp"), dict(held_delta_xy=None)):
        assert _bound_position(action, dict(row, **change)) == pytest.approx((.4, 0, z))
    move = parse_action_line("move(o1.center,off=(5,10,-4))")
    assert _bound_position(move, row) == pytest.approx((.405, .01, .046))


def test_lift_and_move_here_have_comparable_endpoints():
    row = dict(eef_pose=[.35, -.02, .1, 0, 0, 0, 1])
    lift = parse_action_line("lift(dz=200)")
    move = parse_action_line("move(here,off=(0,0,228))")
    assert _geom_error(lift, move, row) == pytest.approx(2.8)
    assert _geom_error(move, lift, row) == pytest.approx(2.8)
    assert _geom_error(lift, move, {}) == 1e6
    push = parse_action_line("push_pull(here,dxyz=(5,-20,7))")
    assert _bound_position(push, row) == pytest.approx((.355, -.04, .107))


def test_pixel_hit_exact_and_nearest_use_same_camera():
    row = dict(pixel_hits={"agentview:10:20": [.4, 0, .05], "wrist:11:20": [.6, 0, .1],
                           "agentview:40:50": [.7, 0, .2]})
    for u in (10, 11):
        action = parse_action_line(f"approach(px(agentview,{u},20),dz=50)")
        assert _bound_position(action, row) == pytest.approx((.4, 0, .1))
        assert _bound_position(action, {}) is None


def test_rim_equivalence_does_not_change_physical_distance():
    cup = _obj(1, "cup", .4)
    cup["anchors"].update(rim_north=[.4, .02, .07], rim_south=[.4, -.02, .07])
    rows = [dict(ground_truth="grasp(o1.rim_north)", prediction="grasp(o1.rim_south)", objects=[cup])]
    legacy, v26 = evaluate_g0(rows), evaluate_g0(rows, profile="v26")
    assert legacy["checks"].keys() == G0_LIMITS.keys()
    assert v26["checks"].keys() == G0_LIMITS_V26.keys()
    assert legacy["metrics"]["ref_acc"] == 0 and v26["metrics"]["ref_acc"] == 1
    for report in (legacy, v26):
        metrics = report["metrics"]
        assert metrics["ref_acc_strict"] == 0 and metrics["ref_acc_rim_equiv"] == 1
        assert metrics["geom_err_bound_contact_median_cm"] == pytest.approx(4)
        assert metrics["geom_err_bound_contact_p90_cm"] == pytest.approx(4)


def test_geometry_coverage_counts_missing_predictions_and_fails_closed():
    rows = [dict(ground_truth="approach(o1)\ngrasp(o1)", prediction="approach(o1,dz=85)",
                 objects=[_obj(1, "ball", .4)]), dict(ground_truth="keep()", prediction="wait(50)")]
    result = evaluate_g0(rows, profile="v26")
    m = result["metrics"]
    assert (m["geom_bound_pairs"], m["geom_target_pairs"]) == (1, 2)
    assert m["geom_bound_coverage"] == m["sentinel_rate"] == .5
    assert m["first_primitive_acc"] == .5 and m["first_primitive_acc_nontrivial"] == 1
    assert m["geom_err_finite_median_cm"] == m["geom_err_finite_p90_cm"] == pytest.approx(.5)
    assert m["geom_err_bound_median_cm"] == m["geom_err_bound_hover_median_cm"] == pytest.approx(.5)
    assert not result["checks"]["geom_bound_coverage"]
    assert not result["checks"]["geom_err_bound_contact_median_cm"]
    missing = evaluate_g0([dict(ground_truth="move(o1)", prediction="")], profile="v26")
    assert missing["metrics"]["geom_err_finite_median_cm"] is None
    assert missing["metrics"]["geom_err_bound_p90_cm"] is None and not missing["passed"]


def test_text_scene_replays_only_observed_prefix():
    messages = [
        dict(role="user", content=[dict(type="text", text=(
            "Task transfer\nS2 scene mm\no1 blue cup (450,0,50) tracked id=0.87 center,rim,top left_of:o2\n"
            "o2 plate (620, 10, 25) tracked id=0.91 center,top")), dict(type="image_url")]),
        dict(role="user", content="S1 queue=[]\ntcp=(430, 0, 150) holding=0 width=80"),
        dict(role="assistant", content="grasp(o1.rim)"),
        dict(role="user", content="S0 queue=[]\no1 blue cup (475,-10,95) held id=0.82 center,rim,top\n"
                                  "tcp=(460, -10, 98) holding=1 width=16"),
        dict(role="user", content="!FLUSH e1->2 L2 why=contact tcp=(465,-15,100) purged=[]"),
        dict(role="user", content="[PREDICTED_END] in=50ms tcp=(900,0,0)"),
        dict(role="assistant", content="carry(o2.top)"),
        dict(role="user", content="tcp=(700, 0, 100) holding=1 width=12"),
    ]
    row = reconstruct_turn_context_from_messages(messages, 6)
    cup, plate = scene_objects(row)
    assert cup.label == "blue cup" and cup.status == "held" and cup.id_conf == .82
    assert plate.pos_xyz == pytest.approx([.62, .01, .025])
    assert row["eef_pose"][:3] == pytest.approx([.465, -.015, .1])
    assert row["holding"] and row["held_delta_xy"] == pytest.approx([.01, .005])
    assert row["place_frame"] == "obj" and row["anchors_partial"] and row["bound_source"] == "text"
    assert reconstruct_turn_context_from_messages(messages, 8)["held_delta_xy"] is None


@pytest.fixture
def episode(tmp_path):
    parent = _trace(tmp_path, "waypoints")
    cache = _cache(parent)
    cache["rpc_pixel_hits"]["1"] = dict(u=101, v=79, xy_err_mm=3, dz_mm=0, bp_xyz=[.4, 0, .07])
    return parent, cache, reground_episode_v25(parent, cache)


def test_geom_sink_keeps_pack_bytes_and_captures_turn_state(episode):
    _, _, ep = episode
    snap = ep["snapshots"][3]

    def render(sink):
        pack = _Pack(ep, scene_objects(ep["snapshots"][0]), v25=True, geom_sink=sink)
        pack.turn(["carry(o2.top)"], snap, tier="S1")
        return json.dumps(pack.result("verified_path", 0), separators=(",", ":")).encode()

    sink = []
    assert render(None) == render(sink)
    context, = sink
    assert context["holding"] and context["held_delta_xy"] == pytest.approx([0., 0.])
    assert context["objects"][0]["anchors"] == snap["objects"][0]["anchors"]
    assert context["frame_sizes"] == {"agentview": [384, 384], "wrist": [256, 256]}
    assert context["pixel_hits"]["agentview:101:79"] == [.4, 0, .07]
    assert context["eef_pose"] == snap["eef_pose"] and context["gripper_width"] == snap["gripper_width"]


@pytest.mark.parametrize("split", ["validation", "eval", "validation_diagnostic"])
def test_heldout_augmentation_cannot_enter_training(episode, split):
    ep = dict(episode[2], split=split)
    if split != "eval":
        with pytest.raises(ValueError):
            augment_episode(ep, "heartbeat_keep", profile="v26")
    sink = []
    row = augment_episode(ep, "heartbeat_keep", profile="v26", geom_sink=sink, allow_heldout_eval=True)
    assert ep["split"] == split
    assert row["split"] == "validation_diagnostic" and row["selection_use"] is False
    assert [t["prefix_sha256"] for t in row["turns"]] == [s["prefix_sha256"] for s in sink]
    with pytest.raises(ValueError, match="split|held-out"):
        validate_pack(row, train=True)


def test_rollouts_policy_timing_and_invariant_audit():
    details = dict(ttfa_s=4., policy_ttfa_s=.7, overlap=.1, overlap_v2=.8, l2_attempts=0, l2_recovered=0,
                   stale_commands=0, ghosts=0, l3_false_triggers=0)
    row = dict(success=True, details=details)
    report = evaluate_g2([row])
    assert report["passed"] and report["ttfa_source"] == "policy"
    assert report["metrics"]["ttfa_p90_s"] == .7 and report["metrics"]["overlap"] == .8
    timed = [dict(row, details=dict(details, overlapped_infer_s=t, consumed_infer_span_s=s))
             for t, s in ((.1, 1), (8, 9))]
    assert evaluate_g2(timed)["metrics"]["overlap"] == pytest.approx(.81)
    assert evaluate_g2([dict(row, details=dict(ttfa_s=1., overlap=.7))])["ttfa_source"] == "legacy_e2e"
    with pytest.raises(ValueError, match="telemetry"):
        evaluate_g2([dict(row, details=dict(details, overlap_v2=1.1))])
    assert not evaluate_g3([row])["passed"]
    audit = evaluate_g3([row], require_l2_faults=False)
    assert audit["passed"] and audit["metrics"]["l2_recovery"] == 1.
    with pytest.raises(ValueError, match="telemetry"):
        evaluate_g3([dict(row, details=dict(details, ghosts=None))], require_l2_faults=False)


def test_builders_reproduce_frozen_prefixes_and_audit_leakage(tmp_path, episode, monkeypatch):
    parent, cache, view = episode
    validation = tmp_path/"validation.jsonl"
    row = build_clean_pack(dict(view, _include_done=True))
    row["split"] = "validation"
    _write(validation, [row])
    digest = ex._sha256(validation)
    train = dict(_meta(2), split="train")
    _write(tmp_path/"train.jsonl", [train])
    _write(tmp_path/"partitions.jsonl", [dict(_meta(), split="validation"), train,
                                         dict(_meta(3), split="validation", stage="v25_rejected")])
    _write(tmp_path/"verified.jsonl", [parent, train])
    _write(tmp_path/"cache.jsonl", [cache, train])
    kwargs = dict(run_dir=tmp_path, sam3_cache=tmp_path/"cache.jsonl")

    def ladder(parents, cached, *, workers, seed):
        assert list(parents) == list(cached) == [parent["episode_id"]]
        assert workers == 4 and seed == 0
        return [view], {"L0": 1}

    monkeypatch.setattr(ex, "run_parallel_ladder_v25", ladder)
    result = build_geom_sidecar(tmp_path, **kwargs)
    sidecar = tmp_path/"validation.geom.jsonl"
    assert result["prefix_matches"] == len(row["turns"]) and result["sha256"] == ex._sha256(sidecar)
    assert [c["prefix_sha256"] for c in read_jsonl(sidecar)] == [t["prefix_sha256"] for t in row["turns"]]
    # Simulate a different ladder outcome and recover the original verified view.
    monkeypatch.setattr(ex, "run_parallel_ladder_v25", lambda *a, **kw: ([], {"rejected": 1}))
    reloaded = build_geom_sidecar(tmp_path, **kwargs)
    assert reloaded["loaded_frozen_levels"] == [parent["episode_id"]]
    assert reloaded["sha256"] == result["sha256"]
    with pytest.raises(ValueError, match="distinct"):
        build_geom_sidecar(tmp_path, output_path=validation, **kwargs)
    out = tmp_path/"diag"
    summary = build_val_diagnostic(tmp_path, out, max_per_slice=1, **kwargs)
    assert summary["slices"] == dict.fromkeys(RATIOS_V26, 1)
    assert summary["validation_sha256"] == ex._sha256(validation) == digest
    assert summary["turns"] == len(list(read_jsonl(out/"val_diagnostic.geom.jsonl")))
    for pack in read_jsonl(out/"val_diagnostic.jsonl"):
        assert pack["dataset"].endswith("_diag") and pack["selection_use"] is False
        assert pack["split"] == "validation_diagnostic" and pack["episode_id"] == parent["episode_id"]
    for line in (out/"SHA256SUMS").read_text().splitlines():
        sha, name = line.split()
        assert sha == ex._sha256(out/name)
    for change in (dict(episode_id=parent["episode_id"]), dict(init_state_sha256=parent["init_state_sha256"]),
                   dict(task_id="libero_goal_lan_t0"), dict(instruction="  TASK   0 ")):
        _write(tmp_path/"train.jsonl", [dict(train, **change)])
        with pytest.raises(ValueError, match="overlap"):
            build_val_diagnostic(tmp_path, out, **kwargs)
    # A different replay image must never replace an already verified sidecar.
    parent["snapshots"][0]["frames"] = dict(parent["snapshots"][1]["frames"], agentview=str(tmp_path/"1.jpg"))
    _write(tmp_path/"verified.jsonl", [parent])
    with pytest.raises(ValueError, match="prefix mismatch"):
        build_geom_sidecar(tmp_path, **kwargs)
    assert ex._sha256(sidecar) == result["sha256"] and ex._sha256(validation) == digest
