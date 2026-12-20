"""Stage P2 contract tests. No remote services, accelerator or 27B weights."""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, replace

import pytest
from PIL import Image

from async_rua.context_manager.kv_prompt_v3 import AppendOnlyContextManagerV3
from async_rua.contracts.mocks import MockRobotHAL
from async_rua.contracts.types import ActionCommand, CommandResult, InFlightStatus, SceneObject, TaskEvalResult
from async_rua.contracts.types_v3 import CommitConditions, PlanSegment
from async_rua.flush_guard.epoch_guard_v3 import commit_ready
from async_rua.perception_daemon.affordance import compute_affordances
from async_rua.scheduler.action_line_parser import parse_action_line, parse_action_lines
from async_rua.scheduler.streaming_engine import BindingError, LateBinder, StreamingEngineV3
from async_rua.tools import EVAL_SUITES, read_jsonl, scene_objects, write_row
from async_rua.tools.augment_async import RATIOS, augment_dataset, augment_episode
from async_rua.tools.collect_teacher import _goto_args, check_suite, collect_teacher
from async_rua.tools.eval_gates_v3 import (
    G0_LIMITS, audit_train_eval_leakage, evaluate_g0, evaluate_g1, evaluate_g2, evaluate_g3,
)
from async_rua.tools.merge_lora_fp8 import main as merge_main
from async_rua.tools.train_qlora_v3 import (
    QLoRAConfigV3,
    _discover_fsdp_wrap_classes,
    _make_peft_fsdp_policy,
    build_assistant_loss_mask,
    compute_eval_steps,
    discover_lora_targets,
    dry_run as train_dry_run,
    main as train_main,
    plan_epoch_steps,
    plan_eval_shards,
    validate_pack,
)
from async_rua.tools.transpile_trace import main as transpile_main, resolve_anchor, transpile_episode


@pytest.fixture(scope="module")
def collected(tmp_path_factory):
    path = tmp_path_factory.mktemp("offline")/"teacher.jsonl"
    assert collect_teacher(path, seeds=[0, 0, 1]) == 2
    return path, list(read_jsonl(path))


def test_collect_teacher_anti_leakage_and_mujoco_smoke(collected, tmp_path):
    for suite in EVAL_SUITES:
        with pytest.raises(ValueError, match="held-out"):
            collect_teacher(tmp_path/"blocked.jsonl", suite=suite, backend="libero")
        check_suite(suite, allow_eval_suite=True)
    check_suite("libero_90")
    with pytest.raises(ValueError):
        check_suite("libero_spatial_swap")
    path, rows = collected
    assert collect_teacher(path, seeds=[0]) == 0
    assert len({r["init_state_sha256"] for r in rows}) == len(list(read_jsonl(path))) == 2
    for row in rows:
        assert row["success"] and row["steps"] > 100 and len(row["rpcs"]) == 7
        assert row["split"] == "train" and row["rpcs"][2]["holding"] is True
        snap = row["snapshots"][0]
        assert snap["affordance"] and snap["spatial_graph"]
        assert all(o.short_id and "top" in o.anchors for o in scene_objects(snap))
        for cam in ("wrist", "agentview"):
            with Image.open(snap["frames"][cam]) as image:
                assert image.format == "JPEG" and image.size == (384, 384)
        ep = transpile_episode(row, verify_replay=True)
        assert ep.replay_verified and len(ep.lines) == 5
        assert ep.lines[-1].startswith("place(o1.top,dz=")


def test_libero_proxy_relative_motion_and_replay_drop(collected):
    # Libero's single-arm proxy always sends one positional slot for xyz.
    cmd = ActionCommand("lift", 1, "T1_BLENDABLE", "move_to", {"target_xyz": [.44, -.13, .184]})
    kw = {"by": (0, 0, .16)}
    relative = _goto_args(cmd, (None,), kw)
    assert relative["by"] == [0, 0, .16]
    assert "by" not in _goto_args(cmd, ([.44, -.13, .024],), kw)
    trace = copy.deepcopy(collected[1][0])
    trace["rpcs"][3]["args"] = relative
    ep = transpile_episode(trace, verify_replay=True)
    assert ep.replay_verified and "lift(dz=160)" in ep.lines
    trace["rpcs"][3]["holding"] = False
    assert not transpile_episode(trace, verify_replay=True).replay_verified


def test_transpiler_does_not_use_future_tracks(collected):
    trace = copy.deepcopy(collected[1][0])
    trace["snapshots"][0]["objects"] = []
    ep = transpile_episode(trace, verify_replay=True)
    assert ep.replay_verified and ep.lines[0].startswith("approach(xyz(")
    assert ep.lines[1].startswith("grasp(o2.center")
    trace["snapshots"][0]["rpc_index"] = 1
    assert not transpile_episode(trace).transpile_valid


def _scene():
    def obj(label, xyz, size, oid):
        raw = SceneObject(oid, label, xyz, (0, 0, 0, 1), size, .54, 0, "tracked")
        return compute_affordances(raw, oid, tcp_xyz=(.42, -.2, .20))

    return [obj("black bowl", (.42, -.1, .04), (.12, .12, .08), "o1"),
            obj("cabinet handle", (.55, -.12, .12), (.03, .03, .03), "o2"),
            obj("tray", (.47, .16, .02), (.2, .2, .04), "o3")]


def test_transpile_trace_idioms_and_replay_verification(collected, tmp_path):
    scene = _scene()
    raw = copy.deepcopy(collected[1][0])
    raw["snapshots"] = [dict(raw["snapshots"][0], objects=list(map(asdict, scene)))]
    raw["rpcs"] = [{"name": name, "args": args} for name, args in [
        ("look", {}), ("to_world", {}), ("find", {}),
        ("goto", {"xyz": [.436, -.16, .18]}), ("measure", {}),
        ("goto", {"xyz": [.436, -.16, .08]}), ("gripper", {"opening": "close"}),
        ("goto", {"by": [0, 0, .12]}), ("goto", {"xyz": [.47, .16, .15]}),
        ("goto", {"xyz": [.47, .16, .05]}), ("gripper", {"opening": "open"}),
        ("arc", {"center": [.55, -.12, .12], "deg": 15}),
        ("measure", {}), ("goto", {"xyz": [.435, -.16, .08]}),
        ("goto", {"xyz": [.3, .3, .2]}), ("custom", {"code": "robot.goto((0.4,0,0.2))"}),
    ]]
    ep = transpile_episode(raw, verify_replay=True)
    assert ep.transpile_valid and ep.replay_verified, ep.error
    assert ep.lines[:7] == [
        "probe(o1.rim)", "approach(o1.rim+(16,0,0),dz=100)",
        'grasp(o1.rim+(16,0,0),mode="rim")', "lift(dz=120)",
        "carry(o3.top,dz=110)", "place(o3.top,dz=10)", "arc(o2.handle,deg=15)",
    ]
    assert ep.lines[7:9] == ["move(o1.rim+(15,0,0))", "move(xyz(300,300,200))"]
    assert ep.py_escape_rate == .1 and len(ep.token_estimates) == 4
    assert all(parse_action_lines(turn) for turn in ep.turns)
    assert ep.lines == transpile_episode(raw).lines
    assert resolve_anchor([.429, -.16, .08], scene) == "o1.rim"
    assert resolve_anchor([.43, -.16, .08], scene) == "o1.rim+(10,0,0)"
    assert resolve_anchor([.46, -.16, .08], scene) == "o1.rim+(40,0,0)"
    assert resolve_anchor([.461, -.16, .08], scene).startswith("xyz(")
    assert any("arc(" in m["content"] for m in augment_episode(ep, "longtail_robustness")["messages"]
               if m["role"] == "assistant")
    pick = transpile_episode(dict(raw, rpcs=raw["rpcs"][:7]), verify_replay=True)
    missed = copy.deepcopy(pick.trace)
    missed["rpcs"][-1]["holding"] = False
    assert not transpile_episode(missed, verify_replay=True).replay_verified
    retry = augment_episode(pick, "flush_recovery", variant=2)
    responses = [m["content"] for m in retry["messages"] if m["role"] == "assistant"]
    assert responses[-2:] == ["approach(o1.rim_north,dz=120)", 'grasp(o1.rim_north,mode="rim")']
    handle = transpile_episode(dict(raw, rpcs=[
        {"name": "goto", "args": {"xyz": [.55, -.12, .14]}},
        {"name": "goto", "args": {"xyz": [.55, -.12, .12]}},
        {"name": "gripper", "args": {"opening": 0}},
    ]))
    assert handle.lines[-1] == 'grasp(o2.handle,mode="handle")'
    raw["rpcs"][-1]["args"]["code"] = "open('unsafe')"
    assert not transpile_episode(raw).transpile_valid
    raw["rpcs"] = [{"name": "goto", "args": {"xyz": [2., .1, .1]}}]
    assert not transpile_episode(raw, verify_replay=True).replay_verified
    source, output = tmp_path/"mixed.jsonl", tmp_path/"replayed.jsonl"
    with source.open("w") as stream:
        write_row(stream, collected[1][1])
        write_row(stream, raw)
    transpile_main(["--input", str(source), "--output", str(output), "--verify-replay"])
    assert [r["episode_id"] for r in read_jsonl(output)] == [collected[1][1]["episode_id"]]

    # Both binding and commit must respect an explicit stricter threshold.
    state = MockRobotHAL().get_state()
    seg = PlanSegment("s", "p", 1, 0, "move", "T1_BLENDABLE", parse_action_line("move(o1)").ref)
    binder = LateBinder(scene)
    seg.binding = binder.bind(seg, state)
    assert commit_ready(seg, state, 1, seg.binding.bound_ns)
    seg.conditions = CommitConditions(1, min_id_conf=.60)
    with pytest.raises(BindingError):
        binder.bind(seg, state)
    assert not commit_ready(seg, state, 1, seg.binding.bound_ns)
    seg.conditions = CommitConditions(1, min_id_conf=.35)
    scene[0].id_conf = .4
    seg.binding = binder.bind(seg, state)
    assert commit_ready(seg, state, 1, seg.binding.bound_ns)


def _dataset(collected, tmp_path):
    source, output = tmp_path/"verified.jsonl", tmp_path/"sft.jsonl"
    with source.open("w") as out:
        for trace in collected[1]:
            write_row(out, transpile_episode(trace, verify_replay=True).to_dict())
    stats = augment_dataset(source, output, all_slices=True, seed=11)
    assert stats == json.loads((tmp_path/"sft.jsonl.stats.json").read_text())
    assert stats["packs"] == 10 and set(stats["slices"]) == set(RATIOS)
    return output


def test_augment_async_five_slices_and_append_only_kv(collected, tmp_path):
    output = _dataset(collected, tmp_path)
    rows = list(read_jsonl(output))
    expected = AppendOnlyContextManagerV3("").prefix_bytes("S1")
    for row in rows:
        validate_pack(row)
        messages = row["messages"]
        wire = [(json.dumps(m, ensure_ascii=False, separators=(",", ":"))+"\n").encode()
                for m in messages]
        assert wire[0] == expected
        assert len(row["turns"]) >= 2
        assert row["loss_mask"] == [int(m["role"] == "assistant") for m in messages]
        previous = b""
        for turn in row["turns"]:
            i = turn["assistant_index"]
            prefix = b"".join(wire[:i+1])
            assert prefix.startswith(previous) and hashlib.sha256(prefix).hexdigest() == turn["prefix_sha256"]
            assert messages[i]["role"] == "assistant" and parse_action_lines(messages[i]["content"])
            previous = prefix
    text = output.read_text()
    for marker in ("[IN_FLIGHT]", "[PREDICTED_END]", "predict_on=GRASP_HOLDING", "holding=false",
                   "keep()", "drift=(", "probe(", "try=1/2", "try=2/2"):
        assert marker in text
    for row in rows:
        if row["augmentation"] != "lookahead_resample":
            continue
        active, = [m["content"] for m in row["messages"]
                   if isinstance(m["content"], str) and "[IN_FLIGHT]" in m["content"]]
        assert 300 <= int(active.split("H_ms=")[1].split()[0]) <= 2000
        assert "tcp=(" in active
    ep = transpile_episode(collected[1][0], verify_replay=True)
    for level in range(3):
        row = augment_episode(ep, "flush_recovery", variant=level)
        flushes = [m["content"] for s, m in zip(row["sections"], row["messages"])
                   if s == "S3" and m["content"].startswith("!FLUSH")]
        assert all("\n" not in f and f"L{level}" in f for f in flushes)
        assert len(flushes) == (1 if level == 0 else 2)
        assert row == augment_episode(ep, "flush_recovery", variant=level)
    pixel = augment_episode(ep, "longtail_robustness", variant=2)
    assert "px(wrist," in pixel["messages"][pixel["turns"][-1]["assistant_index"]]["content"]
    assert "red_cube (" not in pixel["messages"][1]["content"][0]["text"]
    with pytest.raises(ValueError, match="held-out"):
        augment_episode(dict(ep.to_dict(), suite="libero_10"), "heartbeat_keep")
    with pytest.raises(ValueError, match="verified"):
        augment_episode(replace(ep, replay_verified=False), "heartbeat_keep")


def test_augment_split_guard_and_deterministic_mix(collected, tmp_path):
    src, dest = tmp_path/"verified.jsonl", tmp_path/"packs.jsonl"
    rows = [dict(transpile_episode(t, verify_replay=True).to_dict(), suite="libero_90")
            for t in collected[1]]
    rows[0].update(task_id="libero_90_t4")
    rows[1].update(task_id=4, seed=0, split="validation")
    with src.open("w") as stream:
        for row in rows:
            write_row(stream, row)
    with pytest.raises(ValueError, match="cross-split"):
        augment_dataset(src, dest)
    assert not dest.exists()
    rows[1].update(seed=1, split="train")
    with src.open("w") as stream:
        for row in rows:
            write_row(stream, row)
    for path in (dest, tmp_path/"repeat.jsonl"):
        stats = augment_dataset(src, path, ratios={"heartbeat_keep": 1}, seed=17)
        assert stats["slices"] == {"heartbeat_keep": 2}
    assert dest.read_bytes() == path.read_bytes()
    with pytest.raises(ValueError, match="weights"):
        augment_dataset(src, dest, ratios={"heartbeat_keep": -1})


def test_online_grasp_lookahead_uses_training_markers():
    class InFlightHAL(MockRobotHAL):
        def send_motion(self, cmd):
            self.in_flight = InFlightStatus(cmd.cmd_id, 760., [.44, -.13, .024, 0., 0., 0., 1.],
                                            .01, cmd.name, cmd.tier, cmd.epoch_id)
            return CommandResult(cmd.cmd_id, cmd.epoch_id, "accepted")

    engine = StreamingEngineV3(InFlightHAL(), context=AppendOnlyContextManagerV3("pick"))
    engine.feed(engine.begin_turn(), "grasp(xyz(440,-130,24))", complete=True)
    text = engine.begin_turn().messages[-1]["content"]
    assert "[IN_FLIGHT]" in text and "predict_next_on=GRASP_HOLDING" in text
    assert "[PREDICTED_END] in=760ms predict_on=GRASP_HOLDING tcp=(440,-130,24)" in text


def test_train_qlora_v3_dry_run_and_target_discovery(collected, tmp_path, capsys):
    modules = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "in_proj_a", "in_proj_b",
               "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj"]
    names = ["model.layers.0."+k for k in modules]
    extras = ["model.visual.q_proj", "vision_tower.out_proj", "model.visual.merger.linear_fc1",
              "model.visual.blocks.0.mlp.down_proj", "lm_head"]
    assert discover_lora_targets(names+extras) == sorted(names)
    assert discover_lora_targets(extras, unfreeze_projector=True) == [extras[2]]
    messages = [{"role": r, "content": c} for r, c in [
        ("user", "keep()"), ("assistant", "keep()"), ("user", "lift()"), ("assistant", "lift()")]]
    ids = [3, 1, 9, 4, 8, 1, 9, 3, 2, 9, 4, 8, 2, 9]
    vocab = {"<|im_end|>": [9], "keep()": [1], "lift()": [2]}
    labels = build_assistant_loss_mask(ids, messages, vocab.__getitem__)
    assert labels == [-100]*5+[1, 9]+[-100]*5+[2, 9]
    with pytest.raises(ValueError):
        build_assistant_loss_mask(ids[:-1], messages, vocab.__getitem__)
    data = _dataset(collected, tmp_path)
    train_main(["--dry-run", "--dataset", str(data)])
    report = json.loads(capsys.readouterr().out)
    assert report["packs"] == 10 and 26 <= report["estimated_peak_gib"] <= 30
    assert report["tokens_max"] < 6144 and report["assistant_tokens"] > 0
    row = next(read_jsonl(data))
    with pytest.raises(ValueError, match="held-out"):
        validate_pack(dict(row, split="validation"))
    row["messages"][1]["content"][0]["text"] += "edited"
    with pytest.raises(ValueError, match="append-only"):
        validate_pack(row)
    row["messages"][0]["content"] += " task"
    with pytest.raises(ValueError, match="S1"):
        validate_pack(row)


def test_merge_lora_fp8_streaming_shards(tmp_path):
    import torch
    from safetensors.torch import load_file, save_file

    base, adapter = tmp_path/"base", tmp_path/"adapter"
    base.mkdir()
    adapter.mkdir()
    generator = torch.Generator().manual_seed(7)

    def rand(*size):
        return torch.randn(*size, generator=generator).bfloat16()

    weights, pairs, expected = {}, {}, {}
    for i, key in enumerate(["self_attn.q_proj", "linear_attn.in_proj_qkv"]):
        name = f"model.language_model.layers.{i}.{key}"
        weight, a, b = rand(24, 16), rand(4, 16), rand(24, 4)
        data = {name+".weight": weight, f"model.layers.{i}.norm.weight": rand(16)}
        expected[name+".weight"] = weight.float()+2*(b.float() @ a.float())
        for side, tensor in zip("AB", (a, b)):
            pairs[f"base_model.model.{name}.lora_{side}.weight"] = tensor
        if i:
            data["model.visual.merger.linear_fc1.weight"] = rand(8, 8)
            data["model.embed_tokens.weight"] = rand(120, 16)
            data["model.zero_proj.weight"] = torch.zeros(8, 8, dtype=torch.bfloat16)
            pairs["base_model.model.model.visual.merger.linear_fc1.weight"] = rand(8, 8)
        filename = f"shard-{i}.safetensors"
        save_file(data, base/filename)
        weights.update(dict.fromkeys(data, filename))
    index = "model.safetensors.index.json"
    (base/index).write_text(json.dumps({"weight_map": weights}))
    (base/"tokenizer.json").write_text("{}")
    (base/"config.json").write_text('{"model_type":"qwen3_5"}')
    save_file(pairs, adapter/"adapter_model.safetensors")
    (adapter/"adapter_config.json").write_text('{"r":4,"lora_alpha":8}')
    for mode in ("none", "fp8_per_tensor"):
        out = tmp_path/mode
        merge_main(["--base", str(base), "--adapter", str(adapter), "--output", str(out), "--quant", mode])
        mapping = json.loads((out/index).read_text())
        merged = {}
        for file in set(mapping["weight_map"].values()):
            tensors = load_file(out/file)
            assert all(mapping["weight_map"][name] == file for name in tensors)
            merged.update(tensors)
        assert set(weights) <= set(merged) == set(mapping["weight_map"])
        assert sum(t.nbytes for t in merged.values()) == mapping["metadata"]["total_size"]
        for name, result in expected.items():
            if mode == "none":
                assert torch.equal(result.bfloat16(), merged[name])
            else:
                assert merged[name].dtype == torch.float8_e4m3fn
                scale = merged[name+"_scale"]
                assert scale.item() == pytest.approx(result.abs().max().item()/448)
                torch.testing.assert_close(merged[name].float()*scale, result, rtol=.065, atol=.002)
                assert not merged["model.zero_proj.weight"].float().any()
        assert merged["model.embed_tokens.weight"].dtype == torch.bfloat16
        assert torch.equal(merged["model.visual.merger.linear_fc1.weight"],
                           pairs["base_model.model.model.visual.merger.linear_fc1.weight"])
        report = json.loads((out/"merge_report.json").read_text())
        assert report["shards_processed"] == 2 and report["merge_delta"]["rms"] > 0
        assert report["peak_rss_mb"] > 0 and (out/"tokenizer.json").exists()
        assert ("quantization_config" in json.loads((out/"config.json").read_text())) == (mode != "none")

    # A large single-file checkpoint must also be processed in bounded groups.
    from async_rua.tools.merge_lora_fp8 import merge_lora_fp8
    single = tmp_path/"single"
    single.mkdir()
    save_file({k: load_file(base/v)[k] for k, v in weights.items()}, single/"model.safetensors")
    report = merge_lora_fp8(single, adapter, tmp_path/"chunked", max_shard_bytes=512)
    assert report["shards_processed"] == 1 and report["output_shards"] > 1
    pairs.pop(next(iter(pairs)))
    save_file(pairs, adapter/"adapter_model.safetensors")
    with pytest.raises(ValueError, match="incomplete"):
        merge_lora_fp8(single, adapter, tmp_path/"invalid")


def test_eval_gates_v3_g0_and_leakage_audit(tmp_path):
    def row(truth, pred=None):
        return dict(ground_truth=truth, prediction=pred or truth, output_tokens=20, split="eval")

    good = [row("keep()"), row("move(o1)"), row("lift(dz=100)"), row("move(xyz(400,0,90))")]
    assert evaluate_g0(good)["passed"]
    bad = [dict(row(r["ground_truth"], "bad" if i == 0 else 'py("1+2")'), output_tokens=36)
           for i, r in enumerate(good)]
    result = evaluate_g0(bad)
    assert not result["passed"] and set(result["checks"]) == set(G0_LIMITS)
    assert not any(result["checks"].values())
    errors = [row("move(o1)", f"move(o1+({n},0,0))") for n in [10]*8+[26]*2]
    score = evaluate_g0(errors)
    assert score["metrics"]["geom_err_median_cm"] == 1.
    assert not score["checks"]["geom_err_p90_cm"] and score["checks"]["ref_acc"]
    assert not evaluate_g0([row("move(o1)", "move(o2)")])["checks"]["ref_acc"]
    train = tmp_path/"train.jsonl"
    evaluation = tmp_path/"eval.jsonl"
    episode = dict(suite="libero_90", seed=7, task_id=4, init_state_sha256="a"*64)
    train.write_text(json.dumps(episode))
    distinct = dict(episode, suite="libero_goal", init_state_sha256="b"*64)
    evaluation.write_text(json.dumps(distinct))
    assert audit_train_eval_leakage(train, evaluation)["passed"]
    evaluation.write_text(json.dumps(dict(distinct, init_state_sha256="a"*64)))
    assert not audit_train_eval_leakage(train, evaluation)["passed"]
    assert not audit_train_eval_leakage([episode], [dict(episode, init_state_sha256="c"*64)])["passed"]

    details = dict(overlap=.65, ttfa_s=1.3, l2_attempts=5, l2_recovered=4, stale_commands=0,
                   ghosts=0, l3_false_triggers=0)
    task = TaskEvalResult("t", "async_m2", True, 5., 0., 0., details=details)
    results = [task]*3 + [replace(task, success=False)]
    assert evaluate_g1(results, .78)["passed"] and not evaluate_g1(results, .79)["passed"]
    assert evaluate_g2(results)["passed"] and not evaluate_g2(results[1:])["passed"]
    assert evaluate_g3(results)["passed"]
    for metric in ("stale_commands", "ghosts", "l3_false_triggers", "l2_recovered"):
        assert not evaluate_g3([replace(task, details={**details, metric: 1})])["passed"]
    for change in ({"ttfa_s": 1.31}, {"overlap": .64}):
        assert not evaluate_g2([replace(task, details={**details, **change})])["passed"]
    with pytest.raises(ValueError, match="telemetry"):
        evaluate_g3([replace(task, details={})])


def test_rollout_clocks_and_matched_trials(tmp_path):
    row = dict(success=True, task_id="libero_goal_t3",
               details=dict(seed=42, libero_clock_mode="eval_pause_idle"))
    runner_output = tmp_path/"results.json"
    runner_output.write_text(json.dumps([row], indent=2))
    assert evaluate_g1(runner_output, [row])["passed"]
    with pytest.raises(ValueError, match="matched"):
        evaluate_g1(runner_output, [dict(row, details=dict(seed=43))])
    with pytest.raises(ValueError, match="wallclock_realtime"):
        evaluate_g2(runner_output)
    row["details"].update(libero_clock_mode="wallclock_realtime", ttfa_s=1.,
                          consumed_infer_wall_s=10., idle_gap_s=3.5)
    assert evaluate_g2([row])["passed"]
    with pytest.raises(ValueError, match="eval_pause_idle"):
        evaluate_g1([row], 1.)
    row["details"]["idle_gap_s"] = -1.
    with pytest.raises(ValueError, match="telemetry"):
        evaluate_g2([row])


@pytest.mark.parametrize("enabled,error,retry", [
    (True, "maximum context length is 28672 tokens", True),
    (False, "maximum context length is 28672 tokens", False),
    (True, "invalid tool definition", False),
    (True, None, False),  # Compact before the next request using actual token usage.
])
def test_teacher_context_overflow(enabled, error, retry):
    import asyncio
    import httpx
    from async_rua.contracts import TaskSpec
    from async_rua.contracts.mocks import MockPerceptionSource
    from async_rua.flush_guard import EpochFlushGuard
    from async_rua.scheduler import FastRUASandboxRunner, FastRUASessionConfig, PreemptableVLLMClient

    requests = []

    def respond(request):
        requests.append(json.loads(request.content)["messages"])
        n = len(requests)
        if n == 3 and error:
            return httpx.Response(400, json={"error": {"message": error}})
        fn = {"name": "python", "arguments": json.dumps({"code": f"print({n})"})}
        if n >= 3:
            fn = {"name": "finish", "arguments": "{}"}
        call = {"id": f"call{n}", "type": "function", "function": fn}
        return httpx.Response(200, json={"usage": {"prompt_tokens": 12000*n}, "choices": [
            {"message": {"tool_calls": [call]}, "finish_reason": "tool_calls"}
        ]})

    hal = MockRobotHAL()
    client = PreemptableVLLMClient(protocol_mode="fast_rua_python")
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    runner = FastRUASandboxRunner(
        hal=hal, perception=MockPerceptionSource(), flush_guard=EpochFlushGuard(hal),
        vllm_client=client, config=FastRUASessionConfig(
            compact_on_context_overflow=enabled, history_token_limit=22528 if error is None else None,
        ),
    )

    async def run():
        try:
            return await runner.run_episode(TaskSpec("test", "Pick red cube", [], {}))
        finally:
            await client.aclose()

    result = asyncio.run(run())
    assert result.details["end_reason"] == ("finish" if retry or error is None else "gateway_error")
    assert len(requests) == (4 if retry else 3)
    if retry:
        assert requests[3] == requests[2][:2] + requests[2][-2:]
    if retry or error is None:
        assert len(requests[-1]) == 4
        assert requests[-1][:2] == requests[0]
        assert requests[-1][-1]["tool_call_id"] == "call2"


def test_teacher_compaction_keeps_pinned_and_recent_images():
    from async_rua.scheduler import FastRUAConversation

    conv = FastRUAConversation("system")
    conv.add_user("task", [("agentview", b"start")], pinned=True)
    for i in range(3):
        conv.add_assistant(str(i))
        conv.add_user(f"state {i}", [("wrist", bytes([i]))])
    assert conv.compact_history() == 1
    assert conv.live_counts()[0] == 3 and conv.dropped_count == 1
    assert [m["content"] for m in conv.wire() if m["role"] == "assistant"] == ["1", "2"]
    assert conv.compact_history() == 1
    assert conv.compact_history() == 0
    assert conv.live_counts()[0] == 2
    assert conv.wire()[1]["content"][0]["text"] == "task"


def test_multigpu_step_bucketing_eval_shards_and_fsdp_policy(collected, tmp_path):
    import torch
    import torch.nn as nn

    # 1. Rank-synchronized length-bucketed batch planning (zero FSDP step mismatch)
    records = [(i * 100, 500 + (i * 173) % 4800) for i in range(215)]
    length_by_off = dict(records)
    bucketed = plan_epoch_steps(records, world_size=8, grad_accum_steps=2, epoch=0, seed=0, bucket_size=32)
    unbucketed = plan_epoch_steps(records, world_size=8, grad_accum_steps=2, epoch=0, seed=0, bucket_size=0)
    assert bucketed == plan_epoch_steps(records, world_size=8, grad_accum_steps=2, epoch=0, seed=0, bucket_size=32)
    assert bucketed != plan_epoch_steps(records, world_size=8, grad_accum_steps=2, epoch=1, seed=0, bucket_size=32)
    assert len(bucketed) == len(unbucketed) == 13
    for step_ranks in bucketed:
        assert len(step_ranks) == 8
        assert len({len(rank_offs) for rank_offs in step_ranks}) == 1

    def mean_slot_spread(steps):
        spreads = []
        for step_ranks in steps:
            for micro in range(len(step_ranks[0])):
                lens = [length_by_off[step_ranks[r][micro]] for r in range(len(step_ranks))]
                spreads.append(max(lens) - min(lens))
        return sum(spreads) / len(spreads)

    assert mean_slot_spread(bucketed) < mean_slot_spread(unbucketed) * 0.25

    # Single GPU drops zero records; tiny smoke dataset pads cleanly for world_size > len(records).
    single = plan_epoch_steps(records[:17], world_size=1, grad_accum_steps=4, epoch=0, seed=0)
    assert sum(len(s[0]) for s in single) == 17
    tiny = plan_epoch_steps(records[:3], world_size=8, grad_accum_steps=2, epoch=0, seed=0)
    assert len(tiny) == 1 and all(len(rank_offs) == 1 for rank_offs in tiny[0])

    # 2. Equal-length validation shards with exact active count
    shards = plan_eval_shards([10 * i for i in range(37)], world_size=8)
    assert len(shards) == 8 and all(len(s) == 5 for s in shards)
    active = [off for shard in shards for off, flag in shard if flag]
    assert sorted(active) == [10 * i for i in range(37)]

    # 3. Half-epoch eval trigger schedule
    assert compute_eval_steps(135, 3, 0.5) == [68, 135, 202, 270, 338, 405]
    assert compute_eval_steps(135, 3, 0.0) == [135, 270, 405]

    # 4. Dynamic FSDP block discovery and homogeneous trainable-leaf wrapping policy
    class ToyDecoderLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = nn.Linear(8, 8, bias=False)
            self.base.weight.requires_grad_(False)
            self.lora_A = nn.Linear(8, 2, bias=False)
            self.lora_B = nn.Linear(2, 8, bias=False)

    class ToyVLM(nn.Module):
        _no_split_modules = ["ToyDecoderLayer"]

        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([ToyDecoderLayer()])
            self.merger = nn.Linear(8, 8, bias=False)

    toy = ToyVLM()
    wrap_classes = _discover_fsdp_wrap_classes(toy)
    assert wrap_classes == {ToyDecoderLayer}
    policy = _make_peft_fsdp_policy(wrap_classes)
    assert policy(module=toy.layers[0], recurse=False, nonwrapped_numel=0) is True
    assert policy(module=toy.layers[0].lora_A, recurse=False, nonwrapped_numel=0) is True
    assert policy(module=toy.layers[0].base, recurse=False, nonwrapped_numel=0) is False
    assert policy(module=toy.merger, recurse=False, nonwrapped_numel=0) is True

    # 5. Multi-GPU dry-run estimates & validation split leakage guard
    data = _dataset(collected, tmp_path)
    rows = list(read_jsonl(data))
    train_path, val_path = tmp_path / "split_train.jsonl", tmp_path / "split_val.jsonl"
    with train_path.open("w") as tf:
        for r in rows[:5]:
            write_row(tf, r)
    with val_path.open("w") as vf:
        for r in rows[5:]:
            write_row(vf, dict(r, split="validation", init_state_sha256="f" * 64, seed=99))

    bf16_8gpu = train_dry_run(
        train_path,
        QLoRAConfigV3(precision="bf16", optim="adamw", grad_accum_steps=2, epochs=3, eval_every_epochs=0.5),
        val_dataset=val_path,
        world_size=8,
    )
    assert bf16_8gpu["world_size"] == 8 and bf16_8gpu["effective_batch_size"] == 16
    assert bf16_8gpu["val_packs"] == 5 and bf16_8gpu["estimated_peak_gib"] < 17.0

    nf4_4gpu = train_dry_run(
        train_path,
        QLoRAConfigV3(precision="nf4", optim="paged_adamw_8bit", grad_accum_steps=4, epochs=3),
        val_dataset=val_path,
        world_size=4,
    )
    assert nf4_4gpu["world_size"] == 4 and nf4_4gpu["estimated_peak_gib"] < 15.0

    # Passing train split as validation OR leaking init_state_sha256 must fail closed.
    with pytest.raises(ValueError, match="training split"):
        train_dry_run(train_path, QLoRAConfigV3(), val_dataset=train_path)
    leak_val = tmp_path / "leak_val.jsonl"
    with leak_val.open("w") as vf:
        write_row(vf, dict(rows[0], split="validation"))
    with pytest.raises(ValueError, match="leakage"):
        train_dry_run(train_path, QLoRAConfigV3(), val_dataset=leak_val)
