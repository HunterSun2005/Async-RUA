"""Offline contract and historical compatibility tests for unified evaluation."""

import json
from collections import Counter
from pathlib import Path

import pytest

from async_rua.eval import preflight, store, suites
from async_rua.eval.attribution import FailureTaxonomy, attribute_episode, attribute_run
from async_rua.eval.compare import (
    compare_runs,
    load_eval_source,
    mcnemar_exact_p,
    render_comparison_markdown,
    wilson_ci,
)
from async_rua.eval.gpu_guard import GpuMonitor, GpuWindowLock
from async_rua.eval.schema import EvalRunReport, RunMeta, from_task_eval_dict
from async_rua.eval.timeline_view import compute_timeline_metrics, format_timeline_turns

ART = Path(__file__).resolve().parents[1] / "artifacts"
LEGACY = [ART / ("eval_v3_official_pro_sft" + s) for s in ("", "_v2", "_v25")]


def test_schema_roundtrip():
    row = dict(
        task_id="libero_10_t6",
        success=True,
        details=dict(seed=9, l2_attempts=2, libero_clock_mode="eval_pause_idle", overlap=-0.5, unknown=7),
    )
    record = from_task_eval_dict(row, attempt=1)
    assert record.details == row and record.seed == 9 and record.overlap_legacy == -0.5
    assert record.overlap_v2 is None and record.clock_mode == "eval_pause_idle"
    assert record.safety["l2_attempts"] == 2 and len(record.safety) == 5
    report = EvalRunReport(episodes=[record])
    assert EvalRunReport.from_dict(json.loads(json.dumps(report.to_dict()))) == report


def test_exposure(tmp_path):
    assert suites.PARTITIONS.is_file()
    assert len(suites.list_suites()) == 10
    assert len(suites.expand_episodes("g1_core10")) == 30
    rows = suites.expand_episodes(suites.get_suite("g2_core10"))
    assert Counter(r.tag for r in rows) == {"seen": 5, "unseen_frozen": 5}
    full = {r.family: r.tag for r in suites.expand_episodes("libero_10_full")}
    assert full["libero_10_t3"] == full["libero_10_t9"] == "unseen_excluded"
    assert full["libero_10_t2"] == "seen_sparse"
    assert full["libero_10_t6"] == "unseen_frozen"
    for key, tag in full.items():
        assert suites.task_tag(key, tmp_path / "absent") == tag
    summary = suites.stratified_summary([dict(tag=r.tag, success=r.tag == "seen") for r in rows])
    assert summary["overall"]["success_rate"] == 0.5
    assert summary["by_tag"]["unseen_frozen"]["n"] == 5


def test_lock(tmp_path):
    lock = tmp_path / "lock"
    with GpuWindowLock(lock, "throughput"), GpuWindowLock(lock, "throughput", False):
        with pytest.raises(RuntimeError), GpuWindowLock(lock, "realtime_exclusive", False):
            pytest.fail()
    with GpuWindowLock(lock, "realtime_exclusive", False):
        with pytest.raises(RuntimeError), GpuWindowLock(lock, "throughput", False):
            pytest.fail()
    with GpuMonitor(tmp_path / "csv", enabled=False) as monitor:
        assert monitor.process is None


def test_census(monkeypatch):
    def command(*args):
        if args[0] == "ps":
            return "alice" if args[-1] != "3" else "bob"
        if "query-gpu" in args[1]:
            return "0, A100, 100, 90, 10, 70"
        return "1, sam3, 20\n2, sam3, 20\n3, vllm, 50"

    monkeypatch.setattr(preflight, "_command", command)
    monkeypatch.setattr(preflight.getpass, "getuser", lambda: "alice")
    result = preflight.run_preflight()
    assert not result["ok"] and result["foreign_pids"] == [2, 3]
    assert result["contamination_flag"] == "dirty"
    assert preflight.run_preflight(allow_foreign_gpu=True)["ok"]
    assert preflight.run_preflight(profile="throughput")["ok"]
    assert preflight.run_preflight(owned_pids=[2])["foreign_pids"] == [1, 3]


def test_servers(monkeypatch):
    monkeypatch.setattr(
        preflight, "_command", lambda *a: "0, GPU, 8, 6, 2, 50" if "query-gpu" in a[1] else ""
    )
    metrics = 'vllm:num_requests_running{model_name="x"} 2.0\nvllm:cache_config_info{block_size="16",num_gpu_blocks="5"} 1'
    assert preflight.parse_vllm_metrics(metrics)["kv_cache_size_tokens"] == 80

    def get(url, body=None):
        return {
            "models": '{"data":[{"id":"x"}]}',
            "metrics": metrics,
            "health": '{"ok":true,"capabilities":["packbits","segment_batch"],"mem_mb":90}',
            "completions": '{"usage":{"prompt_tokens":256}}',
        }[url.split("/")[-1]]

    monkeypatch.setattr(preflight, "_http", get)
    result = preflight.run_preflight(vllm_url="http://v/v1", model="x", sam3_url="http://s", cache_probe=True)
    assert result["ok"] and result["sam3"]["packbits"] and result["sam3"]["segment_batch"]
    assert result["vllm"]["metrics"]["num_requests_running"] == 2
    assert len(result["vllm"]["cache_probe"]) == 2


def test_store(tmp_path):
    run = store.create_run_dir("test", "g2_core10", "abcdef012", root=tmp_path)
    assert run.name.endswith("_abcdef0") and (run / "videos").is_dir()
    meta = RunMeta(model_tag="test", suite="g2_core10")
    store.atomic_write_json(run / "run_meta.json", meta)
    with pytest.raises(ValueError):
        store.atomic_write_json(run / "run_meta.json", dict(bad=float("nan")))
    assert json.loads((run / "run_meta.json").read_text()) == meta.to_dict()
    for attempt in (0, 0, 1):
        store.append_result(run, dict(task_id="x", seed=3, attempt=attempt, success=True))
    assert store.load_completed_keys(run) == {("x", 3, 0), ("x", 3, 1)}
    store.register_run_in_index(tmp_path / "index.jsonl", meta)
    assert list(store.read_jsonl(tmp_path / "index.jsonl")) == [meta.to_dict()]
    assert load_eval_source(run)["runs"][0]["meta"] == meta.to_dict()


def event(kind, stream="scheduler", **p):
    return dict(event_type=kind, stream=stream, payload=p, epoch_id=1)


def trace(path, events):
    for i, e in enumerate(events):
        store.append_jsonl(path, dict(e, monotonic_ns=i * 10**9))
    return path


@pytest.mark.parametrize(
    "expected,row,events",
    [
        ("infra_error", {}, [event("http_error", status_code=503)]),
        ("l3_estop", {}, [event("flush_triggered", "flush", level="L3_HARD_ESTOP")]),
        (
            "sam3_seed_miss",
            {},
            [event("episode_start", s2_scene=[]), event("bind_failed", reason="ref_ambiguous")],
        ),
        ("parse_invalid", {}, [event("flush_triggered", "flush", reason="invalid_plan")]),
        ("dispatch_rejected_loop", {}, [event("dispatch_rejected:bad")] * 2),
        ("l2_collision_unrecovered", dict(safety=dict(l2_attempts=2, l2_recovered=1)), []),
        ("premature_done", dict(exit_reason="done"), [event("done_guard_rejected")]),
        ("grasp_miss_or_slip", {}, [event("settled", "execution", name="grasp", holding=False)]),
        ("ref_ambiguous_drift", {}, [event("target_moving")] * 2),
        (
            "placement_or_insert_offset",
            {},
            [
                event("settled", "execution", name="grasp", holding=True),
                event("settled", "execution", name="insert"),
            ],
        ),
        ("horizon_or_timeout", dict(details={"goal_details": {"over": True}}), []),
        ("unknown_residual", {}, []),
    ],
)
def test_causes(tmp_path, expected, row, events):
    path = trace(tmp_path / "events.jsonl", events)
    result = attribute_episode(dict(row, success=False), path)
    assert result["primary"] == expected
    if expected == "premature_done":
        assert result["secondary"] == ["done_while_holding"]


def test_priority_and_histogram():
    rows = [dict(exception="failed", exit_reason="estop_latched")] * 2 + [dict(success=True), {}]
    assert attribute_run(rows)["histogram"] == {"infra_error": 2, "unknown_residual": 1}


def test_timeline(tmp_path):
    path = trace(
        tmp_path / "events.jsonl",
        [
            event("episode_start", s2_scene=["cup"]),
            event(
                "started",
                "inference",
                request_id="a",
                turn_idx=1,
                n_images=2,
                vision_tier="S2",
                delta_text="visible",
            ),
            event("dispatched", "execution", seg_id=1, name="grasp"),
            event(
                "finished",
                "inference",
                request_id="a",
                raw_text="grasp()",
                completion_tokens=4,
                latency_ms=2000,
            ),
            event("settled", "execution", seg_id=1),
            event("command_validated", "flush"),
            event("flush_triggered", "flush", level="L2_COMPLIANT_ABORT", reason="force"),
            event("bind_failed"),
            event("done_guard_rejected"),
        ],
    )
    metrics = compute_timeline_metrics(path)
    assert metrics["overlap_v2"] == 0.5 and metrics["policy_ttfa_s"] == 1
    assert metrics["n_flushes"] == metrics["l2_attempts"] == 1
    text = format_timeline_turns(path)
    assert all(
        s in text for s in ["cup", "S2", "visible", "grasp()", "tokens", "bind_failed", "done_guard_rejected"]
    )


@pytest.mark.parametrize("name", ["g2", "libero10"])
def test_historical_trace(name):
    path = next((LEGACY[-1] / f"records_{name}_v251").glob("*.jsonl"), None)
    if path is None:
        pytest.skip("No v2.5.1 recordings")
    metrics = compute_timeline_metrics(path)
    assert 0 <= metrics["overlap_v2"] <= 1 and metrics["consumed_infer_span_s"] > 0
    assert metrics["policy_ttfa_s"] > 0
    assert "turn_idx" in format_timeline_turns(path)
    assert attribute_episode({"success": False}, path)["primary"] in FailureTaxonomy.causes


def test_comparison():
    assert wilson_ci(5, 10) == pytest.approx((0.23659, 0.76341), abs=1e-5)
    assert mcnemar_exact_p(0, 5) == 0.0625 and mcnemar_exact_p(2, 2) == 1
    sources = [load_eval_source(p) for p in LEGACY]
    report = compare_runs(sources)
    assert any(r["overlap_v2"] is not None for r in report["summary"])
    assert any(r["paired"] == 10 for r in report["pairs"])
    text = render_comparison_markdown(report)
    for part in (
        "Wilson",
        "FAIL -> PASS",
        "McNemar",
        "g0_sample60",
        "g0_frozen",
        "parse_valid_rate",
        "unseen_frozen",
    ):
        assert part in text


def test_cli(capsys):
    from async_rua.eval.cli import main

    assert main(["suites"]) == 0
    assert "g1_core10" in capsys.readouterr().out
    assert main(["compare", str(LEGACY[0] / "g2_wallclock_10tasks.json"), str(LEGACY[1])]) == 0
    assert "McNemar" in capsys.readouterr().out


def test_resume_cli(monkeypatch, tmp_path):
    from async_rua.eval import cli

    calls = []

    def serial(episodes, output_dir, workers, **opts):
        calls.append(len(episodes))
        assert workers == 1
        for ep in episodes:
            row = from_task_eval_dict(
                dict(task_id=ep.family, success=True, details=dict(policy_ttfa_s=1.0, overlap_v2=0.8)),
                seed=ep.seed,
                tag=ep.tag,
            )
            store.append_result(output_dir, row)
        return dict(results=list(store.read_jsonl(output_dir / "results.jsonl")))

    monkeypatch.setattr(cli, "_runner", lambda name: serial)
    monkeypatch.setattr(cli, "_git", lambda *a: "abcdef012" if a[0] == "rev-parse" else "")
    monkeypatch.setattr(cli, "_preflight", lambda *a, **k: {"ok": True, "contamination_flag": "clean", "foreign_pids": [], "gpus": []})
    args = ["g2", "--root", str(tmp_path), "--lock-path", str(tmp_path / "lock")]
    assert cli.main(args) == 0
    run = next(tmp_path.glob("*/*/*/run_meta.json")).parent
    assert json.loads((run / "gate.json").read_text())["passed"]
    assert cli.main(args + ["--resume", str(run)]) == 0
    assert calls == [10] and len(list(store.read_jsonl(run / "results.jsonl"))) == 10


def test_all_profile(monkeypatch, tmp_path, capsys):
    from async_rua.eval import cli

    calls = []
    lock = tmp_path / "lock"
    monkeypatch.setattr(cli, "_preflight", lambda *a: {"ok": True})
    monkeypatch.setattr(cli, "_git", lambda *a: "abcdef012" if a[0] == "rev-parse" else "")

    def runner(name):
        def run(**kwargs):
            calls.append(name)
            with pytest.raises(RuntimeError), GpuWindowLock(lock, "realtime_exclusive", False):
                pytest.fail()
            if name == "g0_offline":
                return dict(overall_g0=dict(gate="G0", metrics={"parse_valid_rate": 1.0}))
            if name == "staged_3w":
                assert kwargs["trials"] == 1
                return dict(trials=[dict(trial_idx=0, seal_success=True)])
            return dict(
                results=[dict(task_id="a", success=True, details={"overlap_v2": 0.8, "policy_ttfa_s": 0.25})]
            )

        return run

    monkeypatch.setattr(cli, "_runner", runner)
    assert cli.main(["all", "--profile", "quick", "--root", str(tmp_path), "--lock-path", str(lock)]) == 0
    assert calls == [
        "g0_offline",
        "g0_offline",
        "libero_pool",
        "libero_serial",
        "libero_serial",
        "g3_faults",
        "staged_3w",
    ]
    assert "3w_staged" in capsys.readouterr().out
    assert len(list(store.read_jsonl(tmp_path / "index.jsonl"))) == 7


def test_missing_snapshot_is_not_an_empty_snapshot():
    refs = [event("bind_failed", reason="ref_ambiguous")] * 2
    assert FailureTaxonomy.classify({}, refs)["primary"] == "ref_ambiguous_drift"
    assert (
        FailureTaxonomy.classify(dict(target="milk", s2_scene=["bowl"]), refs)["primary"] == "sam3_seed_miss"
    )
    assert FailureTaxonomy.classify(dict(seeded=False), [])["primary"] == "sam3_seed_miss"
    assert FailureTaxonomy.classify(dict(error="HTTP 502"), refs)["primary"] == "infra_error"


def test_discarded_speculation_and_ghosts(tmp_path):
    path = trace(
        tmp_path / "events.jsonl",
        [
            event("started", "inference", request_id="a"),
            event("started", "inference", request_id="b"),
            event("finished", "inference", request_id="a"),
            event("spec_miss", plan_id="a"),
            event("dispatched", "execution", seg_id=1, cmd_epoch=0, guard_epoch=1, status="accepted"),
            event("finished", "inference", request_id="b"),
            event("settled", "execution", seg_id=1),
        ],
    )
    metrics = compute_timeline_metrics(path)
    assert metrics["overlap_v2"] == 0.25
    assert metrics["ghosts_offline"] == 1
    assert metrics["consumed_infer_span_s"] == 4


def test_paired_seeds_and_new_g0(tmp_path):
    for index in range(2):
        run = tmp_path / str(index)
        store.atomic_write_json(run / "run_meta.json", RunMeta(model_tag=str(index), suite="g1_core10"))
        for seed in (1, 2):
            store.append_result(run, dict(task_id="libero_spatial_t1", success=bool(index), seed=seed))
    cmp = compare_runs([tmp_path / "0", tmp_path / "1"])
    pair = cmp["pairs"][0]
    assert pair["fail_to_pass"] == pair["paired"] == 2 and pair["mcnemar_p"] == 0.5
    assert pair["failure_shift"] == {"unknown_residual": -2}
    store.atomic_write_json(tmp_path / "g0" / "run_meta.json", RunMeta(suite="g0_frozen"))
    store.atomic_write_json(
        tmp_path / "g0" / "g0_report.json", dict(overall_g0=dict(metrics={"ref_acc": 0.8}))
    )
    assert compare_runs([tmp_path / "g0"])["summary"][0]["g0"]["ref_acc"] == 0.8
