"""Full 5-task 4-Way Fair Ablation (`sync` / `sync_fair` / `async_m1` / `async_m2`)
& Multi-Seed Robustness Acceptance Suite for Async-RUA v1.1.

All 4 modes share 100% identical fast standard-trapezoid MuJoCo physics
(`use_standard_trapezoid=True`), proving genuine architectural speedup from
persistent perception, KV prefix caching, and Skydive concurrent lookahead + blending.

Validates every Async-RUA v1.1 Definition-of-Done quantitative gate:
1. Inter-command idle gap: async_m2 suite average < 200 ms, every task < 200 ms,
   >= 5 total blends (blended_commands >= 1 on blended tasks), and 0.0 ms blended gaps.
2. End-to-end speedup (naive & apples-to-apples fair!):
   - async_m2 vs sync >= 35.0%
   - async_m2 vs sync_fair >= 20.0%
   - async_m2 vs async_m1 >= 18.0%
   - Monotonic suite progression: sync > sync_fair >= async_m1 > async_m2.
3. Zero success regression: 5/5 (100%) on sync, sync_fair, async_m1, AND async_m2.
4. KV Prefix Cache reuse: async_m2 average prefix_cache_hit_rate >= 0.70.
5. Full 4-stream replayability, live perception epoch_id > 0, honest offline idle gaps,
   Skydive parallel overlap (>= 1 overlapped inference/task), and lossless `.mcap.json` parity.
6. Multi-seed robustness: 100% success and < 200 ms mean idle gap across seeds [0, 1, 2].
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

from async_rua.contracts import TaskEvalResult
from async_rua.recorder import CORE_STREAMS, TimelineRecorder, TimelineReplayer
from async_rua.runner import AsyncRUARunner, RunMode, RunnerConfig
from async_rua.sim_wallclock import get_benchmark_tasks

ALL_MODES: tuple[RunMode, ...] = ("sync", "sync_fair", "async_m1", "async_m2")


def _export_jsonl_to_mcap(jsonl_path: Path, mcap_path: Path) -> dict[str, Any]:
    """Export a recorded `.jsonl` timeline into a self-describing `.mcap.json` envelope."""
    replayer = TimelineReplayer.from_jsonl(jsonl_path)
    rec = TimelineRecorder(
        output_path=None,
        episode_id=jsonl_path.stem,
        metadata={"source_jsonl": jsonl_path.name, "mode": "async_m2"},
    )
    for evt in replayer.events:
        rec.record(
            evt.stream,
            evt.event_type,
            evt.epoch_id,
            evt.payload,
            monotonic_ns=evt.monotonic_ns,
        )
    envelope = rec.export_mcap_json(mcap_path)
    rec.close()
    return envelope


def format_ab_markdown_table(report: dict[str, Any]) -> str:
    """Format 4-way per-task and aggregate Sync / Sync-Fair / M1 / M2 benchmark metrics."""
    by_mode: dict[str, dict[str, TaskEvalResult]] = {
        mode: {r.task_id: r for r in results}
        for mode, results in report["results_by_mode"].items()
    }
    task_ids: list[str] = report["task_ids"]
    replay_m2: dict[str, dict[str, Any]] = report["m2_replay_reports"]

    lines: list[str] = [
        "### Async-RUA v1.1 5-Task 4-Way Fair Ablation (Unified Standard Trapezoid Physics)",
        "",
        "| Task | Sync (s / ok / gap) | Sync-Fair (s / ok / gap) | M1 (s / ok / gap) | M2 (s / ok / gap) | M2 vs Sync | M2 vs Fair | M2 vs M1 | Blends | KV Hit | Overlap |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tid in task_ids:
        rs = by_mode["sync"][tid]
        rf = by_mode["sync_fair"][tid]
        r1 = by_mode["async_m1"][tid]
        r2 = by_mode["async_m2"][tid]
        sp_sync = ((rs.wall_time_s - r2.wall_time_s) / max(rs.wall_time_s, 1e-6)) * 100.0
        sp_fair = ((rf.wall_time_s - r2.wall_time_s) / max(rf.wall_time_s, 1e-6)) * 100.0
        sp_m1 = ((r1.wall_time_s - r2.wall_time_s) / max(r1.wall_time_s, 1e-6)) * 100.0
        ov = replay_m2.get(tid, {}).get("inference_overlapped_with_execution_count", 0)
        lines.append(
            f"| `{tid}` "
            f"| {rs.wall_time_s:.2f}s / {'PASS' if rs.success else 'FAIL'} / {rs.mean_idle_gap_ms:.0f}ms "
            f"| {rf.wall_time_s:.2f}s / {'PASS' if rf.success else 'FAIL'} / {rf.mean_idle_gap_ms:.0f}ms "
            f"| {r1.wall_time_s:.2f}s / {'PASS' if r1.success else 'FAIL'} / {r1.mean_idle_gap_ms:.0f}ms "
            f"| {r2.wall_time_s:.2f}s / {'PASS' if r2.success else 'FAIL'} / {r2.mean_idle_gap_ms:.1f}ms "
            f"| {sp_sync:+.1f}% "
            f"| {sp_fair:+.1f}% "
            f"| {sp_m1:+.1f}% "
            f"| {r2.blended_commands} "
            f"| {r2.prefix_cache_hit_rate * 100.0:.1f}% "
            f"| {ov} |"
        )

    s = report["summary"]
    n = len(task_ids)
    lines.append(
        f"| **TOTAL / AVG** "
        f"| **{s['sync_total_s']:.2f}s / {s['sync_success_count']}/{n} / {s['sync_avg_idle_gap_ms']:.0f}ms** "
        f"| **{s['sync_fair_total_s']:.2f}s / {s['sync_fair_success_count']}/{n} / {s['sync_fair_avg_idle_gap_ms']:.0f}ms** "
        f"| **{s['m1_total_s']:.2f}s / {s['m1_success_count']}/{n} / {s['m1_avg_idle_gap_ms']:.0f}ms** "
        f"| **{s['m2_total_s']:.2f}s / {s['m2_success_count']}/{n} / {s['m2_avg_idle_gap_ms']:.1f}ms** "
        f"| **{s['m2_vs_sync_speedup_pct']:+.1f}%** "
        f"| **{s['m2_vs_sync_fair_speedup_pct']:+.1f}%** "
        f"| **{s['m2_vs_m1_speedup_pct']:+.1f}%** "
        f"| **{s['m2_total_blends']}** "
        f"| **{s['m2_avg_kv_hit_rate'] * 100.0:.1f}%** "
        f"| **{s['m2_total_overlapped_inf']}** |"
    )
    lines.append("")
    lines.append(
        f"- **M2 vs Sync (naive baseline)**: `{s['m2_vs_sync_speedup_pct']:+.1f}%` "
        f"({s['sync_total_s']:.2f}s -> {s['m2_total_s']:.2f}s)"
    )
    lines.append(
        f"- **M2 vs Sync-Fair (apples-to-apples KV + trapezoid physics)**: "
        f"`{s['m2_vs_sync_fair_speedup_pct']:+.1f}%` "
        f"({s['sync_fair_total_s']:.2f}s -> {s['m2_total_s']:.2f}s)"
    )
    lines.append(
        f"- **M2 vs M1 (Skydive lookahead + blending delta)**: "
        f"`{s['m2_vs_m1_speedup_pct']:+.1f}%` "
        f"({s['m1_total_s']:.2f}s -> {s['m2_total_s']:.2f}s)"
    )
    lines.append(
        f"- **M1 vs Sync**: `{s['m1_vs_sync_speedup_pct']:+.1f}%` "
        f"({s['sync_total_s']:.2f}s -> {s['m1_total_s']:.2f}s)"
    )
    return "\n".join(lines)


def run_ab_benchmark_report(
    record_dir: Path | str, *, seed: int = 0
) -> dict[str, Any]:
    """Run all 5 benchmark tasks across `sync`, `sync_fair`, `async_m1`, and `async_m2`."""
    rec_root = Path(record_dir)
    rec_root.mkdir(parents=True, exist_ok=True)
    tasks = get_benchmark_tasks(seed=seed)
    task_ids = [t.task_id for t in tasks]

    results_by_mode: dict[str, list[TaskEvalResult]] = {}
    for mode in ALL_MODES:
        cfg = RunnerConfig(
            mode=mode,
            record_dir=str(rec_root / mode),
            seed=seed,
        )
        with AsyncRUARunner(cfg) as runner:
            results_by_mode[mode] = runner.run_suite(tasks, mode=mode)

    m2_replay_reports: dict[str, dict[str, Any]] = {}
    m2_four_stream_counts: dict[str, dict[str, int]] = {}
    for res in results_by_mode["async_m2"]:
        if res.record_path:
            rep = TimelineReplayer.from_jsonl(res.record_path)
            four = rep.reconstruct_four_timelines()
            m2_four_stream_counts[res.task_id] = {k: len(v) for k, v in four.items()}
            m2_replay_reports[res.task_id] = rep.verify_replay_completeness()

    sync_res = results_by_mode["sync"]
    fair_res = results_by_mode["sync_fair"]
    m1_res = results_by_mode["async_m1"]
    m2_res = results_by_mode["async_m2"]

    sync_total_s = round(sum(r.wall_time_s for r in sync_res), 4)
    fair_total_s = round(sum(r.wall_time_s for r in fair_res), 4)
    m1_total_s = round(sum(r.wall_time_s for r in m1_res), 4)
    m2_total_s = round(sum(r.wall_time_s for r in m2_res), 4)

    n = max(1, len(tasks))
    sync_sr = sum(1 for r in sync_res if r.success) / n
    fair_sr = sum(1 for r in fair_res if r.success) / n
    m1_sr = sum(1 for r in m1_res if r.success) / n
    m2_sr = sum(1 for r in m2_res if r.success) / n

    summary = {
        "num_tasks": len(tasks),
        "sync_total_s": sync_total_s,
        "sync_fair_total_s": fair_total_s,
        "m1_total_s": m1_total_s,
        "m2_total_s": m2_total_s,
        "sync_success_count": sum(1 for r in sync_res if r.success),
        "sync_fair_success_count": sum(1 for r in fair_res if r.success),
        "m1_success_count": sum(1 for r in m1_res if r.success),
        "m2_success_count": sum(1 for r in m2_res if r.success),
        "sync_success_rate": round(sync_sr, 4),
        "sync_fair_success_rate": round(fair_sr, 4),
        "m1_success_rate": round(m1_sr, 4),
        "m2_success_rate": round(m2_sr, 4),
        "sync_avg_idle_gap_ms": round(sum(r.mean_idle_gap_ms for r in sync_res) / n, 2),
        "sync_fair_avg_idle_gap_ms": round(sum(r.mean_idle_gap_ms for r in fair_res) / n, 2),
        "m1_avg_idle_gap_ms": round(sum(r.mean_idle_gap_ms for r in m1_res) / n, 2),
        "m2_avg_idle_gap_ms": round(sum(r.mean_idle_gap_ms for r in m2_res) / n, 2),
        "m1_vs_sync_speedup_pct": round(
            ((sync_total_s - m1_total_s) / max(sync_total_s, 1e-6)) * 100.0, 2
        ),
        "m2_vs_m1_speedup_pct": round(
            ((m1_total_s - m2_total_s) / max(m1_total_s, 1e-6)) * 100.0, 2
        ),
        "m2_vs_sync_fair_speedup_pct": round(
            ((fair_total_s - m2_total_s) / max(fair_total_s, 1e-6)) * 100.0, 2
        ),
        "m2_vs_sync_speedup_pct": round(
            ((sync_total_s - m2_total_s) / max(sync_total_s, 1e-6)) * 100.0, 2
        ),
        "m2_total_blends": sum(r.blended_commands for r in m2_res),
        "m2_avg_kv_hit_rate": round(
            sum(r.prefix_cache_hit_rate for r in m2_res) / n, 4
        ),
        "m2_total_overlapped_inf": sum(
            int(rep.get("inference_overlapped_with_execution_count", 0))
            for rep in m2_replay_reports.values()
        ),
    }

    report: dict[str, Any] = {
        "record_dir": str(rec_root),
        "task_ids": task_ids,
        "results_by_mode": results_by_mode,
        "m2_replay_reports": m2_replay_reports,
        "m2_four_stream_counts": m2_four_stream_counts,
        "summary": summary,
    }
    report["markdown_table"] = format_ab_markdown_table(report)
    print("\n" + report["markdown_table"] + "\n")
    return report


@pytest.fixture(scope="module")
def ab_report(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Execute the full 5-task x 4-mode fair A/B benchmark once per test module."""
    record_dir = tmp_path_factory.mktemp("ab_benchmark_v11") / "records"
    return run_ab_benchmark_report(record_dir, seed=0)


# ======================================================================
# DoD Gate 1: Inter-Command Idle Gap & Zero-Stop Tier 1 Blending
# ======================================================================


def test_dod_inter_command_idle_gap_and_blending(ab_report: dict[str, Any]) -> None:
    m2_results: list[TaskEvalResult] = ab_report["results_by_mode"]["async_m2"]
    summary = ab_report["summary"]

    assert summary["m2_avg_idle_gap_ms"] < 200.0, (
        f"Expected async_m2 suite average mean_idle_gap_ms < 200.0 ms, "
        f"got {summary['m2_avg_idle_gap_ms']:.2f} ms"
    )
    assert summary["m2_total_blends"] >= 5, (
        f"Expected total blended_commands >= 5 across 5-task suite, "
        f"got {summary['m2_total_blends']}"
    )
    blended_tasks = 0
    for res in m2_results:
        assert res.mean_idle_gap_ms < 200.0, (
            f"Task {res.task_id}: expected mean_idle_gap_ms < 200.0 ms, "
            f"got {res.mean_idle_gap_ms:.2f} ms (gaps={res.idle_gaps_ms})"
        )
        if res.blended_commands >= 1:
            blended_tasks += 1
            zero_gaps = sum(1 for g in res.idle_gaps_ms if g == 0.0)
            assert zero_gaps >= res.blended_commands, (
                f"Task {res.task_id}: expected >= {res.blended_commands} zero-ms gaps on blended "
                f"transitions, got {zero_gaps} (gaps={res.idle_gaps_ms})"
            )
    assert blended_tasks >= 3, (
        f"Expected >= 3 tasks with active Tier 1 blending in async_m2, got {blended_tasks}"
    )


# ======================================================================
# DoD Gate 2: End-to-End Speedup (Sync > Sync-Fair >= M1 > M2)
# ======================================================================


def test_dod_end_to_end_speedup(ab_report: dict[str, Any]) -> None:
    summary = ab_report["summary"]

    # Monotonic suite wall-time progression: sync > sync_fair >= async_m1 > async_m2.
    assert summary["sync_total_s"] > summary["sync_fair_total_s"], (
        f"Expected sync ({summary['sync_total_s']:.2f}s) > "
        f"sync_fair ({summary['sync_fair_total_s']:.2f}s)"
    )
    assert summary["sync_fair_total_s"] >= summary["m1_total_s"], (
        f"Expected sync_fair ({summary['sync_fair_total_s']:.2f}s) >= "
        f"async_m1 ({summary['m1_total_s']:.2f}s)"
    )
    assert summary["m1_total_s"] > summary["m2_total_s"], (
        f"Expected async_m1 ({summary['m1_total_s']:.2f}s) > "
        f"async_m2 ({summary['m2_total_s']:.2f}s)"
    )

    # Quantitative v1.1 speedup gates (naive, fair, and M2-vs-M1).
    assert summary["m2_vs_sync_speedup_pct"] >= 35.0, (
        f"Expected async_m2 vs sync speedup >= 35.0%, "
        f"got {summary['m2_vs_sync_speedup_pct']:.2f}% "
        f"(sync={summary['sync_total_s']:.2f}s, m2={summary['m2_total_s']:.2f}s)"
    )
    assert summary["m2_vs_sync_fair_speedup_pct"] >= 20.0, (
        f"Expected async_m2 vs sync_fair speedup >= 20.0%, "
        f"got {summary['m2_vs_sync_fair_speedup_pct']:.2f}% "
        f"(sync_fair={summary['sync_fair_total_s']:.2f}s, m2={summary['m2_total_s']:.2f}s)"
    )
    assert summary["m2_vs_m1_speedup_pct"] >= 18.0, (
        f"Expected async_m2 vs async_m1 speedup >= 18.0%, "
        f"got {summary['m2_vs_m1_speedup_pct']:.2f}% "
        f"(m1={summary['m1_total_s']:.2f}s, m2={summary['m2_total_s']:.2f}s)"
    )


# ======================================================================
# DoD Gate 3: Zero Success Regression (5/5 == 100% Across ALL 4 Modes)
# ======================================================================


def test_dod_zero_success_regression(ab_report: dict[str, Any]) -> None:
    for mode in ALL_MODES:
        results: list[TaskEvalResult] = ab_report["results_by_mode"][mode]
        failed = [r.task_id for r in results if not r.success]
        assert len(failed) == 0 and len(results) == 5, (
            f"Mode {mode!r} expected 5/5 (100%) success, failed tasks: {failed}"
        )


# ======================================================================
# DoD Gate 4: KV Prefix Cache Reuse (>= 70%)
# ======================================================================


def test_dod_kv_prefix_cache_reuse(ab_report: dict[str, Any]) -> None:
    summary = ab_report["summary"]
    assert summary["m2_avg_kv_hit_rate"] >= 0.70, (
        f"Expected async_m2 average prefix_cache_hit_rate >= 0.70, "
        f"got {summary['m2_avg_kv_hit_rate']:.4f}"
    )


# ======================================================================
# DoD Gate 5: 4-Stream Replay, Perception Epoch IDs, Offline Gaps & MCAP
# ======================================================================


def test_dod_four_stream_replay_overlap_and_mcap_export(
    ab_report: dict[str, Any], tmp_path: Path
) -> None:
    m2_results: list[TaskEvalResult] = ab_report["results_by_mode"]["async_m2"]
    assert len(m2_results) == 5

    for res in m2_results:
        assert res.record_path is not None, f"Missing record_path for {res.task_id}"
        jsonl_path = Path(res.record_path)
        assert jsonl_path.exists(), f"JSONL recording missing on disk: {jsonl_path}"

        replayer = TimelineReplayer.from_jsonl(jsonl_path)
        four = replayer.reconstruct_four_timelines()
        assert tuple(four.keys()) == CORE_STREAMS
        for stream_name in CORE_STREAMS:
            assert len(four[stream_name]) > 0, (
                f"Task {res.task_id}: stream {stream_name!r} is empty in {jsonl_path}"
            )

        # Verify v1.1 epoch_provider fix: live perception events carry non-zero epoch_id (> 0).
        perc_epochs = {e.epoch_id for e in four["perception"]}
        assert all(ep > 0 for ep in perc_epochs), (
            f"Task {res.task_id}: expected non-zero epoch_id on all 'perception' events, "
            f"got {sorted(perc_epochs)}"
        )

        comp = replayer.verify_replay_completeness()
        assert comp["complete"] is True, (
            f"Task {res.task_id}: verify_replay_completeness() failed: {comp}"
        )
        assert comp["inference_overlapped_with_execution_count"] >= 1, (
            f"Task {res.task_id}: expected >= 1 overlapped lookahead inference on recorded "
            f"monotonic_ns timeline, got {comp['inference_overlapped_with_execution_count']}"
        )
        assert comp["mean_idle_gap_ms"] < 200.0, (
            f"Task {res.task_id}: expected honest offline TimelineReplayer mean_idle_gap_ms < 200 ms, "
            f"got {comp['mean_idle_gap_ms']:.2f} ms (gaps={comp['idle_gaps_ms']})"
        )

    # Export .mcap.json for the first recorded async_m2 episode and verify lossless reload parity.
    sample_jsonl = Path(m2_results[0].record_path)  # type: ignore[arg-type]
    sample_mcap = tmp_path / f"{sample_jsonl.stem}.mcap.json"
    envelope = _export_jsonl_to_mcap(sample_jsonl, sample_mcap)
    assert sample_mcap.exists()
    assert envelope["format"] == "mcap-json-envelope"
    assert envelope["statistics"]["message_count"] > 0

    rep_jsonl = TimelineReplayer.from_jsonl(sample_jsonl)
    rep_mcap = TimelineReplayer.from_mcap_json(sample_mcap)
    assert [e.to_dict() for e in rep_mcap.events] == [
        e.to_dict() for e in rep_jsonl.events
    ], "MCAP JSON reload did not match JSONL timeline events byte-for-byte"

    mcap_comp = rep_mcap.verify_replay_completeness(
        jsonl_path=sample_jsonl, mcap_path=sample_mcap
    )
    assert mcap_comp["complete"] is True, f"MCAP replay completeness failed: {mcap_comp}"
    assert mcap_comp["disk_jsonl_parity_ok"] is True
    assert mcap_comp["disk_mcap_parity_ok"] is True

    gantt = rep_mcap.render_timeline_summary(width=56, max_event_lines=12)
    assert "Async-RUA Multi-Stream Timeline Summary" in gantt
    for stream_name in CORE_STREAMS:
        assert stream_name in gantt
    print("\n" + gantt + "\n")


# ======================================================================
# DoD Gate 6: Multi-Seed Robustness (Seeds 0, 1, 2 -> 100% Success)
# ======================================================================


def test_dod_multiseed_robustness(
    ab_report: dict[str, Any], tmp_path: Path
) -> None:
    """Verify async_m2 achieves 100% success and < 200 ms mean idle gap across seeds [0, 1, 2]."""
    seed_results: dict[int, list[TaskEvalResult]] = {
        0: list(ab_report["results_by_mode"]["async_m2"])
    }
    for seed in (1, 2):
        tasks = get_benchmark_tasks(seed=seed)
        cfg = RunnerConfig(
            mode="async_m2",
            record_dir=str(tmp_path / f"seed_{seed}"),
            seed=seed,
        )
        with AsyncRUARunner(cfg) as runner:
            seed_results[seed] = runner.run_suite(tasks, mode="async_m2")

    lines = [
        "### Multi-Seed Robustness (`async_m2`, Seeds 0 / 1 / 2)",
        "",
        "| Seed | Success | Total Wall (s) | Avg Idle Gap (ms) | Total Blends | Avg KV Hit |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    total_episodes = 0
    total_passed = 0
    for seed in (0, 1, 2):
        res_list = seed_results[seed]
        n = len(res_list)
        passed = sum(1 for r in res_list if r.success)
        total_episodes += n
        total_passed += passed
        wall_s = sum(r.wall_time_s for r in res_list)
        avg_gap = sum(r.mean_idle_gap_ms for r in res_list) / max(1, n)
        blends = sum(r.blended_commands for r in res_list)
        avg_kv = sum(r.prefix_cache_hit_rate for r in res_list) / max(1, n)
        lines.append(
            f"| {seed} | {passed}/{n} ({passed / max(1, n) * 100.0:.0f}%) "
            f"| {wall_s:.2f}s | {avg_gap:.1f}ms | {blends} | {avg_kv * 100.0:.1f}% |"
        )
    print("\n" + "\n".join(lines) + "\n")

    for seed, res_list in seed_results.items():
        for res in res_list:
            assert res.success is True, (
                f"Multi-seed failure: seed={seed}, task={res.task_id}, details={res.details}"
            )
            assert res.mean_idle_gap_ms < 200.0, (
                f"Multi-seed idle gap breach: seed={seed}, task={res.task_id}, "
                f"mean_idle_gap_ms={res.mean_idle_gap_ms:.2f} ms"
            )
    assert total_passed == total_episodes == 15


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="async_rua_ab_v11_") as td:
        report = run_ab_benchmark_report(Path(td) / "records", seed=0)
    s = report["summary"]
    ok = (
        s["sync_success_count"] == s["num_tasks"]
        and s["sync_fair_success_count"] == s["num_tasks"]
        and s["m1_success_count"] == s["num_tasks"]
        and s["m2_success_count"] == s["num_tasks"]
        and s["m2_avg_idle_gap_ms"] < 200.0
        and s["m2_vs_sync_speedup_pct"] >= 35.0
        and s["m2_vs_sync_fair_speedup_pct"] >= 20.0
        and s["m2_vs_m1_speedup_pct"] >= 18.0
        and s["m2_avg_kv_hit_rate"] >= 0.70
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
