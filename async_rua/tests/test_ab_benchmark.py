"""Full 5-task Sync vs Async M1 vs Async M2 A/B benchmark & DoD acceptance suite.

Validates every Async-RUA v1.0 Definition-of-Done quantitative gate across all 5
real MuJoCo + EGL RGB-D tabletop manipulation tasks:
1. Inter-command idle gap: async_m2 suite average < 200 ms, every task < 200 ms,
   blended_commands >= 1 per task, and 0.0 ms gaps on blended transitions.
2. End-to-end speedup: async_m2 total wall-clock time drops >= 35.0% vs sync,
   with monotonic progression sync > async_m1 > async_m2.
3. Zero success regression: async_m2 >= sync - 0.02 and async_m2 == 5/5 (100%).
4. KV Prefix Cache reuse: async_m2 average prefix_cache_hit_rate >= 0.70.
5. Full 4-stream replayability, Skydive parallel overlap (>= 1 overlapped inference
   on recorded monotonic_ns timeline), and lossless `.jsonl` + `.mcap.json` reload.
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
from async_rua.runner import AsyncRUARunner, RunnerConfig
from async_rua.sim_wallclock import get_benchmark_tasks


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
    """Format per-task and aggregate Sync / M1 / M2 benchmark metrics as a Markdown table."""
    by_mode: dict[str, dict[str, TaskEvalResult]] = {
        mode: {r.task_id: r for r in results}
        for mode, results in report["results_by_mode"].items()
    }
    task_ids: list[str] = report["task_ids"]
    replay_m2: dict[str, dict[str, Any]] = report["m2_replay_reports"]

    lines: list[str] = [
        "### Async-RUA v1.0 5-Task A/B Benchmark (Sync vs Async M1 vs Async M2)",
        "",
        "| Task | Sync (s / ok / gap ms) | M1 (s / ok / gap ms) | M2 (s / ok / gap ms) | M2 Speedup vs Sync | M2 Blends | M2 KV Hit | M2 Overlap Inf |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for tid in task_ids:
        rs = by_mode["sync"][tid]
        r1 = by_mode["async_m1"][tid]
        r2 = by_mode["async_m2"][tid]
        sp = ((rs.wall_time_s - r2.wall_time_s) / max(rs.wall_time_s, 1e-6)) * 100.0
        ov = replay_m2.get(tid, {}).get("inference_overlapped_with_execution_count", 0)
        lines.append(
            f"| `{tid}` "
            f"| {rs.wall_time_s:.2f}s / {'PASS' if rs.success else 'FAIL'} / {rs.mean_idle_gap_ms:.1f}ms "
            f"| {r1.wall_time_s:.2f}s / {'PASS' if r1.success else 'FAIL'} / {r1.mean_idle_gap_ms:.1f}ms "
            f"| {r2.wall_time_s:.2f}s / {'PASS' if r2.success else 'FAIL'} / {r2.mean_idle_gap_ms:.1f}ms "
            f"| {sp:+.1f}% "
            f"| {r2.blended_commands} "
            f"| {r2.prefix_cache_hit_rate * 100.0:.1f}% "
            f"| {ov} |"
        )

    s = report["summary"]
    lines.append(
        f"| **TOTAL / AVG** "
        f"| **{s['sync_total_s']:.2f}s / {s['sync_success_count']}/{len(task_ids)} / {s['sync_avg_idle_gap_ms']:.1f}ms** "
        f"| **{s['m1_total_s']:.2f}s / {s['m1_success_count']}/{len(task_ids)} / {s['m1_avg_idle_gap_ms']:.1f}ms** "
        f"| **{s['m2_total_s']:.2f}s / {s['m2_success_count']}/{len(task_ids)} / {s['m2_avg_idle_gap_ms']:.1f}ms** "
        f"| **{s['m2_vs_sync_speedup_pct']:+.1f}%** "
        f"| **{s['m2_total_blends']}** "
        f"| **{s['m2_avg_kv_hit_rate'] * 100.0:.1f}%** "
        f"| **{s['m2_total_overlapped_inf']}** |"
    )
    lines.append("")
    lines.append(
        f"- **M1 vs Sync speedup**: `{s['m1_vs_sync_speedup_pct']:+.1f}%` "
        f"({s['sync_total_s']:.2f}s -> {s['m1_total_s']:.2f}s)"
    )
    lines.append(
        f"- **M2 vs M1 speedup**: `{s['m2_vs_m1_speedup_pct']:+.1f}%` "
        f"({s['m1_total_s']:.2f}s -> {s['m2_total_s']:.2f}s)"
    )
    lines.append(
        f"- **M2 vs Sync speedup**: `{s['m2_vs_sync_speedup_pct']:+.1f}%` "
        f"({s['sync_total_s']:.2f}s -> {s['m2_total_s']:.2f}s)"
    )
    return "\n".join(lines)


def run_ab_benchmark_report(
    record_dir: Path | str, *, seed: int = 0
) -> dict[str, Any]:
    """Run all 5 benchmark tasks across `sync`, `async_m1`, and `async_m2` and collect metrics."""
    rec_root = Path(record_dir)
    rec_root.mkdir(parents=True, exist_ok=True)
    tasks = get_benchmark_tasks(seed=seed)
    task_ids = [t.task_id for t in tasks]

    results_by_mode: dict[str, list[TaskEvalResult]] = {}
    for mode in ("sync", "async_m1", "async_m2"):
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
    m1_res = results_by_mode["async_m1"]
    m2_res = results_by_mode["async_m2"]

    sync_total_s = round(sum(r.wall_time_s for r in sync_res), 4)
    m1_total_s = round(sum(r.wall_time_s for r in m1_res), 4)
    m2_total_s = round(sum(r.wall_time_s for r in m2_res), 4)

    n = max(1, len(tasks))
    sync_sr = sum(1 for r in sync_res if r.success) / n
    m1_sr = sum(1 for r in m1_res if r.success) / n
    m2_sr = sum(1 for r in m2_res if r.success) / n

    summary = {
        "num_tasks": len(tasks),
        "sync_total_s": sync_total_s,
        "m1_total_s": m1_total_s,
        "m2_total_s": m2_total_s,
        "sync_success_count": sum(1 for r in sync_res if r.success),
        "m1_success_count": sum(1 for r in m1_res if r.success),
        "m2_success_count": sum(1 for r in m2_res if r.success),
        "sync_success_rate": round(sync_sr, 4),
        "m1_success_rate": round(m1_sr, 4),
        "m2_success_rate": round(m2_sr, 4),
        "sync_avg_idle_gap_ms": round(sum(r.mean_idle_gap_ms for r in sync_res) / n, 2),
        "m1_avg_idle_gap_ms": round(sum(r.mean_idle_gap_ms for r in m1_res) / n, 2),
        "m2_avg_idle_gap_ms": round(sum(r.mean_idle_gap_ms for r in m2_res) / n, 2),
        "m1_vs_sync_speedup_pct": round(
            ((sync_total_s - m1_total_s) / max(sync_total_s, 1e-6)) * 100.0, 2
        ),
        "m2_vs_m1_speedup_pct": round(
            ((m1_total_s - m2_total_s) / max(m1_total_s, 1e-6)) * 100.0, 2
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
    """Execute the full 5-task x 3-mode A/B benchmark once per test module."""
    record_dir = tmp_path_factory.mktemp("ab_benchmark") / "records"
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
    for res in m2_results:
        assert res.mean_idle_gap_ms < 200.0, (
            f"Task {res.task_id}: expected mean_idle_gap_ms < 200.0 ms, "
            f"got {res.mean_idle_gap_ms:.2f} ms (gaps={res.idle_gaps_ms})"
        )
        assert res.blended_commands >= 1, (
            f"Task {res.task_id}: expected blended_commands >= 1 in async_m2, "
            f"got {res.blended_commands}"
        )
        zero_gaps = sum(1 for g in res.idle_gaps_ms if g == 0.0)
        assert zero_gaps >= res.blended_commands, (
            f"Task {res.task_id}: expected >= {res.blended_commands} zero-ms gaps on blended "
            f"transitions, got {zero_gaps} (gaps={res.idle_gaps_ms})"
        )


# ======================================================================
# DoD Gate 2: End-to-End Speedup (Sync > M1 > M2, M2 >= 35% Faster vs Sync)
# ======================================================================


def test_dod_end_to_end_speedup(ab_report: dict[str, Any]) -> None:
    summary = ab_report["summary"]
    assert summary["m1_total_s"] < summary["sync_total_s"], (
        f"Expected async_m1 ({summary['m1_total_s']:.2f}s) faster than "
        f"sync ({summary['sync_total_s']:.2f}s)"
    )
    assert summary["m2_total_s"] < summary["m1_total_s"], (
        f"Expected async_m2 ({summary['m2_total_s']:.2f}s) faster than "
        f"async_m1 ({summary['m1_total_s']:.2f}s)"
    )
    assert summary["m2_vs_sync_speedup_pct"] >= 35.0, (
        f"Expected async_m2 end-to-end speedup >= 35.0% vs sync, "
        f"got {summary['m2_vs_sync_speedup_pct']:.2f}% "
        f"(sync={summary['sync_total_s']:.2f}s, m2={summary['m2_total_s']:.2f}s)"
    )


# ======================================================================
# DoD Gate 3: Zero Success Regression (M2 == 5/5 == 100%)
# ======================================================================


def test_dod_zero_success_regression(ab_report: dict[str, Any]) -> None:
    summary = ab_report["summary"]
    m2_results: list[TaskEvalResult] = ab_report["results_by_mode"]["async_m2"]
    failed_m2 = [r.task_id for r in m2_results if not r.success]
    assert summary["m2_success_count"] == 5 and summary["m2_success_rate"] == 1.0, (
        f"Expected async_m2 to achieve 5/5 (100%) success, failed tasks: {failed_m2}"
    )
    assert summary["m2_success_rate"] >= summary["sync_success_rate"] - 0.02, (
        f"Success regression: async_m2={summary['m2_success_rate']:.3f} < "
        f"sync={summary['sync_success_rate']:.3f} - 0.02"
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
# DoD Gate 5: Full 4-Stream Replayability, Skydive Overlap & MCAP Export
# ======================================================================


def test_dod_four_stream_replay_overlap_and_mcap_export(
    ab_report: dict[str, Any], tmp_path: Path
) -> None:
    m2_results: list[TaskEvalResult] = ab_report["results_by_mode"]["async_m2"]
    assert len(m2_results) == 5

    # Verify every recorded async_m2 JSONL timeline passes completeness, 4-stream reconstruction,
    # and genuine concurrent inference/execution overlap.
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

        comp = replayer.verify_replay_completeness()
        assert comp["complete"] is True, (
            f"Task {res.task_id}: verify_replay_completeness() failed: {comp}"
        )
        assert comp["inference_overlapped_with_execution_count"] >= 1, (
            f"Task {res.task_id}: expected >= 1 overlapped lookahead inference on recorded "
            f"monotonic_ns timeline, got {comp['inference_overlapped_with_execution_count']}"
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


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="async_rua_ab_") as td:
        report = run_ab_benchmark_report(Path(td) / "records", seed=0)
    s = report["summary"]
    ok = (
        s["m2_success_count"] == s["num_tasks"]
        and s["m2_avg_idle_gap_ms"] < 200.0
        and s["m2_vs_sync_speedup_pct"] >= 35.0
        and s["m2_avg_kv_hit_rate"] >= 0.70
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
