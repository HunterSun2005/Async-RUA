"""Read-only evaluation import and paired comparisons."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean

from .attribution import attribute_run, resolve_record
from .schema import from_task_eval_dict
from .store import read_jsonl
from .suites import stratified_summary, task_tag
from .timeline_view import compute_timeline_metrics


def wilson_ci(k, n, z=1.96):
    if not 0 <= k <= n:
        raise ValueError("Expected 0 <= k <= n")
    if not n:
        return (0.0, 1.0)
    p = k / n
    center = p + z * z / (2 * n)
    delta = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    scale = 1 + z * z / n
    return (
        max(0.0, (center - delta) / scale) if k else 0.0,
        min(1.0, (center + delta) / scale) if k < n else 1.0,
    )


def mcnemar_exact_p(b, c):
    if min(b, c) < 0:
        raise ValueError("Negative flip counts")
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / (1 << n))


_LEGACY = {
    "g1_pause_idle_10tasks": "g1_core10",
    "g2_wallclock_10tasks": "g2_core10",
    "libero10_full_wallclock": "libero_10_full",
}


def _json(path):
    return json.loads(path.read_text(encoding="utf8"))


def _rollout(rows, directory, suite, notes):
    records = []
    for original in rows:
        row = (
            dict(original)
            if "episode_id" in original
            else from_task_eval_dict(original, suite=suite).to_dict()
        )
        row["tag"] = row.get("tag") or task_tag(row["task_id"])
        if row.get("overlap_legacy") is not None:
            notes.add("Legacy overlap uses idle gaps and is excluded from overlap_v2.")
        path = resolve_record(row, directory)
        if path:
            row["record_path"] = str(path)
            if row.get("overlap_v2") is None or row.get("policy_ttfa_s") is None:
                metrics = compute_timeline_metrics(path)
                if metrics["consumed_infer_span_s"] and row.get("overlap_v2") is None:
                    row["overlap_v2"] = metrics["overlap_v2"]
                    notes.add("Offline-recomputed overlap_v2 uses finished inference and recorded motion.")
                if row.get("policy_ttfa_s") is None and metrics["policy_ttfa_s"] is not None:
                    row["policy_ttfa_s"] = metrics["policy_ttfa_s"]
                    notes.add("Offline policy TTFA starts at first inference when loop-ready is absent.")
        records.append(row)
    return records


def load_eval_source(path_or_dir, *, label=None, variant=None):
    path = Path(path_or_dir)
    if not path.exists():
        raise FileNotFoundError(path)
    if (
        path.name in ("run_meta.json", "results.jsonl", "gate.json", "g0_report.json")
        and (path.parent / "run_meta.json").is_file()
    ):
        path = path.parent
    root = path if path.is_dir() else path.parent
    runs = []
    if path.is_dir() and (root / "run_meta.json").exists():
        meta = _json(root / "run_meta.json")
        label = label or meta.get("model_tag") or root.name
        notes = set(meta.get("comparability_notes", []))
        contamination = meta.get("contamination") or {}
        if isinstance(contamination, dict) and contamination.get("flag") == "dirty":
            notes.add(f"{label} ran with foreign GPU processes.")
        gate = _json(root / "gate.json") if (root / "gate.json").exists() else {}
        suite = meta["suite"]
        report = _json(root / "g0_report.json") if (root / "g0_report.json").exists() else gate
        g0 = report.get("overall_g0", report).get("metrics", {}) if suite.startswith("g0") else {}
        results = root / "results.jsonl"
        rows = (
            _rollout(read_jsonl(results), root / "records", suite, notes)
            if results.exists() and not suite.startswith("g0")
            else []
        )
        attr = (
            _json(root / "attribution.json") if (root / "attribution.json").exists() else attribute_run(rows)
        )
        runs.append(
            dict(
                label=label,
                suite=suite,
                meta=meta,
                gate=gate,
                records=rows,
                g0=g0,
                histogram=attr.get("histogram", {}),
                comparability_notes=sorted(notes),
            )
        )
    else:
        label = label or (root.name if path.is_dir() else path.stem)
        files = (
            [path]
            if path.is_file()
            else sorted(
                f
                for f in root.glob("*.json")
                if f.match("g0_*.report.json") or f.stem.startswith(tuple(_LEGACY))
            )
        )
        for f in files:
            notes = set()
            prefix = next((k for k in _LEGACY if f.stem.startswith(k)), None)
            suffix = f.stem[len(prefix) :].lstrip("_") if prefix else ""
            if variant and prefix and (suffix or "base") != variant and variant != f.stem:
                continue
            data = _json(f) if f.suffix != ".jsonl" else list(read_jsonl(f))
            rows, g0, gate = [], {}, {}
            if isinstance(data, dict) and ("overall_g0" in data or data.get("gate") == "G0"):
                suite = f.name.split(".")[0]
                gate = data.get("overall_g0", data)
                g0 = gate.get("metrics", {})
                notes.add(
                    f"{suite} is a legacy validation set. Check split and sample size against g0_frozen."
                )
            else:
                if isinstance(data, dict):
                    data = data.get("results", [data])
                suite = _LEGACY.get(prefix) or (data[0].get("suite") if data else None) or f.stem
                category = "libero10" if suite == "libero_10_full" else suite[:2]
                directory = root / ("records_" + category + ("_" + suffix if suffix else ""))
                if not directory.exists() and data and data[0].get("record_path"):
                    directory = root / Path(data[0]["record_path"]).parent.name
                rows = _rollout(data, directory, suite, notes)
            runs.append(
                dict(
                    label=label + ("/" + suffix if suffix and path.is_dir() else ""),
                    suite=suite,
                    meta={"legacy": True},
                    records=rows,
                    gate=gate,
                    g0=g0,
                    histogram=attribute_run(rows)["histogram"],
                    comparability_notes=sorted(notes),
                )
            )
    if not runs:
        raise ValueError(f"No evaluation results in {path}")
    return dict(
        label=label,
        runs=runs,
        comparability_notes=sorted({n for r in runs for n in r["comparability_notes"]}),
    )


def _paired(base, run):
    def outcomes(rows):
        return {(r["task_id"], r.get("seed", 0), r.get("attempt", 0)): r["success"] for r in rows}

    left, right = outcomes(base["records"]), outcomes(run["records"])
    common = sorted(left.keys() & right.keys())
    flips = [
        dict(task_id=k[0], seed=k[1], attempt=k[2], change="FAIL -> PASS" if right[k] else "PASS -> FAIL")
        for k in common
        if left[k] != right[k]
    ]
    b = sum(f["change"] == "FAIL -> PASS" for f in flips)
    c = len(flips) - b
    before, after = base["histogram"], run["histogram"]
    return dict(
        baseline=base["label"],
        label=run["label"],
        suite=run["suite"],
        paired=len(common),
        flips=flips,
        fail_to_pass=b,
        pass_to_fail=c,
        mcnemar_p=mcnemar_exact_p(b, c) if common else None,
        failure_shift={k: after.get(k, 0) - before.get(k, 0) for k in sorted(before.keys() | after.keys())},
    )


def compare_runs(sources, *, suites=None):
    summaries, pairs, baseline, notes = [], [], {}, set()
    if isinstance(suites, str):
        suites = [suites]
    for source in sources:
        if isinstance(source, (str, Path)):
            source = load_eval_source(source)
        for run in source["runs"]:
            name = run["suite"]
            if suites and name not in suites:
                continue
            rows = run["records"]
            notes.update(run["comparability_notes"])

            def avg(key):
                values = [r[key] for r in rows if r.get(key) is not None]
                return mean(values) if values else None

            summaries.append(
                dict(
                    label=run["label"],
                    suite=name,
                    **stratified_summary(rows),
                    overlap_v2=avg("overlap_v2"),
                    policy_ttfa_s=avg("policy_ttfa_s"),
                    ttfa_s=avg("ttfa_s"),
                    flushes=avg("flush_count"),
                    g0=run["g0"],
                    histogram=run["histogram"],
                )
            )
            if rows:
                if name in baseline:
                    pairs.append(_paired(baseline[name], run))
                else:
                    baseline[name] = run
    return dict(summary=summaries, pairs=pairs, comparability_notes=sorted(notes))


def render_comparison_markdown(cmp):
    def fmt(v):
        return "—" if v is None else f"{v:.3g}" if isinstance(v, (int, float)) else str(v)

    def rate(group):
        return f"{group['successes']}/{group['n']} ({group['success_rate']:.1%})" if group["n"] else "—"

    lines = [
        "# Evaluation comparison",
        "",
        "| Version | Suite | Overall | seen | unseen_frozen | Wilson 95% CI | overlap_v2 | Policy TTFA (s) | TTFA (s) | Flushes | G0 metrics |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in cmp["summary"]:
        group, by = row["overall"], row["by_tag"]
        ci = " – ".join(f"{x:.1%}" for x in group["wilson_ci"]) if group["n"] else "—"
        metrics = ", ".join(f"{k}={fmt(v)}" for k, v in row["g0"].items()) or "—"
        cells = [
            row["label"],
            row["suite"],
            rate(group),
            rate(by["seen"]),
            rate(by["unseen_frozen"]),
            ci,
            *(fmt(row[k]) for k in ("overlap_v2", "policy_ttfa_s", "ttfa_s", "flushes")),
            metrics,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Paired task flips",
        "",
        "| Suite | Versions | Paired | FAIL -> PASS | PASS -> FAIL | McNemar exact p | Failure taxonomy shift |",
        "|---|---|---|---|---|---|---|",
    ]
    for pair in cmp["pairs"]:

        def tasks(change):
            return (
                ", ".join(
                    f"{f['task_id']} (seed {f['seed']}, attempt {f['attempt']})"
                    for f in pair["flips"]
                    if f["change"] == change
                )
                or "—"
            )

        shift = ", ".join(f"{k} {v:+d}" for k, v in pair["failure_shift"].items()) or "—"
        lines.append(
            f"| {pair['suite']} | {pair['baseline']} → {pair['label']} | {pair['paired']} "
            f"| {pair['fail_to_pass']} {tasks('FAIL -> PASS')} | {pair['pass_to_fail']} {tasks('PASS -> FAIL')} "
            f"| {fmt(pair['mcnemar_p'])} | {shift} |"
        )
    if cmp["comparability_notes"]:
        lines += ["", "## Comparability", "", *("- " + n for n in cmp["comparability_notes"])]
    return "\n".join(lines) + "\n"
