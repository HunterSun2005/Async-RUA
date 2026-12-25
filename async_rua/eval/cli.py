"""CLI for offline analysis and cooperative, archived GPU evaluations."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import subprocess
import sys
import time

from . import store
from .attribution import attribute_run
from .compare import compare_runs, load_eval_source, render_comparison_markdown
from .gpu_guard import DEFAULT_LOCK, GpuMonitor, GpuWindowLock
from .preflight import eligible_for_release, run_preflight
from .schema import EvalRunReport, RunMeta, GateSummary, EvalEpisodeRecord, from_task_eval_dict
from .suites import PARTITIONS, expand_episodes, get_suite, list_suites, stratified_summary, task_tag
from .timeline_view import compute_timeline_metrics, format_timeline_turns

DATASET = PARTITIONS.parent
DIAG = DATASET.with_name(DATASET.name + "_diag")
DEFAULTS = {
    "g0": "g0_frozen",
    "rollout": "g1_core10",
    "g1": "g1_core10",
    "g2": "g2_core10",
    "g3": "g3_faults",
    "3w": "3w_staged",
}


def _parser():
    parser = argparse.ArgumentParser(prog="python -m async_rua.eval")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("suites").add_argument("--json", action="store_true")
    timeline = commands.add_parser("timeline")
    timeline.add_argument("path", type=Path)
    timeline.add_argument("--metrics", action="store_true")
    attr = commands.add_parser("attribute")
    attr.add_argument("path", type=Path)
    attr.add_argument("--records-dir", type=Path)
    compare = commands.add_parser("compare")
    compare.add_argument("sources", nargs="+")
    compare.add_argument("--suites", nargs="+")
    compare.add_argument("--variant")
    compare.add_argument("--json", action="store_true")
    compare.add_argument("--output", type=Path)
    for cmd in ("build-geom", "build-diag"):
        p = commands.add_parser(cmd)
        p.add_argument("--dataset-dir", type=Path, default=DATASET)
        p.add_argument("--run-dir", type=Path, required=True)
        p.add_argument("--sam3-cache", type=Path, required=True)
        p.add_argument("--lock-path", default=DEFAULT_LOCK)
        if cmd == "build-geom":
            p.add_argument("--output-path", type=Path)
            p.add_argument("--physics-workers", type=int, default=4)
        else:
            p.add_argument("--output-dir", type=Path, default=DIAG)
            p.add_argument("--seed", type=int, default=2026)
            p.add_argument("--max-per-slice", type=int, default=45)
            p.add_argument("--with-3w", action="store_true")
    for cmd in ("preflight", "g0", "rollout", "g3", "3w", "all"):
        p = commands.add_parser(cmd, aliases=["g1", "g2"] if cmd == "rollout" else [])
        p.add_argument("--vllm-url", default=None if cmd == "preflight" else "http://127.0.0.1:18080/v1")
        p.add_argument("--model", "--served-name", default=None if cmd == "preflight" else "fast-rua-qwen27b")
        p.add_argument("--sam3-url", default=None if cmd == "preflight" else "http://127.0.0.1:18300")
        p.add_argument("--owned-pid", dest="owned_pids", type=int, action="append")
        p.add_argument("--allow-foreign-gpu", action="store_true")
        p.add_argument("--check-nvenc", action="store_true")
        p.add_argument("--cache-probe", action="store_true")
        p.add_argument("--lock-path", default=DEFAULT_LOCK)
        if cmd == "preflight":
            p.add_argument("--profile", choices=("realtime", "throughput"), default="realtime")
            continue
        if cmd == "all":
            p.add_argument("--profile", choices=("quick", "standard", "release"), default="standard")
            p.add_argument("--baseline", action="append", default=[])
        else:
            gates = ("G1", "G2") if cmd == "rollout" else (cmd.upper(),)
            p.add_argument("--suite", choices=[s.name for s in list_suites() if s.gate in gates])
        p.add_argument("--model-tag")
        p.add_argument("--checkpoint-path", default="")
        p.add_argument("--root", "--archive-root", type=Path, default=store.ROOT)
        p.add_argument("--resume", type=Path, metavar="RUN_DIR")
        p.add_argument("--monitor", action="store_true")
        p.add_argument("--seeds", nargs="+", type=int)
        p.add_argument("--timeout-s", type=float)
        p.add_argument("--max-steps", type=int)
        p.add_argument("--workers", type=int, default=2)
        p.add_argument("--repeats", "--trials", type=int)
        p.add_argument("--export-video", action="store_true")
        p.add_argument("--teacher", help="G1 teacher success fraction or result file")
        p.add_argument("--backend", default="sim", choices=("sim", "libero", "vllm"))
        p.add_argument("--scenarios")
        if cmd in ("rollout", "g3", "3w", "all"):
            p.add_argument("--som-mode", choices=("off", "id_pill"), default="off")
            p.add_argument("--prompt-profile", choices=("v26", "v27"), default="v26")
            p.add_argument("--seed-distractor-prompts", action="store_true")
        p.add_argument("--dataset-dir", type=Path, default=DATASET)
        p.add_argument("--diag-dir", type=Path, default=DIAG)
        if cmd in ("g0", "all"):
            p.add_argument("--tokenizer-path", type=Path)
            p.add_argument("--concurrency", type=int, default=8)
            p.add_argument("--kv-budget-tokens", type=int, default=24000)
            p.add_argument("--limit-packs", type=int, default=0)
    return parser


def _preflight(args, profile):
    return run_preflight(
        profile=profile,
        **{
            k: getattr(args, k)
            for k in (
                "vllm_url",
                "model",
                "sam3_url",
                "owned_pids",
                "allow_foreign_gpu",
                "check_nvenc",
                "cache_probe",
            )
        },
    )


def _build(args):
    options = vars(args).copy()
    cmd = options.pop("command")
    with GpuWindowLock(options.pop("lock_path"), "throughput"):
        if cmd == "build-geom":
            from .datasets.build_geom_sidecar import build_geom_sidecar

            return build_geom_sidecar(**options)
        from .datasets.build_val_diagnostic import build_val_diagnostic

        return build_val_diagnostic(**options)


def _runner(name):
    if name == "g0_offline":
        from .runners.g0_offline import run_g0_eval

        return run_g0_eval
    if name == "libero_serial":
        from .runners.libero_serial import run_libero_serial

        return run_libero_serial
    if name == "libero_pool":
        from .runners.libero_pool import run_libero_pool

        return run_libero_pool
    if name == "fr3_single_arm":
        from .runners.fr3_single_arm import run_fr3_single_arm

        return run_fr3_single_arm
    if name == "staged_3w":
        from .runners.staged_3w import run_staged_3w_trials

        return run_staged_3w_trials
    if name == "g3_faults":
        from .faults.suite import run_g3_fault_suite

        return run_g3_fault_suite
    raise ValueError(name)


def _git(*args):
    return subprocess.check_output(["git", *args], text=True, cwd=Path(__file__).parent).strip()


@dataclass
class _ArchiveMeta(RunMeta):
    eligible_for_release: bool = False


def _record_preflight(meta, args, checks, *, resume=False):
    meta.git_dirty |= bool(_git("status", "--porcelain"))
    eligible = eligible_for_release(checks, git_dirty=meta.git_dirty)
    meta.eligible_for_release = eligible and (not resume or meta.eligible_for_release)
    contamination = dict(
        flag=checks.get("contamination_flag", "unchecked"),
        foreign_pids=checks.get("foreign_pids", []),
        apps=checks.get("apps", []),
        errors=checks.get("errors", []),
        allow_foreign_gpu=args.allow_foreign_gpu,
        git_dirty=meta.git_dirty,
    )
    if resume:
        previous = meta.contamination.copy()
        contamination["history"] = [*previous.pop("history", []), previous]
    meta.contamination = contamination


def _new_run(args, spec, checks):
    tag = args.model_tag or (args.model or "default").split("/")[-1]
    if args.resume:
        run = args.resume
        meta = _ArchiveMeta.from_dict(json.loads((run / "run_meta.json").read_text()))
        if (
            meta.suite != spec.name
            or (args.model_tag and meta.model_tag != tag)
            or (meta.served_name and args.model != meta.served_name)
        ):
            raise ValueError("Resume suite or model mismatch")
        if args.seeds is None:
            args.seeds = meta.params.get("seeds")
        if checks:
            _record_preflight(meta, args, checks, resume=True)
            store.atomic_write_json(run / "run_meta.json", meta)
        return run, meta
    sha = _git("rev-parse", "HEAD")
    meta = _ArchiveMeta(
        suite=spec.name,
        gate=spec.gate,
        hw_class=spec.hw_class,
        clock_mode=spec.clock_mode,
        model_tag=tag,
        served_name=args.model or "",
        checkpoint_path=args.checkpoint_path,
        git_sha=sha,
        params=json.loads(json.dumps(vars(args), default=str)),
        hardware={"gpus": checks.get("gpus", [])},
        servers={k: checks[k] for k in ("sam3", "vllm") if k in checks},
    )
    _record_preflight(meta, args, checks)
    run = store.create_run_dir(tag, spec.name, sha, root=args.root)
    meta.run_id = run.name
    meta.params["suite_spec"] = asdict(spec)
    if spec.gate == "G0" and args.limit_packs:
        meta.comparability_notes.append(f"G0 restricted to the first {args.limit_packs} packs.")
    store.atomic_write_json(run / "run_meta.json", meta)
    return run, meta


def _invoke(fn, args, spec, run, episodes, checks=None):
    checks = checks or {}
    seeds = tuple(args.seeds or spec.default_seeds)
    opts = dict(vllm_url=args.vllm_url, model=args.model, sam3_url=args.sam3_url)
    som_mode = getattr(args, "som_mode", "off")
    prompt_profile = getattr(args, "prompt_profile", "v26")
    seed_distractor_prompts = getattr(args, "seed_distractor_prompts", False)
    timeout = args.timeout_s or spec.timeout_s
    if spec.gate == "G3":
        return fn(
            **opts, output_dir=run / "records", backend=args.backend, scenarios=args.scenarios, seed=seeds[0],
            som_mode=som_mode, prompt_profile=prompt_profile,
            seed_distractor_prompts=seed_distractor_prompts,
        )
    if spec.gate == "G0":
        diag = spec.name == "g0_diag"
        directory = args.diag_dir if diag else args.dataset_dir
        filename = "val_diagnostic" if diag else "validation"
        return fn(
            vllm_url=args.vllm_url,
            model=args.model,
            output_path=run / "g0_predictions.jsonl",
            dataset_path=directory / f"{filename}.jsonl",
            geom_sidecar_path=directory / f"{filename}.geom.jsonl",
            tokenizer_path=args.tokenizer_path,
            concurrency=args.concurrency,
            kv_budget_tokens=args.kv_budget_tokens,
            limit_packs=args.limit_packs,
            resume=bool(args.resume),
        )
    if spec.gate == "3W":
        return fn(
            **opts,
            output_dir=run / "records",
            trials=args.repeats or spec.repeats,
            timeout_s=timeout,
            clock_mode=spec.clock_mode,
            export_video=args.export_video,
            som_mode=som_mode,
            prompt_profile=prompt_profile,
            seed_distractor_prompts=False,
        )
    extra = {}
    if spec.runner == "libero_pool":
        extra["sam3_has_batch"] = bool(checks.get("sam3", {}).get("segment_batch"))
    return fn(
        episodes=episodes,
        **opts,
        output_dir=run,
        workers=1 if spec.gate == "G2" else args.workers,
        timeout_s=timeout,
        max_steps=args.max_steps or spec.max_steps,
        resume=bool(args.resume),
        **extra,
        som_mode=som_mode,
        prompt_profile=prompt_profile,
        seed_distractor_prompts=seed_distractor_prompts,
    )


def _gate(spec, records, args, report):
    gate = report.get("gate_report") or report.get("overall_g0") or report.get("gate")
    if isinstance(gate, dict):
        return gate
    if spec.gate == "G0":
        return report
    originals = []
    for record in records:
        raw = record.details
        telemetry = dict(raw.get("details", raw))
        for key in ("policy_ttfa_s", "ttfa_s", "overlap_v2", "overlap"):
            if getattr(record, key) is not None:
                telemetry.setdefault(key, getattr(record, key))
        originals.append(dict(record.to_dict(), details=telemetry))
    if spec.gate == "G2":
        from async_rua.tools.eval_gates_v3 import evaluate_g2

        return evaluate_g2(originals)
    if spec.gate == "G1" and args.teacher:
        from async_rua.tools.eval_gates_v3 import evaluate_g1

        try:
            teacher = float(args.teacher)
        except ValueError:
            teacher = args.teacher
        return evaluate_g1(originals, teacher)
    notes = ["G1 requires --teacher for a gate verdict"] if spec.gate == "G1" else []
    return dict(gate=spec.gate, passed=None, metrics=stratified_summary(records), notes=notes)


def _run(args, name, checks):
    spec = get_suite(name)
    with GpuWindowLock(args.lock_path, spec.hw_class):
        if spec.hw_class == "realtime_exclusive" and (args.command == "all" or spec.gate in ("G2", "G3")):
            checks = _preflight(args, "realtime")
            if not checks["ok"]:
                # Single-suite diagnostics can still run without GPU telemetry
                # (e.g. simulated faults). Never waive a detected foreign PID.
                if args.command == "all" or checks.get("contamination_flag") != "unknown" or checks.get("foreign_pids"):
                    raise RuntimeError(str(checks["errors"]))
                print(f"GPU status unknown, run ineligible for release. {checks['errors']}", file=sys.stderr)
        fn = _runner(spec.runner)
        run, meta = _new_run(args, spec, checks)
        completed = store.load_completed_keys(run)
        episodes = [
            ep for ep in expand_episodes(spec, args.seeds) if (ep.family, ep.seed, 0) not in completed
        ]
        start = time.monotonic()
        if (
            args.resume
            and not spec.base_tasks
            and (run / "gate.json").is_file()
            and (run / "report.md").is_file()
        ):
            return run
        with GpuMonitor(run / "gpu.csv", args.monitor):
            raw = _invoke(fn, args, spec, run, episodes, checks) if episodes or not spec.base_tasks else []
        result = raw.to_dict() if hasattr(raw, "to_dict") else raw
        report = result if isinstance(result, dict) else {}
        if spec.gate == "G0":
            store.atomic_write_json(run / "g0_report.json", report)
        else:
            # LIBERO persists each completed episode directly, including on interrupted runs.
            completed = store.load_completed_keys(run)
            rows = report.get("results", report.get("trials", [])) if report else result
            for i, value in enumerate(rows):
                row = value.to_dict() if hasattr(value, "to_dict") else value
                task = row.get("scenario") or row.get("task_id", name)
                seed = row.get(
                    "seed",
                    (row.get("details") or {}).get("seed", episodes[i].seed if i < len(episodes) else 0),
                )
                attempt = row.get("attempt", i if spec.gate == "3W" else 0)
                if (task, seed, attempt) in completed:
                    continue
                if "episode_id" in row:
                    record = EvalEpisodeRecord.from_dict(row)
                else:
                    record = from_task_eval_dict(
                        row,
                        task_id=task,
                        suite=name,
                        clock_mode=spec.clock_mode,
                        success=row.get("success", row.get("seal_success", False)),
                        tag=row.get("tag") or task_tag(task),
                        seed=seed,
                        attempt=attempt,
                    )
                store.append_result(run, record)
                completed.add((task, seed, attempt))
        records = [EvalEpisodeRecord.from_dict(r) for r in store.read_jsonl(run / "results.jsonl")]
        if spec.gate != "G0" and not records:
            raise ValueError(f"{name} returned no episodes")
        gate = _gate(spec, records, args, report)
        attr = attribute_run(records, run / "records")
        meta.timing["wall_s"] = meta.timing.get("wall_s", 0.0) + time.monotonic() - start
        summary = stratified_summary(records)
        archive = EvalRunReport(meta, records, GateSummary.from_dict(gate), attr, summary)
        markdown = (
            f"# {name} ({meta.model_tag})\n\n```json\n"
            + json.dumps(dict(gate=gate, summary=summary, failures=attr["histogram"]), indent=2)
            + "\n```\n"
        )
        store.write_report(run, archive, markdown, gate=gate)
        index = run.parents[2] / "index.jsonl"
        if (
            args.resume
            and index.exists()
            and any(r.get("run_dir") == str(run) for r in store.read_jsonl(index))
        ):
            return run
        store.register_run_in_index(
            index,
            dict(
                run_dir=str(run),
                suite=name,
                model_tag=meta.model_tag,
                passed=gate.get("passed"),
                run_id=meta.run_id,
            ),
        )
        return run


def _all(args):
    if args.resume:
        raise ValueError("--resume requires an individual suite")
    with GpuWindowLock(args.lock_path, "realtime_exclusive"):
        checks = _preflight(args, "realtime")
    if not checks["ok"]:
        print(json.dumps(checks, indent=2))
        return 1
    quick = args.profile == "quick"
    names = ["g0_frozen", "g0_diag", "g1_smoke" if quick else "g1_core10", "g2_core10", "libero_10_full"]
    if args.profile == "release":
        names.append("libero_spatial_10")
    names.extend(["g3_faults", "3w_staged"])
    if not quick:
        names.append("3w_single_arm")
    elif not args.repeats:
        args.repeats = 1
    paths = []
    for name in names:
        path = _run(args, name, checks)
        paths.append(path)
        print(path)
    print(render_comparison_markdown(compare_runs([*args.baseline, *paths])))
    return 0


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "suites":
            if args.json:
                print(json.dumps([asdict(s) for s in list_suites()], indent=2))
            else:
                for s in list_suites():
                    print(
                        s.name,
                        s.gate,
                        s.runner,
                        s.clock_mode,
                        s.hw_class,
                        len(s.base_tasks),
                        s.default_seeds,
                        s.repeats,
                    )
        elif args.command == "timeline":
            print(
                json.dumps(compute_timeline_metrics(args.path), indent=2)
                if args.metrics
                else format_timeline_turns(args.path)
            )
        elif args.command == "attribute":
            path = args.path
            records_dir = args.records_dir
            if path.is_dir():
                records_dir = records_dir or path / "records"
                path = path / "results.jsonl"
            print(json.dumps(attribute_run(path, records_dir), indent=2))
        elif args.command == "compare":
            report = compare_runs(
                [load_eval_source(p, variant=args.variant) for p in args.sources], suites=args.suites
            )
            text = json.dumps(report, indent=2) if args.json else render_comparison_markdown(report)
            if args.output:
                args.output.write_text(text, encoding="utf8")
            else:
                print(text)
        elif args.command == "preflight":
            with GpuWindowLock(args.lock_path, "throughput"):
                result = _preflight(args, args.profile)
            print(json.dumps(result, indent=2))
            return int(not result["ok"])
        elif args.command.startswith("build-"):
            print(json.dumps(_build(args), indent=2, default=str))
        elif args.command == "all":
            return _all(args)
        else:
            name = args.suite or DEFAULTS[args.command]
            print(_run(args, name, {}))
    except (ImportError, OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")
    return 0
