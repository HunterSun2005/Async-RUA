"""Exclusive realtime rollouts and the per-task loop shared with G1."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path

from ..schema import EvalEpisodeRecord
from ..store import append_result, atomic_write_json, read_jsonl
from ..suites import EpisodeSpec


def _prepare(episodes, output_dir, resume, clock_mode):
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "results.jsonl"
    existing = list(read_jsonl(path)) if resume and path.exists() else []
    if any(r.get("clock_mode", clock_mode) != clock_mode for r in existing):
        raise ValueError("cannot resume a different clock mode")
    completed = {(str(r["task_id"]), int(r["seed"])) for r in existing}
    pending = []
    for ep in episodes:
        if isinstance(ep, dict):
            if ep.get("clock_mode", clock_mode) != clock_mode:
                raise ValueError(f"expected {clock_mode} episodes")
            ep = EpisodeSpec(ep["suite"], int(ep["task_id"]), int(ep["seed"]), ep.get("tag", ""))
        elif isinstance(ep, (tuple, list)):
            ep = EpisodeSpec(*ep) if len(ep) == 4 else EpisodeSpec(*ep, "")
        if getattr(ep, "clock_mode", clock_mode) != clock_mode:
            raise ValueError(f"expected {clock_mode} episodes")
        if (ep.family, ep.seed) not in completed:
            pending.append(ep)
    if not resume or not path.exists():
        path.write_text("")
    return pending, existing


def _postprocess(row, output_dir):
    try:
        from ..attribution import attribute_episode
    except ImportError:
        pass
    else:
        row["failure"] = attribute_episode(row)
    append_result(output_dir, row)
    return row


def _run_group(
    group,
    *,
    vllm_url,
    model,
    sam3_url,
    output_dir,
    clock_mode,
    mode,
    max_tokens,
    max_steps,
    timeout_s,
    fast_perception=True,
    som_mode="off",
    prompt_profile="v26",
    seed_distractor_prompts=False,
):
    from async_rua.contracts import TaskSpec
    from async_rua.runner import AsyncRUARunner, RunnerConfig
    from async_rua.sim_wallclock import LiberoRuaHarnessAdapter

    first = group[0]
    cfg = RunnerConfig(
        engine_version="v3",
        mode=mode,
        hal_backend="libero",
        libero_suite=first.suite,
        libero_task_id=first.task_id,
        libero_clock_mode=clock_mode,
        seed=first.seed,
        llm_backend="vllm",
        vllm_url=vllm_url,
        vllm_model=model,
        vllm_max_tokens=max_tokens,
        perception_backend="sam3",
        sam3_url=sam3_url,
        max_steps=max_steps,
        timeout_s=timeout_s,
        record_dir=str(Path(output_dir) / "records"),
        som_mode=som_mode,
        prompt_profile=prompt_profile,
        seed_distractor_prompts=seed_distractor_prompts,
    )
    if hasattr(cfg, "fast_perception"):
        cfg.fast_perception = fast_perception
    hal = LiberoRuaHarnessAdapter.from_libero_task(
        first.suite, first.task_id, seed=first.seed, clock_mode=clock_mode, lazy_jpeg=fast_perception
    )
    try:
        runner = AsyncRUARunner(cfg, hal=hal)
        runner.start()
        instruction = hal.instruction
        for ep in group:
            cfg.seed = ep.seed
            task = TaskSpec(
                task_id=ep.family,
                instruction=instruction,
                objects=[],
                goal={"type": "libero_env"},
                seed=ep.seed,
                timeout_s=timeout_s,
            )
            raw = runner.run_task(task).to_dict()
            yield EvalEpisodeRecord.from_task_eval_dict(
                raw,
                task_id=ep.family,
                seed=ep.seed,
                suite=ep.suite,
                tag=ep.tag,
                instruction=instruction,
                clock_mode=clock_mode,
            ).to_dict()
    finally:
        hal.close()


def _summary(rows, output_dir, clock_mode, workers):
    report = dict(
        results=rows,
        workers=workers,
        clock_mode=clock_mode,
        episodes=len(rows),
        successes=sum(r["success"] for r in rows),
    )
    report["success_rate"] = report["successes"] / len(rows) if rows else None
    atomic_write_json(Path(output_dir) / "summary.json", report)
    return report


def run_libero_serial(
    episodes,
    *,
    vllm_url,
    model,
    sam3_url,
    output_dir,
    clock_mode="wallclock_realtime",
    mode="async_m2",
    max_tokens=128,
    max_steps=20,
    timeout_s=90.0,
    workers=1,
    allow_unsafe_parallel=False,
    resume=False,
    fast_perception=True,
    som_mode="off",
    prompt_profile="v26",
    seed_distractor_prompts=False,
) -> dict:
    if clock_mode == "wallclock_realtime" and workers > 1 and not allow_unsafe_parallel:
        raise ValueError("wallclock_realtime requires workers=1 to prevent GPU/vLLM telemetry contamination")
    if clock_mode not in ("eval_pause_idle", "wallclock_realtime"):
        raise ValueError("invalid LIBERO clock mode")
    pending, rows = _prepare(episodes, output_dir, resume, clock_mode)
    jobs = []
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="episode-report") as reports:
        for _, group in groupby(pending, key=lambda e: (e.suite, e.task_id)):
            for row in _run_group(
                list(group),
                vllm_url=vllm_url,
                model=model,
                sam3_url=sam3_url,
                output_dir=output_dir,
                clock_mode=clock_mode,
                mode=mode,
                max_tokens=max_tokens,
                max_steps=max_steps,
                timeout_s=timeout_s,
                fast_perception=fast_perception,
                som_mode=som_mode,
                prompt_profile=prompt_profile,
                seed_distractor_prompts=seed_distractor_prompts,
            ):
                jobs.append(reports.submit(_postprocess, row, output_dir))
    rows.extend(job.result() for job in jobs)
    return _summary(rows, output_dir, clock_mode, 1)
