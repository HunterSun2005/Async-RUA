"""G1 throughput evaluation with one EGL context per active task group."""

from __future__ import annotations

import multiprocessing
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

from .libero_serial import _postprocess, _prepare, _run_group, _summary

_CLOCK = "eval_pause_idle"


def resolve_workers(workers=0, sam3_has_batch=False):
    return workers if workers > 0 else (4 if sam3_has_batch else 2)


def _initialize_worker():
    os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", OMP_NUM_THREADS="2")


def _worker(group, options):
    # Persist each seed under the archive file lock before starting another.
    return [_postprocess(row, options["output_dir"]) for row in _run_group(group, clock_mode=_CLOCK, **options)]


def run_libero_pool(
    episodes,
    *,
    vllm_url,
    model,
    sam3_url,
    output_dir,
    workers=0,
    mode="async_m2",
    max_tokens=128,
    max_steps=20,
    timeout_s=240.0,
    resume=False,
    sam3_has_batch=False,
    som_mode="off",
    prompt_profile="v26",
    seed_distractor_prompts=False,
) -> dict:
    workers = resolve_workers(workers, sam3_has_batch)
    pending, rows = _prepare(episodes, output_dir, resume, _CLOCK)
    groups = defaultdict(list)
    for ep in pending:
        groups[ep.suite, ep.task_id].append(ep)
    options = dict(
        vllm_url=vllm_url,
        model=model,
        sam3_url=sam3_url,
        output_dir=output_dir,
        mode=mode,
        max_tokens=max_tokens,
        max_steps=max_steps,
        timeout_s=timeout_s,
        som_mode=som_mode,
        prompt_profile=prompt_profile,
        seed_distractor_prompts=seed_distractor_prompts,
    )
    if groups:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn"), initializer=_initialize_worker
        ) as pool:
            jobs = [pool.submit(_worker, group, options) for group in groups.values()]
            for future in as_completed(jobs):
                rows.extend(future.result())
    return _summary(rows, output_dir, _CLOCK, workers)
