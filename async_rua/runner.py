"""Main orchestrator for Async-RUA v1.0 supporting one-click switching between
original synchronous Fast-RUA (`sync`), Milestone 1 (`async_m1`), and full
Skydive asynchronous streaming (`async_m2`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

os.environ.setdefault("MUJOCO_GL", "egl")

from async_rua.context_manager import ThreeSectionContextManager
from async_rua.contracts import (
    ActionCommand,
    CommandResult,
    InferenceClient,
    TaskEvalResult,
    TaskSpec,
    make_id,
    now_ns,
)
from async_rua.flush_guard import EpochFlushGuard
from async_rua.perception_daemon import PerceptionConfig, PerceptionDaemon, SegmenterBackend
from async_rua.primitives import render_primitives_doc
from async_rua.recorder import TimelineRecorder
from async_rua.scheduler import (
    AsyncScheduler,
    PreemptableVLLMClient,
    SchedulerConfig,
    SimulatedPreemptableLLMClient,
)
from async_rua.sim_wallclock import MuJoCoWallClockHAL, get_benchmark_tasks, get_task_by_id

RunMode = Literal["sync", "async_m1", "async_m2"]
LLMBackend = Literal["sim", "vllm"]


@dataclass(slots=True)
class RunnerConfig:
    """Unified configuration for AsyncRUARunner."""

    mode: RunMode = "async_m2"
    llm_backend: LLMBackend = "sim"
    vllm_url: str = "http://127.0.0.1:18080/v1"
    vllm_model: str = "fast-rua-qwen27b"
    vllm_api_key: str = "EMPTY"
    perception_backend: SegmenterBackend = "color_depth"
    sam3_url: str = "http://127.0.0.1:18300"
    perception_rate_hz: float = 20.0
    sync_detect_3d_ms: float = 180.0
    sim_prefill_hit_ms: float = 80.0
    sim_prefill_miss_ms: float = 220.0
    sim_decode_ms: float = 200.0
    sim_jitter_ms: float = 15.0
    lookahead_margin_ms: float = 40.0
    lookahead_speed_threshold_mps: float = 0.08
    heartbeat_interval_ms: float = 1000.0
    target_moved_flush_m: float = 0.02
    include_images_in_prompt: bool = True
    record_dir: Optional[str] = None
    max_steps: int = 80
    timeout_s: float = 35.0
    seed: int = 0


class AsyncRUARunner:
    """End-to-end runner wiring HAL, Perception, FlushGuard, Context, LLM, and Recorder."""

    def __init__(
        self,
        config: Optional[RunnerConfig] = None,
        *,
        hal: Optional[MuJoCoWallClockHAL] = None,
        inference_client: Optional[InferenceClient] = None,
    ) -> None:
        self.config = config or RunnerConfig()
        self._owns_hal = hal is None
        self.hal: MuJoCoWallClockHAL = hal or MuJoCoWallClockHAL()
        self._external_inference = inference_client
        self._hal_started = False

    def start(self) -> None:
        if not self._hal_started:
            self.hal.start()
            self._hal_started = True

    def stop(self) -> None:
        if self._hal_started and self._owns_hal:
            self.hal.stop()
            self._hal_started = False

    def __enter__(self) -> "AsyncRUARunner":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def _build_inference_client(self, *, force_cache_miss: bool = False) -> InferenceClient:
        if self._external_inference is not None:
            return self._external_inference
        if self.config.llm_backend == "vllm":
            return PreemptableVLLMClient(
                base_url=self.config.vllm_url,
                model=self.config.vllm_model,
                api_key=self.config.vllm_api_key,
            )
        return SimulatedPreemptableLLMClient(
            prefill_hit_ms=(
                self.config.sim_prefill_miss_ms
                if force_cache_miss
                else self.config.sim_prefill_hit_ms
            ),
            prefill_miss_ms=self.config.sim_prefill_miss_ms,
            decode_ms=self.config.sim_decode_ms,
            jitter_ms=self.config.sim_jitter_ms,
            seed=self.config.seed,
        )

    def _make_recorder(self, task_id: str, mode: RunMode) -> TimelineRecorder:
        out_path: Optional[Path] = None
        if self.config.record_dir:
            rec_dir = Path(self.config.record_dir)
            rec_dir.mkdir(parents=True, exist_ok=True)
            out_path = rec_dir / f"{task_id}_{mode}_{now_ns()}.jsonl"
        return TimelineRecorder(output_path=out_path)

    def run_task(
        self,
        task_spec: TaskSpec,
        *,
        mode: Optional[RunMode] = None,
    ) -> TaskEvalResult:
        """Synchronously invoke one task episode in the selected mode."""
        run_mode = mode or self.config.mode
        return asyncio.run(self.run_task_async(task_spec, mode=run_mode))

    async def run_task_async(
        self,
        task_spec: TaskSpec,
        *,
        mode: Optional[RunMode] = None,
    ) -> TaskEvalResult:
        """Run one episode in `sync`, `async_m1`, or `async_m2` mode."""
        run_mode = mode or self.config.mode
        self.start()

        if run_mode == "sync":
            return await self._run_sync_episode(task_spec)
        return await self._run_async_episode(task_spec, mode=run_mode)

    async def _run_sync_episode(self, task_spec: TaskSpec) -> TaskEvalResult:
        """Original synchronous Fast-RUA baseline:
        - Waits for each motion to reach complete rest (no blending, no lookahead).
        - Runs on-demand synchronous `detect_3d` round-trip (`measure_once`) while arm idles.
        - Calls LLM sequentially after perception finishes (no persistent 3D daemon, no prefix lock).
        """
        self.hal.reset(task_spec)
        expected_labels = [str(o["label"]) for o in task_spec.objects]
        recorder = self._make_recorder(task_spec.task_id, "sync")
        guard = EpochFlushGuard(hal=self.hal, recorder=recorder)
        perception = PerceptionDaemon(
            self.hal,
            config=PerceptionConfig(
                rate_hz=self.config.perception_rate_hz,
                segmenter_backend=self.config.perception_backend,
                sam3_url=self.config.sam3_url,
                seed=self.config.seed,
            ),
            expected_labels=expected_labels,
            recorder=recorder,
        )
        # Wait briefly for the first EGL frame after reset.
        await asyncio.sleep(0.08)

        ctx = ThreeSectionContextManager(include_images=self.config.include_images_in_prompt)
        primitives_doc = render_primitives_doc()
        ctx.reset(task_spec.instruction, primitives_doc)
        # In sync mode without 3-section prefix locking, appending fresh images each turn causes
        # periodic prefix cache invalidation; we model realistic sync prefill overhead cleanly.
        client = self._build_inference_client(force_cache_miss=True)

        t0 = time.monotonic()
        deadline = t0 + min(float(task_spec.timeout_s), float(self.config.timeout_s))
        idle_gaps_ms: list[float] = []
        total_commands = 0
        last_motion_end_ns: Optional[int] = None
        done_signaled = False
        steps = 0

        recorder.record(
            "scheduler",
            "episode_start",
            guard.epoch_id,
            {"task_id": task_spec.task_id, "mode": "sync"},
        )

        try:
            while steps < self.config.max_steps and time.monotonic() < deadline:
                goal_ok, _ = self.hal.check_goal()
                if goal_ok:
                    break

                steps += 1
                epoch_id = guard.epoch_id

                # 1. Synchronous on-demand detect_3d round-trip while arm sits stationary.
                recorder.record("perception", "sync_detect_3d_start", epoch_id, {})
                await asyncio.to_thread(
                    perception.measure_once,
                    simulated_roundtrip_ms=self.config.sync_detect_3d_ms,
                )
                snapshot = perception.get_snapshot(epoch_id=epoch_id)
                recorder.record(
                    "snapshot",
                    "captured",
                    epoch_id,
                    {"mode": "sync", "num_objects": len(snapshot.scene_objects)},
                )

                # 2. Synchronous sequential LLM turn while arm continues idling.
                messages = ctx.build_messages(snapshot, trigger_reason="motion_complete")
                req_id = make_id("sync_req")
                recorder.record("inference", "started", epoch_id, {"request_id": req_id})
                resp = await client.generate(
                    messages,
                    epoch_id=epoch_id,
                    request_id=req_id,
                    snapshot=snapshot,
                    task_instruction=task_spec.instruction,
                )
                recorder.record(
                    "inference",
                    "finished",
                    epoch_id,
                    {
                        "request_id": req_id,
                        "latency_ms": round(resp.latency_ms, 2),
                        "num_commands": len(resp.commands),
                    },
                )

                if not resp.commands:
                    await asyncio.sleep(0.05)
                    continue

                for cmd in resp.commands:
                    if cmd.name == "done":
                        done_signaled = True
                        break
                    if cmd.name in ("keep_going", "wait"):
                        await asyncio.sleep(0.05)
                        continue

                    # Sync mode disables motion blending (blend_radius_m = 0.0).
                    sync_cmd = ActionCommand(
                        cmd_id=cmd.cmd_id,
                        epoch_id=epoch_id,
                        tier=cmd.tier,
                        name=cmd.name,
                        args=dict(cmd.args),
                        blend_radius_m=0.0,
                        stop_on_force_n=cmd.stop_on_force_n,
                        rationale=cmd.rationale,
                    )

                    dispatch_ns = now_ns()
                    if last_motion_end_ns is not None:
                        idle_gaps_ms.append(round(max(0.0, (dispatch_ns - last_motion_end_ns) / 1e6), 2))

                    ctx.record_command_dispatched(sync_cmd)
                    recorder.record(
                        "execution",
                        "dispatched",
                        epoch_id,
                        {"cmd_id": sync_cmd.cmd_id, "name": sync_cmd.name, "tier": sync_cmd.tier},
                    )
                    res: CommandResult = await asyncio.to_thread(
                        self.hal.execute_sync,
                        sync_cmd,
                        min(10.0, max(0.5, deadline - time.monotonic())),
                    )
                    total_commands += 1
                    ctx.record_command_settled(res)
                    last_motion_end_ns = now_ns()
                    recorder.record("execution", "settled", epoch_id, res.to_dict())

                if done_signaled:
                    break
        finally:
            if hasattr(client, "close"):
                close_res = client.close()  # type: ignore[attr-defined]
                if asyncio.iscoroutine(close_res):
                    await close_res
            recorder.record(
                "scheduler",
                "episode_end",
                guard.epoch_id,
                {"mode": "sync", "steps": steps},
            )
            recorder.flush()
            rec_path = str(recorder.output_path) if recorder.output_path else None
            recorder.close()

        wall_time_s = round(time.monotonic() - t0, 4)
        goal_ok, goal_details = self.hal.check_goal()
        mean_gap = round(sum(idle_gaps_ms) / len(idle_gaps_ms), 2) if idle_gaps_ms else 0.0
        max_gap = round(max(idle_gaps_ms), 2) if idle_gaps_ms else 0.0
        return TaskEvalResult(
            task_id=task_spec.task_id,
            mode="sync",
            success=bool(goal_ok),
            wall_time_s=wall_time_s,
            mean_idle_gap_ms=mean_gap,
            max_idle_gap_ms=max_gap,
            idle_gaps_ms=idle_gaps_ms,
            total_commands=total_commands,
            blended_commands=0,
            flush_count=0,
            aborted_inferences=0,
            prefix_cache_hit_rate=0.0,
            record_path=rec_path,
            details={"steps": steps, "done_signaled": done_signaled, "goal_details": goal_details},
        )

    async def _run_async_episode(
        self,
        task_spec: TaskSpec,
        *,
        mode: Literal["async_m1", "async_m2"],
    ) -> TaskEvalResult:
        """Run Async-RUA M1 (persistent 3D daemon + KV prefix cache + flush guard)
        or M2 (full lookahead streaming + motion blending + preemptable abort).
        """
        self.hal.reset(task_spec)
        expected_labels = [str(o["label"]) for o in task_spec.objects]
        recorder = self._make_recorder(task_spec.task_id, mode)
        guard = EpochFlushGuard(hal=self.hal, recorder=recorder)
        perception = PerceptionDaemon(
            self.hal,
            config=PerceptionConfig(
                rate_hz=self.config.perception_rate_hz,
                segmenter_backend=self.config.perception_backend,
                sam3_url=self.config.sam3_url,
                target_moved_threshold_m=self.config.target_moved_flush_m,
                seed=self.config.seed,
            ),
            expected_labels=expected_labels,
            recorder=recorder,
        )
        ctx = ThreeSectionContextManager(include_images=self.config.include_images_in_prompt)
        client = self._build_inference_client(force_cache_miss=False)

        sched_mode = "m2_lookahead" if mode == "async_m2" else "m1_sequential"
        sched_cfg = SchedulerConfig(
            mode=sched_mode,
            primitives_doc=render_primitives_doc(),
            lookahead_margin_ms=self.config.lookahead_margin_ms,
            heartbeat_interval_ms=self.config.heartbeat_interval_ms,
            max_steps=self.config.max_steps,
            timeout_s=self.config.timeout_s,
            target_moved_flush_m=self.config.target_moved_flush_m,
            auto_register_flush=True,
            auto_register_perception=(mode == "async_m2"),
        )
        scheduler = AsyncScheduler(
            hal=self.hal,
            perception=perception,
            flush_guard=guard,
            context_manager=ctx,
            inference_client=client,
            recorder=recorder,
            config=sched_cfg,
        )

        perception.start()
        guard.start_watchdog(poll_hz=100.0)
        try:
            # Allow persistent 3D daemon to acquire its initial scene table before step 0.
            await asyncio.sleep(0.18)
            result = await scheduler.run_episode(task_spec)
        finally:
            guard.stop_watchdog()
            perception.stop()
            if hasattr(client, "close"):
                close_res = client.close()  # type: ignore[attr-defined]
                if asyncio.iscoroutine(close_res):
                    await close_res
            recorder.flush()
            rec_path = str(recorder.output_path) if recorder.output_path else None
            recorder.close()

        result.record_path = rec_path
        return result

    def run_suite(
        self,
        tasks: Optional[Sequence[TaskSpec]] = None,
        *,
        mode: Optional[RunMode] = None,
    ) -> list[TaskEvalResult]:
        task_list = list(tasks) if tasks is not None else get_benchmark_tasks(seed=self.config.seed)
        results: list[TaskEvalResult] = []
        for task in task_list:
            results.append(self.run_task(task, mode=mode))
        return results


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Async-RUA v1.0 Runner (sync / async_m1 / async_m2)")
    p.add_argument("--mode", choices=("sync", "async_m1", "async_m2"), default="async_m2")
    p.add_argument("--task", default="all", help="Task ID or 'all' for the 5-task suite")
    p.add_argument("--llm-backend", choices=("sim", "vllm"), default="sim")
    p.add_argument("--vllm-url", default="http://127.0.0.1:18080/v1")
    p.add_argument("--vllm-model", default="fast-rua-qwen27b")
    p.add_argument("--perception-backend", choices=("color_depth", "sam3"), default="color_depth")
    p.add_argument("--sam3-url", default="http://127.0.0.1:18300")
    p.add_argument("--record-dir", default=None)
    p.add_argument("--seed", type=int, default=0)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    cfg = RunnerConfig(
        mode=args.mode,
        llm_backend=args.llm_backend,
        vllm_url=args.vllm_url,
        vllm_model=args.vllm_model,
        perception_backend=args.perception_backend,
        sam3_url=args.sam3_url,
        record_dir=args.record_dir,
        seed=args.seed,
    )
    tasks = (
        get_benchmark_tasks(seed=args.seed)
        if args.task == "all"
        else [get_task_by_id(args.task, seed=args.seed)]
    )
    with AsyncRUARunner(cfg) as runner:
        results = runner.run_suite(tasks)
    print(json.dumps([r.to_dict() for r in results], indent=2))
    return 0 if all(r.success for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
