"""Main orchestrator for Async-RUA v1.3 supporting one-click switching between
original synchronous Fast-RUA (`sync`), fair apples-to-apples synchronous ablation
(`sync_fair`), Milestone 1 (`async_m1`), and full Skydive asynchronous streaming (`async_m2`),
with dual-mode vLLM protocols (`fast_rua_python` / `native_tools` / `native_json`),
authentic persistent `rua_harness.kernel.host.Kernel` sandbox execution by default for
Mode A (`--mode-a-runtime kernel_sandbox` vs backward-compatible `legacy_ast`),
KV-cache-compliant layouts (`system_user` / `multi_turn_tool`), zero-GT natural-language
perception queries, unified LIBERO workspace bounds (`EpochFlushGuard.for_libero()`),
and selectable `mujoco` / `libero` HAL backends (`--libero-clock-mode`).
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

os.environ.setdefault("MUJOCO_GL", "egl")

from async_rua.context_manager import ThreeSectionContextManager
from async_rua.context_manager.kv_prompt import MessageLayout
from async_rua.contracts import (
    ActionCommand,
    CommandResult,
    InferenceClient,
    RobotHAL,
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
    AsyncRobotDispatch,
    AsyncScheduler,
    FastRUASandboxRunner,
    FastRUASessionConfig,
    PreemptableVLLMClient,
    ProtocolMode,
    SchedulerConfig,
    SimulatedPreemptableLLMClient,
)
from async_rua.sim_wallclock import (
    LiberoRuaHarnessAdapter,
    MuJoCoWallClockHAL,
    get_benchmark_tasks,
    get_task_by_id,
)
from async_rua.sim_wallclock.libero_adapter import LIBERO_WORKSPACE_BOUNDS

RunMode = Literal["sync", "sync_fair", "async_m1", "async_m2"]
LLMBackend = Literal["sim", "vllm"]
HALBackend = Literal["mujoco", "libero"]
ModeARuntime = Literal["kernel_sandbox", "legacy_ast"]
LiberoClockMode = Literal["eval_pause_idle", "wallclock_realtime"]

DEFAULT_TIMEOUT_S: float = 35.0


@dataclass(slots=True)
class RunnerConfig:
    """Unified configuration for AsyncRUARunner."""

    mode: RunMode = "async_m2"
    llm_backend: LLMBackend = "sim"
    llm_protocol_mode: ProtocolMode = "fast_rua_python"
    mode_a_runtime: ModeARuntime = "kernel_sandbox"
    message_layout: MessageLayout = "system_user"
    hal_backend: HALBackend = "mujoco"
    libero_suite: str = "libero_spatial"
    libero_task_id: int = 0
    libero_clock_mode: LiberoClockMode = "eval_pause_idle"
    vllm_url: str = "http://127.0.0.1:18080/v1"
    vllm_model: str = "fast-rua-qwen27b"
    vllm_api_key: str = "EMPTY"
    vllm_max_tokens: int = 4096
    system_prompt_path: Optional[str] = None
    vllm_budget_s: float = 180.0
    perception_backend: SegmenterBackend = "color_depth"
    sam3_url: str = "http://127.0.0.1:18300"
    perception_rate_hz: float = 20.0
    sync_detect_3d_ms: float = 180.0
    sim_prefill_hit_ms: float = 80.0
    sim_prefill_miss_ms: float = 220.0
    sim_decode_ms: float = 200.0
    sim_jitter_ms: float = 15.0
    lookahead_margin_ms: float = 80.0
    lookahead_speed_threshold_mps: float = 0.08
    enable_lookahead: Optional[bool] = None
    heartbeat_interval_ms: float = 1000.0
    target_moved_flush_m: float = 0.02
    include_images_in_prompt: bool = True
    som_mode: str = "off"
    prompt_profile: str = "v26"
    seed_distractor_prompts: bool = False
    record_dir: Optional[str] = None
    max_steps: int = 80
    timeout_s: float = DEFAULT_TIMEOUT_S
    seed: int = 0
    engine_version: Literal["v1", "v3"] = "v1"
    mode_a_dispatch_cls: type[AsyncRobotDispatch] | None = None
    mode_a_seed_timeout_s: float | None = None
    mode_a_compact_on_overflow: bool = False
    mode_a_history_token_limit: int | None = None
    libero_sim_force_time: bool = False
    libero_move_bounds: bool = False
    vllm_scrape_metrics: Optional[bool] = None


class AsyncRUARunner:
    """End-to-end runner wiring HAL, Perception, FlushGuard, Context, LLM, and Recorder."""

    def __init__(
        self,
        config: Optional[RunnerConfig] = None,
        *,
        hal: Optional[RobotHAL] = None,
        inference_client: Optional[InferenceClient] = None,
    ) -> None:
        self.config = config or RunnerConfig()
        self._owns_hal = hal is None
        if hal is not None:
            self.hal: RobotHAL = hal
        elif self.config.hal_backend == "libero":
            self.hal = LiberoRuaHarnessAdapter.from_libero_task(
                self.config.libero_suite,
                self.config.libero_task_id,
                seed=self.config.seed,
                clock_mode=self.config.libero_clock_mode,
                use_libero_move_bounds=self.config.libero_move_bounds,
                lazy_jpeg=self.config.engine_version == "v3",
            )
        else:
            self.hal = MuJoCoWallClockHAL()
        self._external_inference = inference_client
        self._hal_started = False
        self._last_flush_guard: Optional[EpochFlushGuard] = None
        self._last_sandbox_runner: Optional[FastRUASandboxRunner] = None

    def start(self) -> None:
        if not self._hal_started:
            self.hal.start()
            self._hal_started = True

    def stop(self) -> None:
        if self._owns_hal:
            close_fn = getattr(self.hal, "close", None)
            if callable(close_fn):
                close_fn()
                self._hal_started = False
            elif self._hal_started:
                self.hal.stop()
                self._hal_started = False

    def __enter__(self) -> "AsyncRUARunner":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def _reset_hal(self, task_spec: TaskSpec, *, use_standard_trapezoid: bool = True) -> None:
        """Reset HAL cleanly, forwarding `use_standard_trapezoid` only when supported."""
        reset_fn = self.hal.reset
        supports_trapezoid = False
        try:
            sig = inspect.signature(reset_fn)
            supports_trapezoid = "use_standard_trapezoid" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            supports_trapezoid = False

        if supports_trapezoid:
            reset_fn(task_spec, use_standard_trapezoid=use_standard_trapezoid)  # type: ignore[call-arg]
        else:
            reset_fn(task_spec)

    def _execute_cmd_sync(self, cmd: ActionCommand, timeout_s: float) -> CommandResult:
        """Execute a single command synchronously on any RobotHAL implementation."""
        exec_sync = getattr(self.hal, "execute_sync", None)
        if callable(exec_sync):
            return exec_sync(cmd, timeout_s)
        res = self.hal.send_motion(cmd)
        if res.status in ("accepted", "blended"):
            return self.hal.wait_for_cmd(cmd.cmd_id, timeout_s=timeout_s)
        return res

    def _is_libero_hal(self) -> bool:
        """Return True when configured for LIBERO or attached to a LiberoRuaHarnessAdapter."""
        return self.config.hal_backend == "libero" or isinstance(self.hal, LiberoRuaHarnessAdapter)

    def _perception_config(self, **kwargs: Any) -> PerceptionConfig:
        if self.config.hal_backend == "libero":
            try:
                param = inspect.signature(PerceptionConfig).parameters.get("workspace_bounds")
            except (TypeError, ValueError):
                param = None
            if param is not None and param.kind != inspect.Parameter.POSITIONAL_ONLY:
                # Keep the LIBERO floor and allow detections just outside the arm envelope.
                kwargs["workspace_bounds"] = {
                    axis: (lo if axis == "z" else round(lo - 0.05, 6), round(hi + 0.05, 6))
                    for axis, (lo, hi) in LIBERO_WORKSPACE_BOUNDS.items()
                }
        if self.config.seed_distractor_prompts:
            kwargs["seed_distractor_prompts"] = True
        return PerceptionConfig(**kwargs)

    def _build_flush_guard(
        self, recorder: Optional[TimelineRecorder] = None
    ) -> EpochFlushGuard:
        """Build an EpochFlushGuard matching the active HAL workspace bounds."""
        if self._is_libero_hal():
            guard = EpochFlushGuard.for_libero(
                hal=self.hal,
                recorder=recorder,
                retract_distance_m=0.025,
                l2_sustain_ms=100.0,
                l3_sustain_ms=150.0,
                use_sim_force_time=self.config.libero_sim_force_time,
            )
        else:
            guard = EpochFlushGuard(hal=self.hal, recorder=recorder)
        self._last_flush_guard = guard
        return guard

    def _should_use_mode_a_sandbox(self, client: InferenceClient) -> bool:
        """Return True when Mode A should run via the real persistent Kernel sandbox."""
        return (
            self.config.llm_backend == "vllm"
            and self.config.llm_protocol_mode == "fast_rua_python"
            and self.config.mode_a_runtime == "kernel_sandbox"
            and (
                isinstance(client, PreemptableVLLMClient)
                or callable(getattr(client, "generate_raw", None))
            )
        )

    def _resolve_sandbox_budget_s(self, task_spec: TaskSpec) -> float:
        """Resolve wall-clock budget for FastRUASandboxRunner.

        Honors explicit `config.timeout_s` overrides (`min(task_spec.timeout_s, config.timeout_s)`
        when `config.timeout_s` is changed from the default 35.0 s), and otherwise uses
        `config.vllm_budget_s` (default 180.0 s) while respecting explicit short task timeouts.
        """
        cfg_timeout = float(self.config.timeout_s)
        task_timeout = float(task_spec.timeout_s) if task_spec.timeout_s else 0.0
        if cfg_timeout != DEFAULT_TIMEOUT_S:
            return min(task_timeout, cfg_timeout) if task_timeout > 0.0 else cfg_timeout
        vllm_budget = float(self.config.vllm_budget_s)
        if 0.0 < task_timeout < 25.0:
            return task_timeout
        return max(task_timeout, vllm_budget)

    def _resolve_step_limit(self) -> int:
        """Extract LIBERO horizon if available on the attached HAL, else default 300."""
        sim = getattr(self.hal, "_sim", None)
        if sim is not None:
            facts = getattr(sim, "facts", None)
            raw_horizon = facts.get("horizon") if isinstance(facts, dict) else None
            if raw_horizon is None:
                raw_horizon = getattr(sim, "horizon", None)
            if isinstance(raw_horizon, (int, float)) and raw_horizon > 0:
                return int(raw_horizon)
        return 300

    def _default_libero_task_spec(self) -> TaskSpec:
        """Build a TaskSpec for the configured LIBERO task from simulator facts when available."""
        sim = getattr(self.hal, "_sim", None)
        facts = getattr(sim, "facts", None)
        facts_dict = facts if isinstance(facts, dict) else {}
        task_id = str(
            facts_dict.get("task") or f"{self.config.libero_suite}_t{self.config.libero_task_id}"
        )
        instruction = str(
            facts_dict.get("instruction")
            or f"Complete LIBERO task {self.config.libero_suite} #{self.config.libero_task_id}."
        )
        default_timeout_s = (
            float(self.config.vllm_budget_s)
            if self.config.llm_backend == "vllm"
            and float(self.config.timeout_s) == DEFAULT_TIMEOUT_S
            else float(self.config.timeout_s)
        )
        return TaskSpec(
            task_id=task_id,
            instruction=instruction,
            objects=[],
            goal={"type": "libero_env"},
            timeout_s=default_timeout_s,
            seed=int(self.config.seed),
        )

    def _build_inference_client(
        self, *, force_cache_miss: bool = False
    ) -> tuple[InferenceClient, bool]:
        """Return `(client, owns_client)` so caller-injected clients are never closed mid-suite."""
        if self._external_inference is not None:
            return self._external_inference, False
        if self.config.llm_backend == "vllm":
            scrape_metrics = self.config.vllm_scrape_metrics
            if scrape_metrics is None:
                scrape_metrics = self.config.engine_version != "v3"
            return (
                PreemptableVLLMClient(
                    base_url=self.config.vllm_url,
                    model=self.config.vllm_model,
                    api_key=self.config.vllm_api_key,
                    max_tokens=self.config.vllm_max_tokens,
                    scrape_metrics_prefix_cache=scrape_metrics,
                    protocol_mode=("action_line_v3" if self.config.engine_version == "v3"
                                   else self.config.llm_protocol_mode),
                ),
                True,
            )
        return (
            SimulatedPreemptableLLMClient(
                prefill_hit_ms=(
                    self.config.sim_prefill_miss_ms
                    if force_cache_miss
                    else self.config.sim_prefill_hit_ms
                ),
                prefill_miss_ms=self.config.sim_prefill_miss_ms,
                decode_ms=self.config.sim_decode_ms,
                jitter_ms=self.config.sim_jitter_ms,
                seed=self.config.seed,
            ),
            True,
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
        """Run one episode in `sync`, `sync_fair`, `async_m1`, or `async_m2` mode."""
        run_mode = mode or self.config.mode
        self.start()

        if self.config.engine_version == "v3":
            result = await self._run_v3_episode(task_spec, run_mode)
        elif run_mode in ("sync", "sync_fair"):
            result = await self._run_sync_episode(task_spec, fair=(run_mode == "sync_fair"))
        else:
            result = await self._run_async_episode(task_spec, mode=run_mode)
        if self._is_libero_hal():
            result.details.update(libero_clock_mode=getattr(self.hal, "clock_mode", self.config.libero_clock_mode),
                                  suite=self.config.libero_suite, seed=task_spec.seed)
        return result

    async def _run_v3_episode(self, task: TaskSpec, mode: RunMode) -> TaskEvalResult:
        from async_rua.flush_guard.epoch_guard_v3 import EpochFlushGuardV3
        from async_rua.perception_daemon.gpu_lease import GpuLease
        from async_rua.scheduler.episode_v3 import StreamingEpisode

        self._reset_hal(task)
        cfg = self.config
        recorder = self._make_recorder(task.task_id, mode)
        make_guard = EpochFlushGuardV3.for_libero if self._is_libero_hal() else EpochFlushGuardV3
        guard_kwargs: dict[str, Any] = {}
        hal_guard_overrides = getattr(self.hal, "guard_overrides", None)
        if isinstance(hal_guard_overrides, dict):
            guard_kwargs.update(hal_guard_overrides)
        else:
            hal_ws = getattr(self.hal, "workspace_bounds", None)
            if hal_ws is not None:
                guard_kwargs["workspace_bounds"] = hal_ws
        guard = make_guard(self.hal, recorder, **guard_kwargs)
        self._last_flush_guard = guard
        self._last_sandbox_runner = None
        lease = GpuLease()
        perception = PerceptionDaemon(
            self.hal, gpu_lease=lease, task_instruction=task.instruction,
            config=self._perception_config(
                rate_hz=cfg.perception_rate_hz,
                segmenter_backend=cfg.perception_backend,
                sam3_url=cfg.sam3_url,
                sam3_prompt_fallback=cfg.perception_backend == "sam3",
                stale_timeout_ms=6000 if cfg.perception_backend == "sam3" else 2000,
                seed=cfg.seed,
                lazy_jpeg=True,
            ),
            recorder=recorder, epoch_provider=lambda: guard.epoch_id,
        )
        client, owned = self._build_inference_client()
        if isinstance(client, PreemptableVLLMClient):
            previous_lease = client.gpu_lease
            client.gpu_lease = lease
        try:
            episode = StreamingEpisode(self.hal, guard, perception, client, recorder, task, cfg)
            return await episode.run(mode)
        finally:
            perception.close()
            if isinstance(client, PreemptableVLLMClient):
                client.gpu_lease = previous_lease
                if owned:
                    await client.aclose()
            recorder.close()

    async def _run_sync_episode(
        self, task_spec: TaskSpec, *, fair: bool = False
    ) -> TaskEvalResult:
        """Synchronous Fast-RUA baseline.

        - `sync` (`fair=False`): naive baseline with per-turn on-demand `detect_3d` round-trip
          (`sync_detect_3d_ms`), no KV prefix locking (`force_cache_miss=True`), rest-to-rest
          motions without blending.
        - `sync_fair` (`fair=True`): apples-to-apples ablation with identical KV Prefix Cache
          reuse (`force_cache_miss=False`), crisp standard symmetric trapezoid deceleration
          (`use_standard_trapezoid=True`, zero artificial 620 ms landing tail), and realistic
          per-phase `detect_3d` (only on initial measurement and post-release verification,
          0 ms round-trip sleep on intermediate moves).
        """
        mode_name: Literal["sync", "sync_fair"] = "sync_fair" if fair else "sync"
        self._reset_hal(task_spec, use_standard_trapezoid=True)
        recorder = self._make_recorder(task_spec.task_id, mode_name)
        guard = self._build_flush_guard(recorder)
        perception = PerceptionDaemon(
            self.hal,
            config=self._perception_config(
                rate_hz=self.config.perception_rate_hz,
                segmenter_backend=self.config.perception_backend,
                sam3_url=self.config.sam3_url,
                seed=self.config.seed,
            ),
            task_instruction=task_spec.instruction,
            recorder=recorder,
            epoch_provider=lambda: guard.epoch_id,
        )
        # Wait briefly for the first EGL frame after reset.
        await asyncio.sleep(0.08)

        ctx = ThreeSectionContextManager(
            include_images=self.config.include_images_in_prompt,
            message_layout=self.config.message_layout,
        )
        primitives_doc = render_primitives_doc()
        ctx.reset(task_spec.instruction, primitives_doc)
        client, owns_client = self._build_inference_client(force_cache_miss=(not fair))

        t0 = time.monotonic()
        deadline = t0 + min(float(task_spec.timeout_s), float(self.config.timeout_s))
        idle_gaps_ms: list[float] = []
        prefix_hit_rates: list[float] = []
        total_commands = 0
        last_motion_end_ns: Optional[int] = None
        done_signaled = False
        steps = 0
        need_detect_3d = True

        recorder.record(
            "scheduler",
            "episode_start",
            guard.epoch_id,
            {"task_id": task_spec.task_id, "mode": mode_name},
        )

        try:
            while steps < self.config.max_steps and time.monotonic() < deadline:
                goal_ok, _ = self.hal.check_goal()
                if goal_ok:
                    break

                steps += 1
                epoch_id = guard.epoch_id

                # 1. On-demand synchronous detect_3d:
                #    - `sync`: every turn pays `sync_detect_3d_ms`
                #    - `sync_fair`: only initial & post-release turns pay `sync_detect_3d_ms`;
                #      intermediate moves refresh RGB-D state with 0 ms extra round-trip sleep.
                rt_ms = self.config.sync_detect_3d_ms if (not fair or need_detect_3d) else 0.0
                recorder.record(
                    "perception",
                    "sync_detect_3d_start",
                    epoch_id,
                    {"simulated_roundtrip_ms": rt_ms},
                )
                await asyncio.to_thread(
                    perception.measure_once,
                    simulated_roundtrip_ms=rt_ms,
                )
                need_detect_3d = False
                snapshot = perception.get_snapshot(epoch_id=epoch_id)
                recorder.record(
                    "snapshot",
                    "captured",
                    epoch_id,
                    {"mode": mode_name, "num_objects": len(snapshot.scene_objects)},
                )

                # 2. Synchronous sequential LLM turn while arm sits stationary.
                messages = ctx.build_messages(snapshot, trigger_reason="motion_complete")
                if fair:
                    hit_rate = ctx.estimate_prefix_cache_hit_rate(messages)
                    if steps > 1:
                        prefix_hit_rates.append(hit_rate)
                req_id = make_id(f"{mode_name}_req")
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
                        "ttft_ms": round(resp.ttft_ms, 2),
                        "cached_tokens": resp.cached_tokens,
                        "prompt_tokens": resp.prompt_tokens,
                        "num_commands": len(resp.commands),
                    },
                )
                if (
                    not resp.aborted
                    and resp.prompt_tokens > 0
                    and isinstance(client, PreemptableVLLMClient)
                ):
                    ctx.record_vllm_usage(resp.prompt_tokens, resp.cached_tokens)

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

                    # Sync modes disable motion blending (blend_radius_m = 0.0).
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
                        idle_gaps_ms.append(
                            round(max(0.0, (dispatch_ns - last_motion_end_ns) / 1e6), 2)
                        )

                    ctx.record_command_dispatched(sync_cmd)
                    recorder.record(
                        "execution",
                        "dispatched",
                        epoch_id,
                        {"cmd_id": sync_cmd.cmd_id, "name": sync_cmd.name, "tier": sync_cmd.tier},
                    )
                    res: CommandResult = await asyncio.to_thread(
                        self._execute_cmd_sync,
                        sync_cmd,
                        min(10.0, max(0.5, deadline - time.monotonic())),
                    )
                    total_commands += 1
                    ctx.record_command_settled(res)
                    last_motion_end_ns = res.monotonic_ns if res.monotonic_ns > 0 else now_ns()
                    recorder.record("execution", "settled", epoch_id, res.to_dict())
                    if sync_cmd.name in ("release", "place_on"):
                        need_detect_3d = True

                if done_signaled:
                    break
        finally:
            perception.close()
            if owns_client and hasattr(client, "close"):
                close_res = client.close()  # type: ignore[attr-defined]
                if asyncio.iscoroutine(close_res):
                    await close_res
            recorder.record(
                "scheduler",
                "episode_end",
                guard.epoch_id,
                {"mode": mode_name, "steps": steps},
            )
            recorder.flush()
            rec_path = str(recorder.output_path) if recorder.output_path else None
            recorder.close()

        wall_time_s = round(time.monotonic() - t0, 4)
        goal_ok, goal_details = self.hal.check_goal()
        mean_gap = round(sum(idle_gaps_ms) / len(idle_gaps_ms), 2) if idle_gaps_ms else 0.0
        max_gap = round(max(idle_gaps_ms), 2) if idle_gaps_ms else 0.0
        real_hit = ctx.get_real_prefix_cache_hit_rate()
        mean_hit = (
            real_hit
            if real_hit is not None
            else (
                round(sum(prefix_hit_rates) / len(prefix_hit_rates), 4)
                if prefix_hit_rates
                else 0.0
            )
        )
        return TaskEvalResult(
            task_id=task_spec.task_id,
            mode=mode_name,
            success=bool(goal_ok),
            wall_time_s=wall_time_s,
            mean_idle_gap_ms=mean_gap,
            max_idle_gap_ms=max_gap,
            idle_gaps_ms=idle_gaps_ms,
            total_commands=total_commands,
            blended_commands=0,
            flush_count=0,
            aborted_inferences=0,
            prefix_cache_hit_rate=mean_hit,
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
        # All modes (sync, sync_fair, async_m1, async_m2) share identical crisp standard
        # trapezoid physics so A/B comparisons have zero trajectory-profile asymmetry.
        self._reset_hal(task_spec, use_standard_trapezoid=True)
        recorder = self._make_recorder(task_spec.task_id, mode)
        guard = self._build_flush_guard(recorder)
        perception = PerceptionDaemon(
            self.hal,
            config=self._perception_config(
                rate_hz=self.config.perception_rate_hz,
                segmenter_backend=self.config.perception_backend,
                sam3_url=self.config.sam3_url,
                target_moved_threshold_m=self.config.target_moved_flush_m,
                seed=self.config.seed,
            ),
            task_instruction=task_spec.instruction,
            recorder=recorder,
            epoch_provider=lambda: guard.epoch_id,
        )
        client, owns_client = self._build_inference_client(force_cache_miss=False)

        if self._should_use_mode_a_sandbox(client):
            budget_s = self._resolve_sandbox_budget_s(task_spec)
            sandbox_task_spec = replace(task_spec, timeout_s=budget_s)
            sandbox_cfg = FastRUASessionConfig(
                dispatch_cls=self.config.mode_a_dispatch_cls,
                compact_on_context_overflow=self.config.mode_a_compact_on_overflow,
                history_token_limit=self.config.mode_a_history_token_limit,
                mode=mode,
                max_turns=max(1, int(self.config.max_steps)),
                timeout_s=budget_s,
                include_initial_images=self.config.include_images_in_prompt,
                system_prompt_path=self.config.system_prompt_path,
                step_limit=self._resolve_step_limit(),
                enable_lookahead=self.config.enable_lookahead,
            )
            sandbox_runner = FastRUASandboxRunner(
                hal=self.hal,
                perception=perception,
                flush_guard=guard,
                vllm_client=client,  # type: ignore[arg-type]
                recorder=recorder,
                config=sandbox_cfg,
            )
            self._last_sandbox_runner = sandbox_runner

            perception.start()
            guard.start_watchdog(poll_hz=100.0)
            try:
                # Offline collection can wait for SAM3 before recording the task
                # card. Keep the existing timing for normal Mode A rollouts.
                if self.config.mode_a_seed_timeout_s is None:
                    await asyncio.sleep(0.18)
                else:
                    await perception.wait_until_seeded(self.config.mode_a_seed_timeout_s)
                result = await sandbox_runner.run_episode(sandbox_task_spec)
            finally:
                guard.stop_watchdog()
                perception.close()
                if owns_client and hasattr(client, "close"):
                    close_res = client.close()  # type: ignore[attr-defined]
                    if asyncio.iscoroutine(close_res):
                        await close_res
                recorder.flush()
                rec_path = str(recorder.output_path) if recorder.output_path else None
                recorder.close()

            result.record_path = rec_path
            return result

        self._last_sandbox_runner = None
        ctx = ThreeSectionContextManager(
            include_images=self.config.include_images_in_prompt,
            message_layout=self.config.message_layout,
        )

        sched_mode = "m2_lookahead" if mode == "async_m2" else "m1_sequential"
        sched_cfg = SchedulerConfig(
            mode=sched_mode,
            primitives_doc=render_primitives_doc(),
            lookahead_margin_ms=self.config.lookahead_margin_ms,
            lookahead_speed_threshold_mps=self.config.lookahead_speed_threshold_mps,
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
        guard.start_watchdog(poll_hz=100.0, active_cmd_provider=scheduler.get_active_cmd)
        try:
            # Allow persistent 3D daemon to acquire its initial scene table before step 0.
            await asyncio.sleep(0.18)
            result = await scheduler.run_episode(task_spec)
        finally:
            guard.stop_watchdog()
            perception.close()
            if owns_client and hasattr(client, "close"):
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
        if tasks is not None:
            task_list = list(tasks)
        elif self.config.hal_backend == "libero":
            task_list = [self._default_libero_task_spec()]
        else:
            task_list = get_benchmark_tasks(seed=self.config.seed)
        results: list[TaskEvalResult] = []
        for task in task_list:
            results.append(self.run_task(task, mode=mode))
        return results


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Async-RUA v1.3 Runner (sync / sync_fair / async_m1 / async_m2)"
    )
    p.add_argument(
        "--mode",
        choices=("sync", "sync_fair", "async_m1", "async_m2"),
        default="async_m2",
    )
    p.add_argument("--engine-version", choices=("v1", "v3"), default="v1")
    p.add_argument("--task", default="all", help="Task ID or 'all' for the 5-task suite")
    p.add_argument("--llm-backend", choices=("sim", "vllm"), default="sim")
    p.add_argument(
        "--llm-protocol-mode",
        choices=("native_json", "fast_rua_python", "native_tools"),
        default="fast_rua_python",
        help="vLLM tool-calling protocol (Mode A fast_rua_python, Mode B native_tools, or native_json)",
    )
    p.add_argument(
        "--mode-a-runtime",
        choices=("kernel_sandbox", "legacy_ast"),
        default="kernel_sandbox",
        help="Mode A fast_rua_python execution runtime (default: real persistent Kernel sandbox)",
    )
    p.add_argument(
        "--message-layout",
        choices=("system_user", "multi_turn_tool"),
        default="system_user",
        help="KV-cache-compliant chat message layout (used by legacy_ast / native_tools / sync)",
    )
    p.add_argument(
        "--hal-backend",
        choices=("mujoco", "libero"),
        default="mujoco",
        help="Robot HAL backend (250 Hz MuJoCoWallClockHAL or 20 Hz LiberoRuaHarnessAdapter)",
    )
    p.add_argument("--libero-suite", default="libero_spatial", help="LIBERO benchmark suite name")
    p.add_argument("--libero-task-id", type=int, default=0, help="LIBERO task index within suite")
    p.add_argument(
        "--libero-clock-mode",
        choices=("eval_pause_idle", "wallclock_realtime"),
        default="eval_pause_idle",
        help="LIBERO HAL clock mode (eval_pause_idle avoids burning step budget during LLM thinking)",
    )
    p.add_argument("--vllm-url", default="http://127.0.0.1:18080/v1")
    p.add_argument("--vllm-model", default="fast-rua-qwen27b")
    p.add_argument("--vllm-max-tokens", type=int, default=4096, help="Max completion tokens per vLLM turn")
    p.add_argument(
        "--vllm-budget-s",
        type=float,
        default=180.0,
        help="Default wall-clock episode budget (seconds) for vLLM Mode A sandbox runs",
    )
    p.add_argument(
        "--system-prompt-path",
        default=None,
        help="Optional override path to Fast-RUA system.md for Mode A kernel_sandbox runtime",
    )
    p.add_argument("--perception-backend", choices=("color_depth", "sam3"), default="color_depth")
    p.add_argument("--sam3-url", default="http://127.0.0.1:18300")
    p.add_argument("--record-dir", default=None)
    p.add_argument("--som-mode", choices=("off", "id_pill"), default="off")
    p.add_argument("--prompt-profile", choices=("v26", "v27"), default="v26")
    p.add_argument("--seed-distractor-prompts", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    cfg = RunnerConfig(
        mode=args.mode,
        engine_version=args.engine_version,
        llm_backend=args.llm_backend,
        llm_protocol_mode=args.llm_protocol_mode,
        mode_a_runtime=args.mode_a_runtime,
        message_layout=args.message_layout,
        hal_backend=args.hal_backend,
        libero_suite=args.libero_suite,
        libero_task_id=args.libero_task_id,
        libero_clock_mode=args.libero_clock_mode,
        vllm_url=args.vllm_url,
        vllm_model=args.vllm_model,
        vllm_max_tokens=args.vllm_max_tokens,
        vllm_budget_s=args.vllm_budget_s,
        system_prompt_path=args.system_prompt_path,
        perception_backend=args.perception_backend,
        sam3_url=args.sam3_url,
        record_dir=args.record_dir,
        som_mode=args.som_mode,
        prompt_profile=args.prompt_profile,
        seed_distractor_prompts=args.seed_distractor_prompts,
        seed=args.seed,
    )
    with AsyncRUARunner(cfg) as runner:
        if args.hal_backend == "libero":
            tasks = [runner._default_libero_task_spec()]
        elif args.task == "all":
            tasks = get_benchmark_tasks(seed=args.seed)
        else:
            tasks = [get_task_by_id(args.task, seed=args.seed)]
        results = runner.run_suite(tasks)
    print(json.dumps([r.to_dict() for r in results], indent=2))
    return 0 if all(r.success for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
