"""Async-RUA Hybrid Event-Driven Scheduler (Milestone 1 baseline + Milestone 2 Skydive + v1.1 hardening).

Milestone 1 (`mode="m1_sequential"`):
- Full end-to-end async episode loop over frozen Protocols (`RobotHAL`,
  `PerceptionSource`, `FlushController`, `ContextManager`, `InferenceClient`,
  `EventRecorder`).
- Waits asynchronously for each dispatched motion primitive to settle before
  triggering the next inference turn, while monitoring safety, estop, drop
  detection, and flush events.

Milestone 2 / v1.1 (`mode="m2_lookahead"`):
- Full Skydive concurrent motion + lookahead streaming loop (~10 ms event tick,
  immediately woken by flush events or inference completions):
  1. Adaptive lookahead trigger (`remaining_time_ms <= EMA(T_infer) + margin`)
     overlapping LLM inference with the deceleration tail of Tier 1 motions
     and the completion tail of Tier 2 barriers.
  2. Zero-stop Tier 1 velocity blending (`status == "blended"` -> 0.0 ms idle
     gap) with deferred corner-blend settlement (`queued_for_corner_blend`)
     so `prev_active` is settled ONLY once HAL actually switches trajectories.
  3. Official `BarrierGate` integration (with fallback for mock guards) for
     staged Tier 2 execution barriers (`barrier_queued` / `barrier_released` /
     `barrier_purged` on `"flush"` stream), plus speculative post-barrier staging.
  4. Immediate clean halt on `L3_HARD_ESTOP` with zero wasted inference spin.
  5. Safe non-cancel inference error handling with bounded retry/backoff and
     fail-safe `L1_SOFT_HOLD` escalation.
  6. Thread-safe shared state (`_state_lock`, `get_active_cmd()`), preserved
     `"interrupt_target_moved"` trigger reason, destination target-moved
     detection while holding, and mid-air object drop detection (`P2-2`).
"""

from __future__ import annotations

import asyncio
from collections import deque
import math
import threading
import time
from dataclasses import dataclass
from typing import Literal, Optional

from async_rua.context_manager.kv_prompt import (
    DEFAULT_PRIMITIVES_DOC,
    ThreeSectionContextManager,
)
from async_rua.contracts.interfaces import (
    ContextManager,
    EventRecorder,
    FlushController,
    InferenceClient,
    PerceptionSource,
    RobotHAL,
)
from async_rua.contracts.types import (
    ActionCommand,
    CommandResult,
    FlushEvent,
    InferenceResponse,
    RobotState,
    SceneObject,
    TaskEvalResult,
    TaskSpec,
    TriggerReason,
    make_id,
    now_ns,
)
from async_rua.flush_guard import BarrierGate, EpochFlushGuard
from async_rua.scheduler.vllm_client import PreemptableVLLMClient

SchedulerMode = Literal["m1_sequential", "m2_lookahead"]
_TRANSPORT_PRIMITIVES: frozenset[str] = frozenset({"move_to", "lift", "transport_to"})
_STATIC_FIXTURE_KEYWORDS: tuple[str, ...] = (
    "zone",
    "tray",
    "pad",
    "divider",
    "wall",
    "obstacle",
    "barrier",
    "cabinet",
    "stove",
    "drawer",
    "microwave",
    "counter",
    "table",
    "shelf",
    "caddy",
    "rack",
    "sink",
)


@dataclass(slots=True)
class SchedulerConfig:
    """Configuration for AsyncScheduler."""

    mode: SchedulerMode = "m1_sequential"
    primitives_doc: str = DEFAULT_PRIMITIVES_DOC
    lookahead_margin_ms: float = 40.0
    lookahead_speed_threshold_mps: float = 0.08
    heartbeat_interval_ms: float = 1000.0
    poll_interval_ms: float = 10.0
    max_steps: int = 80
    timeout_s: float = 35.0
    motion_timeout_s: float = 10.0
    target_moved_flush_m: float = 0.02
    max_consecutive_inference_errors: int = 3
    inference_error_backoff_s: float = 0.15
    auto_register_flush: bool = True
    auto_register_perception: bool = False


class AsyncScheduler:
    """Event-driven async scheduler coordinating perception, KV prompt, LLM, and HAL."""

    def __init__(
        self,
        *,
        hal: RobotHAL,
        perception: PerceptionSource,
        flush_guard: FlushController,
        context_manager: ContextManager,
        inference_client: InferenceClient,
        recorder: Optional[EventRecorder] = None,
        config: Optional[SchedulerConfig] = None,
        mode: Optional[SchedulerMode] = None,
    ) -> None:
        self.hal = hal
        self.perception = perception
        self.flush_guard = flush_guard
        self.context_manager = context_manager
        self.inference_client = inference_client
        self.recorder = recorder
        self.config = config or SchedulerConfig()
        if mode is not None:
            self.config.mode = mode

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None
        self._interrupt_event: Optional[asyncio.Event] = None
        self._stop_requested: bool = False
        self._bg_tasks: set[asyncio.Task[object]] = set()

        # Thread-safe shared state accessed by HAL/watchdog/perception callbacks & asyncio loop.
        self._state_lock = threading.Lock()
        self._flush_count: int = 0
        self._aborted_inferences: int = 0
        self._last_flush_event: Optional[FlushEvent] = None
        self._pending_trigger: Optional[TriggerReason] = None
        self._active_cmd: Optional[ActionCommand] = None

        # Wire official BarrierGate when paired with EpochFlushGuard (clean fallback for mocks).
        self._barrier_gate: Optional[BarrierGate] = (
            BarrierGate(self.flush_guard)
            if isinstance(self.flush_guard, EpochFlushGuard)
            else None
        )

        if self.config.auto_register_flush:
            self.flush_guard.on_flush(self.on_flush)
        if self.config.auto_register_perception:
            self.perception.register_target_moved_callback(self.on_target_moved)

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Bind an asyncio event loop so cross-thread `on_flush` calls wake it safely."""
        self._loop = loop

    def get_active_cmd(self) -> Optional[ActionCommand]:
        """Return the currently executing ActionCommand (thread-safe for safety watchdog)."""
        with self._state_lock:
            return self._active_cmd

    def _set_active_cmd(self, cmd: Optional[ActionCommand]) -> None:
        with self._state_lock:
            self._active_cmd = cmd

    def _is_estop_active(self, state: Optional[RobotState] = None) -> bool:
        """Return True if L3 hard e-stop is latched on the guard or HAL."""
        if bool(getattr(self.flush_guard, "estop_latched", False)):
            return True
        st = state if state is not None else self.hal.get_state()
        return st.motion_mode == "estop"

    def _is_episode_over(self) -> bool:
        """Return True if the attached HAL reports that the simulator episode has ended."""
        return bool(getattr(self.hal, "is_episode_over", lambda: False)())

    def _track_bg_task(self, task: asyncio.Task[object]) -> None:
        self._bg_tasks.add(task)

        def _reap(done_task: asyncio.Task[object]) -> None:
            self._bg_tasks.discard(done_task)
            if not done_task.cancelled():
                try:
                    done_task.exception()
                except Exception:
                    pass

        task.add_done_callback(_reap)

    def _ensure_soft_hold(self, reason: str) -> None:
        """Ensure HAL enters soft_hold even when paired with a MockFlushController."""
        if not isinstance(self.flush_guard, EpochFlushGuard):
            try:
                if self.hal.get_state().motion_mode != "soft_hold":
                    self.hal.soft_hold(reason=reason)
            except Exception:
                pass

    def stop(self) -> None:
        """Request graceful termination of an active episode loop."""
        self._stop_requested = True
        self._signal_interrupt()

    # ------------------------------------------------------------------
    # Flush & Perception Interrupt Hooks (thread-safe)
    # ------------------------------------------------------------------

    @staticmethod
    def _classify_flush_trigger(event: FlushEvent) -> TriggerReason:
        if event.reason.startswith("target_moved:") or event.reason.startswith("target_displacement"):
            return "interrupt_target_moved"
        return "interrupt_flush"

    def on_flush(self, event: FlushEvent) -> None:
        """FlushController callback: immediately rewrite context and abort all inferences.

        Thread-safe: may be called from the 200-500 Hz HAL thread, perception
        thread, or directly on the asyncio event loop thread.
        """
        trigger = self._classify_flush_trigger(event)
        with self._state_lock:
            self._flush_count += 1
            self._last_flush_event = event
            self._pending_trigger = trigger

        # Immediately rewrite pending/aborted commands so zero ghost history remains.
        self.context_manager.record_flush(event)
        self._record(
            "scheduler",
            "flush_received",
            event.new_epoch,
            {
                "old_epoch": event.old_epoch,
                "new_epoch": event.new_epoch,
                "level": event.level,
                "reason": event.reason,
                "aborted_cmd_ids": list(event.aborted_cmd_ids),
            },
        )

        # Schedule immediate abort_all() on the active event loop.
        loop = self._resolve_running_loop()
        if loop is not None and loop.is_running():
            try:
                running_here = asyncio.get_running_loop() is loop
            except RuntimeError:
                running_here = False
            if running_here:
                self._dispatch_flush_on_loop(event)
            else:
                loop.call_soon_threadsafe(self._dispatch_flush_on_loop, event)

    async def on_flush_async(self, event: FlushEvent) -> int:
        """Async variant of `on_flush` that awaits `abort_all()` completion."""
        trigger = self._classify_flush_trigger(event)
        with self._state_lock:
            self._flush_count += 1
            self._last_flush_event = event
            self._pending_trigger = trigger
        self.context_manager.record_flush(event)
        self._record(
            "scheduler",
            "flush_received",
            event.new_epoch,
            {
                "old_epoch": event.old_epoch,
                "new_epoch": event.new_epoch,
                "level": event.level,
                "reason": event.reason,
                "aborted_cmd_ids": list(event.aborted_cmd_ids),
            },
        )
        if self._interrupt_event is not None:
            self._interrupt_event.set()
        return await self._abort_active_inferences(event.reason)

    def on_target_moved(self, obj: SceneObject, displacement_m: float) -> None:
        """Perception target-moved callback: triggers L1 soft hold when a non-held movable target jumps > 2 cm."""
        if displacement_m <= self.config.target_moved_flush_m:
            return
        # Ignore static table fixtures (zones, trays, pads, walls/dividers) whose perceived centroid
        # can jitter slightly during partial arm occlusion.
        low_label = obj.label.lower()
        if any(kw in low_label for kw in _STATIC_FIXTURE_KEYWORDS):
            return

        state = self.hal.get_state()
        if self._is_estop_active(state):
            return

        xy_dist_to_eef = math.hypot(
            float(obj.pos_xyz[0]) - float(state.eef_pose[0]),
            float(obj.pos_xyz[1]) - float(state.eef_pose[1]),
        )

        # Only ignore the object currently held inside the gripper — DO NOT ignore a moved
        # destination object (e.g., `blue_cube` in `stack_red_on_blue`) while holding!
        if state.is_holding_object and xy_dist_to_eef <= 0.09:
            return
        if (
            state.in_flight_cmd is not None
            and state.in_flight_cmd.name in ("grasp", "release", "place_on")
            and xy_dist_to_eef <= 0.09
        ):
            return

        self._record(
            "scheduler",
            "target_moved_interrupt",
            self.flush_guard.epoch_id,
            {
                "obj_id": obj.obj_id,
                "label": obj.label,
                "displacement_m": round(float(displacement_m), 4),
            },
        )
        aborted_ids = [state.in_flight_cmd.cmd_id] if state.in_flight_cmd is not None else []
        with self._state_lock:
            self._pending_trigger = "interrupt_target_moved"
        reason = f"target_moved:{obj.label}:{displacement_m:.3f}m"
        self.flush_guard.trigger_flush(
            "L1_SOFT_HOLD",
            reason,
            state,
            aborted_cmd_ids=aborted_ids,
        )
        self._ensure_soft_hold(reason)

    def _dispatch_flush_on_loop(self, event: FlushEvent) -> None:
        if self._interrupt_event is not None:
            self._interrupt_event.set()
        task = asyncio.create_task(
            self._abort_active_inferences(event.reason),
            name=f"flush_abort_e{event.new_epoch}",
        )
        self._track_bg_task(task)  # type: ignore[arg-type]

    async def _abort_active_inferences(self, reason: str) -> int:
        aborted = await self.inference_client.abort_all(reason=reason)
        if aborted > 0:
            self._record(
                "scheduler",
                "inference_abort_all",
                self.flush_guard.epoch_id,
                {"aborted_count": aborted, "reason": reason},
            )
        return aborted

    def _resolve_running_loop(self) -> Optional[asyncio.AbstractEventLoop]:
        if self._loop is not None and not self._loop.is_closed():
            return self._loop
        try:
            return asyncio.get_running_loop()
        except RuntimeError:
            return None

    def _signal_interrupt(self) -> None:
        loop = self._resolve_running_loop()
        if loop is not None and loop.is_running() and self._interrupt_event is not None:
            loop.call_soon_threadsafe(self._interrupt_event.set)

    # ------------------------------------------------------------------
    # Milestone 2 Scheduling Predicates (EMA Lookahead + Heartbeat)
    # ------------------------------------------------------------------

    def compute_lookahead_window_ms(self) -> float:
        """Adaptive lookahead threshold: EMA(T_infer) + safety margin."""
        return round(
            self.inference_client.get_ema_latency_ms() + self.config.lookahead_margin_ms,
            2,
        )

    def should_trigger_lookahead(self, state: RobotState) -> bool:
        """Return True when an in-flight motion enters the lookahead trigger window."""
        inflight = state.in_flight_cmd
        if inflight is None:
            return False
        if inflight.tier not in ("T1_BLENDABLE", "T2_BARRIER"):
            return False
        rem_ms = float(inflight.remaining_time_ms)
        window_ms = self.compute_lookahead_window_ms()
        if rem_ms > window_ms:
            return False
        if inflight.tier == "T2_BARRIER":
            return float(inflight.progress) >= 0.20 or rem_ms <= min(340.0, window_ms)
        return (
            float(inflight.eef_speed_mps) < self.config.lookahead_speed_threshold_mps
            or rem_ms <= 260.0
            or (float(inflight.progress) >= 0.45 and rem_ms <= min(330.0, window_ms))
        )

    def should_trigger_heartbeat(
        self, last_infer_ns: int, now_monotonic_ns: Optional[int] = None
    ) -> bool:
        """Return True when heartbeat interval has elapsed since last inference."""
        cur_ns = now_ns() if now_monotonic_ns is None else now_monotonic_ns
        elapsed_ms = (cur_ns - last_infer_ns) / 1e6
        return elapsed_ms >= self.config.heartbeat_interval_ms

    # ------------------------------------------------------------------
    # Episode Execution Entrypoint
    # ------------------------------------------------------------------

    async def run_episode(self, task_spec: TaskSpec) -> TaskEvalResult:
        """Run a full closed-loop episode in M1 sequential or M2 lookahead mode."""
        if self.config.mode == "m2_lookahead":
            return await self._run_m2_lookahead_episode(task_spec)
        return await self._run_m1_sequential_episode(task_spec)

    # ------------------------------------------------------------------
    # Milestone 2 / v1.1: Full Skydive Concurrent Lookahead + Blending Loop
    # ------------------------------------------------------------------

    async def _run_m2_lookahead_episode(self, task_spec: TaskSpec) -> TaskEvalResult:
        self._loop = asyncio.get_running_loop()
        self._interrupt_event = asyncio.Event()
        self._stop_requested = False
        with self._state_lock:
            self._flush_count = 0
            self._aborted_inferences = 0
            self._last_flush_event = None
            self._pending_trigger = None
            self._active_cmd = None

        if self._barrier_gate is not None:
            self._barrier_gate.clear(reason="episode_start")

        self.context_manager.reset(task_spec.instruction, self.config.primitives_doc)

        timeout_s = min(float(task_spec.timeout_s), float(self.config.timeout_s))
        episode_start_t = time.monotonic()
        episode_deadline = episode_start_t + timeout_s
        poll_s = max(0.004, self.config.poll_interval_ms / 1000.0)

        idle_gaps_ms: list[float] = []
        prefix_hit_rates: list[float] = []
        total_commands = 0
        blended_commands = 0
        steps = 0
        done_signaled = False
        done_pending = False
        estop_halted = False
        episode_over = False
        inference_failed = False
        consecutive_infer_errors = 0

        # Active motion & blend tracking state.
        active_cmd: Optional[ActionCommand] = None
        active_cmd_started_t: float = 0.0
        active_cmd_started_holding: bool = False
        queued_blend_cmd_id: Optional[str] = None
        prev_blended_cmd_id: Optional[str] = None
        pending_blending_out_cmd: Optional[ActionCommand] = None
        pending_blending_out_started_t: float = 0.0
        settled_cmd_ids: set[str] = set()
        lookahead_launched_for: set[str] = set()
        last_motion_end_ns: Optional[int] = None

        # Concurrent inference task state.
        inference_task: Optional[asyncio.Task[InferenceResponse]] = None
        inference_epoch_id: Optional[int] = None
        inference_trigger: Optional[TriggerReason] = None
        inference_req_id: Optional[str] = None
        inference_for_cmd_id: Optional[str] = None
        last_infer_launch_ns: int = now_ns()

        # Staged command state (speculative post-T2 motions OR fallback T2 barrier when using MockFlushController).
        staged_cmd: Optional[ActionCommand] = None
        staged_wait_for_barrier_cmd_id: Optional[str] = None
        staged_requires_holding: Optional[bool] = None
        # Additional commands emitted by a single multi-action turn (e.g. Mode A `python(code)` cell).
        pending_cmd_queue: deque[ActionCommand] = deque()

        last_seen_epoch = self.flush_guard.epoch_id
        pending_trigger: Optional[TriggerReason] = "initial"
        wait_until_t: float = 0.0

        self._record(
            "scheduler",
            "episode_start",
            last_seen_epoch,
            {
                "task_id": task_spec.task_id,
                "mode": "m2_lookahead",
                "static_prefix_hash": self.context_manager.get_static_prefix_hash(),
            },
        )

        async def _abort_and_reap_inference(reason: str) -> None:
            nonlocal inference_task, inference_epoch_id, inference_trigger
            nonlocal inference_req_id, inference_for_cmd_id
            if inference_task is None:
                return
            task = inference_task
            ep = inference_epoch_id or self.flush_guard.epoch_id
            inference_task = None
            inference_epoch_id = None
            inference_trigger = None
            inference_req_id = None
            inference_for_cmd_id = None

            await self.inference_client.abort_all(reason=reason)
            try:
                resp_aborted = await asyncio.wait_for(task, timeout=0.15)
                self._record(
                    "inference",
                    "finished",
                    ep,
                    {
                        "request_id": resp_aborted.request_id,
                        "aborted": resp_aborted.aborted,
                        "abort_reason": resp_aborted.abort_reason,
                        "latency_ms": round(resp_aborted.latency_ms, 2),
                        "num_commands": 0,
                    },
                )
            except asyncio.TimeoutError:
                task.cancel()
                self._track_bg_task(task)  # type: ignore[arg-type]
            except (asyncio.CancelledError, Exception):
                pass
            with self._state_lock:
                self._aborted_inferences += 1

        def _halt_on_estop(reason: str) -> None:
            nonlocal estop_halted, staged_cmd, staged_wait_for_barrier_cmd_id, staged_requires_holding
            estop_halted = True
            staged_cmd = None
            staged_wait_for_barrier_cmd_id = None
            staged_requires_holding = None
            pending_cmd_queue.clear()
            if self._barrier_gate is not None:
                self._barrier_gate.clear(reason="estop_latched")
            self._record(
                "scheduler",
                "episode_halted_estop",
                self.flush_guard.epoch_id,
                {"reason": reason},
            )

        def _launch_inference(trig: TriggerReason, for_cmd_id: Optional[str]) -> None:
            nonlocal inference_task, inference_epoch_id, inference_trigger
            nonlocal inference_req_id, inference_for_cmd_id, last_infer_launch_ns, steps

            steps += 1
            ep = self.flush_guard.epoch_id
            snap = self.perception.get_snapshot(epoch_id=ep)
            # Reconcile live proprioception if perception ring-buffer state lags a recent
            # transition (e.g. descend -> release or grasp -> idle).
            live_st = self.hal.get_state()
            live_id = live_st.in_flight_cmd.cmd_id if live_st.in_flight_cmd is not None else None
            snap_id = snap.in_flight_cmd.cmd_id if snap.in_flight_cmd is not None else None
            if live_id != snap_id or live_st.in_flight_cmd is not None:
                snap.in_flight_cmd = live_st.in_flight_cmd
                snap.is_holding_object = live_st.is_holding_object
                snap.gripper_width = live_st.gripper_width
                snap.eef_speed_mps = live_st.eef_speed_mps
                if live_id != snap_id:
                    snap.eef_pose = list(live_st.eef_pose)

            self._record(
                "snapshot",
                "captured",
                ep,
                {
                    "trigger": trig,
                    "max_skew_ms": snap.max_skew_ms,
                    "num_objects": len(snap.scene_objects),
                },
            )
            msgs = self.context_manager.build_messages(snap, trigger_reason=trig)
            if isinstance(self.context_manager, ThreeSectionContextManager):
                hr = self.context_manager.estimate_prefix_cache_hit_rate(msgs)
                if steps > 1:
                    prefix_hit_rates.append(hr)

            req_id = make_id("req")
            self._record(
                "inference",
                "started",
                ep,
                {"request_id": req_id, "trigger": trig, "for_cmd_id": for_cmd_id},
            )
            inference_epoch_id = ep
            inference_trigger = trig
            inference_req_id = req_id
            inference_for_cmd_id = for_cmd_id
            last_infer_launch_ns = now_ns()
            inference_task = asyncio.create_task(
                self.inference_client.generate(
                    msgs,
                    epoch_id=ep,
                    request_id=req_id,
                    snapshot=snap,
                    task_instruction=task_spec.instruction,
                ),
                name=f"m2_infer_{req_id}",
            )

        def _settle_pending_blending_out() -> None:
            nonlocal pending_blending_out_cmd, pending_blending_out_started_t
            if pending_blending_out_cmd is None:
                return
            prev_cmd = pending_blending_out_cmd
            prev_started = pending_blending_out_started_t
            pending_blending_out_cmd = None
            if prev_cmd.cmd_id in settled_cmd_ids:
                return
            hal_res = self.hal.wait_for_cmd(prev_cmd.cmd_id, timeout_s=0.05)
            dur_ms = (
                hal_res.duration_ms
                if hal_res.duration_ms > 0.0
                else max(0.0, (time.monotonic() - prev_started) * 1000.0)
            )
            ts_ns = hal_res.monotonic_ns if hal_res.monotonic_ns > 0 else now_ns()
            prev_res = CommandResult(
                cmd_id=prev_cmd.cmd_id,
                epoch_id=prev_cmd.epoch_id,
                status=hal_res.status if hal_res.status in ("completed", "blended", "aborted") else "completed",
                message=hal_res.message or "blended_into_next",
                actual_eef_pose=hal_res.actual_eef_pose,
                duration_ms=dur_ms,
                monotonic_ns=ts_ns,
            )
            settled_cmd_ids.add(prev_cmd.cmd_id)
            if prev_cmd.epoch_id == self.flush_guard.epoch_id and prev_res.status != "aborted":
                self.context_manager.record_command_settled(prev_res)
            self._record("execution", "settled", prev_cmd.epoch_id, prev_res.to_dict())

        def _dispatch_command(cmd: ActionCommand) -> bool:
            """Dispatch a validated command to HAL; returns True if accepted/blended/completed."""
            nonlocal active_cmd, active_cmd_started_t, active_cmd_started_holding
            nonlocal queued_blend_cmd_id, prev_blended_cmd_id
            nonlocal pending_blending_out_cmd, pending_blending_out_started_t
            nonlocal last_motion_end_ns, total_commands, blended_commands

            pre_state = self.hal.get_state()
            if self._is_estop_active(pre_state):
                return False

            dispatch_ns = now_ns()
            prev_active = active_cmd
            prev_started = active_cmd_started_t
            dispatch_res = self.hal.send_motion(cmd)

            if dispatch_res.status == "rejected_barrier":
                return False

            if dispatch_res.status in ("aborted", "rejected_stale_epoch"):
                self._record(
                    "execution",
                    "rejected",
                    self.flush_guard.epoch_id,
                    {"cmd_id": cmd.cmd_id, "status": dispatch_res.status, "message": dispatch_res.message},
                )
                return False

            total_commands += 1
            eff_dispatch_ns = (
                dispatch_res.monotonic_ns
                if (dispatch_res.monotonic_ns > 0 and (last_motion_end_ns is None or dispatch_res.monotonic_ns >= last_motion_end_ns))
                else dispatch_ns
            )

            if dispatch_res.status == "blended":
                blended_commands += 1
                idle_gaps_ms.append(0.0)
                post_state = self.hal.get_state()
                is_deferred_blend = (
                    dispatch_res.message in ("queued_for_corner_blend", "queued_after_barrier")
                    or (
                        post_state.in_flight_cmd is not None
                        and prev_active is not None
                        and post_state.in_flight_cmd.cmd_id == prev_active.cmd_id
                    )
                )

                if is_deferred_blend and prev_active is not None:
                    # HAL queued cmd until blend_radius_m: keep prev_active unsettled until switch!
                    if (
                        pending_blending_out_cmd is not None
                        and pending_blending_out_cmd.cmd_id != prev_active.cmd_id
                    ):
                        _settle_pending_blending_out()
                    pending_blending_out_cmd = prev_active
                    pending_blending_out_started_t = prev_started
                    queued_blend_cmd_id = cmd.cmd_id
                    prev_blended_cmd_id = prev_active.cmd_id
                    self.context_manager.record_command_dispatched(cmd)
                    active_cmd = cmd
                    active_cmd_started_t = time.monotonic()
                    active_cmd_started_holding = (
                        cmd.name in _TRANSPORT_PRIMITIVES and bool(pre_state.is_holding_object)
                    )
                    # Watchdog sees the physically moving trajectory until corner switch.
                    self._set_active_cmd(prev_active)
                    last_motion_end_ns = None
                else:
                    if prev_active is not None and prev_active.cmd_id not in settled_cmd_ids:
                        dur_ms = max(0.0, (time.monotonic() - prev_started) * 1000.0)
                        prev_res = CommandResult(
                            cmd_id=prev_active.cmd_id,
                            epoch_id=prev_active.epoch_id,
                            status="completed",
                            message="blended_into_next",
                            actual_eef_pose=dispatch_res.actual_eef_pose,
                            duration_ms=dur_ms,
                            monotonic_ns=eff_dispatch_ns,
                        )
                        settled_cmd_ids.add(prev_active.cmd_id)
                        self.context_manager.record_command_settled(prev_res)
                        self._record("execution", "settled", prev_active.epoch_id, prev_res.to_dict())
                    self.context_manager.record_command_dispatched(cmd)
                    active_cmd = cmd
                    active_cmd_started_t = time.monotonic()
                    active_cmd_started_holding = (
                        cmd.name in _TRANSPORT_PRIMITIVES and bool(pre_state.is_holding_object)
                    )
                    self._set_active_cmd(cmd)
                    last_motion_end_ns = None
                    queued_blend_cmd_id = None
                    prev_blended_cmd_id = None
            elif dispatch_res.status == "accepted":
                if prev_active is not None:
                    idle_gaps_ms.append(0.0)
                    if prev_active.cmd_id not in settled_cmd_ids:
                        dur_ms = max(0.0, (time.monotonic() - prev_started) * 1000.0)
                        prev_res = CommandResult(
                            cmd_id=prev_active.cmd_id,
                            epoch_id=prev_active.epoch_id,
                            status="completed",
                            message="direct_handoff",
                            actual_eef_pose=dispatch_res.actual_eef_pose,
                            duration_ms=dur_ms,
                            monotonic_ns=eff_dispatch_ns,
                        )
                        settled_cmd_ids.add(prev_active.cmd_id)
                        self.context_manager.record_command_settled(prev_res)
                        self._record("execution", "settled", prev_active.epoch_id, prev_res.to_dict())
                elif last_motion_end_ns is not None:
                    gap_ms = max(0.0, (eff_dispatch_ns - last_motion_end_ns) / 1e6)
                    idle_gaps_ms.append(round(gap_ms, 2))
                self.context_manager.record_command_dispatched(cmd)
                active_cmd = cmd
                active_cmd_started_t = time.monotonic()
                active_cmd_started_holding = (
                    cmd.name in _TRANSPORT_PRIMITIVES and bool(pre_state.is_holding_object)
                )
                self._set_active_cmd(cmd)
                last_motion_end_ns = None
                queued_blend_cmd_id = None
                prev_blended_cmd_id = None
            elif dispatch_res.status == "completed":
                if last_motion_end_ns is not None:
                    gap_ms = max(0.0, (eff_dispatch_ns - last_motion_end_ns) / 1e6)
                    idle_gaps_ms.append(round(gap_ms, 2))
                self.context_manager.record_command_dispatched(cmd)
                self.context_manager.record_command_settled(dispatch_res)
                settled_cmd_ids.add(cmd.cmd_id)
                active_cmd = None
                active_cmd_started_holding = False
                self._set_active_cmd(None)
                last_motion_end_ns = (
                    dispatch_res.monotonic_ns if dispatch_res.monotonic_ns > 0 else now_ns()
                )
                queued_blend_cmd_id = None
                prev_blended_cmd_id = None

            self._record(
                "execution",
                "dispatched",
                cmd.epoch_id,
                {
                    "cmd_id": cmd.cmd_id,
                    "name": cmd.name,
                    "tier": cmd.tier,
                    "status": dispatch_res.status,
                },
            )
            if dispatch_res.status == "completed":
                self._record("execution", "settled", cmd.epoch_id, dispatch_res.to_dict())
            return True

        try:
            while not self._stop_requested:
                if time.monotonic() >= episode_deadline:
                    self._record(
                        "scheduler",
                        "episode_timeout",
                        self.flush_guard.epoch_id,
                        {"elapsed_s": round(time.monotonic() - episode_start_t, 3)},
                    )
                    break

                # ----------------------------------------------------------
                # A. Highest priority: L3 E-stop halt, Episode Over, Safety watchdog, Drop detect & Flush
                # ----------------------------------------------------------
                if self._is_episode_over():
                    episode_over = True
                    await _abort_and_reap_inference("episode_over")
                    self._record(
                        "scheduler",
                        "episode_over",
                        self.flush_guard.epoch_id,
                        {"mode": "m2_lookahead"},
                    )
                    break

                state = self.hal.get_state()
                if self._is_estop_active(state):
                    await _abort_and_reap_inference("estop_latched")
                    with self._state_lock:
                        last_evt = self._last_flush_event
                    _halt_on_estop(last_evt.reason if last_evt is not None else "estop_latched")
                    break

                self.flush_guard.check_safety(state, active_cmd=self.get_active_cmd())
                if self._is_estop_active(state):
                    await _abort_and_reap_inference("estop_latched")
                    with self._state_lock:
                        last_evt = self._last_flush_event
                    _halt_on_estop(last_evt.reason if last_evt is not None else "estop_latched")
                    break

                # Mid-air object drop detection (P2-2).
                cur_epoch = self.flush_guard.epoch_id
                if (
                    active_cmd is not None
                    and active_cmd_started_holding
                    and active_cmd.name not in ("release", "place_on")
                    and active_cmd.epoch_id == cur_epoch
                    and state.in_flight_cmd is not None
                    and state.in_flight_cmd.cmd_id in (active_cmd.cmd_id, prev_blended_cmd_id)
                    and not state.is_holding_object
                ):
                    aborted_ids = [active_cmd.cmd_id]
                    if pending_blending_out_cmd is not None:
                        aborted_ids.insert(0, pending_blending_out_cmd.cmd_id)
                    active_cmd_started_holding = False
                    self.flush_guard.trigger_flush(
                        "L1_SOFT_HOLD",
                        "object_dropped_mid_transport",
                        state,
                        aborted_cmd_ids=aborted_ids,
                    )
                    self._ensure_soft_hold("object_dropped_mid_transport")
                    cur_epoch = self.flush_guard.epoch_id

                if cur_epoch != last_seen_epoch:
                    last_seen_epoch = cur_epoch
                    staged_cmd = None
                    staged_wait_for_barrier_cmd_id = None
                    staged_requires_holding = None
                    pending_cmd_queue.clear()
                    done_pending = False
                    wait_until_t = 0.0
                    active_cmd_started_holding = False

                    if pending_blending_out_cmd is not None and pending_blending_out_cmd.epoch_id != cur_epoch:
                        dur_ms = max(0.0, (time.monotonic() - pending_blending_out_started_t) * 1000.0)
                        abort_prev = CommandResult(
                            cmd_id=pending_blending_out_cmd.cmd_id,
                            epoch_id=pending_blending_out_cmd.epoch_id,
                            status="aborted",
                            message="aborted_by_flush",
                            actual_eef_pose=list(state.eef_pose),
                            duration_ms=dur_ms,
                            monotonic_ns=now_ns(),
                        )
                        if pending_blending_out_cmd.cmd_id not in settled_cmd_ids:
                            self._record("execution", "settled", pending_blending_out_cmd.epoch_id, abort_prev.to_dict())
                            settled_cmd_ids.add(pending_blending_out_cmd.cmd_id)
                        pending_blending_out_cmd = None

                    if active_cmd is not None and active_cmd.epoch_id != cur_epoch:
                        dur_ms = max(0.0, (time.monotonic() - active_cmd_started_t) * 1000.0)
                        abort_res = CommandResult(
                            cmd_id=active_cmd.cmd_id,
                            epoch_id=active_cmd.epoch_id,
                            status="aborted",
                            message="aborted_by_flush",
                            actual_eef_pose=list(state.eef_pose),
                            duration_ms=dur_ms,
                            monotonic_ns=now_ns(),
                        )
                        if active_cmd.cmd_id not in settled_cmd_ids:
                            self._record("execution", "settled", active_cmd.epoch_id, abort_res.to_dict())
                            settled_cmd_ids.add(active_cmd.cmd_id)
                        active_cmd = None
                        self._set_active_cmd(None)
                        queued_blend_cmd_id = None
                        prev_blended_cmd_id = None
                        last_motion_end_ns = now_ns()

                    if inference_task is not None and inference_epoch_id != cur_epoch:
                        with self._state_lock:
                            last_evt = self._last_flush_event
                        flush_reason = last_evt.reason if last_evt is not None else "epoch_changed"
                        await _abort_and_reap_inference(flush_reason)

                    # Re-check estop right after flush handling before any replanning!
                    state = self.hal.get_state()
                    if self._is_estop_active(state):
                        with self._state_lock:
                            last_evt = self._last_flush_event
                        _halt_on_estop(last_evt.reason if last_evt is not None else "estop_latched")
                        break

                    with self._state_lock:
                        pending_trigger = self._pending_trigger or "interrupt_flush"
                        self._pending_trigger = None

                # ----------------------------------------------------------
                # B. Motion settlement tracking (with deferred corner-blend handling)
                # ----------------------------------------------------------
                inflight = state.in_flight_cmd
                if queued_blend_cmd_id is not None:
                    if inflight is not None and inflight.cmd_id == queued_blend_cmd_id:
                        _settle_pending_blending_out()
                        queued_blend_cmd_id = None
                        prev_blended_cmd_id = None
                        active_cmd_started_t = time.monotonic()
                        self._set_active_cmd(active_cmd)
                    elif inflight is not None and inflight.cmd_id == prev_blended_cmd_id:
                        pass  # Still approaching blend_radius_m on previous motion.
                    else:
                        _settle_pending_blending_out()
                        queued_blend_cmd_id = None
                        prev_blended_cmd_id = None
                        self._set_active_cmd(active_cmd)

                if active_cmd is not None and queued_blend_cmd_id is None:
                    if inflight is None or inflight.cmd_id != active_cmd.cmd_id:
                        finish_ns = now_ns()
                        if active_cmd.cmd_id not in settled_cmd_ids:
                            dur_ms = max(0.0, (time.monotonic() - active_cmd_started_t) * 1000.0)
                            res = self.hal.wait_for_cmd(active_cmd.cmd_id, timeout_s=0.05)
                            if res.duration_ms <= 0.0:
                                res = CommandResult(
                                    cmd_id=active_cmd.cmd_id,
                                    epoch_id=active_cmd.epoch_id,
                                    status=res.status,
                                    message=res.message,
                                    actual_eef_pose=res.actual_eef_pose or list(state.eef_pose),
                                    duration_ms=dur_ms,
                                    monotonic_ns=res.monotonic_ns if res.monotonic_ns > 0 else finish_ns,
                                )
                            settled_cmd_ids.add(active_cmd.cmd_id)
                            if active_cmd.epoch_id == self.flush_guard.epoch_id and res.status != "aborted":
                                self.context_manager.record_command_settled(res)
                            self._record("execution", "settled", active_cmd.epoch_id, res.to_dict())
                            last_motion_end_ns = res.monotonic_ns if res.monotonic_ns > 0 else finish_ns
                        else:
                            last_motion_end_ns = finish_ns
                        finished_cmd = active_cmd
                        active_cmd = None
                        active_cmd_started_holding = False
                        self._set_active_cmd(None)
                        if (
                            finished_cmd.name == "grasp"
                            and not state.is_holding_object
                            and pending_cmd_queue
                        ):
                            dropped_ids = [c.cmd_id for c in pending_cmd_queue]
                            pending_cmd_queue.clear()
                            self._record(
                                "scheduler",
                                "speculative_discarded",
                                self.flush_guard.epoch_id,
                                {"cmd_ids": dropped_ids, "reason": "grasp_not_holding"},
                            )
                            pending_trigger = "recovery"
                        if done_pending:
                            break

                # ----------------------------------------------------------
                # C. Harvest completed concurrent inference_task (error-safe!)
                # ----------------------------------------------------------
                if inference_task is not None and inference_task.done():
                    trig_used = inference_trigger
                    for_cmd_used = inference_for_cmd_id
                    ep_used = inference_epoch_id or cur_epoch
                    req_used = inference_req_id or "unknown"
                    task_done = inference_task
                    inference_task = None
                    inference_epoch_id = None
                    inference_trigger = None
                    inference_req_id = None
                    inference_for_cmd_id = None

                    infer_exc: Optional[Exception] = None
                    resp: Optional[InferenceResponse] = None
                    try:
                        resp = task_done.result()
                    except asyncio.CancelledError:
                        resp = InferenceResponse(
                            request_id=req_used,
                            epoch_id=ep_used,
                            commands=[],
                            raw_text="",
                            latency_ms=0.0,
                            aborted=True,
                            abort_reason="task_cancelled",
                        )
                    except Exception as exc:
                        infer_exc = exc

                    if infer_exc is not None:
                        consecutive_infer_errors += 1
                        self._record(
                            "inference",
                            "error",
                            ep_used,
                            {
                                "request_id": req_used,
                                "error_type": type(infer_exc).__name__,
                                "error": str(infer_exc)[:240],
                                "consecutive": consecutive_infer_errors,
                            },
                        )
                        if consecutive_infer_errors >= self.config.max_consecutive_inference_errors:
                            inference_failed = True
                            err_reason = f"inference_error:{type(infer_exc).__name__}"
                            cur_st = self.hal.get_state()
                            aborted_ids = [active_cmd.cmd_id] if active_cmd is not None else []
                            self.flush_guard.trigger_flush(
                                "L1_SOFT_HOLD",
                                err_reason,
                                cur_st,
                                aborted_cmd_ids=aborted_ids,
                            )
                            self._ensure_soft_hold(err_reason)
                            break
                        wait_until_t = time.monotonic() + self.config.inference_error_backoff_s
                        pending_trigger = "recovery"
                    else:
                        assert resp is not None
                        consecutive_infer_errors = 0
                        self._record(
                            "inference",
                            "finished",
                            ep_used,
                            {
                                "request_id": resp.request_id,
                                "aborted": resp.aborted,
                                "abort_reason": resp.abort_reason,
                                "latency_ms": round(resp.latency_ms, 2),
                                "ttft_ms": round(resp.ttft_ms, 2),
                                "cached_tokens": resp.cached_tokens,
                                "prompt_tokens": resp.prompt_tokens,
                                "num_commands": len(resp.commands),
                            },
                        )
                        self._record_real_vllm_usage(resp)

                        # Zero ghost execution: discard aborted or stale-epoch responses completely.
                        cur_epoch = self.flush_guard.epoch_id
                        if resp.aborted or resp.epoch_id != cur_epoch:
                            with self._state_lock:
                                self._aborted_inferences += 1
                                pending_trigger = self._pending_trigger or "interrupt_flush"
                        elif not resp.commands:
                            pending_trigger = "recovery"
                        else:
                            if len(resp.commands) > 1:
                                pending_cmd_queue.extend(resp.commands[1:])
                            cmd = resp.commands[0]
                            state = self.hal.get_state()
                            if self._is_estop_active(state):
                                _halt_on_estop("estop_latched")
                                break
                            inflight = state.in_flight_cmd

                            if cmd.name == "done":
                                done_signaled = True
                                pending_cmd_queue.clear()
                                self._record(
                                    "execution",
                                    "done_signaled",
                                    cmd.epoch_id,
                                    {"cmd_id": cmd.cmd_id, "args": cmd.args},
                                )
                                if active_cmd is None and inflight is None:
                                    break
                                done_pending = True

                            elif cmd.name == "keep_going":
                                self._record("execution", "keep_going", cmd.epoch_id, {"cmd_id": cmd.cmd_id})
                                if trig_used == "lookahead" and for_cmd_used is not None:
                                    lookahead_launched_for.discard(for_cmd_used)

                            elif cmd.name == "wait":
                                wait_s = float(
                                    cmd.args.get(
                                        "duration_s",
                                        float(cmd.args.get("duration_ms", 150.0)) / 1000.0,
                                    )
                                )
                                self._record(
                                    "execution",
                                    "wait",
                                    cmd.epoch_id,
                                    {"cmd_id": cmd.cmd_id, "duration_s": round(wait_s, 3)},
                                )
                                wait_until_t = time.monotonic() + min(0.5, max(0.02, wait_s))
                                pending_trigger = "recovery"

                            elif cmd.tier == "T1_BLENDABLE":
                                # Wait for any deferred corner blend to switch & settle first
                                # (consistent with drain path; prevents orphaning pending_blending_out_cmd).
                                if queued_blend_cmd_id is not None:
                                    pending_cmd_queue.appendleft(cmd)
                                # Never cut off an active Tier 2 barrier (`grasp`/`release`): stage until it completes.
                                elif inflight is not None and inflight.tier == "T2_BARRIER":
                                    staged_cmd = cmd
                                    staged_wait_for_barrier_cmd_id = inflight.cmd_id
                                    staged_requires_holding = (inflight.name == "grasp")
                                    self._record(
                                        "scheduler",
                                        "post_barrier_staged",
                                        cmd.epoch_id,
                                        {
                                            "cmd_id": cmd.cmd_id,
                                            "name": cmd.name,
                                            "waiting_for": inflight.cmd_id,
                                        },
                                    )
                                else:
                                    ok, reason = self.flush_guard.validate_command(cmd, state)
                                    if not ok:
                                        self._record(
                                            "execution",
                                            "rejected",
                                            cur_epoch,
                                            {"cmd_id": cmd.cmd_id, "cmd_epoch": cmd.epoch_id, "reason": reason},
                                        )
                                        pending_cmd_queue.clear()
                                        pending_trigger = (
                                            "recovery"
                                            if "target_out_of_workspace" in reason
                                            else "interrupt_flush"
                                        )
                                    else:
                                        _dispatch_command(cmd)

                            elif cmd.tier == "T2_BARRIER":
                                ok, reason = self.flush_guard.validate_command(cmd, state)
                                if ok and not (inflight is not None and inflight.tier == "T2_BARRIER"):
                                    dispatched = _dispatch_command(cmd)
                                    if not dispatched and cmd.epoch_id == self.flush_guard.epoch_id:
                                        if self._barrier_gate is not None:
                                            self._barrier_gate.enqueue(cmd)
                                        else:
                                            staged_cmd = cmd
                                            staged_wait_for_barrier_cmd_id = None
                                            staged_requires_holding = None
                                elif not ok and (
                                    "stale_epoch" in reason
                                    or "estop" in reason
                                    or "target_out_of_workspace" in reason
                                ):
                                    self._record(
                                        "execution",
                                        "rejected",
                                        cur_epoch,
                                        {"cmd_id": cmd.cmd_id, "cmd_epoch": cmd.epoch_id, "reason": reason},
                                    )
                                    pending_cmd_queue.clear()
                                    pending_trigger = (
                                        "recovery"
                                        if "target_out_of_workspace" in reason
                                        else "interrupt_flush"
                                    )
                                else:
                                    # Robot still settling -> stage at BarrierGate (or fallback staged_cmd).
                                    if self._barrier_gate is not None:
                                        q_ok, q_reason = self._barrier_gate.enqueue(cmd)
                                        if not q_ok:
                                            pending_cmd_queue.clear()
                                            pending_trigger = "interrupt_flush"
                                        else:
                                            self._record(
                                                "scheduler",
                                                "barrier_staged",
                                                cmd.epoch_id,
                                                {"cmd_id": cmd.cmd_id, "name": cmd.name, "reason": q_reason},
                                            )
                                    else:
                                        staged_cmd = cmd
                                        staged_wait_for_barrier_cmd_id = (
                                            inflight.cmd_id
                                            if (inflight is not None and inflight.tier == "T2_BARRIER")
                                            else None
                                        )
                                        staged_requires_holding = None
                                        self._record(
                                            "scheduler",
                                            "barrier_staged",
                                            cmd.epoch_id,
                                            {"cmd_id": cmd.cmd_id, "name": cmd.name, "reason": reason},
                                        )

                # ----------------------------------------------------------
                # D. Release BarrierGate / staged post-barrier command when ready
                # ----------------------------------------------------------
                if self._barrier_gate is not None and self._barrier_gate.pending_count > 0:
                    state = self.hal.get_state()
                    if self._is_estop_active(state):
                        _halt_on_estop("estop_latched")
                        break
                    ready_barrier_cmd = self._barrier_gate.poll_ready(state)
                    if ready_barrier_cmd is not None:
                        if not _dispatch_command(ready_barrier_cmd) and ready_barrier_cmd.epoch_id == self.flush_guard.epoch_id:
                            self._barrier_gate.enqueue(ready_barrier_cmd)

                if staged_cmd is not None:
                    state = self.hal.get_state()
                    cur_epoch = self.flush_guard.epoch_id
                    if self._is_estop_active(state):
                        _halt_on_estop("estop_latched")
                        break
                    if staged_cmd.epoch_id != cur_epoch:
                        staged_cmd = None
                        staged_wait_for_barrier_cmd_id = None
                        staged_requires_holding = None
                        pending_cmd_queue.clear()
                    elif staged_wait_for_barrier_cmd_id is not None:
                        inflight = state.in_flight_cmd
                        if inflight is None or inflight.cmd_id != staged_wait_for_barrier_cmd_id:
                            cmd_ready = staged_cmd
                            req_hold = staged_requires_holding
                            staged_cmd = None
                            staged_wait_for_barrier_cmd_id = None
                            staged_requires_holding = None
                            if req_hold is True and not state.is_holding_object:
                                pending_cmd_queue.clear()
                                self._record(
                                    "scheduler",
                                    "speculative_discarded",
                                    cur_epoch,
                                    {"cmd_id": cmd_ready.cmd_id, "reason": "grasp_not_holding"},
                                )
                                pending_trigger = "recovery"
                            else:
                                ok, reason = self.flush_guard.validate_command(cmd_ready, state)
                                if ok:
                                    _dispatch_command(cmd_ready)
                                else:
                                    self._record(
                                        "execution",
                                        "rejected",
                                        cur_epoch,
                                        {"cmd_id": cmd_ready.cmd_id, "cmd_epoch": cmd_ready.epoch_id, "reason": reason},
                                    )
                                    pending_cmd_queue.clear()
                                    pending_trigger = (
                                        "recovery"
                                        if "target_out_of_workspace" in reason
                                        else "interrupt_flush"
                                    )
                    else:
                        ok, reason = self.flush_guard.validate_command(staged_cmd, state)
                        if ok:
                            cmd_ready = staged_cmd
                            staged_cmd = None
                            if not _dispatch_command(cmd_ready) and cmd_ready.epoch_id == self.flush_guard.epoch_id:
                                staged_cmd = cmd_ready
                        elif "stale_epoch" in reason or "estop" in reason or "target_out_of_workspace" in reason:
                            self._record(
                                "execution",
                                "rejected",
                                cur_epoch,
                                {"cmd_id": staged_cmd.cmd_id, "cmd_epoch": staged_cmd.epoch_id, "reason": reason},
                            )
                            staged_cmd = None
                            pending_cmd_queue.clear()
                            pending_trigger = (
                                "recovery"
                                if "target_out_of_workspace" in reason
                                else "interrupt_flush"
                            )

                # Drain queued commands from multi-action cells (e.g. Mode A `python(code)`).
                barrier_pending = (
                    self._barrier_gate is not None and self._barrier_gate.pending_count > 0
                )
                if (
                    pending_cmd_queue
                    and staged_cmd is None
                    and not barrier_pending
                    and queued_blend_cmd_id is None
                    and not done_pending
                    and time.monotonic() >= wait_until_t
                ):
                    cur_epoch = self.flush_guard.epoch_id
                    while pending_cmd_queue and pending_cmd_queue[0].epoch_id != cur_epoch:
                        pending_cmd_queue.popleft()
                    if pending_cmd_queue:
                        state = self.hal.get_state()
                        if self._is_estop_active(state):
                            _halt_on_estop("estop_latched")
                            break
                        inflight = state.in_flight_cmd
                        nxt = pending_cmd_queue[0]
                        if (
                            nxt.tier == "T1_BLENDABLE"
                            and inflight is not None
                            and inflight.tier == "T1_BLENDABLE"
                            and float(inflight.progress) < 0.5
                        ):
                            pass
                        elif nxt.tier == "T2_BARRIER" and (
                            active_cmd is not None or inflight is not None
                        ):
                            pass
                        elif nxt.name in ("wait", "keep_going", "done") and (
                            active_cmd is not None or inflight is not None
                        ):
                            pass
                        else:
                            pending_cmd_queue.popleft()
                            if nxt.name == "done":
                                done_signaled = True
                                pending_cmd_queue.clear()
                                self._record(
                                    "execution",
                                    "done_signaled",
                                    nxt.epoch_id,
                                    {"cmd_id": nxt.cmd_id, "args": nxt.args},
                                )
                                if active_cmd is None and inflight is None:
                                    break
                                done_pending = True
                            elif nxt.name == "keep_going":
                                self._record("execution", "keep_going", nxt.epoch_id, {"cmd_id": nxt.cmd_id})
                            elif nxt.name == "wait":
                                wait_s = float(
                                    nxt.args.get(
                                        "duration_s",
                                        float(nxt.args.get("duration_ms", 150.0)) / 1000.0,
                                    )
                                )
                                self._record(
                                    "execution",
                                    "wait",
                                    nxt.epoch_id,
                                    {"cmd_id": nxt.cmd_id, "duration_s": round(wait_s, 3)},
                                )
                                wait_until_t = time.monotonic() + min(0.5, max(0.02, wait_s))
                            elif nxt.tier == "T1_BLENDABLE":
                                if inflight is not None and inflight.tier == "T2_BARRIER":
                                    staged_cmd = nxt
                                    staged_wait_for_barrier_cmd_id = inflight.cmd_id
                                    staged_requires_holding = (inflight.name == "grasp")
                                    self._record(
                                        "scheduler",
                                        "post_barrier_staged",
                                        nxt.epoch_id,
                                        {
                                            "cmd_id": nxt.cmd_id,
                                            "name": nxt.name,
                                            "waiting_for": inflight.cmd_id,
                                        },
                                    )
                                else:
                                    ok, reason = self.flush_guard.validate_command(nxt, state)
                                    if not ok:
                                        self._record(
                                            "execution",
                                            "rejected",
                                            cur_epoch,
                                            {"cmd_id": nxt.cmd_id, "cmd_epoch": nxt.epoch_id, "reason": reason},
                                        )
                                        pending_cmd_queue.clear()
                                        pending_trigger = (
                                            "recovery"
                                            if "target_out_of_workspace" in reason
                                            else "interrupt_flush"
                                        )
                                    else:
                                        _dispatch_command(nxt)
                            elif nxt.tier == "T2_BARRIER":
                                ok, reason = self.flush_guard.validate_command(nxt, state)
                                if ok and not (inflight is not None and inflight.tier == "T2_BARRIER"):
                                    dispatched = _dispatch_command(nxt)
                                    if not dispatched and nxt.epoch_id == self.flush_guard.epoch_id:
                                        if self._barrier_gate is not None:
                                            self._barrier_gate.enqueue(nxt)
                                        else:
                                            staged_cmd = nxt
                                            staged_wait_for_barrier_cmd_id = None
                                            staged_requires_holding = None
                                elif not ok and (
                                    "stale_epoch" in reason
                                    or "estop" in reason
                                    or "target_out_of_workspace" in reason
                                ):
                                    self._record(
                                        "execution",
                                        "rejected",
                                        cur_epoch,
                                        {"cmd_id": nxt.cmd_id, "cmd_epoch": nxt.epoch_id, "reason": reason},
                                    )
                                    pending_cmd_queue.clear()
                                    pending_trigger = (
                                        "recovery"
                                        if "target_out_of_workspace" in reason
                                        else "interrupt_flush"
                                    )
                                else:
                                    if self._barrier_gate is not None:
                                        q_ok, q_reason = self._barrier_gate.enqueue(nxt)
                                        if not q_ok:
                                            pending_cmd_queue.clear()
                                            pending_trigger = "interrupt_flush"
                                        else:
                                            self._record(
                                                "scheduler",
                                                "barrier_staged",
                                                nxt.epoch_id,
                                                {"cmd_id": nxt.cmd_id, "name": nxt.name, "reason": q_reason},
                                            )
                                    else:
                                        staged_cmd = nxt
                                        staged_wait_for_barrier_cmd_id = None
                                        staged_requires_holding = None

                # ----------------------------------------------------------
                # E. Goal & episode-over check
                # ----------------------------------------------------------
                goal_ok, _ = self.hal.check_goal()
                if goal_ok:
                    break
                if self._is_episode_over():
                    episode_over = True
                    await _abort_and_reap_inference("episode_over")
                    self._record(
                        "scheduler",
                        "episode_over",
                        self.flush_guard.epoch_id,
                        {"mode": "m2_lookahead"},
                    )
                    break

                # ----------------------------------------------------------
                # F. Trigger next concurrent inference (Idle / Lookahead / Heartbeat)
                # ----------------------------------------------------------
                barrier_pending = (
                    self._barrier_gate is not None and self._barrier_gate.pending_count > 0
                )
                if (
                    inference_task is None
                    and staged_cmd is None
                    and not pending_cmd_queue
                    and not barrier_pending
                    and not done_pending
                    and time.monotonic() >= wait_until_t
                ):
                    if steps >= self.config.max_steps:
                        if active_cmd is None and self.hal.get_state().in_flight_cmd is None:
                            break
                    else:
                        state = self.hal.get_state()
                        if self._is_estop_active(state):
                            _halt_on_estop("estop_latched")
                            break
                        cur_epoch = self.flush_guard.epoch_id
                        raw_inflight = state.in_flight_cmd
                        inflight = (
                            raw_inflight
                            if (raw_inflight is not None and raw_inflight.epoch_id == cur_epoch)
                            else None
                        )
                        if active_cmd is None and inflight is None:
                            trig = pending_trigger or ("initial" if steps == 0 else "motion_complete")
                            pending_trigger = None
                            _launch_inference(trig, for_cmd_id=None)
                        elif inflight is not None and queued_blend_cmd_id is None:
                            if (
                                inflight.cmd_id not in lookahead_launched_for
                                and self.should_trigger_lookahead(state)
                            ):
                                lookahead_launched_for.add(inflight.cmd_id)
                                _launch_inference("lookahead", for_cmd_id=inflight.cmd_id)
                            elif (
                                float(inflight.remaining_time_ms)
                                > self.compute_lookahead_window_ms() + 150.0
                                and self.should_trigger_heartbeat(last_infer_launch_ns)
                            ):
                                _launch_inference("heartbeat", for_cmd_id=inflight.cmd_id)

                # ----------------------------------------------------------
                # G. Event-driven wait (wakes immediately on flush OR inference completion)
                # ----------------------------------------------------------
                self._interrupt_event.clear()
                if self.flush_guard.epoch_id != last_seen_epoch or self._is_estop_active():
                    continue
                if inference_task is not None and inference_task.done():
                    continue

                wait_ev_task = asyncio.create_task(self._interrupt_event.wait())
                wait_set: list[asyncio.Task[object]] = [wait_ev_task]
                if inference_task is not None and not inference_task.done():
                    wait_set.append(inference_task)  # type: ignore[arg-type]
                try:
                    await asyncio.wait(
                        wait_set,
                        timeout=poll_s,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    if not wait_ev_task.done():
                        wait_ev_task.cancel()
                        try:
                            await wait_ev_task
                        except asyncio.CancelledError:
                            pass
        finally:
            if inference_task is not None and not inference_task.done():
                await self.inference_client.abort_all(reason="episode_end")
                try:
                    await asyncio.wait_for(inference_task, timeout=0.2)
                except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                    inference_task.cancel()
                    self._track_bg_task(inference_task)  # type: ignore[arg-type]

            if self._barrier_gate is not None:
                self._barrier_gate.clear(reason="episode_end")

            if pending_blending_out_cmd is not None:
                _settle_pending_blending_out()

            # Settle any final active command (e.g., `release` finishing when `check_goal()` flips True)
            # so zero pending ghosts remain in ContextManager or timeline.
            if (
                active_cmd is not None
                and active_cmd.cmd_id not in settled_cmd_ids
                and active_cmd.epoch_id == self.flush_guard.epoch_id
            ):
                final_st = self.hal.get_state()
                dur_ms = max(0.0, (time.monotonic() - active_cmd_started_t) * 1000.0)
                final_res = CommandResult(
                    cmd_id=active_cmd.cmd_id,
                    epoch_id=active_cmd.epoch_id,
                    status="aborted" if (estop_halted or inference_failed) else "completed",
                    message="episode_halted" if (estop_halted or inference_failed) else "settled_on_episode_end",
                    actual_eef_pose=list(final_st.eef_pose),
                    duration_ms=dur_ms,
                    monotonic_ns=now_ns(),
                )
                settled_cmd_ids.add(active_cmd.cmd_id)
                if final_res.status != "aborted":
                    self.context_manager.record_command_settled(final_res)
                self._record("execution", "settled", active_cmd.epoch_id, final_res.to_dict())
                active_cmd = None

            self._set_active_cmd(None)

            # Reap any background abort/cleanup tasks cleanly before returning.
            if self._bg_tasks:
                pending_bg = [t for t in list(self._bg_tasks) if not t.done()]
                if pending_bg:
                    await asyncio.gather(*pending_bg, return_exceptions=True)

        return self._finalize_eval_result(
            task_spec=task_spec,
            episode_start_t=episode_start_t,
            idle_gaps_ms=idle_gaps_ms,
            prefix_hit_rates=prefix_hit_rates,
            total_commands=total_commands,
            blended_commands=blended_commands,
            steps=steps,
            done_signaled=done_signaled,
            result_mode="async_m2",
            estop_halted=estop_halted,
            inference_failed=inference_failed,
            episode_over=episode_over,
        )

    # ------------------------------------------------------------------
    # Milestone 1 Baseline: Sequential Wait-Before-Infer Loop
    # ------------------------------------------------------------------

    async def _run_m1_sequential_episode(self, task_spec: TaskSpec) -> TaskEvalResult:
        """Run a full Milestone 1 sequential episode and return quantitative TaskEvalResult."""
        self._loop = asyncio.get_running_loop()
        self._interrupt_event = asyncio.Event()
        self._stop_requested = False
        with self._state_lock:
            self._flush_count = 0
            self._aborted_inferences = 0
            self._last_flush_event = None
            self._pending_trigger = None
            self._active_cmd = None

        self.context_manager.reset(task_spec.instruction, self.config.primitives_doc)

        timeout_s = min(float(task_spec.timeout_s), float(self.config.timeout_s))
        episode_start_t = time.monotonic()
        episode_deadline = episode_start_t + timeout_s

        idle_gaps_ms: list[float] = []
        prefix_hit_rates: list[float] = []
        total_commands = 0
        blended_commands = 0
        last_motion_end_ns: Optional[int] = None
        trigger_reason: TriggerReason = "initial"
        done_signaled = False
        estop_halted = False
        episode_over = False
        inference_failed = False
        consecutive_infer_errors = 0
        steps = 0

        self._record(
            "scheduler",
            "episode_start",
            self.flush_guard.epoch_id,
            {
                "task_id": task_spec.task_id,
                "mode": self.config.mode,
                "static_prefix_hash": self.context_manager.get_static_prefix_hash(),
            },
        )

        try:
            while not self._stop_requested and steps < self.config.max_steps:
                if time.monotonic() >= episode_deadline:
                    self._record(
                        "scheduler",
                        "episode_timeout",
                        self.flush_guard.epoch_id,
                        {"elapsed_s": round(time.monotonic() - episode_start_t, 3)},
                    )
                    break

                cur_state = self.hal.get_state()
                if self._is_estop_active(cur_state):
                    estop_halted = True
                    with self._state_lock:
                        last_evt = self._last_flush_event
                    self._record(
                        "scheduler",
                        "episode_halted_estop",
                        self.flush_guard.epoch_id,
                        {"reason": last_evt.reason if last_evt is not None else "estop_latched"},
                    )
                    break

                goal_ok, _ = self.hal.check_goal()
                if goal_ok:
                    break

                if self._is_episode_over():
                    episode_over = True
                    self._record(
                        "scheduler",
                        "episode_over",
                        self.flush_guard.epoch_id,
                        {"mode": "m1_sequential"},
                    )
                    break

                steps += 1
                with self._state_lock:
                    if self._pending_trigger is not None:
                        trigger_reason = self._pending_trigger
                        self._pending_trigger = None
                self._interrupt_event.clear()

                # 1. Capture atomic time-aligned snapshot on current epoch.
                epoch_id = self.flush_guard.epoch_id
                snapshot = self.perception.get_snapshot(epoch_id=epoch_id)
                self._record(
                    "snapshot",
                    "captured",
                    epoch_id,
                    {
                        "trigger": trigger_reason,
                        "max_skew_ms": snapshot.max_skew_ms,
                        "num_objects": len(snapshot.scene_objects),
                    },
                )

                # 2. Build 3-section KV-cache-friendly messages & track prefix reuse.
                messages = self.context_manager.build_messages(snapshot, trigger_reason=trigger_reason)
                if isinstance(self.context_manager, ThreeSectionContextManager):
                    hit_rate = self.context_manager.estimate_prefix_cache_hit_rate(messages)
                    if steps > 1:
                        prefix_hit_rates.append(hit_rate)

                # 3. Preemptable async inference (with safe non-cancel exception handling).
                req_id = make_id("req")
                self._record(
                    "inference",
                    "started",
                    epoch_id,
                    {"request_id": req_id, "trigger": trigger_reason},
                )
                try:
                    resp = await self.inference_client.generate(
                        messages,
                        epoch_id=epoch_id,
                        request_id=req_id,
                        snapshot=snapshot,
                        task_instruction=task_spec.instruction,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    consecutive_infer_errors += 1
                    self._record(
                        "inference",
                        "error",
                        epoch_id,
                        {
                            "request_id": req_id,
                            "error_type": type(exc).__name__,
                            "error": str(exc)[:240],
                            "consecutive": consecutive_infer_errors,
                        },
                    )
                    if consecutive_infer_errors >= self.config.max_consecutive_inference_errors:
                        inference_failed = True
                        err_reason = f"inference_error:{type(exc).__name__}"
                        self.flush_guard.trigger_flush(
                            "L1_SOFT_HOLD",
                            err_reason,
                            self.hal.get_state(),
                        )
                        self._ensure_soft_hold(err_reason)
                        break
                    await self._interruptible_sleep(self.config.inference_error_backoff_s)
                    trigger_reason = "recovery"
                    continue

                consecutive_infer_errors = 0
                self._record(
                    "inference",
                    "finished",
                    epoch_id,
                    {
                        "request_id": req_id,
                        "aborted": resp.aborted,
                        "abort_reason": resp.abort_reason,
                        "latency_ms": round(resp.latency_ms, 2),
                        "ttft_ms": round(resp.ttft_ms, 2),
                        "cached_tokens": resp.cached_tokens,
                        "prompt_tokens": resp.prompt_tokens,
                        "num_commands": len(resp.commands),
                    },
                )
                self._record_real_vllm_usage(resp)

                if self._is_estop_active():
                    estop_halted = True
                    with self._state_lock:
                        last_evt = self._last_flush_event
                    self._record(
                        "scheduler",
                        "episode_halted_estop",
                        self.flush_guard.epoch_id,
                        {"reason": last_evt.reason if last_evt is not None else "estop_latched"},
                    )
                    break

                if resp.aborted:
                    with self._state_lock:
                        self._aborted_inferences += 1
                        trigger_reason = self._pending_trigger or "interrupt_flush"
                        self._pending_trigger = None
                    continue

                if not resp.commands:
                    await asyncio.sleep(self.config.poll_interval_ms / 1000.0)
                    trigger_reason = "recovery"
                    continue

                # 4. Validate and execute emitted primitive(s).
                for cmd_idx, cmd in enumerate(resp.commands):
                    if self._is_estop_active():
                        estop_halted = True
                        with self._state_lock:
                            last_evt = self._last_flush_event
                        self._record(
                            "scheduler",
                            "episode_halted_estop",
                            self.flush_guard.epoch_id,
                            {"reason": last_evt.reason if last_evt is not None else "estop_latched"},
                        )
                        break

                    if self._is_episode_over():
                        episode_over = True
                        self._record(
                            "scheduler",
                            "episode_over",
                            self.flush_guard.epoch_id,
                            {"mode": "m1_sequential"},
                        )
                        break

                    if cmd.name == "done":
                        done_signaled = True
                        self._record(
                            "execution",
                            "done_signaled",
                            cmd.epoch_id,
                            {"cmd_id": cmd.cmd_id, "args": cmd.args},
                        )
                        break

                    if cmd.name == "keep_going":
                        self._record(
                            "execution",
                            "keep_going",
                            cmd.epoch_id,
                            {"cmd_id": cmd.cmd_id},
                        )
                        trigger_reason = "motion_complete"
                        continue

                    if cmd.name == "wait":
                        wait_s = float(
                            cmd.args.get(
                                "duration_s",
                                float(cmd.args.get("duration_ms", 150.0)) / 1000.0,
                            )
                        )
                        self._record(
                            "execution",
                            "wait",
                            cmd.epoch_id,
                            {"cmd_id": cmd.cmd_id, "duration_s": round(wait_s, 3)},
                        )
                        await self._interruptible_sleep(min(0.5, max(0.02, wait_s)))
                        trigger_reason = "recovery"
                        continue

                    state = self.hal.get_state()
                    ok, reason = self.flush_guard.validate_command(cmd, state)
                    if not ok:
                        self._record(
                            "execution",
                            "rejected",
                            self.flush_guard.epoch_id,
                            {
                                "cmd_id": cmd.cmd_id,
                                "cmd_epoch": cmd.epoch_id,
                                "reason": reason,
                            },
                        )
                        trigger_reason = "interrupt_flush"
                        break

                    # Measure robot idle gap between previous motion settle and this dispatch.
                    dispatch_ns = now_ns()
                    started_holding = (
                        cmd.name in _TRANSPORT_PRIMITIVES and bool(state.is_holding_object)
                    )
                    self.context_manager.record_command_dispatched(cmd)
                    self._set_active_cmd(cmd)
                    dispatch_res = self.hal.send_motion(cmd)
                    eff_dispatch_ns = (
                        dispatch_res.monotonic_ns
                        if (dispatch_res.monotonic_ns > 0 and (last_motion_end_ns is None or dispatch_res.monotonic_ns >= last_motion_end_ns))
                        else dispatch_ns
                    )
                    if last_motion_end_ns is not None:
                        gap_ms = max(0.0, (eff_dispatch_ns - last_motion_end_ns) / 1e6)
                        idle_gaps_ms.append(round(gap_ms, 2))
                    total_commands += 1
                    if dispatch_res.status == "blended":
                        blended_commands += 1

                    self._record(
                        "execution",
                        "dispatched",
                        cmd.epoch_id,
                        {
                            "cmd_id": cmd.cmd_id,
                            "name": cmd.name,
                            "tier": cmd.tier,
                            "status": dispatch_res.status,
                        },
                    )

                    # Milestone 1 baseline: wait asynchronously for motion settle.
                    settle_res, was_flushed = await self._wait_for_motion_settle(
                        cmd=cmd,
                        dispatch_result=dispatch_res,
                        timeout_s=min(
                            self.config.motion_timeout_s,
                            max(0.5, episode_deadline - time.monotonic()),
                        ),
                        started_holding=started_holding,
                    )
                    self._set_active_cmd(None)

                    if self._is_estop_active():
                        estop_halted = True
                        with self._state_lock:
                            last_evt = self._last_flush_event
                        self._record(
                            "scheduler",
                            "episode_halted_estop",
                            self.flush_guard.epoch_id,
                            {"reason": last_evt.reason if last_evt is not None else "estop_latched"},
                        )
                        break

                    if was_flushed or settle_res.status == "aborted":
                        with self._state_lock:
                            trigger_reason = self._pending_trigger or "interrupt_flush"
                            self._pending_trigger = None
                        last_motion_end_ns = (
                            settle_res.monotonic_ns if settle_res.monotonic_ns > 0 else now_ns()
                        )
                        self._record("execution", "settled", cmd.epoch_id, settle_res.to_dict())
                        break

                    self.context_manager.record_command_settled(settle_res)
                    last_motion_end_ns = (
                        settle_res.monotonic_ns if settle_res.monotonic_ns > 0 else now_ns()
                    )
                    trigger_reason = "motion_complete"
                    self._record(
                        "execution",
                        "settled",
                        cmd.epoch_id,
                        settle_res.to_dict(),
                    )

                    if self._is_episode_over():
                        episode_over = True
                        self._record(
                            "scheduler",
                            "episode_over",
                            self.flush_guard.epoch_id,
                            {"mode": "m1_sequential"},
                        )
                        break

                    # Failed-grasp queue purge: never execute remaining transport/release on empty hand!
                    remaining_cmds = resp.commands[cmd_idx + 1 :]
                    if cmd.name == "grasp" and remaining_cmds:
                        post_grasp_state = self.hal.get_state()
                        if not post_grasp_state.is_holding_object:
                            dropped_ids = [c.cmd_id for c in remaining_cmds]
                            self._record(
                                "scheduler",
                                "speculative_discarded",
                                self.flush_guard.epoch_id,
                                {"cmd_ids": dropped_ids, "reason": "grasp_not_holding"},
                            )
                            trigger_reason = "recovery"
                            break

                if done_signaled or estop_halted or episode_over:
                    break
        finally:
            self._set_active_cmd(None)
            if self._bg_tasks:
                pending_bg = [t for t in list(self._bg_tasks) if not t.done()]
                if pending_bg:
                    await asyncio.gather(*pending_bg, return_exceptions=True)

        return self._finalize_eval_result(
            task_spec=task_spec,
            episode_start_t=episode_start_t,
            idle_gaps_ms=idle_gaps_ms,
            prefix_hit_rates=prefix_hit_rates,
            total_commands=total_commands,
            blended_commands=blended_commands,
            steps=steps,
            done_signaled=done_signaled,
            result_mode="async_m1",
            estop_halted=estop_halted,
            inference_failed=inference_failed,
            episode_over=episode_over,
        )

    def _record_real_vllm_usage(self, resp: InferenceResponse) -> None:
        """Record real server-reported vLLM `prompt_tokens` & `cached_tokens` when available."""
        if (
            not resp.aborted
            and resp.prompt_tokens > 0
            and isinstance(self.context_manager, ThreeSectionContextManager)
            and isinstance(self.inference_client, PreemptableVLLMClient)
        ):
            self.context_manager.record_vllm_usage(resp.prompt_tokens, resp.cached_tokens)

    def _finalize_eval_result(
        self,
        *,
        task_spec: TaskSpec,
        episode_start_t: float,
        idle_gaps_ms: list[float],
        prefix_hit_rates: list[float],
        total_commands: int,
        blended_commands: int,
        steps: int,
        done_signaled: bool,
        result_mode: Literal["sync", "sync_fair", "async_m1", "async_m2"],
        estop_halted: bool = False,
        inference_failed: bool = False,
        episode_over: bool = False,
    ) -> TaskEvalResult:
        wall_time_s = round(time.monotonic() - episode_start_t, 4)
        goal_ok, goal_details = self.hal.check_goal()
        ep_over = bool(episode_over) or self._is_episode_over()
        mean_gap = round(sum(idle_gaps_ms) / len(idle_gaps_ms), 2) if idle_gaps_ms else 0.0
        max_gap = round(max(idle_gaps_ms), 2) if idle_gaps_ms else 0.0
        real_hit_rate = (
            self.context_manager.get_real_prefix_cache_hit_rate()
            if isinstance(self.context_manager, ThreeSectionContextManager)
            else None
        )
        if real_hit_rate is not None:
            mean_hit_rate = real_hit_rate
        elif prefix_hit_rates:
            mean_hit_rate = round(sum(prefix_hit_rates) / len(prefix_hit_rates), 4)
        elif isinstance(self.context_manager, ThreeSectionContextManager):
            mean_hit_rate = self.context_manager.get_mean_prefix_cache_hit_rate()
        else:
            mean_hit_rate = 0.0
        with self._state_lock:
            flush_count = self._flush_count
            aborted_inferences = self._aborted_inferences

        eval_result = TaskEvalResult(
            task_id=task_spec.task_id,
            mode=result_mode,
            success=bool(goal_ok) and not estop_halted,
            wall_time_s=wall_time_s,
            mean_idle_gap_ms=mean_gap,
            max_idle_gap_ms=max_gap,
            idle_gaps_ms=idle_gaps_ms,
            total_commands=total_commands,
            blended_commands=blended_commands,
            flush_count=flush_count,
            aborted_inferences=aborted_inferences,
            prefix_cache_hit_rate=mean_hit_rate,
            details={
                "steps": steps,
                "done_signaled": done_signaled,
                "estop_latched": bool(estop_halted),
                "episode_over": ep_over,
                "inference_failed": bool(inference_failed),
                "goal_details": goal_details,
                "ema_infer_ms": self.inference_client.get_ema_latency_ms(),
            },
        )
        self._record(
            "scheduler",
            "episode_end",
            self.flush_guard.epoch_id,
            {
                "success": eval_result.success,
                "wall_time_s": eval_result.wall_time_s,
                "total_commands": eval_result.total_commands,
                "blended_commands": eval_result.blended_commands,
                "mean_idle_gap_ms": eval_result.mean_idle_gap_ms,
                "flush_count": eval_result.flush_count,
                "aborted_inferences": eval_result.aborted_inferences,
                "prefix_cache_hit_rate": eval_result.prefix_cache_hit_rate,
                "estop_latched": bool(estop_halted),
                "episode_over": ep_over,
                "inference_failed": bool(inference_failed),
            },
        )
        return eval_result

    async def _wait_for_motion_settle(
        self,
        *,
        cmd: ActionCommand,
        dispatch_result: CommandResult,
        timeout_s: float,
        started_holding: bool = False,
    ) -> tuple[CommandResult, bool]:
        """Wait asynchronously until motion finishes or is aborted by a flush."""
        if dispatch_result.status in (
            "completed",
            "noop",
            "aborted",
            "rejected_stale_epoch",
            "rejected_barrier",
        ):
            return dispatch_result, dispatch_result.status == "aborted"

        start_t = time.monotonic()
        deadline = start_t + max(0.05, timeout_s)
        poll_s = self.config.poll_interval_ms / 1000.0

        while True:
            state = self.hal.get_state()
            elapsed_ms = (time.monotonic() - start_t) * 1000.0

            if self._is_estop_active(state):
                return (
                    CommandResult(
                        cmd_id=cmd.cmd_id,
                        epoch_id=cmd.epoch_id,
                        status="aborted",
                        message="estop_latched_during_motion",
                        actual_eef_pose=list(state.eef_pose),
                        duration_ms=elapsed_ms,
                    ),
                    True,
                )

            if self.flush_guard.epoch_id != cmd.epoch_id:
                return (
                    CommandResult(
                        cmd_id=cmd.cmd_id,
                        epoch_id=cmd.epoch_id,
                        status="aborted",
                        message="epoch_bumped_during_motion",
                        actual_eef_pose=list(state.eef_pose),
                        duration_ms=elapsed_ms,
                    ),
                    True,
                )

            flush_evt = self.flush_guard.check_safety(state, active_cmd=cmd)
            if flush_evt is not None:
                return (
                    CommandResult(
                        cmd_id=cmd.cmd_id,
                        epoch_id=cmd.epoch_id,
                        status="aborted",
                        message=f"safety_flush:{flush_evt.reason}",
                        actual_eef_pose=list(state.eef_pose),
                        duration_ms=elapsed_ms,
                    ),
                    True,
                )

            inflight = state.in_flight_cmd
            if (
                started_holding
                and cmd.name not in ("release", "place_on")
                and inflight is not None
                and inflight.cmd_id == cmd.cmd_id
                and not state.is_holding_object
            ):
                self.flush_guard.trigger_flush(
                    "L1_SOFT_HOLD",
                    "object_dropped_mid_transport",
                    state,
                    aborted_cmd_ids=[cmd.cmd_id],
                )
                self._ensure_soft_hold("object_dropped_mid_transport")
                return (
                    CommandResult(
                        cmd_id=cmd.cmd_id,
                        epoch_id=cmd.epoch_id,
                        status="aborted",
                        message="object_dropped_mid_transport",
                        actual_eef_pose=list(state.eef_pose),
                        duration_ms=elapsed_ms,
                    ),
                    True,
                )

            if inflight is None or inflight.cmd_id != cmd.cmd_id:
                res = await asyncio.to_thread(self.hal.wait_for_cmd, cmd.cmd_id, 0.2)
                if res.duration_ms <= 0.0:
                    res = CommandResult(
                        cmd_id=res.cmd_id,
                        epoch_id=cmd.epoch_id,
                        status=res.status,
                        message=res.message,
                        actual_eef_pose=res.actual_eef_pose or list(state.eef_pose),
                        duration_ms=elapsed_ms,
                        monotonic_ns=res.monotonic_ns if res.monotonic_ns > 0 else now_ns(),
                    )
                return res, (res.status == "aborted" or self.flush_guard.epoch_id != cmd.epoch_id)

            if self._is_episode_over():
                return (
                    CommandResult(
                        cmd_id=cmd.cmd_id,
                        epoch_id=cmd.epoch_id,
                        status="aborted",
                        message="episode_over",
                        actual_eef_pose=list(state.eef_pose),
                        duration_ms=elapsed_ms,
                    ),
                    True,
                )

            if time.monotonic() >= deadline or self._stop_requested:
                return (
                    CommandResult(
                        cmd_id=cmd.cmd_id,
                        epoch_id=cmd.epoch_id,
                        status="aborted",
                        message="motion_wait_timeout",
                        actual_eef_pose=list(state.eef_pose),
                        duration_ms=elapsed_ms,
                    ),
                    False,
                )

            await self._interruptible_sleep(poll_s)

    async def _interruptible_sleep(self, duration_s: float) -> None:
        if self._interrupt_event is None:
            await asyncio.sleep(duration_s)
            return
        try:
            await asyncio.wait_for(self._interrupt_event.wait(), timeout=duration_s)
        except asyncio.TimeoutError:
            pass

    def _record(
        self,
        stream: Literal[
            "perception",
            "inference",
            "flush",
            "execution",
            "snapshot",
            "scheduler",
            "fault",
        ],
        event_type: str,
        epoch_id: int,
        payload: dict[str, object],
    ) -> None:
        if self.recorder is not None:
            self.recorder.record(stream, event_type, epoch_id, payload)
