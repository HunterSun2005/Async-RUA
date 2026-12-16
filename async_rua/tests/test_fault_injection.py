"""Destructive live fault-injection stress tests for Async-RUA v1.1 (10 scenarios).

Runs all 10 fault scenarios LIVE against the full real-time stack:
- Real 250 Hz `MuJoCoWallClockHAL` (unified standard trapezoid physics + HAL epoch guard)
- Real EGL RGB-D `PerceptionDaemon` (with live `epoch_provider`)
- `EpochFlushGuard` (100 Hz watchdog with `active_cmd_provider` + non-downgradable L3)
- `ThreeSectionContextManager`
- `SimulatedPreemptableLLMClient` & real HTTP/SSE `PreemptableVLLMClient`
- `AsyncScheduler(mode="m2_lookahead")`
- `TimelineRecorder` + `TimelineReplayer` (writing real `.jsonl` logs into `tmp_path`)
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from aiohttp import web

os.environ.setdefault("MUJOCO_GL", "egl")

from async_rua.context_manager import ThreeSectionContextManager
from async_rua.contracts import ActionCommand, FlushEvent, SceneObject, TaskSpec, make_id
from async_rua.flush_guard import EpochFlushGuard
from async_rua.perception_daemon import PerceptionConfig, PerceptionDaemon
from async_rua.primitives import render_primitives_doc
from async_rua.recorder import CORE_STREAMS, TimelineRecorder, TimelineReplayer
from async_rua.scheduler import (
    AsyncScheduler,
    PreemptableVLLMClient,
    SchedulerConfig,
    SimulatedPreemptableLLMClient,
)
from async_rua.sim_wallclock import MuJoCoWallClockHAL, get_task_by_id


@dataclass
class _LiveStack:
    task: TaskSpec
    jsonl_path: Path
    hal: MuJoCoWallClockHAL
    recorder: TimelineRecorder
    guard: EpochFlushGuard
    perception: PerceptionDaemon
    ctx: ThreeSectionContextManager
    client: Any
    scheduler: AsyncScheduler


@asynccontextmanager
async def _live_m2_stack(
    jsonl_path: Path,
    *,
    task_id: str = "pick_red_cube_to_blue_zone",
    episode_tag: str = "fault",
    auto_register_perception: bool = True,
    auto_register_flush: bool = True,
    target_moved_flush_m: float = 0.02,
    start_watchdog: bool = True,
    watchdog_hz: float = 100.0,
    timeout_s: float = 35.0,
    use_standard_trapezoid: bool = True,
    default_l2_force_limit_n: float = 8.0,
    l3_force_limit_n: float = 25.0,
    inference_client: Optional[Any] = None,
    max_consecutive_inference_errors: int = 3,
    inference_error_backoff_s: float = 0.2,
    seed: int = 0,
) -> AsyncIterator[_LiveStack]:
    """Spin up and cleanly tear down the full live Async-RUA v1.1 M2 stack."""
    task = get_task_by_id(task_id, seed=seed)
    expected_labels = [str(o["label"]) for o in task.objects]

    hal = MuJoCoWallClockHAL(
        task_spec=task,
        use_standard_trapezoid=use_standard_trapezoid,
    )
    recorder = TimelineRecorder(
        output_path=jsonl_path,
        episode_id=f"{episode_tag}_{task_id}",
        metadata={"task_id": task_id, "mode": "async_m2", "scenario": episode_tag},
        flush_every=16,
    )
    guard = EpochFlushGuard(
        hal=hal,
        recorder=recorder,
        default_l2_force_limit_n=default_l2_force_limit_n,
        l3_force_limit_n=l3_force_limit_n,
    )
    perception = PerceptionDaemon(
        hal,
        config=PerceptionConfig(
            rate_hz=20.0,
            segmenter_backend="color_depth",
            target_moved_threshold_m=target_moved_flush_m,
            seed=seed,
        ),
        expected_labels=expected_labels,
        recorder=recorder,
        epoch_provider=lambda: guard.epoch_id,
    )
    ctx = ThreeSectionContextManager(include_images=True)
    owns_client = inference_client is None
    client: Any = (
        inference_client
        if inference_client is not None
        else SimulatedPreemptableLLMClient(
            prefill_hit_ms=80.0,
            prefill_miss_ms=220.0,
            decode_ms=200.0,
            jitter_ms=15.0,
            seed=seed,
        )
    )
    sched_cfg = SchedulerConfig(
        mode="m2_lookahead",
        primitives_doc=render_primitives_doc(),
        lookahead_margin_ms=80.0,
        heartbeat_interval_ms=1000.0,
        max_steps=80,
        timeout_s=timeout_s,
        target_moved_flush_m=target_moved_flush_m,
        auto_register_flush=auto_register_flush,
        auto_register_perception=auto_register_perception,
        max_consecutive_inference_errors=max_consecutive_inference_errors,
        inference_error_backoff_s=inference_error_backoff_s,
    )
    scheduler = AsyncScheduler(
        hal=hal,
        perception=perception,
        flush_guard=guard,
        context_manager=ctx,
        inference_client=client,
        recorder=recorder,
        config=sched_cfg,
    )

    hal.start()
    perception.start()
    if start_watchdog:
        guard.start_watchdog(
            poll_hz=watchdog_hz,
            active_cmd_provider=scheduler.get_active_cmd,
        )
    try:
        # Allow persistent 3D perception daemon to acquire its initial scene table cleanly.
        await asyncio.sleep(0.22)
        yield _LiveStack(
            task=task,
            jsonl_path=jsonl_path,
            hal=hal,
            recorder=recorder,
            guard=guard,
            perception=perception,
            ctx=ctx,
            client=client,
            scheduler=scheduler,
        )
    finally:
        guard.stop_watchdog()
        perception.close()
        if owns_client and hasattr(client, "close"):
            close_res = client.close()
            if asyncio.iscoroutine(close_res):
                await close_res
        hal.stop()
        recorder.flush()
        recorder.close()


def _find_object_by_label(objects: list[SceneObject], label: str) -> Optional[SceneObject]:
    for obj in objects:
        if obj.label == label:
            return obj
    return None


def _assert_zero_ghost_executions(replayer: TimelineReplayer) -> None:
    """Assert that after every recorded flush timestamp, zero commands with epoch_id <= old_epoch were dispatched."""
    flush_events = replayer.get_flush_events()
    dispatched_exec = [
        e for e in replayer.get_stream("execution") if e.event_type == "dispatched"
    ]
    for f_evt in flush_events:
        old_epoch = int(f_evt.payload.get("old_epoch", max(0, f_evt.epoch_id - 1)))
        t_flush = f_evt.monotonic_ns
        ghosts = [
            e
            for e in dispatched_exec
            if e.monotonic_ns > t_flush and e.epoch_id <= old_epoch
        ]
        assert ghosts == [], (
            f"Ghost execution detected after flush at {t_flush} "
            f"(old_epoch={old_epoch}): {[g.to_dict() for g in ghosts]}"
        )


def _assert_four_stream_replay_complete(
    jsonl_path: Path, *, require_nonempty_core: bool = True
) -> tuple[TimelineReplayer, dict[str, Any]]:
    """Verify full 4-stream reconstruction and TimelineReplayer completeness."""
    assert jsonl_path.exists(), f"Missing recorded timeline: {jsonl_path}"
    replayer = TimelineReplayer(jsonl_path)
    four = replayer.reconstruct_four_timelines()
    assert tuple(four.keys()) == CORE_STREAMS
    if require_nonempty_core:
        for stream_name in CORE_STREAMS:
            assert len(four[stream_name]) > 0, (
                f"Expected non-empty {stream_name!r} stream in {jsonl_path}"
            )
    report = replayer.verify_replay_completeness()
    assert report["complete"] is True, (
        f"TimelineReplayer.verify_replay_completeness() failed for {jsonl_path}: {report}"
    )
    return replayer, report


# ======================================================================
# Fault Test 1: Mid-Approach Object Teleport -> L1 Soft Hold & Zero Ghosts
# ======================================================================


def test_object_teleport(tmp_path: Path) -> None:
    asyncio.run(_run_test_object_teleport(tmp_path))


async def _run_test_object_teleport(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "fault_object_teleport.jsonl"
    injected_pos: Optional[tuple[float, float, float]] = None
    inject_progress: float = 0.0
    inject_rem_ms: float = 0.0
    initial_prefix_hash: str = ""
    flush_events_seen: list[FlushEvent] = []
    ghosts_at_flush: list[bool] = []

    async with _live_m2_stack(
        jsonl_path,
        task_id="pick_red_cube_to_blue_zone",
        episode_tag="object_teleport",
        auto_register_perception=True,
        auto_register_flush=True,
        target_moved_flush_m=0.02,
        start_watchdog=True,
        watchdog_hz=100.0,
    ) as stack:
        def _record_flush(evt: FlushEvent) -> None:
            flush_events_seen.append(evt)
            ghosts_at_flush.append(stack.ctx.has_pending_ghosts())

        stack.guard.on_flush(_record_flush)

        async def _monitor_and_teleport() -> None:
            nonlocal injected_pos, inject_progress, inject_rem_ms, initial_prefix_hash
            deadline = time.monotonic() + 18.0
            while time.monotonic() < deadline:
                if not initial_prefix_hash:
                    h = stack.ctx.get_static_prefix_hash()
                    if h:
                        initial_prefix_hash = h
                st = stack.hal.get_state()
                inflight = st.in_flight_cmd
                if (
                    injected_pos is None
                    and inflight is not None
                    and inflight.tier == "T1_BLENDABLE"
                    and not st.is_holding_object
                    and (inflight.progress >= 0.62 or inflight.remaining_time_ms <= 360.0)
                ):
                    inject_progress = float(inflight.progress)
                    inject_rem_ms = float(inflight.remaining_time_ms)
                    injected_pos = stack.hal.inject_object_teleport(
                        "red_cube", (0.0, 0.055, 0.0)
                    )
                    stack.recorder.record(
                        "fault",
                        "object_teleport_injected",
                        stack.guard.epoch_id,
                        {
                            "label": "red_cube",
                            "delta_xyz": [0.0, 0.055, 0.0],
                            "new_pos": [round(v, 4) for v in injected_pos],
                            "inflight_cmd_id": inflight.cmd_id,
                            "inflight_progress": round(inject_progress, 3),
                            "inflight_remaining_ms": round(inject_rem_ms, 1),
                        },
                    )
                    return
                await asyncio.sleep(0.01)

        ep_task = asyncio.create_task(stack.scheduler.run_episode(stack.task))
        mon_task = asyncio.create_task(_monitor_and_teleport())
        try:
            result = await ep_task
        finally:
            if not mon_task.done():
                mon_task.cancel()
                try:
                    await mon_task
                except asyncio.CancelledError:
                    pass

        final_epoch = stack.guard.epoch_id
        has_ghosts = stack.ctx.has_pending_ghosts()
        rcr_lines = stack.ctx.get_rcr_lines()
        final_prefix_hash = stack.ctx.get_static_prefix_hash()

    assert injected_pos is not None, "Failed to inject mid-approach object teleport"
    assert initial_prefix_hash != "", "Failed to capture initial static prefix hash"
    assert result.flush_count >= 1, f"Expected L1 flush_count >= 1, got {result.flush_count}"
    assert final_epoch > 1, f"Expected epoch_id > 1 after teleport flush, got {final_epoch}"
    assert any(e.level == "L1_SOFT_HOLD" for e in flush_events_seen), (
        f"Expected L1_SOFT_HOLD in guard flush history, got {[e.level for e in flush_events_seen]}"
    )

    assert ghosts_at_flush and all(g is False for g in ghosts_at_flush), (
        f"Pending ghost commands remained immediately after L1 flush: {ghosts_at_flush}"
    )
    assert has_ghosts is False, "Pending ghost commands remained in context manager at episode end"
    assert any("ABORTED_BY_FLUSH" in ln and "L1_SOFT_HOLD" in ln for ln in rcr_lines), (
        f"Expected ABORTED_BY_FLUSH(L1_SOFT_HOLD) in RCR lines, got: {rcr_lines}"
    )
    assert final_prefix_hash == initial_prefix_hash, (
        "Section 1 static prefix hash mutated across teleport flush!"
    )
    assert result.success is True, f"Episode failed to recover after teleport: {result.to_dict()}"

    replayer, comp = _assert_four_stream_replay_complete(jsonl_path)
    recorded_flushes = replayer.get_flush_events()
    assert any(e.payload.get("level") == "L1_SOFT_HOLD" for e in recorded_flushes), (
        f"Expected L1_SOFT_HOLD recorded on 'flush' stream, got {[e.to_dict() for e in recorded_flushes]}"
    )
    _assert_zero_ghost_executions(replayer)

    print(
        f"\n[test_object_teleport] PASS | success={result.success} "
        f"wall={result.wall_time_s:.2f}s | inject_prog={inject_progress:.2f} "
        f"rem={inject_rem_ms:.1f}ms | new_pos={tuple(round(v, 4) for v in injected_pos)} | "
        f"flushes={result.flush_count} final_epoch={final_epoch} "
        f"aborted_inf={result.aborted_inferences} | "
        f"overlap_inf={comp['inference_overlapped_with_execution_count']} "
        f"events={comp['total_events']}"
    )


# ======================================================================
# Fault Test 2: Collision Force Spike -> Watchdog L2 Compliant Retract
# ======================================================================


def test_force_spike(tmp_path: Path) -> None:
    asyncio.run(_run_test_force_spike(tmp_path))


async def _run_test_force_spike(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "fault_force_spike.jsonl"
    spike_injected = False
    spike_cmd_id = ""
    flush_events_seen: list[FlushEvent] = []
    ghosts_at_flush: list[bool] = []

    async with _live_m2_stack(
        jsonl_path,
        task_id="pick_red_cube_to_blue_zone",
        episode_tag="force_spike",
        auto_register_perception=True,
        auto_register_flush=True,
        target_moved_flush_m=0.02,
        start_watchdog=True,
        watchdog_hz=100.0,
    ) as stack:
        def _record_flush(evt: FlushEvent) -> None:
            flush_events_seen.append(evt)
            ghosts_at_flush.append(stack.ctx.has_pending_ghosts())

        stack.guard.on_flush(_record_flush)

        async def _monitor_and_inject_force() -> None:
            nonlocal spike_injected, spike_cmd_id
            deadline = time.monotonic() + 18.0
            while time.monotonic() < deadline:
                st = stack.hal.get_state()
                inflight = st.in_flight_cmd
                if (
                    not spike_injected
                    and inflight is not None
                    and inflight.tier == "T1_BLENDABLE"
                    and inflight.progress >= 0.25
                ):
                    spike_cmd_id = inflight.cmd_id
                    stack.hal.inject_force_spike(
                        [0.0, 0.0, 10.5, 0.0, 0.0, 0.0], duration_ms=450.0
                    )
                    spike_injected = True
                    stack.recorder.record(
                        "fault",
                        "force_spike_injected",
                        stack.guard.epoch_id,
                        {
                            "wrench_6d": [0.0, 0.0, 10.5, 0.0, 0.0, 0.0],
                            "duration_ms": 450.0,
                            "inflight_cmd_id": spike_cmd_id,
                            "inflight_progress": round(float(inflight.progress), 3),
                        },
                    )
                    return
                await asyncio.sleep(0.01)

        ep_task = asyncio.create_task(stack.scheduler.run_episode(stack.task))
        mon_task = asyncio.create_task(_monitor_and_inject_force())
        try:
            result = await ep_task
        finally:
            if not mon_task.done():
                mon_task.cancel()
                try:
                    await mon_task
                except asyncio.CancelledError:
                    pass

        final_epoch = stack.guard.epoch_id
        estop_latched = stack.guard.estop_latched
        has_ghosts = stack.ctx.has_pending_ghosts()
        rcr_lines = stack.ctx.get_rcr_lines()

    assert spike_injected is True, "Failed to inject force spike during active T1 motion"
    assert final_epoch > 1, f"Expected epoch bump after L2 force spike, got {final_epoch}"
    assert estop_latched is False, "10.5 N spike should trigger L2_COMPLIANT_ABORT, not L3 e-stop"

    l2_events = [e for e in flush_events_seen if e.level == "L2_COMPLIANT_ABORT"]
    assert len(l2_events) >= 1, (
        f"Expected L2_COMPLIANT_ABORT flush event, got {[e.level for e in flush_events_seen]}"
    )

    max_captured_force_n = 0.0
    for evt in l2_events:
        if evt.contact_wrench_6d is not None and len(evt.contact_wrench_6d) >= 3:
            fx, fy, fz = evt.contact_wrench_6d[:3]
            max_captured_force_n = max(
                max_captured_force_n, math.sqrt(fx * fx + fy * fy + fz * fz)
            )
    assert max_captured_force_n >= 10.0, (
        f"Expected captured contact_wrench_6d norm >= 10.0 N in L2 FlushEvent, "
        f"got {max_captured_force_n:.2f} N"
    )

    assert ghosts_at_flush and all(g is False for g in ghosts_at_flush), (
        f"Pending ghost commands remained immediately after L2 flush: {ghosts_at_flush}"
    )
    assert has_ghosts is False, "Pending ghost commands remained in context manager at episode end"
    assert any("ABORTED_BY_FLUSH" in ln and "L2_COMPLIANT_ABORT" in ln for ln in rcr_lines), (
        f"Expected ABORTED_BY_FLUSH with L2_COMPLIANT_ABORT in RCR lines, got: {rcr_lines}"
    )
    assert result.success is True, f"Episode failed to recover after L2 retract: {result.to_dict()}"

    replayer, comp = _assert_four_stream_replay_complete(jsonl_path)
    recorded_flushes = replayer.get_flush_events()
    assert any(e.payload.get("level") == "L2_COMPLIANT_ABORT" for e in recorded_flushes), (
        f"Expected L2_COMPLIANT_ABORT on 'flush' stream, got {[e.to_dict() for e in recorded_flushes]}"
    )
    _assert_zero_ghost_executions(replayer)

    print(
        f"\n[test_force_spike] PASS | success={result.success} "
        f"wall={result.wall_time_s:.2f}s | spike_cmd={spike_cmd_id} | "
        f"captured_force={max_captured_force_n:.2f}N | flushes={result.flush_count} "
        f"final_epoch={final_epoch} aborted_inf={result.aborted_inferences} | "
        f"overlap_inf={comp['inference_overlapped_with_execution_count']} "
        f"events={comp['total_events']}"
    )


# ======================================================================
# Fault Test 3: Camera Blackout & Full Dual-Camera Occlusion -> Re-ID Continuity
# ======================================================================


def test_occlusion_reid(tmp_path: Path) -> None:
    asyncio.run(_run_test_occlusion_reid(tmp_path))


async def _run_test_occlusion_reid(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "fault_occlusion_reid.jsonl"
    initial_obj_id: Optional[str] = None
    occluded_ids: set[str] = set()
    post_occlusion_tracked_ids: set[str] = set()
    all_seen_red_ids: set[str] = set()
    max_force_during_occlusion: float = 0.0
    estop_during_occlusion: bool = False
    l2_or_l3_seen: list[str] = []

    async with _live_m2_stack(
        jsonl_path,
        task_id="pick_red_cube_to_blue_zone",
        episode_tag="occlusion_reid",
        auto_register_perception=True,
        auto_register_flush=True,
        target_moved_flush_m=0.02,
        start_watchdog=True,
        watchdog_hz=100.0,
    ) as stack:
        init_snap = stack.perception.get_snapshot(1)
        red_init = _find_object_by_label(init_snap.scene_objects, "red_cube")
        assert red_init is not None, (
            f"Expected red_cube in initial snapshot, saw {[o.label for o in init_snap.scene_objects]}"
        )
        assert red_init.status == "tracked", f"Expected initial red_cube tracked, got {red_init.status}"
        initial_obj_id = red_init.obj_id
        all_seen_red_ids.add(initial_obj_id)

        async def _inject_occlusions_and_poll() -> None:
            nonlocal max_force_during_occlusion, estop_during_occlusion
            await asyncio.sleep(0.15)

            # Part A: 0.5 s wrist camera blackout while agentview remains live.
            stack.hal.inject_camera_occlusion("wrist", 500.0)
            stack.recorder.record(
                "fault",
                "camera_occlusion_injected",
                stack.guard.epoch_id,
                {"cameras": ["wrist"], "duration_ms": 500.0, "phase": "part_a_wrist"},
            )
            t_end_a = time.monotonic() + 0.55
            while time.monotonic() < t_end_a:
                st = stack.hal.get_state()
                max_force_during_occlusion = max(max_force_during_occlusion, st.force_norm_n())
                if st.motion_mode == "estop":
                    estop_during_occlusion = True
                snap = stack.perception.get_snapshot(stack.guard.epoch_id)
                red = _find_object_by_label(snap.scene_objects, "red_cube")
                if red is not None:
                    all_seen_red_ids.add(red.obj_id)
                await asyncio.sleep(0.04)

            await asyncio.sleep(0.15)

            # Part B: 0.5 s full dual-camera occlusion (wrist + agentview).
            stack.hal.inject_camera_occlusion("wrist", 500.0)
            stack.hal.inject_camera_occlusion("agentview", 500.0)
            stack.recorder.record(
                "fault",
                "camera_occlusion_injected",
                stack.guard.epoch_id,
                {
                    "cameras": ["wrist", "agentview"],
                    "duration_ms": 500.0,
                    "phase": "part_b_dual",
                },
            )
            t_dual_end = time.monotonic() + 0.55
            while time.monotonic() < t_dual_end:
                st = stack.hal.get_state()
                max_force_during_occlusion = max(max_force_during_occlusion, st.force_norm_n())
                if st.motion_mode == "estop":
                    estop_during_occlusion = True
                snap = stack.perception.get_snapshot(stack.guard.epoch_id)
                red = _find_object_by_label(snap.scene_objects, "red_cube")
                if red is not None:
                    all_seen_red_ids.add(red.obj_id)
                    if red.status == "occluded":
                        occluded_ids.add(red.obj_id)
                await asyncio.sleep(0.04)

            # Post-occlusion recovery polling.
            t_post_end = time.monotonic() + 1.0
            while time.monotonic() < t_post_end:
                snap = stack.perception.get_snapshot(stack.guard.epoch_id)
                red = _find_object_by_label(snap.scene_objects, "red_cube")
                if red is not None:
                    all_seen_red_ids.add(red.obj_id)
                    if red.status == "tracked":
                        post_occlusion_tracked_ids.add(red.obj_id)
                        break
                await asyncio.sleep(0.04)

        ep_task = asyncio.create_task(stack.scheduler.run_episode(stack.task))
        mon_task = asyncio.create_task(_inject_occlusions_and_poll())
        try:
            result = await ep_task
            if not mon_task.done():
                await asyncio.wait_for(mon_task, timeout=2.0)
        finally:
            if not mon_task.done():
                mon_task.cancel()
                try:
                    await mon_task
                except asyncio.CancelledError:
                    pass

        estop_latched = stack.guard.estop_latched
        l2_or_l3_seen = [
            e.level
            for e in stack.guard.get_flush_history()
            if e.level in ("L2_COMPLIANT_ABORT", "L3_HARD_ESTOP")
        ]

    assert initial_obj_id is not None
    assert occluded_ids == {initial_obj_id}, (
        f"Expected red_cube status=='occluded' keeping exact obj_id={initial_obj_id!r}, "
        f"got occluded_ids={occluded_ids}"
    )
    assert post_occlusion_tracked_ids == {initial_obj_id}, (
        f"Expected red_cube to return to 'tracked' with exact obj_id={initial_obj_id!r}, "
        f"got post_occlusion_tracked_ids={post_occlusion_tracked_ids}"
    )
    assert all_seen_red_ids == {initial_obj_id}, (
        f"Detected ID jump for red_cube across occlusion: seen={all_seen_red_ids}, "
        f"expected={{{initial_obj_id!r}}}"
    )

    assert estop_during_occlusion is False and estop_latched is False
    assert l2_or_l3_seen == [], f"Unexpected collision/safety flush during occlusion: {l2_or_l3_seen}"
    assert max_force_during_occlusion < 8.0
    assert result.success is True, f"Episode failed after occlusion recovery: {result.to_dict()}"

    replayer, comp = _assert_four_stream_replay_complete(jsonl_path)
    perc_events = replayer.get_stream("perception")
    assert all(e.epoch_id > 0 for e in perc_events), "Expected live non-zero epoch_id on perception events"
    occ_events = [e for e in perc_events if e.event_type == "occlusion_detected"]
    assert len(occ_events) >= 2, (
        f"Expected 'occlusion_detected' events on 'perception' stream for wrist & agentview, "
        f"got {len(occ_events)}: {[e.to_dict() for e in occ_events]}"
    )

    print(
        f"\n[test_occlusion_reid] PASS | success={result.success} "
        f"wall={result.wall_time_s:.2f}s | initial_obj_id={initial_obj_id} "
        f"occluded_ids={occluded_ids} post_tracked_ids={post_occlusion_tracked_ids} | "
        f"occ_events={len(occ_events)} max_force_occ={max_force_during_occlusion:.2f}N | "
        f"overlap_inf={comp['inference_overlapped_with_execution_count']} "
        f"events={comp['total_events']}"
    )


# ======================================================================
# Fault Test 4: 1.5 s LLM Stall -> Bounded Safe Settle & Clean Resume
# ======================================================================


def test_llm_stall(tmp_path: Path) -> None:
    asyncio.run(_run_test_llm_stall(tmp_path))


async def _run_test_llm_stall(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "fault_llm_stall.jsonl"
    stall_injected = False
    first_cmd_id = ""
    workspace_violations: list[tuple[float, float, float]] = []
    estop_seen = False
    settled_speed_samples: list[float] = []
    stall_idle_observed = False

    async with _live_m2_stack(
        jsonl_path,
        task_id="pick_red_cube_to_blue_zone",
        episode_tag="llm_stall",
        auto_register_perception=True,
        auto_register_flush=True,
        target_moved_flush_m=0.02,
        start_watchdog=True,
        watchdog_hz=100.0,
        timeout_s=35.0,
    ) as stack:

        async def _inject_stall_and_monitor() -> None:
            nonlocal stall_injected, first_cmd_id, estop_seen, stall_idle_observed
            deadline = time.monotonic() + 30.0
            stall_t0: Optional[float] = None
            while time.monotonic() < deadline:
                st = stack.hal.get_state()
                x, y, z = float(st.eef_pose[0]), float(st.eef_pose[1]), float(st.eef_pose[2])
                if not (0.12 <= x <= 0.78 and -0.42 <= y <= 0.42 and -0.01 <= z <= 0.60):
                    workspace_violations.append((x, y, z))
                if st.motion_mode == "estop":
                    estop_seen = True

                inflight = st.in_flight_cmd
                if not stall_injected and inflight is not None:
                    first_cmd_id = inflight.cmd_id
                    stack.client.inject_stall(1500.0)
                    stall_injected = True
                    stall_t0 = time.monotonic()
                    stack.recorder.record(
                        "fault",
                        "llm_stall_injected",
                        stack.guard.epoch_id,
                        {"stall_ms": 1500.0, "first_cmd_id": first_cmd_id},
                    )
                elif stall_injected and stall_t0 is not None:
                    if inflight is None:
                        stall_idle_observed = True
                        settled_speed_samples.append(float(st.eef_speed_mps))
                    if time.monotonic() - stall_t0 > 4.0 and stall_idle_observed:
                        return
                await asyncio.sleep(0.025)

        ep_task = asyncio.create_task(stack.scheduler.run_episode(stack.task))
        mon_task = asyncio.create_task(_inject_stall_and_monitor())
        try:
            result = await ep_task
        finally:
            if not mon_task.done():
                mon_task.cancel()
                try:
                    await mon_task
                except asyncio.CancelledError:
                    pass

        estop_latched = stack.guard.estop_latched

    assert stall_injected is True, "Failed to inject 1.5 s LLM stall once first motion started"
    assert workspace_violations == [], (
        f"Robot breached safe workspace bounds during LLM stall: {workspace_violations[:5]}"
    )
    assert estop_seen is False and estop_latched is False
    assert stall_idle_observed is True and settled_speed_samples
    min_settled_speed = min(settled_speed_samples)
    assert min_settled_speed < 0.03, (
        f"Expected robot to settle cleanly to eef_speed_mps < 0.03 during stall, "
        f"got min={min_settled_speed:.4f} m/s"
    )
    assert result.success is True, f"Episode deadlocked or failed after LLM stall: {result.to_dict()}"

    replayer, comp = _assert_four_stream_replay_complete(jsonl_path)
    inf_finished = [
        e for e in replayer.get_stream("inference") if e.event_type == "finished"
    ]
    max_inf_latency_ms = max(
        (float(e.payload.get("latency_ms", 0.0)) for e in inf_finished),
        default=0.0,
    )
    assert max_inf_latency_ms >= 1450.0, (
        f"Expected max observed inference latency >= 1450 ms proving 1.5 s stall occurred, "
        f"got {max_inf_latency_ms:.2f} ms"
    )

    print(
        f"\n[test_llm_stall] PASS | success={result.success} "
        f"wall={result.wall_time_s:.2f}s | first_cmd={first_cmd_id} | "
        f"max_inf_latency={max_inf_latency_ms:.1f}ms | "
        f"min_stall_idle_speed={min_settled_speed:.5f}m/s ({len(settled_speed_samples)} samples) | "
        f"overlap_inf={comp['inference_overlapped_with_execution_count']} "
        f"events={comp['total_events']}"
    )


# ======================================================================
# Fault Test 5: L3 Hard E-Stop Mid-Motion -> Non-Downgradable Zero-Spin Halt
# ======================================================================


def test_l3_hard_estop_mid_motion(tmp_path: Path) -> None:
    asyncio.run(_run_test_l3_hard_estop_mid_motion(tmp_path))


async def _run_test_l3_hard_estop_mid_motion(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "fault_l3_hard_estop.jsonl"
    spike_injected = False
    downgrade_checked = False
    post_downgrade_mode = ""
    post_downgrade_speed = 999.0
    flush_events_seen: list[FlushEvent] = []

    async with _live_m2_stack(
        jsonl_path,
        task_id="pick_red_cube_to_blue_zone",
        episode_tag="l3_hard_estop",
        auto_register_perception=True,
        auto_register_flush=True,
        start_watchdog=True,
        watchdog_hz=100.0,
        timeout_s=20.0,
    ) as stack:
        stack.guard.on_flush(flush_events_seen.append)

        async def _inject_l3_and_probe_downgrade() -> None:
            nonlocal spike_injected, downgrade_checked, post_downgrade_mode, post_downgrade_speed
            deadline = time.monotonic() + 12.0
            while time.monotonic() < deadline:
                st = stack.hal.get_state()
                inflight = st.in_flight_cmd
                if (
                    not spike_injected
                    and inflight is not None
                    and inflight.tier == "T1_BLENDABLE"
                ):
                    stack.hal.inject_force_spike(
                        [0.0, 0.0, 28.0, 0.0, 0.0, 0.0], duration_ms=500.0
                    )
                    spike_injected = True
                    stack.recorder.record(
                        "fault",
                        "l3_force_spike_injected",
                        stack.guard.epoch_id,
                        {"wrench_6d": [0.0, 0.0, 28.0, 0.0, 0.0, 0.0], "duration_ms": 500.0},
                    )
                    # Wait briefly for 100 Hz watchdog to latch L3, then attempt illegal downgrades.
                    for _ in range(50):
                        if stack.guard.estop_latched:
                            break
                        await asyncio.sleep(0.005)
                    stack.guard.trigger_flush(
                        "L1_SOFT_HOLD",
                        "illegal_downgrade_attempt",
                        stack.hal.get_state(),
                    )
                    stack.hal.compliant_retract(
                        distance_m=0.05, reason="illegal_retract_over_estop"
                    )
                    await asyncio.sleep(0.03)
                    after_st = stack.hal.get_state()
                    post_downgrade_mode = after_st.motion_mode
                    post_downgrade_speed = float(after_st.eef_speed_mps)
                    downgrade_checked = True
                    return
                await asyncio.sleep(0.01)

        ep_task = asyncio.create_task(stack.scheduler.run_episode(stack.task))
        mon_task = asyncio.create_task(_inject_l3_and_probe_downgrade())
        try:
            result = await ep_task
            if not mon_task.done():
                await asyncio.wait_for(mon_task, timeout=2.0)
        finally:
            if not mon_task.done():
                mon_task.cancel()
                try:
                    await mon_task
                except asyncio.CancelledError:
                    pass

        final_estop_latched = stack.guard.estop_latched
        final_motion_mode = stack.hal.get_state().motion_mode
        has_ghosts = stack.ctx.has_pending_ghosts()

    assert spike_injected is True, "Failed to inject 28.0 N critical force spike"
    assert downgrade_checked is True, "Failed to execute L3 downgrade-resistance check"
    assert any(e.level == "L3_HARD_ESTOP" for e in flush_events_seen), (
        f"Expected L3_HARD_ESTOP in flush events, got {[e.level for e in flush_events_seen]}"
    )
    assert final_estop_latched is True
    assert post_downgrade_mode == "estop" and final_motion_mode == "estop", (
        f"L3 estop was downgraded! post_downgrade={post_downgrade_mode}, final={final_motion_mode}"
    )
    assert post_downgrade_speed < 0.01, (
        f"Robot moved despite L3 estop lock: speed={post_downgrade_speed:.4f} m/s"
    )
    assert result.details.get("estop_latched") is True
    assert int(result.details.get("steps", 999)) <= 4, (
        f"Expected zero-spin immediate halt (steps <= 4), got steps={result.details.get('steps')}"
    )
    assert result.success is False
    assert has_ghosts is False

    replayer, comp = _assert_four_stream_replay_complete(jsonl_path)
    sched_events = replayer.get_stream("scheduler")
    assert any(e.event_type == "episode_halted_estop" for e in sched_events), (
        f"Expected 'episode_halted_estop' on scheduler stream, got {[e.event_type for e in sched_events]}"
    )

    print(
        f"\n[test_l3_hard_estop_mid_motion] PASS | estop_latched={final_estop_latched} "
        f"mode={final_motion_mode} post_downgrade_spd={post_downgrade_speed:.5f}m/s | "
        f"steps={result.details.get('steps')} wall={result.wall_time_s:.2f}s | "
        f"events={comp['total_events']}"
    )


# ======================================================================
# Fault Test 6: Mid-Air Object Drop -> L1 Replan, Re-Grasp & Full Recovery
# ======================================================================


def test_mid_air_object_drop(tmp_path: Path) -> None:
    asyncio.run(_run_test_mid_air_object_drop(tmp_path))


async def _run_test_mid_air_object_drop(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "fault_mid_air_object_drop.jsonl"
    dropped_name: Optional[str] = None
    drop_z: float = 0.0
    flush_events_seen: list[FlushEvent] = []
    ghosts_at_flush: list[bool] = []

    async with _live_m2_stack(
        jsonl_path,
        task_id="pick_red_cube_to_blue_zone",
        episode_tag="mid_air_drop",
        auto_register_perception=True,
        auto_register_flush=True,
        target_moved_flush_m=0.02,
        start_watchdog=True,
        watchdog_hz=100.0,
        timeout_s=45.0,
    ) as stack:
        def _record_flush(evt: FlushEvent) -> None:
            flush_events_seen.append(evt)
            ghosts_at_flush.append(stack.ctx.has_pending_ghosts())

        stack.guard.on_flush(_record_flush)

        async def _monitor_and_drop() -> None:
            nonlocal dropped_name, drop_z
            deadline = time.monotonic() + 25.0
            while time.monotonic() < deadline:
                st = stack.hal.get_state()
                inflight = st.in_flight_cmd
                if (
                    dropped_name is None
                    and st.is_holding_object
                    and float(st.eef_pose[2]) >= 0.10
                    and inflight is not None
                    and inflight.tier == "T1_BLENDABLE"
                ):
                    drop_z = float(st.eef_pose[2])
                    dropped_name = stack.hal.inject_object_drop()
                    stack.recorder.record(
                        "fault",
                        "object_drop_injected",
                        stack.guard.epoch_id,
                        {
                            "dropped_object": dropped_name,
                            "drop_z": round(drop_z, 4),
                            "inflight_cmd_id": inflight.cmd_id,
                            "inflight_name": inflight.name,
                        },
                    )
                    return
                await asyncio.sleep(0.01)

        ep_task = asyncio.create_task(stack.scheduler.run_episode(stack.task))
        mon_task = asyncio.create_task(_monitor_and_drop())
        try:
            result = await ep_task
        finally:
            if not mon_task.done():
                mon_task.cancel()
                try:
                    await mon_task
                except asyncio.CancelledError:
                    pass

        final_epoch = stack.guard.epoch_id
        has_ghosts = stack.ctx.has_pending_ghosts()
        rcr_lines = stack.ctx.get_rcr_lines()

    assert dropped_name == "red_cube", f"Expected dropped == 'red_cube', got {dropped_name!r}"
    assert result.flush_count >= 1, f"Expected flush_count >= 1 after mid-air drop, got {result.flush_count}"
    assert any(
        e.level == "L1_SOFT_HOLD" and "object_dropped_mid_transport" in e.reason
        for e in flush_events_seen
    ), f"Expected L1_SOFT_HOLD(object_dropped_mid_transport), got {[(e.level, e.reason) for e in flush_events_seen]}"
    assert any(
        "ABORTED_BY_FLUSH" in ln and "object_dropped_mid_transport" in ln
        for ln in rcr_lines
    ), f"Expected ABORTED_BY_FLUSH with object_dropped_mid_transport in RCR, got: {rcr_lines}"
    assert ghosts_at_flush and all(g is False for g in ghosts_at_flush)
    assert has_ghosts is False
    assert result.success is True, f"Robot failed to re-grasp and recover after drop: {result.to_dict()}"

    replayer, comp = _assert_four_stream_replay_complete(jsonl_path)
    _assert_zero_ghost_executions(replayer)

    print(
        f"\n[test_mid_air_object_drop] PASS | dropped={dropped_name} at z={drop_z:.3f}m | "
        f"success={result.success} wall={result.wall_time_s:.2f}s | "
        f"flushes={result.flush_count} final_epoch={final_epoch} | "
        f"overlap_inf={comp['inference_overlapped_with_execution_count']} "
        f"events={comp['total_events']}"
    )


# ======================================================================
# Fault Test 7: TOCTOU Concurrent Flush vs HAL Dispatch Stress Race (150x)
# ======================================================================


def test_toctou_flush_dispatch_race() -> None:
    task = get_task_by_id("pick_red_cube_to_blue_zone", seed=0)
    hal = MuJoCoWallClockHAL(
        task_spec=task,
        use_standard_trapezoid=True,
        enable_rendering=False,
    )
    guard = EpochFlushGuard(hal=hal)
    hal.start()

    iterations = 150
    barrier = threading.Barrier(2)
    flush_done = threading.Event()
    errors: list[BaseException] = []
    stale_accepts: list[tuple[int, int, str]] = []
    stale_rejects = 0
    fresh_accepts = 0
    dispatch_total = 0

    def _flusher() -> None:
        try:
            barrier.wait(timeout=5.0)
            for i in range(iterations):
                guard.trigger_flush(
                    "L1_SOFT_HOLD", f"toctou_race_{i}", hal.get_state()
                )
                if i % 5 == 0:
                    time.sleep(0.0002)
        except BaseException as exc:
            errors.append(exc)
        finally:
            flush_done.set()

    def _dispatcher() -> None:
        nonlocal stale_rejects, fresh_accepts, dispatch_total
        try:
            barrier.wait(timeout=5.0)
            idx = 0
            while not flush_done.is_set() or idx < iterations:
                # Alternate racing current epoch vs intentionally stale epoch (epoch - 1).
                cur_ep = guard.epoch_id
                cmd_ep = max(1, cur_ep - 1) if (idx % 3 == 0 and cur_ep > 1) else cur_ep
                min_ep_before = hal.min_epoch_id
                cmd = ActionCommand(
                    cmd_id=make_id("race"),
                    epoch_id=cmd_ep,
                    tier="T1_BLENDABLE",
                    name="move_to",
                    args={"target_xyz": [0.40 + (idx % 5) * 0.01, -0.05, 0.22]},
                    blend_radius_m=0.02,
                )
                res = hal.send_motion(cmd)
                dispatch_total += 1
                if cmd_ep < min_ep_before and res.status in ("accepted", "blended"):
                    stale_accepts.append((cmd_ep, min_ep_before, res.status))
                if res.status == "rejected_stale_epoch":
                    stale_rejects += 1
                elif res.status in ("accepted", "blended"):
                    fresh_accepts += 1
                idx += 1
                if idx > iterations * 20:
                    break
        except BaseException as exc:
            errors.append(exc)

    try:
        t_flush = threading.Thread(target=_flusher, name="toctou-flusher")
        t_disp = threading.Thread(target=_dispatcher, name="toctou-dispatcher")
        t_flush.start()
        t_disp.start()
        t_flush.join(timeout=20.0)
        t_disp.join(timeout=20.0)
        assert not t_flush.is_alive(), "Flusher thread hung"
        assert not t_disp.is_alive(), "Dispatcher thread hung"

        final_hal_min_epoch = hal.min_epoch_id
        final_guard_epoch = guard.epoch_id

        # One final post-race stale check at (final_guard_epoch - 1).
        final_stale_cmd = ActionCommand(
            cmd_id=make_id("stale_final"),
            epoch_id=final_guard_epoch - 1,
            tier="T1_BLENDABLE",
            name="move_to",
            args={"target_xyz": [0.42, 0.0, 0.22]},
        )
        final_stale_res = hal.send_motion(final_stale_cmd)
    finally:
        hal.stop()

    assert errors == [], f"Unexpected thread errors during TOCTOU stress race: {errors}"
    assert stale_accepts == [], (
        f"Stale-epoch commands accepted under HAL min_epoch guard: {stale_accepts[:10]}"
    )
    assert final_stale_res.status == "rejected_stale_epoch", (
        f"Expected final stale command rejected, got {final_stale_res.to_dict()}"
    )
    assert final_guard_epoch == 1 + iterations
    assert final_hal_min_epoch == final_guard_epoch, (
        f"HAL min_epoch_id ({final_hal_min_epoch}) != guard.epoch_id ({final_guard_epoch})"
    )
    assert stale_rejects > 0, "Expected stale_rejects > 0 during concurrent race"

    print(
        f"\n[test_toctou_flush_dispatch_race] PASS | flushes={iterations} "
        f"dispatches={dispatch_total} stale_rejects={stale_rejects} "
        f"fresh_accepts={fresh_accepts} stale_accepts=0 | "
        f"hal.min_epoch_id={final_hal_min_epoch} == guard.epoch_id={final_guard_epoch}"
    )


# ======================================================================
# Fault Test 8: Rapid Cascade L1 -> L2 -> L3 Flush Within 30 ms
# ======================================================================


def test_cascade_l1_l2_l3_flush(tmp_path: Path) -> None:
    asyncio.run(_run_test_cascade_l1_l2_l3_flush(tmp_path))


async def _run_test_cascade_l1_l2_l3_flush(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "fault_cascade_l1_l2_l3.jsonl"
    cascade_events: list[FlushEvent] = []
    cascade_span_ms: float = 0.0

    async with _live_m2_stack(
        jsonl_path,
        task_id="pick_red_cube_to_blue_zone",
        episode_tag="cascade_l1_l2_l3",
        auto_register_perception=True,
        auto_register_flush=True,
        start_watchdog=True,
        watchdog_hz=100.0,
        timeout_s=20.0,
    ) as stack:

        async def _trigger_cascade() -> None:
            nonlocal cascade_span_ms
            deadline = time.monotonic() + 12.0
            while time.monotonic() < deadline:
                st = stack.hal.get_state()
                inflight = st.in_flight_cmd
                if inflight is not None and inflight.tier == "T1_BLENDABLE":
                    t0 = time.monotonic()
                    e1 = stack.guard.trigger_flush(
                        "L1_SOFT_HOLD", "cascade_l1_soft", stack.hal.get_state()
                    )
                    await asyncio.sleep(0.01)
                    e2 = stack.guard.trigger_flush(
                        "L2_COMPLIANT_ABORT",
                        "cascade_l2_retract",
                        stack.hal.get_state(),
                        force=True,
                    )
                    await asyncio.sleep(0.01)
                    e3 = stack.guard.trigger_flush(
                        "L3_HARD_ESTOP", "cascade_l3_estop", stack.hal.get_state()
                    )
                    cascade_span_ms = (time.monotonic() - t0) * 1000.0
                    cascade_events.extend([e1, e2, e3])
                    return
                await asyncio.sleep(0.01)

        ep_task = asyncio.create_task(stack.scheduler.run_episode(stack.task))
        mon_task = asyncio.create_task(_trigger_cascade())
        try:
            result = await ep_task
            if not mon_task.done():
                await asyncio.wait_for(mon_task, timeout=2.0)
        finally:
            if not mon_task.done():
                mon_task.cancel()
                try:
                    await mon_task
                except asyncio.CancelledError:
                    pass

        final_estop = stack.guard.estop_latched
        final_mode = stack.hal.get_state().motion_mode
        has_ghosts = stack.ctx.has_pending_ghosts()

    assert len(cascade_events) == 3, f"Expected 3 cascade flush events, got {len(cascade_events)}"
    e1, e2, e3 = cascade_events
    assert e1.new_epoch < e2.new_epoch < e3.new_epoch, (
        f"Expected strictly monotonic cascade epochs, got {(e1.new_epoch, e2.new_epoch, e3.new_epoch)}"
    )
    assert cascade_span_ms < 60.0, f"Cascade took unexpectedly long: {cascade_span_ms:.1f} ms"
    assert final_estop is True and final_mode == "estop"
    assert result.details.get("estop_latched") is True
    assert int(result.details.get("steps", 999)) <= 4
    assert result.success is False
    assert has_ghosts is False

    replayer, comp = _assert_four_stream_replay_complete(jsonl_path)
    dispatched = [
        e for e in replayer.get_stream("execution") if e.event_type == "dispatched"
    ]
    post_l3_dispatched = [
        e for e in dispatched if e.monotonic_ns > e3.monotonic_ns or e.epoch_id >= e3.new_epoch
    ]
    assert post_l3_dispatched == [], (
        f"Commands dispatched after L3 cascade estop: {[e.to_dict() for e in post_l3_dispatched]}"
    )

    print(
        f"\n[test_cascade_l1_l2_l3_flush] PASS | epochs={(e1.new_epoch, e2.new_epoch, e3.new_epoch)} "
        f"span={cascade_span_ms:.1f}ms | estop={final_estop} mode={final_mode} "
        f"steps={result.details.get('steps')} post_l3_cmds=0 | events={comp['total_events']}"
    )


# ======================================================================
# Fault Test 9: Real MuJoCo Physical Obstacle Collision & L2 Recovery
# ======================================================================


def test_real_obstacle_collision_recovery(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "fault_real_obstacle_collision.jsonl"
    task = get_task_by_id("pick_and_avoid_obstacle", seed=0)
    hal = MuJoCoWallClockHAL(
        task_spec=task,
        use_standard_trapezoid=True,
        enable_rendering=False,
    )
    recorder = TimelineRecorder(
        output_path=jsonl_path,
        episode_id="real_obstacle_collision",
        metadata={"task_id": task.task_id, "scenario": "real_divider_collision"},
        flush_every=8,
    )
    guard = EpochFlushGuard(
        hal=hal,
        recorder=recorder,
        default_l2_force_limit_n=4.0,
        l3_force_limit_n=25.0,
    )
    flushes: list[FlushEvent] = []
    guard.on_flush(flushes.append)

    hal.start()
    try:
        # 1. Move cleanly into clear space on the -x side of the divider wall (x=0.45, z=0..0.11).
        setup_cmd = ActionCommand(
            cmd_id=make_id("setup"),
            epoch_id=guard.epoch_id,
            tier="T1_BLENDABLE",
            name="move_to",
            args={"target_xyz": [0.36, 0.06, 0.055]},
            stop_on_force_n=8.0,
        )
        setup_res = hal.execute_sync(setup_cmd, timeout_s=5.0)
        assert setup_res.status == "completed"
        pre_state = hal.get_state()
        assert pre_state.force_norm_n() < 1.0, (
            f"Expected zero pre-collision contact force, got {pre_state.force_norm_n():.2f} N"
        )
        initial_epoch = guard.epoch_id
        pre_z = float(pre_state.eef_pose[2])

        # 2. Start 100 Hz watchdog and drive directly into the real MuJoCo divider wall (NO synthetic spike!).
        guard.start_watchdog(poll_hz=100.0)
        collide_cmd = ActionCommand(
            cmd_id=make_id("collide"),
            epoch_id=guard.epoch_id,
            tier="T1_BLENDABLE",
            name="move_to",
            args={"target_xyz": [0.55, 0.06, 0.055], "speed_mps": 0.08},
            stop_on_force_n=4.0,
        )
        recorder.record(
            "execution",
            "dispatched",
            collide_cmd.epoch_id,
            {"cmd_id": collide_cmd.cmd_id, "name": collide_cmd.name, "tier": collide_cmd.tier, "status": "accepted"},
        )
        hal.send_motion(collide_cmd)

        t0 = time.monotonic()
        while time.monotonic() - t0 < 4.0 and not flushes:
            time.sleep(0.01)

        # Wait cleanly for compliant_retract trajectory to finish pulling back & settling.
        t_retract = time.monotonic()
        time.sleep(0.20)
        while time.monotonic() - t_retract < 1.5:
            if hal.get_state().eef_speed_mps <= 0.02:
                break
            time.sleep(0.02)
        post_retract_state = hal.get_state()

        assert len(flushes) >= 1, "Watchdog failed to detect real MuJoCo divider collision"
        l2_evts = [e for e in flushes if e.level == "L2_COMPLIANT_ABORT"]
        assert len(l2_evts) >= 1, (
            f"Expected L2_COMPLIANT_ABORT from real divider contact, got {[e.level for e in flushes]}"
        )
        l2 = l2_evts[0]
        assert guard.epoch_id > initial_epoch
        assert guard.estop_latched is False
        assert l2.contact_wrench_6d is not None and len(l2.contact_wrench_6d) == 6
        contact_force_n = math.sqrt(sum(v * v for v in l2.contact_wrench_6d[:3]))
        assert contact_force_n > 4.0, (
            f"Expected real MuJoCo contact force norm > 4.0 N, got {contact_force_n:.2f} N"
        )
        assert float(post_retract_state.eef_pose[2]) > pre_z + 0.02, (
            f"Expected compliant_retract to lift above collision height {pre_z:.3f}m, "
            f"got z={post_retract_state.eef_pose[2]:.3f}m"
        )

        # 3. Verify fresh-epoch recovery clearance over the divider wall succeeds cleanly.
        recover_cmd = ActionCommand(
            cmd_id=make_id("recover"),
            epoch_id=guard.epoch_id,
            tier="T1_BLENDABLE",
            name="transport_to",
            args={"target_xyz": [0.55, 0.06, 0.24], "clearance_z": 0.24},
            stop_on_force_n=8.0,
        )
        ok, reason = guard.validate_command(recover_cmd, post_retract_state)
        assert ok, f"Fresh-epoch recovery command rejected after retract: {reason}"
        rec_res = hal.execute_sync(recover_cmd, timeout_s=5.0)
        assert rec_res.status == "completed", f"Recovery over wall failed: {rec_res.to_dict()}"
        final_st = hal.get_state()
        assert final_st.eef_pose[0] > 0.52 and final_st.force_norm_n() < 1.0
    finally:
        guard.stop_watchdog()
        hal.stop()
        recorder.flush()
        recorder.close()

    replayer = TimelineReplayer(jsonl_path)
    comp = replayer.verify_replay_completeness()
    assert comp["complete"] is True

    print(
        f"\n[test_real_obstacle_collision_recovery] PASS | "
        f"real_contact_force={contact_force_n:.2f}N wrench={[round(v, 2) for v in l2.contact_wrench_6d]} | "
        f"retract_z={pre_z:.3f}m->{post_retract_state.eef_pose[2]:.3f}m | "
        f"recovered_xyz={[round(v, 3) for v in final_st.eef_pose[:3]]} epoch={guard.epoch_id}"
    )


# ======================================================================
# Fault Test 10: HTTP vLLM Failure (500 + SSE Timeout) & Clean Soft-Hold
# ======================================================================


def test_http_vllm_failure_and_abort_handling(tmp_path: Path) -> None:
    asyncio.run(_run_test_http_vllm_failure_and_abort_handling(tmp_path))


async def _run_test_http_vllm_failure_and_abort_handling(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "fault_http_vllm_failure.jsonl"
    req_counter = 0

    async def _faulty_completions(request: web.Request) -> web.StreamResponse:
        nonlocal req_counter
        req_counter += 1
        _ = await request.json()

        if req_counter == 1:
            # First request succeeds with a valid T1 move so the robot is actively moving.
            payload = json.dumps(
                {
                    "name": "move_to",
                    "args": {"target_xyz": [0.44, -0.10, 0.18]},
                    "tier": "T1_BLENDABLE",
                    "blend_radius_m": 0.025,
                    "stop_on_force_n": 8.0,
                }
            )
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream"},
            )
            await resp.prepare(request)
            chunk = {
                "id": "chatcmpl-1",
                "choices": [{"index": 0, "delta": {"content": payload}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 25},
            }
            await resp.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        if req_counter == 2:
            # Second request triggers HTTP 500 server error.
            return web.Response(status=500, text="Simulated vLLM HTTP 500 Internal Server Error")

        # Third+ request streams a partial SSE chunk then hangs past client timeout (ReadTimeout).
        resp = web.StreamResponse(
            status=200,
            headers={"Content-Type": "text/event-stream"},
        )
        await resp.prepare(request)
        partial = {
            "id": "chatcmpl-hang",
            "choices": [{"index": 0, "delta": {"content": '{"name": "mov'}, "finish_reason": None}],
        }
        await resp.write(f"data: {json.dumps(partial)}\n\n".encode("utf-8"))
        try:
            await asyncio.sleep(3.0)
        except asyncio.CancelledError:
            pass
        return resp

    app = web.Application()
    app.router.add_post("/v1/chat/completions", _faulty_completions)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    sockets = site._server.sockets  # type: ignore[union-attr]
    port = sockets[0].getsockname()[1]

    vllm_client = PreemptableVLLMClient(
        base_url=f"http://127.0.0.1:{port}/v1",
        model="test-faulty-vllm",
        timeout_s=0.45,
    )
    try:
        async with _live_m2_stack(
            jsonl_path,
            task_id="pick_red_cube_to_blue_zone",
            episode_tag="http_vllm_failure",
            auto_register_perception=True,
            auto_register_flush=True,
            start_watchdog=True,
            watchdog_hz=100.0,
            timeout_s=15.0,
            inference_client=vllm_client,
            max_consecutive_inference_errors=2,
            inference_error_backoff_s=0.05,
        ) as stack:
            result = await stack.scheduler.run_episode(stack.task)
            final_mode = stack.hal.get_state().motion_mode
            final_epoch = stack.guard.epoch_id
            active_client_tasks = len(vllm_client._active_tasks)
            active_sched_bg = len(stack.scheduler._bg_tasks)
            has_ghosts = stack.ctx.has_pending_ghosts()
    finally:
        await vllm_client.close()
        await runner.cleanup()

    assert req_counter >= 3, f"Expected >= 3 HTTP requests (1 ok + 2 errors), got {req_counter}"
    assert result.details.get("inference_failed") is True, (
        f"Expected details['inference_failed'] == True, got {result.details}"
    )
    assert result.success is False
    assert final_epoch > 1, f"Expected L1_SOFT_HOLD epoch bump, got {final_epoch}"
    assert final_mode == "soft_hold", f"Expected HAL motion_mode == 'soft_hold', got {final_mode!r}"
    assert active_client_tasks == 0, f"Leaked vLLM client tasks: {active_client_tasks}"
    assert active_sched_bg == 0, f"Leaked scheduler bg tasks: {active_sched_bg}"
    assert has_ghosts is False

    replayer, comp = _assert_four_stream_replay_complete(jsonl_path)
    inf_errors = [e for e in replayer.get_stream("inference") if e.event_type == "error"]
    assert len(inf_errors) >= 2, (
        f"Expected >= 2 ('inference', 'error') events logged, got {len(inf_errors)}"
    )
    error_types = [str(e.payload.get("error_type", "")) for e in inf_errors]
    assert any("HTTPStatusError" in et for et in error_types), (
        f"Expected HTTPStatusError logged on HTTP 500, got {error_types}"
    )
    assert any(
        e.payload.get("level") == "L1_SOFT_HOLD" for e in replayer.get_flush_events()
    ), "Expected L1_SOFT_HOLD recorded on flush stream on consecutive inference failures"

    print(
        f"\n[test_http_vllm_failure_and_abort_handling] PASS | "
        f"requests={req_counter} errors={error_types} | mode={final_mode} "
        f"epoch={final_epoch} inference_failed={result.details.get('inference_failed')} | "
        f"leaked_tasks=0 events={comp['total_events']}"
    )
