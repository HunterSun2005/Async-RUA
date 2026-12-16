"""Destructive live fault-injection stress tests for Async-RUA v1.0.

Runs all 4 fault scenarios LIVE against the full real-time stack:
- Real 250 Hz `MuJoCoWallClockHAL`
- Real EGL RGB-D `PerceptionDaemon`
- `EpochFlushGuard` (100 Hz background watchdog)
- `ThreeSectionContextManager`
- `SimulatedPreemptableLLMClient`
- `AsyncScheduler(mode="m2_lookahead")`
- `TimelineRecorder` + `TimelineReplayer` (writing real `.jsonl` logs into `tmp_path`)
"""

from __future__ import annotations

import asyncio
import math
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Optional

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

from async_rua.context_manager import ThreeSectionContextManager
from async_rua.contracts import FlushEvent, SceneObject, TaskSpec
from async_rua.flush_guard import EpochFlushGuard
from async_rua.perception_daemon import PerceptionConfig, PerceptionDaemon
from async_rua.primitives import render_primitives_doc
from async_rua.recorder import CORE_STREAMS, TimelineRecorder, TimelineReplayer
from async_rua.scheduler import (
    AsyncScheduler,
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
    client: SimulatedPreemptableLLMClient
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
    seed: int = 0,
) -> AsyncIterator[_LiveStack]:
    """Spin up and cleanly tear down the full live Async-RUA M2 stack."""
    task = get_task_by_id(task_id, seed=seed)
    expected_labels = [str(o["label"]) for o in task.objects]

    hal = MuJoCoWallClockHAL(task_spec=task)
    recorder = TimelineRecorder(
        output_path=jsonl_path,
        episode_id=f"{episode_tag}_{task_id}",
        metadata={"task_id": task_id, "mode": "async_m2", "scenario": episode_tag},
        flush_every=16,
    )
    guard = EpochFlushGuard(hal=hal, recorder=recorder)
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
    )
    ctx = ThreeSectionContextManager(include_images=True)
    client = SimulatedPreemptableLLMClient(
        prefill_hit_ms=80.0,
        prefill_miss_ms=220.0,
        decode_ms=200.0,
        jitter_ms=15.0,
        seed=seed,
    )
    sched_cfg = SchedulerConfig(
        mode="m2_lookahead",
        primitives_doc=render_primitives_doc(),
        lookahead_margin_ms=40.0,
        heartbeat_interval_ms=1000.0,
        max_steps=80,
        timeout_s=timeout_s,
        target_moved_flush_m=target_moved_flush_m,
        auto_register_flush=auto_register_flush,
        auto_register_perception=auto_register_perception,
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
        guard.start_watchdog(poll_hz=watchdog_hz)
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
        perception.stop()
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
                    and (inflight.progress >= 0.72 or inflight.remaining_time_ms <= 340.0)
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
        # Record initial red_cube obj_id before starting the episode.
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
            # Let the episode launch first.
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

            # Brief recovery gap before Part B.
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
            t_dual_start = time.monotonic()
            t_dual_end = t_dual_start + 0.50
            while time.monotonic() < t_dual_end + 0.05:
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

            # Post-occlusion recovery polling: verify red_cube returns to tracked with exact obj_id.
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

    assert estop_during_occlusion is False and estop_latched is False, (
        "Unexpected e-stop occurred during camera occlusion"
    )
    assert l2_or_l3_seen == [], (
        f"Unexpected collision/safety flush during occlusion: {l2_or_l3_seen}"
    )
    assert max_force_during_occlusion < 8.0, (
        f"Collision force spike ({max_force_during_occlusion:.2f} N) during occlusion"
    )
    assert result.success is True, f"Episode failed after occlusion recovery: {result.to_dict()}"

    replayer, comp = _assert_four_stream_replay_complete(jsonl_path)
    perc_events = replayer.get_stream("perception")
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
                    # During the stall window after first motion finishes, verify clean near-zero settle.
                    if inflight is None:
                        stall_idle_observed = True
                        settled_speed_samples.append(float(st.eef_speed_mps))
                    # Keep monitoring past the 1.5 s stall window + motion tail (~3.5 s total).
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
    assert estop_seen is False and estop_latched is False, (
        "Unexpected e-stop triggered during 1.5 s LLM stall"
    )
    assert stall_idle_observed is True and settled_speed_samples, (
        "Expected robot to finish active motion and settle cleanly during 1.5 s stall window"
    )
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
