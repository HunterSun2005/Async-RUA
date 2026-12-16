"""Unit & integration tests for Milestone 1 ContextManager, InferenceClients, and AsyncScheduler."""

from __future__ import annotations

import asyncio
import base64
import json
import threading
import time
from typing import Any, Optional

import pytest
from aiohttp import web

from async_rua.context_manager import (
    DEFAULT_PRIMITIVES_DOC,
    DEFAULT_SYSTEM_PREAMBLE,
    ThreeSectionContextManager,
)
from async_rua.contracts import (
    TIER2_BARRIER_MAX_SPEED_MPS,
    ActionCommand,
    CommandResult,
    ContextManager,
    FlushEvent,
    InFlightStatus,
    InferenceClient,
    RobotState,
    SceneObject,
    TaskSpec,
    WorldSnapshot,
    make_id,
    now_ns,
)
from async_rua.contracts.mocks import (
    MockEventRecorder,
    MockFlushController,
    MockPerceptionSource,
    MockRobotHAL,
)
from async_rua.flush_guard import EpochFlushGuard
from async_rua.scheduler import (
    AsyncScheduler,
    PreemptableVLLMClient,
    SchedulerConfig,
    SimulatedPreemptableLLMClient,
)


def _make_obj(
    label: str,
    pos: tuple[float, float, float],
    bbox: tuple[float, float, float] = (0.05, 0.05, 0.05),
    status: Any = "tracked",
    obj_id: Optional[str] = None,
) -> SceneObject:
    return SceneObject(
        obj_id=obj_id or f"track_{label}_1",
        label=label,
        pos_xyz=pos,
        quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        bbox_xyz=bbox,
        conf=0.95,
        age_ms=10,
        status=status,
        last_seen_ns=now_ns(),
    )


def _make_snapshot(
    *,
    epoch_id: int = 1,
    objects: Optional[list[SceneObject]] = None,
    eef_pose: Optional[list[float]] = None,
    gripper_width: float = 0.08,
    is_holding: bool = False,
    in_flight_cmd: Optional[InFlightStatus] = None,
    turn_tag: int = 1,
    wrench_6d: Optional[list[float]] = None,
) -> WorldSnapshot:
    ts = now_ns()
    return WorldSnapshot(
        monotonic_ns=ts,
        epoch_id=epoch_id,
        rgb_frames={
            "agentview": f"\xff\xd8AGENTVIEW_TURN_{turn_tag}\xff\xd9".encode("latin1"),
            "wrist": f"\xff\xd8WRIST_TURN_{turn_tag}\xff\xd9".encode("latin1"),
        },
        scene_objects=objects if objects is not None else [_make_obj("red_cube", (0.45, 0.05, 0.03))],
        eef_pose=eef_pose or [0.35, 0.0, 0.30, 0.0, 0.0, 0.0, 1.0],
        gripper_width=gripper_width,
        wrench_6d=wrench_6d or [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        in_flight_cmd=in_flight_cmd,
        frame_timestamps_ns={"agentview": ts, "wrist": ts},
        max_skew_ms=2.5,
        eef_speed_mps=0.0 if in_flight_cmd is None else in_flight_cmd.eef_speed_mps,
        is_holding_object=is_holding,
    )


# ----------------------------------------------------------------------
# 1. Protocol Conformance
# ----------------------------------------------------------------------


def test_protocol_conformance() -> None:
    ctx = ThreeSectionContextManager()
    vllm_client = PreemptableVLLMClient()
    sim_client = SimulatedPreemptableLLMClient()

    assert isinstance(ctx, ContextManager)
    assert isinstance(vllm_client, InferenceClient)
    assert isinstance(sim_client, InferenceClient)


# ----------------------------------------------------------------------
# 2. Section 1 Static Prefix Invariance + KV Cache Hit Rate
# ----------------------------------------------------------------------


def test_static_prefix_hash_invariant_across_10_turns_and_flushes() -> None:
    ctx = ThreeSectionContextManager(max_image_turns=2, include_images=True)
    ctx.reset("Pick up the red_cube and place it on the blue_zone.", DEFAULT_PRIMITIVES_DOC)
    initial_hash = ctx.get_static_prefix_hash()
    assert len(initial_hash) == 64

    epoch = 1
    first_system_content: Optional[str] = None
    hit_rates: list[float] = []

    for turn in range(1, 11):
        snap = _make_snapshot(epoch_id=epoch, turn_tag=turn)
        msgs = ctx.build_messages(snap, trigger_reason="lookahead" if turn > 1 else "initial")
        assert len(msgs) == 2
        assert [m["role"] for m in msgs] == ["system", "user"]
        if first_system_content is None:
            first_system_content = msgs[0]["content"]
        else:
            assert msgs[0]["content"] == first_system_content
        assert ctx.get_static_prefix_hash() == initial_hash

        rate = ctx.estimate_prefix_cache_hit_rate(msgs)
        hit_rates.append(rate)

        cmd = ActionCommand(
            cmd_id=f"cmd_{turn}",
            epoch_id=epoch,
            tier="T1_BLENDABLE",
            name="move_to",
            args={"target_xyz": [0.45, 0.05, 0.18]},
            blend_radius_m=0.025,
        )
        ctx.record_command_dispatched(cmd)

        if turn in (4, 8):
            epoch += 1
            flush_evt = FlushEvent(
                old_epoch=epoch - 1,
                new_epoch=epoch,
                level="L1_SOFT_HOLD" if turn == 4 else "L2_COMPLIANT_ABORT",
                reason="target_moved" if turn == 4 else "force_spike_12n",
                actual_eef_pose=[0.40, 0.02, 0.22, 0.0, 0.0, 0.0, 1.0],
                contact_wrench_6d=[0.0, 0.0, 12.0, 0.0, 0.0, 0.0] if turn == 8 else None,
                aborted_cmd_ids=[cmd.cmd_id],
                monotonic_ns=now_ns(),
            )
            ctx.record_flush(flush_evt)
            assert not ctx.has_pending_ghosts()
        else:
            ctx.record_command_settled(
                CommandResult(
                    cmd_id=cmd.cmd_id,
                    epoch_id=epoch,
                    status="completed",
                    duration_ms=145.0,
                )
            )
            assert not ctx.has_pending_ghosts()

        assert ctx.get_static_prefix_hash() == initial_hash

    assert hit_rates[0] == 0.0
    # After turn 1, prefix reuse across turns should stay high (> 50%).
    assert all(r > 0.50 for r in hit_rates[1:])

    # Tampering with Section 1 should cause estimated prefix hit rate to collapse.
    tampered = [
        {"role": "system", "content": "MUTATED_SYSTEM_PREFIX"},
        msgs[1],
    ]
    assert ctx.estimate_prefix_cache_hit_rate(tampered) < 0.10


# ----------------------------------------------------------------------
# 3. RCR Visual Turn Folding & Single-Latest-Snapshot Tail
# ----------------------------------------------------------------------


def test_rcr_folding_after_5_turns_with_images() -> None:
    ctx = ThreeSectionContextManager(max_image_turns=2, include_images=True)
    ctx.reset("Pick red_cube and place on blue_zone.", DEFAULT_PRIMITIVES_DOC)

    last_msgs: list[dict[str, Any]] = []
    for turn in range(1, 6):
        snap = _make_snapshot(
            epoch_id=1,
            objects=[
                _make_obj("red_cube", (0.45, 0.05, 0.03)),
                _make_obj("blue_zone", (0.45, -0.15, 0.005)),
            ],
            turn_tag=turn,
        )
        last_msgs = ctx.build_messages(snap, trigger_reason="lookahead")

    # Default `system_user` layout emits valid [system, user] turns (NEVER system -> assistant -> user).
    assert [m["role"] for m in last_msgs] == ["system", "user"]
    user_msg = last_msgs[1]
    assert isinstance(user_msg["content"], list)

    # Section 2 (first text block of user turn) must contain ZERO raw image_url payloads.
    sec2_block = user_msg["content"][0]
    assert sec2_block["type"] == "text"
    assert "[RCR_HISTORY]" in sec2_block["text"]
    assert "image_url" not in sec2_block["text"]
    assert "data:image/jpeg" not in sec2_block["text"]

    rcr_lines = ctx.get_rcr_lines()
    # Turns 1, 2, 3 (older than max_image_turns=2 relative to turn 5) must be folded into RCR lines.
    for old_turn in (1, 2, 3):
        assert any(
            f"[folded_frame turn={old_turn} cam=agentview objs=2]" in ln for ln in rcr_lines
        )
        assert any(
            f"[folded_frame turn={old_turn} cam=wrist objs=2]" in ln for ln in rcr_lines
        )
    # Turn 5 (latest) must not be folded yet.
    assert not any("turn=5" in ln for ln in rcr_lines)

    # Section 3 tail must have ONLY the single latest snapshot's images (turn 5).
    img_blocks = [b for b in user_msg["content"] if b.get("type") == "image_url"]
    assert len(img_blocks) == 2

    decoded_imgs = [
        base64.b64decode(b["image_url"]["url"].split(",", 1)[1]).decode("latin1")
        for b in img_blocks
    ]
    assert any("AGENTVIEW_TURN_5" in s for s in decoded_imgs)
    assert any("WRIST_TURN_5" in s for s in decoded_imgs)
    assert all("TURN_1" not in s and "TURN_4" not in s for s in decoded_imgs)

    # Even with realistic 20KB JPEG frames, prefix hit rate remains accurate (> 0.50) and Section 2 stays tiny.
    big_snap = WorldSnapshot(
        monotonic_ns=now_ns(),
        epoch_id=1,
        rgb_frames={
            "agentview": b"\xff\xd8" + (b"A" * 20000) + b"\xff\xd9",
            "wrist": b"\xff\xd8" + (b"W" * 20000) + b"\xff\xd9",
        },
        scene_objects=[_make_obj("red_cube", (0.45, 0.05, 0.03))],
        eef_pose=[0.35, 0.0, 0.30, 0.0, 0.0, 0.0, 1.0],
        gripper_width=0.08,
        wrench_6d=[0.0] * 6,
        in_flight_cmd=None,
    )
    msgs_big = ctx.build_messages(big_snap, trigger_reason="lookahead")
    assert ctx.estimate_prefix_cache_hit_rate(msgs_big) > 0.50
    assert len(msgs_big[1]["content"][0]["text"]) < 2000


# ----------------------------------------------------------------------
# 4. Anti-Ghost Flush Rewrite
# ----------------------------------------------------------------------


def test_record_flush_rewrites_pending_and_eliminates_ghosts() -> None:
    ctx = ThreeSectionContextManager(include_images=False)
    ctx.reset("Pick red_cube and place on blue_zone.", DEFAULT_PRIMITIVES_DOC)

    cmd1 = ActionCommand(
        cmd_id="cmd_inflight_1",
        epoch_id=1,
        tier="T1_BLENDABLE",
        name="move_to",
        args={"target_xyz": [0.45, 0.05, 0.16]},
    )
    cmd2 = ActionCommand(
        cmd_id="cmd_queued_2",
        epoch_id=1,
        tier="T2_BARRIER",
        name="grasp",
        args={"label": "red_cube"},
    )
    ctx.record_command_dispatched(cmd1)
    ctx.record_command_dispatched(cmd2)
    assert ctx.has_pending_ghosts() is True

    flush_evt = FlushEvent(
        old_epoch=1,
        new_epoch=2,
        level="L2_COMPLIANT_ABORT",
        reason="force_spike_11n",
        actual_eef_pose=[0.42, 0.04, 0.19, 0.0, 0.0, 0.0, 1.0],
        contact_wrench_6d=[0.0, 0.0, 11.2, 0.0, 0.0, 0.0],
        aborted_cmd_ids=[cmd1.cmd_id, "cmd_external_3"],
        monotonic_ns=now_ns(),
    )
    ctx.record_flush(flush_evt)

    # Zero pending ghosts may remain!
    assert ctx.has_pending_ghosts() is False

    rcr_lines = ctx.get_rcr_lines()
    for expected_id in ("cmd_inflight_1", "cmd_queued_2", "cmd_external_3"):
        matches = [ln for ln in rcr_lines if f"cmd_id={expected_id}" in ln]
        assert len(matches) == 1
        assert matches[0].startswith("ABORTED_BY_FLUSH(")
        assert "level=L2_COMPLIANT_ABORT" in matches[0]
        assert "reason=force_spike_11n" in matches[0]
        assert "actual_pose=[0.4200,0.0400,0.1900,0.0000,0.0000,0.0000,1.0000]" in matches[0]
        assert "wrench=[0.00,0.00,11.20,0.00,0.00,0.00]" in matches[0]

    # Late settlement of an already-flushed command must not resurrect a ghost.
    ctx.record_command_settled(
        CommandResult(cmd_id="cmd_inflight_1", epoch_id=1, status="completed", duration_ms=100.0)
    )
    assert ctx.has_pending_ghosts() is False
    assert len([ln for ln in ctx.get_rcr_lines() if "cmd_inflight_1" in ln]) == 1

    # Section 3 must also scrub stale aborted in_flight_cmd references.
    stale_inflight = InFlightStatus(
        cmd_id="cmd_inflight_1",
        remaining_time_ms=120.0,
        planned_end_pose=[0.45, 0.05, 0.16, 0.0, 0.0, 0.0, 1.0],
        eef_speed_mps=0.05,
        name="move_to",
        tier="T1_BLENDABLE",
        epoch_id=1,
    )
    snap_post_flush = _make_snapshot(epoch_id=2, in_flight_cmd=stale_inflight)
    msgs = ctx.build_messages(snap_post_flush, trigger_reason="interrupt_flush")
    assert [m["role"] for m in msgs] == ["system", "user"]
    dynamic_tail = msgs[1]["content"].split("[DYNAMIC_STATE]", 1)[1]
    assert "in_flight_cmd: none" in dynamic_tail
    assert "cmd_inflight_1" not in dynamic_tail


# ----------------------------------------------------------------------
# 5. SimulatedPreemptableLLMClient: Abort, KV Latency, Stall, & Closed-Loop Policy
# ----------------------------------------------------------------------


def test_sim_llm_client_mid_flight_abort_under_50ms() -> None:
    async def _run() -> None:
        sim = SimulatedPreemptableLLMClient(
            prefill_hit_ms=120.0,
            prefill_miss_ms=260.0,
            decode_ms=240.0,
            jitter_ms=0.0,
            chunk_interval_ms=10.0,
        )
        ctx = ThreeSectionContextManager(include_images=False)
        ctx.reset("Pick red_cube and place on blue_zone.", DEFAULT_PRIMITIVES_DOC)
        snap = _make_snapshot(
            epoch_id=1,
            objects=[
                _make_obj("red_cube", (0.45, 0.05, 0.03)),
                _make_obj("blue_zone", (0.45, -0.15, 0.005), bbox=(0.10, 0.10, 0.01)),
            ],
        )
        msgs = ctx.build_messages(snap, trigger_reason="initial")
        ema_before = sim.get_ema_latency_ms()

        gen_task = asyncio.create_task(
            sim.generate(msgs, epoch_id=1, request_id="req_abort_1", snapshot=snap)
        )
        await asyncio.sleep(0.05)  # Let inference enter prefill/decode.

        t0 = time.monotonic()
        aborted = await sim.abort_request("req_abort_1", reason="l1_target_moved")
        resp = await gen_task
        cancel_elapsed_ms = (time.monotonic() - t0) * 1000.0

        assert aborted is True
        assert resp.aborted is True
        assert resp.abort_reason == "l1_target_moved"
        assert resp.commands == []
        assert cancel_elapsed_ms < 50.0
        # EMA must not be modified by aborted calls.
        assert sim.get_ema_latency_ms() == ema_before

    asyncio.run(_run())


def test_sim_llm_client_kv_cache_latency_and_stall_injection() -> None:
    async def _run() -> None:
        sim = SimulatedPreemptableLLMClient(
            prefill_hit_ms=30.0,
            prefill_miss_ms=120.0,
            decode_ms=40.0,
            jitter_ms=0.0,
            chunk_interval_ms=5.0,
        )
        ctx = ThreeSectionContextManager(include_images=False)
        ctx.reset("Pick red_cube and place on blue_zone.", DEFAULT_PRIMITIVES_DOC)
        snap = _make_snapshot(
            epoch_id=1,
            objects=[
                _make_obj("red_cube", (0.45, 0.05, 0.03)),
                _make_obj("blue_zone", (0.45, -0.15, 0.005), bbox=(0.10, 0.10, 0.01)),
            ],
        )

        m1 = ctx.build_messages(snap, trigger_reason="initial")
        r1 = await sim.generate(m1, epoch_id=1, request_id="r1", snapshot=snap)
        assert not r1.aborted
        assert r1.cached_tokens == 0

        m2 = ctx.build_messages(snap, trigger_reason="lookahead")
        r2 = await sim.generate(m2, epoch_id=1, request_id="r2", snapshot=snap)
        assert not r2.aborted
        assert r2.cached_tokens > 0
        assert r2.latency_ms < r1.latency_ms - 40.0

        # Inject deterministic stall and verify preemption cancels mid-stall quickly.
        sim.inject_stall(1500.0)
        stall_task = asyncio.create_task(
            sim.generate(m2, epoch_id=1, request_id="r_stall", snapshot=snap)
        )
        await asyncio.sleep(0.06)
        t0 = time.monotonic()
        await sim.abort_request("r_stall", reason="llm_stall_timeout")
        r_stall = await stall_task
        assert r_stall.aborted is True
        assert (time.monotonic() - t0) * 1000.0 < 50.0

    asyncio.run(_run())


def test_sim_llm_policy_all_5_tasks_and_edge_cases() -> None:
    async def _run() -> None:
        sim = SimulatedPreemptableLLMClient(
            prefill_hit_ms=1.0,
            prefill_miss_ms=1.0,
            decode_ms=1.0,
            jitter_ms=0.0,
            chunk_interval_ms=1.0,
        )

        async def rollout(
            instruction: str,
            objects: list[SceneObject],
            max_steps: int = 25,
        ) -> list[ActionCommand]:
            ctx = ThreeSectionContextManager(include_images=False)
            ctx.reset(instruction, DEFAULT_PRIMITIVES_DOC)
            eef = [0.35, 0.0, 0.30, 0.0, 0.0, 0.0, 1.0]
            holding_obj: Optional[SceneObject] = None
            gripper = 0.08
            objs = list(objects)
            emitted: list[ActionCommand] = []

            for step in range(max_steps):
                snap = _make_snapshot(
                    epoch_id=1,
                    objects=objs,
                    eef_pose=list(eef),
                    gripper_width=gripper,
                    is_holding=holding_obj is not None,
                    turn_tag=step + 1,
                )
                msgs = ctx.build_messages(
                    snap, trigger_reason="motion_complete" if step else "initial"
                )
                resp = await sim.generate(
                    msgs,
                    epoch_id=1,
                    request_id=f"req_{step}",
                    snapshot=snap,
                    task_instruction=instruction,
                )
                assert not resp.aborted and len(resp.commands) == 1
                cmd = resp.commands[0]
                emitted.append(cmd)
                if cmd.name == "done":
                    break
                if "target_xyz" in cmd.args and cmd.name in ("move_to", "lift"):
                    tx, ty, tz = cmd.args["target_xyz"]
                    eef[0], eef[1], eef[2] = float(tx), float(ty), float(tz)
                    if holding_obj is not None:
                        holding_obj.pos_xyz = (eef[0], eef[1], eef[2])
                elif cmd.name == "grasp":
                    gripper = 0.02
                    lbl = cmd.args.get("label", "")
                    holding_obj = next((o for o in objs if o.label == lbl), None)
                elif cmd.name == "release":
                    gripper = 0.08
                    if holding_obj is not None:
                        # Drop gently onto supporting surface.
                        holding_obj.pos_xyz = (eef[0], eef[1], max(0.025, eef[2] - 0.01))
                        holding_obj = None
            return emitted

        # Task 1: red_cube -> blue_zone
        cmds1 = await rollout(
            "Pick up the red_cube and place it on the blue_zone.",
            [
                _make_obj("red_cube", (0.45, 0.08, 0.03)),
                _make_obj("blue_zone", (0.45, -0.12, 0.005), bbox=(0.10, 0.10, 0.01)),
            ],
        )
        assert cmds1[-1].name == "done"
        assert any(c.name == "grasp" and c.tier == "T2_BARRIER" for c in cmds1)
        assert any(c.name == "release" and c.tier == "T2_BARRIER" for c in cmds1)

        # Task 2: green_cylinder -> yellow_tray
        cmds2 = await rollout(
            "Pick the green_cylinder and put it onto the yellow_tray.",
            [
                _make_obj("green_cylinder", (0.42, 0.10, 0.04), bbox=(0.045, 0.045, 0.08)),
                _make_obj("yellow_tray", (0.48, -0.10, 0.01), bbox=(0.12, 0.12, 0.02)),
            ],
        )
        assert cmds2[-1].name == "done"

        # Task 3: Stack red_cube on blue_cube
        cmds3 = await rollout(
            "Stack red_cube on top of blue_cube.",
            [
                _make_obj("red_cube", (0.42, 0.10, 0.025)),
                _make_obj("blue_cube", (0.42, -0.08, 0.025)),
            ],
        )
        assert cmds3[-1].name == "done"
        # Verify placement z was above blue_cube top (>= 0.075).
        release_cmd = next(c for c in cmds3 if c.name == "release")
        assert release_cmd.args["target_xyz"][2] >= 0.075

        # Task 4: sort_two_blocks (red_cube -> red_zone, green_cube -> green_zone)
        cmds4 = await rollout(
            "Sort two blocks: place red_cube on red_zone and green_cube on green_zone.",
            [
                _make_obj("red_cube", (0.42, 0.12, 0.025)),
                _make_obj("green_cube", (0.42, -0.12, 0.025)),
                _make_obj("red_zone", (0.55, 0.12, 0.005), bbox=(0.10, 0.10, 0.01)),
                _make_obj("green_zone", (0.55, -0.12, 0.005), bbox=(0.10, 0.10, 0.01)),
            ],
            max_steps=35,
        )
        assert cmds4[-1].name == "done"
        assert len([c for c in cmds4 if c.name == "grasp"]) == 2
        assert len([c for c in cmds4 if c.name == "release"]) == 2

        # Task 5: orange_block over divider -> purple_pad
        cmds5 = await rollout(
            "Move orange_block over the divider onto purple_pad.",
            [
                _make_obj("orange_block", (0.44, -0.14, 0.025)),
                _make_obj("divider", (0.44, 0.0, 0.08), bbox=(0.24, 0.02, 0.16)),
                _make_obj("purple_pad", (0.44, 0.14, 0.005), bbox=(0.10, 0.10, 0.01)),
            ],
            max_steps=30,
        )
        assert cmds5[-1].name == "done"
        # Verify a transit waypoint over the divider cleared divider top (0.16m) cleanly (>= 0.24m).
        assert any(
            c.name == "move_to"
            and "transit_over_divider" in c.rationale
            and c.args["target_xyz"][2] >= 0.24
            for c in cmds5
        )

        # Occlusion edge case: occluded pick target emits wait safely.
        ctx_occ = ThreeSectionContextManager(include_images=False)
        ctx_occ.reset("Pick red_cube and place on blue_zone.", DEFAULT_PRIMITIVES_DOC)
        snap_occ = _make_snapshot(
            epoch_id=1,
            objects=[
                _make_obj("red_cube", (0.45, 0.05, 0.03), status="occluded"),
                _make_obj("blue_zone", (0.45, -0.15, 0.005)),
            ],
        )
        r_occ = await sim.generate(
            ctx_occ.build_messages(snap_occ), epoch_id=1, request_id="r_occ", snapshot=snap_occ
        )
        assert r_occ.commands[0].name == "wait"
        assert r_occ.commands[0].tier == "T0_READONLY"

        # Heartbeat edge case: nominal in-flight motion -> keep_going.
        snap_hb = _make_snapshot(
            epoch_id=1,
            objects=[
                _make_obj("red_cube", (0.45, 0.05, 0.03), status="tracked"),
                _make_obj("blue_zone", (0.45, -0.15, 0.005)),
            ],
            in_flight_cmd=InFlightStatus(
                cmd_id="cmd_fly",
                remaining_time_ms=500.0,
                planned_end_pose=[0.45, 0.05, 0.16, 0.0, 0.0, 0.0, 1.0],
                eef_speed_mps=0.12,
                name="move_to",
                tier="T1_BLENDABLE",
                epoch_id=1,
            ),
        )
        r_hb = await sim.generate(
            ctx_occ.build_messages(snap_hb, trigger_reason="heartbeat"),
            epoch_id=1,
            request_id="r_hb",
            snapshot=snap_hb,
        )
        assert r_hb.commands[0].name == "keep_going"
        assert r_hb.commands[0].tier == "T0_READONLY"

        # Post-flush L1 target teleport replanning: heads to NEW perceived coordinates.
        ctx_fl = ThreeSectionContextManager(include_images=False)
        ctx_fl.reset("Pick red_cube and place on blue_zone.", DEFAULT_PRIMITIVES_DOC)
        ctx_fl.record_flush(
            FlushEvent(
                old_epoch=1,
                new_epoch=2,
                level="L1_SOFT_HOLD",
                reason="target_moved",
                actual_eef_pose=[0.40, 0.05, 0.22, 0.0, 0.0, 0.0, 1.0],
                contact_wrench_6d=None,
                aborted_cmd_ids=["cmd_old"],
                monotonic_ns=now_ns(),
            )
        )
        snap_tele = _make_snapshot(
            epoch_id=2,
            objects=[
                _make_obj("red_cube", (0.52, -0.06, 0.03), status="tracked"),
                _make_obj("blue_zone", (0.45, -0.18, 0.005)),
            ],
            eef_pose=[0.40, 0.05, 0.22, 0.0, 0.0, 0.0, 1.0],
        )
        r_tele = await sim.generate(
            ctx_fl.build_messages(snap_tele, trigger_reason="interrupt_flush"),
            epoch_id=2,
            request_id="r_tele",
            snapshot=snap_tele,
        )
        assert r_tele.commands[0].name == "move_to"
        assert r_tele.commands[0].args["target_xyz"][0] == pytest.approx(0.52, abs=1e-3)
        assert r_tele.commands[0].args["target_xyz"][1] == pytest.approx(-0.06, abs=1e-3)

        # Post-flush L2 collision recovery: low EEF emits safe upward retract first.
        ctx_l2 = ThreeSectionContextManager(include_images=False)
        ctx_l2.reset("Pick red_cube and place on blue_zone.", DEFAULT_PRIMITIVES_DOC)
        ctx_l2.record_flush(
            FlushEvent(
                old_epoch=2,
                new_epoch=3,
                level="L2_COMPLIANT_ABORT",
                reason="force_spike_12n",
                actual_eef_pose=[0.44, 0.04, 0.08, 0.0, 0.0, 0.0, 1.0],
                contact_wrench_6d=[0.0, 0.0, 12.0, 0.0, 0.0, 0.0],
                aborted_cmd_ids=["cmd_descend"],
                monotonic_ns=now_ns(),
            )
        )
        snap_l2 = _make_snapshot(
            epoch_id=3,
            objects=[
                _make_obj("red_cube", (0.45, 0.05, 0.03), status="tracked"),
                _make_obj("blue_zone", (0.45, -0.15, 0.005)),
            ],
            eef_pose=[0.44, 0.04, 0.08, 0.0, 0.0, 0.0, 1.0],
        )
        r_l2 = await sim.generate(
            ctx_l2.build_messages(snap_l2, trigger_reason="interrupt_flush"),
            epoch_id=3,
            request_id="r_l2",
            snapshot=snap_l2,
        )
        assert r_l2.commands[0].name == "move_to"
        assert r_l2.commands[0].args["target_xyz"][2] >= 0.22

        # Lookahead edge case: plans NEXT phase (descend) from planned_end_pose while mid-flight to hover.
        snap_la = _make_snapshot(
            epoch_id=1,
            objects=[
                _make_obj("red_cube", (0.45, 0.05, 0.03), status="tracked"),
                _make_obj("blue_zone", (0.45, -0.15, 0.005)),
            ],
            eef_pose=[0.39, 0.02, 0.24, 0.0, 0.0, 0.0, 1.0],
            in_flight_cmd=InFlightStatus(
                cmd_id="cmd_hover",
                remaining_time_ms=180.0,
                planned_end_pose=[0.45, 0.05, 0.16, 0.0, 0.0, 0.0, 1.0],
                eef_speed_mps=0.12,
                name="move_to",
                tier="T1_BLENDABLE",
                epoch_id=1,
            ),
        )
        r_la = await sim.generate(
            ctx_occ.build_messages(snap_la, trigger_reason="lookahead"),
            epoch_id=1,
            request_id="r_la",
            snapshot=snap_la,
        )
        assert r_la.commands[0].name == "move_to"
        assert r_la.commands[0].args["target_xyz"] == pytest.approx([0.45, 0.05, 0.025], abs=1e-3)

    asyncio.run(_run())


# ----------------------------------------------------------------------
# 6. PreemptableVLLMClient against real local aiohttp Mock OpenAI SSE Server
# ----------------------------------------------------------------------


def test_vllm_client_real_sse_streaming_tool_calls_and_abort() -> None:
    async def _run() -> None:
        captured_requests: list[dict[str, Any]] = []
        abort_posts: list[dict[str, Any]] = []
        server_saw_disconnect = asyncio.Event()
        mode_state = {"mode": "json"}

        async def handle_completions(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            captured_requests.append(body)

            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream; charset=utf-8"},
            )
            await resp.prepare(request)

            mode = mode_state["mode"]
            if mode == "json":
                chunks = [
                    '{"name":"move_to","args":{"target_xyz":[0.45,0.05,0.18]},',
                    '"tier":"T1_BLENDABLE","blend_radius_m":0.025}',
                ]
                for piece in chunks:
                    ev = {
                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]
                    }
                    await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    await asyncio.sleep(0.01)
                final_ev = {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 512,
                        "completion_tokens": 24,
                        "prompt_tokens_details": {"cached_tokens": 384},
                    },
                }
                await resp.write(f"data: {json.dumps(final_ev)}\n\n".encode("utf-8"))
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                return resp

            if mode == "tool_call":
                deltas = [
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {"name": "grasp", "arguments": '{"label":'},
                                        }
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ]
                    },
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "function": {"arguments": '"red_cube"}'},
                                        }
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {"prompt_tokens": 400, "completion_tokens": 14, "cached_tokens": 300},
                    },
                ]
                for ev in deltas:
                    await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    await asyncio.sleep(0.01)
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                return resp

            # mode == "slow_abort": stream tokens slowly until client disconnects.
            try:
                for i in range(200):
                    ev = {
                        "choices": [
                            {"index": 0, "delta": {"content": f"tok{i} "}, "finish_reason": None}
                        ]
                    }
                    await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    await asyncio.sleep(0.02)
            except (ConnectionResetError, asyncio.CancelledError, OSError):
                server_saw_disconnect.set()
            return resp

        async def handle_abort(request: web.Request) -> web.Response:
            abort_posts.append(await request.json())
            return web.json_response({"ok": True})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_completions)
        app.router.add_post("/v1/abort", handle_abort)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        client = PreemptableVLLMClient(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="fast-rua-qwen27b",
            enable_thinking=False,
            send_abort_endpoint=True,
            default_latency_ms=350.0,
        )

        try:
            msgs = [
                {"role": "system", "content": "Static system prompt"},
                {"role": "user", "content": "[RCR_HISTORY]\n\n[DYNAMIC_STATE] epoch_id=3 trigger=lookahead"},
            ]

            # 1. JSON content SSE stream.
            mode_state["mode"] = "json"
            r1 = await client.generate(msgs, epoch_id=3, request_id="vllm_req_1")
            assert not r1.aborted
            assert len(r1.commands) == 1
            assert r1.commands[0].name == "move_to"
            assert r1.commands[0].epoch_id == 3
            assert r1.commands[0].tier == "T1_BLENDABLE"
            assert r1.commands[0].blend_radius_m == pytest.approx(0.025)
            assert r1.commands[0].args["target_xyz"] == [0.45, 0.05, 0.18]
            assert r1.prompt_tokens == 512
            assert r1.cached_tokens == 384
            assert r1.completion_tokens == 24
            assert r1.ttft_ms > 0.0

            # Verify Fast-RUA non-thinking vLLM parameters were sent accurately.
            req_body = captured_requests[0]
            assert req_body["model"] == "fast-rua-qwen27b"
            assert req_body["stream"] is True
            assert req_body["stream_options"] == {"include_usage": True}
            assert req_body["chat_template_kwargs"] == {"enable_thinking": False}

            # 2. Tool-call SSE stream.
            mode_state["mode"] = "tool_call"
            r2 = await client.generate(msgs, epoch_id=4, request_id="vllm_req_2")
            assert not r2.aborted
            assert len(r2.commands) == 1
            assert r2.commands[0].name == "grasp"
            assert r2.commands[0].tier == "T2_BARRIER"
            assert r2.commands[0].epoch_id == 4
            assert r2.commands[0].args == {"label": "red_cube"}
            assert r2.cached_tokens == 300

            ema_before_abort = client.get_ema_latency_ms()

            # 3. Real mid-flight HTTP SSE cancellation!
            mode_state["mode"] = "slow_abort"
            gen_task = asyncio.create_task(
                client.generate(msgs, epoch_id=5, request_id="vllm_req_abort")
            )
            await asyncio.sleep(0.06)

            t0 = time.monotonic()
            ok = await client.abort_request("vllm_req_abort", reason="flush_l2_force")
            r3 = await gen_task
            cancel_ms = (time.monotonic() - t0) * 1000.0

            assert ok is True
            assert r3.aborted is True
            assert r3.abort_reason == "flush_l2_force"
            assert r3.commands == []
            assert cancel_ms < 100.0
            assert client.get_ema_latency_ms() == ema_before_abort

            # Wait briefly for best-effort /v1/abort POST and disconnect detection.
            await asyncio.sleep(0.08)
            assert any(p.get("request_id") == "vllm_req_abort" for p in abort_posts)
            assert server_saw_disconnect.is_set()
        finally:
            await client.aclose()
            await runner.cleanup()

    asyncio.run(_run())


# ----------------------------------------------------------------------
# 7. AsyncScheduler Milestone 1 Baseline & Flush Preemption Hook
# ----------------------------------------------------------------------


def test_async_scheduler_m1_episode_and_flush_abort_hook() -> None:
    async def _run() -> None:
        hal = MockRobotHAL()
        perc = MockPerceptionSource(objects=[_make_obj("red_cube", (0.45, 0.05, 0.03))])
        guard = MockFlushController(initial_epoch=1)
        ctx = ThreeSectionContextManager(include_images=False)
        sim = SimulatedPreemptableLLMClient(
            prefill_hit_ms=5.0,
            prefill_miss_ms=10.0,
            decode_ms=5.0,
            jitter_ms=0.0,
            chunk_interval_ms=2.0,
        )
        recorder = MockEventRecorder()

        sched = AsyncScheduler(
            hal=hal,
            perception=perc,
            flush_guard=guard,
            context_manager=ctx,
            inference_client=sim,
            recorder=recorder,
            config=SchedulerConfig(mode="m1_sequential", max_steps=15, timeout_s=5.0),
        )

        # Verify M2 lookahead / heartbeat helper hooks.
        assert sched.compute_lookahead_window_ms() == pytest.approx(
            sim.get_ema_latency_ms() + sched.config.lookahead_margin_ms, abs=0.1
        )
        st_look = RobotState(
            monotonic_ns=now_ns(),
            eef_pose=[0.35, 0.0, 0.30, 0.0, 0.0, 0.0, 1.0],
            eef_vel=[0.0] * 6,
            eef_speed_mps=0.1,
            gripper_width=0.08,
            wrench_6d=[0.0] * 6,
            in_flight_cmd=InFlightStatus(
                cmd_id="c1",
                remaining_time_ms=120.0,
                planned_end_pose=[0.45, 0.05, 0.16, 0.0, 0.0, 0.0, 1.0],
                eef_speed_mps=0.1,
                name="move_to",
                tier="T1_BLENDABLE",
                epoch_id=1,
            ),
        )
        assert sched.should_trigger_lookahead(st_look) is True
        assert (
            sched.should_trigger_heartbeat(last_infer_ns=0, now_monotonic_ns=2_000_000_000) is True
        )

        # Test on_flush hook immediately cancels a stalled in-flight inference!
        ctx.reset("Pick red_cube", DEFAULT_PRIMITIVES_DOC)
        sim.inject_stall(1500.0)
        snap = perc.get_snapshot(epoch_id=guard.epoch_id)
        msgs = ctx.build_messages(snap, trigger_reason="initial")
        in_flight_task = asyncio.create_task(
            sim.generate(msgs, epoch_id=guard.epoch_id, request_id="req_flush_hook", snapshot=snap)
        )
        await asyncio.sleep(0.05)

        t0 = time.monotonic()
        guard.trigger_flush(
            "L1_SOFT_HOLD", "target_teleported", hal.get_state(), aborted_cmd_ids=["c_old"]
        )
        resp_aborted = await in_flight_task
        assert resp_aborted.aborted is True
        assert resp_aborted.abort_reason == "target_teleported"
        assert (time.monotonic() - t0) * 1000.0 < 50.0
        assert not ctx.has_pending_ghosts()
        assert any("ABORTED_BY_FLUSH" in ln for ln in ctx.get_rcr_lines())

        # Test cross-thread on_flush preemption (simulating 500 Hz HAL thread firing flush)!
        sim.inject_stall(1500.0)
        snap2 = perc.get_snapshot(epoch_id=guard.epoch_id)
        msgs2 = ctx.build_messages(snap2, trigger_reason="lookahead")
        bg_task = asyncio.create_task(
            sim.generate(msgs2, epoch_id=guard.epoch_id, request_id="req_xthread", snapshot=snap2)
        )
        await asyncio.sleep(0.05)

        t_x0 = time.monotonic()
        flusher = threading.Thread(
            target=guard.trigger_flush,
            args=("L2_COMPLIANT_ABORT", "hal_thread_force_spike", hal.get_state(), ["c_hal"]),
        )
        flusher.start()
        resp_x = await bg_task
        flusher.join(timeout=1.0)
        assert resp_x.aborted is True
        assert resp_x.abort_reason == "hal_thread_force_spike"
        assert (time.monotonic() - t_x0) * 1000.0 < 50.0
        assert not ctx.has_pending_ghosts()

        # Run a full M1 sequential episode cleanly.
        hal.start()
        perc.start()
        hal.goal_reached = False

        orig_send = hal.send_motion

        def _tracking_send(cmd: ActionCommand) -> CommandResult:
            res = orig_send(cmd)
            if cmd.name == "grasp":
                hal.goal_reached = True
            return res

        hal.send_motion = _tracking_send  # type: ignore[method-assign]

        def _sync_snapshot(epoch_id: int) -> WorldSnapshot:
            ts = now_ns()
            st = hal.get_state()
            return WorldSnapshot(
                monotonic_ns=ts,
                epoch_id=epoch_id,
                rgb_frames={"agentview": b"\xff\xd8A\xff\xd9"},
                scene_objects=list(perc.objects),
                eef_pose=list(st.eef_pose),
                gripper_width=st.gripper_width,
                wrench_6d=list(st.wrench_6d),
                in_flight_cmd=st.in_flight_cmd,
                is_holding_object=st.gripper_width < 0.04,
            )

        perc.get_snapshot = _sync_snapshot  # type: ignore[method-assign]

        spec = TaskSpec(
            task_id="pick_red_cube_smoke",
            instruction="Pick up the red_cube.",
            objects=[],
            goal={},
            timeout_s=5.0,
        )
        eval_res = await sched.run_episode(spec)
        assert eval_res.success is True
        assert eval_res.mode == "async_m1"
        assert eval_res.total_commands >= 2
        assert eval_res.prefix_cache_hit_rate > 0.50
        assert len(recorder.get_events()) > 0

    asyncio.run(_run())


# ----------------------------------------------------------------------
# 8. Milestone 2: Self-Occlusion Recovery, Safe Grasp Z, & T2 Lookahead
# ----------------------------------------------------------------------


def test_sim_llm_self_occlusion_recovery_and_t2_lookahead() -> None:
    async def _run() -> None:
        sim = SimulatedPreemptableLLMClient(
            prefill_hit_ms=1.0,
            prefill_miss_ms=1.0,
            decode_ms=1.0,
            jitter_ms=0.0,
            chunk_interval_ms=1.0,
        )
        ctx = ThreeSectionContextManager(include_images=False)
        instr = "Sort both blocks: place red_cube onto red_zone and green_cube onto green_zone."
        ctx.reset(instr, DEFAULT_PRIMITIVES_DOC)

        # Simulate arm sitting at [0.53, 0.13, 0.16] blocking agentview ray to green_cube.
        red_placed = _make_obj("red_cube", (0.53, 0.13, 0.024), bbox=(0.048, 0.048, 0.048))
        green_occ = _make_obj(
            "green_cube", (0.38, 0.14, 0.024), bbox=(0.048, 0.048, 0.048), status="occluded"
        )
        red_zone = _make_obj("red_zone", (0.53, 0.13, 0.003), bbox=(0.11, 0.11, 0.006))
        green_zone = _make_obj("green_zone", (0.53, -0.13, 0.003), bbox=(0.11, 0.11, 0.006))

        snap_occ = _make_snapshot(
            epoch_id=1,
            objects=[red_placed, green_occ, red_zone, green_zone],
            eef_pose=[0.53, 0.13, 0.16, 1.0, 0.0, 0.0, 0.0],
        )

        # Turns 1 & 2 occluded: wait safely (protects transient external occlusion).
        r1 = await sim.generate(
            ctx.build_messages(snap_occ, trigger_reason="motion_complete"),
            epoch_id=1,
            request_id="occ_1",
            snapshot=snap_occ,
            task_instruction=instr,
        )
        r2 = await sim.generate(
            ctx.build_messages(snap_occ, trigger_reason="recovery"),
            epoch_id=1,
            request_id="occ_2",
            snapshot=snap_occ,
            task_instruction=instr,
        )
        assert r1.commands[0].name == "wait"
        assert r2.commands[0].name == "wait"

        # Turn 3 occluded while arm blocks view: emit safe clearing move_to([0.30, 0.0, 0.28]).
        r3 = await sim.generate(
            ctx.build_messages(snap_occ, trigger_reason="recovery"),
            epoch_id=1,
            request_id="occ_3",
            snapshot=snap_occ,
            task_instruction=instr,
        )
        assert r3.commands[0].name == "move_to"
        assert r3.commands[0].tier == "T1_BLENDABLE"
        assert r3.commands[0].args["target_xyz"] == [0.30, 0.0, 0.28]
        assert r3.commands[0].blend_radius_m == pytest.approx(0.035)

        # Safe grasp height on noisy cylinder perception (pos_z=0.044 > half bbox=0.028).
        ctx_cyl = ThreeSectionContextManager(include_images=False)
        cyl_instr = "Pick up the green_cylinder and place it onto the yellow_tray."
        ctx_cyl.reset(cyl_instr, DEFAULT_PRIMITIVES_DOC)
        snap_cyl = _make_snapshot(
            epoch_id=1,
            objects=[
                _make_obj("green_cylinder", (0.42, -0.14, 0.044), bbox=(0.048, 0.048, 0.056)),
                _make_obj("yellow_tray", (0.48, 0.14, 0.004), bbox=(0.13, 0.13, 0.008)),
            ],
            eef_pose=[0.42, -0.14, 0.18, 1.0, 0.0, 0.0, 0.0],
        )
        r_cyl = await sim.generate(
            ctx_cyl.build_messages(snap_cyl, trigger_reason="motion_complete"),
            epoch_id=1,
            request_id="cyl_descend",
            snapshot=snap_cyl,
            task_instruction=cyl_instr,
        )
        assert r_cyl.commands[0].name == "move_to"
        assert r_cyl.commands[0].args["target_xyz"][2] == pytest.approx(0.028, abs=1e-4)

        # Lookahead during T2_BARRIER grasp:
        # - Early (progress=0.10, remaining=420ms) -> keep_going.
        # - Tail (progress=0.60, remaining=140ms) -> speculative post-grasp lift!
        snap_grasp_early = _make_snapshot(
            epoch_id=1,
            objects=[
                _make_obj("green_cylinder", (0.42, -0.14, 0.028), bbox=(0.048, 0.048, 0.056)),
                _make_obj("yellow_tray", (0.48, 0.14, 0.004), bbox=(0.13, 0.13, 0.008)),
            ],
            eef_pose=[0.42, -0.14, 0.028, 1.0, 0.0, 0.0, 0.0],
            in_flight_cmd=InFlightStatus(
                cmd_id="cmd_g1",
                remaining_time_ms=420.0,
                planned_end_pose=[0.42, -0.14, 0.028, 1.0, 0.0, 0.0, 0.0],
                eef_speed_mps=0.0,
                name="grasp",
                tier="T2_BARRIER",
                epoch_id=1,
                progress=0.10,
            ),
        )
        r_ge = await sim.generate(
            ctx_cyl.build_messages(snap_grasp_early, trigger_reason="lookahead"),
            epoch_id=1,
            request_id="g_early",
            snapshot=snap_grasp_early,
            task_instruction=cyl_instr,
        )
        assert r_ge.commands[0].name == "keep_going"

        snap_grasp_late = _make_snapshot(
            epoch_id=1,
            objects=[
                _make_obj("green_cylinder", (0.42, -0.14, 0.028), bbox=(0.048, 0.048, 0.056)),
                _make_obj("yellow_tray", (0.48, 0.14, 0.004), bbox=(0.13, 0.13, 0.008)),
            ],
            eef_pose=[0.42, -0.14, 0.028, 1.0, 0.0, 0.0, 0.0],
            in_flight_cmd=InFlightStatus(
                cmd_id="cmd_g1",
                remaining_time_ms=140.0,
                planned_end_pose=[0.42, -0.14, 0.028, 1.0, 0.0, 0.0, 0.0],
                eef_speed_mps=0.0,
                name="grasp",
                tier="T2_BARRIER",
                epoch_id=1,
                progress=0.60,
            ),
        )
        r_gl = await sim.generate(
            ctx_cyl.build_messages(snap_grasp_late, trigger_reason="lookahead"),
            epoch_id=1,
            request_id="g_late",
            snapshot=snap_grasp_late,
            task_instruction=cyl_instr,
        )
        assert r_gl.commands[0].name == "lift"
        assert r_gl.commands[0].tier == "T1_BLENDABLE"
        assert r_gl.commands[0].blend_radius_m == pytest.approx(0.035)

        # Lookahead during late release on sort_two_blocks plans retract/next hover immediately.
        snap_rel_late = _make_snapshot(
            epoch_id=1,
            objects=[
                _make_obj("red_cube", (0.53, 0.13, 0.035), bbox=(0.048, 0.048, 0.048)),
                _make_obj("green_cube", (0.38, 0.14, 0.024), bbox=(0.048, 0.048, 0.048), status="occluded"),
                red_zone,
                green_zone,
            ],
            eef_pose=[0.53, 0.13, 0.040, 1.0, 0.0, 0.0, 0.0],
            is_holding=False,
            in_flight_cmd=InFlightStatus(
                cmd_id="cmd_rel1",
                remaining_time_ms=150.0,
                planned_end_pose=[0.53, 0.13, 0.040, 1.0, 0.0, 0.0, 0.0],
                eef_speed_mps=0.0,
                name="release",
                tier="T2_BARRIER",
                epoch_id=1,
                progress=0.65,
            ),
        )
        r_rl = await sim.generate(
            ctx.build_messages(snap_rel_late, trigger_reason="lookahead"),
            epoch_id=1,
            request_id="rel_late",
            snapshot=snap_rel_late,
            task_instruction=instr,
        )
        assert r_rl.commands[0].name == "move_to"
        assert r_rl.commands[0].args["target_xyz"] == [0.32, 0.0, 0.22]
        assert r_rl.commands[0].blend_radius_m == pytest.approx(0.035)

        # Even if snapshot still reports is_holding=True while release is in-flight, never emit a duplicate release.
        snap_rel_stale_hold = _make_snapshot(
            epoch_id=1,
            objects=[
                _make_obj("red_cube", (0.53, 0.13, 0.040), bbox=(0.048, 0.048, 0.048)),
                _make_obj("green_cube", (0.38, 0.14, 0.024), bbox=(0.048, 0.048, 0.048), status="tracked"),
                red_zone,
                green_zone,
            ],
            eef_pose=[0.53, 0.13, 0.040, 1.0, 0.0, 0.0, 0.0],
            is_holding=True,
            in_flight_cmd=InFlightStatus(
                cmd_id="cmd_rel1",
                remaining_time_ms=180.0,
                planned_end_pose=[0.53, 0.13, 0.040, 1.0, 0.0, 0.0, 0.0],
                eef_speed_mps=0.0,
                name="release",
                tier="T2_BARRIER",
                epoch_id=1,
                progress=0.55,
            ),
        )
        r_no_dup_rel = await sim.generate(
            ctx.build_messages(snap_rel_stale_hold, trigger_reason="lookahead"),
            epoch_id=1,
            request_id="rel_no_dup",
            snapshot=snap_rel_stale_hold,
            task_instruction=instr,
        )
        assert r_no_dup_rel.commands[0].name != "release"

        # Aerial noisy held_h / pad bbox must still clamp place_z cleanly for a single descent.
        ctx_obs = ThreeSectionContextManager(include_images=False)
        obs_instr = "Pick up the orange_block over the divider and place it onto the purple_pad."
        ctx_obs.reset(obs_instr, DEFAULT_PRIMITIVES_DOC)
        snap_noisy_place = _make_snapshot(
            epoch_id=1,
            objects=[
                _make_obj("orange_block", (0.555, 0.02, 0.24), bbox=(0.06, 0.06, 0.14)),
                _make_obj("divider", (0.45, 0.0, 0.055), bbox=(0.03, 0.24, 0.11)),
                _make_obj("purple_pad", (0.555, 0.02, 0.003), bbox=(0.12, 0.12, 0.045)),
            ],
            eef_pose=[0.555, 0.02, 0.24, 1.0, 0.0, 0.0, 0.0],
            is_holding=True,
        )
        r_place = await sim.generate(
            ctx_obs.build_messages(snap_noisy_place, trigger_reason="lookahead"),
            epoch_id=1,
            request_id="noisy_place",
            snapshot=snap_noisy_place,
            task_instruction=obs_instr,
        )
        assert r_place.commands[0].name == "move_to"
        assert 0.030 <= r_place.commands[0].args["target_xyz"][2] <= 0.050

        # Closed empty fingers (e.g., after mid-air drop) must reopen via `release` before descending!
        snap_closed_empty = _make_snapshot(
            epoch_id=2,
            objects=[
                _make_obj("red_cube", (0.45, -0.10, 0.024), bbox=(0.048, 0.048, 0.048)),
                _make_obj("blue_zone", (0.46, 0.13, 0.003), bbox=(0.12, 0.12, 0.006)),
            ],
            eef_pose=[0.45, -0.10, 0.18, 1.0, 0.0, 0.0, 0.0],
            gripper_width=0.045,
            is_holding=False,
        )
        ctx_drop = ThreeSectionContextManager(include_images=False)
        drop_instr = "Pick up the red_cube and place it onto the blue_zone."
        ctx_drop.reset(drop_instr, DEFAULT_PRIMITIVES_DOC)
        r_reopen = await sim.generate(
            ctx_drop.build_messages(snap_closed_empty, trigger_reason="interrupt_flush"),
            epoch_id=2,
            request_id="reopen_before_pick",
            snapshot=snap_closed_empty,
            task_instruction=drop_instr,
        )
        assert r_reopen.commands[0].name == "release"
        assert r_reopen.commands[0].tier == "T2_BARRIER"
        assert r_reopen.commands[0].args["width_m"] == pytest.approx(0.08)
        assert r_reopen.commands[0].rationale == "reopen_closed_gripper_before_pick"

    asyncio.run(_run())


# ----------------------------------------------------------------------
# 9. Milestone 2: Skydive Lookahead Overlap, Flush Preemption, T2 Staging, Stall
# ----------------------------------------------------------------------


class _TimedMotionMockHAL(MockRobotHAL):
    """Real-time wall-clock mock HAL with smooth decel profile, T1 blending, and T2 execution."""

    def __init__(
        self,
        *,
        t1_duration_s: float = 0.60,
        t2_duration_s: float = 0.22,
        objects: Optional[list[SceneObject]] = None,
    ) -> None:
        super().__init__()
        self.t1_duration_s = float(t1_duration_s)
        self.t2_duration_s = float(t2_duration_s)
        self.objects = objects or []
        self._active_cmd: Optional[ActionCommand] = None
        self._start_t: float = 0.0
        self._duration_s: float = 0.0
        self._start_xyz: list[float] = [0.35, 0.0, 0.30]
        self._end_xyz: list[float] = [0.35, 0.0, 0.30]
        self.is_holding: bool = False
        self.held_obj: Optional[SceneObject] = None
        self.dispatch_log: list[tuple[ActionCommand, float, float]] = []  # (cmd, time_s, speed_at_dispatch)

    def _refresh(self) -> None:
        if self._active_cmd is None:
            self.in_flight = None
            return
        now = time.monotonic()
        elapsed = now - self._start_t
        if elapsed >= self._duration_s:
            # Motion completed.
            self.eef_pose[0], self.eef_pose[1], self.eef_pose[2] = self._end_xyz
            if self._active_cmd.name == "grasp":
                self.gripper_width = 0.02
                self.is_holding = True
                lbl = self._active_cmd.args.get("label") or self._active_cmd.args.get("object_label")
                self.held_obj = next((o for o in self.objects if o.label == lbl), None)
            elif self._active_cmd.name == "release":
                self.gripper_width = 0.08
                self.is_holding = False
                if self.held_obj is not None:
                    self.held_obj.pos_xyz = (self.eef_pose[0], self.eef_pose[1], 0.024)
                    self.held_obj = None
            if self.held_obj is not None:
                self.held_obj.pos_xyz = (self.eef_pose[0], self.eef_pose[1], self.eef_pose[2])
            self._active_cmd = None
            self.in_flight = None
            self.motion_mode = "idle"
            return

        frac = max(0.0, min(1.0, elapsed / max(self._duration_s, 1e-6)))
        rem_ms = max(0.0, (self._duration_s - elapsed) * 1000.0)
        for i in range(3):
            self.eef_pose[i] = self._start_xyz[i] + frac * (self._end_xyz[i] - self._start_xyz[i])
        if self.held_obj is not None:
            self.held_obj.pos_xyz = (self.eef_pose[0], self.eef_pose[1], self.eef_pose[2])

        # Smooth deceleration profile: cruise 0.16 m/s in first half, smooth ease-out < 0.08 m/s in final 300ms,
        # reaching <= 0.015 m/s in the final 30ms.
        if self._active_cmd.tier == "T2_BARRIER":
            speed = 0.0
        elif rem_ms > 300.0:
            speed = 0.16
        elif rem_ms > 30.0:
            speed = 0.015 + 0.055 * ((rem_ms - 30.0) / 270.0)
        else:
            speed = 0.01

        self.in_flight = InFlightStatus(
            cmd_id=self._active_cmd.cmd_id,
            remaining_time_ms=rem_ms,
            planned_end_pose=list(self._end_xyz) + [1.0, 0.0, 0.0, 0.0],
            eef_speed_mps=speed,
            name=self._active_cmd.name,
            tier=self._active_cmd.tier,
            epoch_id=self._active_cmd.epoch_id,
            progress=frac,
            started_ns=now_ns(),
        )

    def get_state(self) -> RobotState:
        self._refresh()
        return RobotState(
            monotonic_ns=now_ns(),
            eef_pose=list(self.eef_pose),
            eef_vel=[0.0] * 6,
            eef_speed_mps=0.0 if self.in_flight is None else self.in_flight.eef_speed_mps,
            gripper_width=self.gripper_width,
            wrench_6d=list(self.wrench_6d),
            in_flight_cmd=self.in_flight,
            is_holding_object=self.is_holding,
            motion_mode=self.motion_mode,
        )

    def send_motion(self, cmd: ActionCommand) -> CommandResult:
        self._refresh()
        cur_speed = 0.0 if self.in_flight is None else self.in_flight.eef_speed_mps
        self.dispatched.append(cmd)
        self.dispatch_log.append((cmd, time.monotonic(), cur_speed))

        if cmd.name in ("keep_going", "wait", "done"):
            return CommandResult(cmd_id=cmd.cmd_id, epoch_id=cmd.epoch_id, status="noop")

        was_blending = (
            cmd.tier == "T1_BLENDABLE"
            and self._active_cmd is not None
            and self._active_cmd.tier == "T1_BLENDABLE"
        )
        self._start_xyz = list(self.eef_pose[:3])
        if "target_xyz" in cmd.args:
            tx, ty, tz = cmd.args["target_xyz"]
            self._end_xyz = [float(tx), float(ty), float(tz)]
        else:
            self._end_xyz = list(self.eef_pose[:3])

        self._active_cmd = cmd
        self._start_t = time.monotonic()
        self._duration_s = self.t1_duration_s if cmd.tier == "T1_BLENDABLE" else self.t2_duration_s
        self.motion_mode = "blending" if was_blending else "moving"
        self._refresh()
        return CommandResult(
            cmd_id=cmd.cmd_id,
            epoch_id=cmd.epoch_id,
            status="blended" if was_blending else "accepted",
            actual_eef_pose=list(self.eef_pose),
        )

    def soft_hold(self, reason: str = "") -> RobotState:
        self._refresh()
        self._active_cmd = None
        self.in_flight = None
        self.motion_mode = "soft_hold"
        return self.get_state()


class _BarrierEnforcingFlushController(MockFlushController):
    """MockFlushController enforcing Tier 2 execution barrier speed <= max_barrier_speed_mps."""

    def __init__(self, initial_epoch: int = 1, max_barrier_speed_mps: float = 0.02) -> None:
        super().__init__(initial_epoch=initial_epoch)
        self.max_barrier_speed_mps = max_barrier_speed_mps
        self.barrier_rejections: int = 0

    def validate_command(self, cmd: ActionCommand, state: RobotState) -> tuple[bool, str]:
        ok, reason = super().validate_command(cmd, state)
        if not ok:
            return False, reason
        if cmd.tier == "T2_BARRIER":
            if state.eef_speed_mps > self.max_barrier_speed_mps:
                self.barrier_rejections += 1
                return (
                    False,
                    f"rejected_barrier: eef_speed_mps={state.eef_speed_mps:.3f} > {self.max_barrier_speed_mps}",
                )
            if state.in_flight_cmd is not None and state.in_flight_cmd.remaining_time_ms > 40.0:
                self.barrier_rejections += 1
                return (
                    False,
                    f"rejected_barrier: remaining_time_ms={state.in_flight_cmd.remaining_time_ms:.1f}",
                )
        return True, "ok"


def _wire_sync_perception(hal: _TimedMotionMockHAL, perc: MockPerceptionSource) -> None:
    def _snap(epoch_id: int) -> WorldSnapshot:
        st = hal.get_state()
        ts = now_ns()
        return WorldSnapshot(
            monotonic_ns=ts,
            epoch_id=epoch_id,
            rgb_frames={"agentview": b"\xff\xd8A\xff\xd9"},
            scene_objects=list(perc.objects),
            eef_pose=list(st.eef_pose),
            gripper_width=st.gripper_width,
            wrench_6d=list(st.wrench_6d),
            in_flight_cmd=st.in_flight_cmd,
            eef_speed_mps=st.eef_speed_mps,
            is_holding_object=st.is_holding_object,
        )

    perc.get_snapshot = _snap  # type: ignore[method-assign]


def test_m2_lookahead_overlap_and_blending_low_idle_gap() -> None:
    async def _run() -> None:
        red = _make_obj("red_cube", (0.45, -0.12, 0.024), bbox=(0.048, 0.048, 0.048))
        zone = _make_obj("blue_zone", (0.46, 0.13, 0.003), bbox=(0.12, 0.12, 0.006))
        hal = _TimedMotionMockHAL(t1_duration_s=0.60, t2_duration_s=0.22, objects=[red, zone])
        perc = MockPerceptionSource(objects=[red, zone])
        _wire_sync_perception(hal, perc)
        guard = _BarrierEnforcingFlushController(initial_epoch=1, max_barrier_speed_mps=0.02)
        ctx = ThreeSectionContextManager(include_images=False)
        sim = SimulatedPreemptableLLMClient(
            prefill_hit_ms=60.0,
            prefill_miss_ms=100.0,
            decode_ms=160.0,
            jitter_ms=0.0,
            chunk_interval_ms=5.0,
            default_latency_ms=240.0,
        )
        recorder = MockEventRecorder()

        def _check_goal() -> tuple[bool, dict[str, Any]]:
            placed = (
                not hal.is_holding
                and abs(red.pos_xyz[0] - zone.pos_xyz[0]) < 0.05
                and abs(red.pos_xyz[1] - zone.pos_xyz[1]) < 0.05
            )
            return placed, {}

        hal.check_goal = _check_goal  # type: ignore[method-assign]

        sched = AsyncScheduler(
            hal=hal,
            perception=perc,
            flush_guard=guard,
            context_manager=ctx,
            inference_client=sim,
            recorder=recorder,
            config=SchedulerConfig(
                mode="m2_lookahead",
                lookahead_margin_ms=40.0,
                lookahead_speed_threshold_mps=0.08,
                poll_interval_ms=10.0,
                max_steps=30,
                timeout_s=15.0,
            ),
        )

        spec = TaskSpec(
            task_id="m2_blend_test",
            instruction="Pick up the red_cube and place it onto the blue_zone.",
            objects=[],
            goal={},
            timeout_s=15.0,
        )
        res = await sched.run_episode(spec)

        assert res.success is True
        assert res.mode == "async_m2"
        assert res.blended_commands >= 2
        assert res.mean_idle_gap_ms < 50.0
        # Bug #2 check: zero pending ghosts remain in ContextManager at episode end (even on early goal_ok).
        assert ctx.has_pending_ghosts() is False
        # Bug #4 check: every dispatched command (including blended and final) has a recorded "settled" event!
        evts = recorder.get_events()
        dispatched_ids = [
            e.payload["cmd_id"] for e in evts if e.stream == "execution" and e.event_type == "dispatched"
        ]
        settled_ids = {
            e.payload["cmd_id"] for e in evts if e.stream == "execution" and e.event_type == "settled"
        }
        assert len(dispatched_ids) >= 4
        assert set(dispatched_ids).issubset(settled_ids)
        # Verify lookahead triggers actually occurred during the episode.
        started_events = [
            e for e in evts if e.stream == "inference" and e.event_type == "started"
        ]
        assert any(e.payload.get("trigger") == "lookahead" for e in started_events)

    asyncio.run(_run())


def test_m2_mid_lookahead_l1_flush_preemption() -> None:
    async def _run() -> None:
        red = _make_obj("red_cube", (0.45, -0.12, 0.024), bbox=(0.048, 0.048, 0.048))
        zone = _make_obj("blue_zone", (0.46, 0.13, 0.003), bbox=(0.12, 0.12, 0.006))
        hal = _TimedMotionMockHAL(t1_duration_s=0.55, t2_duration_s=0.18, objects=[red, zone])
        perc = MockPerceptionSource(objects=[red, zone])
        _wire_sync_perception(hal, perc)
        guard = _BarrierEnforcingFlushController(initial_epoch=1, max_barrier_speed_mps=0.02)
        ctx = ThreeSectionContextManager(include_images=False)
        sim = SimulatedPreemptableLLMClient(
            prefill_hit_ms=80.0,
            prefill_miss_ms=100.0,
            decode_ms=180.0,
            jitter_ms=0.0,
            chunk_interval_ms=5.0,
            default_latency_ms=260.0,
        )
        recorder = MockEventRecorder()

        def _check_goal() -> tuple[bool, dict[str, Any]]:
            placed = (
                not hal.is_holding
                and abs(red.pos_xyz[0] - zone.pos_xyz[0]) < 0.05
                and abs(red.pos_xyz[1] - zone.pos_xyz[1]) < 0.05
            )
            return placed, {}

        hal.check_goal = _check_goal  # type: ignore[method-assign]

        sched = AsyncScheduler(
            hal=hal,
            perception=perc,
            flush_guard=guard,
            context_manager=ctx,
            inference_client=sim,
            recorder=recorder,
            config=SchedulerConfig(
                mode="m2_lookahead",
                lookahead_margin_ms=40.0,
                poll_interval_ms=10.0,
                max_steps=40,
                timeout_s=15.0,
            ),
        )

        flush_time: list[float] = []

        async def _inject_flush_mid_lookahead() -> None:
            # Wait until the first lookahead inference starts, then wait ~50% (~120ms) and fire L1 flush.
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                evts = recorder.get_events()
                if any(
                    e.stream == "inference"
                    and e.event_type == "started"
                    and e.payload.get("trigger") == "lookahead"
                    for e in evts
                ):
                    break
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.12)
            # Teleport cube and trigger L1 soft hold flush!
            red.pos_xyz = (0.50, -0.06, 0.024)
            st = hal.soft_hold("target_moved")
            flush_time.append(time.monotonic())
            guard.trigger_flush("L1_SOFT_HOLD", "target_moved", st)

        spec = TaskSpec(
            task_id="m2_l1_flush_test",
            instruction="Pick up the red_cube and place it onto the blue_zone.",
            objects=[],
            goal={},
            timeout_s=15.0,
        )
        ep_task = asyncio.create_task(sched.run_episode(spec))
        inj_task = asyncio.create_task(_inject_flush_mid_lookahead())
        res = await ep_task
        await inj_task

        assert len(flush_time) == 1
        assert res.success is True
        assert res.flush_count >= 1
        assert res.aborted_inferences >= 1
        assert ctx.has_pending_ghosts() is False
        assert guard.epoch_id >= 2
        # Zero stale-epoch (epoch 1) commands may be dispatched AFTER the flush!
        t_flush = flush_time[0]
        post_flush_cmds = [cmd for cmd, ts, _ in hal.dispatch_log if ts > t_flush]
        assert len(post_flush_cmds) >= 1
        assert all(cmd.epoch_id >= 2 for cmd in post_flush_cmds)

    asyncio.run(_run())


def test_m2_tier2_barrier_staging_waits_for_settle() -> None:
    async def _run() -> None:
        red = _make_obj("red_cube", (0.45, -0.12, 0.024), bbox=(0.048, 0.048, 0.048))
        zone = _make_obj("blue_zone", (0.46, 0.13, 0.003), bbox=(0.12, 0.12, 0.006))
        hal = _TimedMotionMockHAL(t1_duration_s=0.50, t2_duration_s=0.15, objects=[red, zone])
        # Start hovering right above red_cube so first motion is descend -> lookahead emits grasp T2_BARRIER!
        hal.eef_pose = [0.45, -0.12, 0.16, 1.0, 0.0, 0.0, 0.0]

        # Force high speed (0.12 m/s) during the middle of descend until final 30 ms so grasp MUST stage!
        orig_refresh = hal._refresh

        def _high_speed_refresh() -> None:
            orig_refresh()
            if (
                hal.in_flight is not None
                and hal.in_flight.tier == "T1_BLENDABLE"
                and hal.in_flight.remaining_time_ms > 35.0
            ):
                hal.in_flight.eef_speed_mps = 0.12

        hal._refresh = _high_speed_refresh  # type: ignore[method-assign]

        perc = MockPerceptionSource(objects=[red, zone])
        _wire_sync_perception(hal, perc)
        guard = _BarrierEnforcingFlushController(initial_epoch=1, max_barrier_speed_mps=0.02)
        ctx = ThreeSectionContextManager(include_images=False)
        # Fast inference (~40ms) ensures lookahead emits grasp while remaining_time_ms ~ 200ms and speed = 0.12!
        sim = SimulatedPreemptableLLMClient(
            prefill_hit_ms=15.0,
            prefill_miss_ms=20.0,
            decode_ms=25.0,
            jitter_ms=0.0,
            chunk_interval_ms=5.0,
            default_latency_ms=220.0,
        )
        recorder = MockEventRecorder()

        def _check_goal() -> tuple[bool, dict[str, Any]]:
            return hal.is_holding, {}

        hal.check_goal = _check_goal  # type: ignore[method-assign]

        sched = AsyncScheduler(
            hal=hal,
            perception=perc,
            flush_guard=guard,
            context_manager=ctx,
            inference_client=sim,
            recorder=recorder,
            config=SchedulerConfig(
                mode="m2_lookahead",
                lookahead_margin_ms=40.0,
                poll_interval_ms=10.0,
                max_steps=15,
                timeout_s=8.0,
            ),
        )
        spec = TaskSpec(
            task_id="m2_t2_staging_test",
            instruction="Pick up the red_cube and place it onto the blue_zone.",
            objects=[],
            goal={},
            timeout_s=8.0,
        )
        res = await sched.run_episode(spec)

        assert res.success is True
        # Grasp was staged during high-speed approach and ONLY dispatched once eef_speed_mps <= 0.02!
        assert any(
            e.stream == "scheduler" and e.event_type == "barrier_staged"
            for e in recorder.get_events()
        )
        grasp_dispatches = [(c, spd) for c, _, spd in hal.dispatch_log if c.name == "grasp"]
        assert len(grasp_dispatches) >= 1
        assert all(spd <= 0.02 for _, spd in grasp_dispatches)

    asyncio.run(_run())


def test_m2_llm_stall_safety_no_deadlock_and_target_moved_guard() -> None:
    async def _run() -> None:
        red = _make_obj("red_cube", (0.45, -0.12, 0.024), bbox=(0.048, 0.048, 0.048))
        zone = _make_obj("blue_zone", (0.46, 0.13, 0.003), bbox=(0.12, 0.12, 0.006))
        hal = _TimedMotionMockHAL(t1_duration_s=0.35, t2_duration_s=0.15, objects=[red, zone])
        perc = MockPerceptionSource(objects=[red, zone])
        _wire_sync_perception(hal, perc)
        guard = _BarrierEnforcingFlushController(initial_epoch=1, max_barrier_speed_mps=0.02)
        ctx = ThreeSectionContextManager(include_images=False)
        sim = SimulatedPreemptableLLMClient(
            prefill_hit_ms=20.0,
            prefill_miss_ms=30.0,
            decode_ms=30.0,
            jitter_ms=0.0,
            chunk_interval_ms=5.0,
            default_latency_ms=150.0,
        )
        recorder = MockEventRecorder()

        def _check_goal() -> tuple[bool, dict[str, Any]]:
            placed = (
                not hal.is_holding
                and abs(red.pos_xyz[0] - zone.pos_xyz[0]) < 0.05
                and abs(red.pos_xyz[1] - zone.pos_xyz[1]) < 0.05
            )
            return placed, {}

        hal.check_goal = _check_goal  # type: ignore[method-assign]

        sched = AsyncScheduler(
            hal=hal,
            perception=perc,
            flush_guard=guard,
            context_manager=ctx,
            inference_client=sim,
            recorder=recorder,
            config=SchedulerConfig(
                mode="m2_lookahead",
                poll_interval_ms=10.0,
                max_steps=30,
                timeout_s=10.0,
            ),
        )

        # Verify target_moved_flush_m default is 0.02m and ignores held object movement.
        assert sched.config.target_moved_flush_m == pytest.approx(0.02)
        hal.is_holding = True
        hal.eef_pose = [0.45, -0.12, 0.05, 1.0, 0.0, 0.0, 0.0]
        epoch_before = guard.epoch_id
        sched.on_target_moved(red, 0.05)  # Held object moving with EEF -> must NOT flush!
        assert guard.epoch_id == epoch_before
        hal.is_holding = False
        hal.eef_pose = [0.35, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0]

        # Inject a 1.5s stall on the very first lookahead / inference and verify zero deadlock!
        sim.inject_stall(1500.0, count=1)
        spec = TaskSpec(
            task_id="m2_stall_test",
            instruction="Pick up the red_cube and place it onto the blue_zone.",
            objects=[],
            goal={},
            timeout_s=10.0,
        )
        t0 = time.monotonic()
        res = await sched.run_episode(spec)
        elapsed_s = time.monotonic() - t0

        assert res.success is True
        assert elapsed_s >= 1.5  # Confirms the 1.5s stall actually occurred.
        assert elapsed_s < 8.0   # Finished cleanly after stall ended without deadlock.

    asyncio.run(_run())


# ----------------------------------------------------------------------
# 10. Phase v1.1: E-Stop Halt, Inference Error Recovery, Destination Move,
#     Mid-Air Drop Detection, BarrierGate Wiring, & Prompt Schema Alignment
# ----------------------------------------------------------------------


def test_kv_prompt_schema_aligned_with_primitive_library() -> None:
    assert "approach_object" in DEFAULT_PRIMITIVES_DOC
    assert "transport_to" in DEFAULT_PRIMITIVES_DOC
    assert "place_on" in DEFAULT_PRIMITIVES_DOC
    assert "compliant_insert" in DEFAULT_PRIMITIVES_DOC
    assert "yaw_rad" in DEFAULT_PRIMITIVES_DOC
    assert "object_label" in DEFAULT_PRIMITIVES_DOC
    assert "target_quat" not in DEFAULT_PRIMITIVES_DOC
    assert "retreat" not in DEFAULT_SYSTEM_PREAMBLE


def test_l3_hard_estop_halts_scheduler_immediately_no_spin() -> None:
    async def _run() -> None:
        for mode in ("m2_lookahead", "m1_sequential"):
            red = _make_obj("red_cube", (0.45, -0.12, 0.024), bbox=(0.048, 0.048, 0.048))
            zone = _make_obj("blue_zone", (0.46, 0.13, 0.003), bbox=(0.12, 0.12, 0.006))
            hal = _TimedMotionMockHAL(t1_duration_s=0.50, t2_duration_s=0.20, objects=[red, zone])
            perc = MockPerceptionSource(objects=[red, zone])
            _wire_sync_perception(hal, perc)
            recorder = MockEventRecorder()
            guard = EpochFlushGuard(hal=hal, recorder=recorder, initial_epoch=1)
            ctx = ThreeSectionContextManager(include_images=False)
            sim = SimulatedPreemptableLLMClient(
                prefill_hit_ms=30.0,
                prefill_miss_ms=40.0,
                decode_ms=40.0,
                jitter_ms=0.0,
                chunk_interval_ms=5.0,
            )
            sched = AsyncScheduler(
                hal=hal,
                perception=perc,
                flush_guard=guard,
                context_manager=ctx,
                inference_client=sim,
                recorder=recorder,
                config=SchedulerConfig(mode=mode, max_steps=40, timeout_s=5.0),
            )

            async def _trigger_l3() -> None:
                await asyncio.sleep(0.06)
                guard.trigger_flush("L3_HARD_ESTOP", "critical_force_30n", hal.get_state())

            spec = TaskSpec(
                task_id=f"estop_test_{mode}",
                instruction="Pick up the red_cube and place it onto the blue_zone.",
                objects=[],
                goal={},
                timeout_s=5.0,
            )
            ep_task = asyncio.create_task(sched.run_episode(spec))
            inj_task = asyncio.create_task(_trigger_l3())
            res = await ep_task
            await inj_task

            assert res.success is False
            assert res.details["estop_latched"] is True
            assert res.details["steps"] <= 2
            assert any(
                e.stream == "scheduler" and e.event_type == "episode_halted_estop"
                for e in recorder.get_events()
            )
            assert sched.get_active_cmd() is None

    asyncio.run(_run())


def test_http_500_and_timeout_errors_caught_and_soft_hold_triggered() -> None:
    async def _run() -> None:
        server_mode = {"kind": "500"}

        async def handle_completions(request: web.Request) -> web.StreamResponse:
            if server_mode["kind"] == "500":
                return web.json_response({"error": "backend crashed"}, status=500)
            # Timeout mode: sleep longer than client timeout_s.
            await asyncio.sleep(2.0)
            return web.json_response({"choices": []})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_completions)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        try:
            for kind, sched_mode in (("500", "m2_lookahead"), ("timeout", "m1_sequential")):
                server_mode["kind"] = kind
                hal = MockRobotHAL()
                soft_hold_calls: list[str] = []
                orig_soft_hold = hal.soft_hold

                def _spy_soft_hold(reason: str = "", _orig=orig_soft_hold, _log=soft_hold_calls) -> RobotState:
                    _log.append(reason)
                    return _orig(reason=reason)

                hal.soft_hold = _spy_soft_hold  # type: ignore[method-assign]
                perc = MockPerceptionSource()
                recorder = MockEventRecorder()
                guard = EpochFlushGuard(hal=hal, recorder=recorder, initial_epoch=1)
                ctx = ThreeSectionContextManager(include_images=False)
                client = PreemptableVLLMClient(
                    base_url=f"http://127.0.0.1:{port}/v1",
                    model="fast-rua-qwen27b",
                    timeout_s=0.12 if kind == "timeout" else 2.0,
                )
                try:
                    sched = AsyncScheduler(
                        hal=hal,
                        perception=perc,
                        flush_guard=guard,
                        context_manager=ctx,
                        inference_client=client,
                        recorder=recorder,
                        config=SchedulerConfig(
                            mode=sched_mode,
                            max_consecutive_inference_errors=2,
                            inference_error_backoff_s=0.02,
                            max_steps=10,
                            timeout_s=4.0,
                        ),
                    )
                    spec = TaskSpec(
                        task_id=f"http_err_{kind}",
                        instruction="Pick up the red_cube.",
                        objects=[],
                        goal={},
                        timeout_s=4.0,
                    )
                    res = await sched.run_episode(spec)
                    assert res.success is False
                    assert res.details["inference_failed"] is True
                    assert len(soft_hold_calls) >= 1
                    err_evts = [
                        e
                        for e in recorder.get_events()
                        if e.stream == "inference" and e.event_type == "error"
                    ]
                    assert len(err_evts) >= 2
                finally:
                    await client.aclose()
        finally:
            await runner.cleanup()

    asyncio.run(_run())


def test_target_moved_preserves_trigger_and_detects_destination_move_while_holding() -> None:
    async def _run() -> None:
        red = _make_obj("red_cube", (0.43, -0.12, 0.024), bbox=(0.048, 0.048, 0.048))
        blue = _make_obj("blue_cube", (0.47, 0.10, 0.024), bbox=(0.048, 0.048, 0.048))
        hal = _TimedMotionMockHAL(t1_duration_s=0.45, t2_duration_s=0.15, objects=[red, blue])
        perc = MockPerceptionSource(objects=[red, blue])
        _wire_sync_perception(hal, perc)
        recorder = MockEventRecorder()
        guard = EpochFlushGuard(hal=hal, recorder=recorder, initial_epoch=1)
        ctx = ThreeSectionContextManager(include_images=False)
        sim = SimulatedPreemptableLLMClient(
            prefill_hit_ms=10.0,
            prefill_miss_ms=15.0,
            decode_ms=10.0,
            jitter_ms=0.0,
            chunk_interval_ms=2.0,
        )
        sched = AsyncScheduler(
            hal=hal,
            perception=perc,
            flush_guard=guard,
            context_manager=ctx,
            inference_client=sim,
            recorder=recorder,
            config=SchedulerConfig(mode="m2_lookahead", target_moved_flush_m=0.02),
        )

        # Robot is holding red_cube at [0.43, -0.12, 0.18].
        hal.is_holding = True
        hal.eef_pose = [0.43, -0.12, 0.18, 1.0, 0.0, 0.0, 0.0]
        red.pos_xyz = (0.43, -0.12, 0.18)

        # 1. Held object moving inside gripper (xy dist <= 0.09 m) must NOT trigger flush.
        ep0 = guard.epoch_id
        sched.on_target_moved(red, 0.05)
        assert guard.epoch_id == ep0

        # 2. Destination block (blue_cube at [0.47, 0.10], > 0.09 m away) moving > 2 cm while holding
        #    MUST trigger L1 flush and preserve pending_trigger == "interrupt_target_moved"!
        blue.pos_xyz = (0.52, 0.14, 0.024)
        sched.on_target_moved(blue, 0.064)
        assert guard.epoch_id == ep0 + 1
        with sched._state_lock:
            assert sched._pending_trigger == "interrupt_target_moved"

        # 3. Also verify EpochFlushGuard.check_target_displacement preserves "interrupt_target_moved".
        guard.check_target_displacement(0.05, hal.get_state(), label="blue_cube")
        assert guard.epoch_id == ep0 + 2
        with sched._state_lock:
            assert sched._pending_trigger == "interrupt_target_moved"

    asyncio.run(_run())


def test_mid_air_object_drop_triggers_l1_flush_and_replan() -> None:
    async def _run() -> None:
        red = _make_obj("red_cube", (0.44, -0.12, 0.024), bbox=(0.048, 0.048, 0.048))
        zone = _make_obj("blue_zone", (0.46, 0.13, 0.003), bbox=(0.12, 0.12, 0.006))
        hal = _TimedMotionMockHAL(t1_duration_s=0.35, t2_duration_s=0.14, objects=[red, zone])
        perc = MockPerceptionSource(objects=[red, zone])
        _wire_sync_perception(hal, perc)
        recorder = MockEventRecorder()
        guard = EpochFlushGuard(hal=hal, recorder=recorder, initial_epoch=1)
        ctx = ThreeSectionContextManager(include_images=False)
        sim = SimulatedPreemptableLLMClient(
            prefill_hit_ms=10.0,
            prefill_miss_ms=15.0,
            decode_ms=15.0,
            jitter_ms=0.0,
            chunk_interval_ms=3.0,
            default_latency_ms=40.0,
        )

        def _check_goal() -> tuple[bool, dict[str, Any]]:
            placed = (
                not hal.is_holding
                and abs(red.pos_xyz[0] - zone.pos_xyz[0]) < 0.05
                and abs(red.pos_xyz[1] - zone.pos_xyz[1]) < 0.05
            )
            return placed, {}

        hal.check_goal = _check_goal  # type: ignore[method-assign]

        sched = AsyncScheduler(
            hal=hal,
            perception=perc,
            flush_guard=guard,
            context_manager=ctx,
            inference_client=sim,
            recorder=recorder,
            config=SchedulerConfig(
                mode="m2_lookahead",
                poll_interval_ms=10.0,
                max_steps=40,
                timeout_s=10.0,
            ),
        )

        dropped_once = {"done": False}

        async def _inject_mid_air_drop() -> None:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                st = hal.get_state()
                if (
                    st.is_holding_object
                    and st.in_flight_cmd is not None
                    and st.in_flight_cmd.name in ("lift", "move_to")
                    and not dropped_once["done"]
                ):
                    # Drop the cube mid-transport onto a new table spot!
                    hal.is_holding = False
                    hal.held_obj = None
                    red.pos_xyz = (0.48, -0.02, 0.024)
                    dropped_once["done"] = True
                    return
                await asyncio.sleep(0.01)

        spec = TaskSpec(
            task_id="m2_mid_air_drop_test",
            instruction="Pick up the red_cube and place it onto the blue_zone.",
            objects=[],
            goal={},
            timeout_s=10.0,
        )
        ep_task = asyncio.create_task(sched.run_episode(spec))
        drop_task = asyncio.create_task(_inject_mid_air_drop())
        res = await ep_task
        await drop_task

        assert dropped_once["done"] is True
        assert res.success is True
        assert res.flush_count >= 1
        assert any("object_dropped_mid_transport" in ln for ln in ctx.get_rcr_lines())
        # Re-grasped after drop (total grasps >= 2).
        assert len([c for c, _, _ in hal.dispatch_log if c.name == "grasp"]) >= 2

    asyncio.run(_run())


def test_barrier_gate_wired_in_m2_scheduler() -> None:
    async def _run() -> None:
        red = _make_obj("red_cube", (0.45, -0.12, 0.024), bbox=(0.048, 0.048, 0.048))
        zone = _make_obj("blue_zone", (0.46, 0.13, 0.003), bbox=(0.12, 0.12, 0.006))
        hal = _TimedMotionMockHAL(t1_duration_s=0.45, t2_duration_s=0.14, objects=[red, zone])
        # Start hovering right above red_cube so first motion is descend -> lookahead emits grasp T2_BARRIER.
        hal.eef_pose = [0.45, -0.12, 0.16, 1.0, 0.0, 0.0, 0.0]

        orig_refresh = hal._refresh

        def _high_speed_refresh() -> None:
            orig_refresh()
            if (
                hal.in_flight is not None
                and hal.in_flight.tier == "T1_BLENDABLE"
                and hal.in_flight.remaining_time_ms > 35.0
            ):
                hal.in_flight.eef_speed_mps = 0.12

        hal._refresh = _high_speed_refresh  # type: ignore[method-assign]

        perc = MockPerceptionSource(objects=[red, zone])
        _wire_sync_perception(hal, perc)
        recorder = MockEventRecorder()
        guard = EpochFlushGuard(
            hal=hal,
            recorder=recorder,
            initial_epoch=1,
            barrier_max_speed_mps=TIER2_BARRIER_MAX_SPEED_MPS,
        )
        ctx = ThreeSectionContextManager(include_images=False)
        sim = SimulatedPreemptableLLMClient(
            prefill_hit_ms=10.0,
            prefill_miss_ms=15.0,
            decode_ms=20.0,
            jitter_ms=0.0,
            chunk_interval_ms=4.0,
            default_latency_ms=200.0,
        )

        def _check_goal() -> tuple[bool, dict[str, Any]]:
            return hal.is_holding, {}

        hal.check_goal = _check_goal  # type: ignore[method-assign]

        sched = AsyncScheduler(
            hal=hal,
            perception=perc,
            flush_guard=guard,
            context_manager=ctx,
            inference_client=sim,
            recorder=recorder,
            config=SchedulerConfig(
                mode="m2_lookahead",
                lookahead_margin_ms=40.0,
                poll_interval_ms=10.0,
                max_steps=15,
                timeout_s=8.0,
            ),
        )
        spec = TaskSpec(
            task_id="m2_barrier_gate_test",
            instruction="Pick up the red_cube and place it onto the blue_zone.",
            objects=[],
            goal={},
            timeout_s=8.0,
        )
        res = await sched.run_episode(spec)

        assert res.success is True
        flush_evts = [e for e in recorder.get_events() if e.stream == "flush"]
        assert any(e.event_type == "barrier_queued" for e in flush_evts)
        assert any(e.event_type == "barrier_released" for e in flush_evts)
        grasp_dispatches = [(c, spd) for c, _, spd in hal.dispatch_log if c.name == "grasp"]
        assert len(grasp_dispatches) >= 1
        assert all(spd <= TIER2_BARRIER_MAX_SPEED_MPS for _, spd in grasp_dispatches)

    asyncio.run(_run())
