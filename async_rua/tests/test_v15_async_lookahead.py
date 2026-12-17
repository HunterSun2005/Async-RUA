"""Tests for Async-RUA v1.5 end-of-cell lookahead overlap, grounded 3D scene table,
held-object masking & spatial disambiguation, and single-GPU DFlash2+FP8 serve defaults.
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
from aiohttp import web

from async_rua.contracts import RGBDFrame, RobotState, SceneObject, TaskSpec, now_ns
from async_rua.contracts.mocks import MockPerceptionSource, MockRobotHAL
from async_rua.flush_guard import EpochFlushGuard
from async_rua.perception_daemon import PerceptionDaemon, geometry_3d as geom3d
from async_rua.recorder import CORE_STREAMS, TimelineRecorder, TimelineReplayer
from async_rua.scheduler import (
    FAST_RUA_PYTHON_TOOLS,
    FastRUASandboxRunner,
    FastRUASessionConfig,
    PreemptableVLLMClient,
)
from async_rua.scheduler.fast_rua_session import (
    INITIAL_SCENE_TABLE_HEADER,
    LOOKAHEAD_PREVIEW_MARKER,
)
from async_rua.scheduler.kernel_bridge import AsyncRobotDispatch
from async_rua.sim_wallclock import MuJoCoWallClockHAL, get_task_by_id
from async_rua.tests.test_v13_sandbox_mode_a import (
    _assert_valid_openai_multiturn_messages,
    _make_pinhole_calibration,
    _render_analytic_rgbd,
)


def _xml_python_call(code: str, comment: str = "") -> str:
    prefix = f"{comment}\n" if comment else ""
    return f"{prefix}<tool_call>\n<function=python>\n<parameter=code>\n{code}\n</parameter>\n</function>\n</tool_call>"


def _xml_finish_call(status: str = "done", summary: str = "done") -> str:
    return (
        "<tool_call>\n<function=finish>\n"
        f"<parameter=status>{status}</parameter>\n"
        f"<parameter=summary>{summary}</parameter>\n"
        "</function>\n</tool_call>"
    )


async def _stream_xml_reply(
    request: web.Request,
    xml_reply: str,
    *,
    delay_s: float,
    prompt_tokens: int = 1200,
    cached_tokens: int = 1000,
    abort_flag: Optional[dict[str, bool]] = None,
) -> web.StreamResponse:
    resp = web.StreamResponse(
        status=200,
        headers={"Content-Type": "text/event-stream; charset=utf-8"},
    )
    await resp.prepare(request)
    steps = max(4, int(round(delay_s / 0.025))) if delay_s > 0 else 1
    dt = delay_s / steps if delay_s > 0 else 0.0
    mid = max(1, len(xml_reply) // 2)
    try:
        # Spread realistic SSE latency across the stream so abort/overlap timing is faithful.
        for i in range(steps):
            if i == steps // 2:
                ev = {"choices": [{"index": 0, "delta": {"content": xml_reply[:mid]}, "finish_reason": None}]}
                await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            else:
                await resp.write(b": keep-alive\n\n")
            if dt > 0:
                await asyncio.sleep(dt)
        final_events = [
            {"choices": [{"index": 0, "delta": {"content": xml_reply[mid:]}, "finish_reason": None}]},
            {
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": max(16, len(xml_reply) // 4),
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                },
            },
        ]
        for ev in final_events:
            await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
    except (ConnectionResetError, asyncio.CancelledError, OSError):
        if abort_flag is not None:
            abort_flag["aborted"] = True
    return resp


def _make_scene_obj(
    label: str,
    pos: tuple[float, float, float],
    bbox: tuple[float, float, float] = (0.06, 0.06, 0.06),
    obj_id: Optional[str] = None,
    conf: float = 0.92,
) -> SceneObject:
    return SceneObject(
        obj_id=obj_id or f"obj_{label}_{pos[0]:.2f}_{pos[1]:.2f}",
        label=label,
        pos_xyz=pos,
        quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        bbox_xyz=bbox,
        conf=conf,
        age_ms=25,
        status="tracked",
        last_seen_ns=now_ns(),
    )


# ---------------------------------------------------------------------------
# 1. End-of-cell skydive lookahead overlaps motion & cuts wall time
# ---------------------------------------------------------------------------


def test_end_of_cell_lookahead_overlaps_motion_and_cuts_wall_time(tmp_path: Path) -> None:
    async def _run_mode(enable_lookahead: bool, rec_path: Path) -> tuple[Any, list[dict[str, Any]], list[str]]:
        task = get_task_by_id("pick_red_cube_to_blue_zone", seed=0)
        captured_requests: list[dict[str, Any]] = []
        validation_errors: list[str] = []

        # 4-turn pick-and-place script whose motions take ~0.7–1.2s each so a 500ms LLM
        # response cleanly overlaps with the final motion of turns 1, 2, and 3.
        cells = [
            (
                "cube = robot.measure('red_cube')\n"
                "zone = robot.measure('blue_zone')\n"
                "cx, cy, cz = cube.center\n"
                "zx, zy, zz = zone.center\n"
                "robot.goto([cx, cy, 0.16], speed=0.14)\n"
                "print('APPROACH_DONE', round(cx, 3), round(cy, 3))"
            ),
            (
                "robot.goto([cx, cy, max(0.024, cz)], speed=0.14)\n"
                "g = robot.gripper('close')\n"
                "assert g.holding, f'grasp failed: {g}'\n"
                "robot.goto([cx, cy, 0.20], speed=0.14)\n"
                "print('LIFT_DONE', g.holding)"
            ),
            (
                "robot.goto([zx, zy, 0.20], speed=0.14)\n"
                "print('ABOVE_ZONE_DONE')"
            ),
            (
                "robot.goto([zx, zy, 0.042], speed=0.14)\n"
                "robot.gripper('open')\n"
                "robot.goto([zx, zy, 0.16], speed=0.18)\n"
                "print('PLACED_DONE')"
            ),
        ]

        async def handle_completions(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            captured_requests.append(body)
            messages = body.get("messages") or []
            try:
                _assert_valid_openai_multiturn_messages(messages)
                assert body.get("tools") == FAST_RUA_PYTHON_TOOLS
            except AssertionError as exc:
                validation_errors.append(str(exc))

            # Determine turn index deterministically from completed assistant turns in messages.
            assistant_turns = sum(1 for m in messages if m.get("role") == "assistant")
            if assistant_turns < len(cells):
                reply_xml = _xml_python_call(cells[assistant_turns], comment=f"Step {assistant_turns + 1}")
            else:
                reply_xml = _xml_finish_call("done", "Placed red_cube on blue_zone")

            return await _stream_xml_reply(
                request,
                reply_xml,
                delay_s=0.50,
                prompt_tokens=1500 + 200 * assistant_turns,
                cached_tokens=0 if assistant_turns == 0 else 1300 + 180 * assistant_turns,
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_completions)
        web_runner = web.AppRunner(app)
        await web_runner.setup()
        site = web.TCPSite(web_runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        hal = MuJoCoWallClockHAL()
        hal.start()
        recorder = TimelineRecorder(output_path=rec_path)
        client = PreemptableVLLMClient(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="fast-rua-qwen27b",
            protocol_mode="fast_rua_python",
        )
        try:
            hal.reset(task)
            guard = EpochFlushGuard(hal=hal, recorder=recorder, initial_epoch=1)
            perc = PerceptionDaemon(
                hal,
                rate_hz=20.0,
                task_instruction=task.instruction,
                recorder=recorder,
                epoch_provider=lambda: guard.epoch_id,
            )
            perc.start()
            try:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    objs, _ = perc.get_scene_objects()
                    labels = {o.label for o in objs if o.status == "tracked"}
                    if {"red_cube", "blue_zone"}.issubset(labels):
                        break
                    await asyncio.sleep(0.05)

                runner = FastRUASandboxRunner(
                    hal=hal,
                    perception=perc,
                    flush_guard=guard,
                    vllm_client=client,
                    recorder=recorder,
                    config=FastRUASessionConfig(
                        mode="async_m1",
                        max_turns=10,
                        timeout_s=35.0,
                        enable_lookahead=enable_lookahead,
                        include_initial_scene_table=True,
                    ),
                )
                result = await runner.run_episode(task)
                _assert_valid_openai_multiturn_messages(runner.last_messages)
                # Real tool results (NOT lookahead previews) must live in final `conv`.
                tool_msgs = [m for m in runner.last_messages if m.get("role") == "tool"]
                assert tool_msgs, "Expected real tool outputs in conversation"
                for tm in tool_msgs:
                    assert LOOKAHEAD_PREVIEW_MARKER not in str(tm.get("content", ""))
            finally:
                perc.stop()
        finally:
            await client.aclose()
            recorder.close()
            hal.stop()
            await web_runner.cleanup()

        return result, captured_requests, validation_errors

    async def _run() -> None:
        res_off, reqs_off, errs_off = await _run_mode(False, tmp_path / "lookahead_off.jsonl")
        res_on, reqs_on, errs_on = await _run_mode(True, tmp_path / "lookahead_on.jsonl")

        assert errs_off == [], f"Validation errors (off): {errs_off}"
        assert errs_on == [], f"Validation errors (on): {errs_on}"
        assert res_off.success is True, f"Baseline episode failed: {res_off.to_dict()}"
        assert res_on.success is True, f"Lookahead episode failed: {res_on.to_dict()}"

        # Grounded Turn-0 initial 3D scene table present in task card.
        first_user_text = str(reqs_on[0]["messages"][1]["content"])
        assert INITIAL_SCENE_TABLE_HEADER in first_user_text
        assert "red_cube" in first_user_text and "blue_zone" in first_user_text

        # Baseline has zero lookahead activity.
        assert res_off.details["lookahead_enabled"] is False
        assert res_off.details["lookahead_triggers"] == 0
        assert res_off.details["lookahead_hits"] == 0
        assert res_off.details["overlapped_inference_ms"] == 0.0

        # Lookahead overlaps motion with the 500 ms SSE inference and measurably cuts wall time.
        assert res_on.details["lookahead_enabled"] is True
        assert res_on.details["lookahead_triggers"] >= 1
        assert res_on.details["lookahead_hits"] >= 1
        assert res_on.details["overlapped_inference_ms"] > 150.0
        assert res_on.wall_time_s < res_off.wall_time_s - 0.15, (
            f"Expected lookahead ({res_on.wall_time_s:.3f}s) to beat baseline ({res_off.wall_time_s:.3f}s); "
            f"overlap={res_on.details['overlapped_inference_ms']}ms, hits={res_on.details['lookahead_hits']}"
        )

        # Verify lookahead preview actually reached the server during overlap.
        assert any(
            LOOKAHEAD_PREVIEW_MARKER in str(req["messages"][-1].get("content", ""))
            for req in reqs_on[1:]
        ), "Expected at least one speculative lookahead preview request"

        # Verify scheduler timeline recorded lookahead events and passes completeness check.
        replayer = TimelineReplayer.from_jsonl(tmp_path / "lookahead_on.jsonl")
        four = replayer.reconstruct_four_timelines()
        assert tuple(four.keys()) == CORE_STREAMS
        sched_types = {e.event_type for e in replayer.get_stream("scheduler")}
        assert "lookahead_triggered" in sched_types
        assert "lookahead_hit" in sched_types
        comp = replayer.verify_replay_completeness()
        assert comp["complete"] is True, f"Timeline replay incomplete: {comp}"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Lookahead cancelled cleanly on mid-cell second RPC OR mid-flight flush
# ---------------------------------------------------------------------------


def test_lookahead_cancelled_cleanly_on_mid_cell_second_rpc_or_flush() -> None:
    async def _run_second_rpc_case() -> None:
        task = get_task_by_id("pick_red_cube_to_blue_zone", seed=0)
        validation_errors: list[str] = []
        spec_aborted = {"aborted": False}
        spec_seen = asyncio.Event()

        async def handle_completions(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            messages = body.get("messages") or []
            try:
                _assert_valid_openai_multiturn_messages(messages)
            except AssertionError as exc:
                validation_errors.append(str(exc))

            last_text = str(messages[-1].get("content", ""))
            is_lookahead = LOOKAHEAD_PREVIEW_MARKER in last_text
            assistant_turns = sum(1 for m in messages if m.get("role") == "assistant")

            if is_lookahead:
                # Speculative reply embeds a sentinel ghost variable: must NEVER execute!
                spec_seen.set()
                ghost_xml = _xml_python_call("GHOST_RAN = True\nprint('GHOST_EXECUTED')")
                return await _stream_xml_reply(
                    request,
                    ghost_xml,
                    delay_s=0.60,
                    abort_flag=spec_aborted,
                )

            if assistant_turns == 0:
                # Dynamic `if True:` defeats static RPC counting so lookahead fires on goto #1,
                # then goto #2 immediately triggers `post_lookahead_rpc_called` cancellation!
                cell1 = (
                    "if True:\n"
                    "    robot.goto([0.42, 0.06, 0.22], speed=0.14)\n"
                    "    robot.goto([0.48, -0.06, 0.22], speed=0.14)\n"
                    "print('TWO_GOTOS_DONE')"
                )
                return await _stream_xml_reply(request, _xml_python_call(cell1), delay_s=0.05)

            if assistant_turns == 1:
                # Confirm the ghost variable was NEVER defined in the persistent kernel!
                check_cell = "print('GHOST_PRESENT', 'GHOST_RAN' in globals())"
                return await _stream_xml_reply(request, _xml_python_call(check_cell), delay_s=0.05)

            return await _stream_xml_reply(request, _xml_finish_call("done", "verified"), delay_s=0.02)

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_completions)
        web_runner = web.AppRunner(app)
        await web_runner.setup()
        site = web.TCPSite(web_runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        hal = MuJoCoWallClockHAL()
        hal.start()
        client = PreemptableVLLMClient(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="fast-rua-qwen27b",
            protocol_mode="fast_rua_python",
        )
        try:
            hal.reset(task)
            guard = EpochFlushGuard(hal=hal, initial_epoch=1)
            perc = MockPerceptionSource(objects=[_make_scene_obj("red_cube", (0.45, 0.0, 0.03))])
            runner = FastRUASandboxRunner(
                hal=hal,
                perception=perc,
                flush_guard=guard,
                vllm_client=client,
                config=FastRUASessionConfig(
                    mode="async_m1",
                    max_turns=6,
                    timeout_s=25.0,
                    enable_lookahead=True,
                ),
            )
            res = await runner.run_episode(task)
            _assert_valid_openai_multiturn_messages(runner.last_messages)
        finally:
            await client.aclose()
            hal.stop()
            await web_runner.cleanup()

        assert validation_errors == [], validation_errors
        assert spec_seen.is_set(), "Expected lookahead to fire on first goto"
        assert res.details["lookahead_triggers"] >= 1
        assert res.details["lookahead_cancelled"] >= 1
        assert res.details["lookahead_hits"] == 0
        assert "post_lookahead_rpc" in res.details["lookahead_cancel_reasons"]
        tool_text = "\n".join(str(m.get("content", "")) for m in runner.last_messages if m.get("role") == "tool")
        assert "GHOST_EXECUTED" not in tool_text
        assert "GHOST_PRESENT False" in tool_text

    async def _run_flush_case() -> None:
        task = get_task_by_id("pick_red_cube_to_blue_zone", seed=0)
        validation_errors: list[str] = []
        spec_started = asyncio.Event()
        flush_fired = asyncio.Event()

        hal = MuJoCoWallClockHAL()
        hal.start()
        hal.reset(task)
        guard = EpochFlushGuard(hal=hal, initial_epoch=1)

        async def handle_completions(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            messages = body.get("messages") or []
            try:
                _assert_valid_openai_multiturn_messages(messages)
            except AssertionError as exc:
                validation_errors.append(str(exc))

            last_text = str(messages[-1].get("content", ""))
            is_lookahead = LOOKAHEAD_PREVIEW_MARKER in last_text
            assistant_turns = sum(1 for m in messages if m.get("role") == "assistant")

            if is_lookahead:
                spec_started.set()
                # Inject an L2 flush right while speculative lookahead inference is in-flight!
                async def _trigger_l2() -> None:
                    await asyncio.sleep(0.06)
                    guard.trigger_flush("L2_COMPLIANT_ABORT", "mid_lookahead_force_spike", hal.get_state())
                    flush_fired.set()

                asyncio.create_task(_trigger_l2())
                ghost_xml = _xml_python_call("GHOST_FLUSH_RAN = True\nprint('GHOST_FLUSH_EXECUTED')")
                return await _stream_xml_reply(request, ghost_xml, delay_s=0.80)

            if assistant_turns == 0:
                # Single slow motion so lookahead triggers early while motion still has >400ms left.
                cell1 = "robot.goto([0.50, 0.12, 0.22], speed=0.06)\nprint('SLOW_GOTO_DONE')"
                return await _stream_xml_reply(request, _xml_python_call(cell1), delay_s=0.04)

            if assistant_turns == 1:
                # After flush recovery, verify ghost never executed.
                assert any("ABORTED_BY_FLUSH" in str(m.get("content", "")) for m in messages)
                check_cell = "print('GHOST_FLUSH_PRESENT', 'GHOST_FLUSH_RAN' in globals())"
                return await _stream_xml_reply(request, _xml_python_call(check_cell), delay_s=0.04)

            return await _stream_xml_reply(request, _xml_finish_call("stuck", "recovered from flush"), delay_s=0.02)

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_completions)
        web_runner = web.AppRunner(app)
        await web_runner.setup()
        site = web.TCPSite(web_runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        client = PreemptableVLLMClient(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="fast-rua-qwen27b",
            protocol_mode="fast_rua_python",
        )
        try:
            perc = MockPerceptionSource(objects=[_make_scene_obj("red_cube", (0.45, 0.0, 0.03))])
            runner = FastRUASandboxRunner(
                hal=hal,
                perception=perc,
                flush_guard=guard,
                vllm_client=client,
                config=FastRUASessionConfig(
                    mode="async_m1",
                    max_turns=6,
                    timeout_s=25.0,
                    enable_lookahead=True,
                    lookahead_window_ms=3000.0,
                ),
            )
            res = await runner.run_episode(task)
            _assert_valid_openai_multiturn_messages(runner.last_messages)
        finally:
            await client.aclose()
            hal.stop()
            await web_runner.cleanup()

        assert validation_errors == [], validation_errors
        assert spec_started.is_set(), "Expected speculative lookahead to start before flush"
        assert flush_fired.is_set(), "Expected L2 flush to fire"
        assert res.flush_count >= 1
        assert res.details["lookahead_triggers"] >= 1
        assert res.details["lookahead_cancelled"] >= 1
        assert res.details["lookahead_hits"] == 0
        tool_text = "\n".join(str(m.get("content", "")) for m in runner.last_messages if m.get("role") == "tool")
        assert "GHOST_FLUSH_EXECUTED" not in tool_text
        assert "GHOST_FLUSH_PRESENT False" in tool_text

    asyncio.run(_run_second_rpc_case())
    asyncio.run(_run_flush_case())


# ---------------------------------------------------------------------------
# 3. Held-object masking in kernel measure & spatial disambiguation
# ---------------------------------------------------------------------------


def test_held_object_mask_in_kernel_measure_prevents_overhead_plate_contamination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cal = _make_pinhole_calibration(
        "agentview",
        eye=(0.95, 0.0, 0.65),
        target=(0.45, 0.0, 0.02),
        width=160,
        height=120,
        fx=180.0,
        fy=180.0,
    )
    # Scene: flat plate on table (top = 0.020 m) with a held black bowl hovering directly above it
    # (center z = 0.11 m, top = 0.14 m) suspended under TCP at z = 0.14 m.
    # Notice `is_robot=False` for the held bowl so `frame.robot_mask` does NOT exclude it!
    boxes = [
        ("plate", (0.45, 0.0, 0.010), (0.20, 0.20, 0.020), (220, 220, 225), False),
        ("held_bowl", (0.45, 0.0, 0.110), (0.09, 0.09, 0.060), (25, 25, 30), False),
    ]
    frame, masks = _render_analytic_rgbd(boxes, cal, table_z=0.0)
    # Contaminate the plate's 2D mask with the hovering held bowl pixels (as happens when a 2D
    # mask/box covers the full plate silhouette while the robot holds a bowl above it).
    contaminated_plate_mask = masks["plate"] | masks["held_bowl"]
    assert int(np.count_nonzero(masks["plate"])) > 80
    assert int(np.count_nonzero(masks["held_bowl"])) > 30

    class _HoldingHAL(MockRobotHAL):
        def __init__(self, fr: RGBDFrame) -> None:
            super().__init__()
            self._fr = fr
            self._state = RobotState(
                monotonic_ns=now_ns(),
                eef_pose=[0.45, 0.0, 0.14, 0.0, 0.0, 0.0, 1.0],
                eef_vel=[0.0] * 6,
                eef_speed_mps=0.0,
                gripper_width=0.04,
                wrench_6d=[0.0] * 6,
                is_holding_object=True,
                motion_mode="idle",
            )

        def get_state(self) -> RobotState:
            return self._state

        def get_rgbd_frames(self) -> dict[str, RGBDFrame]:
            return {"agentview": self._fr}

    hal = _HoldingHAL(frame)
    guard = EpochFlushGuard(hal=hal, initial_epoch=1)
    perc = MockPerceptionSource(objects=[])

    # A. With held_object_masking=True (local fallback when v15-perception helper not yet merged):
    dispatch_on = AsyncRobotDispatch(
        hal=hal,
        perception=perc,
        flush_guard=guard,
        table_z=0.0,
        held_object_masking=True,
    )
    plate_clean = dispatch_on._rpc_measure(
        {"cam": "agentview", "label": "plate", "pixels": contaminated_plate_mask, "score": 0.95}
    )
    assert plate_clean.found is True
    assert plate_clean.top <= 0.03, f"Held bowl contaminated plate.top={plate_clean.top}m (expected <= 0.03m)"

    # B. Contrast: without held_object_masking, the hovering bowl pulls plate.top way up (> 0.08m).
    dispatch_off = AsyncRobotDispatch(
        hal=hal,
        perception=perc,
        flush_guard=guard,
        table_z=0.0,
        held_object_masking=False,
    )
    plate_dirty = dispatch_off._rpc_measure(
        {"cam": "agentview", "label": "plate", "pixels": contaminated_plate_mask, "score": 0.95}
    )
    assert plate_dirty.found is True
    assert plate_dirty.top > 0.08, f"Expected unmasked bowl to contaminate plate.top, got {plate_dirty.top}m"

    # C. Verify runtime getattr hook calls `geometry_3d.build_held_object_mask` when present.
    called_external = {"count": 0}

    def _fake_build_held(fr: RGBDFrame, st: RobotState) -> np.ndarray:
        called_external["count"] += 1
        assert st.is_holding_object is True
        return masks["held_bowl"]

    monkeypatch.setattr(geom3d, "build_held_object_mask", _fake_build_held, raising=False)
    plate_ext = dispatch_on._rpc_measure(
        {"cam": "agentview", "label": "plate", "pixels": contaminated_plate_mask, "score": 0.95}
    )
    assert called_external["count"] == 1
    assert plate_ext.found is True and plate_ext.top <= 0.03

    # D. Spatial disambiguation across two identically-labelled "black bowl" objects:
    #    both via explicit relational query and via `task_instruction` context!
    bowl_between = _make_scene_obj("black bowl", (0.45, 0.00, 0.03), obj_id="bowl_mid")
    bowl_right = _make_scene_obj("black bowl", (0.45, 0.25, 0.03), obj_id="bowl_right")
    plate_obj = _make_scene_obj("plate", (0.45, -0.10, 0.01), obj_id="plate_1")
    ramekin_obj = _make_scene_obj("ramekin", (0.45, 0.10, 0.03), obj_id="ramekin_1")
    cookie_box = _make_scene_obj("cookie box", (0.45, 0.30, 0.05), obj_id="cookie_1")
    scene_objs = [bowl_right, bowl_between, plate_obj, ramekin_obj, cookie_box]

    perc_multi = MockPerceptionSource(objects=scene_objs)
    dispatch_rel = AsyncRobotDispatch(
        hal=hal,
        perception=perc_multi,
        flush_guard=guard,
        task_instruction="pick up the black bowl between the plate and the ramekin and place it on the plate",
    )
    # Implicit disambiguation from `task_instruction` when model calls `robot.measure("black bowl")`:
    chosen_instr = dispatch_rel._rpc_measure("black bowl")
    assert chosen_instr.found is True
    assert abs(chosen_instr.center[1] - 0.00) < 1e-3, f"Expected bowl_between, got {chosen_instr.center}"

    # Explicit relational query overrides task instruction (`next to the cookie box`):
    chosen_next = dispatch_rel._rpc_measure("black bowl next to the cookie box")
    assert chosen_next.found is True
    assert abs(chosen_next.center[1] - 0.25) < 1e-3, f"Expected bowl_right, got {chosen_next.center}"

    # Explicit directional query (`left` = -y, `right` = +y):
    chosen_left = dispatch_rel._rpc_measure("left black bowl")
    chosen_right = dispatch_rel._rpc_measure("right black bowl")
    assert abs(chosen_left.center[1] - 0.00) < 1e-3
    assert abs(chosen_right.center[1] - 0.25) < 1e-3

    # Verify runtime `disambiguate_scene_objects` hook is invoked when exported by perception_daemon.
    import async_rua.perception_daemon as pd_mod

    disambig_calls: list[str] = []

    def _fake_disambig(objs: list[SceneObject], query: str, *, all_objects: list[SceneObject] = ()) -> list[SceneObject]:
        disambig_calls.append(query)
        return [o for o in objs if o.obj_id == "bowl_right"] + [o for o in objs if o.obj_id != "bowl_right"]

    monkeypatch.setattr(pd_mod, "disambiguate_scene_objects", _fake_disambig, raising=False)
    chosen_ext_disambig = dispatch_rel._rpc_measure("black bowl")
    assert len(disambig_calls) == 1
    assert abs(chosen_ext_disambig.center[1] - 0.25) < 1e-3


# ---------------------------------------------------------------------------
# 4. Single-GPU DFlash2 + FP8 serve_vllm_async.sh flag matrix
# ---------------------------------------------------------------------------


def _extract_long_flags(tokens: list[str]) -> list[str]:
    return [tok for tok in tokens if tok.startswith("--")]


def test_serve_vllm_async_dflash_fp8_flag_matrix(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "async_rua" / "serve_vllm_async.sh"
    assert script_path.exists()

    # 1. Syntax check with `bash -n`.
    syntax = subprocess.run(
        ["bash", "-n", str(script_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax.returncode == 0, f"bash -n failed: {syntax.stderr}"

    # 2. Dry-run `SPEC_METHOD=dflash FP8_QUANT=fp8_per_tensor` with explicit venv python.
    fake_venv_bin = tmp_path / "venv" / "bin"
    fake_venv_bin.mkdir(parents=True)
    fake_py = fake_venv_bin / "python"
    fake_py.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    fake_py.chmod(0o755)
    draft_dir = tmp_path / "Qwen3.8-27B-DFlash2"
    draft_dir.mkdir()

    env = dict(os.environ)
    env.update(
        {
            "DRY_RUN": "1",
            "MODEL_PATH": "/fake/Fast-RUA-27B",
            "SPEC_METHOD": "dflash",
            "FP8_QUANT": "fp8_per_tensor",
            "DRAFT_MODEL": str(draft_dir),
            "PYTHON_BIN": str(fake_py),
            "PATH": "/usr/bin:/bin",
        }
    )
    env.pop("KV_CACHE_BYTES", None)
    env.pop("CUDAGRAPH_CAPTURE_SIZES", None)

    proc = subprocess.run(
        ["bash", str(script_path)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Dry-run failed: {proc.stderr}"
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) >= 2, proc.stdout
    assert lines[0].startswith(f"# PATH={fake_venv_bin}:"), f"Expected venv bin prepended to PATH: {lines[0]}"

    tokens = shlex.split(lines[1])
    flags = _extract_long_flags(tokens)
    dupes = sorted({f for f in flags if flags.count(f) > 1})
    assert dupes == [], f"Duplicate flags in dflash+fp8 command: {dupes}\n{lines[1]}"

    def _flag_val(name: str) -> str:
        idx = tokens.index(name)
        return tokens[idx + 1]

    assert _flag_val("--quantization") == "fp8_per_tensor"
    assert _flag_val("--kv-cache-memory-bytes") == "5368709120"
    assert _flag_val("--mamba-cache-mode") == "align"
    assert _flag_val("--block-size") == "128"
    assert "--enable-prefix-caching" in tokens
    assert "--enable-chunked-prefill" in tokens

    comp_cfg = json.loads(_flag_val("--compilation-config"))
    assert comp_cfg["cudagraph_capture_sizes"] == [1, 2, 4, 8, 16]

    spec_cfg = json.loads(_flag_val("--speculative-config"))
    assert spec_cfg["method"] == "dflash"
    assert spec_cfg["model"] == str(draft_dir)

    # 3. Auto-default DRAFT_MODEL to `$REPO_ROOT/work/models/Qwen3.8-27B-DFlash2` when unset.
    fake_repo = tmp_path / "repo"
    (fake_repo / "async_rua").mkdir(parents=True)
    default_draft = fake_repo / "work" / "models" / "Qwen3.8-27B-DFlash2"
    default_draft.mkdir(parents=True)
    copied_script = fake_repo / "async_rua" / "serve_vllm_async.sh"
    copied_script.write_text(script_path.read_text(encoding="utf-8"), encoding="utf-8")

    env_auto = dict(env)
    env_auto.pop("DRAFT_MODEL", None)
    proc_auto = subprocess.run(
        ["bash", str(copied_script)],
        env=env_auto,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_auto.returncode == 0, f"Auto-draft dry-run failed: {proc_auto.stderr}"
    auto_tokens = shlex.split([ln.strip() for ln in proc_auto.stdout.splitlines() if ln.strip()][1])
    auto_spec = json.loads(auto_tokens[auto_tokens.index("--speculative-config") + 1])
    assert auto_spec["model"] == str(default_draft)

    # 4. Verify `SPEC_METHOD=none` + `FP8_QUANT=fp8_per_tensor` has zero duplicate flags with serving/serve_vllm.sh.
    env_none = dict(env)
    env_none["SPEC_METHOD"] = "none"
    env_none.pop("DRAFT_MODEL", None)
    proc_none = subprocess.run(
        ["bash", str(script_path)],
        env=env_none,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_none.returncode == 0, f"SPEC_METHOD=none dry-run failed: {proc_none.stderr}"
    none_tokens = shlex.split([ln.strip() for ln in proc_none.stdout.splitlines() if ln.strip()][1])
    none_flags = _extract_long_flags(none_tokens)
    assert sorted({f for f in none_flags if none_flags.count(f) > 1}) == []
    assert "--quantization" in none_tokens
    assert "--compilation-config" in none_tokens
