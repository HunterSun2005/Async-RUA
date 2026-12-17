"""Real-subprocess integration & unit tests for Async-RUA v1.3 Fast-RUA Sandbox Mode A.

All tests execute against the REAL ``rua_harness.kernel.host.Kernel`` confined
subprocess (Landlock + seccomp + persistent Python namespace) — zero fake kernels.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
from aiohttp import web

os.environ.setdefault("MUJOCO_GL", "egl")

from async_rua.contracts import SceneObject, TaskSpec, now_ns
from async_rua.contracts.mocks import MockPerceptionSource, MockRobotHAL
from async_rua.flush_guard import EpochFlushGuard
from async_rua.perception_daemon import PerceptionDaemon
from async_rua.recorder import CORE_STREAMS, TimelineRecorder, TimelineReplayer
from async_rua.scheduler import (
    AsyncKernelSession,
    AsyncRobotDispatch,
    DUAL_ARM_SANDBOX_PROXY,
    FAST_RUA_PYTHON_TOOLS,
    FastRUAConversation,
    FastRUASandboxRunner,
    FastRUASessionConfig,
    PreemptableVLLMClient,
    RawInferenceReply,
    TRUNCATION_NOTICE,
)
from async_rua.sim_wallclock import MuJoCoWallClockHAL, get_task_by_id


def _make_scene_obj(
    label: str,
    pos: tuple[float, float, float],
    bbox: tuple[float, float, float] = (0.05, 0.05, 0.05),
    obj_id: Optional[str] = None,
) -> SceneObject:
    return SceneObject(
        obj_id=obj_id or f"track_{label}_{abs(hash(pos)) % 10000}",
        label=label,
        pos_xyz=pos,
        quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        bbox_xyz=bbox,
        conf=0.96,
        age_ms=5,
        status="tracked",
        last_seen_ns=now_ns(),
    )


def _assert_valid_openai_multiturn_messages(messages: list[dict[str, Any]]) -> None:
    """Assert strict OpenAI/Qwen multi-turn conversation role & tool_call_id validity."""
    assert len(messages) >= 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"

    pending_tool_ids: list[str] = []
    for idx in range(1, len(messages)):
        msg = messages[idx]
        role = msg["role"]
        prev_role = messages[idx - 1]["role"]
        assert role != "system", f"Unexpected non-initial system role at index {idx}"

        # Ensure internal bookkeeping keys never leak to wire payload.
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                assert not any(k.startswith("_") for k in part), f"Internal key leaked in {part}"

        if role == "tool":
            assert pending_tool_ids, f"Orphan tool message at index {idx}: {msg}"
            expected_id = pending_tool_ids.pop(0)
            assert msg.get("tool_call_id") == expected_id, (
                f"Mismatched tool_call_id at {idx}: {msg.get('tool_call_id')} != {expected_id}"
            )
            continue

        # Any non-tool message must not appear while assistant tool_calls remain unanswered.
        assert not pending_tool_ids, f"Unanswered tool_calls {pending_tool_ids} before {role} at {idx}"

        if role == "assistant":
            assert prev_role in ("user", "tool"), f"Illegal transition {prev_role} -> assistant"
            tcs = msg.get("tool_calls") or []
            pending_tool_ids = [str(tc["id"]) for tc in tcs]
        elif role == "user":
            assert prev_role in ("system", "assistant", "tool"), f"Illegal transition {prev_role} -> user"
        else:
            raise AssertionError(f"Unknown role {role!r}")

    assert not pending_tool_ids, f"Dangling unanswered tool_calls at end: {pending_tool_ids}"


# ---------------------------------------------------------------------------
# 1. Real Persistent Kernel Subprocess: Variables, Python Semantics, & Sandbox
# ---------------------------------------------------------------------------


def test_real_kernel_persistent_variables_and_python_semantics() -> None:
    hal = MockRobotHAL()
    perc = MockPerceptionSource(
        objects=[
            _make_scene_obj("red_cube", (0.44, -0.11, 0.025), bbox=(0.05, 0.05, 0.05), obj_id="obj_rc"),
            _make_scene_obj("black bowl", (0.50, -0.18, 0.03), bbox=(0.12, 0.12, 0.06), obj_id="bowl_left"),
            _make_scene_obj("black bowl", (0.50, 0.19, 0.03), bbox=(0.12, 0.12, 0.06), obj_id="bowl_right"),
            _make_scene_obj("mug", (0.62, 0.02, 0.04), bbox=(0.08, 0.08, 0.09), obj_id="mug_front"),
            _make_scene_obj("mug", (0.34, 0.02, 0.04), bbox=(0.08, 0.08, 0.09), obj_id="mug_back"),
        ]
    )
    guard = EpochFlushGuard(hal=hal, initial_epoch=1)
    dispatch = AsyncRobotDispatch(
        hal=hal,
        perception=perc,
        flush_guard=guard,
        task_instruction="Pick up the red_cube.",
    )

    with AsyncKernelSession(dispatch) as session:
        assert session.is_running
        assert "landlock" in session.sandbox_note.lower() or "seccomp" in session.sandbox_note.lower()

        # Turn 1: measure object, define persistent variables `bowl` and `target`, print stdout.
        out1 = session.run_cell_sync(
            """
bowl = robot.measure("red_cube")
target = [bowl.center[0], bowl.center[1], 0.14]
print("FOUND", round(bowl.center[0], 3), round(bowl.top, 3), round(bowl.bottom, 3), bowl.label, bowl.id)
assert bowl.pos == bowl.center
assert len(bowl.bbox) == 3 and len(bowl.size) == 3
""",
            epoch_id=1,
        )
        assert out1.error is None, out1.error
        assert "FOUND 0.44 0.05 0.0 red_cube 1" in out1.output

        # Turn 2: reuse `target` and `bowl` across turns with numpy, def, for/if/break, try/except, cv2, random!
        out2 = session.run_cell_sync(
            """
import cv2
import random

def compute_waypoints(t_xyz, thing_obj):
    base = np.array(t_xyz, dtype=float)
    pts = []
    for k in range(5):
        if k == 3:
            break
        pts.append((base + np.array([0.0, 0.0, 0.02 * k])).tolist())
    return pts, thing_obj.label

wps, lbl = compute_waypoints(target, bowl)
rng_val = random.Random(7).randint(1, 100)

# Positional disambiguation on multi-instance objects (`left`/`right`/`front`/`back`)
b_left = robot.measure("left black bowl")
b_right = robot.measure("right black bowl")
m_front = robot.measure("front mug")
m_back = robot.measure("back mug")
assert b_left.center[1] < b_right.center[1]
assert m_front.center[0] > m_back.center[0]

# Missing object returns Thing(found=False) and accessing `.center` raises NotFound
missing = robot.measure("purple_unicorn")
assert not missing.found
caught_not_found = False
try:
    _ = missing.center
except NotFound:
    caught_not_found = True
assert caught_not_found

print("TURN2_OK", len(wps), lbl, round(wps[-1][2], 3), rng_val, bool(cv2.__version__))
""",
            epoch_id=1,
        )
        assert out2.error is None, out2.error
        assert "TURN2_OK 3 red_cube 0.18" in out2.output

        # Turn 3: verify real sandbox blocks disallowed imports (`import os` -> SandboxError)
        # while keeping persistent variables intact!
        out3 = session.run_cell_sync("import os\nprint(os.listdir('/'))", epoch_id=1)
        assert out3.error is not None
        assert "SandboxError" in out3.error

        out4 = session.run_cell_sync("print('STILL_ALIVE', round(target[0], 2))", epoch_id=1)
        assert out4.error is None
        assert "STILL_ALIVE 0.44" in out4.output

    assert not session.is_running


# ---------------------------------------------------------------------------
# 2. Real dry_run Workspace Bounds & Exact Fast-RUA Units Fidelity
# ---------------------------------------------------------------------------


def test_dry_run_and_units_fidelity() -> None:
    task = get_task_by_id("pick_red_cube_to_blue_zone", seed=0)
    hal = MuJoCoWallClockHAL()
    hal.start()
    try:
        hal.reset(task)
        guard = EpochFlushGuard(
            hal=hal,
            initial_epoch=1,
            workspace_bounds=((0.12, 0.78), (-0.42, 0.42), (0.005, 0.48)),
        )
        perc = PerceptionDaemon(hal, rate_hz=15.0, task_instruction=task.instruction)
        perc.start()
        try:
            # Wait briefly for initial perception frames.
            time.sleep(0.15)
            dispatch = AsyncRobotDispatch(
                hal=hal,
                perception=perc,
                flush_guard=guard,
                task_instruction=task.instruction,
            )

            with AsyncKernelSession(dispatch) as session:
                eef_before = list(hal.get_state().eef_pose[:3])

                # 1. `dry_run=True` checks real workspace bounds WITHOUT moving!
                out_dry = session.run_cell_sync(
                    """
ok_mv = robot.goto([0.45, 0.0, 0.20], dry_run=True)
bad_mv = robot.goto([1.85, 0.0, 0.20], dry_run=True)
bad_low = robot.goto([0.45, 0.0, -0.50], dry_run=True)
assert ok_mv.dry_run and ok_mv.reached and ok_mv.ok and not ok_mv.moved
assert bad_mv.dry_run and (not bad_mv.reached) and (not bad_mv.ok) and (not bad_mv.moved)
assert bad_low.dry_run and (not bad_low.reached) and (not bad_low.ok) and (not bad_low.moved)

# Non-dry-run out-of-bounds raises NotExecuted without moving or tripping L3 e-stop!
caught_not_exec = False
try:
    robot.goto([1.85, 0.0, 0.20])
except NotExecuted:
    caught_not_exec = True
assert caught_not_exec
print("DRY_RUN_OK", ok_mv.reached, bad_mv.reached)
""",
                    epoch_id=1,
                )
                assert out_dry.error is None, out_dry.error
                assert "DRY_RUN_OK True False" in out_dry.output
                assert out_dry.commands_dispatched == 0
                assert not guard.estop_latched
                eef_after_dry = list(hal.get_state().eef_pose[:3])
                assert np.allclose(eef_after_dry, eef_before, atol=0.006)

                # 2. `robot.wait(4)` waits ~4 * 0.05 = 0.20 s (NOT 4.0 seconds!).
                t0 = time.monotonic()
                out_wait = session.run_cell_sync(
                    """
w = robot.wait(4)
print("WAIT_RES", w.steps, round(w.step_s, 3), repr(w))
""",
                    epoch_id=1,
                )
                wait_elapsed = time.monotonic() - t0
                assert out_wait.error is None, out_wait.error
                assert "WAIT_RES 4 0.05" in out_wait.output
                assert "0.20 s" in out_wait.output
                assert 0.10 <= wait_elapsed <= 1.2, f"Expected ~0.20 s wait, took {wait_elapsed:.3f}s"

                # 3. `robot.gripper(0.05)` maps normalized 0.05 -> 0.05 * 0.08 = 0.004 m (~4 mm, NOT 5 cm!).
                out_grip = session.run_cell_sync(
                    """
g = robot.gripper(0.05)
assert abs(g.requested_width_m - 0.004) < 1e-4, f"expected 0.004 m, got {g.requested_width_m}"
assert g.width_m < 0.010, f"expected ~4 mm gap, got {g.width_m}"
assert g.width == g.width_m
print("GRIP_RES", round(g.width_m, 4), round(g.width, 4), round(g.opening, 3), g.holding)
""",
                    epoch_id=1,
                )
                assert out_grip.error is None, out_grip.error
                assert "GRIP_RES" in out_grip.output
                # Actual MuJoCo gripper width must settle right around 4 mm (< 10 mm), NOT 50 mm (5 cm)!
                actual_w = float(hal.get_state().gripper_width)
                assert actual_w == pytest.approx(0.004, abs=0.003), (
                    f"Expected ~0.004 m (4 mm), got {actual_w:.4f} m"
                )

                # 4. Relative `by=`, wrapped `yaw=270`, prompt-legal `speed=0.01`, `look()`, `state()`, `home()`.
                out_misc = session.run_cell_sync(
                    """
g_open = robot.gripper("open")
assert g_open.width_m > 0.065
mv_rel = robot.goto(by=(0.02, 0.0, -0.02), yaw=270, speed=0.01)
assert mv_rel.moved
pic = robot.look("all")
st = robot.state()
img = robot.image("agentview")
dep = robot.depth("agentview")
cam = robot.camera("agentview")
px = robot.to_pixel(st.at, "agentview")
spot = robot.to_world("agentview", (img.shape[1] // 2, img.shape[0] // 2))
hm = robot.home()
print("MISC_OK", img.shape, dep.shape, cam.name, spot.xyz is not None, hm.ok, len(pic.cams))
""",
                    epoch_id=1,
                )
                assert out_misc.error is None, out_misc.error
                assert "MISC_OK" in out_misc.output
                assert len(out_misc.pictures) >= 2
        finally:
            perc.stop()
    finally:
        hal.stop()


# ---------------------------------------------------------------------------
# 3. Fail-Safe Mid-Cell Flush Interruption: Zero Trailing Release / Zero Drop
# ---------------------------------------------------------------------------


def test_flush_mid_cell_aborts_trailing_release_zero_drop() -> None:
    task = get_task_by_id("pick_red_cube_to_blue_zone", seed=0)
    hal = MuJoCoWallClockHAL()
    hal.start()
    try:
        hal.reset(task)
        guard = EpochFlushGuard(hal=hal, initial_epoch=1)
        perc = PerceptionDaemon(hal, rate_hz=20.0, task_instruction=task.instruction)
        perc.start()
        try:
            # Wait until red_cube is tracked from rendered RGB-D.
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline:
                objs, _ = perc.get_scene_objects()
                if any(o.label == "red_cube" and o.status == "tracked" for o in objs):
                    break
                time.sleep(0.05)

            dispatch = AsyncRobotDispatch(
                hal=hal,
                perception=perc,
                flush_guard=guard,
                task_instruction=task.instruction,
                poll_interval_s=0.01,
            )

            with AsyncKernelSession(dispatch) as session:
                # Step 1: Pick up the red_cube and lift it cleanly.
                pick_out = session.run_cell_sync(
                    """
cube = robot.measure("red_cube")
cx, cy, cz = cube.center
robot.goto([cx, cy, 0.16])
robot.goto([cx, cy, max(0.024, cz)])
g = robot.gripper("close")
assert g.holding, f"Failed to grasp red_cube: {g}"
robot.goto([cx, cy, 0.20])
print("PICKED", g.holding)
""",
                    epoch_id=guard.epoch_id,
                )
                assert pick_out.error is None, pick_out.error
                assert "PICKED True" in pick_out.output
                assert hal.get_state().is_holding_object is True

                # Step 2: Run `[robot.goto(...), robot.gripper("open")]` and trigger L2 flush mid-goto!
                cell_epoch = guard.epoch_id
                flush_fired = threading.Event()

                def _inject_mid_goto_flush() -> None:
                    time.sleep(0.12)
                    guard.trigger_flush(
                        "L2_COMPLIANT_ABORT",
                        "mid_cell_force_spike_11n",
                        hal.get_state(),
                    )
                    flush_fired.set()

                flusher = threading.Thread(target=_inject_mid_goto_flush, daemon=True)
                flusher.start()

                cell_out = session.run_cell_sync(
                    """
robot.goto([0.58, 0.24, 0.20], speed=0.04)
trailing_release_reached = True
robot.gripper("open")
""",
                    epoch_id=cell_epoch,
                )
                flusher.join(timeout=2.0)

                assert flush_fired.is_set()
                assert cell_out.flushed is True
                assert cell_out.flush_event is not None
                assert cell_out.flush_event.level == "L2_COMPLIANT_ABORT"
                assert cell_out.error is not None
                assert "Blocked" in cell_out.error
                assert "ABORTED_BY_FLUSH" in cell_out.error

                # Verify trailing `robot.gripper("open")` NEVER ran and the cube is STILL held!
                check_out = session.run_cell_sync(
                    "print('TRAILING_RAN', 'trailing_release_reached' in globals())",
                    epoch_id=guard.epoch_id,
                )
                assert check_out.error is None
                assert "TRAILING_RAN False" in check_out.output
                assert hal.get_state().is_holding_object is True, "Held object was dropped after flush!"

                # Step 3: Even if a cell catches `Blocked` via `try/except`, a stale-epoch
                # trailing `robot.gripper("open")` MUST STILL abort and NEVER drop the cube!
                stale_epoch = cell_epoch  # older than guard.epoch_id!
                hostile_out = session.run_cell_sync(
                    """
try:
    robot.goto([0.55, 0.15, 0.20])
except Blocked:
    pass
robot.gripper("open")
""",
                    epoch_id=stale_epoch,
                )
                assert hostile_out.flushed is True
                assert hostile_out.error is not None and "ABORTED_BY_FLUSH" in hostile_out.error
                assert hal.get_state().is_holding_object is True
        finally:
            perc.stop()
    finally:
        hal.stop()


# ---------------------------------------------------------------------------
# 4. Full Closed-Loop FastRUASandboxRunner + Live MuJoCo + EGL + Real Kernel + SSE
# ---------------------------------------------------------------------------


def test_fast_rua_sandbox_runner_live_mujoco_sse_closed_loop(tmp_path: Path) -> None:
    async def _run() -> None:
        task = get_task_by_id("pick_red_cube_to_blue_zone", seed=0)

        captured_requests: list[dict[str, Any]] = []
        usage_records: list[tuple[int, int]] = []
        server_validation_errors: list[str] = []
        first_system_prompt: Optional[str] = None
        turn_counter = {"n": 0}

        async def handle_completions(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            captured_requests.append(body)
            turn_counter["n"] += 1
            t_idx = turn_counter["n"]

            messages = body.get("messages") or []
            try:
                _assert_valid_openai_multiturn_messages(messages)
                assert body.get("max_tokens") == 4096
                assert body.get("tools") == FAST_RUA_PYTHON_TOOLS
                assert body.get("tool_choice") == "auto"
                assert body.get("stream") is True
                assert body.get("stream_options") == {"include_usage": True}
                assert (body.get("chat_template_kwargs") or {}).get("enable_thinking") is False

                sys_txt = str(messages[0]["content"])
                nonlocal first_system_prompt
                if first_system_prompt is None:
                    first_system_prompt = sys_txt
                    # Verify REAL `harness/prompts/libero_concise/system.md` was loaded & rendered!
                    assert "# 1. Your job and the rules" in sys_txt
                    assert "robot.measure(target)" in sys_txt
                    assert "{{" not in sys_txt and "}}" not in sys_txt
                else:
                    assert sys_txt == first_system_prompt, "Static system prompt mutated!"
            except AssertionError as exc:
                server_validation_errors.append(f"turn {t_idx}: {exc}")

            prompt_tokens = 1800 + 250 * t_idx
            # Turn 1 is cold (0 cached); turns 2..N hit KV prefix cache at ~90% (>= 0.70 overall!).
            cached_tokens = 0 if t_idx == 1 else int(round(prompt_tokens * 0.92))

            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream; charset=utf-8"},
            )
            await resp.prepare(request)

            if t_idx == 1:
                # Intentionally truncated output (`finish_reason="length"`) to test truncation recovery!
                trunc_text = (
                    "Let me analyze the workspace carefully.\n"
                    "<tool_call>\n<function=python>\n<parameter=code>\n"
                    "robot.look('all')\n# truncated before closing tags..."
                )
                ev1 = {"choices": [{"index": 0, "delta": {"content": trunc_text}, "finish_reason": None}]}
                ev2 = {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": 64,
                        "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    },
                }
                for ev in (ev1, ev2):
                    await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    await asyncio.sleep(0.005)
                usage_records.append((prompt_tokens, cached_tokens))
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                return resp

            if t_idx == 2:
                # Verify truncation notice arrived in the last user message!
                last_msg = messages[-1]
                assert last_msg["role"] == "user"
                assert "finish_reason='length'" in str(last_msg["content"])
                xml_reply = (
                    "I will send a short look cell first.\n"
                    "<tool_call>\n<function=python>\n<parameter=code>\n"
                    "pic = robot.look('all')\n"
                    "print('LOOK_DONE', pic.cams)\n"
                    "</parameter>\n</function>\n</tool_call>"
                )
            elif t_idx == 3:
                # Verify real `robot.look()` multimodal JPEG images arrived in the latest user message!
                last_msg = messages[-1]
                assert last_msg["role"] == "user"
                assert isinstance(last_msg["content"], list)
                img_parts = [p for p in last_msg["content"] if p.get("type") == "image_url"]
                assert len(img_parts) >= 2, f"Expected >=2 robot.look() images, got {len(img_parts)}"
                assert any(
                    m["role"] == "tool" and "LOOK_DONE" in str(m.get("content", ""))
                    for m in messages
                )
                xml_reply = (
                    "Now measure the red_cube and blue_zone from RGB-D perception.\n"
                    "<tool_call>\n<function=python>\n<parameter=code>\n"
                    "cube = robot.measure('red_cube')\n"
                    "zone = robot.measure('blue_zone')\n"
                    "print('MEASURED', cube.center, zone.center)\n"
                    "</parameter>\n</function>\n</tool_call>"
                )
            elif t_idx == 4:
                # Verify real `Thing` measurement stdout arrived in the `tool` message!
                assert messages[-1]["role"] == "tool"
                assert "MEASURED" in str(messages[-1]["content"])
                # Use PERSISTENT variables `cube` and `zone` from Turn 3 (no re-measure, no hardcoding!)
                xml_reply = (
                    "Using persistent variables cube and zone to pick and place.\n"
                    "<tool_call>\n<function=python>\n<parameter=code>\n"
                    "cx, cy, cz = cube.center\n"
                    "zx, zy, zz = zone.center\n"
                    "robot.goto([cx, cy, 0.16])\n"
                    "robot.goto([cx, cy, max(0.024, cz)])\n"
                    "g = robot.gripper('close')\n"
                    "assert g.holding, f'grasp failed: {g}'\n"
                    "robot.goto([cx, cy, 0.18])\n"
                    "robot.goto([zx, zy, 0.18])\n"
                    "robot.goto([zx, zy, 0.042])\n"
                    "robot.gripper('open')\n"
                    "robot.goto([zx, zy, 0.16])\n"
                    "print('PLACED_DONE')\n"
                    "</parameter>\n</function>\n</tool_call>"
                )
            else:
                xml_reply = (
                    "<tool_call>\n<function=finish>\n"
                    "<parameter=status>keep_partial</parameter>\n"
                    "<parameter=summary>Placed red_cube onto blue_zone</parameter>\n"
                    "</function>\n</tool_call>"
                )

            mid = len(xml_reply) // 2
            chunks = [
                {"choices": [{"index": 0, "delta": {"content": xml_reply[:mid]}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {"content": xml_reply[mid:]}, "finish_reason": None}]},
                {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": max(20, len(xml_reply) // 4),
                        "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    },
                },
            ]
            for ev in chunks:
                await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                await asyncio.sleep(0.005)
            usage_records.append((prompt_tokens, cached_tokens))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_completions)
        web_runner = web.AppRunner(app)
        await web_runner.setup()
        site = web.TCPSite(web_runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        hal = MuJoCoWallClockHAL()
        hal.start()
        rec_path = tmp_path / "sandbox_mode_a.jsonl"
        recorder = TimelineRecorder(output_path=rec_path)
        client = PreemptableVLLMClient(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="fast-rua-qwen27b",
            protocol_mode="fast_rua_python",
        )
        assert client.max_tokens == 4096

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
                # Wait until EGL perception tracks both objects from rendered RGB-D.
                t_wait = time.monotonic() + 5.0
                while time.monotonic() < t_wait:
                    objs, _ = perc.get_scene_objects()
                    labels = {o.label for o in objs if o.status == "tracked"}
                    if {"red_cube", "blue_zone"}.issubset(labels):
                        break
                    await asyncio.sleep(0.05)

                sandbox_runner = FastRUASandboxRunner(
                    hal=hal,
                    perception=perc,
                    flush_guard=guard,
                    vllm_client=client,
                    recorder=recorder,
                    config=FastRUASessionConfig(
                        mode="async_m1",
                        max_turns=10,
                        timeout_s=30.0,
                        images_max=20,
                        images_low=12,
                    ),
                )
                result = await sandbox_runner.run_episode(task)
            finally:
                perc.stop()
        finally:
            await client.aclose()
            recorder.close()
            hal.stop()
            await web_runner.cleanup()

        assert server_validation_errors == [], f"Server validation errors: {server_validation_errors}"
        assert len(captured_requests) >= 4
        assert result.success is True, f"Episode failed: {result.to_dict()}"
        assert result.total_commands >= 7
        assert result.details["truncation_count"] == 1
        assert "libero_concise/system.md" in str(result.details["system_prompt_source"])
        assert result.prefix_cache_hit_rate >= 0.70

        expected_hit = round(
            sum(c for _, c in usage_records) / float(sum(p for p, _ in usage_records)),
            4,
        )
        assert result.prefix_cache_hit_rate == pytest.approx(expected_hit, abs=1e-3)
        assert rec_path.exists()
        replayer = TimelineReplayer.from_jsonl(rec_path)
        four = replayer.reconstruct_four_timelines()
        assert tuple(four.keys()) == CORE_STREAMS
        for stream_name in CORE_STREAMS:
            assert len(four[stream_name]) > 0, f"Empty core stream {stream_name!r}"
        comp = replayer.verify_replay_completeness()
        assert comp["complete"] is True, f"Timeline replay incomplete: {comp}"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. Sliding Image Retention Window (20 -> 12) & Mid-Inference Flush Preemption
# ---------------------------------------------------------------------------


def test_sliding_image_window_and_mid_inference_flush_abort() -> None:
    # A. Sliding picture window: keep pinned start pics, drop oldest unpinned when > 20 down to 12.
    conv = FastRUAConversation("system prompt", images_max=20, images_low=12)
    dummy_jpg = b"\xff\xd8" + b"X" * 200 + b"\xff\xd9"
    conv.add_user(
        "Task card",
        [("agentview", dummy_jpg), ("wrist", dummy_jpg)],
        captions=["agentview at the start", "wrist at the start"],
        pinned=True,
    )
    assert conv.live_counts()[0] == 2

    for turn in range(1, 21):
        call_id = f"call_{turn}"
        conv.add_assistant(
            "",
            [{"id": call_id, "type": "function", "function": {"name": "python", "arguments": '{"code": "robot.look()"}'}}],
        )
        conv.add_tool(call_id, "[picture attached: agentview]")
        conv.add_user(f"Look turn {turn}", [("agentview", dummy_jpg)], pinned=False)

    assert conv.live_counts()[0] == 22
    dropped = conv.trim()
    assert len(dropped) == 10
    assert conv.live_counts()[0] == 12
    # Pinned start pictures #1 and #2 must NEVER be dropped!
    assert 1 not in dropped and 2 not in dropped

    wire = conv.wire()
    _assert_valid_openai_multiturn_messages(wire)
    # Dropped pictures are replaced with text placeholders.
    wire_str = json.dumps(wire)
    assert "removed to keep the conversation small" in wire_str

    # B. Mid-inference flush immediately aborts SSE stream; L3 e-stop halts runner cleanly.
    async def _run_preemption() -> None:
        server_started_stream = asyncio.Event()
        req_count = {"n": 0}

        async def handle_completions(request: web.Request) -> web.StreamResponse:
            await request.json()
            req_count["n"] += 1
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream; charset=utf-8"},
            )
            await resp.prepare(request)
            if req_count["n"] == 1:
                server_started_stream.set()
                try:
                    for i in range(100):
                        ev = {"choices": [{"index": 0, "delta": {"content": f"tok{i} "}, "finish_reason": None}]}
                        await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                        await asyncio.sleep(0.02)
                except (ConnectionResetError, asyncio.CancelledError, OSError):
                    return resp
            # Turn 2: non-streaming or fast finish after L1 recovery
            ev = {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_fin",
                                    "type": "function",
                                    "function": {
                                        "name": "finish",
                                        "arguments": '{"status": "stuck", "summary": "handled flush"}',
                                    },
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 500, "completion_tokens": 12, "cached_tokens": 400},
            }
            await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_completions)
        web_runner = web.AppRunner(app)
        await web_runner.setup()
        site = web.TCPSite(web_runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        hal = MockRobotHAL()
        perc = MockPerceptionSource(objects=[_make_scene_obj("red_cube", (0.45, 0.0, 0.03))])
        guard = EpochFlushGuard(hal=hal, initial_epoch=1)
        client = PreemptableVLLMClient(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="fast-rua-qwen27b",
            protocol_mode="fast_rua_python",
        )
        runner = FastRUASandboxRunner(
            hal=hal,
            perception=perc,
            flush_guard=guard,
            vllm_client=client,
            config=FastRUASessionConfig(max_turns=5, timeout_s=10.0),
        )
        spec = TaskSpec(task_id="flush_test", instruction="Pick red_cube.", objects=[], goal={})

        try:
            ep_task = asyncio.create_task(runner.run_episode(spec))
            await asyncio.wait_for(server_started_stream.wait(), timeout=5.0)
            await asyncio.sleep(0.05)
            # Trigger L1 flush while SSE stream is active!
            guard.trigger_flush("L1_SOFT_HOLD", "target_moved_mid_inference", hal.get_state())
            res = await asyncio.wait_for(ep_task, timeout=10.0)
            assert res.flush_count == 1
            assert res.aborted_inferences == 1
            assert res.details["end_reason"] == "finish"
            _assert_valid_openai_multiturn_messages(runner.last_messages)

            # Verify L3_HARD_ESTOP halts immediately!
            guard.trigger_flush("L3_HARD_ESTOP", "critical_force", hal.get_state())
            res_estop = await runner.run_episode(spec)
            assert res_estop.details["end_reason"] == "estop"
            assert res_estop.details["estop_latched"] is True
        finally:
            await client.aclose()
            await web_runner.cleanup()

    asyncio.run(_run_preemption())


# ---------------------------------------------------------------------------
# 6. PreemptableVLLMClient.generate_raw (Streaming + Non-Streaming) & Dual-Arm Proxy
# ---------------------------------------------------------------------------


def test_vllm_generate_raw_non_streaming_and_dual_arm_proxy() -> None:
    async def _run_raw() -> None:
        mode = {"kind": "non_stream_openai"}

        async def handle(request: web.Request) -> web.Response:
            await request.json()
            if mode["kind"] == "non_stream_openai":
                return web.json_response(
                    {
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "Checking scene.",
                                    "tool_calls": [
                                        {
                                            "id": "call_ns_1",
                                            "type": "function",
                                            "function": {
                                                "name": "python",
                                                "arguments": '{"code": "robot.look()"}',
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 1000,
                            "completion_tokens": 18,
                            "prompt_tokens_details": {"cached_tokens": 800},
                        },
                    }
                )
            return web.json_response(
                {
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": (
                                    "Thinking briefly.\n"
                                    "<tool_call><function=python><parameter=code>\n"
                                    "print(1 + 1)\n"
                                    "</parameter></function></tool_call>"
                                ),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 600, "completion_tokens": 15, "cached_tokens": 450},
                }
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        client = PreemptableVLLMClient(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="fast-rua-qwen27b",
            protocol_mode="fast_rua_python",
        )
        assert client.max_tokens == 4096
        try:
            r1 = await client.generate_raw(
                [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
                epoch_id=1,
                request_id="raw_1",
                tools=FAST_RUA_PYTHON_TOOLS,
            )
            assert isinstance(r1, RawInferenceReply)
            assert not r1.aborted
            assert r1.finish_reason == "tool_calls"
            assert client.last_finish_reason == "tool_calls"
            assert r1.content == "Checking scene."
            assert len(r1.raw_tool_calls) == 1
            assert r1.raw_tool_calls[0]["id"] == "call_ns_1"
            assert r1.raw_tool_calls[0]["function"]["name"] == "python"
            assert r1.cached_tokens == 800

            mode["kind"] = "non_stream_xml"
            r2 = await client.generate_raw(
                [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
                epoch_id=2,
                request_id="raw_2",
            )
            assert not r2.aborted
            assert r2.finish_reason == "stop"
            assert r2.content == "Thinking briefly."
            assert len(r2.raw_tool_calls) == 1
            assert r2.raw_tool_calls[0]["function"]["name"] == "python"
            assert json.loads(r2.raw_tool_calls[0]["function"]["arguments"]) == {"code": "print(1 + 1)"}
        finally:
            await client.aclose()
            await runner.cleanup()

    asyncio.run(_run_raw())

    # Verify explicit `proxy="rua_harness.robot.proxy"` (dual-arm RoboDojo proxy) also works cleanly,
    # AND `hal.is_episode_over()` triggers `Stop` cleanly!
    class _OverHAL(MockRobotHAL):
        def __init__(self) -> None:
            super().__init__()
            self.over = False

        def is_episode_over(self) -> bool:
            return self.over

    hal = _OverHAL()
    perc = MockPerceptionSource(objects=[_make_scene_obj("red_cube", (0.45, 0.0, 0.03))])
    guard = EpochFlushGuard(hal=hal, initial_epoch=1)
    dispatch = AsyncRobotDispatch(hal=hal, perception=perc, flush_guard=guard)

    with AsyncKernelSession(dispatch, proxy=DUAL_ARM_SANDBOX_PROXY) as session:
        out_dual = session.run_cell_sync(
            """
mv = robot.goto("right", [0.45, 0.0, 0.20], dry_run=True)
g = robot.gripper("right", "open")
st = robot.state()
print("DUAL_OK", mv.arm, mv.dry_run, mv.reached, g.arm, round(st.right.at[0], 2))
""",
            epoch_id=1,
        )
        assert out_dual.error is None, out_dual.error
        assert "DUAL_OK right True True right" in out_dual.output

        hal.over = True
        out_over = session.run_cell_sync("robot.goto('right', [0.45, 0.0, 0.15])", epoch_id=1)
        assert out_over.stopped is True


# ---------------------------------------------------------------------------
# 7. Verifier Regressions: LIBERO Yaw (No Gimbal Lock), Negative on_z,
#    Stale-Epoch Race, HTTP Error Guard, Narrowing grip=, & sim_step_count
# ---------------------------------------------------------------------------


def _rot_to_quat_xyzw(R: np.ndarray) -> list[float]:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        return [
            float((R[2, 1] - R[1, 2]) / s),
            float((R[0, 2] - R[2, 0]) / s),
            float((R[1, 0] - R[0, 1]) / s),
            float(0.25 * s),
        ]
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + float(R[0, 0] - R[1, 1] - R[2, 2]))
        return [
            float(0.25 * s),
            float((R[0, 1] + R[1, 0]) / s),
            float((R[0, 2] + R[2, 0]) / s),
            float((R[2, 1] - R[1, 2]) / s),
        ]
    if R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + float(R[1, 1] - R[0, 0] - R[2, 2]))
        return [
            float((R[0, 1] + R[1, 0]) / s),
            float(0.25 * s),
            float((R[1, 2] + R[2, 1]) / s),
            float((R[0, 2] - R[2, 0]) / s),
        ]
    s = 2.0 * np.sqrt(1.0 + float(R[2, 2] - R[0, 0] - R[1, 1]))
    return [
        float((R[0, 2] + R[2, 0]) / s),
        float((R[1, 2] + R[2, 1]) / s),
        float(0.25 * s),
        float((R[1, 0] - R[0, 1]) / s),
    ]


def test_verifier_regressions_libero_yaw_negative_on_z_grip_and_sim_steps() -> None:
    from async_rua.scheduler.kernel_bridge import _quat_xyzw_to_yaw_deg
    from rua_harness.benches.pose import rotation_of

    # 1. Zero gimbal lock on LIBERO top-down Rz(yaw) @ Ry(90°) for every yaw angle!
    for yaw_deg in (-135.0, -90.0, -45.0, 0.0, 30.0, 60.0, 90.0, 135.0):
        q_libero = _rot_to_quat_xyzw(rotation_of(90.0, yaw_deg, 0.0))
        assert _quat_xyzw_to_yaw_deg(q_libero) == pytest.approx(yaw_deg, abs=0.2)
        q_mujoco = [np.cos(0.5 * np.radians(yaw_deg)), np.sin(0.5 * np.radians(yaw_deg)), 0.0, 0.0]
        assert _quat_xyzw_to_yaw_deg(q_mujoco) == pytest.approx(yaw_deg, abs=0.2)

    # 2. Negative LIBERO on_z/bottom, narrowing `goto(xyz, grip=0.5)`, & `sim_step_count` delta!
    class _LiberoLikeMockHAL(MockRobotHAL):
        def __init__(self) -> None:
            super().__init__()
            self.sim_step_count = 100
            self.eef_pose = [0.45, 0.0, 0.25, *_rot_to_quat_xyzw(rotation_of(90.0, 60.0, 0.0))]
            self.gripper_width = 0.08

        def send_motion(self, cmd):
            res = super().send_motion(cmd)
            if cmd.name == "move_to":
                self.sim_step_count += 17
            elif cmd.name in ("grasp", "release"):
                self.sim_step_count += 9
                if "width_m" in cmd.args:
                    self.gripper_width = float(cmd.args["width_m"])
            return res

    hal = _LiberoLikeMockHAL()
    perc = MockPerceptionSource(
        objects=[
            # LIBERO bowl resting on a negative-z table (`cz - 0.5*bz = 0.014 - 0.025 = -0.011`)!
            _make_scene_obj("black bowl", (0.55, 0.05, 0.014), bbox=(0.12, 0.12, 0.050), obj_id="lib_bowl"),
        ]
    )
    guard = EpochFlushGuard(
        hal=hal,
        initial_epoch=1,
        workspace_bounds=((0.05, 0.90), (-0.55, 0.55), (-0.05, 0.80)),
    )
    dispatch = AsyncRobotDispatch(hal=hal, perception=perc, flush_guard=guard)

    with AsyncKernelSession(dispatch) as session:
        out = session.run_cell_sync(
            """
st = robot.state()
assert abs(st.angles[1] - 60.0) < 0.5, f"LIBERO yaw gimbal lock: {st.angles}"

bowl = robot.measure("black bowl")
assert abs(bowl.on_z - (-0.011)) < 1e-4, f"on_z clamped: {bowl.on_z}"
assert abs(bowl.bottom - (-0.011)) < 1e-4, f"bottom clamped: {bowl.bottom}"

# Narrowing grip=0.5 from open (0.08 m -> 0.04 m) must execute gripper adjustment!
mv = robot.goto([0.50, 0.05, 0.20], grip=0.5)
assert mv.steps == 17, f"Expected exact sim_step_count delta 17, got {mv.steps}"
g = robot.gripper("open")
assert g.steps == 9, f"Expected exact sim_step_count delta 9, got {g.steps}"
print("REGRESSIONS_OK", st.angles[1], bowl.on_z, mv.steps, g.steps)
""",
            epoch_id=1,
        )
        assert out.error is None, out.error
        assert "REGRESSIONS_OK 60.0 -0.011 17 9" in out.output
        assert any(
            c.name in ("grasp", "release") and c.args.get("width_m") == pytest.approx(0.04, abs=1e-3)
            for c in hal.dispatched
        ), f"Narrowing grip=0.5 was skipped! Dispatched: {[ (c.name, c.args) for c in hal.dispatched ]}"


def test_verifier_regressions_stale_epoch_race_http_error_and_truncation_cap() -> None:
    async def _run() -> None:
        # Case A: Stale-epoch race right before `generate_raw()` returns (non-aborted reply on old epoch).
        hal_a = MockRobotHAL()
        perc_a = MockPerceptionSource(objects=[_make_scene_obj("red_cube", (0.45, 0.0, 0.03))])
        guard_a = EpochFlushGuard(hal=hal_a, initial_epoch=1)

        class _RacingClient:
            def __init__(self) -> None:
                self.calls = 0

            async def abort_all(self, reason: str = "epoch_changed") -> int:
                return 0

            async def generate_raw(
                self,
                messages: list[dict[str, Any]],
                *,
                epoch_id: int,
                request_id: str,
                tools: Any = None,
                max_tokens: Any = None,
            ) -> RawInferenceReply:
                del messages, tools, max_tokens
                self.calls += 1
                if self.calls == 1:
                    # Simulate a flush landing JUST as the final token arrives (before abort_all cancels)!
                    guard_a.trigger_flush("L1_SOFT_HOLD", "late_race_flush", hal_a.get_state())
                    return RawInferenceReply(
                        request_id=request_id,
                        epoch_id=epoch_id,
                        content="Stale plan that must NOT execute!",
                        raw_tool_calls=[
                            {
                                "id": "call_stale_1",
                                "type": "function",
                                "function": {
                                    "name": "python",
                                    "arguments": '{"code": "robot.goto([0.55, 0.1, 0.2])"}',
                                },
                            }
                        ],
                        finish_reason="tool_calls",
                        aborted=False,
                    )
                return RawInferenceReply(
                    request_id=request_id,
                    epoch_id=epoch_id,
                    content="Replanning on new epoch.",
                    raw_tool_calls=[
                        {
                            "id": "call_fresh_2",
                            "type": "function",
                            "function": {
                                "name": "finish",
                                "arguments": '{"status": "keep_partial", "summary": "replanned cleanly"}',
                            },
                        }
                    ],
                    finish_reason="tool_calls",
                    aborted=False,
                )

        runner_a = FastRUASandboxRunner(
            hal=hal_a,
            perception=perc_a,
            flush_guard=guard_a,
            vllm_client=_RacingClient(),  # type: ignore[arg-type]
            config=FastRUASessionConfig(max_turns=5, timeout_s=10.0),
        )
        spec = TaskSpec(task_id="race_test", instruction="Pick red_cube.", objects=[], goal={})
        res_a = await runner_a.run_episode(spec)
        assert res_a.aborted_inferences == 1
        assert res_a.total_commands == 0, "Stale-epoch racing reply must NOT execute!"
        assert len(hal_a.dispatched) == 0
        assert res_a.details["end_reason"] == "finish"
        _assert_valid_openai_multiturn_messages(runner_a.last_messages)
        # Stale assistant message must never have been appended to conversation history.
        assert not any(
            "Stale plan that must NOT execute!" in str(m.get("content", ""))
            for m in runner_a.last_messages
        )

        # Case B: HTTP 500 gateway error -> records `inference_error`, calls `hal.soft_hold()`, clean exit.
        async def handle_500(request: web.Request) -> web.Response:
            return web.Response(status=500, text="Internal Server Error")

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_500)
        web_runner = web.AppRunner(app)
        await web_runner.setup()
        site = web.TCPSite(web_runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        hal_b = MockRobotHAL()
        guard_b = EpochFlushGuard(hal=hal_b, initial_epoch=1)
        rec_b = TimelineRecorder()
        client_b = PreemptableVLLMClient(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="fast-rua-qwen27b",
            protocol_mode="fast_rua_python",
        )
        try:
            runner_b = FastRUASandboxRunner(
                hal=hal_b,
                perception=perc_a,
                flush_guard=guard_b,
                vllm_client=client_b,
                recorder=rec_b,
                config=FastRUASessionConfig(max_turns=5, timeout_s=10.0),
            )
            res_b = await runner_b.run_episode(spec)
            assert res_b.details["end_reason"] == "gateway_error"
            assert res_b.details["gateway_error"] is not None
            assert hal_b.motion_mode == "soft_hold"
            assert any(
                e.stream == "inference" and e.event_type == "inference_error"
                for e in rec_b.get_events()
            )
        finally:
            await client_b.aclose()
            await web_runner.cleanup()

        # Case C: `finish_reason="length"` with tool calls enforces `max_truncation_retries` cap!
        class _LengthCapClient:
            async def abort_all(self, reason: str = "epoch_changed") -> int:
                return 0

            async def generate_raw(
                self,
                messages: list[dict[str, Any]],
                *,
                epoch_id: int,
                request_id: str,
                tools: Any = None,
                max_tokens: Any = None,
            ) -> RawInferenceReply:
                del messages, tools, max_tokens
                return RawInferenceReply(
                    request_id=request_id,
                    epoch_id=epoch_id,
                    content="",
                    raw_tool_calls=[
                        {
                            "id": f"call_{request_id}",
                            "type": "function",
                            "function": {"name": "python", "arguments": '{"code": "print(1)"}'},
                        }
                    ],
                    finish_reason="length",
                    aborted=False,
                )

        hal_c = MockRobotHAL()
        guard_c = EpochFlushGuard(hal=hal_c, initial_epoch=1)
        runner_c = FastRUASandboxRunner(
            hal=hal_c,
            perception=perc_a,
            flush_guard=guard_c,
            vllm_client=_LengthCapClient(),  # type: ignore[arg-type]
            config=FastRUASessionConfig(max_turns=10, max_truncation_retries=2, timeout_s=10.0),
        )
        res_c = await runner_c.run_episode(spec)
        assert res_c.details["end_reason"] == "truncation_limit"
        assert res_c.details["truncation_count"] == 3

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 8. Live LIBERO Bugfix Regressions (#55): On-Demand SAM3 find/measure,
#    True Pixel Back-Projection, Near-Vertical Yaw, & Force Limit Passthrough
# ---------------------------------------------------------------------------


def _make_pinhole_calibration(
    name: str,
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    *,
    width: int = 160,
    height: int = 120,
    fx: float = 180.0,
    fy: float = 180.0,
):
    from async_rua.contracts import CameraCalibration

    eye_v = np.asarray(eye, dtype=np.float64)
    tgt_v = np.asarray(target, dtype=np.float64)
    forward = tgt_v - eye_v
    forward /= np.linalg.norm(forward)
    cam_z = -forward
    up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(cam_z, up_world))) > 0.99:
        up_world = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    cam_x = np.cross(up_world, cam_z)
    cam_x /= np.linalg.norm(cam_x)
    cam_y = np.cross(cam_z, cam_x)
    cam_y /= np.linalg.norm(cam_y)

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = cam_x
    c2w[:3, 1] = cam_y
    c2w[:3, 2] = cam_z
    c2w[:3, 3] = eye_v
    return CameraCalibration(
        name=name,
        width=width,
        height=height,
        fx=fx,
        fy=fy,
        cx=(width - 1) / 2.0,
        cy=(height - 1) / 2.0,
        extrinsic_c2w=c2w.tolist(),
    )


def _render_analytic_rgbd(
    boxes: list[tuple[str, tuple[float, float, float], tuple[float, float, float], tuple[int, int, int], bool]],
    cal: Any,
    *,
    table_z: float = -0.010,
) -> tuple[Any, dict[str, np.ndarray]]:
    from async_rua.contracts import RGBDFrame

    h, w = cal.height, cal.width
    ext = np.asarray(cal.extrinsic_c2w, dtype=np.float64)
    rot, origin = ext[:3, :3], ext[:3, 3]

    us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    local_dir = np.stack(
        [(us - cal.cx) / cal.fx, -(vs - cal.cy) / cal.fy, -np.ones_like(us)],
        axis=-1,
    )
    world_dir = local_dir @ rot.T

    rgb = np.full((h, w, 3), 195, dtype=np.uint8)
    depth = np.full((h, w), np.inf, dtype=np.float64)
    owner = np.full((h, w), -1, dtype=np.int32)

    dz = world_dir[:, :, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_table = (table_z - origin[2]) / dz
    hit_table = np.isfinite(t_table) & (t_table > 0.05) & (t_table < 6.0)
    depth[hit_table] = t_table[hit_table]

    inv_dir = np.where(
        np.abs(world_dir) > 1e-12,
        1.0 / np.where(np.abs(world_dir) > 1e-12, world_dir, 1.0),
        np.inf,
    )
    for idx, (_name, center, size, color, _is_robot) in enumerate(boxes):
        c = np.asarray(center, dtype=np.float64)
        half = 0.5 * np.asarray(size, dtype=np.float64)
        t0 = (c - half - origin) * inv_dir
        t1 = (c + half - origin) * inv_dir
        t_enter = np.max(np.minimum(t0, t1), axis=-1)
        t_exit = np.min(np.maximum(t0, t1), axis=-1)
        hit = (t_exit >= np.maximum(t_enter, 0.03)) & (t_enter < depth)
        if not np.any(hit):
            continue
        depth[hit] = t_enter[hit]
        rgb[hit] = np.asarray(color, dtype=np.uint8)
        owner[hit] = idx

    robot_mask = np.zeros((h, w), dtype=bool)
    masks: dict[str, np.ndarray] = {}
    for idx, (name, _c, _s, _col, is_robot) in enumerate(boxes):
        m = owner == idx
        masks[name] = m
        if is_robot:
            robot_mask |= m

    frame = RGBDFrame(
        cam_name=cal.name,
        monotonic_ns=now_ns(),
        rgb=rgb,
        depth=np.where(np.isfinite(depth), depth, 0.0).astype(np.float32),
        rgb_jpeg=b"",
        calibration=cal,
        robot_mask=robot_mask,
    )
    return frame, masks


def test_live_fix_on_demand_sam3_find_and_true_pixel_backprojection_measure() -> None:
    """Verify #55 Bug #2: on-demand SAM3 find/measure + true mask.pixels 3D back-projection."""
    import base64
    import http.server
    import io
    from PIL import Image
    from async_rua.perception_daemon import Sam3Segmenter, sam3_image_id

    def _png_b64(mask: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _bbox_list(mask: np.ndarray) -> list[int]:
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return [0, 0, 0, 0]
        return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]

    # LIBERO-style tabletop at z = -0.010 m with black bowl, plate, ramekin, and a robot arm link.
    table_z = -0.010
    bowl_gt = (0.59, 0.16, 0.015)  # height 0.050 -> bottom -0.010, top 0.040
    plate_gt = (0.72, 0.16, 0.002)  # height 0.024 -> bottom -0.010, top 0.014
    ramekin_gt = (0.46, 0.15, 0.012)  # height 0.044 -> bottom -0.010, top 0.034
    scene_boxes = [
        ("black bowl", bowl_gt, (0.09, 0.09, 0.050), (30, 30, 35), False),
        ("plate", plate_gt, (0.14, 0.14, 0.024), (235, 235, 235), False),
        ("ramekin", ramekin_gt, (0.075, 0.075, 0.044), (210, 195, 175), False),
        ("robot_link", (0.40, -0.14, 0.14), (0.06, 0.06, 0.10), (120, 120, 125), True),
    ]

    agent_cal = _make_pinhole_calibration(
        "agentview",
        eye=(0.98, -0.35, 0.56),
        target=(0.58, 0.12, 0.01),
        width=200,
        height=150,
        fx=200.0,
        fy=200.0,
    )
    wrist_cal = _make_pinhole_calibration(
        "wrist",
        eye=(0.59, 0.16, 0.52),
        target=(0.59, 0.16, 0.01),
        width=160,
        height=120,
        fx=180.0,
        fy=180.0,
    )

    agent_frame, agent_masks = _render_analytic_rgbd(scene_boxes, agent_cal, table_z=table_z)
    wrist_frame, wrist_masks = _render_analytic_rgbd(scene_boxes, wrist_cal, table_z=table_z)
    for name in ("black bowl", "plate", "ramekin"):
        assert int(np.count_nonzero(agent_masks[name])) >= 40, f"{name} too small in agentview"
    assert int(np.count_nonzero(wrist_masks["black bowl"])) >= 40

    img_masks_by_id = {
        sam3_image_id(agent_frame.rgb): agent_masks,
        sam3_image_id(wrist_frame.rgb): wrist_masks,
    }

    recorded_requests: list[dict[str, Any]] = []
    uploaded_images: dict[str, np.ndarray] = {}
    srv_lock = threading.Lock()

    class _Sam3Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"ok": True})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/image":
                raw = base64.b64decode(body["rgb_b64"])
                h, w = int(body["shape"][0]), int(body["shape"][1])
                rgb = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).copy()
                img_id = sam3_image_id(rgb)
                with srv_lock:
                    uploaded_images[img_id] = rgb
                self._send_json(200, {"image_id": img_id})
                return

            if self.path == "/segment":
                img_id = body.get("image_id", "")
                with srv_lock:
                    recorded_requests.append(dict(body))
                    has_img = img_id in uploaded_images
                if not has_img:
                    self._send_json(404, {"error": "unknown image"})
                    return
                cam_masks = img_masks_by_id.get(img_id, {})
                out_masks: list[dict[str, Any]] = []
                if "text" in body:
                    query = str(body["text"]).strip().lower()
                    if query in cam_masks and np.any(cam_masks[query]):
                        m = cam_masks[query]
                        out_masks.append(
                            {
                                "png_b64": _png_b64(m),
                                "score": 0.92,
                                "box": _bbox_list(m),
                                "area": int(np.count_nonzero(m)),
                            }
                        )
                        # Also inject a low-score robot-arm false positive to verify ON_ROBOT filtering!
                        if "robot_link" in cam_masks and np.any(cam_masks["robot_link"]):
                            rm_fp = cam_masks["robot_link"]
                            out_masks.append(
                                {
                                    "png_b64": _png_b64(rm_fp),
                                    "score": 0.35,
                                    "box": _bbox_list(rm_fp),
                                    "area": int(np.count_nonzero(rm_fp)),
                                }
                            )
                elif "points" in body:
                    pts = body["points"]
                    lbls = body.get("labels", [1] * len(pts))
                    pos = [p for p, lv in zip(pts, lbls) if lv == 1]
                    neg = [p for p, lv in zip(pts, lbls) if lv == 0]
                    for obj_name, m in cam_masks.items():
                        if obj_name == "robot_link" or not np.any(m):
                            continue
                        h_m, w_m = m.shape
                        hit_pos = any(
                            m[min(max(int(round(p[1])), 0), h_m - 1), min(max(int(round(p[0])), 0), w_m - 1)]
                            for p in pos
                        )
                        hit_neg = any(
                            m[min(max(int(round(p[1])), 0), h_m - 1), min(max(int(round(p[0])), 0), w_m - 1)]
                            for p in neg
                        )
                        if hit_pos and not hit_neg:
                            out_masks.append(
                                {
                                    "png_b64": _png_b64(m),
                                    "score": 0.94,
                                    "box": _bbox_list(m),
                                    "area": int(np.count_nonzero(m)),
                                }
                            )
                elif "box" in body:
                    bx0, by0, bx1, by1 = (float(v) for v in body["box"])
                    for obj_name, m in cam_masks.items():
                        if obj_name == "robot_link" or not np.any(m):
                            continue
                        ys, xs = np.nonzero(m)
                        cx, cy = float(xs.mean()), float(ys.mean())
                        if bx0 <= cx <= bx1 and by0 <= cy <= by1:
                            out_masks.append(
                                {
                                    "png_b64": _png_b64(m),
                                    "score": 0.91,
                                    "box": _bbox_list(m),
                                    "area": int(np.count_nonzero(m)),
                                }
                            )
                self._send_json(200, {"masks": out_masks})
                return

            self._send_json(404, {"error": "not found"})

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Sam3Handler)
    httpd.daemon_threads = True
    port = int(httpd.server_address[1])
    srv_url = f"http://127.0.0.1:{port}"
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()

    class _RgbdHal(MockRobotHAL):
        def get_rgbd_frames(self):
            return {"agentview": agent_frame, "wrist": wrist_frame}

    try:
        hal = _RgbdHal()
        # PerceptionDaemon caches ONLY "plate" (NOT "black bowl", NOT "ramekin") — reproducing #55!
        daemon = PerceptionDaemon(
            hal,
            segmenter_backend="sam3",
            sam3_url=srv_url,
            expected_labels=["plate"],
            table_z=table_z,
        )
        try:
            cached_objs, _ = daemon.measure_once()
            assert [o.label for o in cached_objs] == ["plate"]
            # Clear recorded requests after warm-up tick so assertions focus on on-demand RPCs.
            with srv_lock:
                recorded_requests.clear()

            # Direct unit check of Sam3Segmenter.segment_prompt validation & robot_mask filtering
            sam_seg = daemon._segmenter
            assert isinstance(sam_seg, Sam3Segmenter)
            dets_bowl = sam_seg.segment_prompt(agent_frame, text="black bowl")
            assert len(dets_bowl) == 1  # robot_link false positive (score 0.35) filtered by ON_ROBOT!
            assert dets_bowl[0].label == "black bowl"
            assert int(np.count_nonzero(dets_bowl[0].mask & agent_frame.robot_mask)) == 0
            with pytest.raises(ValueError, match="not both"):
                sam_seg.segment_prompt(agent_frame, text="black bowl", points=[(10.0, 10.0)])

            # Compute exact click pixels on agentview for bowl, plate, and ramekin
            def _centroid(mask: np.ndarray) -> tuple[float, float]:
                ys, xs = np.nonzero(mask)
                return (round(float(xs.mean()), 1), round(float(ys.mean()), 1))

            px_bowl = _centroid(agent_masks["black bowl"])
            px_plate = _centroid(agent_masks["plate"])
            px_ramekin = _centroid(agent_masks["ramekin"])
            box_plate = _bbox_list(agent_masks["plate"])

            guard = EpochFlushGuard(hal=hal, initial_epoch=1, default_l2_force_limit_n=14.0)
            dispatch = AsyncRobotDispatch(
                hal=hal,
                perception=daemon,
                flush_guard=guard,
                table_z=table_z,
            )

            with srv_lock:
                recorded_requests.clear()

            # Test through the REAL confined sandbox subprocess (verifying pickle round-trip too!)
            with AsyncKernelSession(dispatch) as session:
                out = session.run_cell_sync(
                    f"""
# 1. Two clicks -> two real distinct masks -> two distinct accurate 3D Things (NEVER collapsing to cached plate!)
ms_bowl = robot.find("agentview", at={px_bowl})
ms_plate = robot.find("agentview", at={px_plate})
assert len(ms_bowl) == 1 and len(ms_plate) == 1
m1, m2 = ms_bowl[0], ms_plate[0]
assert m1.cam == "agentview" and m2.cam == "agentview"
assert m1.pixels.dtype == bool and m2.pixels.dtype == bool
assert m1.pixels.shape == {agent_frame.rgb.shape[:2]}
assert int(np.count_nonzero(m1.pixels & m2.pixels)) == 0, "Bowl and plate masks overlapped!"
assert m1.area == int(np.count_nonzero(m1.pixels)) and m1.area >= 40
assert m2.area == int(np.count_nonzero(m2.pixels)) and m2.area >= 40
assert m1.bbox == m1.box and m2.bbox == m2.box

t1 = robot.measure(m1)
t2 = robot.measure(m2)
assert t1.found and t2.found
err_bowl = float(np.linalg.norm(np.array(t1.center) - np.array({bowl_gt})))
err_plate = float(np.linalg.norm(np.array(t2.center) - np.array({plate_gt})))
assert err_bowl < 0.020, f"Bowl 3D error too high: {{t1.center}} vs {bowl_gt} (err={{err_bowl:.4f}})"
assert err_plate < 0.020, f"Plate 3D error too high: {{t2.center}} vs {plate_gt} (err={{err_plate:.4f}})"
assert abs(t1.center[0] - t2.center[0]) > 0.09, f"Bowl & plate collapsed to same X: {{t1.center}} vs {{t2.center}}"
assert t1.pos == t1.center and t1.bottom == t1.on_z and len(t1.bbox) == 3 and len(t1.size) == 3
assert t1.on_z < 0.0, f"Negative LIBERO on_z was clamped upward: {{t1.on_z}}"

# 2. On-demand text find() works even when "black bowl" is NOT in PerceptionDaemon cache!
ms_text = robot.find("agentview", "black bowl")
assert len(ms_text) == 1 and ms_text[0].label == "black bowl"
assert int(np.count_nonzero(ms_text[0].pixels & m1.pixels)) == m1.area

# 3. On-demand text measure("black bowl") fuses multi-view (agentview + wrist) via SAM3!
t_text = robot.measure("black bowl")
assert t_text.found and t_text.label == "black bowl"
assert set(t_text.views) == {{"agentview", "wrist"}}, f"Expected 2-view fusion, got {{t_text.views}}"
err_text = float(np.linalg.norm(np.array(t_text.center) - np.array({bowl_gt})))
assert err_text < 0.015, f"Multi-view text measure error: {{t_text.center}} vs {bowl_gt} (err={{err_text:.4f}})"

# 4. Pixel tuple measure(('agentview', px_ramekin)) prompts SAM3 and back-projects real pixels!
t_ram = robot.measure(("agentview", {px_ramekin}))
assert t_ram.found
err_ram = float(np.linalg.norm(np.array(t_ram.center) - np.array({ramekin_gt})))
assert err_ram < 0.020, f"Ramekin pixel measure error: {{t_ram.center}} vs {ramekin_gt}"

# 5. Box prompt + multi-point positive/negative prompt + cached mask_id + multi-view Mask list!
ms_box = robot.find("agentview", box=({box_plate[0]}, {box_plate[1]}, {box_plate[2]}, {box_plate[3]}))
assert len(ms_box) == 1 and int(np.count_nonzero(ms_box[0].pixels & m2.pixels)) == m2.area
ms_pts = robot.find("agentview", points=[{px_bowl}, {px_plate}], labels=[1, 0])
assert len(ms_pts) == 1 and int(np.count_nonzero(ms_pts[0].pixels & m1.pixels)) == m1.area
t_by_id = robot.measure(m1.id)
assert t_by_id.found and np.allclose(t_by_id.center, t1.center, atol=1e-4)
m_wrist_bowl = robot.find("wrist", "black bowl")[0]
t_mv_masks = robot.measure([m1, m_wrist_bowl])
assert t_mv_masks.found and set(t_mv_masks.views) == {{"agentview", "wrist"}}
assert float(np.linalg.norm(np.array(t_mv_masks.center) - np.array({bowl_gt}))) < 0.015

print("SAM3_ON_DEMAND_OK", t1.center, t2.center, t_text.views)
""",
                    epoch_id=1,
                )
                assert out.error is None, out.error
                assert "SAM3_ON_DEMAND_OK" in out.output

            # Verify SAM3 HTTP server actually received on-demand point, text, and box requests!
            with srv_lock:
                point_reqs = [r for r in recorded_requests if "points" in r]
                text_reqs = [r for r in recorded_requests if r.get("text") == "black bowl"]
                box_reqs = [r for r in recorded_requests if "box" in r]
            assert len(point_reqs) >= 4, f"Expected on-demand point requests, saw {recorded_requests}"
            assert len(text_reqs) >= 3, f"Expected on-demand text requests (find + 2-cam measure), saw {text_reqs}"
            assert len(box_reqs) >= 1, f"Expected on-demand box request, saw {recorded_requests}"

            # Also verify measure("black bowl") triggers on-demand SAM3 even when cache tracks
            # a non-exact label like "akita black bowl" (directly matching #55).
            with srv_lock:
                recorded_requests.clear()
            akita_perc = MockPerceptionSource(
                objects=[_make_scene_obj("akita black bowl", (0.75, 0.0, 0.05), obj_id="akita_1")]
            )
            akita_perc._segmenter = daemon._segmenter  # type: ignore[attr-defined]
            dispatch_akita = AsyncRobotDispatch(
                hal=hal,
                perception=akita_perc,
                flush_guard=guard,
                table_z=table_z,
            )
            t_akita = dispatch_akita._rpc_measure("black bowl")
            assert t_akita.found
            assert float(np.linalg.norm(np.array(t_akita.center) - np.array(bowl_gt))) < 0.015
            with srv_lock:
                assert any(r.get("text") == "black bowl" for r in recorded_requests)
        finally:
            daemon.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
        srv_thread.join(timeout=2.0)


def test_live_fix_near_vertical_yaw_fold_and_force_limit_passthrough() -> None:
    """Verify #55 Bug #4 (near-vertical yaw FOLD_DEG=10°) and P2 force-limit passthrough."""
    import math
    from async_rua.scheduler.kernel_bridge import _quat_xyzw_to_yaw_deg
    from rua_harness.benches.pose import rotation_of
    from rua_harness.geometry import exp_so3

    # 1. LIBERO top-down tool orientation tilted 1.5° off vertical (pitch = 88.5°, yaw = 0°)
    #    at EVERY azimuth (including the exact #55 -155° azimuth!) must report |yaw| < 3.0°!
    base_down = rotation_of(90.0, 0.0, 0.0)
    for az_deg in range(0, 360, 15):
        axis = np.array([math.cos(math.radians(az_deg)), math.sin(math.radians(az_deg)), 0.0])
        tilted = exp_so3(math.radians(1.5) * axis) @ base_down
        q_tilted = _rot_to_quat_xyzw(tilted)
        yaw_reported = _quat_xyzw_to_yaw_deg(q_tilted)
        assert abs(yaw_reported) < 3.0, (
            f"Near-vertical 1.5° tilt at az={az_deg}° jumped yaw to {yaw_reported}° (expected ~0°)"
        )

    # Exact #55 Turn 9 reproduction: Rz(-155°) @ Ry(88.5°) @ Rx(-155°) has pitch=88.5° & finger yaw=0°!
    q_bug55_repro = _rot_to_quat_xyzw(rotation_of(88.5, -155.0, -155.0))
    assert abs(_quat_xyzw_to_yaw_deg(q_bug55_repro)) < 3.0

    # Exact #55 Stage A live LIBERO start quaternion:
    q_libero_start = [0.01732, 0.72338, -0.01112, 0.69014]
    assert abs(_quat_xyzw_to_yaw_deg(q_libero_start)) < 3.0

    # Non-zero target yaw (e.g. +60°, -90°) tilted 1.5° off vertical stays accurate within 1.0°!
    for target_yaw in (-90.0, 60.0):
        rot_tilt = exp_so3(math.radians(1.5) * np.array([-0.8, -0.6, 0.0])) @ rotation_of(90.0, target_yaw, 0.0)
        got_yaw = _quat_xyzw_to_yaw_deg(_rot_to_quat_xyzw(rot_tilt))
        assert got_yaw == pytest.approx(target_yaw, abs=1.0)

    # 2. P2 force limit passthrough: guard with 14.0 N limit passes stop_on_force_n=14.0 to goto & gripper!
    hal = MockRobotHAL()
    perc = MockPerceptionSource()
    guard_14 = EpochFlushGuard(hal=hal, initial_epoch=1, default_l2_force_limit_n=14.0)
    dispatch_14 = AsyncRobotDispatch(hal=hal, perception=perc, flush_guard=guard_14)
    dispatch_14.begin_cell(epoch_id=1)
    dispatch_14._rpc_goto([0.45, 0.0, 0.22])
    dispatch_14._rpc_gripper("close")
    dispatch_14._rpc_gripper("open")

    names = [c.name for c in hal.dispatched]
    assert "move_to" in names and "grasp" in names and "release" in names
    for cmd in hal.dispatched:
        assert cmd.stop_on_force_n == pytest.approx(14.0), (
            f"Command {cmd.name} used stop_on_force_n={cmd.stop_on_force_n} instead of guard's 14.0 N"
        )


def test_fast_rua_sandbox_runner_pauses_perception_during_inference() -> None:
    """FastRUASandboxRunner pauses PerceptionDaemon during LLM thinking in eval_pause_idle mode,
    keeps it running in wallclock_realtime mode, honors explicit overrides, and resumes cleanly
    on inference error or mid-inference flush abort.
    """
    from async_rua.contracts import CameraCalibration, RGBDFrame
    from async_rua.perception_daemon.segmenters import Detection2D

    class _ClockModeHAL(MockRobotHAL):
        def __init__(self, clock_mode: str) -> None:
            super().__init__()
            self._clock_mode = clock_mode
            self._cal = CameraCalibration(
                name="agentview",
                width=32,
                height=24,
                fx=32.0,
                fy=32.0,
                cx=15.5,
                cy=11.5,
                extrinsic_c2w=np.eye(4, dtype=np.float64).tolist(),
            )
            self._rgb = np.full((24, 32, 3), 180, dtype=np.uint8)
            self._depth = np.ones((24, 32), dtype=np.float32)

        @property
        def clock_mode(self) -> str:
            return self._clock_mode

        def get_rgbd_frames(self) -> dict[str, RGBDFrame]:
            return {
                "agentview": RGBDFrame(
                    cam_name="agentview",
                    monotonic_ns=now_ns(),
                    rgb=self._rgb,
                    depth=self._depth,
                    rgb_jpeg=b"\xff\xd8\xff\xe0TEST\xff\xd9",
                    calibration=self._cal,
                )
            }

    class _CountingSegmenter:
        thread_safe = True

        def __init__(self) -> None:
            self._lock = threading.Lock()
            self.calls = 0

        def segment(
            self,
            frame: RGBDFrame,
            expected_labels: Optional[list[str]] = None,
            robot_mask: Optional[np.ndarray] = None,
        ) -> list[Detection2D]:
            with self._lock:
                self.calls += 1
            return []

    async def _run_case(
        *,
        clock_mode: str,
        pause_override: Optional[bool],
        scenario: str = "normal",
    ) -> tuple[Any, list[bool], list[int], bool, int]:
        hal = _ClockModeHAL(clock_mode)
        seg = _CountingSegmenter()
        guard = EpochFlushGuard(hal=hal, initial_epoch=1)
        perc = PerceptionDaemon(hal, rate_hz=30.0, segmenter=seg)
        perc.start()

        # Wait for at least 2 initial ticks before starting episode.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and perc.get_stats()["ticks"] < 2:
            await asyncio.sleep(0.02)
        assert perc.get_stats()["ticks"] >= 2

        paused_during_inference: list[bool] = []
        seg_deltas_during_inference: list[int] = []
        req_count = {"n": 0}
        stream_started = asyncio.Event()

        async def handle_completions(request: web.Request) -> web.StreamResponse:
            await request.json()
            req_count["n"] += 1
            turn_i = req_count["n"]

            paused_during_inference.append(perc.is_paused)
            await asyncio.sleep(0.03)
            with seg._lock:
                calls_before = seg.calls

            if scenario == "error":
                await asyncio.sleep(0.08)
                return web.Response(status=500, text="simulated gateway 500")

            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream; charset=utf-8"},
            )
            await resp.prepare(request)

            if scenario == "flush_abort" and turn_i == 1:
                stream_started.set()
                try:
                    for i in range(60):
                        ev = {"choices": [{"index": 0, "delta": {"content": f"tok{i} "}, "finish_reason": None}]}
                        await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                        await asyncio.sleep(0.015)
                except (ConnectionResetError, asyncio.CancelledError, OSError):
                    with seg._lock:
                        seg_deltas_during_inference.append(seg.calls - calls_before)
                    return resp

            # Simulate LLM thinking window (~0.18s) so background perception either stays silent or ticks.
            await asyncio.sleep(0.18)
            with seg._lock:
                seg_deltas_during_inference.append(seg.calls - calls_before)

            if scenario == "normal" and turn_i == 1:
                tc_args = json.dumps({"code": "print('CELL_OK')"})
                fn_name = "python"
                call_id = "call_py_1"
            else:
                tc_args = json.dumps({"status": "keep_partial", "summary": "done"})
                fn_name = "finish"
                call_id = f"call_fin_{turn_i}"

            ev = {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": call_id,
                                    "type": "function",
                                    "function": {"name": fn_name, "arguments": tc_args},
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 200, "completion_tokens": 12, "cached_tokens": 100},
            }
            await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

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
        runner = FastRUASandboxRunner(
            hal=hal,
            perception=perc,
            flush_guard=guard,
            vllm_client=client,
            config=FastRUASessionConfig(
                max_turns=5,
                timeout_s=15.0,
                pause_perception_during_inference=pause_override,
            ),
        )
        spec = TaskSpec(task_id=f"pause_test_{clock_mode}_{scenario}", instruction="Pick red_cube.", objects=[], goal={})

        async def _trigger_mid_stream_flush() -> None:
            await stream_started.wait()
            await asyncio.sleep(0.06)
            guard.trigger_flush("L1_SOFT_HOLD", "mid_inference_test_flush", hal.get_state())

        flush_task: Optional[asyncio.Task[Any]] = None
        try:
            if scenario == "flush_abort":
                flush_task = asyncio.create_task(_trigger_mid_stream_flush())
            result = await runner.run_episode(spec)
            if flush_task is not None:
                await flush_task
            paused_after = perc.is_paused
            skipped = int(perc.get_stats()["paused_skipped_ticks"])
            return result, paused_during_inference, seg_deltas_during_inference, paused_after, skipped
        finally:
            if flush_task is not None and not flush_task.done():
                flush_task.cancel()
            await client.aclose()
            perc.close()
            await web_runner.cleanup()

    async def _run_all() -> None:
        # 1. eval_pause_idle + default None -> auto-pauses during generate_raw(), zero background calls!
        res_idle, paused_idle, deltas_idle, after_idle, skipped_idle = await _run_case(
            clock_mode="eval_pause_idle",
            pause_override=None,
            scenario="normal",
        )
        assert paused_idle == [True, True], f"Expected paused on all turns, got {paused_idle}"
        assert deltas_idle == [0, 0], f"Expected 0 background segmenter calls while thinking, got {deltas_idle}"
        assert after_idle is False, "PerceptionDaemon remained paused after episode ended!"
        assert skipped_idle >= 2
        assert res_idle.details["perception_paused_during_inference"] is True
        assert isinstance(res_idle.details["sam3_ticks_total"], int)
        assert res_idle.details["sam3_ticks_total"] >= 2

        # 2. wallclock_realtime + default None -> stays running during generate_raw()!
        res_rt, paused_rt, deltas_rt, after_rt, skipped_rt = await _run_case(
            clock_mode="wallclock_realtime",
            pause_override=None,
            scenario="normal",
        )
        assert paused_rt == [False, False], f"Expected unpaused in wallclock_realtime, got {paused_rt}"
        assert all(d >= 1 for d in deltas_rt), f"Expected background ticks during wallclock_realtime thinking, got {deltas_rt}"
        assert after_rt is False
        assert skipped_rt == 0
        assert res_rt.details["perception_paused_during_inference"] is False
        assert res_rt.details["sam3_ticks_total"] >= 3

        # 3. Explicit caller overrides honored strictly in both directions
        res_ov_true, paused_ov_true, deltas_ov_true, after_ov_true, _ = await _run_case(
            clock_mode="wallclock_realtime",
            pause_override=True,
            scenario="normal",
        )
        assert paused_ov_true == [True, True]
        assert deltas_ov_true == [0, 0]
        assert after_ov_true is False
        assert res_ov_true.details["perception_paused_during_inference"] is True

        res_ov_false, paused_ov_false, deltas_ov_false, after_ov_false, _ = await _run_case(
            clock_mode="eval_pause_idle",
            pause_override=False,
            scenario="normal",
        )
        assert paused_ov_false == [False, False]
        assert all(d >= 1 for d in deltas_ov_false)
        assert after_ov_false is False
        assert res_ov_false.details["perception_paused_during_inference"] is False

        # 4. Resumes cleanly on HTTP gateway error
        res_err, paused_err, _, after_err, _ = await _run_case(
            clock_mode="eval_pause_idle",
            pause_override=None,
            scenario="error",
        )
        assert res_err.details["end_reason"] == "gateway_error"
        assert paused_err == [True]
        assert after_err is False, "PerceptionDaemon remained paused after gateway_error!"

        # 5. Resumes cleanly on mid-inference flush abort and subsequent turn
        res_abort, paused_abort, _, after_abort, _ = await _run_case(
            clock_mode="eval_pause_idle",
            pause_override=None,
            scenario="flush_abort",
        )
        assert res_abort.aborted_inferences >= 1
        assert paused_abort == [True, True]
        assert after_abort is False, "PerceptionDaemon remained paused after flush abort!"

    asyncio.run(_run_all())




