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


