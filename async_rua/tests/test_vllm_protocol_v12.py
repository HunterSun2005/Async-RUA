"""Comprehensive tests for Async-RUA v1.2 vLLM protocol, AST compiler, and KV-cache layer."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import stat
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pytest
from aiohttp import web

from async_rua.context_manager.kv_prompt import (
    DEFAULT_PRIMITIVES_DOC,
    ThreeSectionContextManager,
    _longest_common_prefix_len,
    _serialize_messages_for_prefix,
    estimate_image_visual_tokens,
)
from async_rua.contracts.types import (
    ActionCommand,
    CommandResult,
    FlushEvent,
    SceneObject,
    WorldSnapshot,
    now_ns,
)
from async_rua.primitives.library import PRIMITIVE_REGISTRY
from async_rua.scheduler import (
    FAST_RUA_PYTHON_TOOLS,
    NATIVE_ASYNC_TOOLS,
    PreemptableVLLMClient,
    UnsafeCodeError,
    compile_python_cell_to_commands,
    extract_qwen_xml_tool_calls,
)


def _make_obj(
    label: str,
    pos: tuple[float, float, float],
    bbox: tuple[float, float, float] = (0.05, 0.05, 0.05),
) -> SceneObject:
    return SceneObject(
        obj_id=f"track_{label}_1",
        label=label,
        pos_xyz=pos,
        quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        bbox_xyz=bbox,
        conf=0.95,
        age_ms=8,
        status="tracked",
        last_seen_ns=now_ns(),
    )


def _make_real_jpeg(width: int, height: int, *, seed: int = 0, quality: int = 95) -> bytes:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return buf.tobytes()


def _make_snapshot(
    *,
    epoch_id: int = 1,
    rgb_frames: Optional[dict[str, bytes]] = None,
    objects: Optional[list[SceneObject]] = None,
    turn_tag: int = 1,
) -> WorldSnapshot:
    ts = now_ns()
    frames = (
        rgb_frames
        if rgb_frames is not None
        else {
            "agentview": f"\xff\xd8AGENTVIEW_{turn_tag}\xff\xd9".encode("latin1"),
        }
    )
    return WorldSnapshot(
        monotonic_ns=ts,
        epoch_id=epoch_id,
        rgb_frames=frames,
        scene_objects=objects if objects is not None else [_make_obj("red_cube", (0.45, -0.10, 0.025))],
        eef_pose=[0.35, 0.0, 0.30, 0.0, 0.0, 0.0, 1.0],
        gripper_width=0.08,
        wrench_6d=[0.0] * 6,
        in_flight_cmd=None,
        frame_timestamps_ns={k: ts for k in frames},
        max_skew_ms=2.0,
        eef_speed_mps=0.0,
        is_holding_object=False,
    )


def _assert_valid_qwen_role_sequence(messages: list[dict[str, Any]]) -> None:
    """Assert messages satisfy strict OpenAI/Qwen Jinja alternating role constraints."""
    assert len(messages) >= 2
    assert messages[0]["role"] == "system"
    roles = [m["role"] for m in messages]

    # NEVER allow illegal `system -> assistant`!
    assert roles[1] == "user", f"Illegal role right after system: {roles}"

    for i in range(1, len(messages)):
        prev_role = roles[i - 1]
        cur_role = roles[i]
        assert cur_role != "system", f"Unexpected non-initial system role: {roles}"
        if cur_role == "assistant":
            assert prev_role in ("user", "tool"), f"Illegal transition {prev_role} -> assistant"
        elif cur_role == "tool":
            assert prev_role == "assistant", f"tool must follow assistant, got {prev_role} -> tool"
            tcs = messages[i - 1].get("tool_calls") or []
            assert len(tcs) >= 1
            assert messages[i].get("tool_call_id") == tcs[0]["id"]
        elif cur_role == "user":
            assert prev_role in ("system", "assistant", "tool"), f"Illegal transition {prev_role} -> user"
        else:
            raise AssertionError(f"Unknown role: {cur_role}")

    assert roles[-1] == "user"


# ----------------------------------------------------------------------
# 1. KV-Cache-Compliant ThreeSectionContextManager Tests
# ----------------------------------------------------------------------


def test_valid_role_alternation_both_layouts() -> None:
    for layout in ("system_user", "multi_turn_tool"):
        ctx = ThreeSectionContextManager(message_layout=layout, include_images=True)
        ctx.reset("Pick up red_cube and place on blue_zone.", DEFAULT_PRIMITIVES_DOC)

        # Turn 1 (no history yet).
        m1 = ctx.build_messages(_make_snapshot(epoch_id=1, turn_tag=1), trigger_reason="initial")
        _assert_valid_qwen_role_sequence(m1)
        assert [m["role"] for m in m1] == ["system", "user"]

        # Settle two commands and check Turn 2.
        cmd1 = ActionCommand(
            cmd_id="cmd_1",
            epoch_id=1,
            tier="T1_BLENDABLE",
            name="move_to",
            args={"target_xyz": [0.45, -0.10, 0.16]},
            blend_radius_m=0.03,
        )
        ctx.record_command_dispatched(cmd1)
        ctx.record_command_settled(
            CommandResult(cmd_id="cmd_1", epoch_id=1, status="completed", duration_ms=120.0)
        )

        m2 = ctx.build_messages(_make_snapshot(epoch_id=1, turn_tag=2), trigger_reason="lookahead")
        _assert_valid_qwen_role_sequence(m2)
        if layout == "system_user":
            assert [m["role"] for m in m2] == ["system", "user"]
        else:
            assert [m["role"] for m in m2] == ["system", "user", "assistant", "tool", "user"]

        # Trigger a flush and check Turn 3.
        cmd2 = ActionCommand(
            cmd_id="cmd_2",
            epoch_id=1,
            tier="T1_BLENDABLE",
            name="move_to",
            args={"target_xyz": [0.45, -0.10, 0.03]},
        )
        ctx.record_command_dispatched(cmd2)
        ctx.record_flush(
            FlushEvent(
                old_epoch=1,
                new_epoch=2,
                level="L1_SOFT_HOLD",
                reason="target_moved",
                actual_eef_pose=[0.42, -0.08, 0.12, 0.0, 0.0, 0.0, 1.0],
                contact_wrench_6d=None,
                aborted_cmd_ids=["cmd_2"],
                monotonic_ns=now_ns(),
            )
        )
        m3 = ctx.build_messages(_make_snapshot(epoch_id=2, turn_tag=3), trigger_reason="interrupt_flush")
        _assert_valid_qwen_role_sequence(m3)

    with pytest.raises(ValueError, match="message_layout"):
        ThreeSectionContextManager(message_layout="invalid_layout")  # type: ignore[arg-type]


def test_append_only_flush_preserves_section1_and_prior_section2_prefix() -> None:
    for layout in ("system_user", "multi_turn_tool"):
        ctx = ThreeSectionContextManager(
            message_layout=layout,
            include_images=False,
            max_rcr_lines=64,
        )
        ctx.reset("Pick up red_cube and place on blue_zone.", DEFAULT_PRIMITIVES_DOC)

        # Settle cmd_1 and cmd_2 into Section 2.
        for idx in (1, 2):
            c = ActionCommand(
                cmd_id=f"cmd_{idx}",
                epoch_id=1,
                tier="T1_BLENDABLE",
                name="move_to",
                args={"target_xyz": [0.45, -0.10, 0.20 - 0.04 * idx]},
            )
            ctx.record_command_dispatched(c)
            ctx.record_command_settled(
                CommandResult(cmd_id=c.cmd_id, epoch_id=1, status="completed", duration_ms=100.0)
            )

        lines_before = ctx.get_rcr_lines()
        assert len(lines_before) == 2
        msgs_before = ctx.build_messages(_make_snapshot(epoch_id=1, turn_tag=1))
        bytes_before = _serialize_messages_for_prefix(msgs_before)

        # Dispatch pending cmd_3, then fire a flush referencing BOTH cmd_3 AND already-settled cmd_1!
        cmd3 = ActionCommand(
            cmd_id="cmd_3",
            epoch_id=1,
            tier="T2_BARRIER",
            name="grasp",
            args={"width_m": 0.0},
        )
        ctx.record_command_dispatched(cmd3)
        assert ctx.has_pending_ghosts() is True

        ctx.record_flush(
            FlushEvent(
                old_epoch=1,
                new_epoch=2,
                level="L2_COMPLIANT_ABORT",
                reason="force_spike_11n",
                actual_eef_pose=[0.44, -0.10, 0.08, 0.0, 0.0, 0.0, 1.0],
                contact_wrench_6d=[0.0, 0.0, 11.5, 0.0, 0.0, 0.0],
                aborted_cmd_ids=["cmd_3", "cmd_1"],
                monotonic_ns=now_ns(),
            )
        )
        assert ctx.has_pending_ghosts() is False

        # Prior Section 2 lines MUST remain 100% untouched (strictly append-only)!
        lines_after = ctx.get_rcr_lines()
        assert lines_after[:2] == lines_before
        assert len(lines_after) == 4
        assert lines_after[2].startswith("ABORTED_BY_FLUSH(cmd_id=cmd_3, name=grasp")
        assert lines_after[3].startswith("ABORTED_BY_FLUSH(cmd_id=cmd_1, name=move_to")

        msgs_after = ctx.build_messages(_make_snapshot(epoch_id=2, turn_tag=2), trigger_reason="interrupt_flush")
        bytes_after = _serialize_messages_for_prefix(msgs_after)

        # Compute exact byte offset of the end of prior Section 2 in `bytes_before`.
        marker = lines_before[-1].encode("utf-8")
        end_of_prior_sec2 = bytes_before.index(marker) + len(marker)
        lcp = _longest_common_prefix_len(bytes_before, bytes_after)
        assert lcp >= end_of_prior_sec2, (
            f"Layout {layout}: flush invalidated prior Section 2 prefix! "
            f"lcp={lcp} < end_of_prior_sec2={end_of_prior_sec2}"
        )

    # Verify max_rcr_lines NEVER deletes from the front (preserving KV prefix).
    ctx_cap = ThreeSectionContextManager(include_images=False, max_rcr_lines=3, max_image_turns=1)
    ctx_cap.reset("Test append-only cap", DEFAULT_PRIMITIVES_DOC)
    for i in range(1, 7):
        ctx_cap.build_messages(_make_snapshot(epoch_id=1, turn_tag=i))
    rcr_cap = ctx_cap.get_rcr_lines()
    assert len(rcr_cap) == 3
    assert "turn=1" in rcr_cap[0]
    assert "turn=2" in rcr_cap[1]
    assert "turn=3" in rcr_cap[2]


def test_image_budget_downscaling_and_mock_jpeg_passthrough() -> None:
    highres_jpeg = _make_real_jpeg(1280, 960, seed=42, quality=95)
    assert len(highres_jpeg) > 100_000
    mock_jpeg = b"\xff\xd8MOCK_NON_DECODABLE_JPEG\xff\xd9"

    ctx = ThreeSectionContextManager(
        include_images=True,
        max_image_dim=320,
        max_image_bytes=25_000,
        jpeg_quality=85,
    )
    ctx.reset("Inspect downscaled camera frames.", DEFAULT_PRIMITIVES_DOC)
    snap = _make_snapshot(
        epoch_id=1,
        rgb_frames={"agentview": highres_jpeg, "mock_cam": mock_jpeg},
    )
    msgs = ctx.build_messages(snap, trigger_reason="initial")
    assert [m["role"] for m in msgs] == ["system", "user"]

    img_blocks = [b for b in msgs[1]["content"] if b.get("type") == "image_url"]
    assert len(img_blocks) == 2

    # Keys are sorted alphabetically: `agentview` then `mock_cam`.
    agentview_bytes = base64.b64decode(img_blocks[0]["image_url"]["url"].split(",", 1)[1])
    mock_out_bytes = base64.b64decode(img_blocks[1]["image_url"]["url"].split(",", 1)[1])

    assert len(agentview_bytes) <= 25_000
    decoded = cv2.imdecode(np.frombuffer(agentview_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    h, w = decoded.shape[:2]
    assert max(h, w) <= 320
    assert abs((w / h) - (1280 / 960)) < 0.05

    # Invalid/mock JPEG bytes are skipped gracefully without corruption or crash.
    assert mock_out_bytes == mock_jpeg


def test_qwen_vl_visual_token_estimation_and_real_vllm_usage_tracking() -> None:
    # Exact Qwen3.5/3.8-VL patch-merged visual token counts: ceil(W/28) * ceil(H/28).
    assert estimate_image_visual_tokens(_make_real_jpeg(320, 240, seed=1)) == 12 * 9  # 108
    assert estimate_image_visual_tokens(_make_real_jpeg(160, 120, seed=2)) == 6 * 5   # 30
    assert estimate_image_visual_tokens(_make_real_jpeg(512, 512, seed=3)) == 19 * 19 # 361
    assert estimate_image_visual_tokens(_make_real_jpeg(640, 480, seed=4)) == 23 * 18 # 414

    # Data URI form produces identical count; mock/invalid bytes fall back to 128.
    jpg_512 = _make_real_jpeg(512, 512, seed=5)
    uri_512 = "data:image/jpeg;base64," + base64.b64encode(jpg_512).decode("ascii")
    assert estimate_image_visual_tokens(uri_512) == 361
    assert estimate_image_visual_tokens(b"\xff\xd8NOT_A_REAL_JPEG\xff\xd9") == 128

    # Real vLLM usage tracking overrides heuristic estimate cleanly once recorded.
    ctx = ThreeSectionContextManager(include_images=False)
    ctx.reset("Pick red_cube.", DEFAULT_PRIMITIVES_DOC)
    assert ctx.get_real_prefix_cache_hit_rate() is None
    assert ctx.get_last_real_prefix_cache_hit_rate() is None

    ctx.record_vllm_usage(prompt_tokens=1000, cached_tokens=750)
    assert ctx.get_real_prefix_cache_hit_rate() == pytest.approx(0.75)
    assert ctx.get_last_real_prefix_cache_hit_rate() == pytest.approx(0.75)
    assert ctx.get_mean_prefix_cache_hit_rate() == pytest.approx(0.75)

    ctx.record_vllm_usage(prompt_tokens=1000, cached_tokens=850)
    assert ctx.get_real_prefix_cache_hit_rate() == pytest.approx(0.80)
    assert ctx.get_last_real_prefix_cache_hit_rate() == pytest.approx(0.85)
    assert ctx.get_mean_prefix_cache_hit_rate() == pytest.approx(0.80)

    # Reset clears real usage cleanly.
    ctx.reset("New task.", DEFAULT_PRIMITIVES_DOC)
    assert ctx.get_real_prefix_cache_hit_rate() is None


# ----------------------------------------------------------------------
# 2. Mode A Fast-RUA Pure-AST Python Compiler & OpenAI Tool Schemas
# ----------------------------------------------------------------------


def test_python_compiler_realistic_multistep_cell_and_tool_schemas() -> None:
    # Verify OpenAI tool schemas.
    assert [t["function"]["name"] for t in FAST_RUA_PYTHON_TOOLS] == ["python", "finish"]
    native_names = {t["function"]["name"] for t in NATIVE_ASYNC_TOOLS}
    assert native_names == set(PRIMITIVE_REGISTRY.keys())
    for tool in NATIVE_ASYNC_TOOLS:
        assert tool["type"] == "function"
        assert tool["function"]["parameters"]["type"] == "object"

    scene_objs = [
        _make_obj("red_cube", (0.44, -0.12, 0.025), bbox=(0.05, 0.05, 0.05)),
        _make_obj("blue_zone", (0.48, 0.14, 0.005), bbox=(0.12, 0.12, 0.01)),
    ]
    code = """
import math
import numpy as np
import time

robot.look('all', tile=True)
cube = robot.measure('red_cube')
x, y, z = cube.center
hover = [x, y, cube.top + 0.08]
print("Hovering at", hover)

robot.goto([0.44, -0.12, 0.13], dry_run=True)  # dry-run must NOT emit a command
robot.approach('red_cube', z_offset_m=0.08)
robot.goto([x, y, z + 0.005], speed=0.12, yaw=90)
robot.gripper(0.01)
robot.lift(0.14)
robot.place('blue_zone', release=True)
robot.gripper(0.08)
robot.wait(0.25)
time.sleep(0.15)
finish('keep_partial', 'Placed red_cube on blue_zone')
"""
    cmds = compile_python_cell_to_commands(
        code,
        epoch_id=7,
        scene_objects=scene_objs,
        default_blend_radius_m=0.03,
    )

    assert [c.name for c in cmds] == [
        "approach_object",
        "move_to",
        "grasp",
        "lift",
        "place_on",
        "release",
        "wait",
        "wait",
        "done",
    ]
    assert all(c.epoch_id == 7 for c in cmds)

    # approach_object
    assert cmds[0].tier == "T1_BLENDABLE"
    assert cmds[0].blend_radius_m == pytest.approx(0.03)
    assert cmds[0].args["target_xyz"] == pytest.approx([0.44, -0.12, 0.025])
    assert cmds[0].args["z_offset_m"] == pytest.approx(0.08)
    assert cmds[0].args["object_label"] == "red_cube"

    # move_to with arithmetic & degree -> rad yaw conversion
    assert cmds[1].tier == "T1_BLENDABLE"
    assert cmds[1].args["target_xyz"] == pytest.approx([0.44, -0.12, 0.030])
    assert cmds[1].args["speed_mps"] == pytest.approx(0.12)
    assert cmds[1].args["yaw_rad"] == pytest.approx(np.pi / 2.0, abs=1e-4)

    # grasp (opening < 0.04)
    assert cmds[2].tier == "T2_BARRIER"
    assert cmds[2].blend_radius_m == 0.0
    assert cmds[2].args["width_m"] == pytest.approx(0.01)

    # lift
    assert cmds[3].tier == "T1_BLENDABLE"
    assert cmds[3].args["delta_z"] == pytest.approx(0.14)

    # place_on resolved from scene_objects
    assert cmds[4].tier == "T2_BARRIER"
    assert cmds[4].args["target_xyz"] == pytest.approx([0.48, 0.14, 0.005])
    assert cmds[4].args["release"] is True

    # release (opening >= 0.04)
    assert cmds[5].tier == "T2_BARRIER"
    assert cmds[5].args["width_m"] == pytest.approx(0.08)

    # wait & sleep
    assert cmds[6].tier == "T0_READONLY"
    assert cmds[6].args["duration_s"] == pytest.approx(0.25)
    assert cmds[7].tier == "T0_READONLY"
    assert cmds[7].args["duration_s"] == pytest.approx(0.15)

    # finish -> done
    assert cmds[8].tier == "T0_READONLY"
    assert cmds[8].args["status"] == "keep_partial"
    assert cmds[8].args["summary"] == "Placed red_cube on blue_zone"

    # Verify close()/open()/grip()/move_to()/gripper('close'|'open'|1.0) aliases too.
    alias_cmds = compile_python_cell_to_commands(
        """
p = np.array([0.40, 0.0, 0.10]) + np.array([0.05, 0.02, 0.04])
robot.move_to(p)
robot.close()
robot.open()
robot.grip(0.02)
robot.grip(1.0)
robot.gripper('close')
robot.gripper('open')
""",
        epoch_id=3,
    )
    assert [c.name for c in alias_cmds] == [
        "move_to",
        "grasp",
        "release",
        "grasp",
        "release",
        "grasp",
        "release",
    ]
    assert alias_cmds[0].args["target_xyz"] == pytest.approx([0.45, 0.02, 0.14])
    assert alias_cmds[4].args["width_m"] == pytest.approx(0.08)

    # Verify nested print(robot.goto(...)), subscript AugAssign, relative by=(0,0,dz), and indented if blocks.
    nested_cmds = compile_python_cell_to_commands(
        """
robot.goto(by=(0.0, 0.0, 0.12))
pos = [0.45, -0.10, 0.03]
pos[2] += 0.10
if pos[2] > 0.10 and pos[0] < 0.60:
    print(robot.goto(pos))
    print(robot.gripper('close'))
""",
        epoch_id=4,
    )
    assert [c.name for c in nested_cmds] == ["lift", "move_to", "grasp"]
    assert nested_cmds[0].args["delta_z"] == pytest.approx(0.12)
    assert nested_cmds[1].args["target_xyz"] == pytest.approx([0.45, -0.10, 0.13])


def test_sim_llm_client_reads_flush_rcr_across_both_layouts() -> None:
    from async_rua.scheduler import SimulatedPreemptableLLMClient

    async def _run() -> None:
        for layout in ("system_user", "multi_turn_tool"):
            sim = SimulatedPreemptableLLMClient(
                prefill_hit_ms=1.0,
                prefill_miss_ms=1.0,
                decode_ms=1.0,
                jitter_ms=0.0,
                chunk_interval_ms=1.0,
            )
            ctx = ThreeSectionContextManager(message_layout=layout, include_images=True)
            ctx.reset("Pick up red_cube and place on blue_zone.", DEFAULT_PRIMITIVES_DOC)
            ctx.record_flush(
                FlushEvent(
                    old_epoch=1,
                    new_epoch=2,
                    level="L2_COMPLIANT_ABORT",
                    reason="force_spike_12n",
                    actual_eef_pose=[0.44, 0.04, 0.08, 0.0, 0.0, 0.0, 1.0],
                    contact_wrench_6d=[0.0, 0.0, 12.0, 0.0, 0.0, 0.0],
                    aborted_cmd_ids=["cmd_descend"],
                    monotonic_ns=now_ns(),
                )
            )
            snap = _make_snapshot(
                epoch_id=2,
                objects=[
                    _make_obj("red_cube", (0.45, 0.05, 0.03)),
                    _make_obj("blue_zone", (0.45, -0.15, 0.005)),
                ],
            )
            snap.eef_pose = [0.44, 0.04, 0.08, 0.0, 0.0, 0.0, 1.0]
            msgs = ctx.build_messages(snap, trigger_reason="interrupt_flush")
            _assert_valid_qwen_role_sequence(msgs)
            resp = await sim.generate(msgs, epoch_id=2, request_id=f"r_{layout}", snapshot=snap)
            assert resp.commands[0].name == "move_to"
            assert resp.commands[0].args["target_xyz"][2] >= 0.22

    asyncio.run(_run())


def test_python_compiler_syntax_errors_and_security_rejection(tmp_path: Path) -> None:
    # Malformed syntax must return empty list cleanly without raising.
    assert compile_python_cell_to_commands("def broken(:\n  robot.goto([0.4, 0, 0.2])", epoch_id=1) == []
    assert compile_python_cell_to_commands("", epoch_id=1) == []

    pwn_file = tmp_path / "should_never_exist"
    malicious_cells = [
        f"__import__('os').system('touch {pwn_file}')\nrobot.goto([0.45, 0.0, 0.20])",
        f"import os\nos.system('touch {pwn_file}')\nrobot.goto([0.45, 0.0, 0.20])",
        f"import subprocess\nsubprocess.run(['touch', '{pwn_file}'])\nrobot.goto([0.45, 0.0, 0.20])",
        "eval('1 + 1')\nrobot.goto([0.45, 0.0, 0.20])",
        "exec('x = 1')\nrobot.goto([0.45, 0.0, 0.20])",
        "open('/etc/passwd').read()\nrobot.goto([0.45, 0.0, 0.20])",
        "().__class__.__bases__[0].__subclasses__()\nrobot.goto([0.45, 0.0, 0.20])",
        "os.system('echo hacked')",
        "getattr(robot, '__class__')",
    ]
    for bad_code in malicious_cells:
        # Default mode: safely rejects entire cell (zero commands emitted, zero execution).
        assert compile_python_cell_to_commands(bad_code, epoch_id=1) == []
        # Strict mode: explicitly raises UnsafeCodeError.
        with pytest.raises(UnsafeCodeError):
            compile_python_cell_to_commands(bad_code, epoch_id=1, raise_on_unsafe=True)

    assert not pwn_file.exists()

    # Regression #1: `range(10**9)` must slice lazily in O(1) time/memory (no OOM/DoS).
    t0 = time.monotonic()
    dos_cmds = compile_python_cell_to_commands(
        "for i in range(10**9):\n    pass\nrobot.goto([0.45, 0.0, 0.20])",
        epoch_id=1,
    )
    assert (time.monotonic() - t0) < 0.5
    assert len(dos_cmds) == 1
    assert dos_cmds[0].name == "move_to"

    # Regression #2: `yaw=270` degrees wraps cleanly into `[-pi, pi]` (`-pi/2`) passing `validate_primitive_args`.
    from async_rua.primitives.library import validate_primitive_args

    yaw_cmds = compile_python_cell_to_commands(
        "robot.goto([0.45, 0.0, 0.20], yaw=270)\nrobot.goto([0.45, 0.0, 0.20], yaw=-270)",
        epoch_id=2,
    )
    assert len(yaw_cmds) == 2
    assert yaw_cmds[0].args["yaw_rad"] == pytest.approx(-np.pi / 2.0, abs=1e-4)
    assert yaw_cmds[1].args["yaw_rad"] == pytest.approx(np.pi / 2.0, abs=1e-4)
    for c in yaw_cmds:
        ok, reason = validate_primitive_args(c.name, c.args)
        assert ok, reason

    # Regression #3: Empty/read-only/unsafe `python(code)` tool calls NEVER leak bogus `name="python"`
    # commands even when `protocol_mode != "fast_rua_python"` (both tool_calls and JSON `<tool_call>`).
    from async_rua.scheduler import parse_action_commands

    for mode in ("native_json", "native_tools", "fast_rua_python"):
        for raw_tc_args in ('{"code": "robot.look(\'all\')"}', '{"code": "os.system(\'id\')"}'):
            leaked = parse_action_commands(
                "",
                [{"id": "c1", "type": "function", "function": {"name": "python", "arguments": raw_tc_args}}],
                epoch_id=1,
                protocol_mode=mode,  # type: ignore[arg-type]
            )
            assert leaked == [], f"Unexpected leaked command in mode={mode}: {leaked}"
        leaked_xml = parse_action_commands(
            '<tool_call>{"name": "python", "arguments": {"code": "os.system(\'id\')"}}</tool_call>',
            None,
            epoch_id=1,
            protocol_mode=mode,  # type: ignore[arg-type]
        )
        assert leaked_xml == [], f"Unexpected leaked JSON <tool_call> command in mode={mode}: {leaked_xml}"


# ----------------------------------------------------------------------
# 3. Dual-Mode PreemptableVLLMClient against Real Local aiohttp SSE Server
# ----------------------------------------------------------------------


def test_vllm_client_mode_a_fast_rua_python_openai_and_qwen38_xml() -> None:
    async def _run() -> None:
        captured_bodies: list[dict[str, Any]] = []
        mode_state = {"case": "openai_python"}

        async def handle_completions(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            captured_bodies.append(body)

            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream; charset=utf-8"},
            )
            await resp.prepare(request)
            case = mode_state["case"]

            if case == "openai_python":
                py_code = (
                    "x, y, z = 0.45, -0.10, 0.03\n"
                    "robot.goto([x, y, z + 0.12])\n"
                    "robot.gripper('close')\n"
                    "robot.lift(0.15)\n"
                )
                arg_json = json.dumps({"code": py_code})
                mid = len(arg_json) // 2
                events = [
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_py_1",
                                            "type": "function",
                                            "function": {"name": "python", "arguments": arg_json[:mid]},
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
                                            "function": {"arguments": arg_json[mid:]},
                                        }
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    },
                    # Final usage-only SSE chunk (matches vLLM `stream_options={"include_usage": True}`).
                    {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 1200,
                            "completion_tokens": 64,
                            "prompt_tokens_details": {"cached_tokens": 960},
                        },
                    },
                ]
                for ev in events:
                    await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    await asyncio.sleep(0.005)
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                return resp

            if case == "qwen38_xml_python":
                xml_reply = (
                    "<tool_call>\n"
                    "<function=python>\n"
                    "<parameter=code>\n"
                    "target = [0.46, 0.12, 0.04]\n"
                    "robot.goto(target)\n"
                    "robot.gripper('open')\n"
                    "finish('keep_partial', 'Done via Qwen3.8 XML')\n"
                    "</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                )
                for chunk_str in (xml_reply[:40], xml_reply[40:100], xml_reply[100:]):
                    ev = {
                        "choices": [{"index": 0, "delta": {"content": chunk_str}, "finish_reason": None}]
                    }
                    await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    await asyncio.sleep(0.005)
                final_ev = {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 1400,
                        "completion_tokens": 52,
                        "prompt_tokens_details": {"cached_tokens": 1190},
                    },
                }
                await resp.write(f"data: {json.dumps(final_ev)}\n\n".encode("utf-8"))
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                return resp

            # case == "qwen38_xml_finish"
            xml_finish = (
                "<tool_call>\n"
                "<function=finish>\n"
                "<parameter=status>keep_partial</parameter>\n"
                "<parameter=summary>Task achieved cleanly</parameter>\n"
                "</function>\n"
                "</tool_call>"
            )
            ev = {
                "choices": [{"index": 0, "delta": {"content": xml_finish}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 800,
                    "completion_tokens": 20,
                    "prompt_tokens_details": {"cached_tokens": 640},
                },
            }
            await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_completions)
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
        assert client.send_abort_endpoint is False

        ctx = ThreeSectionContextManager(include_images=False)
        ctx.reset("Pick red_cube and place on blue_zone.", DEFAULT_PRIMITIVES_DOC)
        snap = _make_snapshot(epoch_id=2)
        msgs = ctx.build_messages(snap, trigger_reason="initial")

        try:
            # 1. OpenAI SSE `delta.tool_calls` -> `python(code)`.
            mode_state["case"] = "openai_python"
            r1 = await client.generate(msgs, epoch_id=2, request_id="req_py_1", snapshot=snap)
            assert not r1.aborted
            assert [c.name for c in r1.commands] == ["move_to", "grasp", "lift"]
            assert r1.commands[0].args["target_xyz"] == pytest.approx([0.45, -0.10, 0.15])
            assert r1.commands[1].tier == "T2_BARRIER"
            assert r1.commands[2].args["delta_z"] == pytest.approx(0.15)
            assert r1.prompt_tokens == 1200
            assert r1.cached_tokens == 960
            assert r1.completion_tokens == 64

            # Verify HTTP request sent FAST_RUA_PYTHON_TOOLS and max_tokens=4096.
            assert captured_bodies[0]["tools"] == FAST_RUA_PYTHON_TOOLS
            assert captured_bodies[0]["tool_choice"] == "auto"
            assert captured_bodies[0]["max_tokens"] == 4096

            ctx.record_vllm_usage(r1.prompt_tokens, r1.cached_tokens)
            assert ctx.get_real_prefix_cache_hit_rate() == pytest.approx(0.80)

            # 2. Qwen3.8 XML `<tool_call><function=python><parameter=code>...` in SSE content!
            mode_state["case"] = "qwen38_xml_python"
            r2 = await client.generate(msgs, epoch_id=2, request_id="req_xml_2", snapshot=snap)
            assert not r2.aborted
            assert [c.name for c in r2.commands] == ["move_to", "release", "done"]
            assert r2.commands[0].args["target_xyz"] == pytest.approx([0.46, 0.12, 0.04])
            assert r2.commands[2].args["summary"] == "Done via Qwen3.8 XML"
            assert r2.prompt_tokens == 1400
            assert r2.cached_tokens == 1190

            # 3. Qwen3.8 XML `<function=finish>` tool call!
            mode_state["case"] = "qwen38_xml_finish"
            r3 = await client.generate(msgs, epoch_id=2, request_id="req_xml_3", snapshot=snap)
            assert not r3.aborted
            assert len(r3.commands) == 1
            assert r3.commands[0].name == "done"
            assert r3.commands[0].tier == "T0_READONLY"
            assert r3.commands[0].args == {
                "status": "keep_partial",
                "summary": "Task achieved cleanly",
            }
        finally:
            await client.aclose()
            await runner.cleanup()

    asyncio.run(_run())


def test_vllm_client_mode_b_native_tools_and_qwen_xml_tool_calls() -> None:
    # Direct unit test of `extract_qwen_xml_tool_calls` for both XML and JSON forms.
    xml_calls = extract_qwen_xml_tool_calls(
        '<tool_call><function=approach_object>'
        '<parameter=target_xyz>[0.45, -0.10, 0.03]</parameter>'
        '<parameter=z_offset_m>0.08</parameter>'
        '</function></tool_call>'
    )
    assert len(xml_calls) == 1
    assert xml_calls[0]["function"]["name"] == "approach_object"
    assert json.loads(xml_calls[0]["function"]["arguments"]) == {
        "target_xyz": [0.45, -0.10, 0.03],
        "z_offset_m": 0.08,
    }

    json_calls = extract_qwen_xml_tool_calls(
        '<tool_call>{"name": "place_on", "arguments": {"target_xyz": [0.46, 0.13, 0.04], "release": true}}</tool_call>'
    )
    assert len(json_calls) == 1
    assert json_calls[0]["function"]["name"] == "place_on"
    assert json.loads(json_calls[0]["function"]["arguments"]) == {
        "target_xyz": [0.46, 0.13, 0.04],
        "release": True,
    }

    async def _run() -> None:
        captured_bodies: list[dict[str, Any]] = []
        mode_state = {"case": "xml"}

        async def handle_completions(request: web.Request) -> web.StreamResponse:
            captured_bodies.append(await request.json())
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream; charset=utf-8"},
            )
            await resp.prepare(request)

            if mode_state["case"] == "xml":
                content = (
                    "<tool_call>\n"
                    "<function=approach_object>\n"
                    "<parameter=target_xyz>[0.44, -0.13, 0.024]</parameter>\n"
                    "<parameter=z_offset_m>0.08</parameter>\n"
                    "<parameter=object_label>red_cube</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                )
                ev = {
                    "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 900,
                        "completion_tokens": 30,
                        "prompt_tokens_details": {"cached_tokens": 720},
                    },
                }
                await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            else:
                ev = {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_native_1",
                                        "type": "function",
                                        "function": {
                                            "name": "place_on",
                                            "arguments": json.dumps(
                                                {"target_xyz": [0.46, 0.13, 0.04], "release": True}
                                            ),
                                        },
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 950,
                        "completion_tokens": 22,
                        "prompt_tokens_details": {"cached_tokens": 800},
                    },
                }
                await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_completions)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        client = PreemptableVLLMClient(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="fast-rua-qwen27b",
            protocol_mode="native_tools",
        )
        msgs = [
            {"role": "system", "content": "Static prefix"},
            {"role": "user", "content": "[RCR_HISTORY]\n\n[DYNAMIC_STATE] epoch_id=1"},
        ]

        try:
            # 1. Qwen3.8 XML native primitive call.
            mode_state["case"] = "xml"
            r1 = await client.generate(msgs, epoch_id=1, request_id="native_xml_1")
            assert not r1.aborted
            assert len(r1.commands) == 1
            assert r1.commands[0].name == "approach_object"
            assert r1.commands[0].tier == "T1_BLENDABLE"
            assert r1.commands[0].args["target_xyz"] == [0.44, -0.13, 0.024]
            assert r1.commands[0].args["z_offset_m"] == pytest.approx(0.08)
            assert r1.commands[0].args["object_label"] == "red_cube"
            assert r1.cached_tokens == 720

            # Verify NATIVE_ASYNC_TOOLS was ACTUALLY sent in the HTTP request body!
            sent_tools = captured_bodies[0].get("tools")
            assert isinstance(sent_tools, list)
            assert {t["function"]["name"] for t in sent_tools} == set(PRIMITIVE_REGISTRY.keys())
            assert captured_bodies[0]["tool_choice"] == "auto"

            # 2. OpenAI SSE `delta.tool_calls` native primitive call.
            mode_state["case"] = "openai"
            r2 = await client.generate(msgs, epoch_id=2, request_id="native_tc_2")
            assert not r2.aborted
            assert len(r2.commands) == 1
            assert r2.commands[0].name == "place_on"
            assert r2.commands[0].tier == "T2_BARRIER"
            assert r2.commands[0].args["target_xyz"] == [0.46, 0.13, 0.04]
            assert r2.commands[0].args["release"] is True
            assert r2.cached_tokens == 800
        finally:
            await client.aclose()
            await runner.cleanup()

    asyncio.run(_run())


def test_vllm_client_mid_prefill_and_mid_decode_tcp_abort_no_abort_endpoint() -> None:
    async def _run() -> None:
        abort_hits: list[tuple[str, dict[str, Any]]] = []
        server_saw_decode_disconnect = asyncio.Event()
        server_in_prefill = asyncio.Event()
        mode_state = {"case": "mid_prefill"}

        async def handle_completions(request: web.Request) -> web.StreamResponse:
            await request.json()
            case = mode_state["case"]

            if case == "mid_prefill":
                # Simulate slow prefill BEFORE response headers are flushed!
                server_in_prefill.set()
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    raise
                return web.json_response({"choices": []})

            # case == "mid_decode": stream SSE tokens slowly until TCP closes.
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream; charset=utf-8"},
            )
            await resp.prepare(request)
            try:
                for i in range(200):
                    ev = {
                        "choices": [{"index": 0, "delta": {"content": f"tok{i} "}, "finish_reason": None}]
                    }
                    await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    await asyncio.sleep(0.015)
            except (ConnectionResetError, asyncio.CancelledError, OSError):
                server_saw_decode_disconnect.set()
            return resp

        async def handle_abort_any(request: web.Request) -> web.Response:
            abort_hits.append((request.path, await request.json()))
            return web.json_response({"ok": True})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_completions)
        app.router.add_post("/v1/abort", handle_abort_any)
        app.router.add_post("/v1/abort_request", handle_abort_any)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        # Default client: `send_abort_endpoint=False` (zero dependency on `/v1/abort`).
        client = PreemptableVLLMClient(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="fast-rua-qwen27b",
            default_latency_ms=350.0,
        )
        assert client.send_abort_endpoint is False
        msgs = [
            {"role": "system", "content": "Static system prompt"},
            {"role": "user", "content": "[RCR_HISTORY]\n\n[DYNAMIC_STATE] epoch_id=1"},
        ]

        try:
            ema_initial = client.get_ema_latency_ms()

            # 1. Real mid-prefill TCP stream abort!
            mode_state["case"] = "mid_prefill"
            t_prefill = asyncio.create_task(
                client.generate(msgs, epoch_id=1, request_id="req_mid_prefill")
            )
            await asyncio.wait_for(server_in_prefill.wait(), timeout=2.0)
            t0 = time.monotonic()
            ok1 = await client.abort_request("req_mid_prefill", reason="flush_mid_prefill")
            r1 = await t_prefill
            elapsed_prefill_abort_ms = (time.monotonic() - t0) * 1000.0

            assert ok1 is True
            assert r1.aborted is True
            assert r1.abort_reason == "flush_mid_prefill"
            assert r1.commands == []
            assert elapsed_prefill_abort_ms < 100.0
            assert 0.0 <= client.abort_latency_ms < 100.0
            assert len(client.get_abort_latencies_ms()) == 1
            assert client.get_ema_latency_ms() == ema_initial
            assert len(abort_hits) == 0  # MUST NOT hit /v1/abort by default!

            # 2. Real mid-decode TCP stream abort!
            mode_state["case"] = "mid_decode"
            t_decode = asyncio.create_task(
                client.generate(msgs, epoch_id=2, request_id="req_mid_decode")
            )
            await asyncio.sleep(0.05)
            t1 = time.monotonic()
            ok2 = await client.abort_request("req_mid_decode", reason="flush_mid_decode")
            r2 = await t_decode
            elapsed_decode_abort_ms = (time.monotonic() - t1) * 1000.0

            assert ok2 is True
            assert r2.aborted is True
            assert r2.abort_reason == "flush_mid_decode"
            assert r2.commands == []
            assert elapsed_decode_abort_ms < 100.0
            assert 0.0 <= client.abort_latency_ms < 100.0
            assert len(client.get_abort_latencies_ms()) == 2
            assert client.get_mean_abort_latency_ms() < 100.0
            assert client.get_ema_latency_ms() == ema_initial

            await asyncio.sleep(0.06)
            assert server_saw_decode_disconnect.is_set()
            assert len(abort_hits) == 0

            # 3. Optional custom SGLang `abort_endpoint_path="/abort_request"` when enabled.
            sglang_client = PreemptableVLLMClient(
                base_url=f"http://127.0.0.1:{port}/v1",
                model="fast-rua-qwen27b",
                send_abort_endpoint=True,
                abort_endpoint_path="/abort_request",
            )
            try:
                t_sg = asyncio.create_task(
                    sglang_client.generate(msgs, epoch_id=3, request_id="req_sglang_1")
                )
                await asyncio.sleep(0.04)
                await sglang_client.abort_request("req_sglang_1", reason="sglang_abort")
                r_sg = await t_sg
                assert r_sg.aborted is True
                await asyncio.sleep(0.06)
                assert any(
                    path == "/v1/abort_request" and payload.get("request_id") == "req_sglang_1"
                    for path, payload in abort_hits
                )
            finally:
                await sglang_client.aclose()
        finally:
            await client.aclose()
            await runner.cleanup()

    asyncio.run(_run())


# ----------------------------------------------------------------------
# 4. serve_vllm_async.sh Flag Alignment, Non-Duplication, & Single-GPU Default
# ----------------------------------------------------------------------


def test_serve_vllm_async_sh_flags_and_single_gpu_defaults(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "async_rua" / "serve_vllm_async.sh"
    assert script_path.exists()

    # Create a fake checkpoint dir (with an index file containing an mtp key for SPEC_METHOD=mtp)
    # and a fake draft model dir for SPEC_METHOD=dflash.
    model_dir = tmp_path / "fake_model"
    model_dir.mkdir()
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.head.weight": "model-00001.safetensors"}}),
        encoding="utf-8",
    )
    draft_dir = tmp_path / "fake_draft"
    draft_dir.mkdir()

    # Stub PYTHON_BIN: handles both `serve_vllm.sh`'s inline MTP preflight (`python - <dir>`)
    # and prints the final `vllm serve` argv + CUDA_VISIBLE_DEVICES as JSON.
    stub_py = tmp_path / "fake_python.sh"
    stub_py.write_text(
        """#!/usr/bin/env bash
if [[ "${1:-}" == "-" ]]; then
  exit 0
fi
/data0/sht/Fast-RUA/.venv/bin/python -c '
import json, os, sys
print(json.dumps({
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "argv": sys.argv[1:],
}))
' "$@"
""",
        encoding="utf-8",
    )
    stub_py.chmod(stub_py.stat().st_mode | stat.S_IEXEC)

    def _run_launch(extra_env: dict[str, str]) -> tuple[str, list[str]]:
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "MODEL_PATH": str(model_dir),
            "PYTHON_BIN": str(stub_py),
        }
        env.update(extra_env)
        proc = subprocess.run(
            ["bash", str(script_path)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout.strip())
        return str(data["cuda_visible_devices"]), list(data["argv"])

    def _flag_value(argv: list[str], flag: str) -> str:
        idx = argv.index(flag)
        return argv[idx + 1]

    # 1. Default: SPEC_METHOD=none, FP8_QUANT=0, single-GPU CUDA_VISIBLE_DEVICES=0.
    devs, argv = _run_launch({})
    assert devs == "0"
    assert _flag_value(argv, "--tensor-parallel-size") == "1"
    assert argv.count("--mamba-cache-mode") == 1
    assert _flag_value(argv, "--mamba-cache-mode") == "align"
    assert argv.count("--block-size") == 1
    assert _flag_value(argv, "--block-size") == "128"
    assert argv.count("--enable-prefix-caching") == 1
    assert argv.count("--enable-chunked-prefill") == 1
    assert "--quantization" not in argv

    # 2. SPEC_METHOD=mtp + FP8_QUANT=fp8: zero duplicate caching flags, upstream `--quantization fp8`.
    devs_mtp, argv_mtp = _run_launch({"SPEC_METHOD": "mtp", "FP8_QUANT": "fp8"})
    assert devs_mtp == "0"
    assert argv_mtp.count("--mamba-cache-mode") == 1
    assert _flag_value(argv_mtp, "--mamba-cache-mode") == "align"
    assert argv_mtp.count("--block-size") == 1
    assert _flag_value(argv_mtp, "--block-size") == "128"
    assert argv_mtp.count("--enable-prefix-caching") == 1
    assert argv_mtp.count("--enable-chunked-prefill") == 1
    assert _flag_value(argv_mtp, "--quantization") == "fp8"
    assert "--enforce-eager" not in argv_mtp

    # 3. SPEC_METHOD=dflash + FP8_QUANT=fp8_per_tensor + custom CUDA_VISIBLE_DEVICES=0,1:
    #    v1.5 enables compact CUDA graphs (`[1,2,4,8,16]`) by default, and only passes
    #    `--enforce-eager` when `ENFORCE_EAGER=1`.
    devs_df, argv_df = _run_launch(
        {
            "SPEC_METHOD": "dflash",
            "DRAFT_MODEL": str(draft_dir),
            "FP8_QUANT": "fp8_per_tensor",
            "CUDA_VISIBLE_DEVICES": "0,1",
        }
    )
    assert devs_df == "0,1"
    assert _flag_value(argv_df, "--tensor-parallel-size") == "2"
    assert argv_df.count("--mamba-cache-mode") == 1
    assert argv_df.count("--block-size") == 1
    assert argv_df.count("--enable-prefix-caching") == 1
    assert argv_df.count("--enable-chunked-prefill") == 1
    assert _flag_value(argv_df, "--quantization") == "fp8_per_tensor"
    assert "--enforce-eager" not in argv_df
    assert "--compilation-config" in argv_df
    comp_cfg = json.loads(_flag_value(argv_df, "--compilation-config"))
    assert comp_cfg["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    assert comp_cfg["cudagraph_capture_sizes"] == [1, 2, 4, 8, 16]

    # 4. SPEC_METHOD=dflash with ENFORCE_EAGER=1 switches from CUDA graphs to `--enforce-eager`.
    devs_df_eager, argv_df_eager = _run_launch(
        {
            "SPEC_METHOD": "dflash",
            "DRAFT_MODEL": str(draft_dir),
            "FP8_QUANT": "fp8_per_tensor",
            "CUDA_VISIBLE_DEVICES": "0,1",
            "ENFORCE_EAGER": "1",
        }
    )
    assert devs_df_eager == "0,1"
    assert "--enforce-eager" in argv_df_eager
    assert "--compilation-config" not in argv_df_eager
