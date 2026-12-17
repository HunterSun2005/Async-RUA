"""End-to-end Async-RUA v1.2 integration tests.

Validates the full integrated v1.2 stack across all landed modules:
1. `test_live_mujoco_mode_a_fast_rua_python_sse_closed_loop`:
   Real 250 Hz `MuJoCoWallClockHAL` + real EGL `PerceptionDaemon(task_instruction=...)`
   (ZERO `expected_labels` GT leak) + `EpochFlushGuard` +
   `ThreeSectionContextManager(message_layout="system_user")` +
   `PreemptableVLLMClient(protocol_mode="fast_rua_python")` against a live local
   `aiohttp` OpenAI SSE server emitting Qwen3.8 XML `<tool_call><function=python>`
   cells strictly from perceived prompt text and returning real vLLM `usage`
   `cached_tokens`. Verifies task success, real server-reported KV cache hit rate
   `>= 0.70`, strict `[system, user]` role sequence & Fast-RUA tool schemas, and
   complete 4-stream `TimelineReplayer` replay.
2. `test_live_libero_adapter_perception_robot_mask_and_async_vs_sync`:
   Wires `LiberoRuaHarnessAdapter` (backed by a faithful `FakeLiberoSim`/`FakeLiberoRobot`
   rendering calibrated RGB-D frames + non-empty `robot_mask`) into `AsyncRUARunner` +
   `PerceptionDaemon(task_instruction=...)` + `EpochFlushGuard` +
   `PreemptableVLLMClient(protocol_mode="fast_rua_python")`. Verifies end-to-end
   `RGBDFrame.robot_mask` exclusion, live single-step L1 flush preemption on the 20 Hz
   LIBERO adapter, closed-loop pick-and-place completion (`success == True`), and
   Sync vs Async M2 wall-time & idle-gap advantage.
3. `test_all_5_mujoco_tasks_zero_gt_label_leak`:
   Verifies all 5 canonical MuJoCo benchmark tasks (`get_benchmark_tasks(seed=0)`)
   detect 100% of required scene objects purely from natural-language
   `task_spec.instruction` (zero `expected_labels` from `task_spec.objects`).
4. `test_runner_v12_config_cli_and_generic_hal_compatibility`:
   Verifies v1.2 `RunnerConfig` defaults, CLI flags (`--llm-protocol-mode`,
   `--message-layout`, `--hal-backend`, `--libero-suite`, `--libero-task-id`),
   `hal_backend="libero"` factory wiring, Mode B `native_tools` + `multi_turn_tool`
   closed-loop usage tracking, and generic `RobotHAL` compatibility without
   `use_standard_trapezoid` or `execute_sync`.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
from aiohttp import web

os.environ.setdefault("MUJOCO_GL", "egl")

from async_rua.contracts import (
    ActionCommand,
    CameraCalibration,
    CommandResult,
    InferenceResponse,
    RGBDFrame,
    RobotHAL,
    RobotState,
    TaskSpec,
    now_ns,
)
from async_rua.contracts.mocks import MockPerceptionSource, MockRobotHAL
from async_rua.context_manager import ThreeSectionContextManager
from async_rua.flush_guard import EpochFlushGuard
from async_rua.perception_daemon import (
    ColorDepthSegmenter,
    PerceptionDaemon,
    extract_query_labels_from_instruction,
)
from async_rua.primitives import make_command
from async_rua.recorder import CORE_STREAMS, TimelineRecorder, TimelineReplayer
from async_rua.runner import AsyncRUARunner, RunnerConfig, _build_arg_parser
from async_rua.scheduler import (
    AsyncScheduler,
    FAST_RUA_PYTHON_TOOLS,
    NATIVE_ASYNC_TOOLS,
    SchedulerConfig,
    compile_python_cell_to_commands,
)
from async_rua.sim_wallclock import (
    LiberoRuaHarnessAdapter,
    MuJoCoWallClockHAL,
    get_benchmark_tasks,
    get_task_by_id,
)
from async_rua.tests.test_libero_adapter_v12 import FakeLiberoRobot, FakeLiberoSim

# ---------------------------------------------------------------------------
# Prompt Text Parsers (Strict Zero-GT Policy Inputs From HTTP Request Body)
# ---------------------------------------------------------------------------

_TRIGGER_RE = re.compile(r"\btrigger=([a-zA-Z0-9_]+)")
_EEF_POSE_RE = re.compile(r"eef_pose=\[([^\]]+)\]")
_HOLDING_RE = re.compile(r"is_holding_object=(true|false)")
_INFLIGHT_NAME_RE = re.compile(r"in_flight_cmd:\s+cmd_id=\S+\s+name=([a-zA-Z0-9_]+)")
_PLANNED_END_RE = re.compile(r"planned_end_pose=\[([^\]]+)\]")
_SCENE_OBJ_LINE_RE = re.compile(
    r"^\s*(\S+)\s*\|\s*([^|]+?)\s*\|\s*\[([^\]]+)\]\s*\|\s*\[([^\]]+)\]\s*\|\s*([0-9.]+)\s*\|\s*(\d+)ms\s*\|\s*(\S+)",
    re.MULTILINE,
)


def _extract_user_text(messages: list[dict[str, Any]]) -> str:
    """Extract concatenated text blocks from the final `user` message."""
    if not messages:
        return ""
    content = messages[-1].get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(b.get("text", ""))
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    return str(content)


def _parse_float_vec(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


@dataclass
class _PerceivedStateFromPrompt:
    trigger: str
    eef_xyz: tuple[float, float, float]
    is_holding: bool
    inflight_name: Optional[str]
    planned_end_xyz: Optional[tuple[float, float, float]]
    objects: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], str]]


def _parse_prompt_state(messages: list[dict[str, Any]]) -> _PerceivedStateFromPrompt:
    """Parse robot state & perceived 3D scene objects STRICTLY from incoming HTTP messages."""
    text = _extract_user_text(messages)
    trig_m = _TRIGGER_RE.search(text)
    trigger = trig_m.group(1) if trig_m else "initial"

    eef_m = _EEF_POSE_RE.search(text)
    eef_vals = _parse_float_vec(eef_m.group(1)) if eef_m else [0.35, 0.0, 0.28]
    eef_xyz = (eef_vals[0], eef_vals[1], eef_vals[2])

    hold_m = _HOLDING_RE.search(text)
    is_holding = bool(hold_m and hold_m.group(1) == "true")

    inf_m = _INFLIGHT_NAME_RE.search(text)
    inflight_name = inf_m.group(1) if inf_m else None

    end_m = _PLANNED_END_RE.search(text)
    planned_end_xyz: Optional[tuple[float, float, float]] = None
    if end_m:
        vals = _parse_float_vec(end_m.group(1))
        if len(vals) >= 3:
            planned_end_xyz = (vals[0], vals[1], vals[2])

    objects: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], str]] = {}
    for m in _SCENE_OBJ_LINE_RE.finditer(text):
        label = m.group(2).strip()
        pos = _parse_float_vec(m.group(3))
        bbox = _parse_float_vec(m.group(4))
        status = m.group(7).strip()
        if len(pos) >= 3 and len(bbox) >= 3:
            # Prefer tracked entries over occluded/stale if duplicate labels appear.
            prev = objects.get(label)
            if prev is None or (prev[2] != "tracked" and status == "tracked"):
                objects[label] = (
                    (pos[0], pos[1], pos[2]),
                    (bbox[0], bbox[1], bbox[2]),
                    status,
                )

    return _PerceivedStateFromPrompt(
        trigger=trigger,
        eef_xyz=eef_xyz,
        is_holding=is_holding,
        inflight_name=inflight_name,
        planned_end_xyz=planned_end_xyz,
        objects=objects,
    )


def _assert_valid_role_sequence(
    messages: list[dict[str, Any]], *, expected_layout: str = "system_user"
) -> None:
    """Assert strict OpenAI/Qwen chat template role validity (never `[system, assistant, user]`)."""
    roles = [str(m.get("role", "")) for m in messages]
    assert len(roles) >= 2, f"Expected >= 2 messages, got {roles}"
    assert roles[0] == "system", f"First role must be system, got {roles}"
    assert roles[1] == "user", f"Illegal transition right after system: {roles}"
    assert roles != ["system", "assistant", "user"], f"Forbidden legacy role sequence: {roles}"
    assert roles[-1] == "user", f"Last role must be user, got {roles}"

    if expected_layout == "system_user":
        assert roles == ["system", "user"], f"Expected [system, user], got {roles}"
    else:
        for i in range(1, len(roles)):
            prev_r, cur_r = roles[i - 1], roles[i]
            assert cur_r != "system"
            if cur_r == "assistant":
                assert prev_r in ("user", "tool"), f"Illegal {prev_r} -> assistant in {roles}"
            elif cur_r == "tool":
                assert prev_r == "assistant", f"Illegal {prev_r} -> tool in {roles}"
            elif cur_r == "user":
                assert prev_r in ("system", "assistant", "tool"), f"Illegal {prev_r} -> user in {roles}"


def _plan_qwen38_python_cell(
    state: _PerceivedStateFromPrompt,
    *,
    pick_label: str = "red_cube",
    place_label: str = "blue_zone",
) -> str:
    """Emit a realistic Qwen3.8 XML `<tool_call>` using ONLY perceived 3D prompt coords."""
    pick = state.objects.get(pick_label)
    place = state.objects.get(place_label)

    # Reference pose uses planned_end_pose during lookahead so next motion chains smoothly.
    if state.trigger == "lookahead" and state.planned_end_xyz is not None:
        rx, ry, rz = state.planned_end_xyz
    else:
        rx, ry, rz = state.eef_xyz

    speculative_post_grasp = state.trigger == "lookahead" and state.inflight_name == "grasp"
    holding = state.is_holding or speculative_post_grasp

    if not holding:
        if pick is None or pick[2] != "tracked":
            code = "robot.wait(0.12)"
        else:
            (px, py, pz), (_, _, pick_h), _ = pick
            if place is not None:
                (tx, ty, _), _, _ = place
                if math.hypot(px - tx, py - ty) <= 0.05 and pz <= 0.07:
                    return (
                        "<tool_call>\n"
                        "<function=finish>\n"
                        "<parameter=status>keep_partial</parameter>\n"
                        "<parameter=summary>Object placed cleanly on target zone</parameter>\n"
                        "</function>\n"
                        "</tool_call>"
                    )
            grasp_z = round(max(0.024, min(pz, max(0.024, pick_h * 0.5))), 4)
            hover_z = round(max(pz + pick_h * 0.5 + 0.10, 0.16), 4)
            d_xy = math.hypot(rx - px, ry - py)
            d_z = abs(rz - grasp_z)

            if d_xy <= 0.028 and d_z <= 0.026:
                code = (
                    f"target = [{px:.4f}, {py:.4f}, {grasp_z:.4f}]\n"
                    f"robot.gripper('close')"
                )
            elif d_xy <= 0.032 and rz > grasp_z + 0.026:
                code = (
                    f"p = [{px:.4f}, {py:.4f}, {grasp_z:.4f}]\n"
                    f"robot.goto(p)"
                )
            else:
                code = (
                    f"hover = [{px:.4f}, {py:.4f}, {hover_z:.4f}]\n"
                    f"robot.goto(hover)"
                )
    else:
        if place is None:
            code = "robot.wait(0.12)"
        else:
            (tx, ty, tz), (_, _, place_h), _ = place
            place_top_z = min(max(0.004, tz + place_h * 0.5), 0.014)
            place_z = round(place_top_z + 0.034, 4)
            place_hover_z = 0.18
            d_xy = math.hypot(rx - tx, ry - ty)
            d_z = abs(rz - place_z)

            if speculative_post_grasp:
                code = f"robot.lift(target_z={place_hover_z:.4f})"
            elif d_xy <= 0.032 and d_z <= 0.032:
                code = "robot.gripper('open')"
            elif d_xy <= 0.036 and rz > place_z + 0.030:
                code = (
                    f"drop_pt = [{tx:.4f}, {ty:.4f}, {place_z:.4f}]\n"
                    f"robot.goto(drop_pt)"
                )
            elif rz < 0.145:
                code = f"robot.lift(target_z={place_hover_z:.4f})"
            else:
                code = (
                    f"dest = [{tx:.4f}, {ty:.4f}, {place_hover_z:.4f}]\n"
                    f"robot.goto(dest)"
                )

    return (
        "<tool_call>\n"
        "<function=python>\n"
        "<parameter=code>\n"
        f"{code}\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )


class _LocalFastRUASSEServer:
    """In-process OpenAI SSE server speaking Qwen3.8 XML Mode A or Mode B tools."""

    def __init__(
        self,
        *,
        expected_layout: str = "system_user",
        expected_tools: Optional[list[dict[str, Any]]] = None,
        pick_label: str = "red_cube",
        place_label: str = "blue_zone",
        stream_delay_ms: float = 30.0,
        mode: str = "qwen38_xml_python",
    ) -> None:
        self.expected_layout = expected_layout
        self.expected_tools = expected_tools if expected_tools is not None else FAST_RUA_PYTHON_TOOLS
        self.pick_label = pick_label
        self.place_label = place_label
        self.stream_delay_ms = float(stream_delay_ms)
        self.mode = mode

        self.requests: list[dict[str, Any]] = []
        self.usage_records: list[tuple[int, int]] = []
        self.validation_errors: list[str] = []
        self._first_system_prompt: Optional[str] = None
        self._runner: Optional[web.AppRunner] = None
        self.base_url: str = ""

    def reset_metrics(self) -> None:
        self.requests.clear()
        self.usage_records.clear()
        self.validation_errors.clear()
        self._first_system_prompt = None

    @property
    def expected_real_cache_hit_rate(self) -> float:
        pt = sum(p for p, _ in self.usage_records)
        ct = sum(c for _, c in self.usage_records)
        return round(ct / float(pt), 4) if pt > 0 else 0.0

    async def start(self) -> str:
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self._handle_completions)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.base_url = f"http://127.0.0.1:{port}/v1"
        return self.base_url

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    async def _handle_completions(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        self.requests.append(body)

        try:
            messages = body.get("messages") or []
            _assert_valid_role_sequence(messages, expected_layout=self.expected_layout)
            assert body.get("stream") is True, "stream must be True"
            assert body.get("stream_options") == {"include_usage": True}
            assert (body.get("chat_template_kwargs") or {}).get("enable_thinking") is False
            tools = body.get("tools") or []
            expected_names = [t["function"]["name"] for t in self.expected_tools]
            actual_names = [t["function"]["name"] for t in tools]
            assert actual_names == expected_names, (
                f"Expected tools {expected_names}, got {actual_names}"
            )
            assert tools == self.expected_tools

            sys_prompt = str(messages[0].get("content", ""))
            if self._first_system_prompt is None:
                self._first_system_prompt = sys_prompt
            else:
                assert sys_prompt == self._first_system_prompt, "Section 1 static prefix mutated!"
        except AssertionError as exc:
            self.validation_errors.append(str(exc))

        turn_idx = len(self.requests)
        prompt_tokens = 1280 + 40 * turn_idx
        # Turn 1 has cold prefix cache (0 cached); turns 2+ reuse locked Section 1 + append-only RCR.
        cached_tokens = 0 if turn_idx == 1 else int(round(prompt_tokens * 0.88))

        state = _parse_prompt_state(body.get("messages") or [])

        resp = web.StreamResponse(
            status=200,
            headers={"Content-Type": "text/event-stream; charset=utf-8"},
        )
        await resp.prepare(request)

        n_chunks = 6
        per_chunk_s = max(0.002, (self.stream_delay_ms / 1000.0) / n_chunks)

        try:
            if self.mode == "native_tools_move_and_done":
                tool_name = "move_to"
                tc_args = json.dumps(
                    {
                        "target_xyz": [0.44, -0.10 + 0.05 * turn_idx, 0.16],
                        "blend_radius_m": 0.03,
                    }
                )
                ev1 = {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": f"call_native_{turn_idx}",
                                        "type": "function",
                                        "function": {"name": tool_name, "arguments": tc_args},
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
                await resp.write(f"data: {json.dumps(ev1)}\n\n".encode("utf-8"))
                await asyncio.sleep(per_chunk_s)
                final_ev = {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": 18,
                        "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    },
                }
                await resp.write(f"data: {json.dumps(final_ev)}\n\n".encode("utf-8"))
                self.usage_records.append((prompt_tokens, cached_tokens))
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                return resp

            xml_reply = _plan_qwen38_python_cell(
                state,
                pick_label=self.pick_label,
                place_label=self.place_label,
            )
            step = max(1, (len(xml_reply) + n_chunks - 1) // n_chunks)
            pieces = [xml_reply[i : i + step] for i in range(0, len(xml_reply), step)]
            for piece in pieces:
                ev = {
                    "choices": [
                        {"index": 0, "delta": {"content": piece}, "finish_reason": None}
                    ]
                }
                await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                await asyncio.sleep(per_chunk_s)

            final_ev = {
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": max(16, len(xml_reply) // 4),
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                },
            }
            await resp.write(f"data: {json.dumps(final_ev)}\n\n".encode("utf-8"))
            self.usage_records.append((prompt_tokens, cached_tokens))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
        except (ConnectionResetError, asyncio.CancelledError):
            # Client preemptively aborted SSE stream (expected on flush/episode end).
            return resp
        return resp


# ---------------------------------------------------------------------------
# Calibrated Pure-NumPy RGB-D + robot_mask Renderer for FakeLiberoSim
# ---------------------------------------------------------------------------


@dataclass
class _RenderBox:
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    rgb: tuple[int, int, int]
    is_robot: bool = False


def _make_lookat_pose_gl(
    eye: tuple[float, float, float], target: tuple[float, float, float]
) -> np.ndarray:
    """Build 4x4 camera-to-world pose in OpenGL/MuJoCo convention (-z forward, +y up)."""
    eye_v = np.asarray(eye, dtype=np.float64)
    tgt_v = np.asarray(target, dtype=np.float64)
    forward = tgt_v - eye_v
    forward /= np.linalg.norm(forward)
    cam_z = -forward
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(cam_z, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    cam_x = np.cross(up, cam_z)
    cam_x /= np.linalg.norm(cam_x)
    cam_y = np.cross(cam_z, cam_x)
    cam_y /= np.linalg.norm(cam_y)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 0] = cam_x
    pose[:3, 1] = cam_y
    pose[:3, 2] = cam_z
    pose[:3, 3] = eye_v
    return pose


def _render_rgbd_and_robot_mask(
    boxes: list[_RenderBox],
    cam_dict: dict[str, Any],
    *,
    table_z: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render geometrically exact RGB, optical-axis depth, and boolean `robot_mask`."""
    w = int(cam_dict["width"])
    h = int(cam_dict["height"])
    k = np.asarray(cam_dict["k"], dtype=np.float64)
    fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
    pose = np.asarray(cam_dict["pose"], dtype=np.float64).reshape(4, 4)
    rot, origin = pose[:3, :3], pose[:3, 3]

    us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    local_dir = np.stack(
        [(us - cx) / fx, -(vs - cy) / fy, -np.ones_like(us)],
        axis=-1,
    )
    world_dir = local_dir @ rot.T

    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    depth = np.full((h, w), np.inf, dtype=np.float64)
    hit_owner = np.full((h, w), -1, dtype=np.int32)

    dz = world_dir[:, :, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_table = (table_z - origin[2]) / dz
    hit_table = np.isfinite(t_table) & (t_table > 0.05) & (t_table < 6.0)
    depth[hit_table] = t_table[hit_table]
    rgb[hit_table] = np.array([199, 199, 204], dtype=np.uint8)

    inv_dir = np.where(
        np.abs(world_dir) > 1e-12,
        1.0 / np.where(np.abs(world_dir) > 1e-12, world_dir, 1.0),
        np.inf,
    )
    for idx, box in enumerate(boxes):
        c = np.asarray(box.center, dtype=np.float64)
        half = 0.5 * np.asarray(box.size, dtype=np.float64)
        t0 = (c - half - origin) * inv_dir
        t1 = (c + half - origin) * inv_dir
        tmin = np.minimum(t0, t1)
        tmax = np.maximum(t0, t1)
        t_enter = np.max(tmin, axis=-1)
        t_exit = np.min(tmax, axis=-1)
        hit = (t_exit >= np.maximum(t_enter, 0.03)) & (t_enter < depth)
        if not np.any(hit):
            continue
        hit_pts = origin + world_dir[hit] * t_enter[hit, None]
        is_top = np.abs(hit_pts[:, 2] - (c[2] + half[2])) < 1e-4
        shade = np.where(is_top, 1.0, 0.82)[:, None]
        rgb[hit] = np.clip(np.asarray(box.rgb, dtype=np.float64)[None, :] * shade, 0, 255).astype(
            np.uint8
        )
        depth[hit] = t_enter[hit]
        hit_owner[hit] = idx

    robot_mask = np.zeros((h, w), dtype=bool)
    for idx, box in enumerate(boxes):
        if box.is_robot:
            robot_mask |= hit_owner == idx

    depth_f32 = np.where(np.isfinite(depth), depth, 0.0).astype(np.float32)
    return rgb, depth_f32, robot_mask


class RenderedFakeLiberoSim(FakeLiberoSim):
    """Faithful `FakeLiberoSim` subclass emitting geometrically calibrated RGB-D + `robot_mask`.

    Renders:
    - Movable `red_cube` tracked at `self.bowl_pos` (`[0.44, -0.14, 0.024]`)
    - Target `blue_zone` at `self.plate_pos` (`[0.50, 0.14, 0.004]`)
    - Chromatic robot arm links (`is_robot=True` -> marked in `robot_mask`!) that WOULD
      trigger spurious `orange_block`/`green_cube` detections unless `robot_mask` flows
      end-to-end from `LiberoRuaHarnessAdapter` -> `PerceptionDaemon`!
    """

    def __init__(self, *, horizon: int = 600, img_w: int = 128, img_h: int = 96) -> None:
        super().__init__(task="libero_spatial_t0", horizon=horizon, img_w=img_w, img_h=img_h)
        self.bowl_init_pos = np.array([0.44, -0.14, 0.024], dtype=np.float64)
        self.plate_pos = np.array([0.50, 0.14, 0.004], dtype=np.float64)
        self.bowl_pos = self.bowl_init_pos.copy()
        self._agentview_pose_gl = _make_lookat_pose_gl(
            eye=(0.94, 0.0, 0.64),
            target=(0.45, 0.0, 0.025),
        )

    def reset(self, seed: int = 0) -> dict[str, Any]:
        facts = super().reset(seed=seed)
        self.bowl_pos = self.bowl_init_pos.copy()
        facts["instruction"] = "Pick up the red_cube and place it onto the blue_zone."
        return facts

    def camera(self, cam: str) -> dict[str, Any]:
        self._assert_thread("camera")
        fx = float(self._img_w) * 1.05
        fy = float(self._img_w) * 1.05
        k = np.array(
            [
                [fx, 0.0, (self._img_w - 1.0) * 0.5],
                [0.0, fy, (self._img_h - 1.0) * 0.5],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        if cam == "agentview":
            return {
                "pose": self._agentview_pose_gl.copy(),
                "k": k,
                "focal": fx,
                "width": self._img_w,
                "height": self._img_h,
            }
        if cam == "wrist":
            # Downward-looking wrist camera mounted slightly behind/above the TCP.
            tcp = self.tcp()
            wrist_eye = (float(tcp[0, 3]) + 0.05, float(tcp[1, 3]), float(tcp[2, 3]) + 0.08)
            wrist_tgt = (float(tcp[0, 3]), float(tcp[1, 3]), 0.02)
            return {
                "pose": _make_lookat_pose_gl(wrist_eye, wrist_tgt),
                "k": k,
                "focal": fx,
                "width": self._img_w,
                "height": self._img_h,
            }
        raise KeyError(f"Unknown camera {cam!r}")

    def _scene_boxes(self) -> list[_RenderBox]:
        bx, by, bz = (
            float(self.bowl_pos[0]),
            float(self.bowl_pos[1]),
            float(self.bowl_pos[2]),
        )
        px, py, pz = (
            float(self.plate_pos[0]),
            float(self.plate_pos[1]),
            float(self.plate_pos[2]),
        )
        tx, ty, tz = (
            float(self._tcp_pos[0]),
            float(self._tcp_pos[1]),
            float(self._tcp_pos[2]),
        )
        return [
            # Movable pick target (red_cube)
            _RenderBox(center=(bx, by, bz), size=(0.052, 0.052, 0.048), rgb=(232, 30, 30), is_robot=False),
            # Static place target (blue_zone)
            _RenderBox(center=(px, py, pz), size=(0.125, 0.125, 0.008), rgb=(30, 64, 236), is_robot=False),
            # Chromatic robot shoulder & gripper links marked `is_robot=True` in `robot_mask`!
            _RenderBox(center=(0.24, 0.0, 0.12), size=(0.085, 0.095, 0.11), rgb=(245, 126, 18), is_robot=True),
            _RenderBox(
                center=(max(0.18, tx - 0.06), ty, tz + 0.07),
                size=(0.065, 0.065, 0.065),
                rgb=(30, 218, 45),
                is_robot=True,
            ),
        ]

    def observe(self, cams: Optional[list[str]] = None, robot_mask: bool = True) -> dict[str, Any]:
        self._assert_thread("observe")
        self.observe_calls += 1
        cam_list = list(cams) if cams is not None else ["agentview", "wrist"]
        boxes = self._scene_boxes()
        out: dict[str, Any] = {
            "step": self.steps,
            "images": {},
            "depth": {},
            "robot": {},
            "cameras": {},
        }
        for cam in cam_list:
            cam_dict = self.camera(cam)
            rgb, depth, rmask = _render_rgbd_and_robot_mask(boxes, cam_dict, table_z=0.0)
            out["images"][cam] = rgb
            out["depth"][cam] = depth
            if robot_mask:
                out["robot"][cam] = rmask
            out["cameras"][cam] = cam_dict
        out["proprio"] = self.proprio()
        return out


# ---------------------------------------------------------------------------
# 1. Live MuJoCo + Mode A Fast-RUA Python SSE Closed Loop
# ---------------------------------------------------------------------------


def test_live_mujoco_mode_a_fast_rua_python_sse_closed_loop(tmp_path: Path) -> None:
    """Full closed-loop v1.2 test: 250 Hz MuJoCo + zero-GT EGL perception + Mode A Qwen3.8 XML SSE."""

    async def _run() -> None:
        task = get_task_by_id("pick_red_cube_to_blue_zone", seed=0)
        server = _LocalFastRUASSEServer(
            expected_layout="system_user",
            expected_tools=FAST_RUA_PYTHON_TOOLS,
            pick_label="red_cube",
            place_label="blue_zone",
            stream_delay_ms=25.0,
        )
        base_url = await server.start()

        rec_dir = tmp_path / "mujoco_mode_a_records"
        cfg = RunnerConfig(
            mode="async_m2",
            llm_backend="vllm",
            llm_protocol_mode="fast_rua_python",
            mode_a_runtime="legacy_ast",
            message_layout="system_user",
            vllm_url=base_url,
            vllm_model="fast-rua-qwen27b",
            perception_backend="color_depth",
            include_images_in_prompt=True,
            record_dir=str(rec_dir),
            max_steps=40,
            timeout_s=25.0,
            seed=0,
        )

        try:
            with AsyncRUARunner(cfg) as runner:
                result = await runner.run_task_async(task, mode="async_m2")
        finally:
            await server.stop()

        # 1. Every HTTP request satisfied Mode A Fast-RUA tools & strictly valid [system, user] roles.
        assert len(server.requests) >= 4, f"Expected >= 4 SSE turns, got {len(server.requests)}"
        assert server.validation_errors == [], f"SSE protocol validation errors: {server.validation_errors}"

        # 2. Task completed purely from perceived 3D prompt coordinates (zero GT peeking!).
        assert result.success is True, f"Mode A closed-loop failed: {result.to_dict()}"
        assert result.total_commands >= 4

        # 3. Real server-reported `cached_tokens / prompt_tokens` tracked via record_vllm_usage().
        assert result.prefix_cache_hit_rate >= 0.70, (
            f"Expected real vLLM prefix_cache_hit_rate >= 0.70, got {result.prefix_cache_hit_rate}"
        )
        assert result.prefix_cache_hit_rate == pytest.approx(
            server.expected_real_cache_hit_rate, abs=1e-3
        ), (
            f"Expected TaskEvalResult.prefix_cache_hit_rate ({result.prefix_cache_hit_rate}) to match "
            f"real server-reported usage ({server.expected_real_cache_hit_rate})"
        )

        # 4. Complete 4-stream monotonic_ns TimelineReplayer replay.
        assert result.record_path is not None
        jsonl_path = Path(result.record_path)
        assert jsonl_path.exists()
        replayer = TimelineReplayer.from_jsonl(jsonl_path)
        four = replayer.reconstruct_four_timelines()
        assert tuple(four.keys()) == CORE_STREAMS
        for stream_name in CORE_STREAMS:
            assert len(four[stream_name]) > 0, f"Empty core stream {stream_name!r}"
        comp = replayer.verify_replay_completeness()
        assert comp["complete"] is True, f"Timeline replay incomplete: {comp}"
        assert all(e.epoch_id > 0 for e in four["perception"])

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Live LIBERO Adapter + robot_mask + Preemption + Sync vs Async M2
# ---------------------------------------------------------------------------


def test_live_libero_adapter_perception_robot_mask_and_async_vs_sync(
    tmp_path: Path,
) -> None:
    """End-to-end 20 Hz LIBERO adapter: robot_mask exclusion, single-step preemption, and Sync vs Async M2."""

    async def _run() -> None:
        task = TaskSpec(
            task_id="libero_pick_red_cube_to_blue_zone",
            instruction="Pick up the red_cube and place it onto the blue_zone.",
            objects=[],  # Intentionally empty: zero GT object list passed!
            goal={"type": "libero_env"},
            timeout_s=30.0,
            seed=0,
        )

        # --- Phase A: Verify RGBDFrame.robot_mask flows end-to-end & excludes chromatic robot links ---
        sim_mask = RenderedFakeLiberoSim()
        robot_mask_drv = FakeLiberoRobot(sim_mask)
        adapter_mask = LiberoRuaHarnessAdapter(
            sim=sim_mask,
            robot=robot_mask_drv,
            robot_factory=FakeLiberoRobot,
        )
        with adapter_mask:
            assert adapter_mask._thread is not None
            sim_mask.bind_owner_thread(adapter_mask._thread.ident)
            adapter_mask.reset(task, use_standard_trapezoid=True)
            await asyncio.sleep(0.12)

            frames = adapter_mask.get_rgbd_frames()
            assert "agentview" in frames
            ag_frame = frames["agentview"]
            assert ag_frame.robot_mask is not None
            assert ag_frame.robot_mask.dtype == bool
            assert int(np.count_nonzero(ag_frame.robot_mask)) > 50

            # Prove chromatic robot links WOULD trigger false detections if robot_mask were stripped.
            seg = ColorDepthSegmenter(table_z=0.0)
            unmasked_frame = RGBDFrame(
                cam_name=ag_frame.cam_name,
                monotonic_ns=ag_frame.monotonic_ns,
                rgb=ag_frame.rgb,
                depth=ag_frame.depth,
                rgb_jpeg=ag_frame.rgb_jpeg,
                calibration=ag_frame.calibration,
                frame_seq=ag_frame.frame_seq,
                robot_mask=None,
            )
            unmasked_labels = {d.label for d in seg.segment(unmasked_frame)}
            assert unmasked_labels & {"orange_block", "green_cube", "green_cylinder"}, (
                f"Expected chromatic robot links to appear without robot_mask, saw {unmasked_labels}"
            )

            # Now run real PerceptionDaemon(task_instruction=...) on the LIBERO adapter with robot_mask!
            daemon = PerceptionDaemon(
                adapter_mask,
                task_instruction=task.instruction,
                rate_hz=20.0,
            )
            try:
                objs, _ = daemon.measure_once()
                detected_labels = {o.label for o in objs}
                assert "red_cube" in detected_labels, f"Missing red_cube: {detected_labels}"
                assert "blue_zone" in detected_labels, f"Missing blue_zone: {detected_labels}"
                # Robot arm links MUST be 100% excluded by RGBDFrame.robot_mask!
                assert not (detected_labels & {"orange_block", "green_cube", "green_cylinder"}), (
                    f"robot_mask failed to exclude chromatic robot links: {detected_labels}"
                )
                by_lbl = {o.label: o for o in objs}
                assert math.hypot(
                    by_lbl["red_cube"].pos_xyz[0] - 0.44, by_lbl["red_cube"].pos_xyz[1] - (-0.14)
                ) < 0.035
                assert math.hypot(
                    by_lbl["blue_zone"].pos_xyz[0] - 0.50, by_lbl["blue_zone"].pos_xyz[1] - 0.14
                ) < 0.045
            finally:
                daemon.close()

            # --- Phase B: Prove live single-step L1 flush preemption on the 20 Hz LIBERO adapter ---
            guard = EpochFlushGuard(hal=adapter_mask)
            ep0 = guard.epoch_id
            long_cmd = make_command(
                "move_to",
                ep0,
                {"target_xyz": [0.62, 0.22, 0.18], "speed_mps": 0.20},
                blend_radius_m=0.03,
            )
            sub = adapter_mask.send_motion(long_cmd)
            assert sub.status == "accepted"
            await asyncio.sleep(0.18)

            steps_before_flush = adapter_mask.sim_step_count
            evt = guard.trigger_flush(
                "L1_SOFT_HOLD",
                "live_libero_preempt",
                adapter_mask.get_state(),
                aborted_cmd_ids=[long_cmd.cmd_id],
            )
            aborted_res = adapter_mask.wait_for_cmd(long_cmd.cmd_id, timeout_s=1.0)
            steps_after_flush = adapter_mask.sim_step_count

            assert evt.new_epoch == ep0 + 1
            assert aborted_res.status == "aborted"
            assert (steps_after_flush - steps_before_flush) <= 1, (
                f"Expected <= 1 step L1 preemption, took {steps_after_flush - steps_before_flush} steps"
            )
            post_st = adapter_mask.get_state()
            assert post_st.motion_mode == "soft_hold"
            # Halted well short of target [0.62, 0.22, 0.18]
            assert float(np.linalg.norm(np.array(post_st.eef_pose[:3]) - np.array([0.62, 0.22, 0.18]))) > 0.08
            # Stale-epoch command rejected atomically after flush!
            stale_cmd = make_command("move_to", ep0, {"target_xyz": [0.40, 0.0, 0.22]})
            assert adapter_mask.send_motion(stale_cmd).status == "rejected_stale_epoch"
            assert sim_mask.cross_thread_violations == []

        # --- Phase C: Closed-loop Sync vs Async M2 on 20 Hz LIBERO Adapter with Mode A SSE ---
        server = _LocalFastRUASSEServer(
            expected_layout="system_user",
            expected_tools=FAST_RUA_PYTHON_TOOLS,
            pick_label="red_cube",
            place_label="blue_zone",
            stream_delay_ms=180.0,
        )
        base_url = await server.start()

        try:
            # 1. Synchronous baseline on 20 Hz LIBERO adapter
            sim_sync = RenderedFakeLiberoSim()
            adapter_sync = LiberoRuaHarnessAdapter(
                sim=sim_sync,
                robot=FakeLiberoRobot(sim_sync),
                robot_factory=FakeLiberoRobot,
            )
            sync_cfg = RunnerConfig(
                mode="sync",
                llm_backend="vllm",
                llm_protocol_mode="fast_rua_python",
                message_layout="system_user",
                vllm_url=base_url,
                vllm_model="fast-rua-qwen27b",
                sync_detect_3d_ms=180.0,
                include_images_in_prompt=True,
                record_dir=str(tmp_path / "libero_sync"),
                max_steps=40,
                timeout_s=30.0,
                seed=0,
            )
            with adapter_sync:
                assert adapter_sync._thread is not None
                sim_sync.bind_owner_thread(adapter_sync._thread.ident)
                runner_sync = AsyncRUARunner(sync_cfg, hal=adapter_sync)
                sync_res = await runner_sync.run_task_async(task, mode="sync")
            assert sim_sync.cross_thread_violations == []
            assert server.validation_errors == []

            server.reset_metrics()

            # 2. Async M2 (lookahead + corner blending + persistent 3D perception) on 20 Hz LIBERO adapter
            sim_m2 = RenderedFakeLiberoSim()
            adapter_m2 = LiberoRuaHarnessAdapter(
                sim=sim_m2,
                robot=FakeLiberoRobot(sim_m2),
                robot_factory=FakeLiberoRobot,
            )
            m2_cfg = RunnerConfig(
                mode="async_m2",
                llm_backend="vllm",
                llm_protocol_mode="fast_rua_python",
                mode_a_runtime="legacy_ast",
                message_layout="system_user",
                vllm_url=base_url,
                vllm_model="fast-rua-qwen27b",
                lookahead_margin_ms=80.0,
                include_images_in_prompt=True,
                record_dir=str(tmp_path / "libero_m2"),
                max_steps=40,
                timeout_s=30.0,
                seed=0,
            )
            with adapter_m2:
                assert adapter_m2._thread is not None
                sim_m2.bind_owner_thread(adapter_m2._thread.ident)
                runner_m2 = AsyncRUARunner(m2_cfg, hal=adapter_m2)
                m2_res = await runner_m2.run_task_async(task, mode="async_m2")
            assert sim_m2.cross_thread_violations == []
            assert server.validation_errors == []
        finally:
            await server.stop()

        assert sync_res.success is True, f"LIBERO sync episode failed: {sync_res.to_dict()}"
        assert m2_res.success is True, f"LIBERO async_m2 episode failed: {m2_res.to_dict()}"
        assert m2_res.prefix_cache_hit_rate >= 0.70, (
            f"Expected LIBERO async_m2 real prefix_cache_hit_rate >= 0.70, got {m2_res.prefix_cache_hit_rate}"
        )
        assert m2_res.wall_time_s < sync_res.wall_time_s * 0.85, (
            f"Expected LIBERO async_m2 ({m2_res.wall_time_s:.2f}s) to be measurably faster "
            f"than sync ({sync_res.wall_time_s:.2f}s)"
        )
        assert m2_res.mean_idle_gap_ms < sync_res.mean_idle_gap_ms * 0.50, (
            f"Expected LIBERO async_m2 mean_idle_gap_ms ({m2_res.mean_idle_gap_ms:.1f}ms) to be "
            f"< 50% of sync ({sync_res.mean_idle_gap_ms:.1f}ms)"
        )
        assert m2_res.mean_idle_gap_ms < 200.0

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. Zero GT Label Leak Across All 5 Canonical MuJoCo Tasks
# ---------------------------------------------------------------------------


def test_all_5_mujoco_tasks_zero_gt_label_leak() -> None:
    """All 5 canonical MuJoCo tasks detect 100% of required scene objects from `task_instruction` alone."""
    tasks = get_benchmark_tasks(seed=0)
    assert len(tasks) == 5

    with MuJoCoWallClockHAL() as hal:
        for task in tasks:
            gt_by_label = {str(o["label"]): o["pos"] for o in task.objects}
            gt_labels = set(gt_by_label.keys())

            # 1. Pure natural-language label extraction (ZERO task_spec.objects access).
            extracted = extract_query_labels_from_instruction(task.instruction)
            missing_extracted = gt_labels - set(extracted)
            assert not missing_extracted, (
                f"Task {task.task_id}: extract_query_labels_from_instruction({task.instruction!r}) "
                f"missed {missing_extracted} (got {extracted})"
            )

            # 2. Live EGL PerceptionDaemon initialized ONLY with task_instruction (NO expected_labels!).
            hal.reset(task, use_standard_trapezoid=True)
            time.sleep(0.10)
            daemon = PerceptionDaemon(hal, task_instruction=task.instruction)
            try:
                assert daemon.query_labels is not None
                assert gt_labels.issubset(set(daemon.query_labels))

                objs, ts_ns = daemon.measure_once()
                assert ts_ns > 0
                snap = daemon.get_snapshot(epoch_id=1)
                tracked = {o.label: o for o in snap.scene_objects if o.status == "tracked"}
                missing_detected = gt_labels - set(tracked.keys())
                assert not missing_detected, (
                    f"Task {task.task_id}: PerceptionDaemon(task_instruction=...) missed "
                    f"{missing_detected}; detected={sorted(tracked.keys())}"
                )

                # 3. Verify 3D centroid accuracy for every required object.
                for lbl, gt_pos in gt_by_label.items():
                    det_pos = tracked[lbl].pos_xyz
                    xy_err = math.hypot(det_pos[0] - float(gt_pos[0]), det_pos[1] - float(gt_pos[1]))
                    z_err = abs(det_pos[2] - float(gt_pos[2]))
                    assert xy_err < 0.045, (
                        f"Task {task.task_id} {lbl}: xy_err={xy_err:.4f}m (det={det_pos}, gt={gt_pos})"
                    )
                    assert z_err < 0.045, (
                        f"Task {task.task_id} {lbl}: z_err={z_err:.4f}m (det={det_pos}, gt={gt_pos})"
                    )
            finally:
                daemon.close()


# ---------------------------------------------------------------------------
# 4. v1.2 Runner Config / CLI / LIBERO Factory / Generic RobotHAL / Mode B
# ---------------------------------------------------------------------------


def test_runner_v12_config_cli_and_generic_hal_compatibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify v1.2 RunnerConfig defaults, CLI flags, generic RobotHAL, and Mode B native_tools."""

    async def _run() -> None:
        default_cfg = RunnerConfig()
        assert default_cfg.llm_protocol_mode == "fast_rua_python"
        assert default_cfg.message_layout == "system_user"
        assert default_cfg.hal_backend == "mujoco"
        assert default_cfg.libero_suite == "libero_spatial"
        assert default_cfg.libero_task_id == 0

        parsed = _build_arg_parser().parse_args(
            [
                "--mode",
                "sync_fair",
                "--llm-backend",
                "vllm",
                "--llm-protocol-mode",
                "native_tools",
                "--message-layout",
                "multi_turn_tool",
                "--hal-backend",
                "libero",
                "--libero-suite",
                "libero_goal",
                "--libero-task-id",
                "4",
            ]
        )
        assert parsed.mode == "sync_fair"
        assert parsed.llm_protocol_mode == "native_tools"
        assert parsed.message_layout == "multi_turn_tool"
        assert parsed.hal_backend == "libero"
        assert parsed.libero_suite == "libero_goal"
        assert parsed.libero_task_id == 4

        # Verify hal_backend="libero" invokes LiberoRuaHarnessAdapter.from_libero_task(...) cleanly.
        factory_calls: list[tuple[str, int, int]] = []
        stub_adapter = LiberoRuaHarnessAdapter()

        def _fake_from_libero_task(
            suite_name: str, task_id: Optional[int] = None, *, seed: int = 0, **kwargs: Any
        ) -> LiberoRuaHarnessAdapter:
            factory_calls.append((suite_name, int(task_id or 0), int(seed)))
            return stub_adapter

        monkeypatch.setattr(LiberoRuaHarnessAdapter, "from_libero_task", staticmethod(_fake_from_libero_task))
        libero_runner = AsyncRUARunner(
            RunnerConfig(hal_backend="libero", libero_suite="libero_goal", libero_task_id=4, seed=7)
        )
        assert libero_runner.hal is stub_adapter
        assert factory_calls == [("libero_goal", 4, 7)]
        libero_runner.stop()

        # Verify generic RobotHAL without `use_standard_trapezoid` on reset() and without `execute_sync()`.
        class _MinimalProtocolHAL(MockRobotHAL):
            def __init__(self) -> None:
                super().__init__()
                self.reset_calls = 0
                self.wait_calls = 0

            def reset(self, task_spec: Optional[TaskSpec] = None) -> RobotState:
                self.reset_calls += 1
                return super().reset(task_spec)

            def wait_for_cmd(self, cmd_id: str, timeout_s: float = 10.0) -> CommandResult:
                self.wait_calls += 1
                return super().wait_for_cmd(cmd_id, timeout_s=timeout_s)

            def check_goal(self) -> tuple[bool, dict[str, Any]]:
                return len(self.dispatched) >= 2, {"dispatched": len(self.dispatched)}

        minimal_hal = _MinimalProtocolHAL()
        assert isinstance(minimal_hal, RobotHAL)
        assert not hasattr(minimal_hal, "execute_sync")

        # Wire Mode B (`native_tools`) + `multi_turn_tool` layout against local SSE server.
        server = _LocalFastRUASSEServer(
            expected_layout="multi_turn_tool",
            expected_tools=NATIVE_ASYNC_TOOLS,
            stream_delay_ms=10.0,
            mode="native_tools_move_and_done",
        )
        base_url = await server.start()
        try:
            task = TaskSpec(
                task_id="minimal_hal_check",
                instruction="Pick up the red_cube and place it onto the blue_zone.",
                objects=[],
                goal={"type": "mock"},
                timeout_s=10.0,
                seed=0,
            )
            cfg = RunnerConfig(
                mode="async_m2",
                llm_backend="vllm",
                llm_protocol_mode="native_tools",
                message_layout="multi_turn_tool",
                vllm_url=base_url,
                sync_detect_3d_ms=0.0,
                include_images_in_prompt=False,
                max_steps=8,
                timeout_s=10.0,
            )
            runner = AsyncRUARunner(cfg, hal=minimal_hal)
            # 1. `sync_fair`: exercises _reset_hal without trapezoid arg AND _execute_cmd_sync fallback!
            sync_res = await runner.run_task_async(task, mode="sync_fair")
            assert sync_res.success is True
            assert sync_res.total_commands == 2
            assert minimal_hal.reset_calls == 1
            assert minimal_hal.wait_calls >= 2
            assert len(server.requests) == 2
            assert [m["role"] for m in server.requests[1]["messages"]] == [
                "system",
                "user",
                "assistant",
                "tool",
                "user",
            ]
            assert sync_res.prefix_cache_hit_rate == pytest.approx(
                server.expected_real_cache_hit_rate, abs=1e-3
            )
            assert server.validation_errors == []

            server.reset_metrics()

            # 2. `async_m2`: exercises Mode B native_tools + multi_turn_tool + real vLLM usage tracking!
            async_res = await runner.run_task_async(task, mode="async_m2")
            assert async_res.success is True
            assert async_res.total_commands == 2
            assert minimal_hal.reset_calls == 2
            assert len(server.requests) >= 2
            assert [m["role"] for m in server.requests[1]["messages"]] == [
                "system",
                "user",
                "assistant",
                "tool",
                "user",
            ]
            assert async_res.prefix_cache_hit_rate == pytest.approx(
                server.expected_real_cache_hit_rate, abs=1e-3
            )
            assert server.validation_errors == []
        finally:
            minimal_hal.stop()
            await server.stop()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. Multi-Action Mode A Cell Ordering & Failed-Grasp Queue Purge Regression
# ---------------------------------------------------------------------------


def test_m2_multi_action_cell_ordering_and_failed_grasp_queue_purge() -> None:
    """Verify M2 pending_cmd_queue preserves short-T1/T2 ordering and purges on failed grasp."""

    async def _run() -> None:
        task = TaskSpec(
            task_id="multi_action_cell_regression",
            instruction="Test multi-action Mode A cell execution and failed-grasp queue purge.",
            objects=[],
            goal={"type": "libero_env"},
            timeout_s=15.0,
            seed=0,
        )

        class _ScriptedCellClient:
            def __init__(self, cells: list[str]) -> None:
                self._cells = list(cells)
                self.calls: int = 0
                self.seen_triggers: list[str] = []

            async def generate(
                self,
                messages: list[dict[str, Any]],
                epoch_id: int,
                request_id: str,
                *,
                snapshot: Any = None,
                task_instruction: str = "",
            ) -> InferenceResponse:
                del snapshot, task_instruction
                idx = self.calls
                self.calls += 1
                m = _TRIGGER_RE.search(_extract_user_text(messages))
                self.seen_triggers.append(m.group(1) if m else "unknown")
                if idx < len(self._cells):
                    cmds = compile_python_cell_to_commands(self._cells[idx], epoch_id=epoch_id)
                else:
                    cmds = [make_command("done", epoch_id, {"summary": "script_finished"})]
                return InferenceResponse(
                    request_id=request_id,
                    epoch_id=epoch_id,
                    commands=cmds,
                    raw_text=self._cells[idx] if idx < len(self._cells) else "done",
                    latency_ms=5.0,
                )

            async def abort_request(self, request_id: str, reason: str = "epoch_changed") -> bool:
                del request_id, reason
                return False

            async def abort_all(self, reason: str = "epoch_changed") -> int:
                del reason
                return 0

            def get_ema_latency_ms(self) -> float:
                return 25.0

        # --- Case A: Short T1 (<= 280 ms) -> Short T1 -> T2 Barrier executes strictly in order ---
        sim_a = FakeLiberoSim()
        adapter_a = LiberoRuaHarnessAdapter(
            sim=sim_a,
            robot=FakeLiberoRobot(sim_a),
            robot_factory=FakeLiberoRobot,
            enable_rendering=False,
        )
        # Two short ~2.5 cm moves (each <= 280 ms CORNER_BLEND_REM_MS!) followed by T2 grasp.
        cell_order = (
            "robot.goto([0.365, 0.00, 0.28], speed=0.22)\n"
            "robot.goto([0.365, 0.035, 0.28], speed=0.22)\n"
            "robot.gripper('close')\n"
        )
        client_a = _ScriptedCellClient([cell_order])
        recorder_a = TimelineRecorder(output_path=None)
        guard_a = EpochFlushGuard(hal=adapter_a, recorder=recorder_a)
        ctx_a = ThreeSectionContextManager(include_images=False)
        perc_a = MockPerceptionSource()
        sched_a = AsyncScheduler(
            hal=adapter_a,
            perception=perc_a,
            flush_guard=guard_a,
            context_manager=ctx_a,
            inference_client=client_a,
            recorder=recorder_a,
            config=SchedulerConfig(mode="m2_lookahead", max_steps=10, timeout_s=10.0),
        )
        with adapter_a:
            adapter_a.reset(task, use_standard_trapezoid=True)
            await sched_a.run_episode(task)
            end_pose_a = list(adapter_a.get_state().eef_pose[:3])

        exec_events_a = [e for e in recorder_a.get_events() if e.stream == "execution"]
        dispatched_a = [e.payload for e in exec_events_a if e.event_type == "dispatched"]
        settled_a = {
            str(e.payload["cmd_id"]): e.payload
            for e in exec_events_a
            if e.event_type == "settled" and "cmd_id" in e.payload
        }
        assert [p["name"] for p in dispatched_a] == ["move_to", "move_to", "grasp"], (
            f"Unexpected dispatch order: {dispatched_a}"
        )
        cmd0_id = str(dispatched_a[0]["cmd_id"])
        cmd1_id = str(dispatched_a[1]["cmd_id"])
        cmd2_id = str(dispatched_a[2]["cmd_id"])
        assert settled_a[cmd0_id]["status"] == "completed"
        assert float(settled_a[cmd0_id]["duration_ms"]) >= 50.0, (
            f"Short T1 cmd0 was skipped at progress==0.0: {settled_a[cmd0_id]}"
        )
        assert settled_a[cmd1_id]["status"] == "completed", (
            f"T2 barrier cancelled cmd1 prematurely: {settled_a[cmd1_id]}"
        )
        assert float(settled_a[cmd1_id]["duration_ms"]) >= 50.0
        assert settled_a[cmd2_id]["status"] == "completed"
        assert float(np.linalg.norm(np.array(end_pose_a) - np.array([0.365, 0.035, 0.28]))) < 0.015

        # --- Case B: Failed grasp in [grasp, lift, move_to, release] purges tail & recovers ---
        sim_b = FakeLiberoSim()
        adapter_b = LiberoRuaHarnessAdapter(
            sim=sim_b,
            robot=FakeLiberoRobot(sim_b),
            robot_factory=FakeLiberoRobot,
            enable_rendering=False,
        )
        # Home pose [0.34, 0.0, 0.28] is far from bowl [0.44, -0.14, 0.04], so grasp closes empty!
        cell_fail_grasp = (
            "robot.gripper('close')\n"
            "robot.lift(0.10)\n"
            "robot.goto([0.50, 0.14, 0.18])\n"
            "robot.gripper('open')\n"
        )
        client_b = _ScriptedCellClient([cell_fail_grasp])
        recorder_b = TimelineRecorder(output_path=None)
        guard_b = EpochFlushGuard(hal=adapter_b, recorder=recorder_b)
        ctx_b = ThreeSectionContextManager(include_images=False)
        perc_b = MockPerceptionSource()
        sched_b = AsyncScheduler(
            hal=adapter_b,
            perception=perc_b,
            flush_guard=guard_b,
            context_manager=ctx_b,
            inference_client=client_b,
            recorder=recorder_b,
            config=SchedulerConfig(mode="m2_lookahead", max_steps=10, timeout_s=10.0),
        )
        with adapter_b:
            adapter_b.reset(task, use_standard_trapezoid=True)
            await sched_b.run_episode(task)

        events_b = recorder_b.get_events()
        dispatched_b = [
            e.payload["name"]
            for e in events_b
            if e.stream == "execution" and e.event_type == "dispatched"
        ]
        # ONLY `grasp` may execute; `lift`, `move_to`, and `release` MUST be purged on empty grasp!
        assert dispatched_b == ["grasp"], (
            f"Stale post-grasp commands leaked after failed grasp: {dispatched_b}"
        )
        discarded_b = [
            e.payload
            for e in events_b
            if e.stream == "scheduler" and e.event_type == "speculative_discarded"
        ]
        assert any(p.get("reason") == "grasp_not_holding" for p in discarded_b), (
            f"Expected speculative_discarded(grasp_not_holding), got {discarded_b}"
        )
        assert client_b.calls >= 2
        assert "recovery" in client_b.seen_triggers, (
            f"Expected recovery inference after failed-grasp queue purge, saw {client_b.seen_triggers}"
        )

    asyncio.run(_run())
