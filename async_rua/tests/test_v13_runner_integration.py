"""End-to-end Async-RUA v1.3 runner integration tests.

Verifies final v1.3 wiring in `async_rua/runner.py`:
1. `test_runner_v13_kernel_sandbox_with_libero_adapter_and_eval_pause_idle`:
   - `AsyncRUARunner` with `mode="async_m2"`, `llm_backend="vllm"`,
     `llm_protocol_mode="fast_rua_python"`, `mode_a_runtime="kernel_sandbox"`,
     and `LiberoRuaHarnessAdapter(..., clock_mode="eval_pause_idle")` against a
     live local `aiohttp` OpenAI SSE server with realistic 250 ms LLM thinking
     pauses per turn.
   - Asserts `AsyncRUARunner` routes automatically through `FastRUASandboxRunner`
     (REAL `rua_harness.kernel.host.Kernel` subprocess + real `system.md`) AND
     auto-selects `EpochFlushGuard.for_libero()` (verifying `z = -0.02` and
     `z = -0.04` are legal under LIBERO `FLOOR_Z = -0.05` while `z = -0.06` is
     rejected).
   - Asserts `eval_pause_idle` burns 0 idle sim steps during every 250 ms LLM
     thinking pause.
   - Asserts real server-reported `result.prefix_cache_hit_rate >= 0.70`,
     `result.success is True`, persistent Python variables across turns, and
     complete 4-stream `TimelineReplayer` replay.
2. `test_runner_v13_cli_flags_and_legacy_ast_opt_in`:
   - Verifies v1.3 `RunnerConfig` defaults, CLI flags (`--mode-a-runtime`,
     `--libero-clock-mode`, `--system-prompt-path`, `--vllm-max-tokens`,
     `--vllm-budget-s`), `LiberoRuaHarnessAdapter.from_libero_task(..., clock_mode=...)`
     forwarding, `_build_flush_guard` auto-selection, `system_prompt_path` +
     `vllm_max_tokens` forwarding, and backward-compatible
     `mode_a_runtime="legacy_ast"` opt-in.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Optional

import pytest
from aiohttp import web

os.environ.setdefault("MUJOCO_GL", "egl")

from async_rua.contracts import TaskSpec
from async_rua.contracts.mocks import MockRobotHAL
from async_rua.flush_guard import DEFAULT_WORKSPACE_BOUNDS
from async_rua.recorder import CORE_STREAMS, TimelineReplayer
from async_rua.runner import AsyncRUARunner, RunnerConfig, _build_arg_parser
from async_rua.scheduler import FAST_RUA_PYTHON_TOOLS, PreemptableVLLMClient
from async_rua.sim_wallclock import LiberoRuaHarnessAdapter
from async_rua.sim_wallclock.libero_adapter import LIBERO_WORKSPACE_BOUNDS
from async_rua.tests.test_libero_adapter_v12 import FakeLiberoRobot
from async_rua.tests.test_v12_integration import RenderedFakeLiberoSim
from async_rua.tests.test_v13_sandbox_mode_a import _assert_valid_openai_multiturn_messages


# ---------------------------------------------------------------------------
# 1. End-to-End v1.3 Runner + Real Kernel Sandbox + LIBERO eval_pause_idle
# ---------------------------------------------------------------------------


def test_runner_v13_kernel_sandbox_with_libero_adapter_and_eval_pause_idle(
    tmp_path: Path,
) -> None:
    """E2E v1.3: AsyncRUARunner -> FastRUASandboxRunner (real Kernel) + LIBERO eval_pause_idle."""

    async def _run() -> None:
        sim = RenderedFakeLiberoSim(horizon=300)
        robot = FakeLiberoRobot(sim)
        adapter = LiberoRuaHarnessAdapter(
            sim=sim,
            robot=robot,
            robot_factory=FakeLiberoRobot,
            clock_mode="eval_pause_idle",
        )
        assert adapter.clock_mode == "eval_pause_idle"

        task = TaskSpec(
            task_id="libero_v13_kernel_sandbox_e2e",
            instruction="Pick up the red_cube and place it onto the blue_zone.",
            objects=[],
            goal={"type": "libero_env"},
            timeout_s=35.0,
            seed=0,
        )

        captured_requests: list[dict[str, Any]] = []
        usage_records: list[tuple[int, int]] = []
        idle_step_deltas: list[int] = []
        server_validation_errors: list[str] = []
        first_system_prompt: Optional[str] = None
        turn_counter = {"n": 0}

        async def handle_completions(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            captured_requests.append(body)
            turn_counter["n"] += 1
            t_idx = turn_counter["n"]

            # Simulate realistic 250 ms LLM thinking delay and measure idle sim steps burned!
            steps_before_think = adapter.sim_step_count
            await asyncio.sleep(0.25)
            steps_after_think = adapter.sim_step_count
            idle_step_deltas.append(steps_after_think - steps_before_think)

            messages = body.get("messages") or []
            try:
                _assert_valid_openai_multiturn_messages(messages)
                assert body.get("max_tokens") == 4096, f"Expected max_tokens=4096, got {body.get('max_tokens')}"
                assert body.get("tools") == FAST_RUA_PYTHON_TOOLS
                assert body.get("tool_choice") == "auto"
                assert body.get("stream") is True
                assert body.get("stream_options") == {"include_usage": True}
                assert (body.get("chat_template_kwargs") or {}).get("enable_thinking") is False

                sys_txt = str(messages[0]["content"])
                nonlocal first_system_prompt
                if first_system_prompt is None:
                    first_system_prompt = sys_txt
                    assert "# 1. Your job and the rules" in sys_txt
                    assert "robot.measure(target)" in sys_txt
                    assert "{{" not in sys_txt and "}}" not in sys_txt
                else:
                    assert sys_txt == first_system_prompt, "Static system.md prompt mutated across turns!"
            except AssertionError as exc:
                server_validation_errors.append(f"turn {t_idx}: {exc}")

            prompt_tokens = 1800 + 260 * t_idx
            # Turn 1 is cold (0 cached); turns 2..N reuse locked system.md + append-only history (~94%).
            cached_tokens = 0 if t_idx == 1 else int(round(prompt_tokens * 0.94))

            if t_idx == 1:
                xml_reply = (
                    "Inspect workspace with robot.look() first.\n"
                    "<tool_call>\n<function=python>\n<parameter=code>\n"
                    "pic = robot.look('all')\n"
                    "print('LOOK_OK', pic.cams)\n"
                    "</parameter>\n</function>\n</tool_call>"
                )
            elif t_idx == 2:
                # Validate Turn 1 tool stdout + robot.look() multimodal images arrived!
                try:
                    assert any(
                        m["role"] == "tool" and "LOOK_OK" in str(m.get("content", ""))
                        for m in messages
                    ), "Missing LOOK_OK tool stdout from Turn 1"
                    last_msg = messages[-1]
                    assert last_msg["role"] == "user"
                    assert isinstance(last_msg["content"], list)
                    img_parts = [p for p in last_msg["content"] if p.get("type") == "image_url"]
                    assert len(img_parts) >= 2, f"Expected >=2 robot.look() images, got {len(img_parts)}"
                except AssertionError as exc:
                    server_validation_errors.append(f"turn {t_idx} input check: {exc}")

                # Measure cube & zone into persistent Kernel variables AND verify LIBERO bounds:
                # z = -0.02 and z = -0.04 are legal under LIBERO FLOOR_Z = -0.05; z = -0.06 is rejected!
                xml_reply = (
                    "Measure red_cube and blue_zone, and verify LIBERO workspace z bounds.\n"
                    "<tool_call>\n<function=python>\n<parameter=code>\n"
                    "cube = robot.measure('red_cube')\n"
                    "zone = robot.measure('blue_zone')\n"
                    "mv_z02 = robot.goto([0.45, 0.0, -0.02], dry_run=True)\n"
                    "mv_z04 = robot.goto([0.45, 0.0, -0.04], dry_run=True)\n"
                    "mv_z06 = robot.goto([0.45, 0.0, -0.06], dry_run=True)\n"
                    "assert mv_z02.reached and mv_z02.ok and not mv_z02.moved, f'z=-0.02 rejected: {mv_z02}'\n"
                    "assert mv_z04.reached and mv_z04.ok and not mv_z04.moved, f'z=-0.04 rejected: {mv_z04}'\n"
                    "assert (not mv_z06.reached) and (not mv_z06.ok), f'z=-0.06 allowed: {mv_z06}'\n"
                    "print('MEASURED_AND_BOUNDS_OK', repr(cube), repr(zone), mv_z02.reached, mv_z04.reached, mv_z06.reached)\n"
                    "</parameter>\n</function>\n</tool_call>"
                )
            elif t_idx == 3:
                # Validate Turn 2 tool result reported Thing measurements & LIBERO bounds check!
                try:
                    assert messages[-1]["role"] == "tool"
                    t2_out = str(messages[-1]["content"])
                    assert "MEASURED_AND_BOUNDS_OK" in t2_out, f"Missing MEASURED_AND_BOUNDS_OK: {t2_out}"
                    assert "Thing#" in t2_out and "red_cube" in t2_out, (
                        f"Missing Thing repr in tool output: {t2_out}"
                    )
                except AssertionError as exc:
                    server_validation_errors.append(f"turn {t_idx} input check: {exc}")

                # Reuse persistent `cube` variable from Turn 2 (zero re-measure, zero hardcoding!)
                xml_reply = (
                    "Use persistent cube variable to grasp and lift red_cube.\n"
                    "<tool_call>\n<function=python>\n<parameter=code>\n"
                    "cx, cy, cz = cube.center\n"
                    "m_hover = robot.goto([cx, cy, 0.16])\n"
                    "m_down = robot.goto([cx, cy, max(0.024, cz)])\n"
                    "g_close = robot.gripper('close')\n"
                    "assert g_close.holding, f'grasp failed: {g_close}'\n"
                    "m_lift = robot.goto([cx, cy, 0.18])\n"
                    "print('PICKED_OK', repr(m_hover), repr(g_close), repr(m_lift))\n"
                    "</parameter>\n</function>\n</tool_call>"
                )
            elif t_idx == 4:
                # Validate Turn 3 tool result reported Move & Grip results cleanly!
                try:
                    assert messages[-1]["role"] == "tool"
                    t3_out = str(messages[-1]["content"])
                    assert "PICKED_OK" in t3_out, f"Missing PICKED_OK: {t3_out}"
                    assert "Move:" in t3_out and "Grip:" in t3_out and "holding" in t3_out, (
                        f"Missing Move/Grip reprs: {t3_out}"
                    )
                except AssertionError as exc:
                    server_validation_errors.append(f"turn {t_idx} input check: {exc}")

                # Reuse persistent `zone` variable from Turn 2 to place & release!
                xml_reply = (
                    "Use persistent zone variable to place red_cube onto blue_zone.\n"
                    "<tool_call>\n<function=python>\n<parameter=code>\n"
                    "zx, zy, zz = zone.center\n"
                    "m_over = robot.goto([zx, zy, 0.18])\n"
                    "m_drop = robot.goto([zx, zy, 0.042])\n"
                    "g_open = robot.gripper('open')\n"
                    "print('PLACED_OK', repr(m_over), repr(g_open))\n"
                    "</parameter>\n</function>\n</tool_call>"
                )
            else:
                xml_reply = (
                    "<tool_call>\n<function=finish>\n"
                    "<parameter=status>keep_partial</parameter>\n"
                    "<parameter=summary>Placed red_cube onto blue_zone cleanly</parameter>\n"
                    "</function>\n</tool_call>"
                )

            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream; charset=utf-8"},
            )
            await resp.prepare(request)

            mid = len(xml_reply) // 2
            chunks = [
                {"choices": [{"index": 0, "delta": {"content": xml_reply[:mid]}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {"content": xml_reply[mid:]}, "finish_reason": None}]},
                {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": max(24, len(xml_reply) // 4),
                        "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    },
                },
            ]
            for ev in chunks:
                await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                await asyncio.sleep(0.004)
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

        rec_dir = tmp_path / "v13_runner_records"
        cfg = RunnerConfig(
            mode="async_m2",
            llm_backend="vllm",
            llm_protocol_mode="fast_rua_python",
            mode_a_runtime="kernel_sandbox",
            hal_backend="libero",
            libero_clock_mode="eval_pause_idle",
            vllm_url=f"http://127.0.0.1:{port}/v1",
            vllm_model="fast-rua-qwen27b",
            perception_backend="color_depth",
            include_images_in_prompt=True,
            record_dir=str(rec_dir),
            max_steps=12,
            seed=0,
        )

        try:
            with adapter:
                assert adapter._thread is not None
                sim.bind_owner_thread(adapter._thread.ident)
                runner = AsyncRUARunner(cfg, hal=adapter)
                result = await runner.run_task_async(task, mode="async_m2")
        finally:
            await web_runner.cleanup()

        # 1. Verify AsyncRUARunner automatically used FastRUASandboxRunner (real Kernel) + EpochFlushGuard.for_libero()
        assert server_validation_errors == [], f"SSE protocol errors: {server_validation_errors}"
        assert len(captured_requests) >= 4
        assert result.details.get("runtime") == "fast_rua_sandbox_mode_a"
        assert "libero_concise/system.md" in str(result.details.get("system_prompt_source", ""))
        assert runner._last_sandbox_runner is not None
        assert runner._last_sandbox_runner.config.timeout_s == pytest.approx(180.0)
        assert runner._last_flush_guard is not None
        assert runner._last_flush_guard.workspace_bounds == (
            LIBERO_WORKSPACE_BOUNDS["x"],
            LIBERO_WORKSPACE_BOUNDS["y"],
            LIBERO_WORKSPACE_BOUNDS["z"],
        )
        assert runner._last_flush_guard.check_workspace_bounds([0.45, 0.0, -0.02])[0] is True
        assert runner._last_flush_guard.check_workspace_bounds([0.45, 0.0, -0.04])[0] is True
        assert runner._last_flush_guard.check_workspace_bounds([0.45, 0.0, -0.06])[0] is False

        # 2. Verify eval_pause_idle burned ZERO idle sim steps during every 250 ms LLM thinking pause!
        assert len(idle_step_deltas) >= 4
        assert all(delta == 0 for delta in idle_step_deltas), (
            f"eval_pause_idle burned idle sim steps during 250 ms LLM pauses: {idle_step_deltas}"
        )
        assert sim.steps > 0, "Expected active pick-and-place motions to step simulator"
        assert sim.cross_thread_violations == []

        # 3. Verify real server-reported KV cache hit rate >= 0.70, task success, and 4-stream replay!
        assert result.success is True, f"v1.3 runner episode failed: {result.to_dict()}"
        assert result.total_commands >= 5
        expected_hit = round(
            sum(c for _, c in usage_records) / float(sum(p for p, _ in usage_records)),
            4,
        )
        assert result.prefix_cache_hit_rate >= 0.70, (
            f"Expected real prefix_cache_hit_rate >= 0.70, got {result.prefix_cache_hit_rate}"
        )
        assert result.prefix_cache_hit_rate == pytest.approx(expected_hit, abs=1e-3)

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

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. v1.3 CLI Flags, Config Forwarding, Guard Auto-Selection & legacy_ast Opt-In
# ---------------------------------------------------------------------------


def test_runner_v13_cli_flags_and_legacy_ast_opt_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify v1.3 CLI flags, defaults, forwarding, LIBERO guard selection, and legacy_ast opt-in."""

    async def _run() -> None:
        # 1. Verify v1.3 RunnerConfig defaults
        default_cfg = RunnerConfig()
        assert default_cfg.mode_a_runtime == "kernel_sandbox"
        assert default_cfg.libero_clock_mode == "eval_pause_idle"
        assert default_cfg.system_prompt_path is None
        assert default_cfg.vllm_max_tokens == 4096
        assert default_cfg.vllm_budget_s == 180.0

        # 2. Verify CLI parser defaults and explicit v1.3 flags
        parser = _build_arg_parser()
        default_args = parser.parse_args([])
        assert default_args.mode_a_runtime == "kernel_sandbox"
        assert default_args.libero_clock_mode == "eval_pause_idle"
        assert default_args.system_prompt_path is None
        assert default_args.vllm_max_tokens == 4096
        assert default_args.vllm_budget_s == 180.0

        custom_prompt_path = tmp_path / "custom_system.md"
        custom_prompt_path.write_text(
            "Custom Fast-RUA v1.3 prompt for {{gripper_name}} "
            "({{agentview_description}}, yaw={{initial_yaw}}, img={{image_size}}).\n",
            encoding="utf-8",
        )

        parsed = parser.parse_args(
            [
                "--mode",
                "async_m1",
                "--llm-backend",
                "vllm",
                "--llm-protocol-mode",
                "fast_rua_python",
                "--mode-a-runtime",
                "legacy_ast",
                "--hal-backend",
                "libero",
                "--libero-suite",
                "libero_object",
                "--libero-task-id",
                "3",
                "--libero-clock-mode",
                "wallclock_realtime",
                "--system-prompt-path",
                str(custom_prompt_path),
                "--vllm-max-tokens",
                "2048",
                "--vllm-budget-s",
                "240",
            ]
        )
        assert parsed.mode == "async_m1"
        assert parsed.llm_backend == "vllm"
        assert parsed.llm_protocol_mode == "fast_rua_python"
        assert parsed.mode_a_runtime == "legacy_ast"
        assert parsed.hal_backend == "libero"
        assert parsed.libero_suite == "libero_object"
        assert parsed.libero_task_id == 3
        assert parsed.libero_clock_mode == "wallclock_realtime"
        assert parsed.system_prompt_path == str(custom_prompt_path)
        assert parsed.vllm_max_tokens == 2048
        assert parsed.vllm_budget_s == 240.0

        # 3. Verify `libero_clock_mode` is forwarded into `LiberoRuaHarnessAdapter.from_libero_task(...)`
        factory_calls: list[dict[str, Any]] = []
        stub_adapter = LiberoRuaHarnessAdapter()

        def _fake_from_libero_task(
            suite_name: str,
            task_id: Optional[int] = None,
            *,
            seed: int = 0,
            clock_mode: str = "eval_pause_idle",
            **kwargs: Any,
        ) -> LiberoRuaHarnessAdapter:
            factory_calls.append(
                {
                    "suite_name": suite_name,
                    "task_id": task_id,
                    "seed": seed,
                    "clock_mode": clock_mode,
                }
            )
            return stub_adapter

        monkeypatch.setattr(
            LiberoRuaHarnessAdapter, "from_libero_task", staticmethod(_fake_from_libero_task)
        )
        libero_runner = AsyncRUARunner(
            RunnerConfig(
                hal_backend="libero",
                libero_suite="libero_object",
                libero_task_id=3,
                libero_clock_mode="wallclock_realtime",
                llm_backend="vllm",
                vllm_max_tokens=2048,
                vllm_budget_s=240.0,
                seed=11,
            )
        )
        assert factory_calls == [
            {
                "suite_name": "libero_object",
                "task_id": 3,
                "seed": 11,
                "clock_mode": "wallclock_realtime",
            }
        ]
        # Auto-select LIBERO flush guard & default vLLM budget
        libero_guard = libero_runner._build_flush_guard(None)
        assert libero_guard.workspace_bounds == (
            LIBERO_WORKSPACE_BOUNDS["x"],
            LIBERO_WORKSPACE_BOUNDS["y"],
            LIBERO_WORKSPACE_BOUNDS["z"],
        )
        assert libero_runner._default_libero_task_spec().timeout_s == pytest.approx(240.0)
        vllm_client, owns_client = libero_runner._build_inference_client()
        assert owns_client is True
        assert isinstance(vllm_client, PreemptableVLLMClient)
        assert vllm_client.max_tokens == 2048
        await vllm_client.aclose()
        libero_runner.stop()

        # Non-LIBERO HAL uses default MuJoCo workspace bounds, while injected LiberoRuaHarnessAdapter
        # still auto-selects LIBERO bounds even if hal_backend stays "mujoco"!
        mock_runner = AsyncRUARunner(RunnerConfig(hal_backend="mujoco"), hal=MockRobotHAL())
        assert mock_runner._build_flush_guard(None).workspace_bounds == DEFAULT_WORKSPACE_BOUNDS
        injected_libero_runner = AsyncRUARunner(
            RunnerConfig(hal_backend="mujoco"), hal=LiberoRuaHarnessAdapter()
        )
        assert injected_libero_runner._build_flush_guard(None).workspace_bounds == (
            LIBERO_WORKSPACE_BOUNDS["x"],
            LIBERO_WORKSPACE_BOUNDS["y"],
            LIBERO_WORKSPACE_BOUNDS["z"],
        )

        # 4. Verify `system_prompt_path` + `vllm_max_tokens` forwarding in kernel_sandbox mode
        #    AND `mode_a_runtime="legacy_ast"` opt-in against a live local SSE server!
        seen_bodies: list[dict[str, Any]] = []
        server_mode = {"kind": "kernel_custom_prompt"}

        async def handle_completions(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            seen_bodies.append(body)
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream; charset=utf-8"},
            )
            await resp.prepare(request)

            if server_mode["kind"] == "kernel_custom_prompt":
                xml_reply = (
                    "<tool_call>\n<function=finish>\n"
                    "<parameter=status>keep_partial</parameter>\n"
                    "<parameter=summary>custom prompt verified</parameter>\n"
                    "</function>\n</tool_call>"
                )
            else:
                # legacy_ast path: emit a single move_to then finish via AST compiler
                if len(seen_bodies) == 1:
                    xml_reply = (
                        "<tool_call>\n<function=python>\n<parameter=code>\n"
                        "robot.goto([0.45, 0.0, 0.20])\n"
                        "</parameter>\n</function>\n</tool_call>"
                    )
                else:
                    xml_reply = (
                        "<tool_call>\n<function=finish>\n"
                        "<parameter=status>keep_partial</parameter>\n"
                        "<parameter=summary>legacy_ast completed</parameter>\n"
                        "</function>\n</tool_call>"
                    )

            chunks = [
                {"choices": [{"index": 0, "delta": {"content": xml_reply}, "finish_reason": None}]},
                {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 600,
                        "completion_tokens": 20,
                        "prompt_tokens_details": {"cached_tokens": 480},
                    },
                },
            ]
            for ev in chunks:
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
        base_url = f"http://127.0.0.1:{port}/v1"

        class _GoalAfterOneMoveHAL(MockRobotHAL):
            def check_goal(self) -> tuple[bool, dict[str, Any]]:
                return len(self.dispatched) >= 1, {"dispatched": len(self.dispatched)}

        try:
            # 4a. Custom system_prompt_path + vllm_max_tokens=2048 + explicit timeout_s override
            hal_custom = MockRobotHAL()
            custom_cfg = RunnerConfig(
                mode="async_m2",
                llm_backend="vllm",
                llm_protocol_mode="fast_rua_python",
                mode_a_runtime="kernel_sandbox",
                vllm_url=base_url,
                vllm_max_tokens=2048,
                system_prompt_path=str(custom_prompt_path),
                include_images_in_prompt=False,
                timeout_s=18.0,
                max_steps=5,
            )
            runner_custom = AsyncRUARunner(custom_cfg, hal=hal_custom)
            spec = TaskSpec(
                task_id="custom_prompt_test",
                instruction="Verify custom prompt forwarding.",
                objects=[],
                goal={"type": "mock"},
                timeout_s=30.0,
            )
            res_custom = await runner_custom.run_task_async(spec, mode="async_m2")
            assert res_custom.details.get("runtime") == "fast_rua_sandbox_mode_a"
            assert runner_custom._last_sandbox_runner is not None
            assert runner_custom._last_sandbox_runner.config.timeout_s == pytest.approx(18.0)
            assert len(seen_bodies) == 1
            assert seen_bodies[0]["max_tokens"] == 2048
            assert "Custom Fast-RUA v1.3 prompt for Panda" in seen_bodies[0]["messages"][0]["content"]
            assert "{{" not in seen_bodies[0]["messages"][0]["content"]

            # 4b. Backward-compatible `mode_a_runtime="legacy_ast"` routes through AsyncScheduler
            seen_bodies.clear()
            server_mode["kind"] = "legacy_ast"
            hal_legacy = _GoalAfterOneMoveHAL()
            legacy_cfg = RunnerConfig(
                mode="async_m2",
                llm_backend="vllm",
                llm_protocol_mode="fast_rua_python",
                mode_a_runtime="legacy_ast",
                message_layout="system_user",
                vllm_url=base_url,
                vllm_max_tokens=1536,
                include_images_in_prompt=False,
                timeout_s=12.0,
                max_steps=6,
            )
            runner_legacy = AsyncRUARunner(legacy_cfg, hal=hal_legacy)
            res_legacy = await runner_legacy.run_task_async(spec, mode="async_m2")
            assert runner_legacy._last_sandbox_runner is None
            assert res_legacy.details.get("runtime") != "fast_rua_sandbox_mode_a"
            assert res_legacy.success is True
            assert res_legacy.total_commands >= 1
            assert len(seen_bodies) >= 1
            assert seen_bodies[0]["max_tokens"] == 1536
            assert [m["role"] for m in seen_bodies[0]["messages"]] == ["system", "user"]
        finally:
            await web_runner.cleanup()

    asyncio.run(_run())
