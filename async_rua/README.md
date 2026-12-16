# Async-RUA v1.2

Skydive-style asynchronous real-time embodied inference pipeline built on top of `roboterax/Fast-RUA`, completely isolated under `async_rua/` so original synchronous Fast-RUA (`src/`, `harness/`, `serving/`) remains untouched.

## Architecture & v1.2 Highlights

- **`async_rua/contracts/`**: Frozen dataclasses (`SceneObject`, `WorldSnapshot`, `RGBDFrame` with first-class `robot_mask`, `ActionCommand`, `FlushEvent`, `RecordEvent`, etc.), runtime-checkable `Protocol`s (`RobotHAL`, `PerceptionSource`, `FlushController`, `ContextManager`, `InferenceClient`, `EventRecorder`), and mocks.
- **`async_rua/sim_wallclock/` & `async_rua/primitives/`**:
  - **250 Hz `MuJoCoWallClockHAL`**: Independent wall-clock physics thread with offscreen EGL RGB-D rendering (`agentview` + `wrist`), zero-stop Tier 1 C1 corner motion blending, hard Tier 2 execution barrier (`<= 0.03 m/s`), L1/L2/L3 safety stops, 5 canonical tabletop tasks, and fault injection hooks.
  - **20 Hz `LiberoRuaHarnessAdapter`**: Preemptable single-step 20 Hz wall-clock LIBERO HAL aligned with `rua_harness.benches.libero` (`LiberoSim`, `libero.control.Robot`, `PANDA_SITE_TO_TOOL`, `link0`, `arm_command`, `observe(..., robot_mask=True)`, `env.check_success()`), strict single-thread sim/renderer affinity, `<= 1` step preemption, real strain/FT wrench estimation, and lazy imports via `LiberoRuaHarnessAdapter.from_libero_task(...)`.
- **`async_rua/perception_daemon/`**: 20 Hz persistent 3D perception daemon operating strictly on rendered RGB-D frames (zero ground-truth peeking, zero `task_spec.objects` label leaks — derives semantic query labels purely from natural-language `task_instruction` via `extract_query_labels_from_instruction`), drop-oldest async frame buffer, first-class `RGBDFrame.robot_mask` exclusion & `ON_ROBOT` mask filtering, **parallel multi-camera `Sam3Segmenter`** (`http://127.0.0.1:18300`) + local `ColorDepthSegmenter`, generalized `surrounding_ring_z` 3D anchoring for raised shelves/plates, `ObjectRegistry` anti-occlusion Re-ID, and `<= 30 ms` `monotonic_ns` snapshot alignment.
- **`async_rua/flush_guard/` & `async_rua/recorder/`**: Thread-safe atomic `epoch_id`, L1/L2/L3 tiered flush FSM + 100–200 Hz safety watchdog, `BarrierGate`, and unified `monotonic_ns` JSONL + MCAP-JSON recorder & 4-stream offline `TimelineReplayer`.
- **`async_rua/context_manager/` & `async_rua/scheduler/`**:
  - **KV-cache-compliant `ThreeSectionContextManager`**: Valid OpenAI/Qwen chat role alternation (`--message-layout system_user|multi_turn_tool`, never emitting invalid `system -> assistant -> user` transitions), strictly append-only Section 2 RCR history (`ABORTED_BY_FLUSH(...)` zero-ghost rewrite without invalidating prior KV prefix), resolution/byte-budgeted camera frames, real server-reported vLLM `cached_tokens / prompt_tokens` tracking (`record_vllm_usage`), and Qwen-VL patch-token fallback estimation.
  - **Dual-mode `PreemptableVLLMClient`**: Streaming OpenAI SSE + instant TCP preemption (`enable_thinking=False`, `max_tokens=1024`), supporting:
    - `fast_rua_python` (Mode A, default): Attaches Fast-RUA `python(code)` & `finish(status, summary)` tool schemas, parses OpenAI `delta.tool_calls` and Qwen3.8 XML `<tool_call><function=...>` replies, and lowers Python cells into typed `ActionCommand`s via a safe **pure-AST compiler** (`python_compiler.py`, zero `exec()`/`eval()`).
    - `native_tools` (Mode B): Attaches OpenAI tool schemas for all Tier 0/1/2 primitives in `PRIMITIVE_REGISTRY`.
    - `native_json`: Parses concise JSON primitive outputs and tool-call fallbacks.
  - **`AsyncScheduler`**: Milestone 1 (`m1_sequential`) and full Skydive Milestone 2 (`m2_lookahead`) event-driven scheduler with EMA lookahead, Tier 1 blending, `BarrierGate`, and real vLLM `cached_tokens` telemetry.
- **`async_rua/runner.py`**: Unified orchestrator with one-click switching across `sync`, `sync_fair`, `async_m1`, and `async_m2`, selectable `--hal-backend mujoco|libero`, `--llm-protocol-mode fast_rua_python|native_tools|native_json`, `--message-layout system_user|multi_turn_tool`, and `--perception-backend color_depth|sam3`.
- **`async_rua/serve_vllm_async.sh`**: Single-GPU safe vLLM serving launcher tuned for Async-RUA v1.2 with hybrid Mamba/GDN prefix caching (`--mamba-cache-mode align --block-size 128 --enable-prefix-caching --enable-chunked-prefill`), non-thinking mode (`ENABLE_THINKING=false`), `SPEC_METHOD=dflash|mtp|none`, and optional `FP8_QUANT=0|fp8|fp8_per_tensor`.

## Quick Start

```bash
# Run full 5-task Async-RUA v1.2 (M2 lookahead + motion blending, zero-GT perception)
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -m async_rua.runner --mode async_m2 --task all

# Switch between baseline / ablation modes (sync, sync_fair, async_m1, async_m2)
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -m async_rua.runner --mode sync --task pick_red_cube_to_blue_zone
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -m async_rua.runner --mode sync_fair --task all
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -m async_rua.runner --mode async_m1 --task all

# Launch local vLLM tuned for Async-RUA v1.2 (Mamba/GDN prefix caching + chunked prefill)
MODEL_PATH=/path/to/Fast-RUA-27B-RL CUDA_VISIBLE_DEVICES=0 SPEC_METHOD=none FP8_QUANT=0 \
  bash async_rua/serve_vllm_async.sh

# Connect to live vLLM (Mode A Fast-RUA Python protocol or Mode B native tools) + parallel SAM3
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -m async_rua.runner \
  --mode async_m2 --task pick_red_cube_to_blue_zone \
  --llm-backend vllm --llm-protocol-mode fast_rua_python --message-layout system_user \
  --vllm-url http://127.0.0.1:18080/v1 --vllm-model fast-rua-qwen27b \
  --perception-backend sam3 --sam3-url http://127.0.0.1:18300

# Run with the preemptable 20 Hz LIBERO HAL backend
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -m async_rua.runner \
  --mode async_m2 --hal-backend libero --libero-suite libero_spatial --libero-task-id 0 \
  --llm-backend vllm --llm-protocol-mode fast_rua_python \
  --perception-backend sam3 --sam3-url http://127.0.0.1:18300

# Run full verification suite (unit, v1.2 protocol/perception/LIBERO, integration, fault injection, A/B DoD)
MUJOCO_GL=egl PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  .venv/bin/python -m pytest -p pytest_asyncio async_rua/tests -v
```
