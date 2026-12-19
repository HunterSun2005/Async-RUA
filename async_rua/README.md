# Async-RUA v1.3

Skydive-style asynchronous real-time embodied inference pipeline built on top of `roboterax/Fast-RUA`, completely isolated under `async_rua/` so original synchronous Fast-RUA (`src/`, `harness/`, `serving/`) remains untouched.

For v3 teacher collection, Action-Line replay, SFT, FP8 export and evaluation, see the [P2 workflow](tools/README.md).

## Architecture & v1.3 Highlights

- **`async_rua/contracts/`**: Frozen dataclasses (`SceneObject`, `WorldSnapshot`, `RGBDFrame` with first-class `robot_mask`, `ActionCommand`, `FlushEvent`, `RecordEvent`, etc.), runtime-checkable `Protocol`s (`RobotHAL`, `PerceptionSource`, `FlushController`, `ContextManager`, `InferenceClient`, `EventRecorder`), and mocks.
- **`async_rua/sim_wallclock/` & `async_rua/primitives/`**:
  - **250 Hz `MuJoCoWallClockHAL`**: Independent wall-clock physics thread with offscreen EGL RGB-D rendering (`agentview` + `wrist`), zero-stop Tier 1 C1 corner motion blending, hard Tier 2 execution barrier (`<= 0.03 m/s`), L1/L2/L3 safety stops, 5 canonical tabletop tasks, and fault injection hooks.
  - **20 Hz `LiberoRuaHarnessAdapter`**: Preemptable single-step 20 Hz wall-clock LIBERO HAL aligned with `rua_harness.benches.libero` (`LiberoSim`, `libero.control.Robot`, `PANDA_SITE_TO_TOOL`, `link0`, `arm_command`, `observe(..., robot_mask=True)`, `env.check_success()`), strict single-thread sim/renderer affinity, `<= 1` step preemption, `image_size=512` default, `is_episode_over()`, sim-thread exception watchdog, rotated & gravity-tared FT wrench sensing (`tare_wrench()`), periodic `take_history()` drain, and selectable `--libero-clock-mode`:
    - `eval_pause_idle` (default): pauses stepping while idle so LIBERO `OFFICIAL_STEPS` step budgets are **never burned** during LLM thinking turns, while still stepping at 20 Hz during active motions/retracts.
    - `wallclock_realtime`: continuous 20 Hz wall-clock stepping for real-time disturbance / latency stress testing.
  - **Prompt-legal primitives**: `PRIMITIVE_REGISTRY` accepts prompt-legal minimum speeds down to `speed_mps = 0.01`.
- **`async_rua/perception_daemon/`**: 20 Hz persistent 3D perception daemon operating strictly on rendered RGB-D frames (zero ground-truth peeking, zero `task_spec.objects` label leaks — derives semantic query labels purely from natural-language `task_instruction` via `extract_query_labels_from_instruction`), drop-oldest async frame buffer, first-class `RGBDFrame.robot_mask` exclusion & `ON_ROBOT` mask filtering, **parallel multi-camera `Sam3Segmenter`** (`http://127.0.0.1:18300`) + local `ColorDepthSegmenter`, generalized `surrounding_ring_z` 3D anchoring for raised shelves/plates, `ObjectRegistry` anti-occlusion Re-ID, and `<= 30 ms` `monotonic_ns` snapshot alignment.
- **`async_rua/flush_guard/` & `async_rua/recorder/`**:
  - Thread-safe atomic `epoch_id`, L1/L2/L3 tiered flush FSM + 100–200 Hz safety watchdog, `BarrierGate`, pre-dispatch `target_xyz` workspace-bounds validation, and unified `monotonic_ns` JSONL + MCAP-JSON recorder & 4-stream offline `TimelineReplayer`.
  - **`EpochFlushGuard.for_libero()`**: Automatically selected by `AsyncRUARunner` whenever `--hal-backend libero` or a `LiberoRuaHarnessAdapter` is attached, enforcing canonical LIBERO workspace bounds (`x=[0.05, 0.90]`, `y=[-0.55, 0.55]`, `z=[-0.05, 0.80]`, matching `rua_harness/benches/libero/control.py` `FLOOR_Z = -0.05`).
- **`async_rua/context_manager/` & `async_rua/scheduler/`**:
  - **Authentic Mode A Persistent Kernel Sandbox (`FastRUASandboxRunner` + `AsyncKernelSession`, default in v1.3)**:
    - **Mode A (`--llm-backend vllm --llm-protocol-mode fast_rua_python`) now defaults to `--mode-a-runtime kernel_sandbox`**, replacing the lossy v1.2 AST compiler by default.
    - Executes every `python(code)` tool call inside the real confined `rua_harness.kernel.host.Kernel` subprocess (Landlock + seccomp + persistent Python namespace across turns — full variables, `def`, `for`, `if`, `try/except`, `np`, `cv2`, `robot.look()`, `robot.measure()`, `robot.goto(..., dry_run=True)`, exact Fast-RUA units).
    - Loads and renders the real `harness/prompts/libero_concise/system.md` (override via `--system-prompt-path`), maintains valid OpenAI/Qwen multi-turn `tool` results (`stdout`, `Move`/`Grip`/`Thing`, `ABORTED_BY_FLUSH`), enforces Fast-RUA's sliding 20-image retention window (`images_max=20, images_low=12`), handles `finish_reason == "length"` truncation recovery explicitly, aborts in-flight SSE streams immediately on L1/L2/L3 flushes, and halts mid-cell trailing commands on epoch bumps.
    - Backward-compatible v1.2 pure-AST lowering remains selectable via `--mode-a-runtime legacy_ast`.
  - **KV-cache-compliant `ThreeSectionContextManager`**: Used by `legacy_ast`, Mode B `native_tools`, `native_json`, and `sync`/`sync_fair` baselines; valid OpenAI/Qwen chat role alternation (`--message-layout system_user|multi_turn_tool`), bounded append-only Section 2 RCR history with folding under repeated flushes, resolution/byte-budgeted camera frames, and real server-reported vLLM `cached_tokens / prompt_tokens` tracking (`record_vllm_usage`).
  - **Dual-mode `PreemptableVLLMClient`**: Streaming OpenAI SSE + instant TCP preemption (`enable_thinking=False`, default `--vllm-max-tokens 4096`), supporting `fast_rua_python` (Mode A via `generate_raw` for `kernel_sandbox` or `generate` for `legacy_ast`), `native_tools` (Mode B), and `native_json`.
  - **`AsyncScheduler`**: Milestone 1 (`m1_sequential`) and full Skydive Milestone 2 (`m2_lookahead`) event-driven scheduler with EMA lookahead, Tier 1 blending, `BarrierGate`, `is_episode_over()` termination, and real vLLM `cached_tokens` telemetry.
- **`async_rua/runner.py`**: Unified orchestrator with one-click switching across `sync`, `sync_fair`, `async_m1`, and `async_m2`, selectable `--hal-backend mujoco|libero`, `--libero-clock-mode eval_pause_idle|wallclock_realtime`, `--llm-protocol-mode fast_rua_python|native_tools|native_json`, `--mode-a-runtime kernel_sandbox|legacy_ast`, `--system-prompt-path`, `--vllm-max-tokens`, `--vllm-budget-s`, `--message-layout system_user|multi_turn_tool`, and `--perception-backend color_depth|sam3`.
- **`async_rua/serve_vllm_async.sh`**: Single-GPU safe vLLM serving launcher tuned for Async-RUA with hybrid Mamba/GDN prefix caching (`--mamba-cache-mode align --block-size 128 --enable-prefix-caching --enable-chunked-prefill`), non-thinking mode (`ENABLE_THINKING=false`), `SPEC_METHOD=dflash|mtp|none`, and optional `FP8_QUANT=0|fp8|fp8_per_tensor`.

## Quick Start

```bash
# Run full 5-task Async-RUA v1.3 with simulated LLM (M2 lookahead + motion blending, zero-GT perception)
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -m async_rua.runner --mode async_m2 --task all

# Switch between baseline / ablation modes (sync, sync_fair, async_m1, async_m2)
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -m async_rua.runner --mode sync --task pick_red_cube_to_blue_zone
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -m async_rua.runner --mode sync_fair --task all
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -m async_rua.runner --mode async_m1 --task all

# Launch local vLLM tuned for Async-RUA (Mamba/GDN prefix caching + chunked prefill)
MODEL_PATH=/path/to/Fast-RUA-27B-RL CUDA_VISIBLE_DEVICES=0 SPEC_METHOD=none FP8_QUANT=0 \
  bash async_rua/serve_vllm_async.sh

# Connect to live vLLM using v1.3 Mode A default (--mode-a-runtime kernel_sandbox, 4096 max_tokens) + SAM3
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -m async_rua.runner \
  --mode async_m2 --task pick_red_cube_to_blue_zone \
  --llm-backend vllm --llm-protocol-mode fast_rua_python \
  --mode-a-runtime kernel_sandbox --vllm-max-tokens 4096 \
  --vllm-url http://127.0.0.1:18080/v1 --vllm-model fast-rua-qwen27b \
  --perception-backend sam3 --sam3-url http://127.0.0.1:18300

# Run on LIBERO with v1.3 Mode A kernel_sandbox, eval_pause_idle step-budget preservation,
# and automatic EpochFlushGuard.for_libero() workspace bounds
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -m async_rua.runner \
  --mode async_m2 --hal-backend libero \
  --libero-suite libero_spatial --libero-task-id 0 \
  --libero-clock-mode eval_pause_idle \
  --llm-backend vllm --llm-protocol-mode fast_rua_python \
  --vllm-max-tokens 4096 --vllm-budget-s 180 \
  --perception-backend sam3 --sam3-url http://127.0.0.1:18300

# Opt in to backward-compatible v1.2 legacy AST compiler runtime for Mode A
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -m async_rua.runner \
  --mode async_m2 --task pick_red_cube_to_blue_zone \
  --llm-backend vllm --llm-protocol-mode fast_rua_python \
  --mode-a-runtime legacy_ast --message-layout system_user \
  --vllm-url http://127.0.0.1:18080/v1 --vllm-model fast-rua-qwen27b

# Run full verification suite (unit, v1.2/v1.3 sandbox/safety/LIBERO/runner integration, fault injection, A/B DoD)
MUJOCO_GL=egl PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  .venv/bin/python -m pytest -p pytest_asyncio async_rua/tests -v
```
