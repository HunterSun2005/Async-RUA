# Async-RUA v1.0

Skydive-style asynchronous real-time embodied inference pipeline built on top of `roboterax/Fast-RUA`, completely isolated under `async_rua/` so original synchronous Fast-RUA (`src/`, `harness/`, `serving/`) remains untouched.

## Architecture

- **`async_rua/contracts/`**: Frozen Phase-0 dataclasses (`SceneObject`, `WorldSnapshot`, `ActionCommand`, `FlushEvent`, `RecordEvent`, etc.), runtime-checkable `Protocol`s (`RobotHAL`, `PerceptionSource`, `FlushController`, `ContextManager`, `InferenceClient`, `EventRecorder`), and mocks.
- **`async_rua/sim_wallclock/` & `async_rua/primitives/`**: 250 Hz independent wall-clock MuJoCo physics thread with offscreen EGL RGB-D rendering (`agentview` + `wrist`), zero-stop Tier 1 C1 corner motion blending, hard Tier 2 execution barrier, L1/L2/L3 safety stops, 5 canonical tabletop tasks, fault injection hooks, and `LiberoRuaHarnessAdapter`.
- **`async_rua/perception_daemon/`**: 20 Hz persistent 3D perception daemon operating strictly on rendered RGB-D frames (zero ground-truth peeking), drop-oldest async frame buffer, `ColorDepthSegmenter` + live `Sam3Segmenter` (`http://127.0.0.1:18300`), `ObjectRegistry` anti-occlusion Re-ID, and `<= 30 ms` `monotonic_ns` snapshot alignment.
- **`async_rua/flush_guard/` & `async_rua/recorder/`**: Thread-safe atomic `epoch_id`, L1/L2/L3 tiered flush FSM + 100–200 Hz safety watchdog, `BarrierGate`, and unified `monotonic_ns` JSONL + MCAP-JSON recorder & 4-stream offline timeline replayer.
- **`async_rua/context_manager/` & `async_rua/scheduler/`**: Three-section KV-cache-friendly prompt manager (immutable Section 1 prefix, RCR folded Section 2 with `ABORTED_BY_FLUSH` zero-ghost rewrite, single latest `WorldSnapshot` Section 3), preemptable `PreemptableVLLMClient` (streaming SSE + instant cancel + optional `/abort`, `enable_thinking=False`), `SimulatedPreemptableLLMClient`, and `AsyncScheduler` (`m1_sequential` and Skydive `m2_lookahead`).
- **`async_rua/runner.py`**: Unified orchestrator with one-click switching between `sync`, `async_m1`, and `async_m2`, plus `--llm-backend sim|vllm` and `--perception-backend color_depth|sam3`.

## Quick Start

```bash
# Run full 5-task Async-RUA v1.0 (M2 lookahead + motion blending)
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -m async_rua.runner --mode async_m2 --task all

# Switch to original sync baseline or Milestone 1
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -m async_rua.runner --mode sync --task pick_red_cube_to_blue_zone
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -m async_rua.runner --mode async_m1 --task all

# Point to live local Fast-RUA vLLM (FP8 / 9B / 27B) + SAM3 services
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -m async_rua.runner \
  --mode async_m2 --task pick_red_cube_to_blue_zone \
  --llm-backend vllm --vllm-url http://127.0.0.1:18080/v1 --vllm-model fast-rua-qwen27b \
  --perception-backend sam3 --sam3-url http://127.0.0.1:18300

# Run full 77-test verification suite (unit + 4 live fault injections + 5-task A/B DoD)
MUJOCO_GL=egl PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  .venv/bin/python -m pytest -p pytest_asyncio async_rua/tests -v
```
