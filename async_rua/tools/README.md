# Async-RUA v3 P2

Run from the repository root. The offline example uses the project's MuJoCo
environment. All generated files stay under the ignored `async_rua/artifacts/` directory.

## Verify the data pipeline

```bash
export PYTHONPATH="$PWD" MUJOCO_GL=egl
OUT=async_rua/artifacts/p2
PY=.venv/bin/python
$PY -m async_rua.tools.collect_teacher --backend mujoco --episodes 4 --output "$OUT/raw.jsonl"
$PY -m async_rua.tools.transpile_trace --input "$OUT/raw.jsonl" --output "$OUT/verified.jsonl" --verify-replay
$PY -m async_rua.tools.augment_async --input "$OUT/verified.jsonl" --output "$OUT/sft.jsonl" --all-slices
$PY -m async_rua.tools.train_qlora_v3 --dataset "$OUT/sft.jsonl" --dry-run
```

Collection appends new initial states, including failures for diagnosis. Each
trace refers to JPEGs under `raw.frames/` by absolute path. Keep the files there
until packing embeds the images. Replay checks binding, workspace bounds, epoch
fences and gripper outcomes through the v3 engine with a kinematic mock.
It never executes `py()`. The original simulator supplies the task success label.

Use `--all-slices` to exercise every eligible augmentation. For a weighted training
run, omit it and set `--seed`. The default weights are 35% lookahead, 15% grasp
speculation, 12% heartbeat, 20% flush recovery and 18% long-tail cases. Each
episode samples one eligible slice. The stats file records the actual mix.
Drift, missed grasps and flushes in these packs are synthetic.

## Collect LIBERO-90

Use an environment with LIBERO-PRO and running vLLM and SAM3 services.
The collector runs Mode A with `eval_pause_idle` and lookahead disabled.
It supplies a 400-step horizon for LIBERO-90 when the harness omits one.
For long episodes on a 28,672-token server, the collector drops the oldest
half of complete turns after prompt and completion usage reaches 22,528 tokens.
It retains the task card, initial images, recent tool results and kernel state.
It also retries a rejected inference after compaction if vLLM reports that
the prompt exceeds its maximum context length. The timeline records each
`context_compacted` event. The executed RPC trace always covers the full episode.

```bash
.venvs/libero/bin/python -m async_rua.tools.collect_teacher \
  --backend libero --suite libero_90 --task-id 0 --seed 0 --episodes 4 \
  --vllm-url http://127.0.0.1:18080/v1 --vllm-model fast-rua-qwen27b \
  --sam3-url http://127.0.0.1:18300 --output "$OUT/teacher.jsonl"
```

Split by initial state **before** augmentation. Keep different splits in separate
files and set each row's `split` to `train`, `validation`, `eval` or `test`.
The four held-out LIBERO suites require `--allow-eval-suite` and are tagged
`eval`. The trainer accepts only `train` packs from MuJoCo and LIBERO-90.

## Train and export

Set `BASE` to an unquantized local Fast-RUA-27B-Real checkpoint. The model-aware
dry run uses its tokenizer, chat template and safetensors index. Without
`--model`, token counts and projection coverage are estimates. The memory
estimate assumes the configured maximum sequence length.

Set `TRAIN_PY` to a CUDA Python environment with the project dependencies
(including SciPy and OpenCV), Transformers with Qwen3.5 VLM support, PEFT,
Accelerate, bitsandbytes and FlashAttention 2. PyTorch SDPA is available with
`--attn-implementation sdpa`. The trainer freezes the vision tower, trains the
merger and adds LoRA to attention, GDN and MLP projections. Only assistant
actions and their end tokens contribute to the loss.

```bash
$PY -m async_rua.tools.train_qlora_v3 --model "$BASE" --dataset "$OUT/sft.jsonl" --dry-run
"$TRAIN_PY" -m async_rua.tools.train_qlora_v3 --model "$BASE" --dataset "$OUT/sft.jsonl" \
  --output "$OUT/adapter"
$PY -m async_rua.tools.merge_lora_fp8 --base "$BASE" --adapter "$OUT/adapter" \
  --output "$OUT/fp8" --quant fp8_per_tensor
```

Export requires an empty destination. The merge reads bounded groups from
each input shard. A single tensor may exceed `--max-shard-mb`. The FP8 output
uses E4M3 weights and FP32 `weight_scale` tensors. Use `--quant none` to retain
the base dtype. Inspect `merge_report.json` for error and memory measurements.

## Evaluate

Each command prints JSON and exits with code 1 on a failed gate.

```bash
$PY -m async_rua.tools.eval_gates_v3 audit --train "$OUT/sft.jsonl" --input "$OUT/heldout.jsonl"
$PY -m async_rua.tools.eval_gates_v3 g0 --input "$OUT/predictions.jsonl" --tokenizer "$BASE/tokenizer.json"
$PY -m async_rua.tools.eval_gates_v3 g1 --input "$OUT/student.jsonl" --teacher "$OUT/baseline.jsonl"
$PY -m async_rua.tools.eval_gates_v3 g2 --input "$OUT/realtime.jsonl"
$PY -m async_rua.tools.eval_gates_v3 g3 --input "$OUT/faults.jsonl"
```

The audit checks both initial-state digests and suite, task and seed identities.
G0 consumes held-out turns with `ground_truth`, `prediction` and `output_tokens`
or a tokenizer. Include `objects`, `geometry` and `eef_pose` for spatial binding.
G1–G3 accept runner JSON arrays and one `TaskEvalResult.to_dict()` per JSONL
line. G1 compares matching tasks and seeds under `eval_pause_idle`. G2 uses
`wallclock_realtime`. G3 needs fault-injection counters in `details` for
`l2_attempts`, `l2_recovered`, `stale_commands`, `ghosts` and `l3_false_triggers`.
The evaluators score supplied results. They do not run model inference.
