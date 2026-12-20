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

## Import official LIBERO-PRO decisions

The public [Fast-RUA-SFT-Action](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-Action)
training file contains successful SFT decision prefixes. The LIBERO rows use
16 LIBERO-PRO variants and seeds 0–9. The release does not supply the RL rollouts
behind the reported 88.76% result. Keep these imports in `eval` under the P2
split policy. The LIBERO-90 training whitelist stays unchanged.

Use a local `train.jsonl` or the contiguous LIBERO range below. These offsets
and checksums apply only to this revision. If the server ignores range requests,
use the full file directly. The image shards are unnecessary for this replay.

```bash
export PYTHONPATH="$PWD:$PWD/harness/src" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O="$PWD/async_rua/artifacts/official_action_pilot"
REV=888ac4a21f3c584c4992bb11f3db1185fd11c716
BASE="https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-Action/resolve/$REV"
mkdir -p "$O"
curl -fL --retry 3 "$BASE/train.index.jsonl?download=true" -o "$O/index"
curl -fL --retry 3 --range 1290816641-1582394169 "$BASE/train.jsonl?download=true" -o "$O/libero.jsonl"
echo "ab2effc0e29cfcb2ab0d70318db356889f5e58b824570f3319e5b22a44198349  $O/index" | sha256sum -c -
echo "e844c536578eae6bc4a6208b138fcf4e7b0aaa1f1662e7fa33fc449d51b2cf7f  $O/libero.jsonl" | sha256sum -c -
```

The first command below works in the offline Python environment. Replay requires
the LIBERO-PRO simulator, task assets and EGL. It uses no model or SAM service.
Use a new replay output directory for each run. Omit `--limit` for all imports.

```bash
RUN="$O/replay100"
.venv/bin/python -m async_rua.tools.import_official \
  --input "$O/libero.jsonl" --index "$O/index" --revision "$REV" --output "$O/episodes.jsonl"
.venvs/libero/bin/python -m async_rua.tools.replay_official \
  --input "$O/episodes.jsonl" --limit 100 --output-dir "$RUN"
.venv/bin/python -m async_rua.tools.augment_async \
  --input "$RUN/verified.jsonl" --output "$RUN/eval.jsonl" --all-slices
```

1. Each released row contributes one new terminal tool call. Its output is
   recovered from the next prefix by matching the call ID and code. The last
   decision has no recorded reply. The optional index detects truncated tails.
   The importer checks identities, order, duplicates and syntax, and writes
   `episodes.jsonl.rejects.jsonl` for rejected groups. Each `source_sha256`
   covers the concatenated compact JSON encodings of the episode's source rows.
2. A restricted AST interpreter handles simple Python expressions, branches
   and loops. It reads printed Thing, Mask and Spot results in the current cell.
   Missing or inconsistent required observations, source exceptions and unsupported
   constructs reject the episode. Motion conditions use the local simulator's
   results. A dry run supplies no training action. The task stops at its first
   goal or timeout, even mid-cell.
3. Each numbered folder can contain `raw.jsonl` with executed RPCs, local RGB
   JPEGs, TCP and pre-action tracks, and `lines.jsonl` for diagnostic Action-Lines.
   Track coordinates use rounded tool output up to 500 ms old. The identity
   quaternion and unit ID confidence are placeholders. The RGBs are re-rendered.
   These observations cannot establish exact agreement with the source images.
4. The original task must succeed locally. The v3 parser and kinematic engine
   must accept the translation. A separate check rejects lost speed, wrist and
   simultaneous gripper changes. A fresh reset checks the initial state digest,
   then binds each line against the saved launch scene and sends the command
   through the official synchronous arm controller. Only a goal on the final
   action qualifies for `verified.jsonl`. This checks task completion after
   compression and rounding. It does not measure live perception, asynchronous
   operation, or student policy performance.
5. `audit.jsonl` gives the stage and reason for each attempt. `summary.json`
   records stage counts. Only `physics_verified` parents can produce official
   augmentation packs. The resulting `eval.jsonl` includes synthetic events
   and parent provenance. Its turns have no independent physics guarantee.

### Reduce offline conversion losses

Import supports unprinted indexed masks when a matching measurement is present.
A missing terminal reply can omit display-only queries. A coordinate or condition
that depends on the missing result still fails. For recognized source exceptions,
replay keeps the statements completed before the failed display, lookup or
explicitly unexecuted move. Inspect `source_recoveries` in the audit.

The default replay tries compact Action-Lines first. If compression loses a
wrist orientation or the physical outcome differs, it can retry from a fresh
reset with separate `move` and gripper commands. This form preserves fractional
millimetres and encodes tilted wrists as tool-frame XYZW quaternions. The
synchronous LIBERO controller checks the quaternion round trip. Verify controller
support before using these poses elsewhere. Explicit speeds and simultaneous
gripper changes remain unsupported. An interrupted translated motion stops the
attempt.

To opt into the additional offline checks, use a separate output directory.

```bash
RUN="$O/recovery100"
.venvs/libero/bin/python -m async_rua.tools.replay_official \
  --input "$O/episodes.jsonl" --limit 100 --relaxed-sim --output-dir "$RUN"
.venv/bin/python -m async_rua.tools.augment_async \
  --input "$RUN/verified.jsonl" --output "$RUN/eval.jsonl" --all-slices
```

- A grasp already confirmed by the host may remain valid when the host's
  4 mm width heuristic reports a drop. Both finger pads must touch the same
  movable body before and after the move, with a closed gripper command and
  measured gap of 3.4–6 mm. The upper bound allows small rebounds after the
  host has cleared its holding flag. Contact evidence is checked at RPC
  boundaries, including a corrected final move. Body IDs stay out of prompts.
- A stalled translation within 20 mm and 3° can use the observed endpoint as
  a new waypoint. The original controller's arrival threshold is 10 mm and 3°.
  Blocked, jammed, overstretched and joint-limit stops remain excluded. The
  robot must have moved through at least one simulation step without a change
  in holding state. All adjusted trajectories require fresh physical replay.
- `raw.jsonl` preserves original outcomes. The derived records include
  `adjustments`, `encoding` and original fields for corrected RPCs. Augmented
  eval packs identify the parent encoding and adjustment types. The option
  changes no runtime force limits, reachability limits or controller behavior.

### P0 repair and observed corrections

Use a fresh run directory. The second command creates ordinary evaluation
packs. The third writes separate two-turn examples grounded in simulator
feedback, including failed commands that would be rejected by the regular
transpiler.

```bash
RUN="$O/p0_final"
.venvs/libero/bin/python -m async_rua.tools.replay_official \
  --input "$O/episodes.jsonl" --limit 100 --p0 --output-dir "$RUN"
.venv/bin/python -m async_rua.tools.augment_async \
  --input "$RUN/verified.jsonl" --output "$RUN/eval.jsonl" --all-slices
.venvs/libero/bin/python -m async_rua.tools.official_corrections \
  --run "$RUN" --output "$RUN/corrections.jsonl"
```

P0 first runs the complete `--relaxed-sim` baseline. The per-episode
`raw.jsonl` retains all original simulated RPC outcomes when reconstruction
finishes. The nested `candidate/` directory stores a separate attempt only
when eligible. The audit links the successful replacement to its original
report. The summary includes the baseline counts in `original`.

- Missing measurements can use a printed center and a matching recomputed
  grasp. An unprinted label can only be resolved through a later unambiguous
  measurement. Stale coordinates, missing final targets and arbitrary Python
  functions remain unsupported.
- The motion planner can separate a full opening from a move or omit a
  repeated close while the host confirms an existing grasp. For an interrupted
  descent it can use the next absolute target with a changed wrist orientation.
  A held object followed immediately by a release permits an observed stall
  endpoint, or a trial 36 mm above a blocked endpoint with the original XY.
  This clearance is an offline heuristic. A final upward retreat may be
  omitted only when the shorter plan succeeds on the release. The simulator
  must finish on the planned last action in both passes.
- Edited paths replay from the original reset with absolute waypoints, fresh
  frames and no copied tracks. Check `source_indices`, `repair_edits` and
  `adjustments` for provenance. The controller and force limits are unchanged.
- The observed correction extractor considers successful source reconstructions
  with verified clean paths. It replays the native prefix, sends the failing and
  corrective Action-Lines in sequence, and runs the remaining native RPCs on
  the same simulator state. It checks the interruption flags, step, TCP, width,
  holding and final goal. It rejects multiple interruptions and corrections
  that cannot be represented faithfully. See `corrections.jsonl.stats.json`.
- The first assistant turn contains the interrupted move. The next user
  messages give the failed settlement, reason, actual TCP, grip and two camera
  views. Only the second assistant action and its EOS receive labels. The
  message mask is `[0,0,0,0,0,0,1,0]`. The raw RPC parent remains separate from
  the clean path and carries no whole-path Action-Line verification claim.
  The rows stay in `eval`. Use `validate_pack(row, train=False)` for format
  checks. The trainer still enforces the training split and suite whitelist.

### Prepare a separate LIBERO-PRO SFT experiment

Use the upstream **training** release and its original training index from
the import step. This experiment deliberately trains on LIBERO-PRO examples.
A model trained on this export has seen benchmark data. Keep its results
separate from clean P2 transfer evaluations on LIBERO-PRO. The original
replay artifacts keep `split=eval`. The default trainer only accepts MuJoCo
and LIBERO-90.

```bash
export PYTHONPATH="$PWD:$PWD/harness/src" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O="$PWD/async_rua/artifacts/official_action_pilot"
RUN="$O/full"
SFT="$O/sft"
# BASE is the local unquantized Fast-RUA model directory, including the tokenizer and template.
.venvs/libero/bin/python -m async_rua.tools.batch_official \
  --input "$O/episodes.jsonl" --output-dir "$RUN" --jobs 6 --pilot "$O/p0_final"
.venvs/libero/bin/python -m async_rua.tools.official_corrections \
  --run "$RUN" --output "$RUN/corrections.jsonl"
.venv/bin/python -m async_rua.tools.export_official \
  --run "$RUN" --input "$O/episodes.jsonl" --train-index "$O/index" \
  --output-dir "$SFT" --model "$BASE"
.venv/bin/python -m async_rua.tools.eval_gates_v3 audit \
  --train "$SFT/train.jsonl" --input "$SFT/validation.jsonl"
.venv/bin/python -m async_rua.tools.train_qlora_v3 --official-sft --dry-run \
  --dataset "$SFT/train.jsonl" --model "$BASE" --attn-implementation sdpa
```

Omit `--pilot` for a fresh run. With a pilot, only complete reports backed by
matching original RPC records are reused. Each worker owns one directory at a
time and atomically publishes `report.json`. Rerun the batch command with the
same input and directory after an interruption. Use a fresh directory when
changing the simulation or replay code. Tune `--jobs` for available CPU and
EGL memory. The aggregate files appear after all episodes complete.

The exporter publishes a new directory. It verifies provenance and alignment
against the replay audit, the normalized episodes and upstream decision counts.
It also rechecks Action-Line translation and kinematic replay. The splitter
prioritizes covering every variant in both partitions, then minimizes
deviation from a 10% validation target per variant and for observed recoveries
within each base suite.
Whole connected groups stay together across seeds and variants of each base
task, normalized matching instructions, and matching initial states. This can
change the actual ratio. All packs of a parent share one split. See
`partitions.jsonl` for exclusions and `manifest.json` for checksums and counts.

Both JSONL files embed the images. `verified_path` packs contain the verified
actions in order, at most three per turn. A new teacher decision or gripper
barrier prompts a fresh observation. Oversize windows split at turn boundaries
using the new launch state. `observed_recovery` packs supervise only the
verified corrective action. Preserve `loss_mask` when using other trainers.
The optional `augment_async --all-slices` output is a separate P2 diagnostic
file containing synthetic feedback. It overlaps both SFT splits.

Only the explicit `--official-sft` training mode accepts the exported training
rows. It checks the dataset marker, original LIBERO-PRO identity, release
metadata and physical verification flags. The standard training command and
both validation checks still reject held-out rows. Use a different adapter
destination from the P2 experiment. See the upstream
[dataset card](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-Action)
for research and upstream license terms.

## Collect LIBERO-90

Use an environment with LIBERO-PRO and running vLLM and SAM3 services.
The collector runs Mode A with `eval_pause_idle` and lookahead disabled.
It supplies a 400-step horizon for LIBERO-90 when the harness omits one.
Pass `--libero-sim-force-time` to measure contact duration in simulated time.
During idle pauses, repeated watchdog polls of one force sample then count
as a single observation. The force thresholds, immediate compliant response
above 55 N, workspace checks and hard stop on sustained overload still apply.
The default uses wall time for compatibility with earlier teacher runs.

For an independent offline experiment, `--libero-move-bounds` checks
`move_to` targets against the LIBERO adapter's workspace with a 5 mm
inward margin for tracking error. Default target limits in metres are
x [0.055, 0.895], y [-0.545, 0.545] and z [-0.045, 0.795]. This option requires
paused simulation and reachability checks. It records the bounds in each
raw episode. Other primitives, dynamic guards and replay checks are unchanged.
An accepted simulation target may still be rejected during replay.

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
`eval`. The default trainer accepts only `train` packs from MuJoCo and LIBERO-90.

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

# Multi-GPU 24 GB (8x24G full-BF16 FSDP LoRA, or 4x24G FSDP-QLoRA with --precision nf4 --grad-accum-steps 4):
torchrun --nproc_per_node=8 -m async_rua.tools.train_qlora_v3 \
  --official-sft --precision bf16 --optim adamw \
  --model "$BASE" --dataset "$SFT/train.jsonl" --val-dataset "$SFT/validation.jsonl" \
  --output "$OUT/adapter" --grad-accum-steps 2 --epochs 3 --eval-every-epochs 0.5 --lr 8e-5

$PY -m async_rua.tools.merge_lora_fp8 --base "$BASE" --adapter "$OUT/adapter/best" \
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
