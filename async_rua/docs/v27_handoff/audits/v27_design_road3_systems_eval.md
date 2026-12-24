# Async-RUA v2.7 — Independent Architecture & Root-Cause Audit

**Road 3 — Astra | Audited HEAD `bdc73b2` | Branch `feat/async-pipeline`**

## Executive verdict

**Establish a frozen-checkpoint v2.6.1 runtime baseline before training v2.7.** The evidence supports two independent workstreams.

1. **Runtime and perception** can address unreliable held-object geometry, incomplete scene updates, unsafe descending transfers, ineffective retry accounting, speculative completion, and evaluation contamination.
2. **Data and SFT** must address incorrect instance selection, inconsistent transfer representations, geometric offsets, multi-object progress tracking, and recovery behavior that is insufficiently represented by the current training distribution.

The strongest new finding is a substantial mismatch between training and runtime state representation. **3,685 of 4,185 supervised training turns containing `holding=1` include a `held` object row. None of the 43 corresponding G2 inference requests do.** This is a concrete compatibility problem worth testing before changing model weights.

No success-rate improvement is claimed without a controlled rerun.

This audit was strictly read-only. I inspected code, archived predictions, episode timelines, and training packs, and performed in-memory statistical analysis. No repository files were changed, no simulations or training jobs were launched, and both designated untracked directories have zero tracked files.

---

# 1. Evidence-Backed Root-Cause & Baseline Findings

## 1.1 Evidence references and reproducibility

Paths below are relative to `async_rua/`. The following aliases identify the actual archived evidence.

| Alias | Directory |
|---|---|
| `E` | `artifacts/evals/v2.6/` |
| `F` | `E/g0_frozen/20261223-120131_93ff9d3/` |
| `D` | `E/g0_diag/20261223-120527_93ff9d3/` |
| `C0` | `E/g2_core10/20261223-162305_93ff9d3/` |
| `C12` | `E/g2_core10/20261223-170008_93ff9d3/` |
| `L` | `E/libero_10_full/20261223-162530_93ff9d3/` |
| `G` | `E/g3_faults/20261223-170445_93ff9d3/` |
| `W` | `E/3w_staged/20261223-181744_6856fde/` |
| `S` | `artifacts/v3_official_pro_sft_v26/` |

Timeline references use the unique numeric filename suffix. For example, `C12/records/*3391712016907999.jsonl:156` identifies `libero_object_t1_async_m2_3391712016907999.jsonl`, line 156.

I independently verified the training and validation SHA-256 digests against `S/manifest.json:56,82`. The training file contains 2,808 packs from 689 episodes. Validation contains 124 packs from 119 episodes.

The live intersection of training and frozen validation initial-state hashes is zero. Training episode IDs, task IDs, and supervised prefix digests also have zero intersection with the archived G0 predictions.

**Reproducibility qualification.** Both core runs record `git_dirty=true`, `contamination.flag="unchecked"` and `allow_foreign_gpu=true`. The final 3W archive records dirty `6856fde`. Its exact source contents cannot be reconstructed from that commit identifier alone.

Evidence: `C0/run_meta.json:12-29`, `C12/run_meta.json:12-29`, `W/run_meta.json:8-21`.

## 1.2 Reconstructed empirical baseline

I aggregated the original result rows and their referenced timelines.

| Metric | Core seed 0 | Core seeds 1–2 | Core combined | LIBERO-10 full |
|---|---:|---:|---:|---:|
| Success | 5/10 | 7/20 | **12/30** | **2/10** |
| Flushes | 9 | 19 | 28 | 51 |
| L2 recovered / attempts | 1/2 | 4/6 | 5/8 | 23/28 |
| `episode_over` exits | 3 | 11 | 14 | 7 |
| `done_settled` failures | 2 | 2 | 4 | 1 |
| Policy TTFA P90 | 1.237 s | 1.613 s | 1.613 s | 1.626 s |
| E2E TTFA P90 | 2.256 s | 3.133 s | 3.071 s | 2.588 s |
| Duration-weighted overlap | .547 | .535 | **.538** | **.405** |
| Successful episodes ending with `holding=true` | 3 | 2 | **5/12** | **2/2** |

Sources: `C0/results.jsonl:1-10`, `C12/results.jsonl:1-20`, `L/results.jsonl:1-10`, and the corresponding `episode_end` events.

Three distinctions matter.

- The reported seed-0 overlap of `.557` is the arithmetic mean of episode ratios. The official gate correctly computes `.546871` using total overlapped and consumed inference durations. See `C0/gate.json:4-8` and `tools/eval_gates_v3.py:365-385`.
- The four `horizon_or_timeout` labels are a subset of **14 core `episode_over` failures**. Earlier failures take precedence in the attribution hierarchy.
- A LIBERO goal can become true during an unfinished transfer. This complicates interpretation of successful episodes as evidence of robust release or stable placement.

The official LIBERO predicate must remain authoritative. A separate physical-completion measurement is needed for engineering diagnosis.

---

## 1.3 G0 failure is predominantly grounding and action semantics

The frozen evaluation confirms strong syntax and weak geometric consistency.

| Frozen metric | Observed | Existing gate |
|---|---:|---:|
| Parse validity | 100% | ≥99.5% |
| First primitive | 92.90% | ≥90% |
| Object identity | 468/608 = 76.97% | ≥90% |
| Reference accuracy | 410/632 = 64.87% | ≥82% |
| Strict reference accuracy | 58.54% | Diagnostic |
| Bound coverage | 752/790 = 95.19% | ≥90% |
| Bound contact median | 0.90 cm | ≤1.5 cm |
| Bound contact P90 | **31.57 cm** | Diagnostic |
| Overall bound P90 | **17.80 cm** | ≤4.5 cm |

Evidence: `F/gate.json:5-30`, `E/audit_g0.txt:2-18`, `tools/eval_gates_v3.py:31-43`.

### A. Duplicate labels are the principal instance-selection weakness

- Unique labels yield 330/358 correct IDs, or 92.2%.
- Duplicate labels yield 138/250, or 55.2%.
- Duplicate-label grasps yield 56/92 correct IDs.
- Unique-label grasps yield 51/51.
- Of 54 same-label ID substitutions, 52 exceed 4.5 cm horizontally.

Evidence: `E/G0_analysis_zh.md:32-36`, `E/audit_g0.txt:37-42`.

The failure is visible in both offline and online data.

`F/g0_predictions.jsonl:7` contains a cream-cheese example where the reference approach and grasp target `o3`, but both predictions choose `o2`.

`C12/records/*3391712016907999.jsonl:2,40` contains four objects labeled cream cheese. The model selects `o3`. The execution subsequently reports a successful grasp, which establishes gripper closure around something but does not establish instance correctness.

The perception daemon deliberately avoids assuming that instruction-derived labels imply one object per label. The registry already uses positional, color, label and temporal association, with additional reassociation and duplicate suppression mechanisms.

Evidence:

- `perception_daemon/daemon.py:196-209,525-532`
- `perception_daemon/object_registry.py:238-265,277-297,321-373`
- `perception_daemon/object_registry.py:655-714`

**Conclusion:** Hard-capping every instruction label to one instance would destroy legitimate duplicate-object tasks. v2.7 needs evidence-based association and training examples that make the intended instance distinguishable.

### B. `libero_10_t6` contributes disproportionate error, but cannot explain the geometry tail

The four t6 task variants account for 72/140 frozen object errors. In 47 cases, the annotation uses a mug reference while the prediction uses the plate. Twenty-nine of these exceed 4.5 cm.

Removing t6 from frozen evaluation actually increases bound P90 to **30.90 cm**.

Evidence: `E/audit_g0.txt:21-24,34-38`, `E/G0_analysis_zh.md:38-46`.

This indicates two independent problems.

1. Different reference choices can represent the same intended placement.
2. Some predicted endpoints are physically far from the intended location, regardless of how the reference is expressed.

Even the optimistic archived sensitivity analysis that assigns zero geometric error to every ID substitution leaves P90 at 7.00 cm. Assigning zero error to all reference mismatches still leaves 5.23 cm.

Those are sensitivity calculations, not simulated model improvements.

### C. Rim equivalence and contact median conceal severe physical errors

Forty frozen action pairs receive reference credit through rim-direction equivalence. All 40 exceed 4.5 cm.

The scorer collapses directional rims in `_identity`, while the runtime computes distinct cardinal rim coordinates from the object's dimensions.

Evidence: `tools/eval_gates_v3.py:86-92,254-264`, `perception_daemon/affordance.py:92-103`, `E/G0_analysis_zh.md:42-46`.

The bound contact median of 0.90 cm coexists with a 31.57 cm contact P90. Optimizing the median further would have limited diagnostic value.

### D. The frozen keep score has no positive support

My scan of all 465 frozen prediction rows found:

- 69 positive ground-truth `done` turns, all correctly predicted.
- **Zero ground-truth `keep` turns and zero predicted `keep` turns.**

`_f1()` averages over labels present in the data. Consequently, the frozen `keep_append_f1=1.0` measures successful classification of the non-keep class alone.

Evidence: `tools/eval_gates_v3.py:148-153,249-251`, `F/g0_predictions.jsonl:1-465`.

The diagnostic heartbeat slice provides the meaningful positive evidence for keep behavior.

---

## 1.4 Runtime state and SFT state diverge

### Finding R1 — Held-object information is missing from runtime scene updates

I scanned the masked assistant turns in `S/train.jsonl` and the `inference.started.payload.delta_text` fields in every referenced core, full and G3 timeline.

| Measurement | SFT | Core G2 | Full LIBERO-10 |
|---|---:|---:|---:|
| Supervised turns or inference starts | 8,063 | 146 | 124 |
| Current user delta contains `holding=1` | 4,185 | 43 | 41 |
| Those deltas also contain a `held` scene row | **3,685** | **0** | **0** |
| Deltas containing `valid_ids=` | 0 training packs | 11 | 16 |

The populations differ because runtime includes speculative and aborted requests. The complete absence of runtime `held` rows remains a concrete mismatch.

The implementation explains it.

- Training explicitly refreshes status transitions between held and released objects in `tools/augment_async.py:147-165`.
- The runtime registry uses a held-object proximity heuristic to suppress expected movement, but still writes matched status as `tracked` in `perception_daemon/object_registry.py:425-433,481-496`.
- Prompt deltas refresh objects when position changes by more than 1 cm or when explicitly requested in `context_manager/kv_prompt_v3.py:126-149`.
- `StreamingEngineV3.begin_turn()` does not pass a `refresh` set in `scheduler/streaming_engine.py:601-609`.

A concrete training example is `S/train.jsonl:1`, whose transfer turn identifies `o2 bbq sauce ... held`. In `C12/records/*3391712016907999.jsonl:140`, the transfer delta still contains multiple independently tracked cream-cheese candidates.

**Classification:** Immediate runtime compatibility fix. The v2.6 checkpoint already has substantial exposure to the desired representation.

### Finding R2 — Held-object compensation can be calculated from corrupted geometry

The runtime computes a center-to-TCP XY offset at successful grasp settlement. It accepts offsets up to 8 cm and applies them to `carry`, `place` and `insert` under object-frame placement.

Evidence: `scheduler/streaming_engine.py:297-303,768-780`.

The critical ordering is that the object center is reread from the current registry **after contact**.

#### G3 F0 and F3 forensic comparison

| Observation | F0 | F3 |
|---|---:|---:|
| Initial bowl center XY | (596, 203) mm | (596, 203) mm |
| Settled grasp TCP XY | (551.2, 205.6) mm | (551.4, 205.5) mm |
| Bowl track near closure | (546.5, 188.4) mm | (548.8, 189.2) mm |
| Recorded track displacement | 55.0 mm | 52.7 mm |
| Settled place TCP XY | (716.8, 223.3) mm | (714.5, 222.3) mm |
| Final result | Failure | Failure |

Evidence:

- `G/records/F0_control.jsonl:2,52,77,79,89-104,130,140`
- `G/records/F3_camera_occlusion_recovery.jsonl:2,58,79,85,100-108,130,140`

Using the initial center, F0's expected rim-grasp center-to-TCP offset is approximately `(44.8,-2.6)` mm. Using the immediately preceding track observation gives approximately `(-4.7,-17.2)` mm.

The difference has magnitude **51.6 mm**, calculated from recorded coordinates. F3 gives a comparable difference of approximately **49.2 mm**.

These measurements support a specific failure hypothesis: self-occlusion or track displacement during grasp can corrupt the compensation vector, which then remains in use during transfer.

The actual physical center after release and exact internal compensation vector were not recorded. The reported approximately 6 cm physical placement error therefore remains a user-provided observation with a plausible recorded mechanism.

**Classification:** High-priority runtime fix. Preserve the existing object-frame convention and improve the estimator.

### Finding R3 — The holding bit is an imperfect contact sensor

The LIBERO adapter uses a 4 mm minimum width and clears holding when the fingers close below that threshold.

Evidence: `sim_wallclock/libero_adapter.py:74-75,2440-2450,2628-2634`.

Two contrasting episodes illustrate the limitation.

| Episode | Grasp width | Lift width | Result |
|---|---:|---:|---|
| Spatial t5 seed 0 | 4.5 mm, holding | 3.5 mm, empty | `commit_need_holding`, failure |
| Spatial t1 seed 0 | 7.6 mm, holding | 4.0 mm, empty | Subsequent moves, goal reached |

Evidence:

- `C0/records/*3389400495570932.jsonl:120,179-181,219`
- `C0/records/*3389354206949367.jsonl:113,125,138-147`

The evidence establishes that the reported holding state can disagree with task progress. It does not establish which individual contacts are genuine slips.

A global reduction of the width threshold risks accepting empty grasps. The correct experiment combines width history, commanded closing state, object motion and independent contact evidence where available.

---

## 1.5 Collision and retry failures

### Finding R4 — Basket descent is unsafe under the current generic movement contract

The two failed object-t1 episodes follow nearly identical trajectories.

| Event | Seed 1 | Seed 2 |
|---|---:|---:|
| Requested final descent | `move(o1.center)` | `move(o1.center)` |
| Dispatched target Z | 70.2 mm | 70.2 mm |
| Actual TCP Z at abort | 132.0 mm | 131.3 mm |
| First measured force | **222.17 N** | **242.42 N** |
| Retry force | 60.53 N | 84.02 N |

Evidence:

- `C12/records/*3391712016907999.jsonl:109,139,156,167-177`
- `C12/records/*3391726159331874.jsonl:108,139,156,168-172`

The first descents are blended T1 moves. The controller accepts a geometrically valid point that lies substantially below the collision encountered by the carried assembly.

The seed-0 episode predicts the same final anchor and succeeds while still holding, at TCP height 135.4 mm.

Evidence: `C0/records/*3389424382198584.jsonl:110,118,168,185-188`.

This variability argues for a geometric transfer guard that considers the carried object's dimensions, destination surface and trajectory. A blanket `center → top` substitution would change legitimate tasks and training semantics.

### Finding R5 — SFT explicitly teaches this basket motion

A scan of supervised action lines in the 728 `verified_path` packs, resolving object labels from each initial scene, found the following basket moves immediately followed by release.

| Last basket move before release | Occurrences |
|---|---:|
| `move(oX.top)` | 89 |
| `move(oX.top+offset)` | 89 |
| `move(oX.center)` | **49** |
| `move(oX.center+offset)` | 39 |

Of the 49 plain center moves, 44 have `v25_physics_verified=true`.

Examples:

- `S/train.jsonl:1` uses two basket-top moves followed by release.
- `S/train.jsonl:53` includes both folded placement and a center-relative move.
- `S/train.jsonl:259` explicitly teaches `move(o1.center,yaw=0)` followed by release.

The exporter folds certain vertical transfers into `carry/place`, while others retain generic `move` calls. Object-frame offset compensation is applied to folded placement targets, while generic moves use the original TCP target.

Evidence: `tools/reannotate_v2.py:686-690,736-768`.

The system prompt says to prefer `place` over move followed by release, but successful training demonstrations include both conventions.

**Classification:** Runtime can prevent hazardous execution immediately. SFT is needed to consistently generate the preferred physical semantics.

### Finding R6 — Retry accounting resets on unrelated successful actions

`RetryBudget` is keyed by subgoal and primitive. The streaming engine records an L2 attempt against the active segment, but clears the entire retry state after any successful settlement.

Evidence:

- `flush_guard/epoch_guard_v3.py:51-70`
- `scheduler/streaming_engine.py:492-495,537-544,678-681,764-767`

In LIBERO-10 t2, the model repeatedly issues essentially the same low stove move, changing mainly the preceding hover height.

- Nine L2 aborts.
- Recorded forces include 199.58 N and 276.64 N.
- Earlier higher moves settle successfully between aborts.

Evidence: `L/records/*3389530784293099.jsonl:74,88,96,125,128,176,220,229,284,308,369,417,461`.

The nominal retry budget therefore cannot be assumed to bound repeated hazardous attempts against the same physical subgoal.

Other examples:

| Task | Observed failure mechanism |
|---|---|
| t1 | Five force aborts during repeated attempts at the second object |
| t3 | Four force aborts, including 309.94 N |
| t0, t7 | Failed second-object grasps mixed with collision and binding failures |
| t9 | Five workspace-boundary rejections, one motion failure and two ambiguous binds |

Evidence: `L/records/*3389503222308641.jsonl:236,260,286,319,346`, `L/records/*338955*.jsonl:209,241,288,334`, `L/results.jsonl:1,8,10`, `L/records/*3389708338329701.jsonl:303,311,360,367,375,385,391-392,495-496`.

**Classification:** Runtime retry accounting is immediately repairable. Learning an effective alternative physical strategy requires better data.

---

## 1.6 Multi-object progress and premature completion

### Finding R7 — Completion can be predicted from a pre-release snapshot

All four core `premature_done` episodes had already executed a placement or release.

| Episode | Relevant evidence | Interpretation |
|---|---|---|
| Spatial t2 seed 0 | `C0/records/*3389363908153302.jsonl:186,200,208-211` | Speculative S1 request launched during release subsequently produces done |
| Spatial t3 seed 0 | `C0/records/*3389375307826380.jsonl:201,209,217-218` | Fresh S2 idle request still produces incorrect done |
| Spatial t3 seed 1 | `C12/records/*3391620529157226.jsonl:187,195,203-205` | Fresh S2 idle request still produces incorrect done |
| LIBERO-10 t6 seed 2 | `C12/records/*3391793560421599.jsonl:214,222,224,232-236` | S0 speculative request starts during release and predicts done without post-release images |

The t6 seed-2 request at line 222 explicitly contains `holding=1`, an in-flight release, and zero images.

The current completion guard checks holding and an insert/press exception. It sets a 500 ms settlement timer, then stops the episode if the queue is empty.

Evidence: `scheduler/episode_v3.py:49,147-165,318-333,364-368`.

My SFT scan found **1,228 supervised assistant turns containing `done`, with zero immediately preceding user messages containing `[IN_FLIGHT]`**. The training distribution therefore differs from a runtime context capable of producing speculative completion.

A post-release verification rule addresses two observed cases directly. The two fresh-S2 spatial-t3 cases show that verification alone cannot solve wrong-object selection or incorrect recognition of task completion.

### Finding R8 — t6 often loses the second-object reference after completing the first transfer

In core t6 seed 0:

1. The initial scene identifies `o1` as chocolate pudding, `o2` as plate and `o3` as white mug.
2. The mug is grasped and placed.
3. The model attempts to approach the pudding.
4. The pudding becomes occluded with confidence 0.27.
5. The recovery prompt excludes `o1` from `valid_ids`.
6. The model returns repeatedly to the mug.

Evidence: `C0/records/*3389443625306191.jsonl:2,105,171,177,185-189,202-206,222,237,346,362,380`.

The same pattern occurs in the full-suite t6 run at `L/records/*3389629554319011.jsonl:172,180,188-192,205,219,296,311,328`.

SAM3 runtime binding currently permits minimum confidence 0.30 and maximum geometry age 5 seconds. Ambiguous recovery waits up to 350 ms for a new perception update.

Evidence: `scheduler/episode_v3.py:305-306,370-397`.

The problem combines temporary observation loss, inadequate recovery context and a policy that forgets which subgoal has already been satisfied.

**Classification:** Improve reacquisition and state persistence immediately. Train explicit multi-object continuation and recovery in v2.7.

---

## 1.7 Timing contamination and asynchronous performance

The seeds-1/2 GPU monitor contains 522 samples with mean utilization **97.575%**.

Evidence: `C12/gpu.csv:1-522`.

The archived shared-run logs also contain a foreign PID and dirty preflight reports, including `E/logs/g2_shared.log:151,194`. Those logs concern shared diagnostic launches. The target run's metadata does not independently identify its foreign process, so the precise contribution from that process cannot be recovered from the target archive alone.

Of the four failures classified as `horizon_or_timeout`:

- Spatial t1 seed 2 ends during an unfinished transfer.
- Spatial t3 seed 2, t4 seed 2 and t5 seed 1 first encounter `motor_strain_limit`.

Evidence: `C12/results.jsonl:4,8,10-11`; corresponding timeline approach settlements at lines 65, 63 and 63. The adapter's sustained-strain guard is implemented in `sim_wallclock/libero_adapter.py:1459-1467`.

**A clean GPU rerun is necessary to estimate latency effects. Crediting all four episodes to GPU contention would overstate the evidence.**

The combined core run also reports 55 consumed speculative requests and 25 discarded speculative requests, with approximately 29.64 seconds of accumulated wasted inference time. This is a measurable target for scheduling improvements.

---

## 1.8 G3 and 3W require separate interpretation

### G3 safety passes, full scenario acceptance fails

`G/gate.json:1-20` records:

- L2 recovery 2/2
- Zero stale commands
- Zero ghosts
- Zero false L3 triggers
- `scenarios=false`
- Overall `passed=false`

The archived scenario results confirm F0, F1 and F3 failures. F2, F4, F5 and F6 pass their scenario checks.

Evidence: `G/records/summary.json:129-139,204-205,280-292,429-440,577-589,735-738,880-883,986-989`.

HEAD contains the duplicate-body teleport fix using `near_xyz_m` in `eval/faults/suite.py:129-139` and `sim_wallclock/libero_adapter.py:4095-4099`. I accept the supplied subsequent live F1 verification as external evidence. A new passing F1 archive was not present in the audited v2.6 directory.

There is also an important interpretation issue with L2 recovery. The engine increments recovery after a successful non-read-only segment in the new epoch. F2 records two recovered attempts but eventually fails its grasp at the horizon.

Evidence: `scheduler/streaming_engine.py:747-752`, `G/records/F2_l2_force_spike_recovery.jsonl:34,56,73,120,129`.

This measures resumed actuation. Successful task-level recovery requires a separate metric.

### 3W is a valuable regression control

The final three trials all achieve stage 9, `seal_success=true`, and zero flushes. Groove maximum errors are 1.823, 1.676 and 1.594 mm.

A more precise overlap breakdown is:

| Trial | Phase 2a | Phase 2b |
|---|---:|---:|
| 0 | .8175 | .6985 |
| 1 | .8094 | .6977 |
| 2 | .7850 | .6120 |

Evidence: `W/results.jsonl:1-3`; `W/records/trial_000/summary.json:971,1071,1191-1195`.

The supplied `.785–.817` range applies to Phase 2a. Top-level `overlap_v2` is null, and `W/report.md:5-15` records `passed=null` despite the three successes.

3W runs under `eval_pause_idle`, with different contact dynamics and task coordination. Preserve its successful gentle-seat implementation in `sim_wallclock/fr3_workcell_adapter.py:825-850,886-947` and its regression tests in `tests/test_multi_arm_hal.py:545-609`.

---

# 2. Concrete v2.7 Architecture & Fix Design

## Phase A — Runtime and evaluation quick wins using the frozen v2.6 checkpoint

### A0. Establish a trustworthy measurement baseline

**Files**

- `eval/cli.py`
- `eval/preflight.py`
- `eval/gpu_guard.py`
- `eval/schema.py`
- `eval/runners/libero_serial.py`
- `tools/eval_gates_v3.py`

The individual-suite CLI currently invokes `_run(args, name, {})`, while the explicit realtime preflight inside `_run` applies to the `all` command.

Evidence: `eval/cli.py:290-296,454-458`.

Introduce a shared validation interface:

```python
validate_run_environment(
    spec,
    preflight,
    *,
    checkpoint_sha256,
    runtime_config_sha256,
    serving_config_sha256,
) -> RunEligibility
```

`RunEligibility` should contain:

```python
eligible_for_release: bool
contamination: Literal["clean", "dirty", "unchecked"]
reasons: tuple[str, ...]
```

For official realtime runs:

- Require successful exclusive preflight.
- Enforce one realtime worker.
- Record owned and foreign PIDs throughout the run.
- Hash checkpoint, prompt, runtime configuration and perception configuration.
- Record committed source version and dirty-diff digest.
- Reject mixed clock modes and incomplete telemetry.
- Preserve contaminated results for diagnosis with release eligibility disabled.

The existing `_rollouts()` accepts missing clock information because it checks mismatches only when a mode exists. Tighten this for the new profile.

Evidence: `tools/eval_gates_v3.py:309-329`.

Run an unchanged HEAD control with the original v2.6 FP8 checkpoint. This becomes the reference for all Phase A comparisons.

### A1. Introduce a persistent grasp snapshot and held-object estimate

**Highest-priority execution change.**

**Files**

- `contracts/types_v3.py`
- `scheduler/streaming_engine.py`
- `scheduler/episode_v3.py`
- `perception_daemon/object_registry.py`
- `perception_daemon/affordance.py`
- `context_manager/kv_prompt_v3.py`

Proposed internal state:

```python
@dataclass(frozen=True)
class GraspSnapshot:
    epoch_id: int
    seg_id: str
    track_id: str
    short_id: str
    center_xyz_m: XYZ
    anchor_xyz_m: XYZ
    bbox_xyz_m: XYZ
    registry_version: int
    capture_ns: int
    id_conf: float


@dataclass(frozen=True)
class HeldEstimate:
    track_id: str
    delta_tool_m: XYZ
    confidence: float
    source: str
    acquired_ns: int
```

Capture the last reliable object center and selected anchor at final grasp commit, before contact-induced occlusion. At settlement:

1. Associate the resulting grasp with its committed snapshot.
2. Estimate center-to-TCP displacement from pre-contact geometry and settled TCP.
3. Compare against post-contact perception.
4. Reject inconsistent post-contact measurements from the estimator.
5. Retain a tool-frame offset where orientation changes require rotation.
6. Clear or invalidate the estimate on release, verified loss, reset or incompatible epoch transition.

Important implementation detail: preserve `raw_xyz_m` and perform displacement checks before compensation, consistent with `scheduler/streaming_engine.py:297-314`.

Add a telemetry event:

```python
held_geometry(
    seg_id,
    track_id,
    pre_contact_center_mm,
    post_contact_center_mm,
    settled_tcp_mm,
    selected_delta_mm,
    source,
    confidence,
)
```

Initially keep the existing 80 mm plausibility bound. Any tighter thresholds are proposed experimental parameters and require calibration.

#### Prompt compatibility

Project a `held` status into an episode-local scene view for the successfully associated object. Refresh its row upon grasp, release, loss and identity-confidence transitions.

Use the existing `prepare_delta(..., refresh=...)` interface. Keep the underlying perception registry responsible for observations and association.

This preserves the SFT vocabulary and append-only context design.

**Regression guard:** An uncertain held estimate must never relax `commit_need_holding`, epoch fencing or object identity checks.

### A2. Improve association and reacquisition without deleting genuine duplicates

**Files**

- `perception_daemon/daemon.py`
- `perception_daemon/object_registry.py`
- `perception_daemon/fast_tracker.py`
- `perception_daemon/spatial_graph.py`
- `scheduler/episode_v3.py`
- `scheduler/streaming_engine.py`

Add structured binding diagnostics:

```python
class BindFailureCode(Enum):
    UNKNOWN_ID = ...
    STALE_TRACK = ...
    LOW_ID_CONF = ...
    MISSING_ANCHOR = ...
    GEOMETRY_TOO_OLD = ...
    PIXEL_FRAME_MISSING = ...
    DEPTH_INVALID = ...
    TARGET_MOVED = ...
```

Current `ref_ambiguous` combines all these mechanisms. See `scheduler/streaming_engine.py:169-179,198-224,251-294`.

Suggested interface:

```python
resolve_with_evidence(
    ref,
    state,
    *,
    expected_track_id=None,
) -> BindingResult
```

Return the bound target or a structured failure containing track status, age, confidence, anchor support and candidate IDs. Preserve the existing public flush reason for compatibility.

For persistent association:

- Maintain stable identity through expected near-gripper movement.
- Use mask overlap, appearance, depth consistency and track history to identify redundant detections.
- Preserve distinct candidates when spatially separated.
- Detect workspace-invalid tracks before they become actionable.
- Reacquire the requested object with a targeted keyframe or probe when necessary.
- Require a genuinely refreshed target observation before retrying an ambiguous bind.

Do not globally lower the 0.30 confidence threshold or extend the existing five-second SAM3 geometry age.

The t6 timeline suggests a specific test: after successfully moving the mug, preserve the pending pudding reference across the occlusion and prevent silent substitution with a previously completed mug.

### A3. Add a geometry-aware transfer guard at final dispatch

**Files**

- `scheduler/streaming_engine.py`
- `perception_daemon/affordance.py`
- `sim_wallclock/libero_adapter.py`
- `flush_guard/epoch_guard_v3.py` for integration tests and existing safety interfaces

Proposed interface:

```python
assess_transfer(
    seg: PlanSegment,
    binding: BoundTarget,
    state: RobotState,
    held: HeldEstimate | None,
    destination: SceneObjectV3 | None,
) -> TransferDecision
```

```python
TransferDecision:
    action: Literal[
        "allow",
        "require_unblended",
        "require_observation",
        "reject_replan",
    ]
    clearance_mm: float | None
    reason: str
```

Run the check in both submission paths.

- `_try_blend_next()` at `scheduler/streaming_engine.py:834-858`
- Normal dispatch at `scheduler/streaming_engine.py:948-981`

Otherwise blended commands could bypass the new protection.

For a descending move while holding an object:

1. Estimate destination opening, rim or supporting surface.
2. Estimate the carried object's lowest point relative to TCP.
3. Evaluate swept clearance along the approach and descent.
4. Disable blending near uncertain contact.
5. Reject unsafe or unverifiable descent and request a corrected plan.
6. Preserve explicit tasks involving insertion, articulated contact and other specialized controllers.

First deploy in **shadow mode**, recording decisions while retaining original control. Activate rejection after measuring false positives against successful episodes.

A runtime rewrite from a generic move into `place(...,release=1)` is higher risk because it introduces a release that the policy may not have requested. Keep that separate from the initial implementation.

### A4. Repair retry accounting and classify recovery correctly

**Files**

- `flush_guard/epoch_guard_v3.py`
- `scheduler/streaming_engine.py`
- `eval/attribution.py`

Maintain retry state across unrelated successful segments.

```python
@dataclass(frozen=True)
class RetryKey:
    target_track_id: str
    subgoal_id: str
    operation: str
    contact_region: str
```

Use the existing retry budget with a stable physical subgoal key. Record strategy fingerprints independently so small changes in hover height cannot reset the contact attempt history.

Clear a failed-contact retry budget when:

- The corresponding subgoal achieves verified progress.
- A genuinely different target or operation begins.
- The episode resets.

Successful `look`, `keep`, unrelated lift or hover actions should not clear the previous collision history.

Preserve the existing L2 supervisor, compliant retract, L3 latch and dispatch lock.

Separate telemetry into:

- `l2_actuation_resumed`
- `l2_subgoal_recovered`
- `l2_repeat_contact`
- `l2_exhausted`
- `l2_episode_success`

Existing `l2_recovered` remains available for backward comparison.

### A5. Require valid completion evidence after speculative actions

**Files**

- `scheduler/episode_v3.py`
- `scheduler/streaming_engine.py`
- `context_manager/kv_prompt_v3.py`

Proposed interface:

```python
assess_completion(
    state,
    turn_snapshot,
    last_settled_barrier,
    latest_observation,
    progress,
) -> CompletionDecision
```

Initial conservative rule:

- A speculative `done` generated before the relevant release or placement settles requires a fresh post-settlement observation.
- Preserve the existing holding guard and press-hold exception.
- Trigger at most one targeted S2 verification for an unchanged state.
- If verification still contradicts completion, request bounded recovery and record the contradiction.
- Avoid indefinite verification cycles.

The runtime must not expose LIBERO `check_goal()`, simulator body identity or task-specific ground truth to the policy. `sim_wallclock/libero_adapter.py:4149-4166` explicitly designates goal evaluation for the runner/verifier.

A lightweight episode-local progress record can retain observed grasp/release identities and action outcomes without inventing completed task predicates.

### A6. Improve latency using measured request behavior

**Files**

- `scheduler/streaming_engine.py`
- `scheduler/episode_v3.py`
- `scheduler/vllm_client.py`
- `eval/preflight.py`
- `eval/runners/libero_serial.py`

Priorities:

1. Establish exclusive-GPU measurements.
2. Record per-tier TTFT, completion latency, image encoding time, queue wait, perception age and discarded inference.
3. Preserve successful speculative transfer planning.
4. Suppress speculative requests whose likely output requires post-barrier visual validation.
5. Optimize redundant S2 requests and prefix reuse only after measuring their contribution.

Report both policy TTFA and E2E TTFA. The seed-0 difference between the two P90 values is approximately one second, although percentile subtraction is not an exact estimate of per-episode bootstrap cost.

Avoid changing official horizons, simulation frequency or clock mode to obtain better latency results.

---

## Phase A-Eval — Correct measurement before selecting a new model

### E1. Version the geometry scorer

Keep `profile="v26"` immutable for historical comparison. Add an independent `profile="v27_strict"`.

`tools/eval_gates_v3.py:156-174` currently uses the nearest cached pixel from the same camera regardless of displacement. The normal runtime instead validates camera, frame sequence, bounds and depth consistency.

Evidence: `scheduler/streaming_engine.py:181-228`.

My live diagnostic reconstruction found:

| Pixel measurement | Result |
|---|---:|
| Same-camera action pairs with differing pixels | 48 |
| Differing pairs assigned zero 3D error | **28** |
| Median 2D displacement | 7.28 px |
| P90 2D displacement | 22.47 px |
| Maximum displacement | 67.01 px |
| Predicted pixel references with an exact cached coordinate | **2/52** |

`D/g0_predictions.jsonl:96` demonstrates the 67-pixel case. The target grasp is `(183,193)`, while the prediction is `(184,126,f=19)`.

The latter coordinates and frame number also appear in the system prompt example at `context_manager/kv_prompt_v3.py:21`. Four diagnostic predictions reproduce the coordinates and frame number with `agentview`. This is suggestive of example copying, but causation remains unmeasured.

I also recomputed bound P90 by filtering action pairs whose predicted pixels lack exact cached coordinates.

| Dataset | Legacy bound pairs | Exact-coordinate subset | Subset P90 |
|---|---:|---:|---:|
| Frozen | 752 | 749 | 17.96 cm |
| Diagnostic | 1,751 | 1,701 | 8.74 cm |

This is a filtering sensitivity test. It does not reconstruct missing depth.

Proposed interface:

```python
resolve_pixel(
    ref,
    *,
    frame_manifest,
    pixel_hits,
    mode: Literal["exact", "rgbd", "legacy_nearest"],
) -> PixelResolution
```

Return:

```python
status
camera
frame_seq
native_uv
pixel_distance
xyz_m
depth_source
```

For strict scoring:

- Require exact pixel lookup or actual calibrated RGB-D back-projection.
- Validate camera and frame identity.
- Count unsupported geometry separately.
- Report exact-coordinate coverage and 2D displacement.
- Keep unbound failures in the end-to-end denominator.
- Never silently convert a missing predicted depth into a successful binding.

Extend `eval/datasets/build_geom_sidecar.py` and `tools/augment_async.py:169-184` to store frame provenance, native/sent sizes, calibration identity and available depth evidence.

The current sidecar key contains camera and coordinates but omits frame identity.

### E2. Separate symbolic, geometric and executable correctness

Retain existing object and reference gates. Add:

| Metric | Purpose |
|---|---|
| `ref_obj_acc_unique` | Unique-instance control |
| `ref_obj_acc_duplicate` | Duplicate-instance grounding |
| `grasp_instance_acc` | Correct object at grasp |
| `ref_acc_strict` | Directional anchor correctness |
| `terminal_xyz_error_cm` | End-of-transfer geometry |
| `contact_p90_cm` | Contact-specific geometric tail |
| `action_count_exact` | Missing and surplus actions |
| `executable_plan_rate` | Binding and precondition validity |
| `geom_success_at_4_5cm` | Correctly bound geometry over all expected geometric actions |
| `episode_macro_ref_acc` | Reduced weighting of long episodes |

Symbolic scoring currently aligns by action position and ignores extra predictions after the reference sequence ends. I found six surplus predicted action lines in diagnostic evaluation.

Evidence: `tools/eval_gates_v3.py:254-276`.

Retain ordinal scoring for historical comparison. Add a secondary transfer-level alignment based on grasp, release and destination roles. Alternative anchors may earn task-level geometric credit when their resulting physical endpoint is equivalent.

### E3. Fix diagnostic slice reporting

The current `px_missing_target` counter executes before the `diagnostic_turn` filter.

Evidence: `eval/runners/g0_offline.py:181-220`.

My direct count gives:

| Population | Emitted pixel references |
|---|---:|
| All eligible pixel-supervised turns | 23/31 = 74.2% |
| Diagnostic-marked eligible turns | **10/12 = 83.3%** |
| Other eligible turns | 13/19 = 68.4% |

The existing 23/31 should remain a historical metric. Renaming these two populations explicitly avoids retroactively declaring the original gate passed.

Other weaknesses:

- `probe_missing_target` checks whether any probe appears, regardless of target validity.
- `l2_replan_retry` checks strategy differences and object identity without executing the retry.
- `dispatch_rejected_recovery` checks broad syntactic bounds.
- `premature_done_guard` can earn credit through any non-done response, including an ineffective response.

Evidence: `eval/runners/g0_offline.py:166-220`.

Add corrective-action validity, target correctness, bindability and replay success as secondary measurements.

Keep empty-support metrics null. Report positive and negative class support for keep and done.

### E4. Replace single-label causal inference with an evidence chain

`eval/attribution.py:140-158` applies a fixed priority order. It classifies any unsuccessful `done_settled` as premature completion, and any successful release following a grasp can contribute to placement-offset attribution.

Two further weaknesses are visible in the implementation.

- A `bind_failed` event followed by its corresponding flush can increment the same reason twice. See `C12/records/*3391561523389878.jsonl:74-75`.
- The attribution fallback can count a successful readonly settlement as L2 recovery. The runtime excludes readonly actions. Compare `eval/attribution.py:120-124` and `scheduler/streaming_engine.py:748-752`.

Proposed output:

```python
FailureEvidence(
    legacy_primary,
    first_fault,
    terminal_reason,
    contributing_causes,
    event_refs,
    confidence,
    recovery_outcome,
)
```

Deduplicate lifecycle and flush events by epoch, segment ID and causal relationship. Preserve the original taxonomy for trend reporting.

Example for LIBERO-10 t9:

```text
first_fault       workspace_boundary_breach
contributing      repeated invalid target, ambiguous binding
terminal_reason   episode_over
legacy_primary    ref_ambiguous_drift
```

Reserve definitive wrong-instance and physical-placement labels for episodes with supporting object identity or pose evidence. Otherwise record hypotheses explicitly.

---

## Phase B — v2.7 Data, Prompt and SFT

Phase B should use the stabilized Phase A runtime as its data-generation and replay environment.

### B1. Correct the training-state distribution

**Files**

- `tools/augment_async.py`
- `tools/export_official.py`
- `tools/reannotate_v2.py`
- `context_manager/kv_prompt_v3.py`

Create a shared runtime/training state serializer:

```python
render_execution_delta(
    scene,
    robot_state,
    queue,
    *,
    held_estimate,
    frame_manifest,
    refresh_ids,
    recovery_evidence,
) -> ExecutionDelta
```

Training and runtime must agree on:

- Held-object status.
- Valid IDs and confidence transitions.
- Object-frame compensation.
- Current and predicted TCP.
- Image camera order and frame sequences.
- Conditional versus settled actions.
- Post-release visual evidence.

The current exporter applies a reproducible rigid calibration jitter of approximately 3/3/2 mm standard deviation to augmented training views. It does not reproduce every observed online association failure.

Evidence: `tools/export_official.py:433-454,832-843,880`.

Add train-only perturbations based on measured failure mechanisms:

- Temporary target disappearance.
- Duplicate detections and candidate relabeling.
- Confidence decay across the binding threshold.
- Occlusion during gripper closure.
- Delayed keyframes.
- Newly detected distractors after a successful transfer.
- Mobile scene updates while speculative inference is in flight.

Avoid arbitrary noise that makes the correct answer impossible to infer.

### B2. Build instance-grounding supervision

Primary objective: improve duplicate-label grasp selection without degrading unique-label accuracy.

Proposed additions:

1. **ID permutation pairs.** Remap object IDs consistently across scene tables, histories, relations, actions and geometric sidecars.
2. **Spatial contrast pairs.** Change the requested target relation while retaining the same visible candidate set.
3. **Detector ambiguity examples.** Teach observation or probe behavior when the target cannot be distinguished reliably.
4. **Target-specific role supervision.** Separate the picked object, supporting object, destination and reference landmark.
5. **Contact consistency.** Keep approach and grasp associated with the same intended track unless the new evidence explicitly changes the target.

The current training set already contains duplicate labels. In my supervised `verified_path` scan, 565 of 767 resolvable object-ID grasps involve repeated labels in the initial scene.

The required improvement is the quality and contrastiveness of that supervision, together with better runtime observations.

### B3. Canonicalize transfers with physics replay

**Files**

- `tools/reannotate_v2.py`
- `tools/replay_official.py`
- `tools/export_official.py`
- `tools/official_corrections.py`

Introduce an intermediate representation used by the exporter:

```python
TransferIntent(
    grasp_track,
    destination_track,
    destination_role,
    tcp_target_m,
    object_target_m,
    clearance_m,
    release_height_m,
    orientation,
    release_required,
)
```

Prefer folded `carry/place` when the physical transfer can be represented faithfully. Preserve generic moves for genuine TCP-relative motion, articulated manipulation and orientation-sensitive paths.

Requirements:

- Derive release height from measured geometry.
- Check held-object compensation exactly once.
- Replay transformed trajectories.
- Reject examples that introduce excessive force, invalid workspace endpoints or incorrect instance placement.
- Compare post-release object pose and task predicates during teacher verification.
- Preserve original trajectories and conversion provenance.

The dataset manifest reports 795 retained v2.5-style episodes but 582 flagged as physics verified. My training-pack scan found 504 of 728 `verified_path` packs with `v25_physics_verified=true`.

Evidence: `S/manifest.json:110-121`.

These flags are distinct from parent demonstration verification. v2.7 should explicitly report replay coverage for newly transformed trajectories.

### B4. Add physically grounded recovery and completion examples

Current training coverage includes 299 premature-done guards, 233 L2 retries, 79 grasp-miss retries, 191 probes and 49 pixel-missing packs.

Evidence: `S/manifest.json:40-54,139-163`.

The implementation reveals gaps:

- A1 contains 37 continuation examples.
- A2 and A3 contain 149 and 113 synthetic examples respectively.
- All 262 A2/A3 corrective turns use S0.
- The displaced scene has no actual replacement images.
- L2 retry generation is centered on an anchored grasp and alternative regrasp.

Evidence: `tools/augment_async.py:510-541,640-714`; representative packs `S/train.jsonl:2,6,29,63`.

Add new train-only families:

| Augmentation | Intended behavior |
|---|---|
| `post_release_verify` | Recognize whether the released object actually reached its intended support |
| `speculative_done_guard` | Avoid unconditional completion during an in-flight barrier |
| `second_object_reacquire` | Preserve the remaining subgoal after temporary occlusion |
| `held_transfer_collision` | Change destination clearance and contact strategy following a transfer abort |
| `rim_slip_after_lift` | Distinguish an unstable grasp from a confirmed empty gripper |
| `workspace_rejection_recovery` | Reobserve or choose a reachable alternative reference |
| `articulated_contact_retry` | Change the actual interaction endpoint or primitive after failed contact |

A training example involving moved objects and S2 images must use images consistent with those moved objects.

### B5. Pixel grounding and prompt changes

The current training generator can synthesize sequence numbers and explicitly append `imgs=[agentview:...]` to the prompt. It sometimes reuses the initial agentview for later RPCs.

Evidence: `tools/augment_async.py:154-156,464-489`, `S/train.jsonl:97`.

Runtime stores frame sequences in the turn and resolves omitted frame numbers internally, but does not serialize that same image manifest in the prompt.

Evidence: `scheduler/episode_v3.py:96-105,380-400`, `scheduler/streaming_engine.py:594-609,663-667`.

Recommended changes:

- Remove the fixed numeric `184,126,f=19` example from the system prompt.
- Use consistent image and frame identification.
- Teach omitted-frame references only when a current image exists for that camera.
- Teach explicit sequence references using genuine transmitted frames.
- Include near-miss, wrong-camera, invalid-depth and unsupported-frame examples.
- Prefer probe or fresh observation when geometry cannot be recovered.

Prompt changes can first be tested on the frozen checkpoint. Retraining is appropriate when the new state representation or behavioral convention requires learned adaptation.

### B6. Training strategy

Retain the existing model architecture, Action-Line grammar and QLoRA pipeline for the initial v2.7 candidate.

`tools/train_qlora_v3.py:123-137,593-602,892` already supports assistant-turn loss masks.

Recommended first experiments:

| Candidate | Change |
|---|---|
| B0 | v2.6 checkpoint on accepted v2.6.1 runtime |
| B1 | B0 with revised prompt and consistent state serialization, no retraining |
| B2 | Fresh adapter with corrected grounding and canonical transfer data |
| B3 | B2 plus physical recovery and speculative completion supervision |

Preserve the 78 extra 3W training packs and their verified provenance from `S/manifest.json:104-109`.

**Proposed initial augmentation allocation, unmeasured:** devote approximately 40% of newly generated corrective examples to instance grounding, 25% to transfer geometry, 25% to recovery and completion, and 10% to pixel grounding. Tune these proportions using a separate train-side development set.

Do not use frozen G0 examples, diagnostic counterfactual parents, or cross-family variants of held-out tasks for training or model selection.

---

# 3. Risks, Trade-Offs, and Verification / DoD Checklist

## 3.1 Runtime versus SFT ownership

| Failure mechanism | Runtime-only intervention | SFT requirement | Priority |
|---|---|---|---|
| GPU contamination | Exclusive enforcement and monitoring | None | P0 |
| Scorer pixel fallback | Strict geometry provenance | None for scorer | P0 |
| Missing held-object rows | Restore compatible scene updates | Optional adaptation | P0 |
| Corrupted rim compensation | Pre-contact snapshot and robust estimator | Reannotate if conventions change | P0 |
| Unsafe basket descent | Geometric clearance guard | Canonical transfer generation | P0 |
| Retry loops | Persistent subgoal retry state | Better recovery strategy | P0 |
| Speculative done | Post-barrier verification | Conditional completion examples | P0 |
| Duplicate instance selection | Better association and reacquisition | Contrastive grounding | P1 |
| Multi-object continuation | Persistent progress evidence | Multi-stage continuation supervision | P1 |
| Directional rim and offset errors | Better anchor estimates | Corrected action targets | P1 |
| Thin-rim contact loss | Holding estimator calibration | Slip and recovery examples | P1 |
| Articulated contact failures | Guard and reachable-target validation | Verified task-specific skills | P1 |

A single episode can involve several rows. Their potential success gains cannot be added together.

## 3.2 Proposed execution order

| Stage | Change | Required comparison |
|---|---|---|
| A0 | Reproducibility and measurement | Original checkpoint, unchanged execution |
| A1 | Held geometry and compatible scene refresh | A0 versus A1 |
| A2 | Association and targeted recovery | A1 versus A1+A2 |
| A3 | Transfer guard in shadow mode, then active | False-positive audit and force comparison |
| A4 | Persistent retry accounting | Repeated-contact and G3 comparison |
| A5 | Completion verification | Premature exits and added latency |
| A6 | Scheduling optimization | Clean TTFA, overlap and wasted inference |
| B1 | Prompt and serializer experiment | Frozen-checkpoint paired comparison |
| B2–B3 | Data and SFT | Accepted runtime, fixed serving configuration |

Keep runtime components independently switchable. Reject changes that improve a narrow diagnostic by weakening a safety condition.

## 3.3 Proposed acceptance gates

The existing G0/G2/G3 thresholds below are preserved. Additional thresholds are **proposed engineering targets, not measured forecasts**.

### Gate A — v2.6.1 runtime baseline

- [ ] Reproduce original v2.6 checkpoint results under exclusive realtime conditions.
- [ ] Complete the same 30 core task-seed combinations.
- [ ] Complete all 10 LIBERO-10 tasks on seed 0.
- [ ] Record all failed and successful episodes, including force, binding and compatibility telemetry.
- [ ] Preserve original clock, official horizons and task predicates.
- [ ] Confirm zero stale commands and ghosts.
- [ ] Confirm no regression in the four existing runtime G3 safety metrics.
- [ ] Eliminate repeated same-contact retries beyond the configured budget.
- [ ] Demonstrate zero uncontrolled below-clearance descents in the targeted basket regression cases.
- [ ] Demonstrate a net improvement against the clean paired control, without attributing historical GPU contamination to the runtime changes.

**Proposed promotion target:** at least 18/30 core successes and 4/10 full-suite successes, subject to the safety and regression conditions above. These are interim development targets.

### Gate B — G0 frozen and diagnostic

| Metric | v2.7 acceptance |
|---|---:|
| Frozen parse validity | ≥99.5% |
| Frozen output-token P50 | ≤38 |
| Frozen first primitive | ≥90% |
| Frozen object identity | ≥90% |
| Frozen reference accuracy | ≥82% |
| Frozen done F1 | ≥90% |
| Frozen bound coverage | ≥90% |
| Frozen bound contact median | ≤1.5 cm |
| Frozen bound P90 | ≤4.5 cm |
| Frozen sentinel rate | ≤12% |
| Frozen Python escape | ≤2% |
| Duplicate-label object accuracy | Proposed ≥85% |
| Unique-label object accuracy | Proposed ≥92% |
| Diagnostic slices | 7/7 under historical definitions |
| Pixel emission | At least 24/31 on unchanged diagnostic population |

For fixed frozen denominators, reaching the original gates requires at least 80 additional correct object decisions, 109 additional correct reference decisions, and 156 fewer over-threshold bound pairs.

The categories overlap.

The six current passing diagnostic slices must retain their existing targets.

Evidence: `D/g0_report.json:568-643`.

Strict-profile pixel and executable-geometry metrics should initially be reported alongside historical scores. Establish the strict-profile baseline before choosing additional numerical release thresholds.

### Gate C — G2 realtime

Existing official thresholds from `tools/eval_gates_v3.py:388-400`:

- [ ] Overall success ≥75%, requiring at least **23/30** core episodes.
- [ ] Duration-weighted overlap ≥0.65.
- [ ] Policy TTFA P90 ≤1.3 seconds.
- [ ] Explicitly report E2E TTFA P90.
- [ ] Report seen and unseen-frozen results independently.
- [ ] Proposed minimum 11/15 for each core subgroup.
- [ ] Record force exceedances per episode, repeated L2 contacts and unresolved transfers.
- [ ] Preserve separate full LIBERO-10 reporting.

For a separate long-horizon development target, I recommend 5/10 on the full suite before broader testing. Retain the published G2 gate if applying official G2 acceptance to that suite.

For release confidence, repeat promising candidates across additional seeds. At 30 episodes, the observed 12/30 success has an approximate 95% Wilson interval of 24.6–57.7%. Small outcome differences require paired analysis and broader replication.

### Gate D — G3 and asynchronous safety

- [ ] Zero ghosts.
- [ ] Zero stale commands.
- [ ] Zero false L3 triggers.
- [ ] Existing L2 recovery ≥80%, with nonzero injected L2 attempts.
- [ ] Targeted F2 recovery remains 2/2 when reproducing the archived two-abort sequence.
- [ ] F1 performs actual displacement of the intended duplicate body, purges queued commands and successfully replans.
- [ ] F4 prevents transport or placement after confirmed loss.
- [ ] F5 preserves prompt abort latency below the existing 50 ms check.
- [ ] F6 retains all epoch-race and L3-latching checks.
- [ ] F0 and F3 reach their genuine task goals.
- [ ] Require all seven scenario checks for full G3 acceptance.

Evidence: `eval/faults/suite.py:206-266,411-415`, `tools/eval_gates_v3.py:403-416`.

The existing four safety counters and full G3 verdict should be displayed separately.

### Gate E — 3W regression

- [ ] Three of three staged trials succeed.
- [ ] Every trial reaches stage 9.
- [ ] Every trial has `seal_success=true`.
- [ ] Every trial has zero flushes.
- [ ] Proposed groove maximum error ≤2.0 mm per trial.
- [ ] Report Phase 2a and 2b overlap independently.
- [ ] Preserve gentle-seat alignment verification and settle-before-release behavior.
- [ ] Preserve the specialized insert/press-hold completion exception.
- [ ] Run the existing multi-arm safety and misalignment tests.

Add explicit 3W gate computation in `eval/cli.py` or a dedicated evaluator. The current runner produces useful outcome measurements without a definitive pass/fail gate.

Scope LIBERO-specific policies with an explicit runtime configuration. Avoid shared default behavior changes that could alter FR3 execution.

## 3.4 Required automated regression coverage

| Test file | Proposed cases |
|---|---|
| `tests/test_eval_g0_geometry.py` | 67-pixel mismatch, wrong frame, missing depth, directional rim, unsupported geometry |
| `tests/test_eval_framework.py` | Empty positive support, missing clock, dirty-run eligibility, duplicate episode keys |
| `tests/test_eval_telemetry_v3.py` | Held snapshot provenance, compensated/raw coordinates, guard reasons |
| `tests/test_eval_runners_and_g3.py` | F1 duplicate-body identity, injected versus failed injection, full scenario verdict |
| `tests/test_perception_v15.py` | Same-label distinct objects, grip occlusion, stale reappearance, target reassociation |
| `tests/test_safety_flush.py` | Retry persistence, blended guard enforcement, no epoch bypass |
| `tests/test_official_export.py` | Held-row transitions, geometry provenance, duplicate-ID permutations, supervised corrective turns |
| `tests/test_multi_arm_hal.py` | Existing gentle-seat, misalignment abort and release-settlement regressions |

New tests should live in tracked test modules. The experimental 3W directory and `examples/mujoco/` should remain untracked.

## 3.5 Principal risks

| Risk | Mitigation |
|---|---|
| Corrupted pre-contact geometry | Compare multiple observations, track uncertainty, retain fallback |
| False holding estimates | Separate identity confidence from physical holding, preserve safety checks |
| Transfer guard blocks valid insertion | Scope by operation and backend, shadow-evaluate before enforcement |
| Verification consumes remaining horizon | Bound review attempts and measure added latency |
| Retry restrictions prevent legitimate recovery | Reset on verified progress or materially different subgoal |
| Additional scene tokens degrade TTFA | Refresh changed state selectively, measure token distribution |
| SFT degrades existing recovery slices | Preserve replayable v2.6 corrective data and evaluate every slice |
| Frozen-set overfitting | Train-side development split, locked final evaluation, additional independent tasks |
| Better goal rate masks unstable releases | Report task success and physical completion separately |
| Shared runtime changes regress 3W | Backend-scoped configuration and mandatory staged regression |

---

# 4. Key Disagreements / Open Decisions Requiring User Approval

1. **Release sequence.**  
   **Recommended:** establish v2.6.1 with the original checkpoint, then train v2.7. The alternative is simultaneous runtime and SFT development, which makes causal attribution substantially harder.

2. **Motion correction authority.**  
   **Recommended:** allow runtime inspection, rejection, reacquisition and selective blend suppression. Require separate approval for automatic semantic rewriting of `move` into `place` or automatic release.

3. **Geometry gate migration.**  
   **Recommended:** retain `v26` scoring permanently for historical comparison and add `v27_strict` in parallel. Decide whether strict scoring becomes a blocking release gate after measuring its baseline and depth coverage.

4. **Task completion evidence.**  
   **Recommended:** use observed scene and execution history for runtime decisions. Keep simulator goal predicates and exact body identity confined to evaluation and teacher verification.

5. **v2.6.1 promotion criteria.**  
   **Recommended:** adopt the proposed interim 18/30 core and 4/10 full-suite targets, with unchanged safety requirements. Preserve the existing official G2 release thresholds for v2.7.

6. **Training investment.**  
   **Recommended:** prioritize corrected physical replay, duplicate-instance supervision and post-release evidence before increasing total SFT volume. Defer any model-size change, new action grammar or major scheduler redesign until the controlled experiments identify a remaining limitation.

---

**Final assessment:** The v2.6 checkpoint has demonstrated useful Action-Line generation, asynchronous execution and specialized 3W manipulation. Its principal weaknesses are concentrated in object identity, the consistency of observed execution state, transfer geometry and recovery after physical failure. The most informative next experiment is a clean, instrumented v2.6.1 run with persistent held-object geometry, compatible scene updates and bounded safety-aware recovery. That experiment will establish how much of the remaining gap genuinely requires v2.7 training.