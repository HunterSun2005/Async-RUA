# Async-RUA v2.7 Root-Cause Audit & Architecture Design (Road 2 — Perception, Tracking, Binding & Runtime Execution)

**Auditor:** `v27-neon` (Road 2 — Neon XHigh)  
**Target Repo & Baseline:** `/data0/sht/Fast-RUA`, branch `feat/async-pipeline`, HEAD `bdc73b2` (LIBERO v2.6 evals executed on `93ff9d3`; post-`93ff9d3` commits `6856fde` and `bdc73b2` audited for parity)  
**Scope:** Strictly read-only audit of perception, fast tracking, `LateBinder`/affordance geometry, LIBERO runtime execution, and `wallclock_realtime` latency/budget.  
**Conventions:** All runtime figures and `file:line` citations are measured directly from repository source and `async_rua/artifacts/evals/v2.6/` records. Any unmeasured projection or target impact is explicitly marked `[ESTIMATE]`.

---

## 1. Evidence-Backed Root-Cause & Baseline Findings

### 1.1 Verified v2.6 Baseline & Post-`93ff9d3` Delta

| Eval Suite | Run ID (Commit) | Pass Rate | Key Runtime & Latency Metrics | Dominant Failure Modes |
|---|---|---|---|---|
| `g0_frozen` | `20261223-120131_93ff9d3` | 6/7 `g0_diag` PASS; 3 G0 gates FAIL | `parse=100%`, `geom_err_bound_contact_median=0.90 cm` | `ref_obj_acc=77.0%`, `ref_acc=64.9%`, `geom_err_bound_p90=17.80 cm` |
| `g2_core10` (seed 0) | `20261223-162305_93ff9d3` | **5/10 (50.0%)** | `overlap_v2=0.547`, `policy_ttfa_p90=1.237 s` (PASS), `tick_ms` p50/p90/max = `1220 / 2335 / 3519 ms` | `premature_done`, `ref_ambiguous_drift`, `grasp_miss_or_slip`, `l2_collision` |
| `g2_core10` (seeds 1–2) | `20261223-170008_93ff9d3` | **7/20 (35.0%)** | `overlap_v2=0.535`, `policy_ttfa_p90=1.613 s` (FAIL — foreign GPU 0 PID `2540666` using `3368 MB`, per `logs/queue_preflight.json`), `tick_ms` p50/p90/max = `1627 / 3050 / 3798 ms` | `horizon_or_timeout` ×4, `l2_collision` ×3 (`object_t1`), `premature_done` ×3, `ref_ambiguous_drift` ×2, `grasp_miss_or_slip` ×2, `placement_offset` ×1 |
| `libero_10_full` (seed 0) | `20261223-162530_93ff9d3` | **2/10 (20.0%)** (`t5`, `t8`) | **51 flushes**, `overlap_v2=0.405`, `policy_ttfa_p90=1.626 s`, `tick_ms` p50/p90/max = `1956 / 2951 / 4858 ms` | `l2_collision_unrecovered` ×3 (`t1/t2/t3`), `grasp_miss_or_slip` ×2 (`t0/t7`), `ref_ambiguous_drift` ×2 (`t6/t9`), `premature_done` ×1 (`t4`) |
| `g3_faults` | `20261223-170445_93ff9d3` | 4/4 safety gates PASS (`l2_recovery=1.0`, `stale=0`, `ghosts=0`, `l3_false=0`) | F0 & F3 goal FAIL due to **~6 cm plate placement offset** (`o1` at `(740,236)` vs `o3 plate` `(723,172)`) | `held_delta_xy` occlusion corruption at grasp settle (F0/F3); F1 duplicate-body teleport fixed in `6856fde` |
| `3w_staged` | `20261223-181744_6856fde` (+`bdc73b2`) | **3/3 (100%)** Stage 9/9 `seal_success=True` | `groove=1.59–1.82 mm`, `0 flushes` | `bdc73b2` gentle-seat `compliant_insert` & settle-before-release `place_on` (`pre_grip_settle=2`, 2.5 cm soft touchdown @ 0.5× speed) added to `fr3_workcell_adapter.py` **only**, NOT ported to `libero_adapter.py` |

---

### 1.2 Focus Area 1 — Root Causes of `ref_ambiguous` Flush Storms

Across all v2.6 LIBERO timelines (`g2_core10` seeds 0–2, `libero_10_full`, `g3_faults`), **27 `bind_failed` (`ref_ambiguous`) events** were audited (`libero_10_t6`, `libero_10_t9`, `libero_spatial_t0:2:0`, `libero_10_t0/t1/t3/t7/t8`). Five tightly coupled runtime defects form a self-amplifying cascade whenever the arm finishes placing or transiting past a first object:

#### RC1.1: `peak_conf` Clobbering + Occlusion Confidence Floor Below Binding Gate
- **`object_registry.py:481-495` (`_apply_track_metadata`)**: Every matched observation unconditionally executes `tr.peak_conf = float(obs.conf)` instead of `max(tr.peak_conf, obs.conf)`. A single partially occluded frame while the arm passes over a stationary tabletop object destroys its historical confidence.
  - *Live proof (`libero_10_t6` seed 0)*: `o1 chocolate pudding` starts cleanly tracked at `id=0.88`, gets grazed by arm occlusion during mug transport at `t=5.64 s` (`obs.conf=0.37`), overwriting `peak_conf` to `0.37`.
- **`object_registry.py:107, 394-406` (`_mark_missing`) vs `episode_v3.py:305` (`default_min_id_conf`)**:
  - `ObjectRegistry` decays missing tracks as `decayed = tr.peak_conf * exp(-age_ms / tau) - 0.015 * min(3, missed_frames)` down to `min_occluded_conf = 0.20` (`object_registry.py:107`).
  - Meanwhile, `StreamingEngineV3` binds with `default_min_id_conf = 0.30` (`episode_v3.py:305`) and `LateBinder.bind` (`streaming_engine.py:288-292`) raises `BindingError("ref_ambiguous")` whenever `target.id_conf < 0.30` OR `target.geometry_age_ms > 5000.0` (`episode_v3.py:306`).
  - Starting from clobbered `peak_conf=0.37`, just **450–800 ms** of arm occlusion drops `o1` to `id=0.27 < 0.30` (`libero_10_t6` at `t=7.58 s`), triggering `L0_REPLAN ref_ambiguous` even though `stale_timeout_ms=6000` (`runner.py:388`) and `max_geometry_age_ms=5000` (`episode_v3.py:306`) were specifically raised to tolerate multi-second occlusion!

#### RC1.2: Blocking Synchronous SAM3 Keyframes Hold `_tick_lock` for 1.3–4.8 s and Bypass `GpuLease`
- **`daemon.py:1098-1113`**: Every `prev_holding != holding` transition (i.e., **every grasp AND every release**) sets `self._keyframe_requested.set()`. In addition, `episode_v3.py:310` hooks `self.guard.on_flush(lambda event: self.perception.request_keyframe())`.
- When `_keyframe_requested` is set, `daemon.py:1107-1110` sets `urgent = True`, invalidates any in-flight async keyframe, and runs SAM3 **synchronously inside `with self._tick_lock:` (`daemon.py:1027`)**.
- **`gpu_lease.py:39-49`**: `may_submit(urgent=True)` **bypasses `GpuLease` admission control** (`if not urgent and ...`). Thus every grasp/release/flush SAM3 call fires directly on top of vLLM's post-barrier or recovery prefill/decode on GPU 0!
- **Measured SAM3 server latency (`logs/sam3_fast_18301.log` vs `logs/sam3_g2_direct.log`)**:
  - Uncontended (`/image` p50/p90 = `123 / 162 ms`; `/segment_batch` p50/p90 = `287 / 372 ms`, scaling strongly with text count: 2 texts = `128 ms`, 6 texts = `338 ms`).
  - Under GPU 0 contention (`sam3_g2_direct.log`): `/segment_batch` explodes to **p90 = `1029–1325 ms`, max = `1786 ms`**.
  - Because `daemon.py:1155-1180` segments **both `agentview` and `wrist`** on every keyframe, and `Sam3Segmenter` (`segmenters.py:1635-1652`) runs **two batches per view** (direct prompts + `_VISUAL_CONTAINER_FALLBACKS`, 5–8 texts each; wrist view misses most tabletop objects so the fallback batch fires almost every time), synchronous `tick_ms` reaches:
    - `g2_core10` seed 0: p50 `1220 ms`, p90 `2335 ms`, max `3519 ms`
    - `g2_core10` seeds 1–2: p50 `1627 ms`, p90 `3050 ms`, max `3798 ms`
    - `libero_10_full`: p50 `1956 ms`, p90 `2951 ms`, max `4858 ms`
- **Catastrophic secondary failure (`_tick_lock` starvation)**: While blocked for 2–4.8 s inside `_tick_lock`, the 20 Hz `FastMaskTracker3D` loop and `scene_update` publications are completely frozen. Healthy objects age past `max_geometry_age_ms = 5000 ms`: **5/27 `bind_failed` events** had `last_su_age = 5099–6674 ms` (`libero_10_t6:0` `t=24.49 s` `5406 ms`; `libero_10_t6:1` `t=13.44 s` `5598 ms`; `libero_10_t1` `t=17.68 s / 24.17 s` `6674 / 6060 ms`; `libero_10_t8` `t=17.96 s` `5099 ms`).

#### RC1.3: 350 ms Recovery Wait vs 1.5–3.6 s Keyframe Latency Creates a Self-Amplifying Flush Storm
- **`episode_v3.py:370-379`**: After a `ref_ambiguous` flush triggers `request_keyframe()`, the scheduler waits at most **350 ms** (`wait_until = now_ns() + 350_000_000`) for `self.perception.latest_perception_ns` to advance.
- Because a synchronous SAM3 keyframe takes **1.2–3.6 s**, **`21/27 (77.8%)` of all `bind_failed` events** timed out with `su_before_inf = False`!
- At `t_flush + 370–377 ms`, the scheduler fires recovery `S2` vLLM inference using **stale `self.scene`** and **stale `frame_seqs`** (e.g., `libero_10_t6` `wrist:172, agentview:172 -> 173`; `libero_spatial_t0:2:0` `254 -> 254`). That vLLM request immediately collides with the in-flight SAM3 keyframe on GPU 0 (stretching both latencies), plans against the still-occluded/stale object ID, fails `LateBinder.bind` again, triggers another `request_keyframe()`, and repeats **3–5 consecutive flushes** (burning 6–10 s and exhausting the episode horizon).

#### RC1.4: Silent Status/Confidence Decay in Prompt Delta + Discarded Async Keyframe Detections
- **`kv_prompt_v3.py:138-142` (`prepare_delta`)**: Only emits an object row if `obj.short_id in refresh or old is None or math.dist(old, obj.pos_xyz) > 0.01`. A stationary object decaying from `tracked (0.85)` to `occluded (0.27)` has `dist = 0.000 m`, so its degraded status is **never reported to the policy**. In `libero_spatial_t0:2:0`, `o4` silently fell below `0.30` while omitted from the delta, causing the policy to blindly re-emit `o4` 3× in a row.
- **`daemon.py:1387-1435` (`_harvest_keyframe`)**: Harvested async SAM3 keyframes only call `tracker.update_from_keyframe(...)` and **never upsert directly into `ObjectRegistry`**. If a brief occlusion hides the object on the subsequent fast tick (or `FastMaskTracker3D` dropped it after `MAX_MISSES = 6` ticks = 300 ms, `fast_tracker.py:58`), the fresh SAM3 measurement is discarded without refreshing `last_seen_ns` or `conf`.

#### RC1.5: Missing Workspace-Bounds Filter on SAM3 Detections
- `geometry_3d.py` / `daemon.py` ingest 3D back-projected detections without filtering against `LIBERO_WORKSPACE_BOUNDS` (`x in [0.05, 0.90], y in [-0.55, 0.55], z in [-0.05, 0.80]`, `libero_adapter.py:79-86`).
- *Live proofs*:
  - `libero_10_t9`: Initial `S2` scene contains `o1 microwave (22, 0, 20)` and `o2 microwave (-854, 1, 9)` (background wall/countertop ghosts), triggering **4 consecutive `target_out_of_workspace` flushes** (`x=0.022 < 0.05`) + `ref_ambiguous` cascades while the true microwave at `(536, 207, 98)` wasn't discovered until `t=17.59 s`.
  - `libero_10_t3`: 5/10 initial `S2` objects sit at `x ≈ -730 mm`.
  - `libero_10_t2`: `o4/o5 stove` sit at `x ≈ -860 mm`.

---

### 1.3 Focus Area 2 — Placement & Grasp Geometry Accuracy + L2 Collisions

#### RC2.1: Smoking Gun for `G3 F0/F3` ~6 cm Plate Offset — `held_delta_xy` Occlusion Corruption
- **`streaming_engine.py:768-778`**: When `grasp` settles with `is_holding_object=True`, `StreamingEngineV3` computes the object-to-TCP placement compensation offset **at grasp settlement**:
  ```python
  obj = self.binder._object(seg.binding.target_id)
  dx = float(obj.pos_xyz[0]) - float(state.eef_pose[0])
  dy = float(obj.pos_xyz[1]) - float(state.eef_pose[1])
  if math.hypot(dx, dy) <= 0.08:
      self.binder.held_delta_xy = (dx, dy)
  ```
- **Why this fails**: By the time `grasp` finishes descending and closing, the robot arm/wrist directly occludes the rim-grasped bowl in `agentview`. `FastMaskTracker3D` / SAM3 pulls the visible partial mask centroid toward the gripper fingers right before grasp settlement.
- **Controlled A/B Proof on Identical Task & Seed (`libero_spatial_t0`, seed 0)**:
  - Initial unoccluded `S2`: `o1 black bowl = [596, 203, 18] mm`, `o3 plate = [711, 203, 2] mm`. Policy grasps `o1.rim_west` at `eef = [551.2, 205.6, 28.9] mm`. True `held_delta_xy = (+44.8, -2.6) mm`, so true compensated `place(o3.top)` TCP target = `[666, 206] mm`.
  - **PASS (`g2_s0 libero_spatial_t0:0:0`)**: `o1` centroid did NOT jump before grasp settled → `BIND carry(o3.top) = [664.4, 208.5, 5.5] mm` → bowl lands centered on plate, goal reached at `t=7.46 s` (173 steps).
  - **FAIL (`G3 F0_control`)**: 80 ms before grasp settled (`t=4.86 s`), arm occlusion triggered `MOVED track_akita_black_bowl_1 d=55.0 mm -> [546.5, 188.4, 21.7] mm`. `streaming_engine.py:771-774` computed corrupted `held_delta_xy = (-4.7, -17.2) mm` (**50 mm X error + 15 mm Y error**). Result: `BIND carry/place(o3.top) = [717.0, 223.6, 5.5] mm` — a **54.7 mm TCP shift**, landing the bowl at `(740, 236)` vs plate `(704, 175)`.
  - **FAIL (`G3 F3_camera_occlusion_recovery`)**: Identical corruption (`t=4.69 s MOVED d=52.7 mm -> [548.8, 189.2, 23.7] mm`, `BIND carry/place = [714.9, 222.6, 5.5] mm`).

#### RC2.2: Container-Interior `move(basket.center)` Crashes & Missing Runtime Clearance Guard
- In `g2_core10` `object_t1` (3/3 fails or near-fails), `libero_10_t7` (190 N), and `libero_10_t3` (112 N), the policy emits `move(o1.center)` (`z ≈ 70 mm`) or `move(o3.top + (-10, 5, -20))` (`z ≈ 136 mm`) while holding tall objects (`cream cheese` bbox `[35, 54, 134] mm`, `alphabet soup` `[58, 57, 80] mm`) over containers (`basket` bbox `[145, 155, 140] mm`, `top_z ≈ 140–156 mm`).
- **Runtime gap (`streaming_engine.py:299-303`, `libero_adapter.py`, `epoch_guard.py:205-230`)**:
  - `move` (`move_to`, T1) runs with `default_l2_force_limit_n = 14.0 N` (`epoch_guard.py:205`), **zero held-object height clearance check**, and **zero soft-touchdown stop-on-contact mode** when descending into a container.
  - *Live proof (`object_t1`)*: Seed 0 only passed by luck (`env.check_success()` fired mid-descent at `z=135.4 mm` before slamming into `z=73.1 mm`). Seeds 1 & 2 held a taller orientation (`w=53.6 mm`), smashing into the basket floor/rim at **`222.2–242 N`** (`e1→e2`), then retry `move(o1.center + (0,0,40))` at `z=115.6 mm` hit **`60.5 N`** (`e2→e3`).
  - *(Note: Road 1's audit confirmed the SFT root cause — 620 `move(container.center)` turns leaked via transpiler. Even after SFT cleanup, runtime MUST enforce container Z-clearance / soft touchdown as defense-in-depth for unseen objects and OOD recoveries.)*

#### RC2.3: Post-Grasp Idle L2 False-Trip (`libero_10_t0` `t=4.02 s`)
- **`libero_adapter.py:2646-2656`**: `_wrench_6d` is zeroed during active `gripper_close` / `gripper_open` phases to mask finger-squeezing reaction forces.
- The instant `grasp` completes (`_active_exec = None`), the wrench is unmasked while `EpochFlushGuard` simultaneously drops the active L2 limit from `grasp` (`35 N` / `16 N`) to idle `default_l2_force_limit_n = 14.0 N` (`epoch_guard.py:205`).
- *Live proof (`libero_10_t0` `t=4.02 s`)*: 260 ms after grasp settlement, static holding contact reads `25.25 N > 14.0 N` while idle, triggering a completely bogus L2 flush + compliant retract!

#### RC2.4: Grasp Misses, Post-Slip Pre-Open Race, Speculative `release` Drop & Flat-Box Yaw Collisions
1. **Elevated bowl height inflation (`spatial_t5` seeds 0 & 2)**: When `o2 black bowl` sits on an undetected `ramekin`, `geometry_3d.py:677-683` anchors `z_base = table_z`, inflating bowl height to `h = 80 mm` (true `~36 mm`). `affordance.py:94-98` uses `drop_z = min(0.012, 0.25*h) = 12 mm` and `inset_xy = 4 mm`, causing a shallow rim pinch (`w = 4.2–4.6 mm`, barely above `HOLD_MIN_WIDTH_M = 4.0 mm`, `libero_adapter.py:74`) that slips to `3.5 mm` during `lift`.
2. **Simultaneous open + descend after slip (`libero_adapter.py:656, 2248-2250, 3460-3462`)**: When re-grasping after a slip (`not is_holding and width < 0.070`), `need_preopen_before_descend=True` sends `grip_open = 1.0` for **a single 50 ms step concurrently with starting the descent**, without waiting for the fingers to open. The closed fingers collide with the bowl rim on descent.
3. **Unguarded speculative `release` (`libero_spatial_t5:0:0` `t=7.28–8.87 s`)**: Speculative Turn 4 observed `holding=0, width=4 mm` mid-grasp and emitted `release(w=80)` with no precondition checking whether a grasp just succeeded. As soon as `grasp` settled with `holding=1`, the queued `release(w=80)` executed immediately and dropped the bowl.
4. **Flat-box yaw collisions (`libero_10_t1` `o3`, `libero_10_t7` `o4`)**: Flat boxes (`cream cheese` / `butter`, `z ≈ 20 mm`, `bbox ≈ [70, 35, 19] mm` — or `85 × 35 mm` oriented along Y) smashed straight down at **`57–198 N`** (`f_z = +57..+190 N`) 5× in a row because `LateBinder._resolve` (`streaming_engine.py:275-276`) unconditionally discards `obj.grasp_yaw` (`yaw=0` aligns fingers along Y; if the box's long axis exceeds the 80 mm jaw opening along Y, the rigid fingertips impact the box top face).
5. **Occluded support relation miss (`libero_spatial_t3`, `premature_done` ×2)**: `o1 bowl (716, 24, 28)` rests on `o4 cookies box (761, 24, 4)` (`dx = 45 mm`). `spatial_graph.py:124-131` requires `abs(dx) <= ow/2 + 0.025`, but `o1` occludes half of `o4`, shrinking `ow` to `~15–20 mm` and shifting `o4`'s visible centroid away by 45 mm — so `on:o4` is never emitted. The policy picks the wrong bowl, places it cleanly, and calls `done("ok")`.
6. **Free-space `motor_strain_limit` false aborts (`spatial_t4:0:0`, `spatial_t5:1:0`)**: `STRAIN_ABORT_STEPS = 2` (100 ms, `libero_adapter.py:145`) trips during free-space `approach` under transient OSC torque spikes, burning 2–3 s per episode.
7. **50× `_bind()` spam in `_try_blend_next` (`streaming_engine.py:848-851`)**: `_try_blend_next` calls `self._bind(nxt, state)` on line 848 **before** checking `commit_ready(nxt, state)` on line 850. During `lift` after a slip (`spatial_t5`, `goal_t8`), `commit_ready` is false while within the blend window, triggering ~50 redundant `bind_target` evaluations/records in 250 ms.
8. **`bdc73b2` gentle `place_on` missing in `libero_adapter.py:3512-3551`**: Unlike `fr3_workcell_adapter.py` (which achieved 3/3 `3w_staged` via soft 2.5 cm touchdown + `pre_grip_settle=2`), `libero_adapter.py` executes `place_on` as a single constant-speed (`0.12 m/s`) trapezoid and opens immediately on waypoint arrival, amplifying bowl bounce/drift on plates (`spatial_t1`).

---

### 1.4 Focus Area 3 — `wallclock_realtime` 11 s Budget & Latency Decomposition

Official LIBERO step horizons (`harness/src/rua_harness/benches/libero/protocol.py:46`) at 20 Hz (`0.05 s/step`): `libero_spatial = 220 steps (11.0 s)`, `libero_object = 280 (14.0 s)`, `libero_goal = 300 (15.0 s)`, `libero_10 = 520 (26.0 s)`.

#### Measured 11.0 s Wall-Clock Breakdown on `libero_spatial` (N=18 in `g2_core10`)

| Phase / Component | Clean (`g2_s0`) | Contended (`g2_s12`) | Share of 11.0 s | Verified Root Cause (`file:line`) |
|---|---|---|---|---|
| 1. `perception_seed_s` | `0.83 s` (p50) | `1.21–1.77 s` | **7.5–16.1%** | **220-step sim clock is already ticking** during `wait_until_seeded` (`episode_v3.py:281`); runs SAM3 on **both** `agentview` + `wrist` + 2-pass fallback (`daemon.py:1155`, `segmenters.py:1635`). Example: `spatial_t1:2:0` had `seed=1.77 s + post_seed=9.24 s = 11.01 s` (220 steps, 0 flushes, timed out!). |
| 2. `policy_ttfa_s` | `1.07 s` p50 / `1.24 s` p90 | `1.44 s` p50 / `1.61 s` p90 | **9.7–14.6%** | **Turn-1 duplicate image bug (`episode_v3.py:50, 284-285, 381`)** — see RC3.1 below. |
| **Subtotal: `e2e_ttfa_s`** | **`1.88–2.10 s`** | **`2.65–3.33 s`** | **17–30%** | Gone before first arm motion begins. |
| 3. Nominal 5-primitive motion (`approach`, `grasp`, `lift`, `carry`, `place`) | **`5.4–6.8 s`** (p50s: `approach` `1546 ms`, `grasp` `1602 ms`, `lift` `496 ms`, `carry` `1402 ms`, `place` `1246 ms`) | `5.6–7.0 s` | **49–64%** | Conservative speeds (`DEFAULT_CRUISE_SPEED_MPS=0.22` vs harness `ARM_SPEED=0.25` at `arm.py:47`; `grasp=0.14`, `place_on=0.12`, `libero_adapter.py:101,3418,3518`), `ARM_TURN_RAD_S=60 deg/s` (`90 deg = 1.50 s` dominates short `approach`, `:103`), `SETTLE_MAX_STEPS=6` (`300 ms`, `:109`), `gripper_close` `~650–700 ms`. |
| 4. Inter-turn idle gaps | `0.3–1.2 s` | `0.8–2.1 s` | **3–19%** | `DeadlineTrigger(initial_ms=770)` (`streaming_engine.py:47`) underestimates actual vLLM latency (`1281–1673 ms` p50, `1797–2304 ms` p90), firing lookahead too late. |
| **Remaining recovery margin** | **`1.0–2.5 s`** | **`0.0–0.8 s`** | **0–23%** | **Insufficient for even 1 replan+retry (`~4.0–4.5 s`).** |

#### RC3.1: Turn-1 Duplicate Image Train/Eval Mismatch (`episode_v3.py:50`)
- **SFT Training (`v3_official_pro_sft_v26/validation.jsonl`)**: `msg[1]` (`S2` task card) carries **1 image** (`agentview` 384×384); `msg[2]` (Turn 1) is **`S1`** with **1 image** (`wrist` 256×256) → **2 images total**.
- **v2.6 Runtime (`episode_v3.py:50, 284-285, 381`)**: Initializes `self.vision = "S2"` (`:50`). `msg[1]` gets `agentview` 384×384 (`:284`), and Turn 1 (`msg[2]`) calls `_images("S2")` (`:381`), sending **2 MORE 384×384 images (`wrist` 384px + a byte-identical DUPLICATE `agentview` 384px)** → **3×384px images total** (`ptok = 1214–1378`).
- **Impact**: +250–350 wasted vision tokens on Turn 1, direct train/eval distribution shift, and `~250–450 ms` `[ESTIMATE]` wasted on every episode's `policy_ttfa_s`.

#### RC3.2: Qwen3.5 GDN `block_size=896` Prefix-Cache Dead Zone (`vllm_realtime.log`, `episode_v3.py:431-432`)
- vLLM runs with `mamba_cache_mode='align'`, `block_size=128`, Qwen3.5 hybrid GDN alignment quantum = **896 tokens** (`episode_v3.py:431`).
- `PROTOCOL` (`S1`) is ~556 tokens (`1670 chars`); Turn 1 total prompt is `1214–1378` tokens → `max(0, (1378 // 896 - 1) * 896) = 0` cached tokens on Turn 2 (`prefix_cache_hit_rate = 0.0` on all 3-turn episodes!). Caching only activates once cumulative prompt length exceeds `2 × 896 = 1792` tokens (Turn 3+).

---

## 2. Concrete v2.7 Architecture & Fix Design

Fixes are ordered by impact-to-risk ratio across three workstreams (`W1` Perception/Tracking, `W2` Binding/Geometry/Safety, `W3` Wallclock/Latency). All changes preserve `3w_staged` (`bdc73b2`) and `g3_faults` safety invariants.

### 2.1 Workstream W1 (P0): Eliminate `ref_ambiguous` Flush Storms

#### W1.1 Monotonic Track Confidence & Static Occlusion Floor — `async_rua/perception_daemon/object_registry.py`
- **Edit `_apply_track_metadata` (`L481-501`)**:
  - Track `tr.peak_conf = max(tr.peak_conf, float(obs.conf))` instead of overwriting with transient low-confidence partial-occlusion frames. Decay `peak_conf` slowly (`0.98 * tr.peak_conf + 0.02 * obs.conf`) only when `obs.conf < tr.peak_conf` for `>= 5` consecutive unoccluded frames (arm > 15 cm away).
- **Edit `_mark_missing` (`L394-408`) & `__init__` (`L107`)**:
  - Add `established_occluded_floor: float = 0.35` (strictly above `default_min_id_conf = 0.30`).
  - For established static tracks (`tr.hits >= 2 and tr.peak_conf >= 0.55 and age_ms <= self.stale_timeout_ms`), floor occluded confidence at `established_occluded_floor` (`0.35`) so temporary arm/gripper occlusion during a 1–5 s pick-and-place never drops `id_conf` below `0.30`.
  - Keep `min_occluded_conf = 0.20` for single-hit (`hits < 2`) or low-peak (`< 0.55`) spurious tracks, and decay below `0.30` once `age_ms > stale_timeout_ms` (status `"stale"`).
- **Expected effect**: Eliminates arm-occlusion `ref_ambiguous` cascades (`libero_10_t6` `t=7.58 s`, `spatial_t0:2:0` `o4`) without weakening rejection of genuine stale/ghost objects.

#### W1.2 Non-Blocking Async Keyframes, Strict `GpuLease` & Direct Registry Upsert — `async_rua/perception_daemon/daemon.py`, `gpu_lease.py`, `fast_tracker.py`
- **Never block `_tick_lock` on SAM3 HTTP after initial seed (`daemon.py:1027, 1098-1180`)**:
  - Split `request_keyframe(priority: Literal["normal", "high"] = "high")`: once `self._seeded.is_set()`, `request_keyframe()` sets `_keyframe_priority = "high"` and submits an **asynchronous** keyframe via `_maybe_submit_keyframe(...)` on the worker executor — **never** executing SAM3 synchronously under `self._tick_lock`.
  - `_tick_lock` now only runs `FastMaskTracker3D` (`~5–15 ms`), keeping 20 Hz updates alive continuously so `geometry_age_ms` never spikes to `5000–6674 ms` (`5/27` `bind_failed` events eliminated).
- **Remove redundant `holding: 0 -> 1` keyframe trigger (`daemon.py:1098-1104`)**:
  - Trigger high-priority async keyframe on `holding: 1 -> 0` (release/drop, which changes tabletop layout) and on explicit flush/probe — **not** on `0 -> 1` (immediately after grasp, the held object is occluded by the gripper and `policy` is already entering `lift`/`carry`, causing guaranteed GPU 0 collision with Turn-2 lookahead!).
- **Respect `GpuLease` during `PREFILL` (`gpu_lease.py:39-50`, `daemon.py:1141-1143`)**:
  - Introduce `urgent_respects_prefill: bool = True`: even high-priority keyframes wait until `phase != GpuPhase.PREFILL` (bounded wait `<= 250 ms`), while allowing overlap only when `phase == IDLE` or (`DECODE` with `decode_limit >= 1`). Only initial episode seed (`not self._seeded.is_set()`) or explicit synchronous `probe_3d` bypasses `PREFILL`.
- **Direct registry upsert on `_harvest_keyframe` (`daemon.py:1387-1435`)**:
  - When an async keyframe completes, lift its detections via `_lift_detections(...)` and fuse/upsert them **directly into `self.registry.update(...)`** in addition to calling `tracker.update_from_keyframe(...)`. Raise `FastMaskTracker3D.MAX_MISSES` (`fast_tracker.py:58`) from `6` (`300 ms`) to `20` (`1000 ms`, freezing mask propagation while occluded and re-acquiring on appearance) so brief arm crossings don't erase tracker state.

#### W1.3 Workspace-Bounds Ingest Gate — `async_rua/perception_daemon/daemon.py`, `geometry_3d.py`
- Add `workspace_bounds: Optional[dict[str, tuple[float, float]]]` to `PerceptionConfig` (wired from `LIBERO_WORKSPACE_BOUNDS` with a `0.05 m` XY / `0.03 m` Z margin in `runner.py:385`, i.e., `x in [0.00, 0.95], y in [-0.60, 0.60], z in [-0.05, 0.85]`; disabled or configured per-cell for `3w_staged`).
- Reject any `ViewDetection3D` whose 3D centroid falls outside `workspace_bounds` **before** `fuse_multiview_detections` / `ObjectRegistry.update`.
- **Expected effect**: Eliminates background wall/countertop ghosts (`libero_10_t9` `o1 (22,0,20)` / `o2 (-854,1,9)`, `libero_10_t3` `x=-730`, `libero_10_t2` `x=-860`) and the 4× `target_out_of_workspace` flushes on `t9`. *(Complements Road 1's class-aware ingest gate.)*

#### W1.4 Coordinated Recovery Wait & Status-Change Delta — `async_rua/scheduler/episode_v3.py`, `async_rua/context_manager/kv_prompt_v3.py`
- **Replace blind 350 ms wait (`episode_v3.py:370-380`)**:
  - Add `perception.wait_for_keyframe(after_seq: int, timeout_s: float = 1.2)` that awaits completion of the flush-triggered async keyframe (returning immediately once harvested, typically `~300–450 ms` `[ESTIMATE]` with W3.2 `agentview`-only SAM3, capped at `1.2 s` so worst-case never stalls).
  - Crucially, **do NOT launch recovery vLLM inference while that recovery keyframe is in-flight**, eliminating the `21/27` stale-scene GPU-collision cascade.
- **Emit status/bindability transitions in `kv_prompt_v3.py:136-143`**:
  - Track `self._last_state: dict[str, tuple[tuple[float, float, float], str, bool]]` storing `(pos_xyz, status, bindable)` where `bindable = (id_conf >= min_id_conf)`.
  - Emit `_row(obj)` whenever `dist > 0.01 m` **OR** `status != old_status` **OR** `bindable != old_bindable`. Policy immediately sees when an object transitions to `occluded` / unbindable instead of blindly retrying a dead ID.

---

### 2.2 Workstream W2 (P0): Placement Accuracy, Grasp Reliability & Container Safety

#### W2.1 Fix `held_delta_xy` Occlusion Bug — `async_rua/scheduler/streaming_engine.py`
- **Root fix (`L768-780`, plus pre-grasp snapshot in `_bind` / `_promote`)**:
  - Store `self._pre_grasp_obj_snapshot: dict[str, tuple[float, float, tuple[float, float, float]]]` mapping `target_id -> (obj_x, obj_y, bbox_xyz)` whenever `approach` or `grasp` first binds an object **while TCP is unoccluding** (`math.hypot(tcp_x - obj_x, tcp_y - obj_y) > 0.12` or `tcp_z > obj.top_z + 0.08`, else fall back to initial `S2`/earliest `tracked` unoccluded pose in `LateBinder`).
  - When `grasp` settles with `is_holding_object=True`, compute:
    ```python
    snap_x, snap_y, snap_bbox = self._pre_grasp_obj_snapshot.get(target_id, ...)
    # Fallback anchor-consistent offset using unoccluded object center vs actual grasp TCP:
    dx = snap_x - float(state.eef_pose[0])
    dy = snap_y - float(state.eef_pose[1])
    max_r = 0.5 * max(snap_bbox[0], snap_bbox[1]) + 0.015
    if math.hypot(dx, dy) <= min(0.08, max_r):
        self.binder.held_delta_xy = (dx, dy)
        self.binder.held_bbox_xyz = snap_bbox
        self.binder.held_height_m = max(0.02, float(snap_bbox[2]))
    ```
  - **Verification against `G3 F0/F3` trace**: On `F0_control`, unoccluded `o1 = [596, 203]`, grasp `eef = [551.2, 205.6]` → `held_delta_xy = (+44.8, -2.6) mm` (vs corrupted `(-4.7, -17.2) mm`), binding `place(o3.top) = [666.2, 205.6, 5.5] mm` — matching the passing `g2_s0` trajectory (`[664.4, 208.5]`) within **~3 mm** `[ESTIMATE]`, cutting the ~6 cm plate offset to `< 1.0 cm` `[ESTIMATE]`.

#### W2.2 Defense-in-Depth Container Clearance & Soft-Touchdown Guard — `streaming_engine.py`, `libero_adapter.py`
- **Interface in `LateBinder.bind` (`streaming_engine.py:295-304`)**:
  - Define `_CONTAINER_LABELS = ("basket", "caddy", "drawer", "bin", "box", "crate", "tray")`.
  - When `state.is_holding_object` and `seg.name in ("move", "carry", "place")` targets an object whose label matches `_CONTAINER_LABELS`:
    1. Compute safe drop floor `z_safe = obj.top_z + max(0.015, 0.35 * held_height_m)` when `seg.ref.anchor == "center"` and `seg.name == "move"` (or `target_z < obj.pos_xyz[2] + 0.5 * held_height_m`).
    2. If `target.xyz_m[2] < z_safe` and `seg.name == "move"` into a container center, **lift target Z to `z_safe`** (logging telemetry `container_z_clamped=True, orig_z_mm=..., clamped_z_mm=...`) AND attach `stop_on_contact=True, stop_on_force_n=10.0` so any remaining downward contact halts smoothly as a successful soft touchdown instead of a 222 N L2 collision!
  - *(Open Decision #2 in Section 4 discusses clamping vs soft-touchdown-only vs SFT-only.)*

#### W2.3 Runtime Grasp, Release, Place & Force-Guard Fixes — `libero_adapter.py`, `streaming_engine.py`, `epoch_guard.py`
1. **Sequential pre-open before grasp descent (`libero_adapter.py:2248-2250, 3458-3463`)**:
   - When `need_preopen_before_descend=True` (`not self._is_holding and self._gripper_width < 0.070`), start `_ActiveExecution` in `phase="preopen"` (holding current pose with `grip_open=1.0` until `gripper_width >= 0.072` or max `8` ticks = `400 ms`), then transition cleanly into `phase="traj"` descent. Eliminates closed-finger rim collisions after slips (`spatial_t5`, `goal_t8`).
2. **Post-grasp L2 holding-contact grace (`libero_adapter.py:2646-2658`, `epoch_guard.py:205-230`)**:
   - Add a `post_grasp_l2_grace_s: float = 0.35` window after `grasp` settles with `is_holding_object=True` during which the idle L2 threshold stays at `28.0 N` (or baseline-subtracted steady finger contact force) rather than abruptly dropping from `35 N` to `14 N`. Eliminates the `libero_10_t0` `t=4.02 s` (`25.25 N`) bogus idle L2 flush while preserving L3 (`55 N`) and genuine collision detection once moving.
3. **Port `bdc73b2` gentle `place_on` to `libero_adapter.py:3512-3551`**:
   - Split `place_on` into an upper leg at `0.16 m/s` down to `dest + [0, 0, 0.025]` and a final `2.5 cm` soft touchdown at `0.08 m/s` (`~310 ms`), followed by `pre_grip_settle = 2` ticks (`100 ms`) before opening fingers (with `stop_on_force_n` early-settle on gentle table/plate touch `>= 5 N`). Reduces bowl bounce/slide on plates (`spatial_t1`, `G3 F0/F3`) while keeping total `place_on` time equal or faster than v2.6's constant `0.12 m/s` descent.
4. **Fix `_try_blend_next` bind-before-ready order (`streaming_engine.py:848-851`)**:
   - Swap lines 848–851: check `commit_ready(nxt, state, epoch, self.clock())` and `parent_ready(nxt, self._outcomes) is True` **before** calling `self._bind(nxt, state)`. Eliminates 50× redundant `bind_target` spam during post-slip `lift`.
5. **Guard speculative `release` against post-grasp race (`streaming_engine.py`)**:
   - If a speculative turn generated while `grasp` was in-flight emits `release` as its first action (intended as a failed-grasp reset), annotate/check `expected_holding`: if `grasp` just settled with `is_holding_object=True` and the next segment is a bare `release` with no intervening `carry`/`place`/`move`, reject/replan (`L0_REPLAN speculative_release_after_grasp`) instead of dropping the newly grasped object (`spatial_t5:0:0`).
6. **Relax free-space `STRAIN_ABORT_STEPS` (`libero_adapter.py:145, 1460-1471`)**:
   - Increase `STRAIN_ABORT_STEPS` from `2` (`100 ms`) to `4` (`200 ms`) for T1 free-space motions (`approach_object`, `move_to`, `transport_to`) when `force_norm < 10.0 N` (keep `2` ticks when `force_norm >= 10.0 N` or elbow-stretched), preventing spurious `motor_strain_limit` aborts (`spatial_t4:0:0`, `spatial_t5:1:0`).

#### W2.4 Affordance, Narrow-Axis Box Yaw & Occluded `on:` Graph — `affordance.py`, `geometry_3d.py`, `spatial_graph.py`, `streaming_engine.py`
1. **Narrow-axis `grasp_yaw` safety fallback for wide flat boxes (`streaming_engine.py:275-276`, `affordance.py:75-79`)**:
   - Keep zero yaw injection for normal/symmetric objects (preserving v2.6's fix against noisy SAM3 PCA yaw).
   - **Targeted exception**: When `seg.name in ("approach", "grasp")`, neither `yaw` nor `q` was specified by the policy, `obj.bbox_xyz` is elongated and flat (`h <= 0.055 m`), and the Y-projection exceeds jaw stroke (`d > 0.074 m` while narrow span `min(w, d) <= 0.068 m` and `aspect >= 1.5`), inject `obj.grasp_yaw` quantized to `0°` or `90°` (`round(yaw / (pi/2)) * pi/2`) so jaws span the narrow axis instead of smashing flat `cream cheese`/`butter` boxes (`libero_10_t1`, `libero_10_t7`). *(See Open Decision #3.)*
2. **Stacked bowl `rim_z` / `inset_xy` tightening (`affordance.py:94-98`, `geometry_3d.py:672-683`)**:
   - For `_RIM_GRASP_LABELS` (`bowl`), cap `drop_z = min(0.015, 0.25 * h)` and increase `inset_xy = min(0.008, 0.10 * min(w, d))` (from `4 mm` to `~7–8 mm`), giving deeper, higher-margin finger engagement on thin bowl rims (`spatial_t5`). In `geometry_3d.py:672-683`, when a ring around a bowl mask sits `> 2.5 cm` above `table_z` (undetected ramekin/plate underneath), anchor `z_base` to `ring_support_z` rather than `table_z`.
3. **Occluded-support `on:` tolerance (`spatial_graph.py:123-132`)**:
   - For thin/flat or partially occluded support objects (`oh <= 0.035 m` or `other.bbox` smaller than expected box footprint) where `z > oz + 0.008` and `abs((z - h/2) - top) <= 0.032`, widen the XY containment test from `ow/2 + 0.025` to `ow/2 + w/2 + 0.015` (bounding the upper object's footprint overlap with the lower object). Fixes `spatial_t3` (`o1 bowl` at `dx=45 mm` on occluded `o4 cookies box`) emitting `on:o4`.

---

### 2.3 Workstream W3 (P0/P1): Reclaim `wallclock_realtime` 11 s Recovery Margin

Goal: Reclaim **~1.8–2.8 s** `[ESTIMATE]` on `libero_spatial` (lifting recovery margin from `1.0–2.5 s` to **`3.2–4.8 s`** `[ESTIMATE]`, enough for a full replan + retry within 220 steps) while driving `policy_ttfa_p90 <= 1.0 s` `[ESTIMATE]` and `overlap_v2 >= 0.60` `[ESTIMATE]`.

#### W3.1 Fix Turn-1 `self.vision = "S1"` Mismatch — `async_rua/scheduler/episode_v3.py:50`
- Change initial `self.vision = "S2"` (`episode_v3.py:50`) to `self.vision = "S1"`.
- **Why**: `msg[1]` (`episode_v3.py:284-285`) already passes `agentview` (384×384) inside the `S2` task card. Setting Turn 1 to `"S1"` sends only `wrist` (256×256) in `msg[2]`, **exactly matching SFT `validation.jsonl`** (2 images total instead of 3×384px with duplicate `agentview`).
- **Expected savings**: `-250 to -350` vision tokens on Turn 1, **`-250 to -450 ms`** `[ESTIMATE]` on `policy_ttfa_s` (immediately restoring `policy_ttfa_p90` well under `1.3 s`, even under mild load).

#### W3.2 `agentview`-Only Seed & Routine Keyframes + Winning-Prompt Cache — `daemon.py`, `segmenters.py`
- **Camera policy (`daemon.py`)**:
  - During initial seed and periodic/flush keyframes, segment **`agentview` only** (skipping `wrist`, which sees only close-up table edge/arm during seed and triggers expensive fallback batches). Reserve `wrist` exclusively for `WristRefiner` during final `approach`/`grasp` and explicit `probe_3d(cam="wrist")`.
- **Per-episode winning-prompt cache (`segmenters.py:1625-1653`)**:
  - After the initial seed keyframe discovers which prompt variant matched each `expected_label` (e.g., direct vs visual fallback), cache `winning_prompts[label]` for the episode. Subsequent keyframes send **1 `/segment_batch` call** with only the winning prompts (`2–4` texts) instead of 2 sequential passes (`6–8` texts). Only re-run fallback prompts for labels currently missing from the registry.
- **Expected savings**: Based on measured `sam3_fast_18301.log` (`/image` `123 ms` + 2–3 text `/segment_batch` `128–155 ms`), `perception_seed_s` drops from `0.83–1.77 s` to **`~0.30–0.45 s`** `[ESTIMATE]` (reclaiming **`0.5–1.3 s`** = 10–26 LIBERO steps!), and routine/recovery keyframes drop from `1.2–3.5 s` to **`~0.28–0.40 s`** `[ESTIMATE]`.

#### W3.3 Calibrated Trajectory Speeds & Settle Criteria — `async_rua/sim_wallclock/libero_adapter.py`
- `DEFAULT_CRUISE_SPEED_MPS`: `0.22 -> 0.25 m/s` (`L101`, matching `harness/src/rua_harness/benches/arm.py:47` `ARM_SPEED = 0.25` and `MAX_ARM_SPEED_MPS = 0.25`).
- `grasp` upper-leg speed: `0.14 -> 0.18 m/s` (`L3418`), slowing to `0.10 m/s` for final `3 cm` approach to target.
- `place_on` upper-leg speed: `0.12 -> 0.16 m/s` (`L3518`), with `bdc73b2`-style `2.5 cm` soft touchdown at `0.08 m/s` + `pre_grip_settle = 2`.
- `ARM_TURN_RAD_S`: `60 deg/s -> 90 deg/s` (`L103`) for free-space T1 motions (`approach`/`move`/`carry`), cutting `90 deg` wrist reorientation from `1.50 s` to `1.00 s` (still conservative for Panda joint 7 velocity limit `2.61 rad/s = 150 deg/s`).
- `SETTLE_MAX_STEPS` (`L109`): reduce `6 -> 3` (`150 ms`) for T1 non-barrier primitives when `pos_err < 0.015 m` and `eef_speed <= 0.03 m/s` (preserving `TIER2_BARRIER_MAX_SPEED_MPS = 0.03 m/s` for T2 barriers).
- **Expected savings**: **`~0.7–1.1 s`** `[ESTIMATE]` across a 5-primitive `libero_spatial` sequence.

#### W3.4 Re-Calibrate `DeadlineTrigger` & GPU Preflight Hygiene — `streaming_engine.py`, eval runner
- **Edit `DeadlineTrigger.__init__` (`streaming_engine.py:46-54`)**:
  - Replace single `initial_ms = 770` with category-specific cold priors matching measured v2.6 vLLM latency: `initial_by_cat = {"S0": 950.0, "S1": 1250.0, "S2": 1450.0, "recovery": 1500.0}`.
  - Triggers Turn-2 lookahead `~300–500 ms` earlier during `approach`/`grasp`/`carry`, shrinking idle gaps and lifting `overlap_v2` from `0.54` toward **`>= 0.62`** `[ESTIMATE]`.
- **GPU contention guard**: Fail fast (or warn loudly) in eval preflight when a foreign process occupies GPU 0 VRAM/compute (`queue_preflight.json` caught PID `2540666` passively without halting `g2_s12`, which alone degraded `policy_ttfa_p90` from `1.237 s` to `1.613 s` and caused 4 timeouts).

#### W3.5 Qwen3.5 GDN `block_size=896` Prefix-Cache Note
- With W3.1 (`self.vision = "S1"`), Turn-1 prompt drops to `~950–1100` tokens `[ESTIMATE]`, which still sits below `2 × 896 = 1792`, so Turn 2 still sees `ctok = 0` under `mamba_cache_mode='align'`.
- **Do NOT pad `PROTOCOL` up to 1792 tokens** just to manufacture a Turn-2 cache hit — adding ~700 dummy tokens to Turn 1 would directly worsen `policy_ttfa_s`! Instead, keep Turn 1 minimal for fast TTFA and rely on natural cache reuse on multi-step episodes (`libero_10`, recoveries) or evaluate `mamba_cache_mode` / smaller vLLM block alignment separately in v2.8.

---

## 3. Risks, Trade-Offs, and Verification / DoD Checklist

### 3.1 Key Risks & Mitigations

| Fix | Primary Risk | Mitigation & Rollback Lever |
|---|---|---|
| W1.1 `established_occluded_floor = 0.35` | Binding a truly moved/removed object while occluded for up to `stale_timeout_ms` (`6 s`) | Floor applies ONLY to `hits >= 2, peak_conf >= 0.55`; still expires to `"stale"` (`conf < 0.30`) at `stale_timeout_ms`; `LateBinder` `max_target_shift_m` drift check remains active when object reappears. |
| W1.2 Async-only keyframes + `GpuLease` | Slightly stale masks right after a dramatic scene shift | Recovery wait (`wait_for_keyframe`, `<= 1.2 s`) guarantees fresh SAM3 scene before `ref_ambiguous` replanning; `holding: 1->0` immediately kicks off async keyframe while arm retracts. |
| W1.3 Workspace bounds filter | Filtering legitimate tall/edge objects in non-LIBERO cells (`3w_staged` MuJoCo) | Scope `workspace_bounds` strictly via `PerceptionConfig` per backend (`LIBERO_WORKSPACE_BOUNDS` + margin for LIBERO; MuJoCo cell bounds or `None` for `3w_staged`). |
| W2.1 Pre-grasp `held_delta_xy` snapshot | If object shifts *during* finger closing (in-hand slip/rotation), pre-grasp XY differs slightly from post-grasp | Clamp `held_delta_xy` to `min(0.08, 0.5*max(w,d)+0.015)` and disable compensation if `grasp` settled > `6 cm` from `bound_anchor_xy` (indicates slip/re-push). |
| W2.2 Container Z-clamp on `move(*.center)` | Could lift a legitimate deliberate low insertion inside a deep box if label overlaps `_CONTAINER_LABELS` | Apply clamp ONLY when `seg.name == "move"` (never `insert`/`compliant_insert`/`place` with explicit `dz`), log telemetry `container_z_clamped`, and keep behind a config flag (`enable_container_clearance_guard=True`). |
| W2.4 Quantized narrow-axis `grasp_yaw` | Noisy SAM3 bbox orientation could rotate 90° wrongly on near-square objects | Restrict strictly to elongated flat objects (`aspect >= 1.5`, `h <= 0.055 m`, `d > 0.074 m`, `min(w,d) <= 0.068 m`) where `yaw=0` is *geometrically guaranteed* to collide with the 80 mm jaw limit. |
| W3.3 Speedup (`0.25 m/s`, `90 deg/s`, settle `3`) | Higher OSC tracking lag / overshoot or grazing L2 contacts in tight cabinet scenes (`spatial_t4`, `libero_10_t3`) | Keep `MAX_ARM_SPEED_MPS = 0.25` (exact match to official `harness/arm.py`), keep slow final `2.5–3 cm` touchdown on `grasp`/`place_on`, and gate via A/B ablation on `g2_core10` + `g3_faults`. |

### 3.2 Recommended Ablation & Implementation Order
1. **Stage A (Zero-retrain runtime quick-win bundle)**: W3.1 (`vision="S1"`), W1.1–W1.4 (perception/tracking/recovery sync), W2.1 (`held_delta_xy` snapshot), W2.3 (pre-open, post-grasp L2 grace, `_try_blend_next` fix, speculative `release` guard, gentle `place_on`), W3.2 (`agentview`-only seed + prompt cache). Run `g3_faults` + `g2_core10` (seed 0) + `libero_10_full` (seed 0) on the **existing v2.6 checkpoint** to isolate exact runtime gain before SFT v2.7 lands.
2. **Stage B (Speed & safety tuning)**: W2.2 (container clearance/soft touchdown), W2.4 (narrow-axis yaw + occluded `on:` + elevated bowl support), W3.3–W3.4 (cruise/turn speed + `DeadlineTrigger`). Verify zero L2/L3 regression on `g2_core10` and `g3_faults`.
3. **Stage C (Full v2.7 integration with Road 1 SFT checkpoint)**: Re-run full verification suite below + `3w_staged` non-regression.

### 3.3 Verification & Definition of Done (DoD) Checklist

- **Unit Tests (new/updated under `async_rua/tests/`)**:
  - [ ] `test_object_registry_peak_conf_and_occlusion_floor`: confirm single low-conf occlusion frame (`0.37`) after `0.88` keeps `peak_conf=0.88` and `id_conf >= 0.35` across `stale_timeout_ms`, then drops `< 0.30` after expiry.
  - [ ] `test_daemon_async_keyframe_nonblocking_and_upsert`: confirm `request_keyframe()` does not block `_tick_lock` > `50 ms`, respects `GpuPhase.PREFILL`, and upserts harvested detections directly into `ObjectRegistry`.
  - [ ] `test_workspace_bounds_rejects_wall_ghosts`: confirm `(0.022, 0, 0.020)` and `(-0.854, 0.001, 0.009)` are rejected under `LIBERO_WORKSPACE_BOUNDS`.
  - [ ] `test_kv_delta_emits_status_and_bindable_transition`: confirm stationary `tracked -> occluded` (`id < 0.30`) emits an updated delta row.
  - [ ] `test_held_delta_xy_immune_to_pre_settle_occlusion`: simulate `o1` jumping `55 mm` toward gripper 80 ms before `grasp` settles; verify `held_delta_xy` matches unoccluded pre-grasp snapshot within `5 mm`.
  - [ ] `test_grasp_preopen_completes_before_descent` & `test_post_grasp_l2_grace_window` & `test_speculative_release_guard`.
  - [ ] `test_container_clearance_guard_prevents_basket_center_crash` & `test_spatial_graph_occluded_support_on`.
  - [ ] `test_turn1_vision_s1_no_duplicate_agentview`: verify Turn 1 sends exactly 1 `agentview` (`msg[1]`) + 1 `wrist` (`msg[2]`).
- **Live Benchmark Gates (v2.7 DoD on clean, uncontended GPU 0)**:
  - [ ] **`g3_faults`**: 4/4 runtime safety gates PASS (`l2_recovery=1.0`, `stale=0`, `ghosts=0`, `l3_false=0`) AND **F0 & F3 plate placement offset `< 1.5 cm` (both goal PASS)**.
  - [ ] **`3w_staged`**: **3/3 (100%)** Stage 9/9 `seal_success=True`, `0 flushes` (strict non-regression on `bdc73b2`).
  - [ ] **`g2_core10` (3 seeds, N=30)**:
    - `ref_ambiguous` flushes: `<= 2` total across all 30 episodes (down from storm cascades).
    - `policy_ttfa_p90 <= 1.15 s` (strictly `<= 1.30 s`), `perception_seed_s p90 <= 0.55 s` `[ESTIMATE]`.
    - `overlap_v2 >= 0.60`, `horizon_or_timeout = 0`.
    - Overall success: **`>= 70%` (21/30)** `[ESTIMATE]` with v2.7 runtime + SFT (and **`>= 55–60%`** `[ESTIMATE]` on v2.6 checkpoint with Stage A+B runtime fixes alone).
  - [ ] **`libero_10_full` (seed 0, N=10)**:
    - Total flushes `<= 15` (down from **51**), `t6` & `t9` `ref_ambiguous`/OOW storms eliminated, `t0` post-grasp idle L2 eliminated, `t1/t7` flat-box L2 crashes eliminated.
    - Overall success: **`>= 5/10`** `[ESTIMATE]` with v2.7 SFT + runtime.

---

## 4. Key Disagreements & Open Decisions Requiring User Approval

1. **Decision 1 — Should `wallclock_realtime` pause the 220-step sim clock during `perception_seed_s` bootstrap, or stay strictly real-time?**
   - *Context*: Currently `episode_v3.py:281` runs `wait_until_seeded` while the 20 Hz sim wall-clock is already ticking, burning `0.83–1.77 s` (up to 35 steps of `libero_spatial`'s 220-step horizon) before Turn 1 even starts.
   - *Option A (Recommended — Strict Benchmark Integrity)*: Keep `wallclock_realtime` strictly ticking from reset, and shrink `perception_seed_s` to `~0.30–0.45 s` `[ESTIMATE]` via W3.2 (`agentview`-only seed + prompt cache). Zero benchmark-protocol controversy.
   - *Option B*: Pause sim stepping until initial `S2` seed completes (treats perception bootstrap like `reset()`). Reclaims `0.4 s` extra, but weakens strict wallclock-from-reset comparability against v2.6 numbers.

2. **Decision 2 — Runtime container Z-clearance clamping (`move(basket.center)`) vs SFT-only fix?**
   - *Context*: Road 1 (`v27-opus`) proved `train.jsonl` leaks 620 `move(container.center)` turns and proposed canonicalizing SFT to `carry+place(oX.top)`. Road 2 proposes W2.2 (runtime Z-clearance clamp + soft-touchdown when holding over a container).
   - *Trade-off*: Pure SFT keeps the runtime strictly faithful to policy commands (making policy bugs visible in eval), whereas W2.2 prevents catastrophic `222 N` hardware/sim collisions on unseen containers or OOD retries.
   - *Recommendation*: Enable W2.2 **with explicit telemetry (`container_z_clamped=True`)** and count clamped moves as a soft warning metric during eval so safety is guaranteed without hiding policy regressions.

3. **Decision 3 — Targeted quantized `grasp_yaw` injection for wide flat boxes vs strictly zero yaw injection?**
   - *Context*: v2.6 intentionally disabled SAM3 PCA `grasp_yaw` injection (`streaming_engine.py:275`) because noisy PCA angles broke symmetric/round grasps. However, `libero_10_t1` & `t7` repeatedly smash flat elongated boxes (`cream cheese`/`butter`, `57–198 N`) when `yaw=0` spans the long axis (`> 80 mm`).
   - *Option A (Recommended)*: Allow **quantized (`0°`/`90°`)** narrow-axis injection ONLY when `h <= 0.055 m`, `aspect >= 1.5`, `d > 0.074 m`, and `min(w,d) <= 0.068 m` (geometrically impossible at `yaw=0`).
   - *Option B*: Keep `LateBinder` strictly zero-yaw-injection and require the policy/SFT to emit explicit `yaw=900` on flat boxes (pairs with Road 1's `sz=WxDxH` prompt addition).

4. **Decision 4 — Turn-1 `self.vision = "S1"` immediately vs retraining for Turn-1 `S0` (and GDN `896`-token cache alignment)?**
   - *Context*: Changing `episode_v3.py:50` from `"S2"` to `"S1"` immediately aligns runtime with v2.6 SFT (`validation.jsonl`), dropping the duplicate 384px `agentview` image (`-250..450 ms` `[ESTIMATE]` TTFA) with zero retraining.
   - *Open question*: For v2.7 SFT, should Turn 1 stay `"S1"` (wrist 256px alongside `S2` `agentview` 384px) or drop to `"S0"` (0 extra images on Turn 1, relying solely on `msg[1]`'s `agentview` 384px) for even faster TTFA (`~0.75–0.90 s` `[ESTIMATE]`) at the cost of losing initial wrist view?

5. **Decision 5 — Raising `libero_adapter` cruise speed (`0.22 -> 0.25 m/s`) & turn rate (`60 -> 90 deg/s`)?**
   - *Context*: `harness/src/rua_harness/benches/arm.py:47` uses `ARM_SPEED = 0.25 m/s`, whereas `libero_adapter.py:101,103` runs slower (`0.22 m/s`, `60 deg/s`), adding `~0.7–1.1 s` `[ESTIMATE]` per pick-and-place.
   - *Trade-off*: Higher speed improves 11 s recovery margin dramatically, but risks higher OSC lag or contact impulses in tight cabinet/drawer scenes (`spatial_t4`, `libero_10_t3`). Approve Stage B A/B gating on `g2_core10` + `g3_faults` before locking in `90 deg/s` turn rate.
