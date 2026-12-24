# Async-RUA v2.7 Architecture & Root-Cause Audit (Road 1 — Data, Grounding & SFT Pipeline)

> **Scope**: Strictly read-only audit of `/data0/sht/Fast-RUA` (`HEAD bdc73b2`, branch `feat/async-pipeline`) focusing on **multi-object same-label disambiguation / prompt & visual-ID grounding**, **container-anchor & relative-placement transpiler hygiene**, and **articulated / long-horizon data coverage & SFT recipe**.
> **Zero repo files modified.** All measurements below come from live scripts over `async_rua/artifacts/v3_official_pro_sft_v26/`, `async_rua/artifacts/evals/v2.6/`, `async_rua/artifacts/official_action_pilot/`, and `async_rua/artifacts/libero90_*_20261219/`. Unmeasured estimates are explicitly tagged `[EST]`.
> **Helper sub-audits integrated**: `anchor-audit` (board #5) and `coverage-audit` (board #6).

---

## 1. Evidence-Backed Root-Cause & Baseline Findings

### 1.1 Headline Reality Check: "Duplicate Labels" Are Mostly Upstream SAM3 Mislabeling + Out-of-Workspace Leaks, Not Just Ambiguous Multi-Instances

The v2.6 G0 failure (`ref_obj_acc = 77.0%`: unique labels `330/358 = 92.2%` vs duplicate labels `138/250 = 55.2%`; `grasp`: unique `51/51 = 100%` vs duplicate `56/92 = 60.9%`) is usually assumed to be a pure multi-instance visual disambiguation problem. **Live inspection of `train.jsonl`, `validation.jsonl`, and `g2_core10`/`libero_10_full` timelines proves a deeper 4-layer root cause:**

1. **Instruction-only SAM3 prompt starvation forces mislabeling onto distractors (`segmenters.py:352-392`, `daemon.py:198-206`, `reannotate_v2.py:102-114`)**:
   - `extract_query_labels_from_instruction("Pick the cream cheese and place it in the basket")` returns only `['cream cheese', 'basket']` (live test). With `prompt_fallback=True` (`reannotate_v2.py:173`), SAM3 only searches for those labels and labels **unrelated tall objects as `"cream cheese"`**.
   - **Live proof in `validation.jsonl` (`g0_frozen`)**:
     - Pack 2 (`ep00016`, `libero_object_task_t0`): `o2 cream cheese (719,-197,67)` (**`z=67 mm`** — tall bottle/can!), `o3 cream cheese (451,61,10)`, `o4 cream cheese (408,-75,9)`. `g0_frozen` predicts `o2` instead of `o3` on `approach` and `grasp` (`38.5–39.6 cm` XY error).
     - Pack 6 (`ep00031`, `libero_object_swap_t1`): 4 objects all labeled `"cream cheese"` — two at `z=67 mm` (`o2`, `o4`) and two at `z=9–10 mm` (`o3`, `o5`).
     - Live `g2_core10` `libero_object_t1` seed 0/1/2: **all 4 groceries** labeled `"cream cheese"` (`z=9, 68, 68, 9 mm` on seed 0; `116, 83, 9, 9 mm` on seed 1; `113, 97, 14, 8 mm` on seed 2).
     - Live `libero_10_full` `libero_10_t1` seed 0: SAM3 mislabeled **butter** as `o3 cream cheese box`, causing repeated `grip <-> center` L2 force collisions (`57.55 / 88.61 / 87.43 N > 35 N`) after placing `o4`.
   - **`train.jsonl` scale of contamination**: **`2,215 / 2,808` packs (78.9%)** have duplicate labels! Z-spreads confirm massive cross-class mislabeling and robot/background leaks:
     | Label | Dup train packs | `z_min` (mm) | `z_p50` (mm) | `z_max` (mm) | Example anomaly |
     |---|---:|---:|---:|---:|---|
     | `akita black bowl` | 536 | 11 | 22 | **244** | `spatial_t3` live & `ep00061` at `z=239–240 mm` |
     | `bowl` | 296 | -1 | 17 | **373** | floating / non-tabletop |
     | `alphabet soup` | 165 | 47 | 51 | **431** | `ep00008` `z=51,51,88` |
     | `butter` | 67 | 6 | 67 | **432** | `ep00021` `z=20,429,410` |
     | `cream cheese box` | — | — | — | **429** | `ep00023` `z=429,429,21` |
     | `chocolate pudding` | 112 | 6 | 16 | **72** | tall distractor mislabeled |
     | `stove` | 156 | 5 | 10 | **111** | `libero_10_t2` live at `x=-860/-869 mm` |

2. **ZERO workspace / Z-bounds filtering in perception (`object_registry.py`, `geometry_3d.py`, `daemon.py`)**:
   - Grep across `perception_daemon/{object_registry,geometry_3d,daemon}.py` confirms **no tabletop workspace XYZ gate** before publishing `SceneObjectV3`.
   - **`train.jsonl`**: **`364` objects across `176` packs have `x < 50 mm`** (robot base / behind robot) and **`642` objects have `z > 200 mm`**! (`validation.jsonl`: `0` / `0`, hiding the defect from frozen G0!)
   - **Live `libero_10_full` impact**:
     - `libero_10_t9`: `o1 microwave (22,0,20)` and `o2 microwave (-854,1,9)` -> **8 `target_out_of_workspace` flushes** (`workspace_boundary_breach: xyz=(0.020,-0.129,0.149) outside x[0.05,0.9]`).
     - `libero_10_t2`: `o4/o5 stove (-860,1,9) / (-869,-294,9)`.
     - `libero_10_t3`: `o2/o3/o4 cabinet (-740,406,2), (-731,-572,2), (-725,777,2)` and `o6/o8 drawer (-731,743,2), (-725,-418,2)`.
     - `spatial_t3` (seeds 0, 1, 2): phantom `akita black bowl` at `z=240 mm`.

3. **Regex bugs pollute SAM3 query labels (`segmenters.py:346,370`)**:
   - `_POSSESSIVE_RE = re.compile(r"'s\b")` only strips straight ASCII `'s`, NOT Unicode right single quote `’s` (`U+2019`). And trailing negation `"not"` is not stripped before noun-phrase chunking.
   - Live `train.jsonl` weird labels: **`'stove’'` (72 packs)**, **`'akita black bowl not'` (20 packs)**, **`'cabinet’s middle drawer'` (16 packs)**.
   - Live check: `extract_query_labels_from_instruction("pick up the black bowl not on the ramekin and place it on the plate")` -> `['black bowl not', 'ramekin', 'plate']`.

4. **Scene-table representation hides visual identity & shape (`kv_prompt_v3.py:71-76`, `spatial_graph.py:48-159`)**:
   - Each row prints only `oX label (x,y,z) status id=conf anchors rels` — **NO bbox `(w,d,h)` mm**, **NO RGB/appearance cue**, **NO pixel `(u,v)`**, **NO world-to-camera axis hint**, and **NO `oX` visual badge on the RGB image** (zero SoM hits anywhere in `async_rua/`).
   - Even when two candidates are genuinely the same class (e.g., `val pack 9` `akita black bowl`, `spatial_t2/t3`, `val pack 15` `bowl`), **the VLM must mentally invert the unstated camera extrinsics (`LIBERO_FRAME`: `+y`=image right, `-x`=image away, `spatial_graph.py:21`) from world mm coordinates** to match `o2` vs `o3` in the raw 384×384 image.
   - Ordering check (`train.jsonl`, 2,665 multi-object packs): **`lbl_sorted = 1,316 (49.4%)`**, **`x_sorted = 394 (14.8%)`**. Because `reannotate_v2.py:121` sorts by `sam3_000..` fusion order (often label/score-clustered), **`o2` gets systematically biased** (`audit_g0.txt`: `topID pred=42 vs truth=27`!).
   - **`spatial_graph.py:92` `max_rels_per_obj=6` truncates `front_of`/`left_of`** when 4+ objects share a label, and `_same_label_roles` (`:48-87`) ignores `on:` / height / proximity to landmarks (e.g. `"on the cookie box"` fails if `cookie box` has `id_conf=0.39` or thin-support mismatch).
   - **G0 diagnostic blind spot (`eval_gates_v3.py:156-174`)**: `_pixel_hit` falls back to the nearest recorded pixel on the same camera with **no distance cap** (confirmed up to `67 px` drift scored as `0 cm` error in `audit_g0.txt`).

### 1.2 Container `.center` & `move -> release` Transpiler Leakage (`object_t1` 222–242 N Crash)

**Live counts (`v3_official_pro_sft_v26`)** (note: `train.jsonl` supervised `move()` = 3,621; `move(o*.center*)` = 382, pure `move(o*.center)` = 128, `move(o*.top*)` = 2,839):
- **Turns with `move(cont.center)`** (container labels incl. `basket/bowl/plate/tray/box/drawer/cabinet/caddy/pot/rack/microwave/basin/mug/cup`, per `anchor-audit` #5): **`620` turns (`324` supervised, `638` calls) in `train.jsonl`**; **`37` turns (`36` supervised) in `validation.jsonl`** (`libero_object_t0/t1` frozen val alone has **27 `move(basket.center)`** across 60 `verified_path` eps, e.g., `ep00016` `val pack 2 msg 7` literally supervises `move(o1.top+(-20,5,125)) ; move(o1.center)` -> `release(w=80)`!).
- Narrower container set excluding `mug/cup/pot/basin` (my independent pass, supervised turns only): `move(cont.center) = 334` (`basket`: **229**, `akita black bowl`: 33, `cream cheese box`: 18, `drawer`: 15, `bowl`: 12, `black bowl`: 11).
- **`move -> release` vs `place()`** (directly contradicting `kv_prompt_v3.py:34` *"Prefer place(ref,dz) over move followed by release"*):
  - `train.jsonl` (cross-turn + intra-turn, #5): **`2,161` `move->release` (`1,856` supervised)** vs **`894` `place()` (`607` supervised)**; intra-turn `move+release` = `352` turns; **`libero_object_*`: `783 move->release / 0 place() / 296 cont.center`!**
  - `validation.jsonl`: **`87 move->release` vs `51 place()`** (`object_t0/t1`: `52/60` `verified_path` eps have `move` + `release` with NO `place()`).
- **Exact 5-step code path creating the leak**:
  1. **No trailing `open` RPC in LIBERO demos**: **`873 / 873` (`100%`)** of episodes in `official_action_pilot/v26_merged_verified.jsonl` lack a trailing `open` RPC on their final RPC (check confirmed; 640/873 terminate with `holding=True` per #5, incl. 288 `libero_object`).
  2. **`reground_episode_v25` refuses to fold (`reannotate_v2.py:727-752`)**: Only folds `(goto, goto, open)` into `carry+place`. Without `open`, both gotos emit `move(...)` (`:761-769`). Even with `open`, folding fails if `xy >= 0.04 m` (13 cases, e.g. `libero_10_t7`), `dz < 0.02 m` (22 cases, `spatial_t4`), non-vertical wrist (`_vertical(args)` false), or `ladder_level == "L2"`.
  3. **`_normalize_terminal_v26` appends `release(w=80)` AFTER the ladder (`export_official.py:477-504`)**: Line `:489` inserts `release(w=80)` after `move`/`carry` without rewriting the preceding `move` pair into `carry(oX.top, ...)` + `place(oX.top, dz=...)`.
  4. **3D distance selects `basket.center` over `basket.top` (`reannotate_v2.py:358-399`, `:692-708`)**: Without `open`, `next_place_oid` returns `None`, so `preferred=False`. Under `motion="move"`, `surface=False`, so 3D `math.dist` compares a drop point inside the basket (`z≈65 mm`) against `o1.center` (`z≈77 mm`, `dist=12 mm`) vs `o1.top` (`z≈140 mm`, `dist=75 mm`), choosing **`o1.center`**! Even under `motion="place"`, `:393-397` skips `top` when `point[2] < top_z - 5 mm` and (`xy > 20 mm` or L1/L2), emitting `153` `place(cont.center)` calls (#5). `reground_correction_lines_v25` (`:852-870`) also passes `motion="move"`.
  5. **Blind export gate (`export_official.py:657,693`)**: `audit_v26_dataset` only checks `surface_place_rim_ratio == 0`; it **never** gates `move(cont.center)`, `place(cont.center)`, or `move -> release`.
- **Live G2 consequence**: In `g2_core10` `libero_object_t1` seeds 0, 1, 2, the policy **verbatim imitated pack 2**:
  - `t1: lift(dz=182..205) ; move(o1.top+(-10,0,140),yaw=0) ; move(o1.center,yaw=0)`
  - Seeds 1 & 2 slammed into `o1 basket` at **`222.17 N`** and **`242.42 N > 14.00 N`** (`L2_COMPLIANT_ABORT`), followed by `move(o1.center+(0,0,40))` -> `60.53 / 84.02 N` -> FAIL!

### 1.3 `libero_10_t6` Wrong-Object Relative Offsets (72/140 G0 Errors), `here`, and `rim_*` Non-Determinism

- **`libero_10_t6` (`mug` hijacks `plate` as offset anchor)**:
  - On `ep00094–96`, the `white mug` sits **on** the `plate`. When placing the `chocolate pudding` `"to the right of the plate"` (`~100 mm` XY from plate), `next_place_oid` returns `None` (no trailing `open`) and `role_at(..., "move")` (`reannotate_v2.py:654-669`) has an **`0.08 m` cutoff**, returning `None`.
  - `resolve_ref_v25` (`:385`) ranks candidates by **3D distance**, so elevated hover/descent waypoints (`z=65–145 mm`) are closer to `mug.top`/`mug.center` (`z≈80–120 mm`) than `plate.top` (`z=20 mm`). Result: truth annotates `o3.top+(5,90,85)` / `o3.center+(5,90,5)` (`mug`), whereas the model predicts `o1.top` (`plate`) -> **47/140 frozen and 88/190 diag `objerr`** (`G0_analysis_zh.md`).
- **`here` leakage**:
  - `train.jsonl`: **`615` total `here` (`400` supervised**: `move:362, push_pull:20, grasp:18`; `l2_replan_retry` emits all 58 `carry(here)` per #5). `validation.jsonl`: `18` total (**`11/18 = 61%`** are in `libero_10_t6`, incl. `6` `push_pull(here)`!).
  - Occurs when `resolve_ref_v25` returns `None` (`xy > 0.15 m` / `|dz| > 0.25 m` / missed `role_oid`, `:381-389`, and `clean_pixel_hit` fails `:342`), falling back to `_move` (`:423-425`) -> `move(here,off=...)`.
- **Cardinal `rim_{north,south,east,west}` is NOT learnable from the prompt**:
  - `affordance.py:67-90` emits **world-frame** `rim_{north,south,east,west}` (`+y/-y/+x/-x`), and `kv_prompt_v3.py:71-76` prints only center `(x,y,z)` and anchor names — **no `rim_*` coords, no yaw, no camera-axis definition**.
  - `reannotate_v2.py:362-363` **explicitly excludes `rim_nearest`**, picking whichever cardinal side was nearest the teacher grasp (`verified_path` check: `rim_north` appears across all 4 TCP quadrants `{+x,+y:43, -x,-y:32, -x,+y:12, +x,-y:32}`; `rim_south`: `{+x,+y:57, +x,-y:7, -x,-y:8, -x,+y:2}`; `rim_west`: `{+x,-y:57, +x,+y:32, -x,+y:18}`). Worse, `augment_async.py:974-977` flips to the **opposite** cardinal rim on `longtail_robustness` retry!
  - `g0_frozen` records **`40` `rim_equiv_only` errors** (100% > 4.5 cm) masked by `eval_gates_v3.py:86-90` (`rim_equiv=True`).

### 1.4 Articulated / Long-Horizon Coverage Gap, Outdated Replay Cache & SFT Recipe

- **`v3_official_pro_sft_v26` coverage (`train.jsonl`: 689 eps / 2,808 packs / 117 tasks; `validation.jsonl`: 119 eps / 124 packs / 20 tasks; 0 frozen-val leakage confirmed)**:
  - `libero_object`: 832 packs; `libero_spatial`: 740; `libero_goal`: 663; `libero_10`: 495; `mujoco` (3W): **78 packs (2.78%)** (`stage2a verified_path:26`, `stage2a insert_repress:26`, `stage2b verified_path:26`, doubled via `v3_3w_press_v26/train_packs_2x.jsonl`).
  - **`libero_10` by task (`t0..t9`) in `train.jsonl` (packs / eps) vs `partitions.jsonl` excluded**:
    - `t0`: 75 / 17 (9 excl) | `t1`: 117 / 26 (4 excl) | **`t2`: 4 / 1 (20 excl: 13+ `unsettled RPC`, 3 interrupted)** | **`t3`: 0 / 0 (22 excl: 18 `unsettled RPC 5/8/9`)** | `t4`: 60 / 15 (10 excl) | `t5`: 56 / 14 (14 excl) | `t6`: 0 train (**29 val**, 2 excl) | `t7`: 91 / 22 (7 excl) | `t8`: 92 / 23 (8 excl) | **`t9`: 0 / 0 (27 excl: 18 `math.atan2` + 6 `math.radians`!)**.
  - **STALE REPLAY DISCOVERY (`libero_10_t9`)**: `official_action_pilot/full/00138/report.json` (`libero_10_lan_t9`, `"Unsupported: math.atan2"`) was generated **Dec 20 02:25**, **BEFORE** commit `e36c77b` (**Dec 22 14:39**) added `_NUMERIC = {"math.atan2", "math.radians", ...}` and `"arc"` to `tools/official_cells.py:25-28`! Up to **24/27 `libero_10_t9` episodes** (microwave!) were lost strictly due to running v2.6 export against the stale Dec 20 replay directory!
  - **Articulated primitives are near-zero in `train.jsonl`**:
    - `arc`: **`0` calls**! `grasp(mode="handle")`: **`6` supervised / `12` total** (100% from `libero_goal_swap_t0`!). `push_pull`: **`20` supervised / `34` total** (all pick-place tasks, 0 on drawers/doors!). Verbs `"close"`, `"microwave"`, `"door"`: **`0` packs** (#6).
    - **Direct match to `libero_10_full` failures**:
      - `t2` (stove + moka pot): all 9 epochs emitted `move(o3.top, q=(-0.5,0.5,-0.5,0.5)) | release(w=80)` -> `199.6–276.6 N > 14 N`! `train.jsonl` has **158** `q=(-0.5,0.5,-0.5,0.5)+release` packs (151 on drawer/cabinet, **0 on stove**).
      - `t3` (bowl in bottom drawer & close): dropped bowl onto **closed** `o5 cabinet` (`move(o5.top+(10,5,-20))`, `111.9 N -> 91.7 N`) — **0 packs** teach `"bottom drawer"` or `"close"`.
      - `t4` (mugs on plates): `o8 yellow and white mug` was **genuinely tracked** in `S4` turn 4 (NOT hallucinated), placed on `o2 plate` after one `209.5 N` L2 collision, then `done("ok")` fired prematurely.
  - **`libero_90` availability**: Upstream `Haodong082399/Fast-RUA-SFT-Action` (`official_action_pilot/index`: 33,932 turns across `robodojo:11,803`, `libero:8,929`, `robocasa:8,859`, `robotwin:4,341`) has **0 `libero_90` episodes**, and `import_official.py:29` regex rejects `libero_90`. **However, local artifacts already exist**:
    - `libero90_teacher_20261219` (Real): `90` eps -> `45` sim success -> **`21` replay-verified** (`38` articulated tasks: `10` sim success, only **`1` replay-verified (`t43`)**; 9 dropped by `engine replay rejected` / `unsettled RPC`).
    - `libero90_rl_20261219` (RL, #6): `90` eps -> `41` sim success -> **`23` replay-verified** (`2` articulated: `t26, t43`; union = 29 tasks, `0` `push_pull`/`arc`).
  - **NOTE on `official_action_pilot/index`**: `robocasa` (8,859 turns) and `robodojo` (11,803 turns) exist upstream in the HF dataset (no local HF cache) — potential Phase 2 articulated source (out-of-embodiment, requires careful domain check).
- **SFT recipe & inference KV-cache telemetry**:
  - `train_qlora_v3.py:55-73`: `r=32, alpha=64, dropout=0.05, max_seq_len=6144, micro_batch=1, grad_accum=16, lr=1e-4, epochs=2, warmup=0.03, wd=0.01, freeze_vision_tower=True, unfreeze_projector=True`; **no per-suite/per-augmentation sampling weights** (`plan_epoch_steps` shuffles uniformly, length-bucketed). Assistant-only loss (`:114-138`), counterfactual pre-correction masked (`:180-200`). `g0_diag` (481 packs) is strictly excluded from train (`selection_use=False`). Note: `merge_report.json` confirms `fp8_per_tensor` quantization with `rms=3.4e-4` reconstruction error.
  - **Live serving latency & KV cache (`g2_core10` & `libero_10_full`)**:
    - `g2_core10` seed 0: `N=38`, `pt p50=1740 / p90=3379 / max=4518`, `ct p50=0`, **`cache_hit = 18.9%`**, `ttft p50=688 ms / p90=1033 ms`, `lat p50=1344 ms / p90=1818 ms`.
    - `g2_core10` seeds 1–2 (GPU 0 contention): `N=71`, `pt p50=1690 / p90=2627`, `ct p50=0`, **`cache_hit = 12.3%`**, `ttft p50=828 ms / p90=1203 ms`, `lat p50=1673 ms / p90=2304 ms`.
    - `libero_10_full`: `N=84`, `pt p50=2670 / p90=4087 / max=5136`, `ct p50=896`, **`cache_hit = 34.6%`**, `ttft p50=855 ms / p90=1184 ms`, `lat p50=1559 ms / p90=2153 ms`.
    - *(Why `ct p50=0` on short episodes: Qwen3.5 GDN align cache uses **896-token blocks**; episodes start at `pt≈1214–1657`, and unaligned image/turn boundaries prevent hits until `t4+`.)*

---

## 2. Concrete v2.7 Architecture & Fix Design

### 2.1 Multi-Object Grounding: Lightweight SoM + Perception Hygiene + Richer Scene Table (Zero Extra Vision Tokens)

**Design verdict: Use ALL three complementary layers (not SoM alone!)** — fixing upstream perception corruption yields the largest accuracy gain, **SoM solves true same-label visual grounding at ZERO extra vision/prefill tokens**, and deterministic ordering/relations fix the text-table bias.

| Component | File(s) | Exact Change / Interface | Latency & KV-Cache Impact |
|---|---|---|---|
| **P0. Label regex & SAM3 prompt expansion** | `perception_daemon/segmenters.py:346-435` | 1) Normalize Unicode quotes `’/‘ -> '` in `_POSSESSIVE_RE` and strip trailing negation tokens (`not`, `never`, `without`) so `'stove’'`, `'cabinet’s middle drawer'`, `'akita black bowl not'` vanish.<br>2) Add **class-generic fallback / distractor prompts** during open-vocab seeding (or query benchmark-agnostic tabletop noun bank / SAM3 confidence gap + geometry gate) so non-cream-cheese tall bottles aren't forced into `"cream cheese"`. **Minimal-risk interface**: `extract_query_labels_from_instruction(inst) -> list[str]` + optional `max_instance_height_spread_check` or per-class `bbox` consistency filter in `object_registry.py`. | **0 ms** extra LLM prefill; +0–15 ms SAM3 batch `[EST]` if adding 2–4 generic distractor prompts (test first on RTX 4090). |
| **P1. Tabletop workspace & Z-bounds filter** | `perception_daemon/object_registry.py` (ingest gate) + `reannotate_v2.py:114` | Add configurable `workspace_bounds_xyz: tuple[tuple[float,float], ...] = ((0.05, 0.90), (-0.55, 0.55), (-0.05, 0.25))` (extendable to `z_max=0.45` only when label matches `cabinet/microwave/shelf/rack` or object is `held`). Reject/mark `out_of_workspace` instead of emitting `x=-860 mm`, `x=22 mm`, `z=429 mm` into `SceneObjectV3`! Match `Fr3`/LIBERO HAL workspace limits so `o1 microwave (22,0,20)` can never trigger 8× `workspace_boundary_breach` flushes. | **< 0.1 ms** CPU; **reduces** prompt tokens & eliminates spurious rows (`libero_10_t3` drops from 10 to ~4 real objects!). |
| **P2. Persistent Set-of-Mark (SoM) Visual ID Overlay** | New helper `perception_daemon/som_overlay.py` called in `scheduler/episode_v3.py:81-106` & `tools/augment_async.py:55-66` | Render crisp, tiny semi-transparent badge **`1`..`N`** (or `o1`..`oN`, high-contrast pill, 10–12 px font, thin contour optional) centered near each tracked `SceneObjectV3` projected centroid on the **384×384 `agentview`** frame (S2 pinned + S2 refreshes) **and optionally `wrist`**. Respect occlusion/depth ordering; skip `stale` / `id_conf < 0.35`. Use **the exact same** projection helper (`project_world_points`) for both offline SFT packing and online `StreamingEpisode._images()` (plus a train/val toggle `som_mode: "off" | "id_pill" | "id_pill_mask"`). Note: **S2 initial frame is drawn once & pinned**, preserving its SHA-256 across turns! | **0 extra vision tokens, 0 extra prefill tokens, 0 KV-cache penalty!** CPU PIL/OpenCV draw ≈ **1–3 ms/frame** `[EST]`. New S2/S1 frames already break cache at turn boundary anyway. Must **re-run SFT** so VLM learns to read badges (cannot be flipped on zero-shot without ablating). |
| **P3. Compact Scene-Table Geometry + Deterministic Ordering** | `context_manager/kv_prompt_v3.py:71-76`, `perception_daemon/spatial_graph.py:48-159` | 1) Append compact rounded bbox `sz=WxDxH` mm (only 3–4 tokens/object; instantly distinguishes flat `cream cheese` `80x50x20` from tall `milk` `60x60x140` even if SAM3 mislabels!).<br>2) Add **fixed camera-axis legend** once in `S1` PROTOCOL (`+y=right, -x=away` in LIBERO) — wait: keep `S1` prefix frozen for v2.6 compat; add to `v2.7` protocol hash.<br>3) Sort `SceneObjectV3` in `S2` deterministically by `(camera_right_r, camera_away_a)` (or add **train-only random ID permutation augmentation** `o_perm`, permuting `o1..oN` IDs consistently in scene table, SoM badges, and assistant targets!) so the model cannot memorize `o2` / `o3` positional shortcuts (`topID pred=42 vs truth=27`!).<br>4) Increase `max_rels_per_obj` from `6` to `8` for duplicate-label objects and prioritize `on:`, `leftmost/rightmost/frontmost/backmost/at_center`, and nearest landmark `near:<id>` before generic `front_of`. | **+15–30 text tokens** per episode (`+1%` of `pt p50=1740`), **< 10 ms** prefill delta `[EST]`. Preserves 896-token S1/S2 prefix alignment. |

**SoM vs Alternatives Trade-Off**:
- **SoM alone (without P0/P1)**: ❌ Still feeds `"o2 cream cheese"` at `z=67 mm` and `"o2 microwave (-854,1,9)"`! Model still collides on OOW objects and mislabels.
- **Richer text relations alone (without SoM)**: Helps `cream cheese` vs tall carton (`sz=`) and `at_center/leftmost`, **but** still loses on dense visual attributes not in text (color/label text on box, bowl-on-cookie-box vs identical bowl, exact handle orientation).
- **Recommended combo (`P0 + P1 + P2 SoM id_pill + P3 sz/perm`)**: Fixes both perception lies AND visual-ID grounding, with **~0 ms** LLM latency penalty (`0` extra image tokens) and clean train/eval parity!

### 2.2 Transpiler, Container-Anchor & `rim_*` Canonicalization (`export_official.py` / `reannotate_v2.py`)

1. **Terminal `(goto, goto)` folding before synthetic `release` (`reannotate_v2.py:727-752`, `export_official.py:477-504`)**:
   - When `ep.get("success") is True` and `holding=True` at end-of-demo (no trailing `open` RPC — **100% of `v26_merged_verified.jsonl`**), allow the final `(goto_hover, goto_drop)` pair to fold into `carry(oX.top, dz=...) ; place(oX.top, dz=..., release=1)` (or append `release(w=80)` only after `place`) when the drop XY lies within `0.06 m` of a container/surface anchor.
   - Relax `carry+place` horizontal hover-to-drop tolerance from `xy < 0.04 m` to `0.06 m` (recovers the 13 `libero_10_t7` non-folded cases) and allow `dz >= 0.01 m` (recovers 22 `spatial_t4` cases).
2. **Ban container `.center` as `move` / `place` target (`reannotate_v2.py:353-401`, `streaming_engine.py:258`)**:
   - In `_anchors(obj, motion)` (`reannotate_v2.py:353-366`), **remove `"center"` for `motion in ("carry", "place")`**, and for `motion == "move"` when `holding=True` and `obj.label` matches `_CONTAINER_LABELS` (`basket, bowl, plate, tray, box, caddy, bin, rack`), emit **`oX.top`** with explicit vertical clearance (e.g., `o1.top+(dx,dy,dz)` or `place(o1.top, dz=...)`, clamping negative drops only when verified collision-free inside open-top basket walls).
   - Update `reground_correction_lines_v25` (`reannotate_v2.py:852-870`) to pass `holding=bool(snap.get("holding"))` and apply the same container rule.
   - Runtime safety net (lightweight, coordinate with Road 2): emit a warning / clamp inside `LateBinder` when `place` or `move` targets `basket.center` with `z < top_z - 0.03` (unless explicitly `insert`).
3. **Predicate-anchored relative placement (`reannotate_v2.py:381, 654-708, 762`)**:
   - Parse the instruction's placement landmark phrase (e.g., `"to the right of the plate"` -> `"plate"`, `"on the stove"` -> `"stove"`) and pass `place_oid` into `resolve_ref_v25` even when no trailing `open` RPC exists (fallback: last holding `goto`).
   - When `holding=True` and `motion == "move"`, score candidate anchor distance using **2D XY distance** (matching `surface=True`) when the candidate matches the instruction landmark, so elevated objects sitting **on** the plate (e.g., `white mug` on `plate` in `libero_10_t6`) never hijack `plate` offsets!
4. **Canonicalize `rim_nearest` (`reannotate_v2.py:362-363`, `augment_async.py:974-977`)**:
   - Remove the exclusion of `"rim_nearest"` in `_anchors(obj, "grasp"|"approach")` when wrist yaw is free / bowl is axially symmetric, so the model stops guessing unobservable world-frame cardinal directions (`rim_north/south/east/west`)! Reserve cardinal `rim_*` strictly for retry swaps (`augment_async.py:974-977`) or camera-relative `rim_front/left/right/back` mapped dynamically via `frame_from_calibration`.
5. **Hard Export Lint Gate (`export_official.py:590-709`, `audit_v26_dataset` -> `audit_v27_dataset`)**:
   - Fail dataset publication if **ANY** of these trigger:
     - `container_center_move_count > 0` (holding `move(cont.center)`)
     - `container_center_place_count > 0` (`place(cont.center)`)
     - `move_before_release_ratio > 0.05` (non-articulated, non-`push_pull` pick-place)
     - `oow_object_count > 0` (`x < 0.04 m` or `z > 0.25 m` on non-fixture/non-held objects)
     - `dirty_label_count > 0` (curly quotes `’/‘`, trailing `" not"`)
     - `move_here_ratio > 0.12` (tightened from `0.20`)
     - *(Keep `g0_frozen` `validation.jsonl` untouched/archived as `v26_frozen` for apples-to-apples comparison, and emit a separate `v27_val` re-annotated under clean anchors!)*
6. **G0 Scorer Fix (`eval_gates_v3.py:156-174`)**:
   - Keep legacy `_pixel_hit` column for back-compat, and add parallel telemetry: `pixel_dist_px_p50/p90`, `pixel_exact_hit_rate` (`dist <= 5 px`), `depth_valid_rate`, and `strict_rim_match_rate` (without `rim_equiv` masking).

### 2.3 Articulated / Long-Horizon Data Expansion & Anti-Forgetting SFT Recipe

1. **Immediate Zero-Collection Recovery (Highest ROI)**:
   - **Re-run `batch_official.py` on `libero_10_t9` (27 eps) and any `t2/t3/t5` `Unsupported` episodes** using current `HEAD` (`official_cells.py` post-`e36c77b` supports `math.atan2`, `math.radians`, `arc`!). Expected recovery: **`15–24` `libero_10_t9` microwave episodes `[EST]`** (was `0`!).
   - **Fix `unsettled RPC` handling in `transpile_trace.py:222`** (inspect why `libero_10_t2` RPC 7 and `t3` RPC 8/9 and `libero90` `t13/t19/t24/t25/t28/t38` failed settling — contact-stop / drawer friction timeout!) and **ingest the `29` union replay-verified `libero_90` trajectories** already sitting locally (`libero90_teacher_20261219` 21 + `libero90_rl_20261219` 23, union 29, widening `import_official.py:29` `TASK` regex to accept `libero_90`).
2. **Targeted Articulated Teacher Collection (Closing `t2/t3/t9` & `handle`/`arc`/`close`)**:
   - Add a small, high-yield **scripted/teacher articulated collector** (only ~100–150 verified episodes needed!) for the exact missing skills in LIBERO-90 / LIBERO-10 train tasks (never touching the 5 frozen val families!):
     - **Drawer `open` / `place inside` / `close`** (`bottom/middle/top drawer`, `grasp(handle, mode="handle")` + `push_pull`) — covers `libero_10_t3` (currently **0** packs for `"bottom drawer"` / `"close"`).
     - **Stove knob rotation** (`grasp(knob)` + `arc` / `move(..., yaw=±450/600)`) — prevents `libero_10_t2` from copying `drawer`'s `q=(-0.5,0.5,-0.5,0.5)+release`!
     - **Microwave door `open` / `put mug in` / `close`** — covers `libero_10_t9` (currently **0** `"microwave"` packs).
   - **Fix `l2_replan_retry` anti-pattern (`augment_async.py:624-637`)**: Instead of teaching blind same-object `grip <-> center` looping (`libero_10_t1` thrash), teach **re-verify label/height via `probe` / `look("wrist")` or offset lift-back** after repeated L2 on the same target.
3. **Balanced SFT Recipe & Catastrophic Forgetting Protection (`train_qlora_v3.py`)**:
   - Add **optional `--mix-weights` (or deterministic upsampling manifest)** in `export_official.py` / `train_qlora_v3.py` rather than ad-hoc `train_packs_2x.jsonl`.
   - **Recommended v2.7 train mix (~3,400–3,700 packs total `[EST]`)**:
     - Base LIBERO-PRO v2.7 re-exported & cleaned (`~2,730` packs, incl. recovered `t9` + `dup_label` perm augs + SoM) -> **~75–80%**
     - Local `libero_90` verified + targeted articulated (`drawer open/close`, `stove knob`, `microwave`) (`~400–550` packs) -> **~12–16%** (capped **≤ 20%** to avoid overfitting/forgetting!)
     - `3w_press` (`stage2a` + `stage2a insert_repress` + `stage2b`, **~100–130 packs, ~3–4%**, slightly up from 2.78% = 78 packs because dataset grows — keep `insert_repress` intact!)
     - Keep `premature_done_guard` (≥ 150–300 packs), `grasp_miss_retry`, `probe_missing_target`, `px_missing_target`, `dispatch_rejected_recovery`, `heartbeat_keep` at **≥ v2.6 absolute counts** so `g0_diag` stays ≥ 6/7 (target **7/7** with `px_missing_target` lifted from 49 -> ~80 packs!).
   - **Training config**:
     - **Option A (recommended)**: Re-train from base BF16 checkpoint (`r=32, alpha=64, lr=8e-5, epochs=3, grad_accum=2` on 8×24G BF16 LoRA, or `r=32, lr=1e-4, epochs=2` on NF4) — required if enabling **SoM visual badges** and **new `S1` axis/schema**, since continual LoRA from v2.6 FP8-merged weights drifts calibration.
     - **Option B (fast no-SoM ablation)**: Warm-start LoRA on BF16 base with cleaned anchors + recovered `t9` + articulated packs only.
     - **Mandatory regression eval before publishing**: freeze **`v26_frozen` (`g0_frozen` 124p, read-only legacy comparison)**, **`g0_diag` (481p, ≥ 6/7 -> 7/7)**, **`3w_staged` (3/3 Stage 9/9!)**, and **`g2_core10` (3-seed, no GPU contention)**.

---

## 3. Risks, Trade-Offs, and Verification / DoD Checklist

### 3.1 Risks & Trade-Offs
1. **SoM visual-domain shift & occlusion**: Badges drawn over tiny objects (`cream cheese`, `stove knob`) can obscure visual textures or mislead the vision tower if rendered inconsistently between train and live inference. *Mitigation*: use small, offset pill badges (`10 px`, semi-transparent, placed at bbox top-corner or above centroid) with a **single shared renderer** (`som_overlay.py`) and run a clean A/B (`off` vs `id_pill`) on `g0_frozen` + `g2_core10`!
2. **SAM3 distractor-prompt false positives / latency**: Adding generic noun prompts increases SAM3 compute per tick and may introduce extra tracked IDs. *Mitigation*: only run expanded prompts at **initial S2 seed** (or keyframe `probe`), not every 12 ms tracker tick; measure seed latency (`≤ 1.0 s` budget).
3. **Aggressive `z_max` workspace filtering hiding real tall/stacked tasks**: Objects on top of cabinets (`libero_90_t10/t15/t25/t43`) legitimately sit at `z=0.25–0.40 m`. *Mitigation*: gate `z_max` by object class (`0.25 m` default tabletop, `0.50 m` when label matches `cabinet/microwave/shelf/rack` or object is `held` or supported by an elevated surface).
4. **Over-aggressive `place()` folding breaking non-vertical placements**: Relaxing `xy < 0.04 -> 0.06` or folding `basket.top` too high could drop objects on the rim. *Mitigation*: verify every newly folded trajectory through `replay_official.py` **physics replay** and check `max_grasp_place_err_m <= 10 mm`.
5. **Re-export invalidating direct v2.6 G0 apples-to-apples**: Changing `S1` PROTOCOL, `sz=`, SoM, or `rim_nearest` changes the prompt format. *Mitigation*: keep `v3_official_pro_sft_v26/validation.jsonl` **frozen read-only**; score v2.7 models on both (a) `v27_val` (same 5 frozen families, same `init_state_sha256`!) and (b) live closed-loop `g2_core10` / `libero_10_full` / `3w_staged`.
6. **`fp8_per_tensor` vs `fp8` merge config mismatch**: `HANDOFF_v26.md` notes `quant_method="fp8"` requires `FP8_QUANT=fp8 MAX_IMAGES=16` while `merge_report.json` says `"fp8_per_tensor"`; verify `merge_lora_fp8.py` metadata consistency before serving v2.7.

### 3.2 Verification & DoD Checklist (v2.7)
- [ ] **Perception & Grounding unit checks**:
  - `extract_query_labels_from_instruction` emits 0 curly quotes, 0 trailing `"not"` across all LIBERO-PRO/90 instructions.
  - `train_v27.jsonl` has **`0`** `x < 40 mm` objects, **`0`** unheld tabletop `z > 250 mm` ghosts, and **`0`** duplicate-class mislabels with `> 45 mm` height spread on `libero_object_t0/t1` sanity check.
  - `som_overlay.py` shared-renderer parity test: byte-identical badge positions between offline `export_official.py` and live `StreamingEpisode._images()`.
- [ ] **Transpiler & Export Lint (`audit_v27_dataset` PASS)**:
  - `container_center_move_count == 0`, `container_center_place_count == 0`
  - `move_before_release_ratio <= 0.05` (pick-place tasks)
  - `move_here_ratio <= 0.12`, `xyz_count == 0`, `prompt_label_conflicts == 0`
  - `libero_10_t9` train packs **`>= 15`** (recovered post-`e36c77b` replay); `libero_10_t3` + articulated packs **`>= 150`**
  - `3w_press` packs present at **`3–5%`** with `seal_success == True` and `insert_repress` retained
  - `premature_done_guard >= 250`, `px_missing_target >= 75`, `0` frozen-val-family leakage
- [ ] **Offline G0 Gates (clean run, no `git_dirty`)**:
  - `g0_diag`: **`7/7` slices PASS** (lifting `px_missing_target` from `23/31=74.2%` to `>= 75%`), `premature_done_guard = 0%`, non-regression on `grasp_miss_retry/l2_replan_retry/dispatch_rejected/probe/heartbeat`.
  - `v27_val` (5 frozen families): **`ref_obj_acc >= 90%`** (up from 77.0%), **duplicate-label `ref_obj_acc >= 82%`** (up from 55.2%), **`geom_err_bound_p90 <= 4.5 cm`** (down from 17.8 cm), plus **unmasked** `pixel_dist_px_p90` & `strict_rim_match_rate` reported.
- [ ] **Closed-Loop Live Gates (NO GPU contention, `wallclock_realtime`)**:
  - `g2_core10` (3 seeds, N=30): **`>= 21/30 (70%)`** (up from 12/30 = 40%), **`object_t1` 0 `basket.center` 200+ N crashes**, `policy_ttfa_p90_s <= 1.3 s`, `horizon_or_timeout = 0`.
  - `libero_10_full` (seed 0, optionally 3 seeds): **`>= 5/10 (50%)`** (up from 2/10 = 20%), `t9` `0` OOW flushes, `t2` no `drawer`-style `release` on stove, `flush_count <= 25`.
  - `g3_faults`: `4/4` safety gates PASS (`ghosts=0`, `stale=0`, `l3_false_triggers=0`, `l2_recovery=100%`).
  - `3w_staged`: **`3/3 (100%)` Stage 9/9 `seal_success=True`**, `0` flushes, `groove <= 2.0 mm` (strict non-regression vs `bdc73b2`).

---

## 4. Key Disagreements & Open Decisions Requiring User Approval

1. **SoM Visual ID Overlay (`P2`) — Enable in v2.7 vs Delay to v2.8?**
   - *Option A (recommended)*: Ship **`id_pill` SoM** (small badge `o1..oN` on `agentview` only, or `agentview` + `wrist`) alongside `P0+P1+P3` in v2.7. Zero extra vision tokens, zero prefill penalty, directly solves true same-label visual grounding (`spatial_t2/t3`, `val pack 9`). *Cost*: requires fresh SFT from base BF16 (cannot reuse v2.6 weights) and offline/online renderer parity.
   - *Option B (conservative)*: Ship `P0+P1+P3` (clean SAM3 prompts + workspace bounds + `sz=WxDxH` + ID permutation + anchor fixes) **without** SoM first, measure how far `ref_obj_acc` jumps from 77.0%, then add SoM only if duplicate-label accuracy stays `< 88%`.
2. **SAM3 Prompting Strategy (`P0`) — Open-Vocab Distractors vs Strict Instruction-Only?**
   - Querying only instruction nouns guarantees `"cream cheese"` mislabels milk/soup/butter! Should v2.7 add (a) a small generic tabletop distractor vocabulary (`"bottle", "box", "can", "mug", "bowl", "plate"`) at S2 seed time to force SAM3 competition, **OR** (b) stay instruction-only and rely on `sz=WxDxH` + geometric outlier rejection? *(Recommend (a) at S2 seed only; benchmark seed latency first.)*
3. **Articulated Data Source — Re-run Local Replay + Targeted Teacher vs Also Ingest RoboCasa/RoboDojo?**
   - Re-running `batch_official.py` post-`e36c77b` (recovers `libero_10_t9`!), relaxing `unsettled RPC` handling, and adding ~100–150 local LIBERO-90/10 articulated teacher demos stays 100% inside the FR3/LIBERO embodiment with zero domain shift. *Decision*: whether to additionally pull `robocasa` (8,859 turns) from `Haodong082399/Fast-RUA-SFT-Action` in v2.7 or defer cross-embodiment data to v3.0. *(Recommend deferring `robocasa` to v3.0.)*
4. **Canonical `rim_nearest` vs Camera-Relative `rim_{front,left,right,back}`**:
   - Replacing world-frame `rim_{north,south,east,west}` with `rim_nearest` (recommended for round bowls/mugs) simplifies learning and aligns with `eval_gates_v3` `rim_equiv`, **but** loses directional approach control on cluttered edges (e.g., mugs near walls). Alternative: keep directional rims but rename them **camera-relative** (`rim_front/back/left/right`) in `affordance.py`/`kv_prompt_v3.py`. Need approval before editing the v2.7 Action-Line schema.
5. **Re-baseline G0 Evaluation Suite**:
   - Fixing `basket.center`, `libero_10_t6` mug-vs-plate, `rim_nearest`, and `SoM` intentionally changes ground-truth Action-Line targets. Confirm creating a **parallel** `v3_official_pro_sft_v27/validation.jsonl` (same 5 frozen families & `init_state_sha256`, strictly untouched `v26/validation.jsonl`) and relying on **closed-loop G2 + `libero_10_full` + `3w_staged`** as the decisive cross-version arbiter.
6. **GPU Contention & Compute Budget for v2.7 Training**:
   - Confirm whether v2.7 runs **Option A** (full BF16 LoRA from base checkpoint on 8×24G, ~3 epochs, cleanest SoM/schema convergence) or **single-4090 NF4 QLoRA** (48 GB, slower, quantization noise). Also confirm stopping/isolating competing GPU 0 jobs during `g2_core10` timing gates.
