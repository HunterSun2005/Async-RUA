# Evaluation comparison

| Version | Suite | Overall | seen | unseen_frozen | Wilson 95% CI | overlap_v2 | Policy TTFA (s) | TTFA (s) | Flushes | G0 metrics |
|---|---|---|---|---|---|---|---|---|---|---|
| eval_v3_official_pro_sft | g0_predictions | — | — | — | — | — | — | — | — | parse_valid_rate=0.999, output_tokens_p50=20, first_primitive_acc=0.858, ref_acc=0.747, geom_err_median_cm=1.53, geom_err_p90_cm=1e+06, keep_append_f1=1, py_escape_rate=0 |
| eval_v3_official_pro_sft | g1_core10 | 1/10 (10.0%) | 1/5 (20.0%) | 0/5 (0.0%) | 1.8% – 40.4% | 0.395 | 0.933 | 1.37 | 6.3 | — |
| eval_v3_official_pro_sft | g2_core10 | 3/10 (30.0%) | 2/5 (40.0%) | 1/5 (20.0%) | 10.8% – 60.3% | 0.44 | 1.03 | 1.51 | 3.1 | — |
| eval_v3_official_pro_sft_v2 | g0_sample60 | — | — | — | — | — | — | — | — | parse_valid_rate=1, output_tokens_p50=20, first_primitive_acc=0.788, ref_acc=0.587, geom_err_median_cm=2.61, geom_err_p90_cm=1e+06, keep_append_f1=1, py_escape_rate=0 |
| eval_v3_official_pro_sft_v2 | g2_core10 | 4/10 (40.0%) | 1/5 (20.0%) | 3/5 (60.0%) | 16.8% – 68.7% | 0.521 | 0.852 | 1.3 | 1.5 | — |
| eval_v3_official_pro_sft_v2/e1 | g2_core10 | 5/10 (50.0%) | 2/5 (40.0%) | 3/5 (60.0%) | 23.7% – 76.3% | 0.531 | 0.71 | 1.12 | 2.7 | — |
| eval_v3_official_pro_sft_v25 | g0_sample60 | — | — | — | — | — | — | — | — | parse_valid_rate=1, output_tokens_p50=27, first_primitive_acc=0.925, ref_acc=0.62, geom_err_median_cm=4, geom_err_p90_cm=1e+06, keep_append_f1=0.983, py_escape_rate=0, ref_obj_acc=0.766, done_f1=1, geom_err_bound_p90_cm=—, geom_bound_pairs=0 |
| eval_v3_official_pro_sft_v25 | g2_core10 | 6/10 (60.0%) | 3/5 (60.0%) | 3/5 (60.0%) | 31.3% – 83.2% | 0.525 | 0.753 | 1.2 | 1.4 | — |
| eval_v3_official_pro_sft_v25/done_guard | g2_core10 | 4/10 (40.0%) | 2/5 (40.0%) | 2/5 (40.0%) | 16.8% – 68.7% | 0.493 | 0.617 | 1.06 | 2 | — |
| eval_v3_official_pro_sft_v25/q4 | g2_core10 | 5/10 (50.0%) | 2/5 (40.0%) | 3/5 (60.0%) | 23.7% – 76.3% | 0.544 | 0.972 | 1.56 | 1.3 | — |
| eval_v3_official_pro_sft_v25/v251 | g2_core10 | 4/10 (40.0%) | 3/5 (60.0%) | 1/5 (20.0%) | 16.8% – 68.7% | 0.569 | 1 | 1.79 | 1.1 | — |
| eval_v3_official_pro_sft_v25/v251b | g2_core10 | 4/10 (40.0%) | 2/5 (40.0%) | 2/5 (40.0%) | 16.8% – 68.7% | 0.54 | 1.09 | 1.89 | 0.5 | — |
| eval_v3_official_pro_sft_v25 | libero_10_full | 0/10 (0.0%) | 0/6 (0.0%) | 0/1 (0.0%) | 0.0% – 27.8% | 0.248 | 0.996 | 1.64 | 10 | — |
| eval_v3_official_pro_sft_v25/v251 | libero_10_full | 0/10 (0.0%) | 0/6 (0.0%) | 0/1 (0.0%) | 0.0% – 27.8% | 0.34 | 1.06 | 1.92 | 6.4 | — |
| v2.6 | g2_core10 | 5/10 (50.0%) | 2/5 (40.0%) | 3/5 (60.0%) | 23.7% – 76.3% | 0.557 | 1.14 | 1.14 | 0.9 | — |
| v2.6 | libero_10_full | 2/10 (20.0%) | 2/6 (33.3%) | 0/1 (0.0%) | 5.7% – 51.0% | 0.406 | 1.22 | 1.22 | 5.1 | — |
| v2.6 | g0_frozen | — | — | — | — | — | — | — | — | parse_valid_rate=1, output_tokens_p50=29, first_primitive_acc=0.929, first_primitive_acc_nontrivial=0.929, ref_acc=0.649, ref_acc_strict=0.585, ref_acc_rim_equiv=0.649, geom_err_median_cm=2, geom_err_p90_cm=31.6, keep_append_f1=1, py_escape_rate=0, ref_obj_acc=0.77, done_f1=1, geom_err_contact_median_cm=1.1, geom_err_hover_median_cm=2.35, sentinel_rate=0.0481, geom_err_finite_median_cm=1.82, geom_err_finite_p90_cm=17.8, geom_err_bound_median_cm=1.82, geom_err_bound_p90_cm=17.8, geom_err_bound_contact_median_cm=0.9, geom_err_bound_contact_p90_cm=31.6, geom_err_bound_hover_median_cm=2.12, geom_bound_pairs=752, geom_target_pairs=790, geom_bound_coverage=0.952 |

## Paired task flips

| Suite | Versions | Paired | FAIL -> PASS | PASS -> FAIL | McNemar exact p | Failure taxonomy shift |
|---|---|---|---|---|---|---|
| g2_core10 | eval_v3_official_pro_sft → eval_v3_official_pro_sft_v2 | 10 | 3 libero_object_t0 (seed 0, attempt 0), libero_object_t1 (seed 0, attempt 0), libero_spatial_t1 (seed 0, attempt 0) | 2 libero_spatial_t0 (seed 0, attempt 0), libero_spatial_t2 (seed 0, attempt 0) | 1 | grasp_miss_or_slip -1, horizon_or_timeout -3, l2_collision_unrecovered +0, placement_or_insert_offset +2, ref_ambiguous_drift +1 |
| g2_core10 | eval_v3_official_pro_sft → eval_v3_official_pro_sft_v2/e1 | 10 | 3 libero_object_t1 (seed 0, attempt 0), libero_spatial_t1 (seed 0, attempt 0), libero_spatial_t5 (seed 0, attempt 0) | 1 libero_spatial_t0 (seed 0, attempt 0) | 0.625 | grasp_miss_or_slip +0, horizon_or_timeout -1, l2_collision_unrecovered +0, parse_invalid +1, placement_or_insert_offset -1, ref_ambiguous_drift -1 |
| g2_core10 | eval_v3_official_pro_sft → eval_v3_official_pro_sft_v25 | 10 | 4 libero_object_t0 (seed 0, attempt 0), libero_object_t1 (seed 0, attempt 0), libero_spatial_t1 (seed 0, attempt 0), libero_spatial_t3 (seed 0, attempt 0) | 1 libero_spatial_t2 (seed 0, attempt 0) | 0.375 | grasp_miss_or_slip +0, horizon_or_timeout -3, l2_collision_unrecovered -1, parse_invalid +2, placement_or_insert_offset +0, ref_ambiguous_drift -1 |
| g2_core10 | eval_v3_official_pro_sft → eval_v3_official_pro_sft_v25/done_guard | 10 | 3 libero_object_t1 (seed 0, attempt 0), libero_spatial_t1 (seed 0, attempt 0), libero_spatial_t3 (seed 0, attempt 0) | 2 libero_spatial_t0 (seed 0, attempt 0), libero_spatial_t2 (seed 0, attempt 0) | 1 | dispatch_rejected_loop +1, grasp_miss_or_slip -1, horizon_or_timeout -3, l2_collision_unrecovered -1, parse_invalid +2, placement_or_insert_offset +2, ref_ambiguous_drift -1 |
| g2_core10 | eval_v3_official_pro_sft → eval_v3_official_pro_sft_v25/q4 | 10 | 4 libero_object_t0 (seed 0, attempt 0), libero_object_t1 (seed 0, attempt 0), libero_spatial_t1 (seed 0, attempt 0), libero_spatial_t3 (seed 0, attempt 0) | 2 libero_spatial_t0 (seed 0, attempt 0), libero_spatial_t2 (seed 0, attempt 0) | 0.688 | grasp_miss_or_slip +1, horizon_or_timeout -2, l2_collision_unrecovered -1, placement_or_insert_offset +1, ref_ambiguous_drift -1 |
| g2_core10 | eval_v3_official_pro_sft → eval_v3_official_pro_sft_v25/v251 | 10 | 3 libero_object_t0 (seed 0, attempt 0), libero_spatial_t1 (seed 0, attempt 0), libero_spatial_t3 (seed 0, attempt 0) | 2 libero_goal_t8 (seed 0, attempt 0), libero_spatial_t2 (seed 0, attempt 0) | 1 | grasp_miss_or_slip +1, horizon_or_timeout -2, l2_collision_unrecovered +0, placement_or_insert_offset +1, ref_ambiguous_drift -1 |
| g2_core10 | eval_v3_official_pro_sft → eval_v3_official_pro_sft_v25/v251b | 10 | 3 libero_object_t0 (seed 0, attempt 0), libero_spatial_t1 (seed 0, attempt 0), libero_spatial_t3 (seed 0, attempt 0) | 2 libero_spatial_t0 (seed 0, attempt 0), libero_spatial_t2 (seed 0, attempt 0) | 1 | grasp_miss_or_slip +1, horizon_or_timeout -2, l2_collision_unrecovered -1, l3_estop +1, placement_or_insert_offset +1, ref_ambiguous_drift -1 |
| libero_10_full | eval_v3_official_pro_sft_v25 → eval_v3_official_pro_sft_v25/v251 | 10 | 0 — | 0 — | 1 | dispatch_rejected_loop -1, grasp_miss_or_slip +4, l2_collision_unrecovered +2, parse_invalid -6, placement_or_insert_offset +0, ref_ambiguous_drift +1 |
| g2_core10 | eval_v3_official_pro_sft → v2.6 | 10 | 3 libero_object_t0 (seed 0, attempt 0), libero_object_t1 (seed 0, attempt 0), libero_spatial_t1 (seed 0, attempt 0) | 1 libero_spatial_t2 (seed 0, attempt 0) | 0.625 | grasp_miss_or_slip +0, horizon_or_timeout -3, l2_collision_unrecovered +0, placement_or_insert_offset -1, premature_done +2, ref_ambiguous_drift +0 |
| libero_10_full | eval_v3_official_pro_sft_v25 → v2.6 | 10 | 2 libero_10_t5 (seed 0, attempt 0), libero_10_t8 (seed 0, attempt 0) | 0 — | 0.5 | dispatch_rejected_loop -2, grasp_miss_or_slip +2, l2_collision_unrecovered +2, parse_invalid -6, placement_or_insert_offset -1, premature_done +1, ref_ambiguous_drift +2 |

## Comparability

- Legacy overlap uses idle gaps and is excluded from overlap_v2.
- Offline policy TTFA starts at first inference when loop-ready is absent.
- Offline-recomputed overlap_v2 uses finished inference and recorded motion.
- g0_predictions is a legacy validation set. Check split and sample size against g0_frozen.
- g0_sample60 is a legacy validation set. Check split and sample size against g0_frozen.
