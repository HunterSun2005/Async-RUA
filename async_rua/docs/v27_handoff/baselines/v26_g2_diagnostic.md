# v2.6 G2 共享 GPU 诊断

两套结果均不计正式验收。推理使用 v2.6 FP8，realtime 档，2 个序列，4096 批次 token，16384 上下文，2.5 GiB KV 缓存，单请求最多 64 张图片。SAM3 使用批量分割和 packbits。共享 GPU 会影响实时动作与延迟。此前因 6 张图片限制中断的两个目录不参与统计。两套任务均包含 LIBERO-10 t6 种子 0，分开统计。

## g2_core10 · 20261223-152213_93ff9d3

成功 14/30（46.7%），重叠率 60.49%，策略首动作延迟 P90 为 1.651 s。参考线分别为 ≥75%、≥65%、≤1.30 s。

|任务|按种子顺序的结果|自动归因（仅失败）|
|---|---|---|
|libero_spatial_t0|失败 成功 失败|placement_or_insert_offset、grasp_miss_or_slip|
|libero_spatial_t1|成功 失败 成功|premature_done|
|libero_spatial_t2|失败 成功 失败|premature_done、grasp_miss_or_slip|
|libero_spatial_t3|失败 失败 成功|premature_done、premature_done|
|libero_spatial_t4|失败 成功 失败|l2_collision_unrecovered、horizon_or_timeout|
|libero_spatial_t5|失败 失败 失败|grasp_miss_or_slip、ref_ambiguous_drift、grasp_miss_or_slip|
|libero_object_t0|成功 成功 成功||
|libero_object_t1|成功 失败 失败|l2_collision_unrecovered、l2_collision_unrecovered|
|libero_goal_t8|成功 成功 成功||
|libero_10_t6|失败 失败 成功|premature_done、premature_done|

{'placement_or_insert_offset': 1, 'grasp_miss_or_slip': 4, 'premature_done': 6, 'l2_collision_unrecovered': 3, 'horizon_or_timeout': 1, 'ref_ambiguous_drift': 1}

## libero_10_full · 20261223-152757_93ff9d3

成功 1/10（10.0%），重叠率 48.04%，策略首动作延迟 P90 为 2.238 s。参考线分别为 ≥75%、≥65%、≤1.30 s。

|任务|按种子顺序的结果|自动归因（仅失败）|
|---|---|---|
|libero_10_t0|失败|l2_collision_unrecovered|
|libero_10_t1|失败|l2_collision_unrecovered|
|libero_10_t2|失败|horizon_or_timeout|
|libero_10_t3|失败|l2_collision_unrecovered|
|libero_10_t4|失败|premature_done|
|libero_10_t5|成功||
|libero_10_t6|失败|ref_ambiguous_drift|
|libero_10_t7|失败|grasp_miss_or_slip|
|libero_10_t8|失败|ref_ambiguous_drift|
|libero_10_t9|失败|l2_collision_unrecovered|

{'l2_collision_unrecovered': 4, 'horizon_or_timeout': 1, 'premature_done': 1, 'ref_ambiguous_drift': 2, 'grasp_miss_or_slip': 1}

## 复核说明

- Core10 按种子 0、1、2 排列，已见任务成功 6/15，冻结未见任务成功 8/15。Spatial t5 的种子 0、2 出现 grasp 结束时持物、lift 结束时未持物的轨迹。t6 的种子 0、1 在目标未达成时结束，种子 2 成功。
- LIBERO-10 全集使用种子 0。t2 首次执行因适配器缺少 SciPy Rotation 导入而中断。补齐导入后保留 t0、t1，并从 t2 续跑。计分只使用 results.jsonl 引用的完整轨迹。归档内另有一份对应 t2 中断的轨迹。运行时长元数据不含中断前的整段时间。
- 40 条记录均核对了任务与种子组合、原始种子、实时模式、唯一轨迹路径和 episode_end。重算成功率、重叠率、策略首动作延迟 P90 均与 gate.json 一致。Core10 的 16 次失败中 8 次以 episode_over 结束，8 次以 done_settled 结束。全集的 9 次失败中对应为 7 次和 2 次。自动归因属于排查线索，不能单独认定根因。
- 最终配置的服务日志在 ../v2.6/logs/vllm_realtime_shared.log，两个套件各有 gpu.csv。因外部 GPU 竞争可能改变闭环轨迹，不能据此判断与旧版之间的净变化。
