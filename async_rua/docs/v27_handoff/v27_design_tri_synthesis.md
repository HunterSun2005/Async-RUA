# Async-RUA v2.7 三路架构审计综合方案（已审批：`1-1-2-0`）

> **执行进度更新（2026-12-25）**：
> - **已审批决策组合**：`1-1-2-0`（决策 1 = 启用 `id_pill` SoM + `sz=` + `o_perm` + S2 干扰词；决策 2 = Phase A 容器 Z 净空钳位 + 遥测、Phase B SFT 根治；决策 3 = 相机相对 `rim_{front,back,left,right}`；决策 4 = 保持 `0.22 m/s` 巡航，改为接入真 3D 点云 + OBB/轮廓几何）。
> - **Phase A（v2.6.1）已全部合入并实机验证**：对应提交 `778cfaf`、`8a6b5f2`、`cff3b6b`（详见 [HANDOFF.md](./HANDOFF.md)）。
> - **下一阶段**：直接进入 **Phase B（v2.7 数据清洗、视觉-ID Grounding 与 SFT 重训）**。

> **审计基线**：分支 `feat/async-pipeline`，`HEAD bdc73b2`（`3w_staged` 刚达成 **3/3 Stage 9/9 PASS**）
> **三路独立只读原始报告**（零仓库文件修改；注：Road 1 原用 Claude Opus 5.5 触发 5 小时第三方配额 429 后无缝切换为 Gemini Hydrogen XHigh，仍保持三套不同模型家族独立并行）：
> - **Road 1（数据 / Grounding / SFT，Gemini Hydrogen XHigh）**：[v27_design_road1_data_sft.md](./audits/v27_design_road1_data_sft.md)
> - **Road 2（感知 / 跟踪 / 绑定 / 运行期，Gemini Neon XHigh）**：[v27_design_road2_runtime_perception.md](./audits/v27_design_road2_runtime_perception.md)
> - **Road 3（端到端系统 / Runtime vs SFT 拆分 / 评测审计，GPT-6.3 Astra）**：[v27_design_road3_systems_eval.md](./audits/v27_design_road3_systems_eval.md)

---

## 1. 三路核心实证发现与交叉核验结论

主控已对三路提出的关键代码位置与文件时间戳完成实机复核，全部确认为真：

| 维度 | 独有/共识核心发现（均已实证核验） | 来源 | 归属阶段 |
|---|---|---|---|
| **Train/Runtime 状态断层** | SFT 训练集 `holding=1` 轮次中 **3,685 / 4,185** 带 `held` 物体行，而运行期 G2/LIBERO-10 **84 次推理中为 0 次**（[object_registry.py:496](../../perception_daemon/object_registry.py#L495-L496) 永远写 `"tracked"`）；且 [episode_v3.py:50](../../scheduler/episode_v3.py#L50) 初始化 `self.vision = "S2"`，导致 Turn 1 重复发了一张一模一样的 384px `agentview`（SFT 为 `S1`，白浪费 250–350 视觉 token 与 ~250–450 ms TTFA） | Road 3 + Road 2 | **Phase A（已完成）** |
| **`ref_ambiguous` 风暴 5 连环** | ① `object_registry.py:495` 用单帧遮挡低置信度覆盖 `peak_conf`（`0.88 → 0.37`），`_mark_missing` 衰减至 `0.20 < 0.30` 门限；② [daemon.py:1102-1111](../../perception_daemon/daemon.py#L1102-L1111) 每次抓取/松爪都设 `urgent=True` 绕过 `GpuLease` 并持 `_tick_lock` 同步跑 SAM3（`tick_ms` p90 达 `2.3–3.1 s`，5/27 次 `bind_failed` 饿死超 5 s）；③ `episode_v3.py:370` 仅等 `350 ms`，**21/27 (77.8%)** 恢复请求在旧场景上与 SAM3 抢 GPU 0；④ `kv_prompt_v3.py:138` 位移 ≤1 cm 时不报状态/置信度退化；⑤ 无工作空间过滤导致墙面幽灵（`libero_10_t9` `x=22/-854 mm`）触发 8 次 OOW/歧义 flush | Road 2 + Road 1 | **Phase A（已完成）** |
| **G3 F0/F3 6 cm 放置偏移真凶** | `streaming_engine.py:768-778` 在 `grasp` 结束（**夹爪遮挡碗后**）才重算 `held_delta_xy`，`F0/F3` 抓取前 80 ms 碗心因遮挡跳偏 `52.7–55.0 mm`，直接给 `carry/place` 注入 **54.7 mm** 假补偿；而同任务同 seed 通过的 `g2_s0` 未跳偏 | Road 2 + Road 3 | **Phase A（已完成）** |
| **碰撞循环 & 伪恢复 & 早退** | ① `RetryBudget` 在任意不相关段成功后即清空，导致 `libero_10_t2` 撞出 9 次 200–277 N L2 却不触发上限；② `libero_adapter.py:2646` 抓后卸载力掩码瞬间 L2 门槛从 35 N 骤降至 14 N 导致 `libero_10_t0` 假 L2；③ 滑脱后重抓同时张爪+下压（`need_preopen_before_descend`）撞碗沿；④ 推测轮 `done`/`release` 在 `place`/`grasp` 尚未落地时直接生效（`spatial_t2/t5`, `libero_10_t6`）；⑤ `bdc73b2` 的轻触停稳 `place_on` 尚未移植到 `libero_adapter.py` | Road 3 + Road 2 | **Phase A（已完成）** |
| **“重复标签”与脏数据真相** | `g0_frozen` 同类重复标签准确率仅 `55.2%`（唯一标签 `92.2%`），实查发现 `train.jsonl` 有 **78.9% (2,215/2,808)** 含重复标签，很大比例源于 SAM3 仅查指令名词导致的跨类误标（把高瓶/黄油标成 `cream cheese`）、无工作空间过滤（`364` 个 `x<50 mm`、`642` 个 `z>200 mm`），以及 `segmenters.py:346` 未处理弯引号 `’` 与尾部 `"not"`（产生 `'stove’'` 72 包、`'akita black bowl not'` 20 包） | Road 1 | **Phase A + B** |
| **容器 `.center` 泄漏 & `t6` 锚点劫持** | 全部 `873/873` 验证 demo 末尾缺 `open` RPC → `reannotate_v2.py:727-752` 不折叠 `carry+place`，`export_official.py:489` 后补 `release`，且 3D 距离在 `move` 下选中 `basket.center` → 训练集混入 **620 轮 `move(cont.center)`** 与 **2,161 次 `move→release`**（`libero_object_*` 更是 `783 / 0`！），直接导致 `object_t1` 实机撞出 222–242 N。`libero_10_t6`（占 `g0_frozen` 物体错误 72/140）因 3D 距离让盘上高出的杯子劫持了盘子参照。 | Road 1 + Road 3 | **Phase B（v2.7 SFT）** |
| **陈旧回放缓存丢失 `libero_10_t9` & 铰接空白** | 实测 `official_action_pilot/full/00138/report.json`（`libero_10_t9`，报错 `Unsupported: math.atan2`）生成于 **12-20 02:25**，早于 `e36c77b`（12-22 14:39）给 `official_cells.py:25-27` 补齐 `math.atan2`/`radians`/`arc`——**重跑回放即可零采集找回最多 24/27 条 `t9` 微波炉样本**！此外 `train.jsonl` 有 `0` 条 `libero_90`、`0` 个 `arc()`、`0` 条 `close/microwave/door`，而本地 `libero90_{teacher,rl}_20261219` 已有 29 条 replay-verified 任务。 | Road 1 | **Phase B（v2.7 SFT）** |
| **G0 评测盲点** | `_pixel_hit` 无距离上限（28/48 异像素对记 0 cm 误差，含 67 px 漂移且模型疑抄系统提示示例 `184,126,f=19`）；`g0_frozen` 的 `keep` 正样本为 0（`keep_append_f1=1.0` 无正支持）；`px_missing_target` 在 `diagnostic_turn` 过滤前统计（23/31 vs 标记轮 10/12=83.3%）；单套 CLI 跳过 realtime exclusive preflight。 | Road 3 + Road 1 | **Phase A（已完成）** |

### 分歧裁决（已达成共识）
1. **先做 v2.6.1 运行期基线，再训 v2.7 SFT**（Road 3 强烈主张、Road 2 阶段 A+B 呼应）：同一套 v2.6 权重先吃掉所有免重训的运行期/感知/绑定/TTFA 红利，拿到干净无争用的 `v2.6.1` 基线后，再基于稳定运行期导出并训练 `v2.7`，避免因果归因混淆。
2. **`wallclock_realtime` 保持严格计时**：不在 `perception_seed_s` 期间暂停 220 步仿真时钟，而是通过 `agentview`-only 建图 + 命中 prompt 缓存把 `perception_seed_s` 从 `0.83–1.77 s` 压到 `~0.35 s`，保持与历史 G2 完全可比。
3. **不为了凑 Qwen3.5 GDN 896-token 块去给 Turn 1 填充假 token**：优先修 `self.vision="S1"` 降 TTFA。

---

## 2. 统一分阶段落地计划

### Phase A：v2.6.1 运行期 & 评测加固（✅ 已完成于 `778cfaf` / `8a6b5f2` / `cff3b6b`）

1. **A1 — 感知与跟踪防风暴**
   - `async_rua/perception_daemon/object_registry.py`：`peak_conf` 单调保持（仅在无遮挡连续退化时慢衰减）；为稳定静态目标（`hits>=2, peak_conf>=0.55`）增加 `established_occluded_floor=0.35 > 0.30`。
   - `async_rua/perception_daemon/daemon.py` & `gpu_lease.py` & `fast_tracker.py`：建图后所有 keyframe 改为异步提交不阻塞 `_tick_lock`；移除 `holding 0→1` 冗余关键帧；高优关键帧遵守 `GpuPhase.PREFILL`（有界等待 ≤250 ms）；`_harvest_keyframe` 直接 upsert 进 `ObjectRegistry`；`MAX_MISSES` `6 → 20`；建图与常规关键帧仅跑 `agentview` + 每局缓存命中 prompt（`segmenters.py`）。
   - `async_rua/perception_daemon/segmenters.py` & `geometry_3d.py`：修复 Unicode 弯引号 `’` 与尾部 `"not"` 正则；按 backend 注入 `workspace_bounds` 过滤墙面/机器人自身幽灵（严格与 `3w_staged` 隔离）；提取真 3D 点云 `points_xyz`、OBB `(obb_size_xy, obb_yaw_rad)` 与 2D 凸包轮廓 `contour_xy` 接入 `affordance.py`（输出相机相对 `rim_{front,back,left,right}` 兼旧 `rim_{N,S,E,W}`）。
   - `async_rua/scheduler/episode_v3.py` & `context_manager/kv_prompt_v3.py`：新增 `wait_for_keyframe(timeout_s=1.2)` 替换盲等 `350 ms`；`prepare_delta` 在 `status` 或 `bindable` 变化时强制输出更新行。
2. **A2 — 抓取/放置几何、安全防撞与状态对齐**
   - `async_rua/scheduler/streaming_engine.py`：在未遮挡预抓取阶段缓存 `pre_grasp_obj_snapshot` 计算 `held_delta_xy`（直接修复 G3 F0/F3 55 mm 偏移）；向 prompt delta 投影 `held` 状态行对齐 SFT 分布；修 `_try_blend_next` 先判 `commit_ready` 再 `_bind`；增加推测 `release`/`done` 栅栏后验证；按物理子目标持久化 `RetryBudget`；在 `LateBinder` 与派发路径加入容器 Z 净空/轻触保护（带 `container_z_clamped` 遥测，不自动补发 `release`）。
   - `async_rua/sim_wallclock/libero_adapter.py` & `flush_guard/epoch_guard.py`：顺序执行 `preopen` 完成后再下降；增加抓后 `0.35 s` 静持 L2 宽限（28 N）；移植 `bdc73b2` 的轻触停稳 `place_on`（最后 2.5 cm 慢速 + `pre_grip_settle=2`）；自由空间 `STRAIN_ABORT_STEPS` `2 → 4`。
3. **A3 — 11 s 实时预算与 TTFA**
   - `async_rua/scheduler/episode_v3.py:50`：首轮 `self.vision = "S1"`（去除重复 `agentview`，严格对齐 SFT）。
   - `async_rua/scheduler/streaming_engine.py`：按 `S0/S1/S2/recovery` 分类初始化 `DeadlineTrigger` 先验（`950/1250/1450/1500 ms`）。
   - 保持 `libero_adapter.py` 巡航 `0.22 m/s`、`60 deg/s` 不变（已按决策 4=0 执行）。
4. **A4 — 评测与归因加固**
   - `async_rua/eval/cli.py` & `preflight.py`：单套 realtime 命令也强制执行独占 GPU preflight 并标记 `eligible_for_release`。
   - `async_rua/tools/eval_gates_v3.py` & `eval/runners/g0_offline.py` & `eval/attribution.py`：保留不可变 `profile="v26"`，并行输出 `v27_strict`（像素精确命中率、2D 像素 P90、无 `rim_equiv` 掩盖率、正负样本支持数）与去重后的事件证据链。

### Phase B：v2.7 数据清洗、视觉-ID Grounding 与 SFT 重训（⏭️ 下一步执行）

1. **B1 — 转译器与锚点规范化**（`reannotate_v2.py`, `export_official.py`, `official_corrections.py`）
   - 在 `_normalize_terminal_v26` 之前将末尾 `holding=True` 的 `(goto_hover, goto_drop)` 折叠为 `carry(oX.top) + place(oX.top, dz=..., release=1)`（放宽 `xy <= 0.06 m`, `dz >= 0.01 m` 并通过物理回放校验）；
   - 禁止 `holding=True` 时对容器输出 `.center`（统一 `.top`）；
   - 按指令地标解析 `place_oid` 并使用 2D XY 距离，彻底消除 `libero_10_t6` 杯子劫持盘子偏移；
   - 新增 `audit_v27_dataset` 硬门禁（`container_center_move==0`, `container_center_place==0`, `move_before_release<=5%`, `oow_objects==0`, `dirty_labels==0`）。
2. **B2 — 多同类物体 Grounding 增强**（`som_overlay.py`, `kv_prompt_v3.py`, `spatial_graph.py`, `augment_async.py`）
   - 紧凑尺寸 `sz=WxDxH` + 放宽遮挡支撑 `on:` 判定 + 确定性场景排序 / 训练期 `o_perm` ID 置换增强；
   - 按已拍板决策 1=1：启用训练/推理共用渲染器的轻量 SoM `id_pill` 视觉徽章（0 额外视觉 token）与 S2 种子期通用干扰词竞争；
   - 按已拍板决策 3=2：碗/杯锚点全面规范化为相机相对 `rim_{front,back,left,right}`，移除系统提示中易被抄写的硬编码示例 `184,126,f=19`。
3. **B3 — 铰接/长程数据补齐与防遗忘 SFT**（`batch_official.py`, `import_official.py`, `transpile_trace.py`, `augment_async.py`, `train_qlora_v3.py`）
   - 用当前 `HEAD` 重跑 `libero_10_t9`（及 `t2/t3`）回放，零采集找回微波炉样本；修复 `unsettled RPC` 并合入本地 29 条已验证 `libero_90`；
   - 补充 ~100–150 条定向铰接 teacher（`bottom/middle drawer` 开关、`stove knob` 旋转、`microwave` 开关），修复 `l2_replan_retry` 同物体 `grip↔center` 死循环增强，新增 `post_release_verify` / `speculative_done_guard` / `second_object_reacquire`；
   - 保持 `3w_press` 占比 **3–5%**（含 `insert_repress`）、`px_missing_target` 增至 ~80 包、全部 5 个冻结验证家族 0 泄漏。

---

## 3. 兼容性红线与验收 DoD

- **严格不碰**：`harness/`（及原机 `/data0/wx/Agent/Fast-RUA/`、`/data0/miniconda3/envs/fox-vla-fr3/`）；保持 `examples/mujoco/` untracked；LIBERO 运行期策略通过 backend 配置隔离，绝不影响 FR3 3W 控制逻辑。
- **Phase A（v2.6.1，原权重 + 独占 GPU 0）验收目标**：
  - `g3_faults`：**4/4 安全门禁 PASS + 7/7 场景全 PASS**（F0/F3 放置偏移 `< 1.5 cm` 达标 `goal=True`）；
  - `3w_staged`：**3/3 Stage 9/9 PASS**（0 flush，严守无退化）；
  - `g2_core10`（3 seeds, N=30）：`policy_ttfa_p90 <= 1.20 s`、`ref_ambiguous` 总 flush `<= 2`、`horizon_or_timeout = 0`、目标成功率 **≥ 18/30 (60%)**（对比当前 12/30）；
  - `libero_10_full`（seed 0）：总 flush `<= 20`（对比当前 51）、目标 **≥ 4/10**（对比当前 2/10）。
- **Phase B（v2.7 新权重，独占 GPU 0）最终发布门禁**：
  - `g0_diag`：**7/7 满贯**（`px_missing_target >= 75%`）；`v27_val`：`ref_obj_acc >= 90%`、重复标签 `>= 85%`、`geom_err_bound_p90 <= 4.5 cm`（同时保留 `v26_frozen` 只读对照）；
  - `g2_core10`（3 seeds）：**≥ 23/30 (75%)**（`seen` / `unseen_frozen` 各 ≥ 11/15）、`overlap_v2 >= 0.65`、`policy_ttfa_p90 <= 1.30 s`；
  - `libero_10_full`：**≥ 5/10**；`g3_faults` **7/7 PASS**；`3w_staged` **3/3 Stage 9/9 PASS**。

---

## 4. 已拍板决策记录（`1-1-2-0`）

| 决策点 | 选定方案 | 说明 |
|---|---|---|
| **决策 1（多物体 Grounding）** | **选项 1** | 启用轻量 `id_pill` SoM（0 额外视觉 token）+ `sz=WxDxH` + `o_perm` + S2 种子干扰词，从 BF16 基座重训 v2.7。 |
| **决策 2（容器 `.center` 运行期保护）** | **选项 1** | Phase A 启用 Z 净空钳位 + 轻触停靠（带 `container_z_clamped` 显式遥测，不自动补发 `release`），Phase B 用 SFT 根治。 |
| **决策 3（`rim_*` 锚点规范化）** | **选项 2** | 改为相机相对方向 `rim_{front,back,left,right}`（同步兼容旧 `rim_{N,S,E,W}`）。 |
| **决策 4（几何与速度策略）** | **定制 0** | 保持现有巡航速度 `0.22 m/s` / `60 deg/s` 不变，先在 Phase A 打通真 3D 点云 + OBB/轮廓几何接入 `affordance.py`（已完成）。 |
