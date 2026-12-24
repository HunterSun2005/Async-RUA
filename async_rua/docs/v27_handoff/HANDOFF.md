# Async-RUA v2.6 / v2.6.1 跨服务器开发交接文档（Handoff）

> 更新时间：2026-12-25 | 仓库：`Fast-RUA` | 分支：`feat/async-pipeline` | 代码基线：`8e85469`（含 `v2.6.1 Phase A`、`3W 3/3` 与 `experimental_staged_3w`）

---

## 0. 文档导航（全部已纳入 Git 跟踪，拉取分支即可在其他服务器直接阅读）

- **本交接总览**：[HANDOFF.md](./HANDOFF.md)
- **v2.7 三路架构审计综合方案（已拍板 `1-1-2-0`，Phase A 已落地，待执行 Phase B）**：[v27_design_tri_synthesis.md](./v27_design_tri_synthesis.md)
- **三路原始独立审计报告**（含精确 `file:line` 定位、统计数据与 Phase B 详细设计）：
  - Road 1（数据 / Grounding / SFT）：[v27_design_road1_data_sft.md](./audits/v27_design_road1_data_sft.md)
  - Road 2（感知 / 跟踪 / 绑定 / 运行期）：[v27_design_road2_runtime_perception.md](./audits/v27_design_road2_runtime_perception.md)
  - Road 3（端到端系统 / Runtime vs SFT 拆分 / 评测审计）：[v27_design_road3_systems_eval.md](./audits/v27_design_road3_systems_eval.md)
- **v2.6 定量基线与诊断归档**：
  - 跨代演进对比（v1 → v2.6）：[comparison_v1_to_v26.md](./baselines/comparison_v1_to_v26.md)
  - G0 离线分析：[v26_g0_analysis_zh.md](./baselines/v26_g0_analysis_zh.md) / [v26_compare_g0.md](./baselines/v26_compare_g0.md)
  - G2 诊断记录：[v26_g2_diagnostic.md](./baselines/v26_g2_diagnostic.md)

---

## 1. 当前状态总览

### 1.1 近期核心提交链路（均已推至 `origin/feat/async-pipeline`）
- `6856fde`：修复 G0 S1 warmup 缺少 `user` role、LIBERO `Rotation` 缺失导入、`G3 F1` 双碗瞬移消歧（`near_xyz_m`）与流式触发时机。
- `bdc73b2`：按情况 A（不改 `task_3w_seal.py` 官方 Stage 1–9 口径）在 FR3 执行层实现 **三段式 `compliant_insert`（0.35× 轻放落位 → 停留确认对齐/微调防压偏 → 1.0× 坚定按压）** 与 **`place_on` 轻触停稳后松爪**，**`3w_staged` 实测升至 3/3 (100%) Stage 9/9 FULL PASS**。
- `778cfaf`：**v2.6.1 Phase A（免重训运行期加固 + 真 3D 点云 OBB/轮廓几何 + 评测加固）**（288/288 pytest 通过）：
  - 真点云 `points_xyz` / OBB `(obb_size_xy, obb_yaw_rad)` / 凸包轮廓 `contour_xy` 接入 `geometry_3d.py` → `object_registry.py` → `affordance.py`（同步输出相机相对 `rim_{front,back,left,right}` 与兼容 `rim_{north,south,east,west}`，且修正了 OpenCV `minAreaRect` 与 Panda 夹爪开合轴 90° 约定对齐）；
  - 防 `ref_ambiguous` 风暴：`peak_conf` 单调保持 + 静态遮挡保底 `0.35`、建图后 keyframe 全异步不阻塞 `_tick_lock` 并遵守 `GpuPhase.PREFILL`、`_harvest_keyframe` 直写注册表、`wait_for_keyframe(1.2s)`、`agentview`-only 建图 + 命中 prompt 缓存、LIBERO 独立 `workspace_bounds` 过滤墙面幽灵、弯引号/`"not"` 脏标签修复、遮挡 `on:` 支撑放宽；
  - 运行期状态对齐与保护：预抓取未遮挡 `held_delta_xy` 快照、容器 Z 净空钳位 + 轻触停靠（显式 `container_z_clamped` 遥测，不自动补 `release`）、首轮 `self.vision = "S1"` 去重图、delta 投影 `held` 状态行、持久化子目标 `RetryBudget`、抓后 `0.35s` L2 宽限、推测 `release`/`done` 栅栏后校验、顺序 `preopen`、轻触停稳 `place_on`（保持 `0.22 m/s` 巡航与 `60 deg/s` 不变）；
  - 评测加固：单套 realtime preflight + `eligible_for_release`；保留不可变 `profile="v26"`，并行输出 `pixel_dist_px_p50/p90`、`pixel_exact_hit_rate`、唯一/重复标签分桶、`done`/`keep` 正支持数、`px_missing_target_diag_only`。
- `8a6b5f2`：桌面扁平盘子 `p95` `top_z` 5.5 mm 保底（修复 `F0_control` `target_xyz[2]=4.88 mm < 5.0 mm` 拒派）+ `preflight.py` 本地回环绕过代理 503。
- `cff3b6b`：将 `affordance.py` 轮廓碗沿内缩从 `8 mm` 回调至 `4 mm`（修复 `v2.6.1` A/B 中 `grasp_miss_or_slip` 从 3 升至 9 的回归）。
- `8e85469`：将 `async_rua/tests/experimental_staged_3w/`（5 个 Python 文件：runner/HAL/SAM3 密封条脚本/单测）正式纳入 Git 跟踪。

### 1.2 核心实测成绩单（v2.6 基线 vs v2.6.1 运行期 + 3W 3/3）
- **权重（不入 Git，跨机需另行同步）**：`async_rua/artifacts/models/v3_official_pro_sft_v26_fp8`（28.30 GiB，启动需 `FP8_QUANT=fp8 MAX_IMAGES=16`）。
- **双臂 3W `3w_staged` (3 trials + 视频)**：
  - **3/3 (100%) Stage 9/9 `seal_success=True` FULL PASS！**
  - `groove_max_error = 1.82 / 1.68 / 1.59 mm`（全 `< 2 mm`），`4/4` 导轨接触，`press = 59.6–61.6 N`，全程 **0 flush**，`Phase 2A overlap_v2 = 0.785–0.817`，`policy_ttfa = 0.44–0.56 s`。
- **G0 离线验收（v2.6）**：
  - `g0_frozen`：`parse=100%`、`geom_contact_median=0.90 cm`；未过门槛：`ref_obj_acc=77.0%`（唯一标签 `92.2%` vs 重复标签 `55.2%`）、`ref_acc=64.9%`、`geom_p90=17.80 cm`（`libero_10_t6` 占 72/140 物体错误）。
  - `g0_diag`：6/7 诊断切片满贯，`px_missing_target = 23/31 (74.2%)`（标记轮 `10/12 = 83.3%`）。
- **G3 实时故障注入（`--backend vllm`）**：
  - `v2.6`：`4/7`（F0/F1/F3 均败）；
  - **`v2.6.1`**：**6/7 场景 PASS**，**`F0_control` 与 `F3_camera_occlusion_recovery` 均首次 `goal=True`**（预抓取 `held_delta_xy` 快照根治 55 mm 盘心偏移），`ghosts=0`、`stale=0`、`l3_false_triggers=0`（仅 `F4` `place_blocked=False` 与 `l2_recovery=3/4` 待微调）。
- **LIBERO `g2_core10` 3-Seed (`wallclock_realtime`, N=30)**：
  - `v2.6`：`12/30 (40.0%)`，`policy_ttfa_p90 = 1.24 s / 1.61 s`，`horizon_or_timeout = 4`。
  - **`v2.6.1`（修复 `cff3b6b` 4 mm 内缩之前，独占干净 GPU 0）**：
    - **`policy_ttfa_p90 = 0.68 s`**（p50 `0.60 s`，近 2× 提速！）；
    - **`horizon_or_timeout = 0`**（清零！）；
    - **`libero_spatial_t3`: `0/3 → 3/3 (100%)`**；
    - **`libero_10_t6`: `0/3 → 2/3 (67%, 0 flush)`**；
    - 总体 `10/30 (33.3%)` 仅受两项拖累：① `8 mm` 碗沿内缩致 `grasp_miss_or_slip` `3→9`（**已在 `cff3b6b` 回调至 `4 mm` 修复**）；② `libero_object_t0` 因 SAM3 重复标签错抓另一罐食物（属 Phase B SoM/干扰词范畴）。
- **LIBERO `libero_10_full` (seed 0)**：`v2.6` 为 `2/10 (20%)`（51 flushes）；`v2.6.1` 尚未在无外部干扰下补跑。

---

## 2. 环境、红线与已拍板决策

- **严禁修改**：`harness/`（以及原服务器上的 `/data0/wx/Agent/Fast-RUA/`、`/data0/miniconda3/envs/fox-vla-fr3/`）。
- **保持 untracked 隔离（不要 `git add`）**：`examples/mujoco/`（注：`async_rua/tests/experimental_staged_3w/` 已于 `8e85469` 正式入库）。
- **环境与 Pytest 规范**：
  - `eval g0` / `eval 3w` 与单测用 `.venv/bin/python`；LIBERO `eval g1/g2/g3` 用 `.venvs/libero/bin/python`。
  - 跑 pytest 必须加 `MUJOCO_GL=egl PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`（跑 `test_staged_3w_unit.py` 需带 `PYTHONPATH=<REPO_ROOT>:<REPO_ROOT>/harness/src`）。
  - 若目标服务器设置了 `http_proxy`，启动/调用本地 `:18081`/`:18301` 服务时建议 `env -u http_proxy -u https_proxy -u all_proxy`（`preflight.py` 已内置回环绕过代理）。
- **v2.7 已拍板决策组合（`1-1-2-0`）**：
  1. **决策 1 = 1**：v2.7 启用轻量 `id_pill` SoM（0 额外视觉 token）+ `sz=WxDxH` + `o_perm` + S2 种子干扰词，从 BF16 基座重训 v2.7；
  2. **决策 2 = 1**：Phase A 保留容器 Z 净空钳位 + 轻触停靠（显式 `container_z_clamped` 遥测，不自动发 `release`），Phase B 通过 SFT 根治；
  3. **决策 3 = 2**：碗/杯 `rim_*` 在 v2.7 SFT 中规范化为**相机相对方向 `rim_{front,back,left,right}`**（向后兼容旧 `rim_{N,S,E,W}`）；
  4. **决策 4 = 0（定制）**：保持 `0.22 m/s` 巡航与 `60 deg/s` 不盲改速度，优先打通真 3D 点云 + OBB/轮廓几何（Phase A 已完成落地）。

---

## 3. 在其他服务器继续开发的下一步（直接进入 Phase B：v2.7 数据管线与 SFT）

> **跨机同步提示**：Git 仅跟踪代码与本文档目录；若需在新服务器直接续跑评估或从本地数据集重训，请按需同步 `async_rua/artifacts/models/`（FP8 评估权重与 BF16 基座）及 `async_rua/artifacts/official_action_pilot/` / `libero90_*` 数据集。

1. **可选快验（验证 `cff3b6b` 4 mm 碗沿内缩修复后的完整 `v2.6.1` 基线）**：在空闲 GPU 上补跑一轮 `v2.6.1` `g2_core10 (seeds 0 1 2)` + `libero_10_full (seed 0)` + `3w_staged (3 trials)`。
2. **主线 Phase B（v2.7 数据清洗 + Grounding + 铰接补齐 + SFT 重训）**：
   - **B1 转译器与锚点规范化**（`reannotate_v2.py`, `export_official.py`, `official_corrections.py`, `action_line_parser.py`）：
     - 末尾 `holding=True` 的 `(goto_hover, goto_drop)` 折叠为 `carry(oX.top) + place(oX.top, dz=..., release=1)`，彻底消除 620 轮 `move(cont.center)` 与 2,161 次 `move→release`；
     - `libero_10_t6` 指令地标 2D XY 参照修复（解决 72/140 `g0_frozen` 物体错误）；
     - 碗/杯锚点全面切换为相机相对 `rim_{front,back,left,right}`；
     - 新增 `audit_v27_dataset` 硬门禁（`container_center_move==0`, `container_center_place==0`, `oow_objects==0`, `dirty_labels==0`）。
   - **B2 多物体 Grounding 增强**（新建 `perception_daemon/som_overlay.py`, `kv_prompt_v3.py`, `augment_async.py`, `episode_v3.py`）：
     - 离线/在线共用 `id_pill` SoM 徽章渲染器 + 紧凑 `sz=WxDxH` + 确定性场景排序 / `o_perm` ID 置换增强 + S2 种子期通用干扰词竞争；
     - 移除系统提示硬编码示例 `184,126,f=19`，新增 `post_release_verify` / `speculative_done_guard` / `second_object_reacquire` 增强。
   - **B3 铰接/长程数据恢复与防遗忘 SFT**（`batch_official.py`, `import_official.py`, `transpile_trace.py`, `train_qlora_v3.py`）：
     - 用当前 `HEAD` 重跑陈旧的 12-20 `libero_10_t9` 回放（零采集找回最多 24/27 条微波炉样本）；修复 `unsettled RPC` 并合入本地 29 条已验证 `libero_90`；补充 ~100–150 条抽屉/炉灶/微波炉铰接样本；
     - 保持 `3w_press` 占比 **3–5%**（含 `insert_repress`）、`px_missing_target >= 80` 包，5 个冻结验证家族 0 泄漏；从 BF16 基座重训 v2.7 并跑全套 G0/G2/G3/3W 验收。
