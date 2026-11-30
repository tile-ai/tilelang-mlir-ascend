# ANALYSIS_DATA — C010 (`wgov4-2048`, Ascend 950DT @ 1650 MHz)

## 采集口径与实测摘要

- **候选**：`C010`（flashmask_tilelang_npu/balanced.py (`flashmask_balanced_bwd_kernel`)）
- **设备与频率**：Ascend 950DT, 32 Cube / 64 Vector, `Current Freq = 1650 MHz` / `Rated Freq = 1650 MHz`
- **主核实测**：`OpBasicInfo.csv` `Task Duration = 585.30 us`（`Block Dim = 32`），`aic_time` 跨核范围 `519.63 ~ 584.15 us`（均值 `545.02 us`），`aic_cube_ratio = 0.367`，`aiv_vec_ratio = 0.365`（`aiv_vec_simt_vf_ratio = 0.203`），`L2 aic_read_hit_rate = 41.64% (min) / 82.51% (mean)`。
- **采集隔离**：`csv/` 与 `traces/p1_base_pipetimeline.trace.json.gz` 来自干净无插桩构建；`instr_timeline_summary.*` 来自独立 `-g` 诊断构建；`mark_stamp_summary.*`（若有）来自独立 `ENABLE_MARK_STAMP=1` 诊断构建。

## 产物清单

- `csv/`：`OpBasicInfo.csv`、`PipeUtilization.csv`、`ArithmeticUtilization.csv`、`L2Cache.csv`、`Memory.csv`、`MemoryL0.csv`、`MemoryUB.csv`、`ResourceConflictRatio.csv`
- `instr_timeline_summary.md` / `instr_timeline_summary.json`：`-g InstrTimeline` 逐指令 Top WAIT / 计算热点及 `.asc` 源码行解析（原始压缩轨迹见 `traces/p2_base_instrtimeline.trace.json.gz`，对应源码 `candidate/op-device_kernel.asc`）
- `mark_stamp_summary.md` / `mark_stamp_summary.json`：`PipeTimeline + mark_stamp` 零屏障子阶段耗时、排队延迟与稳态 II 离线解析结果（原始压缩轨迹见 `traces/p4_stamped_pipetimeline.trace.json.gz`，映射表见 `stamp_map.json`；注：诊断插桩构建仅用于归因，正式耗时以 `csv/OpBasicInfo.csv` 与 `step0-report.json` 中 `base` 为准）。
- `step0-report.json`：干净版与诊断版端到端耗时及数值一致性核验记录
