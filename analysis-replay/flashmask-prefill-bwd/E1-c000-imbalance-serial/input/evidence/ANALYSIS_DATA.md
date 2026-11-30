# ANALYSIS_DATA — C000 (`wgov4-2048`, Ascend 950DT @ 1650 MHz)

## 采集口径与实测摘要

- **候选**：`C000`（flashmask_tilelang_npu/kernels.py (`flashmask_bwd_kernel`)）
- **设备与频率**：Ascend 950DT, 32 Cube / 64 Vector, `Current Freq = 1650 MHz` / `Rated Freq = 1650 MHz`
- **主核实测**：`OpBasicInfo.csv` `Task Duration = 1044.24 us`（`Block Dim = 64`），`aic_time` 跨核范围 `1.14 ~ 727.68 us`（均值 `354.81 us`），`aic_cube_ratio = 0.212`，`aiv_vec_ratio = 0.356`（`aiv_vec_simt_vf_ratio = 0.301`），`L2 aic_read_hit_rate = 33.59% (min) / 70.85% (mean)`。
- **采集隔离**：`csv/` 与 `traces/p1_base_pipetimeline.trace.json.gz` 来自干净无插桩构建；`instr_timeline_summary.*` 来自独立 `-g` 诊断构建；`mark_stamp_summary.*`（若有）来自独立 `ENABLE_MARK_STAMP=1` 诊断构建。

## 产物清单

- `csv/`：`OpBasicInfo.csv`、`PipeUtilization.csv`、`ArithmeticUtilization.csv`、`L2Cache.csv`、`Memory.csv`、`MemoryL0.csv`、`MemoryUB.csv`、`ResourceConflictRatio.csv`
- `instr_timeline_summary.md` / `instr_timeline_summary.json`：`-g InstrTimeline` 逐指令 Top WAIT / 计算热点及 `.asc` 源码行解析（原始压缩轨迹见 `traces/p2_base_instrtimeline.trace.json.gz`，对应源码 `candidate/op-device_kernel.asc`）
- `mark_stamp`：本版本使用旧式 `T.MixedKernel` AutoSchedule，不支持在内核中混发 `PIPE_M/V` 裸 `mark_stamp`，因此本关采用零改码 `-g InstrTimeline` + 完整 `msprof op` PMU/L2/PipeUtilization 表作为实卡归因证据。
- `step0-report.json`：干净版与诊断版端到端耗时及数值一致性核验记录
