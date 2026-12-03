---
name: ascend950-device-profiling
description: 在 Ascend950 实卡上完成流水线到源码的直接归因：使用 TileLang 纯 Python mark_stamp<pipe> 配合 msprof op PipeTimeline 测量子阶段耗时与排空延迟，并用零改码 InstrTimeline (-g) 与 Source,PCSampling (-g) 定位 Top WAIT/指令源码行，配套离线 JSON/Markdown 解析脚本。
---

# Ascend950 实卡流水与源码归因

本 Skill 提供 Ascend950 真实硅片上的**三模式流水-源码归因**工作流，用于直接回答“哪个硬件 pipe 在哪一行源码发生空泡或阻塞”，显著缩短实卡优化定位周期，并弥补离线仿真模型（CAModel）与真实硬件之间的偏差。

## 接入 Harness

- **采集归属**：在已绑定的设备环境中按需采集，记录候选、case、构建版本、采集命令和原始产物。
- **消费归属**：使用 `tilelang-optimize` 离线分析本 Skill 产出的原始 `trace.json`、`stamp_map.json`、保存的 `.asc` 及解析报告；离线脚本仅依赖 Python 3 标准库，无需 NPU 硬件。
- **与仿真/Roofline 分工**：开局先用 `tilelang-harness roofline --target ascend` 定天花板；单核早期微架构实验可用 [ascend950-simulation](../ascend950-simulation/SKILL.md)；当需要真实 L2/HBM/FIXP 竞争下的精确阶段耗时与 `.asc` 阻塞源码行时，直接启用本 Skill 的实卡归因。
- **评测隔离红线**：带 `-g` 调试符号或带 `mark_stamp` 插桩的构建属于**纯诊断构建（diagnostic-only）**，必须记录独立构建身份；**严禁**将诊断构建的耗时替代干净无插桩候选的正式性能验收数据或标杆分母。

## 三种实卡归因模式选型

先核对绑定环境中 `msprof op --help` 的实装支持列表（不同 CANN 版本支持的参数集合可能不同；实测已验证环境为 CANN 9.3 / Ascend950 `__NPU_ARCH__ == 3510`）：

| 模式 | 源码改动 | `msprof op --aic-metrics` | 回答的核心问题 | 已知约束与适用边界 |
| --- | --- | --- | --- | --- |
| **1. `PipeTimeline + mark_stamp`** | 仅 2 行 TileLang 宏 + 诊断开关 | `Default,PipeTimeline` | 各业务阶段（如 `QK`/`dP`/`dQ`/`FIXP`/`fast vs slow VEC`）在真实硬件上的精确耗时、`SCALAR` 发射与硬件执行排队延迟、分支命中率、稳态迭代 II；实测开销约 `+0.45%` | 仅在 `PIPE_M`/`PIPE_V`/`PIPE_FIX`/`PIPE_S` 上零屏障；`PIPE_MTE1/2/3` 会隐式插入 `pipe_barrier`；不可与 `InstrTimeline` 同次启用 |
| **2. `InstrTimeline (-g)`** | **零改码**（仅诊断构建加 `-g` 并保存 `.asc`） | `InstrTimeline` | 逐指令真实时间戳 + `pc_addr` + `.asc` 行号调用栈，直接产出 **Top WAIT 阻塞源码行** 与 `MMAD`/`VF`/`LOAD`/`MOV` 分布 | 每核每 pipe 硬上限 **1024 条指令**（长序列会被截断）；优先用于短/中 shape 或配合 `--instr-timeline-pipe` / `MetricsProfStart/Stop` 窗口；不可与 `PipeTimeline` 同次启用 |
| **3. `Source,PCSampling (-g)`** | **零改码**（仅诊断构建加 `-g`） | `Source,PCSampling` | 全长度实卡下逐源码行 `Instructions Executed` 与 `Stall Sampling` 分类（`Scoreboard_Not_Ready`、`Resource_conflict`、`IBuf_Empty`、`Register_bank_conflict` 等） | 统计采样粒度（输出在 `visualize_data.bin` 供 MindStudio Insight 或匹配版本导出器查看），无逐条指令时序 |

> **CLI 平台提醒**：在 Ascend950 实卡上，`--aic-metrics=TimelineDetail --dump=true` 不被支持（报错 `Unexpected argument --dump`）；`mark_stamp` 实卡流水应始终使用 `PipeTimeline`。

## 模式 1：`PipeTimeline + mark_stamp` 打标规范

完整可复用的 TileLang 宏与 `stamp_map.json` 模板见 [mark_stamp 宏与契约](references/mark-stamp-macros.md)。

### 硬件指令与编码语义

在 Ascend950 CANN 头文件（`__clang_cce_aicore_functions.h` 与 `asc_aicore_time_impl.h`）中：

- `bisheng::cce::mark_stamp<PIPE>(uint16_t id)` 仅发射单条硬件指令 `DFX_REGION.{M,V,FIX,S,...}`（12-bit `id` 范围 `0..4095`）。
- **配对区间编码（推荐）**：
  - 起点：`tag | 0x400`（`1024 + tag`，`tag` 取 `1..1023`）
  - 终点：`tag | 0xc00`（`3072 + tag`）
  - `msprof op --aic-metrics=Default,PipeTimeline` 原生将配对起止点解码为 `Region<tag>`，同时出现在 `SCALAR`（发射区间）和目标执行 pipe（如 `CUBE`/`FIXP`/`VECTOR`）上。
- **单点打标编码**：直接传 `tag`（`1..1023`），在 trace 中生成单周期 `MarkStamp<tag>` 事件，适合统计迭代步距（稳态 II）或事件触发次数。

### 六条硬安全规则

1. **只对 `PIPE_M`、`PIPE_V`、`PIPE_FIX`、`PIPE_S` 在热循环内打标**：编译器在这四个 pipe 上**不插入任何 `pipe_barrier`**，实测对紧密流水几乎无扰动。**严禁**在稳态热循环中对 `PIPE_MTE1`、`PIPE_MTE2`、`PIPE_MTE3` 使用 `mark_stamp`，因为 `bisheng` 会在 `__dfx_region` 前自动插入 `pipe_barrier(pipe)`，会人为破坏 MTE 重叠并制造假空泡（仅在独立微基准测量 MTE 单段时可破例并显式注明）。
2. **仅在显式 `T.Cube()` / `T.Vector()` 作用域内按核发射对应 Pipe**：在旧式 `T.MixedKernel`（AutoSchedule）中，裸 `T.call_extern` 会被广播到 AIC 与 AIV 两侧，`bisheng` 会因在 AIC 侧遇到 `mark_stamp<PIPE_V>` 触发 `static_assert` 编译失败。对 `T.MixedKernel` 内核应优先使用零改码 `-g InstrTimeline` 与 `Source,PCSampling`。
3. **控制热循环打标密度，防止 BIU 硬件 FIFO 丢包**：实测表明在极紧循环内单核每秒发射超过 ~15–20 次 `DFX_REGION`（例如每 `0.86 us` 打 9 个区间 + 1 个单点）会打满 `PipeTimeline` 的 BIU 上报通道，导致 ~20% `MarkStamp` 起止丢包；建议单核每轮稳态循环控制在 **≤ 6–8 个关键区间**（实测 `1.6 us` 步距打 6 个区间达 100% 无丢包、开销仅 `+0.45%`）。
4. **必须用诊断开关隔离**：所有打标代码须由环境变量或编译参数（如 `ENABLE_MARK_STAMP=1`）控制，默认关闭；正式候选提交与验收构建完全不发射 `mark_stamp`。
5. **上卡前离线核查生成的 `.asc` 源码**：调用 `kernel.get_kernel_source()` 并统计每个 `mark_stamp<...>(...)` 出现次数与起止配对，防止同名代码片段（如共用 `T.gemm(...)` 行）被重复或错位包裹。
6. **必须输出 `stamp_map.json` 伴随文件**：固定记录 `tag -> {name, pipe, kind, source}`，与 trace 同目录交付，避免离线分析时靠记忆猜 `Region11` 对应哪段代码。

### 采集命令模板

```bash
ENABLE_MARK_STAMP=1 msprof op \
  --aic-metrics=Default,PipeTimeline \
  --kernel-name=REAL_KERNEL --launch-count=1 \
  --launch-skip-before-match=VERIFIED_SKIP --replay-mode=kernel \
  --output=DIAG_OUT_PIPELINETIMELINE \
  python3 operator_worker.py --mode=msprof --case=CASE_ID
```

## 模式 2 & 3：零改码 `InstrTimeline` 与 `Source,PCSampling`

1. **在诊断构建中加 `-g` 并持久化 `.asc`**：TileLang 默认 JIT 会在临时目录生成 `/tmp/.../tl_kernel.asc` 后清理。采集脚本必须在同一次运行中将 `kernel.get_kernel_source()` 保存为伴随文件（如 `op-device_kernel.asc`），否则离线脚本只能看到 `tl_kernel.asc:<line>` 而无法直接展示源码内容。
2. **分开采集 `InstrTimeline` 与 `PipeTimeline`**：工具禁止两者在同一条 `msprof op` 命令中共存。
3. **控制 `InstrTimeline` 的 1024 条指令上限**：
   - 优先选取代表性短/中序列 case（如 1K/2K）以覆盖完整稳态循环；
   - 若单核某 pipe 超出 1024 条指令，可在诊断构建中使用 `bisheng::cce::metrics_prof_start()` / `metrics_prof_stop()` 截取稳态窗口，或按工具帮助加 `--instr-timeline-pipe=<PIPE>` 聚焦关键 pipe。

```bash
# 模式 2：逐指令流水 + 源码行归因（零改码，仅 -g 诊断构建）
DIAG_DEBUG_INFO=1 msprof op \
  --aic-metrics=InstrTimeline \
  --kernel-name=REAL_KERNEL --launch-count=1 \
  --launch-skip-before-match=VERIFIED_SKIP --replay-mode=kernel \
  --output=DIAG_OUT_INSTR \
  python3 operator_worker.py --mode=msprof --case=SHORT_OR_MID_CASE

# 模式 3：全长度逐行 Stall Sampling（零改码，仅 -g 诊断构建）
DIAG_DEBUG_INFO=1 msprof op \
  --aic-metrics=Source,PCSampling \
  --kernel-name=REAL_KERNEL --launch-count=1 \
  --launch-skip-before-match=VERIFIED_SKIP --replay-mode=kernel \
  --output=DIAG_OUT_PCSAMP \
  python3 operator_worker.py --mode=msprof --case=FULL_CASE
```

## 离线解析脚本（Python 3 标准库）

脚本位于本 Skill 的 `scripts/` 目录，可直接在无卡环境中运行：

```bash
# 1. 解析 PipeTimeline + mark_stamp trace（输出阶段耗时、SCALAR→执行排队延迟、稳态 II 与完整性审计）
python3 .agents/skills/ascend950-device-profiling/scripts/parse_mark_stamp.py \
  --trace /path/to/OPPROF_PIPELINETIMELINE \
  --stamp-map /path/to/stamp_map.json \
  --output-json /path/to/mark_stamp_summary.json \
  --output-md /path/to/mark_stamp_summary.md

# 2. 解析 InstrTimeline trace（输出 Top WAIT 阻塞源码行、计算/搬运热点与 1024 截断审计）
python3 .agents/skills/ascend950-device-profiling/scripts/parse_instr_timeline.py \
  --trace /path/to/OPPROF_INSTR \
  --asc /path/to/op-device_kernel.asc \
  --log /path/to/msprof_instr.log \
  --top 20 \
  --output-json /path/to/instr_summary.json \
  --output-md /path/to/instr_summary.md
```

## 交付与分析检查清单

- `ANALYSIS_DATA.md` 中明确区分干净性能验收构建与诊断构建身份（`-g` / `ENABLE_MARK_STAMP`）。
- 交付原始 `OPPROF_*` 目录（含 `trace.json`、`visualize_data.bin`）、`msprof` 日志、保存的 `.asc`、`stamp_map.json` 及两个解析脚本生成的 JSON/Markdown 摘要。
- 阅读解析摘要时先看 `warnings`：
  - 若 `parse_mark_stamp.py` 报告未配对起止标、缺失 tag 或 `MTE*` 隐式屏障告警，先修正打标再下结论；
  - 若 `parse_instr_timeline.py` 报告某 `(core, pipe)` 触发 1024 截断，结论须限定在已观测时间窗口内，不得外推为整 kernel 占比。
- 将观测到的最长子阶段或 Top-WAIT `.asc` 行映射回 TileLang 源码，形成可证伪的下一轮优化假设交给 `tilelang-optimize` 验证，并用干净无插桩同批 AB/BA 配对实测裁决收益。


### 设备 L2 刷缓

默认按设备或对应 SKU 给出的 L2 字节数分配两倍大小的刷缓缓冲区。已知设备容量时，可通过 `TILELANG_HARNESS_FLUSH_BYTES` 显式指定足以覆盖 L2 的缓冲区字节数。未知容量使用 128 MiB 作诊断性刷缓。容量未确认或缓冲区分配失败时，基线与候选耗时可用于定位；正式比较需要使用已确认的刷缓配置重新冻结。
