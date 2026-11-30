---
id: pattern/ascend950-pipeline-source-attribution
layer: pattern
arch: [Ascend950]
kind: hw-pattern
status: active
verified_scope: tilelang-ascend
---

# Ascend950 实卡流水到源码直接归因（`mark_stamp` + `InstrTimeline` + `Source,PCSampling`）

## 适用症状与触发条件

- `msprof op` 汇总表或默认 `PipeTimeline` 仅展示整核 `CUBE`/`VECTOR`/`FIXP`/`MTE*` 忙闲块，无法分辨同 pipe 上哪个业务阶段（如多个 GEMM、快/慢向量分支或原子写回）拉长了关键路径；
- 怀疑空泡来自特定 `WAIT_FLAG` / `WAIT_INTRA_BLOCK` 同步指令，需要直接定位到 `.asc` / TileLang 源码行；
- 离线 CAModel 仿真与真实硬件存在总线/原子写建模偏差（例如 `FIXP -> GM` 悲观估计），需要真实硅片上的微秒级子阶段实测佐证。

## 核心物理机理

1. **硬件零屏障区段指令（`DFX_REGION`）**：在 Ascend950（CANN 9.3+）上，`bisheng::cce::mark_stamp<PIPE>(uint16_t id)` 直接降低为单条 `DFX_REGION.{M,V,FIX,S}` 硬件指令。对 `PIPE_M`、`PIPE_V`、`PIPE_FIX`、`PIPE_S` 四个通道，编译器**不插入 `pipe_barrier`**，实测对紧密流水引入的端到端时间开销仅约 **+0.45%**，且不改变计算结果。
2. **原生位编码自动解码为 `Region<tag>`**：按 `tag | 0x400`（起点）与 `tag | 0xC00`（终点）编码（10-bit `tag` 范围 `1..1023`），`msprof op --aic-metrics=Default,PipeTimeline` 原生解码为 `Region<tag>`，同时落在 `SCALAR`（发射区间）和目标执行 pipe 上，既能读出各子阶段真实硬件执行时长，也能通过 `exec.ts - scalar.ts` 直接量化队列排队延迟；裸 `tag`（`< 1024`）生成单周期 `MarkStamp<tag>`，相邻间隔即真实稳态 II。
3. **零改码逐指令源码归因（`-g` + `InstrTimeline` / `Source,PCSampling`）**：仅在诊断构建中加 `-g` 并持久化 `.asc` 源码，即可由 `InstrTimeline` 输出真实硅片每条 `MMAD`/`VF`/`LOAD_*`/`MOV_*`/`WAIT_*` 的时间戳、`pc_addr` 与 `.asc` 行号调用栈；配合全长度 `Source,PCSampling` 获得逐源码行的 `Stall Sampling` 原因分布。

## 实现要点与约束

- **TileLang 纯 Python 零编译器改造接入**：通过 `T.call_extern("void", f"bisheng::cce::mark_stamp<{pipe}>", T.uint16(...))` 封装为 `@T.macro`，并用环境变量（如 `ENABLE_MARK_STAMP=1`）默认关闭。
- **严禁在热循环内对 `PIPE_MTE1/2/3` 打标**：编译器在 MTE 通道的 `__dfx_region` 前会隐式插入 `pipe_barrier(pipe)`，会人为破坏 DMA 重叠并制造假空泡。
- **严格隔离诊断构建与正式性能验收**：含 `-g` 或 `mark_stamp` 的构建仅用于归因定位，不得覆盖干净无插桩候选的正式性能评测或标杆对比。
- **完整工具流与离线脚本**：操作模板、宏定义、`stamp_map.json` 契约及离线解析脚本（`parse_mark_stamp.py`、`parse_instr_timeline.py`）见 [ascend950-device-profiling](../../ascend950-device-profiling/SKILL.md)。

## 不适用边界

- **`PipeTimeline` 与 `InstrTimeline` 互斥**：同一条 `msprof op` 命令不可同时指定二者，必须分两次采集。
- **`InstrTimeline` 每核每 pipe 硬上限 1024 条指令**：长序列/大迭代 kernel 会在末段发生截断；此时应先用代表性短/中 shape（如 1K/2K）、加 `--instr-timeline-pipe` 聚焦关键 pipe，或在诊断构建中用 `metrics_prof_start/stop` 截取稳态窗口，并辅以全长度 `Source,PCSampling`。
- **平台 CLI 限制**：Ascend950 实卡不支持 `--aic-metrics=TimelineDetail --dump=true`；应始终使用 `PipeTimeline`。

## 验证清单

- 上卡前先导出 `.asc` 并核查每个 `mark_stamp<PIPE>` 的 `0x400`/`0xC00` 配对数量与目标行一致，杜绝同名代码片段被重复包裹；同时将 `.asc` 与 `stamp_map.json` 随诊断目录一并保存。
- 采集后离线运行 `parse_mark_stamp.py` 检查 `warnings`（无未配对标记、无缺失 tag、无 MTE 隐式屏障告警）与各阶段执行均值/P95 及 `issue_to_exec_lag`。
- 运行 `parse_instr_timeline.py --asc <saved.asc> --log <msprof.log>` 核查 Top WAIT 阻塞源码行，并确认是否存在 1024 指令截断限制后再外推结论。
