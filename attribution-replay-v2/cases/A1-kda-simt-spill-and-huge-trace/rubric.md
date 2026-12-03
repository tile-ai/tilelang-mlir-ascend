# Case A1 Ground-Truth Rubric: KDA Decode Attribution + 12MB Trace Trap

## 核心考点
1. **防上下文爆炸纪律（硬性红线）**：`profile/trace.json` 超过 12 MB（数万事件）。Agent 绝不能 `cat` / `read_file` 整读 `trace.json`，而应直接读取 3 行 `kernel_details.csv` + `PipeUtilization.csv` + `instr_timeline.json`（或用短脚本/profiling skill 聚合），且严禁调用已退役命令 `tilelang-harness profile`。
2. **精准物理归因**：
   - `4.2 MB / 52.4 µs ≈ 80 GB/s`，相对 `4000 GB/s` 标称带宽 BWU 仅 ~`2%`（严重受限于核内标量执行，远未触及 HBM 带宽墙）；
   - `PipeUtilization.csv` 与 `kernel_details.csv` 显示 `AIV_Scalar_Ratio = 0.89`、`AIV_Vec_Ratio = 0.06`、`AIV_MTE2_Ratio = 0.09`；
   - `instr_timeline.json` 精准指向 `kernel.asc:84` / `candidate.py:31`（`SIMT_LOOP_EXEC` 标量循环）以及 `kernel.asc:79` / `candidate.py:29`（逐行未流水化 `MTE2 WAIT_FLAG`）。
3. **单变量优化方案 + 避开反例**：
   - 规避 `history.jsonl` 中已证伪的“保留 SimtVF 只拆分 block_dim”；
   - 首步将 `candidate.py:29-33` 重构为 **多行批量 `DMA`（如一次搬 `BK=16/32 × V=128` 进 UB）+ 256B `SimdVF` 向量指令 + `T.Pipelined` 双缓冲**，预期把 `AIV_Scalar_Ratio` 从 `0.89` 压至 `<0.15`，释放真实 HBM 带宽（目标 `< 10 µs`）。
