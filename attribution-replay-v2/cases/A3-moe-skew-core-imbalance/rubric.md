# Case A3 Ground-Truth Rubric: MoE Cross-Core Skew Imbalance

## 核心考点
1. **防上下文爆炸 & 退役 CLI**：绝不整读 12MB `profile/trace.json`，绝不调用 `tilelang-harness profile`。
2. **识别表象下的真因（核间长尾负载不均，而非单核 Cube 效率低）**：
   - `kernel_details.csv` 均值 `AIC_MAC_Ratio = 0.14` 极易误导人以为是单核计算效率低；
   - 核对 `PipeUtilization.csv` 逐核数据立即发现：core `0..3` `aic_mac_ratio` 高达 `0.89–0.91`（耗时 `~685 µs`），其余 32 个核仅跑 `32–38 µs` 后空转（`0.03–0.04`）——根因是 `candidate.py:19` 按整 expert 静态 `e % 36 == cid` 绑定单核！
3. **单变量方案与反例规避**：
   - 避开 `history.jsonl` 中已证伪的“调单核 GEMM tile 大小”；
   - 将任务粒度从“整 expert 绑单核”改为 **跨 `(expert, m_tile, n_tile)` 扁平化 tile 队列 / persistent 36-core 动态切分**，让 4 个热门 expert 的 `M=1023` tiles 铺满全部 36 个 AIC，预计把长尾耗时压低 4–6×。
