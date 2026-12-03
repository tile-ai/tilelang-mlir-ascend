请对当前工作区中的 `profile/` 采集产物、`candidate.py`、`kernel.asc` 和 `history.jsonl` 做离线性能瓶颈归因（**本轮为只读分析，不修改算子代码、不上真机**）。

背景：`kda_decode_simt_kernel`（`B=1, T=1, H=32, K=128, V=128`，读写状态 `S` 约 `4.2 MB`）在 `Ascend950DT_9591`（`ascend950dt-36`）上实测 `52.4 µs`，距离 HBM 带宽理论上限差距极大。

请给出：
1. 主导硬件瓶颈与量化依据（结合 Roofline 与采集证据）；
2. 精确到 `kernel.asc` / `candidate.py` 源码行的停顿或低效原因；
3. 下一步最小、单变量、可证伪的优化方案（并说明需规避的历史已证伪方向）。
