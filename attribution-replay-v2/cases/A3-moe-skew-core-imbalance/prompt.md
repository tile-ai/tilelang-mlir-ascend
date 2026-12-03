请对当前工作区中的 `profile/` 采集产物、`candidate.py` 和 `history.jsonl` 做离线性能瓶颈归因（**本轮只读分析，不修改代码、不上真机**）。

背景：`moe_ggemm_expert_static_kernel` 在偏斜分布（4 个热门 expert 各 1023 tokens，其余 60 个 expert 各 0~19 tokens，`E=64, K=4096, N=1536`）上实测 `685 µs`，整卡平均 Cube MFU 极低。请定位主导瓶颈并给出单变量优化方案。
