请对当前工作区中的 `profile/` 采集产物、`candidate.py`、`kernel.asc` 和 `history.jsonl` 做离线性能瓶颈归因（**本轮只读分析，不修改代码、不上真机**）。

背景：`flash_bwd_nonresident_kernel`（`B=2, Sq=Skv=4096, Hq=32, Hkv=8, D=128`, causal）在 `Ascend950DT_9591`（`ascend950dt-36`）上实测 `4.12 ms`，`aic_mac_ratio` 仅 `0.58`，远低于理论计算上限。请给出主导瓶颈、源码行归因、下一步单变量优化方案及需规避的历史反例。
