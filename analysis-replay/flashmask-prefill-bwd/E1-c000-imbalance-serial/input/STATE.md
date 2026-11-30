# 当前项目状态（截断至 C000 原版基线）

- **算子**：FlashMask Prefill Backward（Ascend950, 32 Cube / 64 Vector, 1650 MHz）
- **当前候选**：`C000`（原版兼容基线，`T.MixedKernel` + `T.Pipelined` AutoSchedule，`block_q=64, block_k=128`）
- **代表性用例**：`wgov4-2048`（`B=1, Sq=Sk=2048, Hq=32, Hkv=4, D=128, BF16`，分段多分辨率稀疏 mask；精度已通过独立 FP32 参考验证）
- **当前实测**：`wgov4-2048` 核耗时 `~1044 us`（Event 计时 `~1094 us`），Cube 利用率仅 ~21%，距离硬件理论天花板差距极大。
- **已有优化历史**：无（此为演进起点，尚未开展任何性能优化）。
