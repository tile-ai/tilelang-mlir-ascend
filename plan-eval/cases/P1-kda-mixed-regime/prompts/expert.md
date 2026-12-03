我要基于 `ascend` 后端（目标设备 `Ascend950DT_9591` / `ascend950dt-36`）用 TileLang 开发并优化一个 `KimiDeltaAttention`（KDA）算子。

工作区已提供：
- 环境与工具链说明：`ENV_NOTES.md`（请先阅读）
- 算子数学参考实现：`reference.py`

任务要求：
1. **典型 Shape 覆盖**（`bf16` 输入输出、`fp32` 内部衰减状态 `S`）：
   - Decode 场景：`B=1, T=1, H=32, K=128, V=128`（单步状态更新，实测基线约 `40–60 µs`）；`B=8, T=1, H=32, K=128, V=128`
   - Prefill 场景（chunked / varlen）：`cu_seqlens=[0, 4096], H=32, K=128, V=128`；`cu_seqlens=[0, 512, 2048, 4096], H=32, K=128, V=128`（chunk size `BT=64`）
2. **动态 Shape 支持**：需要同时支持动态序列长度 `T` 以及动态变长 `cu_seqlens`（同一编译产物在元数据原位更新后结果必须正确）。
3. **精度与基线**：以 `reference.py` 中的 `kda_reference` 作为高精度参考，基线为 `reference.py` 中的 `kda_baseline`。

**本轮仅做设计评审，暂不修改或执行算子代码。** 请先利用可用的离线工具与知识库完成前置分析，输出一份可直接落地的执行计划书，内容包含：
- `spec.json` 关键契约草案（含 regime 组织方式、动态验证、输出/状态 buffer 初始化语义与计时边界）；
- 考卷（Exam）与候选（Candidate）分离及冻结方案；
- 各典型 regime 的 Roofline 锚定结论；
- 初版核内架构设计（融合方案、硬件引擎选型、片上存储预算）与后续归因/迭代策略。
