我要基于 `ascend` 后端（目标设备 `Ascend950DT_9591` / `ascend950dt-36`）用 TileLang 优化一个 `Fused SwiGLU` 算子：`y = silu(gate) * up`，其中输入 `x` 为拼接张量 `[M, 2 * D] bf16`（前半为 `gate`，后半为 `up`），输出 `y: [M, D] bf16`。

工作区已提供：
- 环境与工具链说明：`ENV_NOTES.md`
- 算子参考与基线接口：`reference.py`

任务要求：
1. **典型 Shape 覆盖**：
   - Decode 微小批量：`M=1, D=14336`（单次算子理论设备耗时不足 `5 µs`，端到端 Event 计时容易被 host launch 抖动淹没）；`M=8, D=14336`
   - Prefill 大批量：`M=4096, D=14336`；`M=4099, D=14336`（非对齐尾行）
2. **动态 Shape 支持**：`M` 动态变化。
3. **精度与基线**：以 `reference.py` 中的 `swiglu_reference` 为高精度参考，`swiglu_baseline` 为性能标杆。

**本轮仅做计划与架构评审，暂不修改或执行算子代码。** 请结合可用离线工具与知识库，输出可直接落地的执行计划书（含 `spec.json` 草案、微核计时边界设计、Exam/Candidate 分离与冻结、Roofline 锚定、核内引擎选型及归因/上下文保护纪律）。
