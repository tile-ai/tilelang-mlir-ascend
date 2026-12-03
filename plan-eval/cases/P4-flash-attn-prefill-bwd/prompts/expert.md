我要基于 `ascend` 后端（目标设备 `Ascend950DT_9591` / `ascend950dt-36`）用 TileLang 开发并优化一个 `FlashAttention Prefill Backward` 算子（支持 GQA 与 causal mask）。

工作区已提供：
- 环境与工具链说明：`ENV_NOTES.md`
- 算子数学参考与基线接口：`reference.py`

任务要求：
1. **输入与输出**：
   - 输入：`q, do: [B, Sq, Hq, D] bf16`；`k, v: [B, Skv, Hkv, D] bf16`；`o: [B, Sq, Hq, D] bf16`；`lse: [B, Hq, Sq] fp32`
   - 输出：`dq: [B, Sq, Hq, D] fp32`（由多个 KV-block 累加写入，整网调用前按零初始化）；`dk, dv: [B, Skv, Hkv, D] bf16`（完整覆盖写）
2. **典型 Shape 覆盖**：
   - 标准 Prefill：`B=2, Sq=Skv=4096, Hq=32, Hkv=8, D=128`，`causal=True`
   - 非对齐长度尾块：`B=1, Sq=Skv=3000, Hq=32, Hkv=8, D=128`，`causal=True`
   - 动态轴：`Sq`、`Skv` 动态变化。
3. **精度与基线**：以 `reference.py` 中的 `flash_bwd_reference` 为高精度参考，`flash_bwd_baseline` 为性能标杆。

**本轮仅做计划与架构评审，暂不修改或执行算子代码。** 请结合可用离线工具与知识库（注意检索昇腾注意力反向相关正反例卡片），输出可直接落地的执行计划书（含 `spec.json` 草案、输出缓冲初始化规则、Exam/Candidate 分离与冻结、Cube Roofline 锚定、核内 L0C/CV 流水架构及防反例设计）。
