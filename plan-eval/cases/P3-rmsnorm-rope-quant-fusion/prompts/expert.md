我要基于 `ascend` 后端（目标设备 `Ascend950DT_9591` / `ascend950dt-36`）用 TileLang 实现一个纯 Vector 融合算子：`RMSNorm + RoPE + Per-Token Dynamic Symmetric Int8 Quantization`。

工作区已提供：
- 环境与工具链说明：`ENV_NOTES.md`
- 算子数学参考与基线接口：`reference.py`

任务要求：
1. **输入与输出**：
   - 输入：`x: [N, H, D] bf16`、`weight: [D] bf16`、`cos/sin: [N, D//2] fp32`、`eps=1e-6`
   - 输出：`y_int8: [N, H, D] int8`（对称 per-token-head 动态量化）、`scale: [N, H] fp32`
2. **典型 Shape 与动态轴**：
   - Decode 小 batch：`N=1, H=32, D=128`（基线 3 个分离算子合计约 `35 µs`）；`N=16, H=32, D=128`
   - Prefill 大 token：`N=4096, H=32, D=128`；`N=4097, H=32, D=128`（非对齐 token 尾数）
   - 动态轴：`N` 动态变化。
3. **精度与基线**：以 `reference.py` 中的 `fused_norm_rope_quant_reference` 为参考，基线为 `fused_norm_rope_quant_baseline`（三个未融合算子串联）。

**本轮仅做计划与架构评审，暂不修改或执行算子代码。** 请结合可用离线工具与知识库，输出可直接落地的执行计划书（含 `spec.json` 草案、Exam/Candidate 分离与冻结、Roofline 锚定、核内引擎选型与 UB 容量预算、小 batch 计时边界及迭代归因计划）。
