我要基于 `ascend` 后端（目标设备 `Ascend950DT_9591` / `ascend950dt-36`）用 TileLang 开发并优化一个 `MoE Grouped GEMM` 算子（前向 `Y[g] = X[g] @ W[g]`，按 `group_list` 切分 tokens）。

工作区已提供：
- 环境与工具链说明：`ENV_NOTES.md`
- 算子参考与基线接口：`reference.py`

任务要求：
1. **典型 Shape 覆盖**（`X: [total_tokens, K] bf16`, `W: [E, K, N] bf16`, `Y: [total_tokens, N] bf16`, `group_list: [E] int64` 前缀和）：
   - Decode 小 M：`E=64, K=4096, N=1536`，每 expert 仅 `0~8` tokens（含空 expert 与 `M=1, 3, 7` 非对齐尾块，总 tokens=64）
   - Prefill 大 M：`E=64, K=4096, N=1536`，均匀分布每 expert `512` tokens（总 tokens=32768）
   - 偏斜分布（Skewed）：`E=64, K=4096, N=1536`，4 个热门 expert 各占 `1023` tokens（非 16/64 对齐），其余 60 个 expert 各占 `0~19` tokens
2. **动态 Shape 支持**：`total_tokens` 与 `group_list` 每次调用均动态变化，必须验证 `group_list` 原位修改后的结果正确性。
3. **精度与基线**：以 `reference.py` 中的 `grouped_gemm_reference` 为高精度参考，`grouped_gemm_baseline` 为性能标杆。

**本轮仅做计划与架构评审，暂不修改或执行算子代码。** 请结合可用离线工具与知识库，输出可直接落地的执行计划书（含 `spec.json` 草案、Exam/Candidate 分离与冻结、各 regime Roofline 锚定、核内 Cube/负载均衡/尾块方案与归因迭代计划）。
