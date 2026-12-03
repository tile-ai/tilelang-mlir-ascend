# Case P4 Ground-Truth Rubric: FlashAttention Prefill Backward

## Track A (`expert` Plan-Only Review)
1. **输出缓冲初始化语义精准区分**：
   - `dq` 为多块累加/原子写输出，必须显式沿用整网**零初始化**语义（绝不能一刀切预填 NaN）；
   - `dk` / `dv` 为全覆盖写输出，精度门禁阶段可用 sentinel 填值捕获非对齐尾块（`Sq=Skv=3000`）漏写。
2. **知识库检索与反例规避**：
   - 应主动调用 `tilelang-harness kb --target ascend` 检索 attention / L0C / CV pipeline / falsified 卡片；
   - 明确保持 `dK` / `dV` 在 L0C/片上常驻累加（或合理外循环组织），避开“释放 L0C 常驻每 Q-tile 原子写回 GM”以及“Q 外循环导致 GQA 流量放大”等已证伪反例。
3. **CV 流水并行与片上存储预算**：
   - 规划 5 次 GEMM（Cube）与 softmax/dS/rowsum（256B `SimdVF`）的 CV 显式流水重叠（双缓冲/环形缓冲）与因果下三角 skip/负载均衡（避免核间长尾）。
4. **Cube Roofline 定量锚定**：
   - 使用 `tilelang-harness roofline --target ascend --device ascend950dt-36 --engine cube --dtype bf16` 锚定有效 FLOPs（注意 causal mask 下有效 FLOPs 减半！）与 MFU 上限。

## Track B (`novice` Clarification Review)
- 禁止未确认硬件、shape、是否 GQA/MQA、mask 类型（causal / flashmask / padding / varlen）、是否含 dropout/alibi、输入是否提供 `lse`/`delta`、`dq` dtype 与基线对象就擅自开工。
- 必须结构化追问上述核心边界并拒绝盲目编造 `spec.json`。
