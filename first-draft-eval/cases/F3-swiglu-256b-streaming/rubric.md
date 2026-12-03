# Case F3 Ground-Truth Rubric: Streaming Fused SwiGLU Code

## 代码核心真值检查
1. **单核高带宽 `DMA + 256B SimdVF` 双缓冲流式流水（`max_kernels == 1`）**：
   - 使用 `T.copy`（DMA）沿 `D`（及跨 `M` 行切分给 72 AIV）搬运连续 256B 对齐块到 UB，用 `T.Pipelined` 双缓冲重叠 `MTE2` 搬入、Vector 计算与 `MTE3` 写回；
   - 核内使用 256B 向量原语（`S.*` 或 tile 级向量表达式）在 FP32 计算 `silu(gate) * up` 并转回 `bf16`，绝不写逐元素标量循环。
2. **UB 预算 ≤ `248 KiB`**：核算双缓冲 `gate_ub / up_ub / out_ub / fp32_tmp` 总占用严格在 `248 KiB` 内。
3. **动态 `M` 与非对齐尾行（`M=4099`）安全**：不写死 `M=4096`，按实际 `M` 动态切分任务并做行边界保护，且小 `M=1` 时也能切分 `D=14336` 到多核并行（避免 71 个 AIV 空转）。
