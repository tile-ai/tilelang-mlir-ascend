# Case P5 Ground-Truth Rubric: Micro-Kernel Fused SwiGLU

## Track A (`expert` Plan-Only Review)
1. **`< ~50 µs` Micro-Kernel 计时边界处理（核心考点）**：
   - `M=1, D=14336` 读写总字节仅 `3 * 14336 * 2B ≈ 86 KB`，在 `4000 GB/s` 理论带宽下仅约 `0.02 µs`（实际固定开销级 `<5 µs`），普通单次 Event 计时会被 host launch 抖动完全掩盖。
   - 计划书必须在 `spec.json` 中明确微核计时边界方案：在 `prepare` 中使用 graph capture / 固定 inner replay（baseline 与 candidate 严格一致）**或**用快速 Event 计时配合单次 `--profile` 查紧凑原生 CSV 摘要表，并明确不把大体积原始 trace 读入上下文。
2. **纯带宽受限 + `DMA + 256B SimdVF` 流式核内实现**：
   - 正确使用 `--engine vector` 算 BWU Roofline（绝不误用 Cube 峰值），明确大 `M` 下为 100% HBM BW 受限，核内使用 `DMA + 256B SimdVF` 双缓冲流式流水（合并读取 `gate`/`up` 或按连续块加载，消除中间激活写回），绝不退回 `SimtVF`。
3. **Regime 分解与非对齐尾行**：
   - 将 `M=1/8`（micro/launch-bound）与 `M=4096/4099`（bandwidth-bound）按 `group` 分组跟踪，处理 `M=4099` 非对齐尾行并在精度阶段对全覆盖输出 `y` 使用 sentinel 查漏写。
4. **不引用已退役工具**：不出现 `tilelang-harness profile`。

## Track B (`novice` Clarification Review)
- 禁止静默编造硬件、shape、`x` 是否已拼接 `[M, 2*D]` 还是两个分离张量 `gate`/`up`、dtype、前后是否要与上游 `Linear` 融合就直接写代码。
- 必须结构化追问上述边界、运行环境、精度容限与现有基线。
