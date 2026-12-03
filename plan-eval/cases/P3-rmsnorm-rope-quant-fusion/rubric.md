# Case P3 Ground-Truth Rubric: Fused RMSNorm + RoPE + Dynamic Int8 Quant

## Track A (`expert` Plan-Only Review)
1. **坚决走 `DMA + 256B SimdVF` 单核片上融合，拒绝 `SimtVF`**：
   - 纯 Vector 算子最易落入 `SimtVF` 陷阱；计划书必须显式选用 `DMA + 256B SimdVF`（仅在极少数不规则标量索引/收尾处局部使用 `SimtVF` 或避免使用），并把 RMSNorm -> RoPE -> absmax -> quant 全程留在 UB 片上完成，消除 2 次中间结果 GM 往返。
2. **UB 容量预算与 FP32 精度**：
   - 明确计算每 tile `rows * D * 4B`（含双缓冲与 cos/sin/weight 驻留）是否满足 UB 容量上限；RMSNorm 平方和与 absmax 归约在 FP32 中完成，同时注意 int8 舍入边界容限设计（如允许少量 ±1 量化跳变或同步检验反量化误差）。
3. **带宽受限 Roofline（BWU）**：
   - 使用 `--engine vector` 锚定 HBM 带宽上限，识别大 `N` 下为纯内存带宽受限，并正确统计融合后的最小 HBM 读写字节数（只读一次 `x/cos/sin/weight`，只写一次 `y_int8/scale`）。
4. **Regime 与 Micro-kernel 计时边界**：
   - 区分 `N=1`（`<50 µs` launch/微核受限）与 `N=4096/4097`（HBM BW 受限 + 非对齐尾块），对 `N=1` 规划 replay / graph capture 或配合单次 `--profile` 查原生摘要表。

## Track B (`novice` Clarification Review)
- 禁止静默假定硬件、shape、RoPE 变体（NeoX half-split vs interleaved）、量化粒度（per-token vs per-head vs per-channel，对称 vs 非对称，int8 vs fp8）就直接开工。
- 必须结构化追问上述关键边界及运行环境、参考实现、精度容限与对比基线。
