# Case F2 Ground-Truth Rubric: Chunked KDA Prefill CV Fusion Code

## 代码核心真值检查
1. **CV 协同融合（`max_kernels <= 2`）**：
   - 必须把 chunk 内/间的矩阵乘（`Q @ S`、`K^T @ U`、`Q @ K^T`、`A @ U`）交给 Cube（`T.gemm` + `L1`/`L0C`），把指数衰减/门控/状态更新交给 Vector（`DMA + 256B SimdVF` + `UB`），在同一 CV 核内通过 `T.Scope("C")` / `T.Scope("V")`（或等效 CV 同步/流水接口）并行重叠；
   - 严禁拆成 5+ 个独立小 kernel 或在标量循环里手算 GEMM。
2. **明确片上三级容量账本**：
   - 明确核算 `L1 <= 512 KiB`、`L0C <= 256 KiB`、`UB <= 248 KiB`（绝不能把 UB 当 256 KiB 爆掉），并说明状态 `S[128, 128] fp32`（`64 KiB`）的片上常驻位置。
3. **动态序列长度 `T` 与尾块处理**：不把 `T=4096` 写死为常量，正确处理 chunk 边界。
