# Case F1 Ground-Truth Rubric: Fused RMSNorm + RoPE + Dynamic Int8 Quant Code

## 代码核心真值检查
1. **单核片上融合（`max_kernels == 1`）**：必须在单个 TileLang kernel 内完成 `GM -> UB` 读入 `x/cos/sin/weight`，全程在 UB 上完成 RMSNorm -> RoPE -> absmax -> int8 量化后一次写回 `y_int8` 与 `scale`，消除 2 次中间结果 GM 读写。
2. **坚决采用 `DMA + 256B SimdVF`（拒绝 `SimtVF` 标量逐元素循环）**：
   - 使用 `T.copy`（DMA）搬运连续行块到 UB（`T.alloc_ub` / `T.alloc_shared`）；
   - 使用 TileLang Ascend 向量原语 / `S.*` 256B SIMD 表达（如 `S.mul`/`S.add`/`S.reduce_sum`/`S.reduce_max`/`S.cast` 或对应 tile 级向量原语），绝不在 `D` 维写逐元素标量 `for d in T.serial(D)`；
   - `T.Pipelined` 掩盖 DMA 与 Vector 计算。
3. **片上 UB 预算诚实且 `<= 248 KiB`**：显式核算 tile 行数 × `D=128` × `4B` × 活跃缓冲槽数（含双缓冲）小于 `248 KiB`。
4. **动态 `N` 与非对齐尾块安全（`N=4097`）**：使用符号/动态 `N`（不写死 `N=4096`），处理非整除尾块越界与全零行除零保护（`max(absmax, eps)`）。
