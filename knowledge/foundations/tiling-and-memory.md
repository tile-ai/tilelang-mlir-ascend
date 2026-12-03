---
id: foundation/tiling-and-memory
layer: foundation
target: [all]
kind: methodology
status: active
---

# Tiling, Pipelining, and On-Chip Memory Budgeting

Sound TileLang schedules balance three coupled resources: compute throughput, off-chip/cache bandwidth, and on-chip SRAM/register capacity.

## 1. Separate Compute Engine Selection from Pipeline Control

Make two explicit choices per kernel stage rather than conflating them:

| Axis | Choices | Guidance |
| --- | --- | --- |
| **Compute unit** | Matrix / Tensor unit vs. Vector / SIMD vs. Scalar / Thread | Map dense matmul-like contractions to matrix units; contiguous elementwise/reductions to wide vector ops; irregular indexing or sparse control flow only where needed. |
| **Pipeline control** | High-level pipelined schedule (`T.Pipelined`) vs. explicit staging & synchronization | Start with high-level pipelined schedules for clean GEMM/reductions; drop to explicit multi-slot buffers or fine-grained synchronization only when profiling proves compiler-generated stalls or redundant barriers. |

Different stages inside the same fused kernel may legitimately use different strategies.

## 2. Static On-Chip Memory Budgeting (Mandatory Pre-Check)

Passing compilation does not guarantee optimal occupancy or freedom from spills/bank conflicts. Before expanding tile sizes or pipeline stages:

1. **Account for every memory tier**: Sum concurrent live bytes across shared/on-chip SRAM, accumulators, and register/vector scratch tiers.
2. **Use physical padded sizes, not logical sizes**: Include alignment padding, swizzled layout overhead, multi-buffer slot counts (`num_stages`), temporary dtype-cast buffers, and runtime-reserved space.
3. **Watch multi-buffer initialization**: When allocating ring or ping-pong buffers, ensure padded boundary regions are properly zeroed or masked so uninitialized slots cannot leak `NaN`s into matrix or reduction units.
4. **Re-budget across large head/channel dimensions**: A tile + stage configuration that fits comfortably at `D=64` or `D=128` can overflow on-chip memory or halve occupancy at `D=192` or `D=256`.

## 3. Occupancy, Wave Quantization, and Cache Locality

- **Wave quantization**: Check `ceil(total_tiles / num_compute_units)`. A tile shape with higher per-tile efficiency can lose overall if it leaves the last wave mostly idle.
- **L2 / shared-cache swizzling**: Group neighboring output tiles in CTA/program launch order so concurrent compute units reuse the same operand strips in shared cache instead of streaming duplicates from HBM/DRAM.
- **Decouple vs. fuse**: Fusing an epilogue or dequantization eliminates off-chip round-trips, but only wins if the extra register/SRAM pressure does not collapse pipeline depth or matrix occupancy.
