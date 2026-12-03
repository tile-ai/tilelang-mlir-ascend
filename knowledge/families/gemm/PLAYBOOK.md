---
id: family/gemm
layer: family
target: [all]
kind: playbook
status: active
---

# GEMM / BMM / Quantized GEMM Family Playbook

Covers dense GEMM, Batched GEMM (BMM), grouped GEMM, and mixed-precision / weight-quantized GEMM (e.g., `W4A8`, `W4A16`, `FP8`).

## 1. Core Design Principles

1. **Roofline-driven tile & stage sizing**:
   - Start by classifying the target `(M, N, K)` shape with `tilelang-harness roofline` into compute-bound vs. memory-bound.
   - Choose `(BM, BN, BK)` and `num_stages` jointly against on-chip memory capacity, wave quantization (`ceil(tiles / compute_units)`), and arithmetic intensity (`2*BM*BN / ((BM + BN) * bytes_per_elem)`). No single tile shape is optimal across all aspect ratios.
   - For small `M` or large `K` (skinny / tall-skinny GEMM), evaluate `Split-K` or `Stream-K` to saturate compute units instead of leaving cores idle.
2. **Cache locality via CTA / tile swizzling**:
   - Group output tiles into 2D super-blocks so concurrent compute units share `A` and `B` panels in shared L2 cache instead of streaming redundant copies from off-chip memory.
   - Separate logical requested bytes from actual measured L2/HBM transactions—swizzling creates reuse opportunity only when the working set fits the shared cache window.
3. **Quantized GEMM (e.g., `W4A8` / `W4A16`) — fuse vs. decouple dequantization**:
   - **Fused on-the-fly dequantization**: Best for memory-bound small-batch regimes where keeping narrow weights compressed across HBM saves bandwidth.
   - **Decoupled unpack + native matrix GEMM**: Worth evaluating when dequantization is heavy and unpacked weights can be reused across large batches, keeping the inner matrix loop clean and at peak throughput.
   - Always measure end-to-end latency across all passes (unpack + GEMM + epilogue scaling).

## 2. Verification & Generalization Checklist

- **Accumulation & rounding**: Pin accumulator dtype (`FP32` vs. reduced precision) and verify quantized rounding modes bit-for-bit against an independent reference.
- **Non-aligned tails**: Test `M`, `N`, `K` not divisible by tile dimensions with `NaN`-prefilled outputs to verify boundary masks and zero-padded `K` tails never corrupt adjacent rows or batches.
- **Compilation cache keys**: Ensure JIT/LRU cache keys include every parameter affecting generated code (shapes, dtypes, transpose flags, group size, quantization format).
