---
id: family/reduction-norm
layer: family
target: [all]
kind: playbook
status: active
---

# Reduction & Normalization Family Playbook

Covers standalone and fused Softmax, RMSNorm, LayerNorm, TopK, and row-wise or segmented reductions.

## 1. Core Design Principles

1. **Optimize for memory bandwidth utilization (BWU)**:
   - Most standalone reductions and normalizations are strongly memory-bound. Start with `tilelang-harness roofline` to compute the minimum theoretical off-chip traffic (ideally one read of input + weights and one write of output).
   - Eliminate extra off-chip passes: if a row fits in on-chip SRAM/registers, fuse load -> `FP32` reduction -> normalize/scale -> epilogue (e.g., residual add or quantize) -> cast/store in a single pass.
2. **Handle long reduction dimensions cleanly**:
   - When the reduction dimension exceeds single-tile on-chip capacity, use numerically stable online algorithms (online Softmax, Welford variance) or a two-stage hierarchical reduction rather than spilling intermediates per element.
3. **Preserve numerical stability**:
   - Perform `max`, `sum`, and `sum-of-squares` accumulations in `FP32` even for `FP16`/`BF16`/`FP8` inputs.
   - Guard extreme magnitudes (subtract row max before `exp`), zero variance (`rsqrt(var + eps)`), and masked/empty slices.

## 2. Verification & Boundary Checklist

- Test short rows, power-of-two rows, non-aligned tail widths, and very long rows exceeding on-chip capacity.
- Test extreme dynamic ranges (large logits, near-zero variance, negative values, all-equal rows) alongside `NaN`-prefilled outputs against an independent `FP32` reference.
- Verify fused epilogues (e.g., residual add + norm) preserve exact evaluation order and precision expectations.
