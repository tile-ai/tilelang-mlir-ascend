---
id: family/conv
layer: family
target: [all]
kind: playbook
status: active
---

# Convolution & Unfold Family Playbook

Covers grouped 1D/2D/3D convolutions, implicit GEMM lowering, tiled DMA unfold (`im2col`), and strided or dilated variants.

## 1. Core Design Principles

1. **Lower to regular matrix tiles (implicit GEMM)**:
   - Map `K = C_in_group * K_spatial` and output spatial positions onto aligned matrix tiles, choosing the reduction tile `BK` adaptively for small vs. large `K` so padding waste stays bounded.
   - Keep matrix accumulation in `FP32` and cast once during the final store to preserve accuracy and avoid redundant conversion traffic.
2. **Tiled bulk loads + in-SRAM strided sampling for Unfold**:
   - For `stride > 1` or multi-dimensional sliding windows, avoid issuing fine-grained scalar memory transactions per output element.
   - Load contiguous aligned input strips into on-chip memory with bulk transfers, apply stride/dilation sampling in registers or vector scratch, and write out contiguous aligned blocks.
   - Derive maximum tile rows/columns directly from physical on-chip memory limits so large strides or wide channels never overflow SRAM.
3. **End-to-end timing boundaries**:
   - If a convolution is split into explicit `unfold` + `GEMM` kernels, always report total end-to-end latency (and workspace traffic), never only the GEMM kernel time.

## 2. Verification & Boundary Checklist

- Cover `groups > 1` (including depthwise), non-zero `padding`, `stride > 1`, `dilation > 1`, and non-aligned spatial output lengths.
- Verify out-of-bounds padded positions contribute exact zeros without out-of-bounds input reads.
- Pre-fill output buffers with `NaN` sentinels and validate against an independent `FP32` reference (see [eval-invariants.md](../../foundations/eval-invariants.md)).
