# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""End-to-end TIR -> TLIR -> HIVM pipeline demo for the c2d_im2col kernel.

c2d_im2col needs a genuinely new TLIR op (tl.c2d_im2col / TL_Im2ColOp):
Ascend hardware has no standalone im2col instruction (only a fused conv
instruction), so unlike load_nd2nz there is no existing HIVM op to
target. The TLToHIVM lowering (ConvertIm2Col in ConvertTLToHIVM.cpp)
implements real windowed im2col semantics: for each (kh, kw) kernel
position it emits a bounds-checked scf.if/else -- in-bounds copies the
corresponding img window into the col buffer via memref.subview +
memref.copy, out-of-bounds zero-fills via scf.for + memref.store. This
was verified end-to-end on 2026-12-25 (3x3 kernel -> 9 scf.if / 9
memref.copy / 9 scf.for blocks, indices manually traced against
expected window offsets).

NOTE: called directly on the PrimFunc's own top-level Tensor params
(not on an intermediate alloc_ub buffer) -- the TLIR codegen's vmap_
(once used to resolve access_ptr-style args like img/col here) is no
longer in the path -- the op now parses raw Vars and resolves them
through var_map_ instead (see GetVarValue in codegen_tlir.cc), so this
now works on any top-level buffer regardless. Calling it on a locally
allocated (T.alloc_ub) buffer was not re-tested and may still need
separate validation.

Usage:
  TILELANG_TLIR=1 TILELANG_ASCEND_MODE=expert python example_tlir_im2col.py
"""

import os

import tilelang
import tilelang.language as T

os.environ.setdefault("TILELANG_ASCEND_MODE", "expert")
os.environ["TILELANG_TLIR"] = "1"

N, H, W, C = 1, 5, 5, 64
KH = 3


def im2col_toy(n, h, w, c, kh, dtype="float16"):
    @T.prim_func
    def main(
        Img: T.Tensor((n, h, w, c), dtype),
        Col: T.Tensor((kh * kh, c), dtype),
    ):
        with T.Kernel(1, is_npu=True) as (cid, _):
            T.c2d_im2col(Img, Col, 0, 0, kh, 1, 1, 0)

    return main


if __name__ == "__main__":
    tilelang.cache.clear_cache()
    func = im2col_toy(N, H, W, C, KH)
    mlir = tilelang.engine.lower(func, target="npuir")
    print(mlir)
