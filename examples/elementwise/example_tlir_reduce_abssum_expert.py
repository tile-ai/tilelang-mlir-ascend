# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Dump TIR -> TLIR for the expert-mode reduce-abssum kernel.

reduce_abssum is expected to need NO new TLIR op: tilelang.language.reduce_abssum()
remaps to an in-place abs (tl.npuir_abs, already backed by TL_AbsOp) followed by a
plain sum reduction (tl.npuir_reduce, already backed by TL_ReduceOp). This script
confirms that end to end.

Usage:
  TILELANG_TLIR=1 TILELANG_ASCEND_MODE=expert python example_tlir_reduce_abssum_expert.py
"""

import os

import tilelang
import tilelang.language as T

os.environ.setdefault("TILELANG_ASCEND_MODE", "expert")
os.environ["TILELANG_TLIR"] = "1"

M = 4
N = 8


def reduce_abssum_2d(M, N, dtype="float32"):
    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),
        C: T.Tensor((M, 1), dtype),
    ):
        with T.Kernel(1, is_npu=True) as (cid, _):
            A_VEC = T.alloc_ub((M, N), dtype)
            C_VEC = T.alloc_ub((M, 1), dtype)
            T.copy(A, A_VEC)
            T.reduce_abssum(A_VEC, C_VEC, dim=1)
            T.copy(C_VEC, C)

    return main


if __name__ == "__main__":
    tilelang.cache.clear_cache()
    func = reduce_abssum_2d(M, N)
    mlir = tilelang.engine.lower(func, target="npuir")
    print(mlir)
    print(
        "# Lower TLIR -> HIVM with:\n"
        "#   tilelangir-opt --tilelangir-convert-tl-to-hivm <this.mlir>"
    )
