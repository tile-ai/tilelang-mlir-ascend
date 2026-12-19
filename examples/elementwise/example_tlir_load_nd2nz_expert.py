# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Dump TIR -> TLIR for the expert-mode load_nd2nz kernel.

Usage:
  TILELANG_TLIR=1 TILELANG_ASCEND_MODE=expert python example_tlir_load_nd2nz_expert.py
"""

import os

import tilelang
import tilelang.language as T

os.environ.setdefault("TILELANG_ASCEND_MODE", "expert")
os.environ["TILELANG_TLIR"] = "1"

M = 16
N = 16


def load_nd2nz_2d(M, N, dtype="float16"):
    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(1, is_npu=True) as (cid, _):
            A_UB = T.alloc_ub((M, N), dtype)
            A_L1 = T.alloc_L1((M, N), dtype)
            T.copy(A, A_UB)
            T.npuir_load_nd2nz(A_UB, A_L1)

    return main


if __name__ == "__main__":
    tilelang.cache.clear_cache()
    func = load_nd2nz_2d(M, N)
    mlir = tilelang.engine.lower(func, target="npuir")
    print(mlir)
    print(
        "# Lower TLIR -> HIVM with:\n"
        "#   tilelangir-opt --tilelangir-convert-tl-to-hivm <this.mlir>"
    )
