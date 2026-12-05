# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Dump TIR -> TLIR for the expert-mode gemm (tl.dot) kernel.

Usage:
  TILELANG_TLIR=1 TILELANG_ASCEND_MODE=expert python example_tlir_dot_expert.py
"""

import os

import tilelang
import tilelang.language as T

os.environ.setdefault("TILELANG_ASCEND_MODE", "expert")
os.environ["TILELANG_TLIR"] = "1"

M, K, N = 32, 16, 64


def gemm_l0(M, K, N, dtype="float32"):
    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(1, is_npu=True) as (cid, _):
            A_L0A = T.alloc_L0A((M, K), dtype)
            B_L0B = T.alloc_L0B((K, N), dtype)
            C_L0C = T.alloc_L0C((M, N), dtype)
            T.copy(A, A_L0A)
            T.copy(B, B_L0B)
            T.npuir_dot(A_L0A, B_L0B, C_L0C, initC=True)
            T.copy(C_L0C, C)

    return main


if __name__ == "__main__":
    tilelang.cache.clear_cache()
    func = gemm_l0(M, K, N)
    mlir = tilelang.engine.lower(func, target="npuir")
    print(mlir)
    print(
        "# Lower TLIR -> HIVM with:\n"
        "#   tilelangir-opt --tilelangir-convert-tl-to-hivm <this.mlir>"
    )
