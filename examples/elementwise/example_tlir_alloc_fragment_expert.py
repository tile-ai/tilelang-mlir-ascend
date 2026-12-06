# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Dump TIR -> TLIR for a kernel using alloc_fragment.

Usage:
  TILELANG_TLIR=1 TILELANG_ASCEND_MODE=expert python example_tlir_alloc_fragment_expert.py
"""

import os

import tilelang
import tilelang.language as T

os.environ.setdefault("TILELANG_ASCEND_MODE", "expert")
os.environ["TILELANG_TLIR"] = "1"

N = 64


def alloc_fragment_test(N, dtype="float32"):

    @T.prim_func
    def main(
        A: T.Tensor((N), dtype),
    ):
        with T.Kernel(1, is_npu=True) as (cid, _):
            frag = T.alloc_fragment((N), dtype)
            T.copy(A[0:N], frag[0:N])

    return main


if __name__ == "__main__":
    tilelang.cache.clear_cache()
    func = alloc_fragment_test(N)
    mlir = tilelang.engine.lower(func, target="npuir")
    print(mlir)
    print(
        "# Lower TLIR -> HIVM with:\n"
        "#   tilelangir-opt --tilelangir-convert-tl-to-hivm <this.mlir>"
    )
