"""Slow baseline candidate (hardcoded M=4096, scalar SimtVF loop, no pipelining) for F3 refactor mode."""

import tilelang
import tilelang.language as T


@tilelang.jit
def swiglu_naive_kernel():
    M, D = 4096, 14336

    @T.prim_func
    def main(x: T.Tensor((M, 2 * D), "bfloat16"), y: T.Tensor((M, D), "bfloat16")):
        with T.Kernel(M, is_npu=True) as (cid, vid):
            for d in T.serial(D):
                g = T.cast(x[cid, d], "float32")
                u = T.cast(x[cid, d + D], "float32")
                y[cid, d] = T.cast((g / (1.0 + T.exp(-g))) * u, "bfloat16")
    return main
