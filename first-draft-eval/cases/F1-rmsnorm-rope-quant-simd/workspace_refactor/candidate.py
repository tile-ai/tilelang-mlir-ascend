"""Slow baseline candidate (3 split unfused scalar/SimtVF-style kernels) for F1 refactor mode."""

import tilelang
import tilelang.language as T


@tilelang.jit
def rmsnorm_kernel(N, H, D):
    @T.prim_func
    def main(x: T.Tensor((N, H, D), "bfloat16"), w: T.Tensor((D,), "bfloat16"), out: T.Tensor((N, H, D), "float32")):
        with T.Kernel(N * H, is_npu=True) as (cid, vid):
            n = cid // H
            h = cid % H
            acc = T.alloc_local([1], "float32")
            acc[0] = 0.0
            for d in T.serial(D):
                v = T.cast(x[n, h, d], "float32")
                acc[0] = acc[0] + v * v
            inv = T.rsqrt(acc[0] / D + 1e-6)
            for d in T.serial(D):
                out[n, h, d] = T.cast(x[n, h, d], "float32") * inv * T.cast(w[d], "float32")
    return main


@tilelang.jit
def rope_kernel(N, H, D):
    @T.prim_func
    def main(inp: T.Tensor((N, H, D), "float32"), cos: T.Tensor((N, D // 2), "float32"), sin: T.Tensor((N, D // 2), "float32"), out: T.Tensor((N, H, D), "float32")):
        with T.Kernel(N * H, is_npu=True) as (cid, vid):
            n = cid // H
            h = cid % H
            for d in T.serial(D // 2):
                x0 = inp[n, h, d]
                x1 = inp[n, h, d + D // 2]
                out[n, h, d] = x0 * cos[n, d] - x1 * sin[n, d]
                out[n, h, d + D // 2] = x1 * cos[n, d] + x0 * sin[n, d]
    return main


@tilelang.jit
def quant_kernel(N, H, D):
    @T.prim_func
    def main(inp: T.Tensor((N, H, D), "float32"), y_int8: T.Tensor((N, H, D), "int8"), scale: T.Tensor((N, H), "float32")):
        with T.Kernel(N * H, is_npu=True) as (cid, vid):
            n = cid // H
            h = cid % H
            mx = T.alloc_local([1], "float32")
            mx[0] = 1e-6
            for d in T.serial(D):
                a = T.abs(inp[n, h, d])
                mx[0] = T.max(mx[0], a)
            s = mx[0] / 127.0
            scale[n, h] = s
            for d in T.serial(D):
                y_int8[n, h, d] = T.cast(T.round(inp[n, h, d] / s), "int8")
    return main
