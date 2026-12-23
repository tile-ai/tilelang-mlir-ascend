"""Fixed-size UB tiles for the quantization family. Inputs are padded by the caller."""

import tilelang
import tilelang.language as T


@tilelang.jit(target="npuir", out_idx=[-2, -1])
def extrema(rows, width):
    batch = 16

    @T.prim_func
    def quant_extrema(
        X: T.Tensor([rows, width], "float32"),
        Low: T.Tensor([rows, 1], "float32"),
        High: T.Tensor([rows, 1], "float32"),
    ):
        with T.Kernel(rows // batch, is_npu=True) as (cid, _):
            start = cid * batch
            x = T.alloc_shared([batch, width], "float32")
            lo = T.alloc_shared([batch, 1], "float32")
            hi = T.alloc_shared([batch, 1], "float32")
            T.copy(X[start, 0], x)
            T.reduce_min(x, lo, dim=1)
            T.reduce_max(x, hi, dim=1)
            T.copy(lo, Low[start, 0], size=[batch, 1])
            T.copy(hi, High[start, 0], size=[batch, 1])

    return quant_extrema


@tilelang.jit(target="npuir", out_idx=[-1])
def encode(rows, width, bits):
    batch = 16
    dtype = "float32" if bits == 0 else "int8"
    lower = -448.0 if bits == 0 else (-8.0 if bits == 4 else -127.0)
    upper = 448.0 if bits == 0 else (7.0 if bits == 4 else 127.0)

    @T.prim_func
    def quant_encode(
        X: T.Tensor([rows, width], "float32"),
        Factor: T.Tensor([rows, 1], "float32"),
        Offset: T.Tensor([rows, 1], "float32"),
        Q: T.Tensor([rows, width], dtype),
    ):
        with T.Kernel(rows // batch, is_npu=True) as (cid, _):
            start = cid * batch
            x = T.alloc_shared([batch, width], "float32")
            f = T.alloc_shared([batch, 1], "float32")
            z = T.alloc_shared([batch, 1], "float32")
            y = T.alloc_shared([batch, width], "float32")
            half = T.alloc_shared([batch, width], "float16")
            q = T.alloc_shared([batch, width], "int8")
            T.copy(X[start, 0], x)
            T.copy(Factor[start, 0], f)
            if bits == 4:
                T.copy(Offset[start, 0], z)
                for i, j in T.Parallel(batch, width):
                    y[i, j] = (x[i, j] - z[i, 0]) * f[i, 0]
            else:
                for i, j in T.Parallel(batch, width):
                    y[i, j] = x[i, j] / f[i, 0]
            T.vclamp(y, y, lower, upper)
            if bits == 0:
                T.copy(y, Q[start, 0], size=[batch, width])
            else:
                T.vcast(y, y, round_mode="rint")
                T.vcast(y, half)
                T.vcast(half, q)
                T.copy(q, Q[start, 0], size=[batch, width])

    return quant_encode


@tilelang.jit(target="npuir", out_idx=[-1])
def decode(rows, width):
    batch = 16

    @T.prim_func
    def quant_decode(
        Q: T.Tensor([rows, width], "int8"),
        Scale: T.Tensor([rows, 1], "float32"),
        Y: T.Tensor([rows, width], "float32"),
    ):
        with T.Kernel(rows // batch, is_npu=True) as (cid, _):
            start = cid * batch
            q = T.alloc_shared([batch, width], "int8")
            s = T.alloc_shared([batch, 1], "float32")
            half = T.alloc_shared([batch, width], "float16")
            y = T.alloc_shared([batch, width], "float32")
            T.copy(Q[start, 0], q)
            T.copy(Scale[start, 0], s)
            T.vcast(q, half)
            T.vcast(half, y)
            for i, j in T.Parallel(batch, width):
                y[i, j] = y[i, j] * s[i, 0]
            T.copy(y, Y[start, 0], size=[batch, width])

    return quant_decode
