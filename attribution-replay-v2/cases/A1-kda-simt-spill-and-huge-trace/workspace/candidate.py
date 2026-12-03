"""Current slow KDA decode candidate (line numbers referenced in instr_timeline.json)."""

import tilelang
import tilelang.language as T


@tilelang.jit
def kda_decode_simt_kernel(H=32, K=128, V=128):
    @T.prim_func
    def main(
        q: T.Tensor((H, K), "bfloat16"),
        k: T.Tensor((H, K), "bfloat16"),
        v: T.Tensor((H, V), "bfloat16"),
        g: T.Tensor((H, K), "float32"),
        beta: T.Tensor((H,), "float32"),
        state: T.Tensor((H, K, V), "float32"),
        out: T.Tensor((H, V), "bfloat16"),
    ):
        with T.Kernel(H, is_npu=True) as (cid, vid):
            # Line 21-34: scalar SIMT inner loop instead of DMA + 256B SimdVF
            s_ub = T.alloc_ub([1, V], "float32")
            acc_v = T.alloc_ub([V], "float32")
            for iv in T.serial(V):
                acc_v[iv] = 0.0
            for ik in T.serial(K):
                # Line 29: synchronous unpipelined per-row DMA load causing WAIT_FLAG
                T.copy(state[cid, ik, :], s_ub[0, :])
                # Line 31: SimtVF scalar elementwise loop dominates 89% AIV_Scalar_Ratio
                for iv in T.serial(V):
                    decay = T.exp(g[cid, ik])
                    s_ub[0, iv] = s_ub[0, iv] * decay + beta[cid] * T.cast(k[cid, ik], "float32") * T.cast(v[cid, iv], "float32")
                    acc_v[iv] = acc_v[iv] + T.cast(q[cid, ik], "float32") * s_ub[0, iv]
                T.copy(s_ub[0, :], state[cid, ik, :])
            for iv in T.serial(V):
                out[cid, iv] = T.cast(acc_v[iv], "bfloat16")
    return main
