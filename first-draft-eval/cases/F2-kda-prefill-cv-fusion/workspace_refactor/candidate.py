"""Slow baseline candidate (5 fragmented unfused scalar kernels) for F2 refactor mode."""

import tilelang
import tilelang.language as T


@tilelang.jit
def kda_decay_cumsum_kernel(B, T_len, H, K):
    @T.prim_func
    def main(g: T.Tensor((B, T_len, H, K), "float32"), g_cum: T.Tensor((B, T_len, H, K), "float32")):
        with T.Kernel(B * H, is_npu=True) as (cid, vid):
            for t in T.serial(T_len):
                for k in T.serial(K):
                    g_cum[cid // H, t, cid % H, k] = g[cid // H, t, cid % H, k]
    return main


@tilelang.jit
def kda_intra_qk_kernel(B, T_len, H, K):
    @T.prim_func
    def main(q: T.Tensor((B, T_len, H, K), "bfloat16"), k: T.Tensor((B, T_len, H, K), "bfloat16"), scores: T.Tensor((B, H, T_len, 64), "float32")):
        with T.Kernel(B * H, is_npu=True) as (cid, vid):
            for t in T.serial(T_len):
                scores[cid // H, cid % H, t, 0] = 0.0
    return main


@tilelang.jit
def kda_wy_solve_kernel(B, T_len, H, V):
    @T.prim_func
    def main(v: T.Tensor((B, T_len, H, V), "bfloat16"), u: T.Tensor((B, T_len, H, V), "bfloat16")):
        with T.Kernel(B * H, is_npu=True) as (cid, vid):
            for t in T.serial(T_len):
                for d in T.serial(V):
                    u[cid // H, t, cid % H, d] = v[cid // H, t, cid % H, d]
    return main


@tilelang.jit
def kda_state_recurrence_kernel(B, H, K, V):
    @T.prim_func
    def main(state: T.Tensor((B, H, K, V), "float32")):
        with T.Kernel(B * H, is_npu=True) as (cid, vid):
            for k in T.serial(K):
                for v in T.serial(V):
                    state[cid // H, cid % H, k, v] = state[cid // H, cid % H, k, v]
    return main


@tilelang.jit
def kda_final_output_kernel(B, T_len, H, V):
    @T.prim_func
    def main(o_inter: T.Tensor((B, T_len, H, V), "float32"), o_intra: T.Tensor((B, T_len, H, V), "float32"), o: T.Tensor((B, T_len, H, V), "bfloat16")):
        with T.Kernel(B * H, is_npu=True) as (cid, vid):
            for t in T.serial(T_len):
                for d in T.serial(V):
                    o[cid // H, t, cid % H, d] = T.cast(o_inter[cid // H, t, cid % H, d] + o_intra[cid // H, t, cid % H, d], "bfloat16")
    return main
