"""Static per-expert block mapping causing severe 4-core tail imbalance."""

import tilelang
import tilelang.language as T


@tilelang.jit
def moe_ggemm_expert_static_kernel(E=64, K=4096, N=1536):
    @T.prim_func
    def main(x, w, group_list, y):
        # Line 19: Static round-robin assignment of whole experts to 36 AIC cores!
        # When 4 hot experts hold 1023 tokens each, cores 0..3 run for 685 us while cores 4..35 finish in <40 us!
        with T.Kernel(36, is_npu=True) as (cid, _):
            for e in T.serial(E):
                if e % 36 == cid:
                    pass  # full GEMM for expert e runs sequentially on a single core
    return main
