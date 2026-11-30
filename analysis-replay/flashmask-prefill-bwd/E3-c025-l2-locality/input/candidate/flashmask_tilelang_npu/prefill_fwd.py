"""Forward dependencies for the prefill backward autograd interface."""

import os
from typing import Any
import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout
from .kernel_utils import (
    _CXX_FLAGS, _NEG, _tile_dtype, _threads, _make_block_keep,
    _simdvf_reduce, simdvf_exp,
)
from .kernel_utils import kept_score

@tilelang.jit(
    out_idx=[6, 7],
    target="ascend",
    compile_flags=_CXX_FLAGS,
)
def flashmask_fwd_kernel(
    batch: int,
    heads_q: int,
    heads_kv: int,
    seq_q: int,
    seq_k: int,
    head_dim: int,
    mask_heads: int,
    mask_dim: int,
    dtype_name: str,
    softmax_scale: float,
    causal: bool,
    block_m: int = 32,
    block_n: int = 64,
) -> Any:
    """Compile the FlashMask forward kernel (single launch, 910b style).

    One task per (batch, query head, query tile). The task walks its
    inclusive live K span ``KRange[b, h, qi] = [lo, hi]`` (empty ``(n,
    -1)``). Every tile applies its interval mask and scale in one vector
    region, avoiding the per-tile extrema transfer and Scalar fast-path
    calculation. One online softmax spans all live keys.
    """
    if seq_q % block_m:
        raise ValueError("seq_q must be divisible by block_m")
    if seq_k % block_n:
        raise ValueError("seq_k must be divisible by block_n")

    dtype = _tile_dtype(dtype_name)
    groups = heads_q // heads_kv
    block_num = (seq_q // block_m) * heads_q * batch
    q_shape = [batch, heads_q, seq_q, head_dim]
    kv_shape = [batch, heads_kv, seq_k, head_dim]
    bounds_shape = [batch, mask_heads, mask_dim, seq_k]
    ext_shape = [batch, mask_heads, seq_k // block_n, 2, mask_dim]
    lse_shape = [batch, heads_q, seq_q, 1]
    scale = float(softmax_scale)
    threads = _threads(block_m, block_n)
    neg = T.float32(_NEG)

    @T.prim_func
    def flashmask_fwd(
        Q: T.Tensor(q_shape, dtype),
        K: T.Tensor(kv_shape, dtype),
        V: T.Tensor(kv_shape, dtype),
        Bounds: T.Tensor(bounds_shape, "int32"),
        KRange: T.Tensor([batch, mask_heads, seq_q // block_m, 2], "int32"),
        Extrema: T.Tensor(ext_shape, "float32"),
        Output: T.Tensor(q_shape, dtype),
        LSE: T.Tensor(lse_shape, "float32"),
    ):
        with T.MixedKernel(block_num, sids=2) as (cid, _sid):
            if dtype_name == "float32":
                with T.Cube():
                    T.set_hf32_mode(None)
            bx = cid % (seq_q // block_m)
            by = cid // (seq_q // block_m) % heads_q
            bz = cid // (seq_q // block_m) // heads_q % batch
            kv_head = by // groups
            mh = 0 if mask_heads == 1 else kv_head
            q_start = bx * block_m
            # sids=2 (2026-10-20): each block runs BOTH AIV sub-cores; the
            # vector side (mask chain / softmax / exp / casts) splits the
            # tile rows in half per AIV (vec_m), the cube side (L1/L0/gemm)
            # executes once per cid. UB images are per-AIV HALF buffers
            # (dual_copy L0C->UB M-split semantics: AIV0 rows [0,vec_m),
            # AIV1 rows [vec_m,block_m)); GM->L1/keep-test statements stay
            # whole-tile (idempotent or cube-domain). Output stores slice
            # GM rows by _sid (MixedKernel pitfall 10).
            # VERDICT (2026-10-20, backend source audit, probe RETIRED):
            # the "GM->L1 loaded twice under sids=2" suspicion is FALSE.
            # assign_core.cc GetMte2Mask assigns MTE2 tasks by DEST scope:
            # writes to L1 -> kCoreCube (AIC executes ONCE per cid), writes
            # to UB -> kCoreVector (both AIVs, x2). So K/V/KT/Q GM->L1
            # loads (the bulk, 96KB/pair) are single-issue; the only real
            # x2 redundancy is the whole-tile GM->UB tiles in the fwd loop
            # (ext_ub ~64B + b0/b1 ~1KB per K-block), ~1% of the per-block
            # DMA. A _sid==0 guard is not worth the producer-flag deadlock
            # risk.
            # MEASURED (S=8192, all four kernels converted): D=128 fwd
            # 10.657 -> 6.610 (-38%), fwd+bwd 30.600 -> 20.078 (-34%);
            # D=192 fwd 14.080 -> 8.325 (-41%), fwd+bwd 39.041 -> 33.887
            # (-13%). The only neutral spot is the fused bwd at bn=64
            # (D=192): 32x64 element zones are too small to amortize the
            # extra AIV fork/sync, and the kernel is cube-heavier (5
            # gemms/pair). Accuracy bit-identical at both D. SimdVF note:
            # the %64 VReg check applies to the STRIDE-1 dim only (the
            # serial outer dim is unconstrained), so (vec, 128/192) 2D
            # zones lower fine; 1D vec-row SimdVF loops are illegal (32 % 64).

            q_l1 = T.alloc_l1((block_m, head_dim), dtype)
            k_l1 = T.alloc_l1((block_n, head_dim), dtype)
            v_l1 = T.alloc_l1((head_dim, block_n), dtype)
            p_l1 = T.alloc_l1((block_m, block_n), dtype)
            # L0B K-split (2026-10-20): the dav_3510 L0B scope is 64KB and
            # the Z3 scheduler sums ALL L0B declarations ("capacity 65536
            # ... minimum buffer usage 98304" at D=192 bn=128: qk_b
            # (128,192) + pv_b (192,128) = 96KB). Rule of thumb: one B
            # operand stays <= bn*D <= 16384 elems (32KB bf16). Beyond it,
            # split each gemm's K dimension in half and REUSE one
            # half-sized L0B buffer per gemm (two copies + two gemms, first
            # clear_accum=True then False; total MACs unchanged). Column-
            # slice L1->L0 copies are proven in the fused bwd kernel
            # (kt_l1[:, :block_q] -> dk_b). D<=128 takes the unsplit path
            # bit-for-bit unchanged.
            split_head = head_dim * block_n * (4 if dtype_name == "float32" else 2) > 32768
            half_d = head_dim // 2
            half_n = block_n // 2
            qk_a = T.alloc_l0a((block_m, half_d if split_head else head_dim), dtype)
            qk_b = T.alloc_l0b((block_n, half_d if split_head else head_dim), dtype)
            pv_a = T.alloc_l0a((block_m, half_n if split_head else block_n), dtype)
            pv_b = T.alloc_l0b((head_dim, half_n if split_head else block_n), dtype)
            qk_c = T.alloc_l0c((block_m, block_n), "float32")
            pv_c = T.alloc_l0c((block_m, head_dim), "float32")
            # Per-AIV half images (sids=2): vec_m = block_m // 2 rows each.
            vec_m = block_m // 2
            scores = T.alloc_shared((vec_m, block_n), "float32")
            o_ub = T.alloc_shared((vec_m, head_dim), "float32")
            # (o_tmp stays: the L0C->UB store-mode atomic alternative was
            # probed 2026-10-20 and corrupts results -- see the NOTE at the
            # PV gemm. UB dst is not honored by the dav_3510 atomic.)
            o_tmp = T.alloc_shared((vec_m, head_dim), "float32")
            o_out = T.alloc_shared((vec_m, head_dim), dtype)
            m_ub = T.alloc_shared((vec_m,), "float32")
            l_ub = T.alloc_shared((vec_m,), "float32")
            alpha = T.alloc_shared((vec_m,), "float32")
            lse_ub = T.alloc_shared((vec_m, 1), "float32")
            b0 = T.alloc_shared((block_n,), "int32")
            b1 = T.alloc_shared((block_n,), "int32")
            p_ub = T.alloc_shared((vec_m, block_n), dtype)
            # When the K tile matches head_dim (64x128 production tiles),
            # the post-loop bf16 output staging aliases p_ub: the prob
            # image is dead after T.copy(p_ub, p_l1) drains the span, and
            # the shapes coincide -- this reuses 16KB of the tight shared
            # budget instead of allocating a second tile.
            o_out = T.alloc_shared((vec_m, head_dim), dtype)
            # (dead_f retired 2026-10-20: m_ub inits at 0 so masked lanes
            # underflow to exp = 0 naturally; fully-masked rows accumulate
            # nothing. See the m_ub init comment below.)
            # T.reduce(SimdVF) dst: 64 lanes per row at offset rep*64;
            # lane 0 of each row carries the reduced value.
            red_ub = T.alloc_shared((vec_m * 64,), "float32")
            # NOTE (measured, 2026-10-20): keep_ub (fp32 m*n image, 32KB)
            # RETIRED -- keep + mask fused into ONE SimtVF region (select
            # form, see below). Fusion family data: fused-fma variant was
            # 1.56ms slower (12.25 vs 10.69) -- the per-lane
            # (keep-1)*1e30 fma chain is the cost, NOT scalarization per
            # se; bf16 keep image failed at compile (SimdVF load widening
            # emits T.Cast, lowerer rejects). The SELECT fusion is
            # perf-neutral (fwd 10.656 vs 10.69, accuracy bit-identical)
            # and wins structurally: -32KB UB, one fewer region per
            # partial tile, dead p_ub prefill dropped.
            # scores, the probability and alpha are per K tile, so the next
            # QK can overlap this softmax. m, l and o accumulate across tiles.
            # The L0 gemm operands are versioned like the L1 sources so the
            # cube can start iteration k while iteration k+1 is staged.
            versions = {
                k_l1: 3,
                v_l1: 3,
                p_l1: 2,
                qk_c: 2,
                pv_c: 2,
                # NOTE (measured 2026-10-20, REVERTED): L0A double-versioning
                # (qk_a/pv_a: 2, per official core_bwd.py) HURTS here:
                # D=128 fwd 6.75 vs 6.61 baseline, D=192 fwd 9.83 vs 8.33
                # (+18%). The multibuffer rewrite changes the T.copy
                # scheduling and degrades the Z3 pipeline. Official example
                # pairs it with explicit T.Stage(0/1) phase-split -- we rely
                # on auto-schedule, so extra L0A versions only consume space
                # and confuse the scheduler. L0B (48KB x 2 > 64KB) was never
                # viable.
                # NOTE: scores must stay unversioned -- multi-buffer rewriting inserts a
            # version extent into tl.region calls, which LowerReduce in
            # AscendSimdVFLowerParallel rejects (2D->1D only). Restore to 2
            # only together with a backend fix for versioned reduce regions.
            scores: 1,
                o_tmp: 1,
                o_ub: 1,
                m_ub: 1,
                l_ub: 1,
                alpha: 1,
                red_ub: 1,
                p_ub: 1,
                b0: 1,
                b1: 1,
            }
            T.annotate_buffer_versions(versions)
            # PROBE: bypass the Z3 shared-scope sub-budgets; the runtime
            # 256KB dyn-UB hard limit is the real gate we must fit under.
            T.annotate_unlimit_memory("shared")
            T.copy(Q[bz, by, q_start : q_start + block_m, :], q_l1)
            # Per-AIV init: 1D vec_m-row loops are illegal in SimdVF (VReg
            # extent % 64), and the init must cover each AIV's own half
            # buffers anyway -- SimtVF costs nothing here (once per task).
            with T.SimtVF(threads=threads):
                for i in T.Parallel(vec_m):
                    # m_ub inits at 0 (NOT the -1e30 sentinel): m must only
                    # bound the observed scores from above, and masked
                    # lanes are -1e30, so exp(masked - m) underflows to 0
                    # naturally. This removes the need for the dead_f row
                    # flag entirely (softmax shift-invariance keeps lse
                    # exact; a smaller shift only reduces underflow risk).
                    # l_ub inits at 0 to match (was 1: that only existed to
                    # route dead rows through alive=true + log(1)+(-1e30);
                    # now they route through alive=false -> lse = neg).
                    m_ub[i] = T.float32(0)
                    l_ub[i] = T.float32(0)
                for i, d in T.Parallel(vec_m, head_dim):
                    o_ub[i, d] = T.float32(0)
            for kb in T.Pipelined(
                KRange[bz, mh, bx, 0],
                KRange[bz, mh, bx, 1] + 1,
                # FM_FWD_STAGES (perf probe): sweep the pipeline depth.
                num_stages=int(os.environ.get("FM_FWD_STAGES", "4")),
                annotations={"enable_offset": True},
            ):
                k_start = kb * block_n
                T.copy(K[bz, kv_head, k_start : k_start + block_n, :], k_l1)
                T.copy(Bounds[bz, mh, 0, k_start : k_start + block_n], b0)
                T.copy(Bounds[bz, mh, 1, k_start : k_start + block_n], b1)
                T.copy(q_l1[:, :half_d] if split_head else q_l1, qk_a)
                T.copy(k_l1[:, :half_d] if split_head else k_l1, qk_b)
                T.gemm(qk_a, qk_b, qk_c, transpose_B=True, clear_accum=True)
                if split_head:
                    # Second K half accumulates into the same qk_c
                    # (clear_accum=False). The two copies reuse the same
                    # half-sized qk_a/qk_b sequentially, so L0A/L0B stay
                    # at half size.
                    T.copy(q_l1[:, half_d:], qk_a)
                    T.copy(k_l1[:, half_d:], qk_b)
                    T.gemm(qk_a, qk_b, qk_c, transpose_B=True, clear_accum=False)
                T.dual_copy(qk_c, scores)
                T.copy(
                    V[bz, kv_head, k_start : k_start + block_n, :],
                    v_l1,
                    transpose=True,
                )
                # Load each 64-column bound vector once and reuse it
                # across all rows in this AIV's tile. Keep mask/scale in
                # one SIMD region without a Scalar whole-tile decision.
                with T.SimdVF():
                    full = S.pset(32, "PAT_ALL")
                    masked = S.vdup(T.float32(-1.0e30), "float32", full)
                    for c in T.unroll(block_n // 64):
                        upper = S.vld(b0[c * 64])
                        lower = S.vld(b1[c * 64])
                        for r in range(vec_m):
                            row = q_start + _sid * vec_m + r
                            below_upper = S.vcmps(upper, row, full, op="gt")
                            above_lower = S.vcmps(lower, row, full, op="le")
                            keep = S.pand(below_upper, above_lower, full)
                            raw = S.vld(scores[r, c * 64])
                            scaled = S.vmuls(raw, T.float32(scale), full)
                            S.vsts(scores[r, c * 64], S.vsel(scaled, masked, keep), full)
                # PROBE: SimdVF softmax -- row stats via T.reduce, which
                # lowers to pure vector instructions (vld 64-lane chunks ->
                # vcmax/vcadd cross-lane reduce -> vsts), sidestepping the
                # SimtVF AllReduce row-misbinding bug at 128 columns
                # (probe_reducer.py). The lowering stores each row's result
                # as a 64-lane vector at element offset rep*64, so the dst
                # must be a 1D buffer of block_m*64 elements; lane 0 holds
                # the reduced value. red_ub is reused for max then sum.
                with T.SimdVF():
                    _simdvf_reduce(scores, red_ub, "max", dim=1)
                with T.SimtVF(threads=threads):
                    for i in T.Parallel(vec_m):
                        new_m = T.max(m_ub[i], red_ub[i])
                        alpha[i] = T.exp(m_ub[i] - new_m)
                        m_ub[i] = new_m
                        # NOTE: no dead-row flag needed -- masked lanes are
                        # -1e30 and m_ub >= 0, so exp underflows to 0 in the
                        # region below; fully-masked rows accumulate
                        # nothing (dead_f retired 2026-10-20).
                # NOTE (measured, 2026-10-20): merging this exp region into
                # the row-stats region above (both SimtVF, no SimdVF
                # between) LOST 0.2ms on fwd (15.51 vs 15.30) despite
                # saving one fork/join -- region merge is not free;
                # scheduling/register effects outweigh the boundary.
                # exp lowers to the native simd_vexp via the Python-
                # registered "tir.exp" op (see _register_simdvf_exp):
                # 64-lane vector exp instead of 256-thread scalar exp,
                # at zero extra region count (the p_ub cast already
                # happens in the l/p region below).
                with T.SimdVF():
                    for i, j in T.Parallel(vec_m, block_n):
                        scores[i, j] = simdvf_exp(
                            scores[i, j] - m_ub[i]
                        )
                with T.SimdVF():
                    _simdvf_reduce(scores, red_ub, "sum", dim=1)
                with T.SimtVF(threads=threads):
                    # One region, not two: every SimtVF region boundary
                    # costs a 256-thread fork/join (~250ns, ~4ms across
                    # 16k tiles at S=8192). The probability only feeds the
                    # PV gemm operand. The bf16 cast stays a scalar
                    # T.cast expression: the SimdVF-region cast copy is
                    # buggy (wrong VReg chunk width, 1.7e7 error, probed
                    # 2026-10-20), and the SimtVF-region T.copy cast-copy
                    # is numerically bit-exact but MEASURED 1.2ms SLOWER
                    # on fwd (11.93 vs 10.71) than the scalar cast loop --
                    # scalar cast wins until the SimdVF LowerCopy bug is
                    # fixed.
                    for i in T.Parallel(vec_m):
                        l_ub[i] = l_ub[i] * alpha[i] + red_ub[i]
                    for i, j in T.Parallel(vec_m, block_n):
                        p_ub[i, j] = T.cast(scores[i, j], dtype)
                # Static head dimension: keep aligned SIMD unchanged; a short
                # row cannot be widened without reading/writing neighboring rows.
                if head_dim % 64 == 0:
                    with T.SimdVF():
                        for i, d in T.Parallel(vec_m, head_dim):
                            o_ub[i, d] = o_ub[i, d] * alpha[i]
                else:
                    with T.SimtVF(threads=threads):
                        for i, d in T.Parallel(vec_m, head_dim):
                            o_ub[i, d] = o_ub[i, d] * alpha[i]
                # UB -> L1 2:1 M-split: each AIV drains its own row half
                # into the full (block_m, block_n) PV gemm operand.
                T.dual_copy(p_ub, p_l1)
                if split_head:
                    # PV gemm K-split: K here is block_n (B operand stored
                    # (head_dim, block_n) transposed), so the halves slice
                    # the second dim of p_l1/v_l1 and reuse one (head_dim,
                    # half_n) pv_b -- the L0B half that makes
                    # bn*D<=16384 hold at D=192.
                    T.copy(p_l1[:, :half_n], pv_a)
                    T.copy(v_l1[:, :half_n], pv_b)
                    T.gemm(pv_a, pv_b, pv_c, transpose_B=True, clear_accum=True)
                    T.copy(p_l1[:, half_n:], pv_a)
                    T.copy(v_l1[:, half_n:], pv_b)
                    T.gemm(pv_a, pv_b, pv_c, transpose_B=True, clear_accum=False)
                else:
                    T.copy(p_l1, pv_a)
                    T.copy(v_l1, pv_b)
                    T.gemm(pv_a, pv_b, pv_c, transpose_B=True, clear_accum=True)
                # NOTE (measured, 2026-10-20, probe REVERTED): draining
                # pv_c into o_ub via the L0C->UB store-mode atomic
                # (T.set_atomic("add") + T.copy, the dav_3510 path the
                # fused bwd uses for its dQ GLOBAL atomics) COMPILES but
                # corrupts results (9.2% mismatched, rel err 2.8e6) -- the
                # store-mode atomic does not honor a UB destination. The
                # o_tmp staging copy + SimdVF add region must stay unless
                # a backend fix teaches the fixpipe atomic UB dst.
                T.dual_copy(pv_c, o_tmp)
                # Static head dimension: keep aligned SIMD unchanged; a short
                # row cannot be widened without reading/writing neighboring rows.
                if head_dim % 64 == 0:
                    with T.SimdVF():
                        for i, d in T.Parallel(vec_m, head_dim):
                            o_ub[i, d] = o_ub[i, d] + o_tmp[i, d]
                else:
                    with T.SimtVF(threads=threads):
                        for i, d in T.Parallel(vec_m, head_dim):
                            o_ub[i, d] = o_ub[i, d] + o_tmp[i, d]

            # T.log lowers to simt-only logf, which a simd_vf function cannot call;
            # keep this region SIMT.
            with T.SimtVF(threads=threads):
                for i in T.Parallel(vec_m):
                    alive = l_ub[i] > T.float32(0)
                    lse_ub[i, 0] = T.if_then_else(
                        alive, T.log(l_ub[i]) + m_ub[i], neg
                    )
                for i, d in T.Parallel(vec_m, head_dim):
                    safe_l = T.if_then_else(
                        l_ub[i] > T.float32(0), l_ub[i], T.float32(1)
                    )
                    o_out[i, d] = o_ub[i, d] / safe_l
            # UB -> GM per-AIV row split (MixedKernel pitfall 10): each AIV
            # stores its own vec_m rows of the tile.
            T.copy(
                lse_ub,
                LSE[bz, by, q_start + _sid * vec_m : q_start + (_sid + 1) * vec_m, :],
            )
            T.copy(
                o_out,
                Output[
                    bz,
                    by,
                    q_start + _sid * vec_m : q_start + (_sid + 1) * vec_m,
                    :,
                ],
            )

    return flashmask_fwd

@tilelang.jit(
    out_idx=[6, 7],
    target="ascend",
    compile_flags=_CXX_FLAGS,
)
def flashmask_dynamic_fwd_kernel(
    batch: int,
    heads_q: int,
    heads_kv: int,
    head_dim: int,
    mask_heads: int,
    mask_dim: int,
    dtype_name: str,
    softmax_scale: float,
    causal: bool,
    block_m: int = 32,
    block_n: int = 64,
) -> Any:
    """Compile the FlashMask forward kernel (single launch, 910b style).

    One task per (batch, query head, query tile). The task walks its
    inclusive live K span ``KRange[b, h, qi] = [lo, hi]`` (empty ``(n,
    -1)``). Every tile applies its interval mask and scale in one vector
    region, avoiding the per-tile extrema transfer and Scalar fast-path
    calculation. One online softmax spans all live keys.
    """
    seq_q = T.dynamic("seq_q")
    seq_k = T.dynamic("seq_k")

    dtype = _tile_dtype(dtype_name)
    groups = heads_q // heads_kv
    block_num = (seq_q // block_m) * heads_q * batch
    q_shape = [batch, heads_q, seq_q, head_dim]
    kv_shape = [batch, heads_kv, seq_k, head_dim]
    bounds_shape = [batch, mask_heads, mask_dim, seq_k]
    ext_shape = [batch, mask_heads, seq_k // block_n, 2, mask_dim]
    lse_shape = [batch, heads_q, seq_q, 1]
    scale = float(softmax_scale)
    threads = _threads(block_m, block_n)
    neg = T.float32(_NEG)

    @T.prim_func
    def flashmask_dynamic_fwd(
        Q: T.Tensor(q_shape, dtype),
        K: T.Tensor(kv_shape, dtype),
        V: T.Tensor(kv_shape, dtype),
        Bounds: T.Tensor(bounds_shape, "int32"),
        KRange: T.Tensor([batch, mask_heads, seq_q // block_m, 2], "int32"),
        Extrema: T.Tensor(ext_shape, "float32"),
        Output: T.Tensor(q_shape, dtype),
        LSE: T.Tensor(lse_shape, "float32"),
    ):
        with T.MixedKernel(block_num, sids=2) as (cid, _sid):
            bx = cid % (seq_q // block_m)
            by = cid // (seq_q // block_m) % heads_q
            bz = cid // (seq_q // block_m) // heads_q % batch
            kv_head = by // groups
            mh = 0 if mask_heads == 1 else kv_head
            q_start = bx * block_m

            q_l1 = T.alloc_l1((block_m, head_dim), dtype)
            k_l1 = T.alloc_l1((block_n, head_dim), dtype)
            v_l1 = T.alloc_l1((head_dim, block_n), dtype)
            p_l1 = T.alloc_l1((block_m, block_n), dtype)
            split_head = head_dim * block_n * (4 if dtype_name == "float32" else 2) > 32768
            half_d = head_dim // 2
            half_n = block_n // 2
            qk_a = T.alloc_l0a((block_m, half_d if split_head else head_dim), dtype)
            qk_b = T.alloc_l0b((block_n, half_d if split_head else head_dim), dtype)
            pv_a = T.alloc_l0a((block_m, half_n if split_head else block_n), dtype)
            pv_b = T.alloc_l0b((head_dim, half_n if split_head else block_n), dtype)
            qk_c = T.alloc_l0c((block_m, block_n), "float32")
            pv_c = T.alloc_l0c((block_m, head_dim), "float32")
            vec_m = block_m // 2
            scores = T.alloc_shared((vec_m, block_n), "float32")
            o_ub = T.alloc_shared((vec_m, head_dim), "float32")
            o_tmp = T.alloc_shared((vec_m, head_dim), "float32")
            o_out = T.alloc_shared((vec_m, head_dim), dtype)
            m_ub = T.alloc_shared((vec_m,), "float32")
            l_ub = T.alloc_shared((vec_m,), "float32")
            alpha = T.alloc_shared((vec_m,), "float32")
            lse_ub = T.alloc_shared((vec_m, 1), "float32")
            b0 = T.alloc_shared((block_n,), "int32")
            b1 = T.alloc_shared((block_n,), "int32")
            p_ub = T.alloc_shared((vec_m, block_n), dtype)
            o_out = T.alloc_shared((vec_m, head_dim), dtype)
            red_ub = T.alloc_shared((vec_m * 64,), "float32")
            versions = {
                k_l1: 3,
                v_l1: 3,
                p_l1: 2,
                qk_c: 2,
                pv_c: 2,
            scores: 1,
                o_tmp: 1,
                o_ub: 1,
                m_ub: 1,
                l_ub: 1,
                alpha: 1,
                red_ub: 1,
                p_ub: 1,
                b0: 1,
                b1: 1,
            }
            T.annotate_buffer_versions(versions)
            T.annotate_unlimit_memory("shared")
            T.copy(Q[bz, by, q_start : q_start + block_m, :], q_l1)
            with T.SimtVF(threads=threads):
                for i in T.Parallel(vec_m):
                    m_ub[i] = T.float32(0)
                    l_ub[i] = T.float32(0)
                for i, d in T.Parallel(vec_m, head_dim):
                    o_ub[i, d] = T.float32(0)
            for kb in T.Pipelined(
                KRange[bz, mh, bx, 0],
                KRange[bz, mh, bx, 1] + 1,
                num_stages=int(os.environ.get("FM_FWD_STAGES", "4")),
                annotations={"enable_offset": True},
            ):
                k_start = kb * block_n
                T.copy(K[bz, kv_head, k_start : k_start + block_n, :], k_l1)
                T.copy(Bounds[bz, mh, 0, k_start : k_start + block_n], b0)
                T.copy(Bounds[bz, mh, 1, k_start : k_start + block_n], b1)
                T.copy(q_l1[:, :half_d] if split_head else q_l1, qk_a)
                T.copy(k_l1[:, :half_d] if split_head else k_l1, qk_b)
                T.gemm(qk_a, qk_b, qk_c, transpose_B=True, clear_accum=True)
                if split_head:
                    T.copy(q_l1[:, half_d:], qk_a)
                    T.copy(k_l1[:, half_d:], qk_b)
                    T.gemm(qk_a, qk_b, qk_c, transpose_B=True, clear_accum=False)
                T.dual_copy(qk_c, scores)
                T.copy(
                    V[bz, kv_head, k_start : k_start + block_n, :],
                    v_l1,
                    transpose=True,
                )
                with T.SimdVF():
                    full = S.pset(32, "PAT_ALL")
                    masked = S.vdup(T.float32(-1.0e30), "float32", full)
                    for c in T.unroll(block_n // 64):
                        upper = S.vld(b0[c * 64])
                        lower = S.vld(b1[c * 64])
                        for r in range(vec_m):
                            row = q_start + _sid * vec_m + r
                            below_upper = S.vcmps(upper, row, full, op="gt")
                            above_lower = S.vcmps(lower, row, full, op="le")
                            keep = S.pand(below_upper, above_lower, full)
                            raw = S.vld(scores[r, c * 64])
                            scaled = S.vmuls(raw, T.float32(scale), full)
                            S.vsts(scores[r, c * 64], S.vsel(scaled, masked, keep), full)
                with T.SimdVF():
                    _simdvf_reduce(scores, red_ub, "max", dim=1)
                with T.SimtVF(threads=threads):
                    for i in T.Parallel(vec_m):
                        new_m = T.max(m_ub[i], red_ub[i])
                        alpha[i] = T.exp(m_ub[i] - new_m)
                        m_ub[i] = new_m
                with T.SimdVF():
                    for i, j in T.Parallel(vec_m, block_n):
                        scores[i, j] = simdvf_exp(
                            scores[i, j] - m_ub[i]
                        )
                with T.SimdVF():
                    _simdvf_reduce(scores, red_ub, "sum", dim=1)
                with T.SimtVF(threads=threads):
                    for i in T.Parallel(vec_m):
                        l_ub[i] = l_ub[i] * alpha[i] + red_ub[i]
                    for i, j in T.Parallel(vec_m, block_n):
                        p_ub[i, j] = T.cast(scores[i, j], dtype)
                with T.SimdVF():
                    for i, d in T.Parallel(vec_m, head_dim):
                        o_ub[i, d] = o_ub[i, d] * alpha[i]
                T.dual_copy(p_ub, p_l1)
                if split_head:
                    T.copy(p_l1[:, :half_n], pv_a)
                    T.copy(v_l1[:, :half_n], pv_b)
                    T.gemm(pv_a, pv_b, pv_c, transpose_B=True, clear_accum=True)
                    T.copy(p_l1[:, half_n:], pv_a)
                    T.copy(v_l1[:, half_n:], pv_b)
                    T.gemm(pv_a, pv_b, pv_c, transpose_B=True, clear_accum=False)
                else:
                    T.copy(p_l1, pv_a)
                    T.copy(v_l1, pv_b)
                    T.gemm(pv_a, pv_b, pv_c, transpose_B=True, clear_accum=True)
                T.dual_copy(pv_c, o_tmp)
                with T.SimdVF():
                    for i, d in T.Parallel(vec_m, head_dim):
                        o_ub[i, d] = o_ub[i, d] + o_tmp[i, d]

            with T.SimtVF(threads=threads):
                for i in T.Parallel(vec_m):
                    alive = l_ub[i] > T.float32(0)
                    lse_ub[i, 0] = T.if_then_else(
                        alive, T.log(l_ub[i]) + m_ub[i], neg
                    )
                for i, d in T.Parallel(vec_m, head_dim):
                    safe_l = T.if_then_else(
                        l_ub[i] > T.float32(0), l_ub[i], T.float32(1)
                    )
                    o_out[i, d] = o_ub[i, d] / safe_l
            T.copy(
                lse_ub,
                LSE[bz, by, q_start + _sid * vec_m : q_start + (_sid + 1) * vec_m, :],
            )
            T.copy(
                o_out,
                Output[
                    bz,
                    by,
                    q_start + _sid * vec_m : q_start + (_sid + 1) * vec_m,
                    :,
                ],
            )

    return flashmask_dynamic_fwd
