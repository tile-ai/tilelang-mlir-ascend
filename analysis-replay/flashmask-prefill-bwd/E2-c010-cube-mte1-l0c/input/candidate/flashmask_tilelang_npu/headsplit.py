"""Four-way GQA head partition of the C006 fused backward pipeline."""
import os
from typing import Any
import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout
from .kernels import _CXX_FLAGS, _NEG, _tile_dtype, _threads, _make_block_keep

@tilelang.jit(target="ascend", compile_flags=_CXX_FLAGS)
def flashmask_bwd_headsplit_kernel(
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
    block_k: int = 64,
    block_q: int = 64,
    head_parts: int = 4,
) -> Any:
    """Four partitions per KV task, retaining the C006 qi pipeline.

    Each partition handles an equal contiguous GQA-head group. Its dK/dV
    L0C accumulators clear on local head zero and drain with FP32 atomics
    into interface-provided zero outputs. dQ uses the original atomics.
    """
    if seq_q % block_q:
        raise ValueError("seq_q must be divisible by block_q")
    if seq_k % block_k:
        raise ValueError("seq_k must be divisible by block_k")
    if causal or mask_dim != 2:
        raise ValueError("bwd kernel supports only the non-causal D=2 layout")

    dtype = _tile_dtype(dtype_name)
    groups = heads_q // heads_kv
    if head_parts != 4 or groups % head_parts:
        raise ValueError("headsplit requires four equal GQA partitions")
    heads_per_part = groups // head_parts
    scale = float(softmax_scale)
    num_kv_blocks = seq_k // block_k
    block_num = heads_kv * max(num_kv_blocks, 1) * batch * head_parts
    q_shape = [batch, heads_q, seq_q, head_dim]
    kv_shape = [batch, heads_kv, seq_k, head_dim]
    bounds_shape = [batch, mask_heads, mask_dim, seq_k]
    ext_shape = [batch, mask_heads, seq_k // block_k, 2, mask_dim]
    lse_shape = [batch, heads_q, seq_q, 1]
    delta_shape = [batch, heads_q, seq_q]
    threads = _threads(block_q, block_k)
    neg = T.float32(_NEG)
    block_keep = _make_block_keep(mask_dim, causal, seq_q, seq_k, block_q, block_k)

    @T.prim_func
    def flashmask_bwd_headsplit(
        Q: T.Tensor(q_shape, dtype),
        K: T.Tensor(kv_shape, dtype),
        V: T.Tensor(kv_shape, dtype),
        dO: T.Tensor(q_shape, dtype),
        LSE: T.Tensor(lse_shape, "float32"),
        Delta: T.Tensor(delta_shape, "float32"),
        Bounds: T.Tensor(bounds_shape, "int32"),
        QRange: T.Tensor([batch, mask_heads, seq_k // block_k, 2], "int32"),
        Extrema: T.Tensor(ext_shape, "float32"),
        dQ: T.Tensor(q_shape, "float32"),
        dK: T.Tensor(kv_shape, "float32"),
        dV: T.Tensor(kv_shape, "float32"),
    ):
        with T.MixedKernel(block_num, sids=2) as (cid, _sid):
            base = cid // head_parts
            part = cid % head_parts
            kv_head = base % heads_kv
            by_kv = (base // heads_kv) % max(num_kv_blocks, 1)
            bz = base // (heads_kv * max(num_kv_blocks, 1))
            mh = 0 if mask_heads == 1 else kv_head
            k_start = by_kv * block_k
            # sids=2 (2026-10-20): same per-AIV half-row scheme as the fwd
            # kernel (see its NOTE) -- vector zones split block_q rows per
            # AIV (vec_q), cube-side L1/L0/gemm/L0C->GM statements execute
            # once per cid. UB images are per-AIV half buffers.

            k_l1 = T.alloc_l1((block_k, head_dim), dtype)
            v_l1 = T.alloc_l1((block_k, head_dim), dtype)
            kt_l1 = T.alloc_l1((head_dim, block_k), dtype)
            q_l1 = T.alloc_l1((block_q, head_dim), dtype)
            do_l1 = T.alloc_l1((block_q, head_dim), dtype)
            p_l1 = T.alloc_l1((block_q, block_k), dtype)
            ds_l1 = T.alloc_l1((block_q, block_k), dtype)
            # L0B K-split (2026-10-20): same bn*D>16384 rule as the fwd
            # kernel (see its declaration NOTE). qk_b serves BOTH the QK
            # and dP gemms as the B operand with K=head_dim, so one
            # half-sized (block_k, half_d) tile covers both (two copies +
            # two gemms each, first clear_accum=True then False). dk_b
            # (head_dim, block_q) is 24KB and stays whole; the split drops
            # the L0B sum 72KB -> 48KB at D=192 block_k=128 (Z3 rejected
            # the unsplit 73728 > 65536).
            split_head = block_k * head_dim > 16384
            half_d = head_dim // 2
            qk_a = T.alloc_l0a((block_q, half_d if split_head else head_dim), dtype)
            qk_b = T.alloc_l0b((block_k, half_d if split_head else head_dim), dtype)
            dk_a = T.alloc_l0a((block_k, block_q), dtype)
            dk_b = T.alloc_l0b((head_dim, block_q), dtype)
            # dS @ K gemm's A operand, one block_q-wide K-half at a time.
            # (Same (block_q, block_q) extent for every block_k: the K
            # extent is split so the B operand always fits dk_b.)
            dq_a = T.alloc_l0a((block_q, block_q), dtype)
            qk_c = T.alloc_l0c((block_q, block_k), "float32")
            dk_c = T.alloc_l0c((block_k, head_dim), "float32")
            dv_c = T.alloc_l0c((block_k, head_dim), "float32")
            dq_c = T.alloc_l0c((block_q, head_dim), "float32")
            # Per-AIV half images (sids=2): vec_q = block_q // 2 rows each.
            vec_q = block_q // 2
            qk_ub = T.alloc_shared((vec_q, block_k), "float32")
            dp_ub = T.alloc_shared((vec_q, block_k), "float32")
            # P/dS images (2026-10-20 SIMD pack probes, per official core_bwd.py
            # pack_p_ds). PROBE HISTORY at block_k=128 (D=128): (a) full NZ
            # pack (vld2+vexpdif+vcvt/vor/vsstb into compact-NZ UB images,
            # drains as pure copies) compiled clean + bit-identical
            # accuracy but bwd 13.84 vs 13.48 baseline -- the NZ images
            # must stay UNVERSIONED (raw vsstb pointers cannot be
            # multi-buffered) which forfeits the p_ub/ds_ub v2 cross-
            # iteration overlap, and 32B-scatter stores are slow; (b) Z3
            # unsat once at compile (nondeterministic, not reproducible).
            # Variant (e) keeps the OLD p_ub/ds_ub images (v2 + ND->NZ
            # drains) and only replaces the exp/cast + ds + cast trio of
            # regions with ONE MicroAPI SimdVF region using contiguous
            # vsts stores -- isolates "MicroAPI computation" from "NZ
            # packing". FM_BWD_SIMD_PACK defaults OFF: verdicts (2026-10-20) --
            # (a) full NZ pack: bit-identical accuracy, bwd 13.84 vs 13.48
            # (+2.7%): the NZ images must stay unversioned (raw vsstb
            # pointers cannot be multi-buffered) which forfeits the
            # p_ub/ds_ub v2 overlap, and 32B-scatter stores are slow;
            # (e) same images + vsts stores: bwd 15.28 (+13%) -- the
            # MicroAPI `for r in range(rows)` loop is ROW-SERIAL and
            # becomes a scheduler bubble; official core_bwd.py only wins
            # with it because T.Stage(0/1) produce/consume overlaps that
            # serial vector work with cube compute (Q_STAGES=4), which we
            # do not have under auto-schedule; (f) folding the ds cast
            # into the ds SimdVF region hits the known lowerer bug
            # ("2D parallel requires one dimension with stride=1, got
            # outer stride=-1 inner stride=-1", AscendSimdVFLowerParallel)
            # -- needs a tilelang backend fix, user-gated. Net: MicroAPI
            # packing is only worth revisiting TOGETHER with the T.Stage
            # restructure (example technique #4).
            simd_pack = block_k == 128 and os.environ.get(
                "FM_BWD_SIMD_PACK", "0"
            ) == "1"
            p_ub = T.alloc_shared((vec_q, block_k), dtype)
            ds_ub = T.alloc_shared((vec_q, block_k), dtype)
            lse_ub = T.alloc_shared((vec_q, 1), "float32")
            delta_ub = T.alloc_shared((vec_q,), "float32")
            ext_ub = T.alloc_shared((2, mask_dim), "float32")
            b0 = T.alloc_shared((block_k,), "int32")
            b1 = T.alloc_shared((block_k,), "int32")
            # NOTE (2026-10-20, keep_ub RETIRED at every shape, ONE merged SimtVF
            # region): the slow path everywhere is a single SimtVF region --
            # kept_score inline + -2e30 sentinel + exp + cast. The sentinel
            # needs no keep re-application: dead rows have lse == -1e30 so
            # exp(-2e30 + 1e30) underflows to 0; live-row masked lanes sit
            # at -2e30 and underflow the same way. Measured (fwd+bwd):
            # block_k=64 (D=192 fused@bn64) merged 38.6 vs 37.4 old keep_ub
            # baseline -- any split loses badly there (2-region all-SimtVF
            # 42.861, 3-region SimdVF-exp 47.7). block_k=128 (D=128):
            # merged 32.769 vs 30.040 for the 3-region fwd-style form
            # (select + SimdVF exp + separate cast) -- the shape branch was
            # dropped for one uniform region structure (user call, 2026-10-
            # 20); numbers stay recorded here if it ever needs restoring.
            versions = {
                q_l1: 4,
                do_l1: 4,
                p_l1: 4,
                ds_l1: 4,
                # k_l1/v_l1 stay single-version: their only write is the
                # task-level hoisted K/V load (outside the Pipelined loop),
                # so multi-buffering is meaningless for them. Requesting 2
                # versions here made the Z3 scheduler return unsat (it
                # fell back to a weaker topological sort) and the pass
                # then warned the versions were not eligible.
                kt_l1: 1,
                qk_c: 2,
                dk_c: 1,
                dv_c: 1,
                # Transient per-pair tile: the gemm and its atomic drain
                # stay inside one pipeline iteration (same-iteration
                # ordering, like dkdv's version-1 UB tiles).
                dq_c: 1,
                qk_ub: 1,
                dp_ub: 1,
                p_ub: 2,
                ds_ub: 2,
                lse_ub: 2,
                delta_ub: 2,
                b0: 1,
                b1: 1,
                ext_ub: 1,
            }
            T.annotate_buffer_versions(versions)

            T.copy(K[bz, kv_head, k_start : k_start + block_k, :], k_l1)
            T.copy(V[bz, kv_head, k_start : k_start + block_k, :], v_l1)
            # K^T for the per-pair dS @ K gemm: the KV tile is fixed for
            # the whole task, so this hoists out of both loops.
            T.copy(
                K[bz, kv_head, k_start : k_start + block_k, :],
                kt_l1,
                transpose=True,
            )
            T.copy(Bounds[bz, mh, 0, k_start : k_start + block_k], b0)
            T.copy(Bounds[bz, mh, 1, k_start : k_start + block_k], b1)
            T.copy(Extrema[bz, mh, by_kv, :, :], ext_ub)
            for local_head in range(heads_per_part):
                head = part * heads_per_part + local_head
                by_head = kv_head * groups + head
                for qi in T.Pipelined(
                    QRange[bz, mh, by_kv, 0],
                    QRange[bz, mh, by_kv, 1] + 1,
                    # FM_BWD_STAGES (perf probe, 2026-10-20): shared with
                    # the dkdv kernel -- see the NOTE there. Measured sweep
                    # at D=192 (block_k=64, vecdot-delta baseline 33.050):
                    # stages=2 33.050 / 3 33.854 / 4 31.200 (-5.6%) /
                    # 5 AI Core trap (retCode 0x26, deeper buffering
                    # overflows a dav-3510 limit) -- 4 is the ceiling.
                    # block_k=128 (D=128) measured stages=2 optimal, so the
                    # default is shape-dependent (deeper stages multiply the
                    # versioned L1 K/V/KT staging; bk=64 x D=192 has the
                    # headroom, bk=128 does not).
                    num_stages=int(
                        os.environ.get(
                            "FM_BWD_STAGES", "4" if block_k <= 64 else "2"
                        )
                    ),
                    annotations={"enable_offset": True},
                ):
                    if dtype == "bfloat16" and block_k == 128 and block_q == 64 and head_dim in (64, 128) and not simd_pack:
                        # Manual source order follows the existing cross-qi pipeline. Stage offsets
                        # are applied by the compiler; every expression below uses logical qi.
                        with T.Stage(0):
                            T.copy(Q[bz, by_head, qi * block_q : (qi + 1) * block_q, :], q_l1)
                            T.copy(dO[bz, by_head, qi * block_q : (qi + 1) * block_q, :], do_l1)
                            T.copy(LSE[bz, by_head, qi * block_q + _sid * vec_q : qi * block_q + (_sid + 1) * vec_q, :], lse_ub)
                            T.copy(Delta[bz, by_head, qi * block_q + _sid * vec_q : qi * block_q + (_sid + 1) * vec_q], delta_ub)
                        with T.Stage(2):
                            T.copy(q_l1, dk_b, transpose=True)
                            T.gemm(dk_a, dk_b, dk_c, transpose_B=True,
                                   clear_accum=(qi == QRange[bz, mh, by_kv, 0]) if local_head == 0 else False)
                        with T.Stage(3):
                            T.set_atomic("add", "float32")
                            T.copy(dq_c, dQ[bz, by_head, qi * block_q : (qi + 1) * block_q, :])
                            T.set_atomic_none()
                        with T.Stage(2):
                            T.copy(kt_l1[:, :block_q], dk_b)
                            T.gemm(dq_a, dk_b, dq_c, transpose_B=True, clear_accum=True)
                            T.copy(kt_l1[:, block_q:], dk_b)
                            T.copy(ds_l1[:, block_q:], dq_a)
                            T.gemm(dq_a, dk_b, dq_c, transpose_B=True, clear_accum=False)
                        with T.Stage(1):
                            T.copy(k_l1, qk_b)
                            T.gemm(qk_a, qk_b, qk_c, transpose_B=True, clear_accum=True)
                            T.dual_copy(qk_c, qk_ub)
                        with T.Stage(1):
                            q_start = qi * block_q
                            fast = block_keep(ext_ub, q_start, by_kv)
                            if fast == 0:
                                with T.SimdVF():
                                    full = S.pset(32, "PAT_ALL")
                                    b16 = S.pset(16, "PAT_VL128")
                                    upper_even, upper_odd = S.vld2(b0[0], "DINTLV_B32")
                                    lower_even, lower_odd = S.vld2(b1[0], "DINTLV_B32")
                                    masked = S.vdup(T.float32(-2.0e30), "float32", full)
                                    for r in range(vec_q):
                                        score_even, score_odd = S.vld2(qk_ub[r, 0], "DINTLV_B32")
                                        scaled_even = S.vmuls(score_even, T.float32(scale), full)
                                        scaled_odd = S.vmuls(score_odd, T.float32(scale), full)
                                        row = q_start + _sid * vec_q + r
                                        keep_even = S.pand(
                                            S.vcmps(upper_even, row, full, op="gt"),
                                            S.vcmps(lower_even, row, full, op="le"), full)
                                        scaled_even = S.vsel(scaled_even, masked, keep_even)
                                        keep_odd = S.pand(
                                            S.vcmps(upper_odd, row, full, op="gt"),
                                            S.vcmps(lower_odd, row, full, op="le"), full)
                                        scaled_odd = S.vsel(scaled_odd, masked, keep_odd)
                                        lse_b = S.vld(lse_ub[r, 0], "BRC_B32")
                                        p_even = S.vexp(S.vsub(scaled_even, lse_b, full), full)
                                        p_odd = S.vexp(S.vsub(scaled_odd, lse_b, full), full)
                                        S.vst2(qk_ub[r, 0], p_even, p_odd)
                                        p_even_b = S.vcvt(p_even, "bfloat16", full,
                                                          round="ROUND_R", sat=False, part=0, mode="MODE_ZEROING")
                                        p_odd_b = S.vcvt(p_odd, "bfloat16", full,
                                                         round="ROUND_R", sat=False, part=1, mode="MODE_ZEROING")
                                        p_merged = S.vor(T.reinterpret(p_even_b, "uint16x128"),
                                                         T.reinterpret(p_odd_b, "uint16x128"), b16)
                                        S.vsts(p_ub[r, 0], T.reinterpret(p_merged, "bfloat16x128"),
                                               b16, "NORM_B16")
                            else:
                                with T.SimdVF():
                                    full = S.pset(32, "PAT_ALL")
                                    b16 = S.pset(16, "PAT_VL128")
                                    for r in range(vec_q):
                                        score_even, score_odd = S.vld2(qk_ub[r, 0], "DINTLV_B32")
                                        scaled_even = S.vmuls(score_even, T.float32(scale), full)
                                        scaled_odd = S.vmuls(score_odd, T.float32(scale), full)
                                        lse_b = S.vld(lse_ub[r, 0], "BRC_B32")
                                        p_even = S.vexp(S.vsub(scaled_even, lse_b, full), full)
                                        p_odd = S.vexp(S.vsub(scaled_odd, lse_b, full), full)
                                        S.vst2(qk_ub[r, 0], p_even, p_odd)
                                        p_even_b = S.vcvt(p_even, "bfloat16", full,
                                                          round="ROUND_R", sat=False, part=0, mode="MODE_ZEROING")
                                        p_odd_b = S.vcvt(p_odd, "bfloat16", full,
                                                         round="ROUND_R", sat=False, part=1, mode="MODE_ZEROING")
                                        p_merged = S.vor(T.reinterpret(p_even_b, "uint16x128"),
                                                         T.reinterpret(p_odd_b, "uint16x128"), b16)
                                        S.vsts(p_ub[r, 0], T.reinterpret(p_merged, "bfloat16x128"),
                                               b16, "NORM_B16")
                            T.dual_copy(p_ub, p_l1)
                        with T.Stage(1):
                            T.copy(do_l1, qk_a)
                            T.copy(v_l1, qk_b)
                            T.gemm(qk_a, qk_b, qk_c, transpose_B=True, clear_accum=True)
                            T.dual_copy(qk_c, dp_ub)
                        with T.Stage(1):
                            with T.SimdVF():
                                for i, j in T.Parallel(vec_q, block_k):
                                    dp_ub[i, j] = (dp_ub[i, j] - delta_ub[i]) * qk_ub[i, j] * scale
                            with T.SimtVF(threads=threads):
                                for i, j in T.Parallel(vec_q, block_k):
                                    ds_ub[i, j] = T.cast(dp_ub[i, j], dtype)
                            T.dual_copy(ds_ub, ds_l1)
                        with T.Stage(1):
                            T.copy(p_l1, dk_a, transpose=True)
                            T.copy(do_l1, dk_b, transpose=True)
                            T.gemm(dk_a, dk_b, dv_c, transpose_B=True,
                                   clear_accum=(qi == QRange[bz, mh, by_kv, 0]) if local_head == 0 else False)
                            T.copy(ds_l1, dk_a, transpose=True)
                            T.copy(ds_l1[:, :block_q], dq_a)
                        with T.Stage(0):
                            T.copy(q_l1, qk_a)
                    else:
                        q_start = qi * block_q
                        fast = block_keep(ext_ub, q_start, by_kv)
                        T.copy(Q[bz, by_head, q_start : q_start + block_q, :], q_l1)
                        T.copy(dO[bz, by_head, q_start : q_start + block_q, :], do_l1)
                        # Per-AIV half loads (sids=2): each AIV owns vec_q rows.
                        T.copy(
                            LSE[
                                bz,
                                by_head,
                                q_start + _sid * vec_q : q_start + (_sid + 1) * vec_q,
                                :,
                            ],
                            lse_ub,
                        )
                        T.copy(
                            Delta[
                                bz,
                                by_head,
                                q_start + _sid * vec_q : q_start + (_sid + 1) * vec_q,
                            ],
                            delta_ub,
                        )
                        T.copy(q_l1[:, :half_d] if split_head else q_l1, qk_a)
                        T.copy(k_l1[:, :half_d] if split_head else k_l1, qk_b)
                        T.gemm(
                            qk_a,
                            qk_b,
                            qk_c,
                            transpose_B=True,
                            clear_accum=True,
                        )
                        if split_head:
                            # Second K half accumulates into the same qk_c
                            # (clear_accum=False); qk_a/qk_b are reused
                            # sequentially so L0A/L0B stay at half size.
                            T.copy(q_l1[:, half_d:], qk_a)
                            T.copy(k_l1[:, half_d:], qk_b)
                            T.gemm(
                                qk_a,
                                qk_b,
                                qk_c,
                                transpose_B=True,
                                clear_accum=False,
                            )
                        T.dual_copy(qk_c, qk_ub)
                        if simd_pack:
                            # SIMD pack path (2026-10-20, per official
                            # core_bwd.py pack_p_ds): the select keeps RAW
                            # masked scores (sentinel -2e31, chosen so
                            # vmuls(scale) keeps it below the dead-row
                            # lse=-1e30: -2e31*scale ~ -1.8e30 ->
                            # exp(-0.8e30) underflows to 0), and ONE SimdVF
                            # region does exp + dS + bf16 pack per row via
                            # vld2 even/odd deinterleave -- per pair: slow
                            # path 2 vector regions (was 3), fast path 1
                            # (was 3), and both UB->L1 drains lose their
                            # ND->NZ conversion.
                            if fast == 0:
                                with T.SimtVF(threads=threads):
                                    for i, j in T.Parallel(vec_q, block_k):
                                        keep = kept_score(
                                            i, j, q_start + _sid * vec_q, b0, b1
                                        )
                                        qk_ub[i, j] = T.if_then_else(
                                            keep != 0,
                                            qk_ub[i, j],
                                            T.float32(-2.0e31),
                                        )
                            T.copy(do_l1[:, :half_d] if split_head else do_l1, qk_a)
                            T.copy(v_l1[:, :half_d] if split_head else v_l1, qk_b)
                            T.gemm(
                                qk_a,
                                qk_b,
                                qk_c,
                                transpose_B=True,
                                clear_accum=True,
                            )
                            if split_head:
                                T.copy(do_l1[:, half_d:], qk_a)
                                T.copy(v_l1[:, half_d:], qk_b)
                                T.gemm(
                                    qk_a,
                                    qk_b,
                                    qk_c,
                                    transpose_B=True,
                                    clear_accum=False,
                                )
                            T.dual_copy(qk_c, dp_ub)
                            with T.SimdVF():
                                full = S.pset(32, "PAT_ALL")
                                b16 = S.pset(16, "PAT_VL128")
                                for r in range(vec_q):
                                    score_even, score_odd = S.vld2(
                                        qk_ub[r, 0], "DINTLV_B32"
                                    )
                                    dp_even, dp_odd = S.vld2(
                                        dp_ub[r, 0], "DINTLV_B32"
                                    )
                                    lse_b = S.vld(lse_ub[r, 0], "BRC_B32")
                                    delta_b = S.vld(delta_ub[r], "BRC_B32")
                                    p_even = S.vexpdif(
                                        S.vmuls(score_even, T.float32(scale), full),
                                        lse_b,
                                        full,
                                    )
                                    p_odd = S.vexpdif(
                                        S.vmuls(score_odd, T.float32(scale), full),
                                        lse_b,
                                        full,
                                    )
                                    ds_even = S.vmuls(
                                        S.vmul(
                                            p_even,
                                            S.vsub(dp_even, delta_b, full),
                                            full,
                                        ),
                                        T.float32(scale),
                                        full,
                                    )
                                    ds_odd = S.vmuls(
                                        S.vmul(
                                            p_odd,
                                            S.vsub(dp_odd, delta_b, full),
                                            full,
                                        ),
                                        T.float32(scale),
                                        full,
                                    )
                                    p_even_b = S.vcvt(
                                        p_even, dtype, full, sat=False, part=0
                                    )
                                    p_odd_b = S.vcvt(
                                        p_odd, dtype, full, sat=False, part=1
                                    )
                                    p_merged = S.vor(
                                        T.reinterpret(p_even_b, "uint16x128"),
                                        T.reinterpret(p_odd_b, "uint16x128"),
                                        b16,
                                    )
                                    S.vsts(
                                        p_ub[r, 0],
                                        T.reinterpret(p_merged, "bfloat16x128"),
                                        b16,
                                        "NORM_B16",
                                    )
                                    ds_even_b = S.vcvt(
                                        ds_even, dtype, full, sat=False, part=0
                                    )
                                    ds_odd_b = S.vcvt(
                                        ds_odd, dtype, full, sat=False, part=1
                                    )
                                    ds_merged = S.vor(
                                        T.reinterpret(ds_even_b, "uint16x128"),
                                        T.reinterpret(ds_odd_b, "uint16x128"),
                                        b16,
                                    )
                                    S.vsts(
                                        ds_ub[r, 0],
                                        T.reinterpret(ds_merged, "bfloat16x128"),
                                        b16,
                                        "NORM_B16",
                                    )
                            # UB -> L1 2:1 M-split (each AIV drains its own
                            # half); p_ub/ds_ub keep their v2 versions so the
                            # cross-iteration overlap of the old path survives.
                            T.dual_copy(p_ub, p_l1)
                            T.dual_copy(ds_ub, ds_l1)
                        else:
                            # keep_ub retired at every shape (2026-10-20):
                            # ONE merged SimtVF region -- kept_score inline +
                            # -2e30 sentinel (dead rows have lse == -1e30 so
                            # exp(-2e30 + 1e30) underflows to 0; live-row
                            # masked lanes sit at -2e30 and underflow the same
                            # way, so no keep re-application is needed) + exp +
                            # cast. Measured at block_k=64 (D=192 fused@bn64):
                            # merged 38.6 vs 37.4 old keep_ub baseline, and any
                            # split loses badly (2-region all-SimtVF 42.861,
                            # 3-region SimdVF-exp 47.7).
                            if dtype == "bfloat16" and block_k == 128:
                                # Each register holds even or odd columns of a 128-column row.
                                # Preserve FP32 P for dS and continuous BF16 ND for early P -> L1.
                                if fast == 0:
                                    with T.SimdVF():
                                        full = S.pset(32, "PAT_ALL")
                                        b16 = S.pset(16, "PAT_VL128")
                                        upper_even, upper_odd = S.vld2(b0[0], "DINTLV_B32")
                                        lower_even, lower_odd = S.vld2(b1[0], "DINTLV_B32")
                                        masked = S.vdup(T.float32(-2.0e30), "float32", full)
                                        for r in range(vec_q):
                                            score_even, score_odd = S.vld2(qk_ub[r, 0], "DINTLV_B32")
                                            scaled_even = S.vmuls(score_even, T.float32(scale), full)
                                            scaled_odd = S.vmuls(score_odd, T.float32(scale), full)
                                            row = q_start + _sid * vec_q + r
                                            keep_even = S.pand(
                                                S.vcmps(upper_even, row, full, op="gt"),
                                                S.vcmps(lower_even, row, full, op="le"), full)
                                            scaled_even = S.vsel(scaled_even, masked, keep_even)
                                            keep_odd = S.pand(
                                                S.vcmps(upper_odd, row, full, op="gt"),
                                                S.vcmps(lower_odd, row, full, op="le"), full)
                                            scaled_odd = S.vsel(scaled_odd, masked, keep_odd)
                                            lse_b = S.vld(lse_ub[r, 0], "BRC_B32")
                                            p_even = S.vexp(S.vsub(scaled_even, lse_b, full), full)
                                            p_odd = S.vexp(S.vsub(scaled_odd, lse_b, full), full)
                                            S.vst2(qk_ub[r, 0], p_even, p_odd)
                                            p_even_b = S.vcvt(p_even, "bfloat16", full,
                                                              round="ROUND_R", sat=False, part=0, mode="MODE_ZEROING")
                                            p_odd_b = S.vcvt(p_odd, "bfloat16", full,
                                                             round="ROUND_R", sat=False, part=1, mode="MODE_ZEROING")
                                            p_merged = S.vor(T.reinterpret(p_even_b, "uint16x128"),
                                                             T.reinterpret(p_odd_b, "uint16x128"), b16)
                                            S.vsts(p_ub[r, 0], T.reinterpret(p_merged, "bfloat16x128"),
                                                   b16, "NORM_B16")
                                else:
                                    with T.SimdVF():
                                        full = S.pset(32, "PAT_ALL")
                                        b16 = S.pset(16, "PAT_VL128")
                                        for r in range(vec_q):
                                            score_even, score_odd = S.vld2(qk_ub[r, 0], "DINTLV_B32")
                                            scaled_even = S.vmuls(score_even, T.float32(scale), full)
                                            scaled_odd = S.vmuls(score_odd, T.float32(scale), full)
                                            lse_b = S.vld(lse_ub[r, 0], "BRC_B32")
                                            p_even = S.vexp(S.vsub(scaled_even, lse_b, full), full)
                                            p_odd = S.vexp(S.vsub(scaled_odd, lse_b, full), full)
                                            S.vst2(qk_ub[r, 0], p_even, p_odd)
                                            p_even_b = S.vcvt(p_even, "bfloat16", full,
                                                              round="ROUND_R", sat=False, part=0, mode="MODE_ZEROING")
                                            p_odd_b = S.vcvt(p_odd, "bfloat16", full,
                                                             round="ROUND_R", sat=False, part=1, mode="MODE_ZEROING")
                                            p_merged = S.vor(T.reinterpret(p_even_b, "uint16x128"),
                                                             T.reinterpret(p_odd_b, "uint16x128"), b16)
                                            S.vsts(p_ub[r, 0], T.reinterpret(p_merged, "bfloat16x128"),
                                                   b16, "NORM_B16")
                            else:
                                if fast == 0:
                                    with T.SimtVF(threads=threads):
                                        for i, j in T.Parallel(vec_q, block_k):
                                            keep = kept_score(
                                                i, j, q_start + _sid * vec_q, b0, b1
                                            )
                                            qk_ub[i, j] = T.if_then_else(
                                                keep != 0,
                                                qk_ub[i, j] * scale,
                                                T.float32(-2.0e30),
                                            )
                                            qk_ub[i, j] = T.exp(
                                                qk_ub[i, j] - lse_ub[i, 0]
                                            )
                                            p_ub[i, j] = T.cast(qk_ub[i, j], dtype)
                                else:
                                    with T.SimtVF(threads=threads):
                                        for i, j in T.Parallel(vec_q, block_k):
                                            qk_ub[i, j] = T.exp(
                                                qk_ub[i, j] * scale - lse_ub[i, 0]
                                            )
                                            p_ub[i, j] = T.cast(qk_ub[i, j], dtype)
                            # UB -> L1 2:1 M-split (each AIV drains its own half).
                            T.dual_copy(p_ub, p_l1)
                            T.copy(do_l1[:, :half_d] if split_head else do_l1, qk_a)
                            T.copy(v_l1[:, :half_d] if split_head else v_l1, qk_b)
                            T.gemm(
                                qk_a,
                                qk_b,
                                qk_c,
                                transpose_B=True,
                                clear_accum=True,
                            )
                            if split_head:
                                # dP gemm K-split: same K=head_dim halves as the
                                # QK gemm above, accumulating into the same qk_c.
                                T.copy(do_l1[:, half_d:], qk_a)
                                T.copy(v_l1[:, half_d:], qk_b)
                                T.gemm(
                                    qk_a,
                                    qk_b,
                                    qk_c,
                                    transpose_B=True,
                                    clear_accum=False,
                                )
                            T.dual_copy(qk_c, dp_ub)
                            with T.SimdVF():
                                for i, j in T.Parallel(vec_q, block_k):
                                    dp_ub[i, j] = (
                                        dp_ub[i, j] - delta_ub[i]
                                    ) * qk_ub[i, j] * scale
                            with T.SimtVF(threads=threads):
                                for i, j in T.Parallel(vec_q, block_k):
                                    ds_ub[i, j] = T.cast(dp_ub[i, j], dtype)
                            # UB -> L1 2:1 M-split (each AIV drains its own half).
                            T.dual_copy(ds_ub, ds_l1)
                        clear_row = qi == QRange[bz, mh, by_kv, 0] if local_head == 0 else False
                        T.copy(p_l1, dk_a, transpose=True)
                        T.copy(do_l1, dk_b, transpose=True)
                        T.gemm(
                            dk_a,
                            dk_b,
                            dv_c,
                            transpose_B=True,
                            clear_accum=clear_row,
                        )
                        T.copy(ds_l1, dk_a, transpose=True)
                        T.copy(q_l1, dk_b, transpose=True)
                        T.gemm(
                            dk_a,
                            dk_b,
                            dk_c,
                            transpose_B=True,
                            clear_accum=clear_row,
                        )
                        # dQ contribution of this (q tile, k tile) pair, accumulated into
                        # the pre-zeroed fp32 dQ by the hardware store-mode
                        # atomic (armed around the copy so nothing else in the
                        # loop stores to GM). The B operand is K^T split into
                        # block_q-wide K-halves that reuse dk_b -- the same
                        # (head_dim, block_q) L0B tile whose Q image the dk
                        # gemm right above has already drained. A dedicated
                        # (head_dim, block_k) tile would need 32KB more L0B
                        # than exists at block_k=128, and reusing qk_b instead
                        # crashed the kernel (507015) at runtime.
                        if block_k == block_q:
                            T.copy(ds_l1, dq_a)
                            T.copy(kt_l1, dk_b)
                            T.gemm(
                                dq_a,
                                dk_b,
                                dq_c,
                                transpose_B=True,
                                clear_accum=True,
                            )
                        else:
                            T.copy(kt_l1[:, :block_q], dk_b)
                            T.copy(ds_l1[:, :block_q], dq_a)
                            T.gemm(
                                dq_a,
                                dk_b,
                                dq_c,
                                transpose_B=True,
                                clear_accum=True,
                            )
                            T.copy(kt_l1[:, block_q:], dk_b)
                            T.copy(ds_l1[:, block_q:], dq_a)
                            T.gemm(
                                dq_a,
                                dk_b,
                                dq_c,
                                transpose_B=True,
                                clear_accum=False,
                            )
                        T.set_atomic("add", "float32")
                        T.copy(
                            dq_c,
                            dQ[bz, by_head, q_start : q_start + block_q, :],
                        )
                        T.set_atomic_none()
                        # NOTE (2026-10-20, D=192): the L0B K-split above makes
                        # this kernel COMPILE at block_k*head_dim > 16384, but
                        # it still TRAPS at runtime (deterministic 507015
                        # aivec timeout/trap). Root cause is L0C, not L0B: the
                        # Z3/auto-schedule cap is 256KB (auto_schedule.cc
                        # GetL0CMemoryLimit) and this kernel's accumulators at
                        # D=192 are qk_c 2x32KB + dk_c 96KB + dv_c 96KB + dq_c
                        # 48KB = 304KB. Probes: (a) skipping this whole dQ
                        # section lets the kernel run CLEANLY at exactly
                        # 256KB; (b) num_stages=1 on the qi loop does not help.
                        # dk_c/dv_c are cross-head accumulators (irreducible);
                        # dq_c would need an N-split (still 280KB alone) plus
                        # qk_c version 2->1 (248KB, costs the QK/softmax
                        # overlap) to fit. D=192 therefore routes to the
                        # split-kernel path (dq + dkdv kernels, see their L0B
                        # split NOTEs); do not launch THIS kernel at
                        # block_k*head_dim > 16384.
            # Empty span: skip the store (L0C was never cleared).
            if QRange[bz, mh, by_kv, 1] >= 0:
                T.set_atomic("add", "float32")
                T.copy(dv_c, dV[bz, kv_head, k_start : k_start + block_k, :])
                T.copy(dk_c, dK[bz, kv_head, k_start : k_start + block_k, :])
                T.set_atomic_none()

    return flashmask_bwd_headsplit
