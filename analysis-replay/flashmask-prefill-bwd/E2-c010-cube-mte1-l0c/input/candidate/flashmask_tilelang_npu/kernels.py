"""FlashMask kernels for the TileLang 0.1.15 Ascend backend.

Structure aligned with ``flashmask_tilelang_910b``: one file, one launch
per output. The forward and both backward kernels walk the SAME inclusive
live span per tile (``KRange``/``QRange`` ``[lo, hi]``, empty spans
``(n, -1)``); per tile the whole-block keep test (``block_keep``) is
evaluated in-kernel from the per-K-block bound extrema (``Extrema``):
kept tiles skip the mask chain (their scaled scores are already the
masked scores), partial tiles run the conjunctive D=2 interval chain.
The host never splits spans or derives coverage.
"""

import os
from typing import Any

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout

_NEG = -1.0e30

# bisheng --cce-aicore-only does not search the host libstdc++ by default.
_CXX_FLAGS: list[str] = []
_cxx_root = "/usr/include/c++"
if os.path.isdir(_cxx_root):
    _versions = sorted(name for name in os.listdir(_cxx_root) if name[:1].isdigit())
    if _versions:
        _base = os.path.join(_cxx_root, _versions[-1])
        _CXX_FLAGS.append("-I" + _base)
        _triples = []
        for _name in sorted(os.listdir(_base)):
            if os.path.isfile(os.path.join(_base, _name, "bits", "c++config.h")):
                _triples.append(_name)
        _triples.sort(key=lambda name: ("linux" not in name, name))
        if _triples:
            _CXX_FLAGS.append("-I" + os.path.join(_base, _triples[0]))


def _simdvf_reduce(src, dst, rtype: str, dim: int, clear: bool = True) -> None:
    """Emit a T.reduce intrin inside a SimdVF region, bypassing the
    language-level shape check.

    ``tilelang.ascend.language.reduce_op.reduce`` only accepts a dst of
    ``src.shape[:dim] + src.shape[dim+1:]`` (e.g. (64,) for a (64, N) row
    reduce), but ``AscendSimdVFLowerParallel`` stores each row's result as a
    full 64-lane vector at element offset ``rep * 64`` (see the ``dst_off``
    emission), so the dst buffer must actually hold ``outer * 64`` elements
    -- with a (64,) dst every store lands out of bounds (probe_simdreduce.py).
    The intrin emission is byte-for-byte what the wrapper does after its
    check; only the mismatched validation is skipped.
    """
    from tilelang.language.common import evaluate
    from tilelang.language.reduce_op import _REDUCE_OP_KEY
    from tilelang.utils.language import to_tile_region
    from tvm import tirx

    return evaluate(
        tirx.call_intrin(
            "handle",
            tirx.op.Op.get(_REDUCE_OP_KEY),
            to_tile_region(src, access_type="r"),
            to_tile_region(dst, access_type="w"),
            rtype,
            dim,
            clear,
        )
    )


# --- Python-level patch: hardware exp() inside SimdVF regions ---
#
# The SimdVF parallel lowerer whitelists legacy "tir.exp"/"tir.log"/
# "tir.sqrt"/"tir.fabs" calls and maps them to native VF instructions
# (simd_vexp/simd_vln/simd_vsqrt/simd_vabs,
# ascend_simdvf_lower_parallel.cc:274-286) -- but this tirx fork
# registers every intrinsic as "tirx.*", so "tir.exp" never existed in
# the op registry and T.exp inside a SimdVF region was rejected as
# unsupported (forcing scalar SimtVF exp: 256 threads x ~32 scalar exp
# per lane group per tile). The FFI exposes ir.RegisterOp /
# ir.RegisterOpAttr, so the missing op is registered from Python; the
# tracer additionally requires the "TCallEffectKind" attr (probe
# verified: max err vs torch.exp == 0.0). simdvf_exp() emits the raw
# tvm.tirx.expr.Call("tir.exp", ...) that the lowerer lowers to vexp.
# No tilelang source change.
import tvm as _tvm


def _register_simdvf_exp() -> Any:
    from tvm.tirx.expr import CallEffectKind

    api = _tvm.ir._ffi_api
    try:
        api.RegisterOp("tir.exp", "vector exp (SimdVF lowering)")
    except Exception:
        pass  # already registered on module reload
    api.RegisterOpAttr("tir.exp", "TCallEffectKind", CallEffectKind.Pure, 10)
    return _tvm.ir.Op.get("tir.exp")


_SIMDVF_EXP_OP = _register_simdvf_exp()


def simdvf_exp(x: Any) -> Any:
    """exp() for use inside T.SimdVF() regions: lowered to the native
    simd_vexp instruction via the Python-registered "tir.exp" op (see
    above). Plain T.exp stays required inside T.SimtVF regions."""
    return _tvm.tirx.expr.Call(x.dtype, _SIMDVF_EXP_OP, [x])


def _make_block_keep(mask_dim, causal, seq_q, seq_k, block_m, block_n):
    """Build the in-kernel whole-block-keep test (replaces the host flags).

    Returns ``block_keep(ext, m0, j1) -> 0/1 scalar``: 1 means every (q, k)
    pair of the q tile starting at ``m0`` and k block ``j1`` passes the mask,
    so the scaled scores are already the masked scores and the per-element
    keep chain can be skipped.  ``ext`` is the ``[2, mask_dim]`` float32
    extrema tile of the k block (row 0 = per-column max, row 1 = min).

    Specialized to the production CONJUNCTIVE layout: D=2 noncausal,
    ``keep = (q < b0) & (q >= b1)`` -- a conjunction decomposes into
    per-limb block-extrema tests.  The interface asserts this layout
    (union layouts -- D=2 causal, D=4 -- and D=1 are rejected host-side:
    the whole-block keep of a disjunction is not block-extrema testable).
    ``mask_dim``/``causal`` stay in the signature for call-site
    compatibility only.
    The bounds are exact f32 integers for real values (< 2^24) and the
    1<<30 padding sentinel (a power of two); dead keys (b0 = 0) drag the
    min row to 0 and veto the block, exactly like the host derivation.

    FM_FORCE_FAST=1/0 (perf probe only) folds the test to a Python constant
    at trace time, which removes the runtime branch / mask chain from the
    traced IR entirely -- used to A/B the cost of the extrema read + branch.
    """
    force = os.environ.get("FM_FORCE_FAST", "")
    if force in ("0", "1"):
        value = int(force)
        return lambda ext, m0, j1: value

    def block_keep(ext, m0, j1):
        q_min = T.cast(m0, "float32")
        q_max = T.cast(T.min(m0 + block_m, seq_q) - 1, "float32")
        tail_ok = T.if_then_else(
            (j1 + 1) * block_n <= seq_k, T.float32(1), T.float32(0)
        )
        # U limb: min(b0) - 1 >= q_max (dead keys veto via min(b0) = 0).
        umin_ok = T.if_then_else(
            ext[1, 0] - 1.0 >= q_max, T.float32(1), T.float32(0)
        )
        # L limb: max(b1) <= q_min.
        lmax_ok = T.if_then_else(ext[0, 1] <= q_min, T.float32(1), T.float32(0))
        return umin_ok * lmax_ok * tail_ok

    return block_keep


def _tile_dtype(dtype: str) -> str:
    """Map a torch dtype name to a TileLang scalar dtype string."""
    if dtype in ("float16", "bfloat16", "float32"):
        return dtype
    raise ValueError(f"Unsupported kernel dtype: {dtype}")


def _threads(block_m: int, block_n: int) -> int:
    extent = block_m * block_n
    if extent >= 256:
        return 256
    if extent >= 128:
        return 128
    return 64


def kept_score(i, j, q_start, b0, b1):
    """Per-lane keep flag of the non-causal D=2 interval layout:
    ``keep = (q < b0) & (q >= b1)``.  This stays SimtVF form: the
    SimdVF parallel lowerer only accepts store-only bodies built from
    +/-/*// and loads, so comparisons cannot be expressed there.  The
    flag feeds a branchless SimdVF score-mask store downstream."""
    q_i = q_start + i
    keep = T.if_then_else(q_i < b0[j], T.float32(1), T.float32(0))
    keep = T.if_then_else(q_i < b1[j], T.float32(0), keep)
    return keep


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
            split_head = head_dim * block_n > 16384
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
                with T.SimdVF():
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
                with T.SimdVF():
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


@tilelang.jit(target="ascend", compile_flags=_CXX_FLAGS)
def flashmask_dq_kernel(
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
) -> Any:
    """Compile the dQ kernel (single launch, 910b style).

    One task per (batch, query head, query tile). The task owns its query
    tile exclusively, walks its inclusive live K span
    (``KRange[b, h, qi] = [lo, hi]``, empty ``(n, -1)``), and per K block
    the in-kernel whole-block keep test decides the fast path (P from the
    scaled scores directly) or the interval mask chain. dQ accumulates in
    L0C across the span (cleared on the first span block) and is stored
    once into the pre-zeroed fp32 ``dQ``.
    """
    if seq_q % block_q:
        raise ValueError("seq_q must be divisible by block_q")
    if seq_k % block_k:
        raise ValueError("seq_k must be divisible by block_k")
    if causal or mask_dim != 2:
        raise ValueError("dQ kernel supports only the non-causal D=2 layout")

    dtype = _tile_dtype(dtype_name)
    groups = heads_q // heads_kv
    scale = float(softmax_scale)
    num_q_blocks = seq_q // block_q
    # One task per query tile of one query head: the tile is owned
    # exclusively, so dQ needs no per-K-tile atomic.
    block_num = heads_q * num_q_blocks * batch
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
    def flashmask_dq(
        Q: T.Tensor(q_shape, dtype),
        K: T.Tensor(kv_shape, dtype),
        V: T.Tensor(kv_shape, dtype),
        dO: T.Tensor(q_shape, dtype),
        LSE: T.Tensor(lse_shape, "float32"),
        Delta: T.Tensor(delta_shape, "float32"),
        Bounds: T.Tensor(bounds_shape, "int32"),
        KRange: T.Tensor([batch, mask_heads, num_q_blocks, 2], "int32"),
        Extrema: T.Tensor(ext_shape, "float32"),
        dQ: T.Tensor(q_shape, "float32"),
    ):
        with T.MixedKernel(block_num, sids=2) as (cid, _sid):
            bx = cid % num_q_blocks
            by = cid // num_q_blocks % heads_q
            bz = cid // num_q_blocks // heads_q % batch
            kv_head = by // groups
            mh = 0 if mask_heads == 1 else kv_head
            q_start = bx * block_q
            # sids=2 (2026-10-20): same per-AIV half-row scheme as the fwd
            # kernel (see its NOTE) -- vector zones split block_q rows per
            # AIV (vec_q), cube-side L1/L0/gemm/L0C->GM statements execute
            # once per cid. UB images are per-AIV half buffers.

            q_l1 = T.alloc_l1((block_q, head_dim), dtype)
            do_l1 = T.alloc_l1((block_q, head_dim), dtype)
            k_l1 = T.alloc_l1((block_k, head_dim), dtype)
            v_l1 = T.alloc_l1((block_k, head_dim), dtype)
            kt_l1 = T.alloc_l1((head_dim, block_k), dtype)
            ds_l1 = T.alloc_l1((block_q, block_k), dtype)
            # L0B K-split (2026-10-20): same bn*D>16384 rule as the fwd
            # kernel (see its NOTE there). qk_b serves the QK and dP gemms
            # (K=head_dim) -> one (block_k, half_d) tile; dq_b serves the
            # dS@K^T gemm (K=block_k) -> one (head_dim, half_k) tile.
            # D=192 block_k=128: L0B 96KB -> 48KB. L0C here is fine
            # (qk_c 2x32KB + dq_c 48KB = 112KB <= 256KB).
            split_head = block_k * head_dim > 16384
            half_d = head_dim // 2
            half_k = block_k // 2
            qk_a = T.alloc_l0a((block_q, half_d if split_head else head_dim), dtype)
            qk_b = T.alloc_l0b((block_k, half_d if split_head else head_dim), dtype)
            dq_a = T.alloc_l0a((block_q, half_k if split_head else block_k), dtype)
            dq_b = T.alloc_l0b((head_dim, half_k if split_head else block_k), dtype)
            qk_c = T.alloc_l0c((block_q, block_k), "float32")
            dq_c = T.alloc_l0c((block_q, head_dim), "float32")
            # Per-AIV half images (sids=2): vec_q = block_q // 2 rows each.
            vec_q = block_q // 2
            qk_ub = T.alloc_shared((vec_q, block_k), "float32")
            dp_ub = T.alloc_shared((vec_q, block_k), "float32")
            ds_ub = T.alloc_shared((vec_q, block_k), dtype)
            lse_ub = T.alloc_shared((vec_q, 1), "float32")
            delta_ub = T.alloc_shared((vec_q,), "float32")
            # Per-K-block extrema tile (row 0 = per-column max, row 1 =
            # min); the whole-block keep test reads it as scalars (910b).
            ext_ub = T.alloc_shared((2, mask_dim), "float32")
            b0 = T.alloc_shared((block_k,), "int32")
            b1 = T.alloc_shared((block_k,), "int32")
            # Float image of the keep mask: the SimtVF keep region writes
            # it, the SimdVF sentinel store and the SimtVF exp region read
            # it. Comparisons cannot be expressed in a SimdVF parallel
            # body, and exp() must stay SimtVF (the parallel lowerer
            # accepts no call ops).
            keep_ub = T.alloc_shared((vec_q, block_k), "float32")
            # dQ accumulates across the whole K span, so one version: a
            # second buffer would drop the running sum.
            versions = {
                q_l1: 1,
                do_l1: 1,
                k_l1: 3,
                v_l1: 3,
                kt_l1: 3,
                ds_l1: 2,
                qk_c: 2,
                dq_c: 1,
                # Version 1: the SimdVF regions below need plain indices
                # at lower time; a serial loop has no cross-iteration
                # multibuffering to preserve here.
                qk_ub: 1,
                dp_ub: 1,
                ds_ub: 2,
                lse_ub: 1,
                delta_ub: 1,
                keep_ub: 1,
                b0: 2,
                b1: 2,
                ext_ub: 3,
            }
            T.annotate_buffer_versions(versions)

            T.copy(Q[bz, by, q_start : q_start + block_q, :], q_l1)
            T.copy(dO[bz, by, q_start : q_start + block_q, :], do_l1)
            # Per-AIV half loads (sids=2): each AIV owns vec_q rows.
            T.copy(
                LSE[bz, by, q_start + _sid * vec_q : q_start + (_sid + 1) * vec_q, :],
                lse_ub,
            )
            T.copy(
                Delta[bz, by, q_start + _sid * vec_q : q_start + (_sid + 1) * vec_q],
                delta_ub,
            )
            for kb in T.serial(
                KRange[bz, mh, bx, 0],
                KRange[bz, mh, bx, 1] + 1,
            ):
                k_start = kb * block_k
                T.copy(Extrema[bz, mh, kb, :, :], ext_ub)
                fast = block_keep(ext_ub, q_start, kb)
                T.copy(Bounds[bz, mh, 0, k_start : k_start + block_k], b0)
                T.copy(Bounds[bz, mh, 1, k_start : k_start + block_k], b1)
                T.copy(K[bz, kv_head, k_start : k_start + block_k, :], k_l1)
                T.copy(V[bz, kv_head, k_start : k_start + block_k, :], v_l1)
                T.copy(
                    K[bz, kv_head, k_start : k_start + block_k, :],
                    kt_l1,
                    transpose=True,
                )
                T.copy(q_l1[:, :half_d] if split_head else q_l1, qk_a)
                T.copy(k_l1[:, :half_d] if split_head else k_l1, qk_b)
                T.gemm(qk_a, qk_b, qk_c, transpose_B=True, clear_accum=True)
                if split_head:
                    # Second K half accumulates into the same qk_c.
                    T.copy(q_l1[:, half_d:], qk_a)
                    T.copy(k_l1[:, half_d:], qk_b)
                    T.gemm(qk_a, qk_b, qk_c, transpose_B=True, clear_accum=False)
                T.dual_copy(qk_c, qk_ub)
                if fast == 0:
                    # Keep flags stay in SimtVF (comparisons cannot be
                    # expressed in a SimdVF parallel body).
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(vec_q, block_k):
                            keep_ub[i, j] = kept_score(
                                i, j, q_start + _sid * vec_q, b0, b1
                            )
                    # Branchless sentinel as a pure single-store SimdVF
                    # body: masked lanes get the additive -1e30 so the
                    # later exp() cannot overflow on stale raw scores.
                    with T.SimdVF():
                        for i, j in T.Parallel(vec_q, block_k):
                            qk_ub[i, j] = qk_ub[i, j] * scale * keep_ub[
                                i, j
                            ] + (keep_ub[i, j] - T.float32(1)) * T.float32(
                                1.0e30
                            )
                    # exp lowers to the native simd_vexp via the Python-registered
                    # "tir.exp" op (see _register_simdvf_exp). MEASURED
                    # (2026-10-20, split-path A/B): simdvf_exp 41.331 vs
                    # T.exp 43.338 on fwd+bwd (fwd stable 10.63-10.64 in
                    # both runs) -- -4.6%, the fwd playbook transfers to
                    # this kernel because its exp region has no bf16 cast
                    # mixed in (region count neutral). The old "exp() must
                    # stay SimtVF" comment predated the op registration.
                    # The keep re-application stays in the same region
                    # (fp32 BufferLoad; fully-masked rows have
                    # lse == -1e30 so exp(0) = 1 must be zeroed).
                    with T.SimdVF():
                        for i, j in T.Parallel(vec_q, block_k):
                            qk_ub[i, j] = simdvf_exp(
                                qk_ub[i, j] - lse_ub[i, 0]
                            ) * keep_ub[i, j]
                else:
                    with T.SimdVF():
                        for i, j in T.Parallel(vec_q, block_k):
                            qk_ub[i, j] = simdvf_exp(
                                qk_ub[i, j] * scale - lse_ub[i, 0]
                            )
                T.copy(do_l1[:, :half_d] if split_head else do_l1, qk_a)
                T.copy(v_l1[:, :half_d] if split_head else v_l1, qk_b)
                T.gemm(qk_a, qk_b, qk_c, transpose_B=True, clear_accum=True)
                if split_head:
                    # dP gemm K-split, same halves as the QK gemm above.
                    T.copy(do_l1[:, half_d:], qk_a)
                    T.copy(v_l1[:, half_d:], qk_b)
                    T.gemm(qk_a, qk_b, qk_c, transpose_B=True, clear_accum=False)
                T.dual_copy(qk_c, dp_ub)
                with T.SimdVF():
                    # In-place grad product as a pure single-store SimdVF
                    # body (delta broadcasts per row).
                    for i, j in T.Parallel(vec_q, block_k):
                        dp_ub[i, j] = (
                            dp_ub[i, j] - delta_ub[i]
                        ) * qk_ub[i, j] * scale
                with T.SimtVF(threads=threads):
                    for i, j in T.Parallel(vec_q, block_k):
                        ds_ub[i, j] = T.cast(dp_ub[i, j], dtype)
                # UB -> L1 2:1 M-split (each AIV drains its own row half).
                T.dual_copy(ds_ub, ds_l1)
                clear_row = kb == KRange[bz, mh, bx, 0]
                if split_head:
                    # dQ gemm K-split (K=block_k): first half clears on
                    # the span's first block, the second half accumulates
                    # into the same dq_c (clear_accum=False).
                    T.copy(ds_l1[:, :half_k], dq_a)
                    T.copy(kt_l1[:, :half_k], dq_b)
                    T.gemm(
                        dq_a,
                        dq_b,
                        dq_c,
                        transpose_B=True,
                        clear_accum=clear_row,
                    )
                    T.copy(ds_l1[:, half_k:], dq_a)
                    T.copy(kt_l1[:, half_k:], dq_b)
                    T.gemm(
                        dq_a,
                        dq_b,
                        dq_c,
                        transpose_B=True,
                        clear_accum=False,
                    )
                else:
                    T.copy(ds_l1, dq_a)
                    T.copy(kt_l1, dq_b)
                    T.gemm(
                        dq_a,
                        dq_b,
                        dq_c,
                        transpose_B=True,
                        clear_accum=clear_row,
                    )
            # Empty span: skip the store (L0C was never cleared).
            if KRange[bz, mh, bx, 1] >= 0:
                T.copy(dq_c, dQ[bz, by, q_start : q_start + block_q, :])

    return flashmask_dq


@tilelang.jit(target="ascend", compile_flags=_CXX_FLAGS)
def flashmask_dkdv_kernel(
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
) -> Any:
    """Compile the KV-outer dK/dV kernel (single launch, 910b style).

    One task per (batch, KV head, KV tile); K/V and the block's bounds
    and extrema are read once. The task walks its inclusive live Q-tile
    span (``QRange[b, h, kb] = [lo, hi]``, empty ``(n, -1)``) for every
    query head of the KV head; per q tile the in-kernel whole-block keep
    test decides the fast path or the interval mask chain. dK/dV
    accumulate in L0C across the span (cleared on the first span block of
    each head) and are stored once into the pre-zeroed fp32 ``dK``/``dV``.
    """
    if seq_q % block_q:
        raise ValueError("seq_q must be divisible by block_q")
    if seq_k % block_k:
        raise ValueError("seq_k must be divisible by block_k")
    if causal or mask_dim != 2:
        raise ValueError("dK/dV kernel supports only the non-causal D=2 layout")

    dtype = _tile_dtype(dtype_name)
    groups = heads_q // heads_kv
    scale = float(softmax_scale)
    num_kv_blocks = seq_k // block_k
    # One block owns every query head of a KV head, so K and V are read once.
    block_num = heads_kv * max(num_kv_blocks, 1) * batch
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
    def flashmask_dkdv(
        Q: T.Tensor(q_shape, dtype),
        K: T.Tensor(kv_shape, dtype),
        V: T.Tensor(kv_shape, dtype),
        dO: T.Tensor(q_shape, dtype),
        LSE: T.Tensor(lse_shape, "float32"),
        Delta: T.Tensor(delta_shape, "float32"),
        Bounds: T.Tensor(bounds_shape, "int32"),
        QRange: T.Tensor([batch, mask_heads, seq_k // block_k, 2], "int32"),
        Extrema: T.Tensor(ext_shape, "float32"),
        dK: T.Tensor(kv_shape, "float32"),
        dV: T.Tensor(kv_shape, "float32"),
    ):
        with T.MixedKernel(block_num, sids=2) as (cid, _sid):
            kv_head = cid % heads_kv
            by_kv = (cid // heads_kv) % max(num_kv_blocks, 1)
            bz = cid // (heads_kv * max(num_kv_blocks, 1))
            mh = 0 if mask_heads == 1 else kv_head
            k_start = by_kv * block_k
            # sids=2 (2026-10-20): same per-AIV half-row scheme as the fwd
            # kernel (see its NOTE) -- vector zones split block_q rows per
            # AIV (vec_q), cube-side L1/L0/gemm/L0C->GM statements execute
            # once per cid. UB images are per-AIV half buffers.

            k_l1 = T.alloc_l1((block_k, head_dim), dtype)
            v_l1 = T.alloc_l1((block_k, head_dim), dtype)
            q_l1 = T.alloc_l1((block_q, head_dim), dtype)
            do_l1 = T.alloc_l1((block_q, head_dim), dtype)
            p_l1 = T.alloc_l1((block_q, block_k), dtype)
            ds_l1 = T.alloc_l1((block_q, block_k), dtype)
            # L0B K-split (2026-10-20): same bn*D>16384 rule as the fwd
            # kernel (see its NOTE there). qk_b serves the QK and dP gemms
            # (K=head_dim) -> one (block_k, half_d) tile. dk_b
            # (head_dim, block_q) is 24KB at block_q=64 and stays whole.
            # D=192 block_k=128: L0B 72KB -> 48KB. L0C here runs at
            # exactly 256KB (qk_c 2x32 + dk_c 96 + dv_c 96) -- proven to
            # fit by the fused-bwd dq-skip probe (2026-10-20); no dq_c
            # here, unlike the fused kernel whose 304KB traps (507015).
            split_head = block_k * head_dim > 16384
            half_d = head_dim // 2
            qk_a = T.alloc_l0a((block_q, half_d if split_head else head_dim), dtype)
            qk_b = T.alloc_l0b((block_k, half_d if split_head else head_dim), dtype)
            dk_a = T.alloc_l0a((block_k, block_q), dtype)
            dk_b = T.alloc_l0b((head_dim, block_q), dtype)
            qk_c = T.alloc_l0c((block_q, block_k), "float32")
            # dK and dV stay in L0C across every query head and query tile.
            # One version: a second buffer would drop the running sum.
            dk_c = T.alloc_l0c((block_k, head_dim), "float32")
            dv_c = T.alloc_l0c((block_k, head_dim), "float32")
            # Per-AIV half images (sids=2): vec_q = block_q // 2 rows each.
            vec_q = block_q // 2
            qk_ub = T.alloc_shared((vec_q, block_k), "float32")
            dp_ub = T.alloc_shared((vec_q, block_k), "float32")
            p_ub = T.alloc_shared((vec_q, block_k), dtype)
            ds_ub = T.alloc_shared((vec_q, block_k), dtype)
            lse_ub = T.alloc_shared((vec_q, 1), "float32")
            delta_ub = T.alloc_shared((vec_q,), "float32")
            # Per-K-block extrema tile (row 0 = per-column max, row 1 =
            # min); the whole-block keep test reads it as scalars (910b).
            ext_ub = T.alloc_shared((2, mask_dim), "float32")
            b0 = T.alloc_shared((block_k,), "int32")
            b1 = T.alloc_shared((block_k,), "int32")
            # Float image of the keep mask: the SimtVF keep region writes
            # it, the SimdVF sentinel store and the SimtVF exp region read
            # it. Comparisons cannot be expressed in a SimdVF parallel
            # body, and exp() must stay SimtVF (the parallel lowerer
            # accepts no call ops).
            keep_ub = T.alloc_shared((vec_q, block_k), "float32")
            versions = {
                q_l1: 4,
                do_l1: 4,
                p_l1: 4,
                ds_l1: 4,
                k_l1: 2,
                v_l1: 2,
                # PROBE (2026-10-20, D=192): qk_c version 2->1 on the
                # L0B-split path. At bn=128/D=192 this kernel's L0C is
                # exactly at the 256KB cap (qk_c 2x32 + dk_c 96 + dv_c
                # 96), which measured fwd+bwd 57.96ms vs bn=64's 41.29ms
                # -- the boundary starves the pipeline. Dropping one qk_c
                # image frees 32KB (224KB left) at the cost of the
                # next-qi QK overlap; bn<=64 keeps version 2 unchanged.
                qk_c: 1 if split_head else 2,
                dk_c: 1,
                dv_c: 1,
                # Version 1: the SimdVF region stores need an analyzable
                # version index at lower time; the enclosing head loop
                # multiplies in the dynamic qi extent, which the stride
                # analysis rejects. A 2-D dynamic-extent loop here cannot
                # multibuffer these UB tiles anyway.
                qk_ub: 1,
                dp_ub: 1,
                p_ub: 2,
                ds_ub: 2,
                lse_ub: 2,
                delta_ub: 2,
                b0: 1,
                b1: 1,
                keep_ub: 1,
                ext_ub: 1,
            }
            T.annotate_buffer_versions(versions)

            T.copy(K[bz, kv_head, k_start : k_start + block_k, :], k_l1)
            T.copy(V[bz, kv_head, k_start : k_start + block_k, :], v_l1)
            T.copy(Bounds[bz, mh, 0, k_start : k_start + block_k], b0)
            T.copy(Bounds[bz, mh, 1, k_start : k_start + block_k], b1)
            T.copy(Extrema[bz, mh, by_kv, :, :], ext_ub)
            for head in range(groups):
                by_head = kv_head * groups + head
                for qi in T.Pipelined(
                    QRange[bz, mh, by_kv, 0],
                    QRange[bz, mh, by_kv, 1] + 1,
                    # FM_BWD_STAGES (perf probe, 2026-10-20): sweep the qi
                    # pipeline depth now that both AIVs share the vector
                    # side (the sids=2 balance differs from the sids=1
                    # tuning that fixed 2).
                    num_stages=int(os.environ.get("FM_BWD_STAGES", "2")),
                    annotations={"enable_offset": True},
                ):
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
                        # Second K half accumulates into the same qk_c.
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
                    if fast == 0:
                        # Keep flags stay in SimtVF (comparisons cannot be
                        # expressed in a SimdVF parallel body).
                        with T.SimtVF(threads=threads):
                            for i, j in T.Parallel(vec_q, block_k):
                                keep_ub[i, j] = kept_score(
                                    i, j, q_start + _sid * vec_q, b0, b1
                                )
                        # Branchless sentinel as a pure single-store SimdVF
                        # body: masked lanes get the additive -1e30 so the
                        # later exp() cannot overflow on stale raw scores.
                        with T.SimdVF():
                            for i, j in T.Parallel(vec_q, block_k):
                                qk_ub[i, j] = qk_ub[i, j] * scale * keep_ub[
                                    i, j
                                ] + (keep_ub[i, j] - T.float32(1)) * T.float32(
                                    1.0e30
                                )
                        # exp() must stay SimtVF (the SimdVF parallel
                        # lowerer accepts no call ops).  Re-apply keep so
                        # fully masked rows (lse == -1e30) stay exactly 0.
                        with T.SimtVF(threads=threads):
                            for i, j in T.Parallel(vec_q, block_k):
                                qk_ub[i, j] = T.exp(
                                    qk_ub[i, j] - lse_ub[i, 0]
                                ) * keep_ub[i, j]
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
                        # dP gemm K-split, same halves as the QK gemm above.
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
                        # In-place grad product as a pure single-store
                        # SimdVF body (delta broadcasts per row).
                        for i, j in T.Parallel(vec_q, block_k):
                            dp_ub[i, j] = (
                                dp_ub[i, j] - delta_ub[i]
                            ) * qk_ub[i, j] * scale
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(vec_q, block_k):
                            ds_ub[i, j] = T.cast(dp_ub[i, j], dtype)
                    # UB -> L1 2:1 M-split (each AIV drains its own half).
                    T.dual_copy(ds_ub, ds_l1)
                    clear_row = qi == QRange[bz, mh, by_kv, 0] if head == 0 else False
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
            # Empty span: skip the store (L0C was never cleared).
            if QRange[bz, mh, by_kv, 1] >= 0:
                T.copy(dv_c, dV[bz, kv_head, k_start : k_start + block_k, :])
                T.copy(dk_c, dK[bz, kv_head, k_start : k_start + block_k, :])

    return flashmask_dkdv


@tilelang.jit(target="ascend", compile_flags=_CXX_FLAGS)
def flashmask_bwd_kernel(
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
) -> Any:
    """Compile the merged single-launch backward kernel (triton 910b style).

    Cache-bust marker: PACK-VERDICT (v4).

    Same KV-outer grid as ``flashmask_dkdv_kernel``: one task per (batch,
    KV head, KV tile); dK/dV still accumulate in L0C across the whole live
    Q-tile span and are stored once. dQ -- which the split kernels produced
    by a whole second Q-outer launch recomputing S/P/dS -- is now emitted
    from the SAME per-(q tile, k tile) S/P/dS images: one extra
    ``dS @ K`` gemm per pair whose (block_q, head_dim) fp32 tile is
    accumulated straight into the pre-zeroed fp32 ``dQ`` with the dav_3510
    store-mode atomic (``T.set_atomic("add")`` arms the mode, the plain
    L0C->GM ``T.copy`` reduces in hardware, ``set_atomic_none`` restores).
    7 gemms per pair across the two split launches drop to 4, and the
    duplicate exp/keep chain and Q/dO loads disappear.
    """
    if seq_q % block_q:
        raise ValueError("seq_q must be divisible by block_q")
    if seq_k % block_k:
        raise ValueError("seq_k must be divisible by block_k")
    if causal or mask_dim != 2:
        raise ValueError("bwd kernel supports only the non-causal D=2 layout")

    dtype = _tile_dtype(dtype_name)
    groups = heads_q // heads_kv
    scale = float(softmax_scale)
    num_kv_blocks = seq_k // block_k
    block_num = heads_kv * max(num_kv_blocks, 1) * batch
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
    def flashmask_bwd(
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
            kv_head = cid % heads_kv
            by_kv = (cid // heads_kv) % max(num_kv_blocks, 1)
            bz = cid // (heads_kv * max(num_kv_blocks, 1))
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
            for head in range(groups):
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
                                   clear_accum=(qi == QRange[bz, mh, by_kv, 0]) if head == 0 else False)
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
                                   clear_accum=(qi == QRange[bz, mh, by_kv, 0]) if head == 0 else False)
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
                        clear_row = qi == QRange[bz, mh, by_kv, 0] if head == 0 else False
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
                T.copy(dv_c, dV[bz, kv_head, k_start : k_start + block_k, :])
                T.copy(dk_c, dK[bz, kv_head, k_start : k_start + block_k, :])

    return flashmask_bwd