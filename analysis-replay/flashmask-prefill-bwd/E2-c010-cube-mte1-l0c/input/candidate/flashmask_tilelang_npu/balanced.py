"""Runtime-length FlashMask and work-balanced persistent backward.

C006 math is retained; backward scheduling and synchronization are explicit. Exactly 32 mixed blocks each own one contiguous
interval in the prefix sum of live (KV tile, Q head, Q tile) work.
"""
import os
from typing import Any
import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout
from .kernels import _CXX_FLAGS, _NEG, _tile_dtype, _threads, _make_block_keep, _simdvf_reduce, simdvf_exp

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
            split_head = head_dim * block_n > 16384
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

@T.macro
def _manual_sync(event, index):
    T.ascend_set_flag(event, index)
    T.ascend_wait_flag(event, index)


@T.macro
def _manual_pair_set(pipe, flag):
    # Intra-block mode 4: distinct flag bank for each of the two AIVs.
    T.ascend_cross_core_set_flag(4, pipe, flag)
    T.ascend_cross_core_set_flag(4, pipe, flag + 16)


@T.macro
def _manual_pair_wait(pipe, flag):
    T.ascend_cross_core_wait_flag(4, pipe, flag)
    T.ascend_cross_core_wait_flag(4, pipe, flag + 16)


@tilelang.jit(target="ascend", compile_flags=_CXX_FLAGS, pass_configs={
    "tl.enable_auto_schedule": False,
    "tl.disable_shared_memory_reuse": True,
})
def flashmask_balanced_bwd_kernel(
    batch: int, heads_q: int, heads_kv: int, head_dim: int,
    mask_heads: int, mask_dim: int, dtype_name: str,
    softmax_scale: float, causal: bool,
    block_k: int = 128, block_q: int = 64,
) -> Any:
    """Lengths bind from tensor shapes, never from the factory cache key."""
    if (dtype_name, head_dim, block_q, block_k, causal, mask_dim) != ("bfloat16", 128, 64, 128, False, 2):
        raise ValueError("balanced path requires noncausal BF16 D128, 64x128 tiles")
    seq_q = T.dynamic("seq_q")
    seq_k = T.dynamic("seq_k")
    dtype = _tile_dtype(dtype_name)
    groups = heads_q // heads_kv
    scale = float(softmax_scale)
    num_kv_blocks = seq_k // block_k
    num_tasks = batch * heads_kv * num_kv_blocks
    q_shape = [batch, heads_q, seq_q, head_dim]
    kv_shape = [batch, heads_kv, seq_k, head_dim]
    bounds_shape = [batch, mask_heads, mask_dim, seq_k]
    ext_shape = [batch, mask_heads, num_kv_blocks, 2, mask_dim]
    lse_shape = [batch, heads_q, seq_q, 1]
    delta_shape = [batch, heads_q, seq_q]
    threads = _threads(block_q, block_k)
    neg = T.float32(_NEG)
    block_keep = _make_block_keep(mask_dim, causal, seq_q, seq_k, block_q, block_k)

    @T.prim_func
    def flashmask_balanced_bwd(
        Q: T.Tensor(q_shape, dtype), K: T.Tensor(kv_shape, dtype),
        V: T.Tensor(kv_shape, dtype), dO: T.Tensor(q_shape, dtype),
        LSE: T.Tensor(lse_shape, "float32"), Delta: T.Tensor(delta_shape, "float32"),
        Bounds: T.Tensor(bounds_shape, "int32"),
        QRange: T.Tensor([batch, mask_heads, num_kv_blocks, 2], "int32"),
        Extrema: T.Tensor(ext_shape, "float32"),
        dQ: T.Tensor(q_shape, "float32"), dK: T.Tensor(kv_shape, "float32"),
        dV: T.Tensor(kv_shape, "float32"),
        Prefix: T.Tensor([num_tasks + 1], "int64"),
    ):
        with T.Kernel(32) as cid:
            k_l1 = T.alloc_l1((block_k, head_dim), dtype)
            v_l1 = T.alloc_l1((block_k, head_dim), dtype)
            kt_l1 = T.alloc_l1((head_dim, block_k), dtype)
            q_l1 = T.alloc_l1((2, block_q, head_dim), dtype)
            do_l1 = T.alloc_l1((2, block_q, head_dim), dtype)
            p_l1 = T.alloc_l1((2, block_q, block_k), dtype)
            ds_l1 = T.alloc_l1((2, block_q, block_k), dtype)
            split_head = block_k * head_dim > 16384
            half_d = head_dim // 2
            qk_a = T.alloc_l0a((block_q, half_d if split_head else head_dim), dtype)
            qk_b = T.alloc_l0b((block_k, half_d if split_head else head_dim), dtype)
            dk_a = T.alloc_l0a((block_k, block_q), dtype)
            dk_b = T.alloc_l0b((head_dim, block_q), dtype)
            dq_a = T.alloc_l0a((block_q, block_q), dtype)
            qk_c = T.alloc_l0c((block_q, block_k), "float32")
            dk_c = T.alloc_l0c((block_k, head_dim), "float32")
            dv_c = T.alloc_l0c((block_k, head_dim), "float32")
            dq_c = T.alloc_l0c((block_q, head_dim), "float32")
            vec_q = block_q // 2
            qk_ub = T.alloc_shared((2, vec_q, block_k), "float32")
            dp_ub = T.alloc_shared((2, vec_q, block_k), "float32")
            p_ub = T.alloc_shared((vec_q, block_k), dtype)
            ds_ub = T.alloc_shared((vec_q, block_k), dtype)
            lse_ub = T.alloc_shared((vec_q, 1), "float32")
            delta_ub = T.alloc_shared((vec_q,), "float32")
            ext_ub = T.alloc_shared((2, mask_dim), "float32")
            b0 = T.alloc_shared((block_k,), "int32")
            b1 = T.alloc_shared((block_k,), "int32")
            p_nz = T.alloc_shared((vec_q + 1, block_k), dtype)
            ds_nz = T.alloc_shared((vec_q + 1, block_k), dtype)
            T.annotate_layout({p_nz: make_ascend_compact_nz_layout(p_nz),
                               ds_nz: make_ascend_compact_nz_layout(ds_nz)})
            total = Prefix[num_tasks]
            work_begin = total * cid // 32
            work_end = total * (cid + 1) // 32
            search_lo = T.alloc_var("int32", init=0)
            search_hi = T.alloc_var("int32", init=num_tasks)
            while search_lo < search_hi:
                mid = (search_lo + search_hi) // 2
                if Prefix[mid + 1] <= work_begin:
                    search_lo = mid + 1
                else:
                    search_hi = mid
            first_task = T.alloc_var("int32", init=search_lo)
            search_lo = 0
            search_hi = num_tasks
            while search_lo < search_hi:
                mid = (search_lo + search_hi) // 2
                if Prefix[mid] < work_end:
                    search_lo = mid + 1
                else:
                    search_hi = mid
            last_task = search_lo
            for base in range(first_task, last_task):
                local_begin = T.max(work_begin, Prefix[base]) - Prefix[base]
                local_end = T.min(work_end, Prefix[base + 1]) - Prefix[base]
                if local_end > local_begin:
                    kv_head = base % heads_kv
                    by_kv = (base // heads_kv) % num_kv_blocks
                    bz = base // (heads_kv * num_kv_blocks)
                    mh = 0 if mask_heads == 1 else kv_head
                    k_start = by_kv * block_k
                    q_lo = QRange[bz, mh, by_kv, 0]
                    q_count = QRange[bz, mh, by_kv, 1] + 1 - q_lo
                    first_head = T.cast(local_begin // q_count, "int32")
                    last_head = T.cast((local_end - 1) // q_count, "int32")

                    with T.Cube():
                        T.copy(K[bz, kv_head, k_start:k_start + block_k, :], k_l1)
                        T.copy(V[bz, kv_head, k_start:k_start + block_k, :], v_l1)
                        T.copy(K[bz, kv_head, k_start:k_start + block_k, :], kt_l1, transpose=True)
                        _manual_sync("MTE2_MTE1", 0)
                    with T.Vector() as _sid:
                        T.copy(Bounds[bz, mh, 0, k_start:k_start + block_k], b0)
                        T.copy(Bounds[bz, mh, 1, k_start:k_start + block_k], b1)
                        T.copy(Extrema[bz, mh, by_kv, :, :], ext_ub)
                        _manual_sync("MTE2_V", 0)
                        _manual_sync("MTE2_S", 0)
                    for head in range(first_head, last_head + 1):
                        by_head = kv_head * groups + head
                        q_begin = q_lo + T.cast(T.max(0, local_begin - head * q_count), "int32")
                        q_end = q_lo + T.cast(T.min(q_count, local_end - head * q_count), "int32")
                        count = q_end - q_begin
                        # Seed two empty slots. Every token is drained below,
                        # including the slot not used by a one-tile segment.
                        with T.Cube():
                            T.ascend_set_flag("M_MTE1", 0)
                            T.ascend_set_flag("FIX_M", 0)
                            T.ascend_set_flag("FIX_M", 1)
                            for slot in T.unroll(2):
                                T.ascend_set_flag("MTE1_MTE2", slot)
                                _manual_pair_set("PIPE_MTE1", 10 + slot)
                        with T.Vector() as _sid:
                            for slot in T.unroll(2):
                                T.ascend_cross_core_set_flag(4, "PIPE_V", 8 + slot)
                        # Explicit prologue/steady state/epilogue: score(i)
                        # overlaps vector(i) and gradient(i-1).
                        for step in range(count + 1):
                            with T.Cube():
                                if step < count:
                                    slot = step % 2
                                    qi = q_begin + step
                                    T.ascend_wait_flag("MTE1_MTE2", slot)
                                    T.copy(Q[bz, by_head, qi*block_q:(qi+1)*block_q, :], q_l1[slot, :, :])
                                    T.copy(dO[bz, by_head, qi*block_q:(qi+1)*block_q, :], do_l1[slot, :, :])
                                    _manual_sync("MTE2_MTE1", 0)
                                    T.ascend_wait_flag("M_MTE1", 0)
                                    T.copy(q_l1[slot, :, :], qk_a)
                                    T.copy(k_l1, qk_b)
                                    _manual_sync("MTE1_M", 0)
                                    T.ascend_wait_flag("FIX_M", 0)
                                    T.gemm(qk_a, qk_b, qk_c, transpose_B=True, clear_accum=True)
                                    T.ascend_set_flag("M_MTE1", 0)
                                    _manual_sync("M_FIX", 0)
                                    _manual_pair_wait("PIPE_FIX", 8 + slot)
                                    T.dual_copy(qk_c, qk_ub[slot, :, :])
                                    _manual_pair_set("PIPE_FIX", slot)
                                    T.ascend_set_flag("FIX_M", 0)
                                    T.ascend_wait_flag("M_MTE1", 0)
                                    T.copy(do_l1[slot, :, :], qk_a)
                                    T.copy(v_l1, qk_b)
                                    _manual_sync("MTE1_M", 0)
                                    T.ascend_wait_flag("FIX_M", 0)
                                    T.gemm(qk_a, qk_b, qk_c, transpose_B=True, clear_accum=True)
                                    T.ascend_set_flag("M_MTE1", 0)
                                    _manual_sync("M_FIX", 0)
                                    T.dual_copy(qk_c, dp_ub[slot, :, :])
                                    _manual_pair_set("PIPE_FIX", 2 + slot)
                                    T.ascend_set_flag("FIX_M", 0)
                                if step > 0:
                                    prev = (step - 1) % 2
                                    old_qi = q_begin + step - 1
                                    clear = (step == 1) if head == first_head else False
                                    # P is handed off before dS, allowing dV
                                    # to start while the vector finishes dS.
                                    T.ascend_wait_flag("M_MTE1", 0)
                                    _manual_pair_wait("PIPE_MTE1", 4 + prev)
                                    T.copy(p_l1[prev, :, :], dk_a, transpose=True)
                                    T.copy(do_l1[prev, :, :], dk_b, transpose=True)
                                    _manual_sync("MTE1_M", 0)
                                    T.gemm(dk_a, dk_b, dv_c, transpose_B=True, clear_accum=clear)
                                    T.ascend_set_flag("M_MTE1", 0)
                                    T.ascend_wait_flag("M_MTE1", 0)
                                    _manual_pair_wait("PIPE_MTE1", 6 + prev)
                                    T.copy(ds_l1[prev, :, :], dk_a, transpose=True)
                                    T.copy(q_l1[prev, :, :], dk_b, transpose=True)
                                    _manual_sync("MTE1_M", 0)
                                    T.gemm(dk_a, dk_b, dk_c, transpose_B=True, clear_accum=clear)
                                    T.ascend_set_flag("M_MTE1", 0)
                                    T.ascend_wait_flag("M_MTE1", 0)
                                    T.copy(ds_l1[prev, :, :block_q], dq_a)
                                    T.copy(kt_l1[:, :block_q], dk_b)
                                    _manual_sync("MTE1_M", 0)
                                    T.ascend_wait_flag("FIX_M", 1)
                                    T.gemm(dq_a, dk_b, dq_c, transpose_B=True, clear_accum=True)
                                    T.ascend_set_flag("M_MTE1", 0)
                                    T.ascend_wait_flag("M_MTE1", 0)
                                    T.copy(ds_l1[prev, :, block_q:], dq_a)
                                    T.copy(kt_l1[:, block_q:], dk_b)
                                    _manual_sync("MTE1_M", 0)
                                    _manual_pair_set("PIPE_MTE1", 10 + prev)
                                    T.ascend_set_flag("MTE1_MTE2", prev)
                                    T.gemm(dq_a, dk_b, dq_c, transpose_B=True, clear_accum=False)
                                    T.ascend_set_flag("M_MTE1", 0)
                                    _manual_sync("M_FIX", 1)
                                    T.set_atomic("add", "float32")
                                    T.copy(dq_c, dQ[bz, by_head, old_qi*block_q:(old_qi+1)*block_q, :])
                                    T.set_atomic_none()
                                    T.ascend_set_flag("FIX_M", 1)
                            with T.Vector() as _sid:
                                if step < count:
                                    slot = step % 2
                                    qi = q_begin + step
                                    T.copy(LSE[bz, by_head, qi*block_q + _sid*vec_q:qi*block_q + (_sid+1)*vec_q, :], lse_ub)
                                    T.copy(Delta[bz, by_head, qi*block_q + _sid*vec_q:qi*block_q + (_sid+1)*vec_q], delta_ub)
                                    _manual_sync("MTE2_V", 0)
                                    T.ascend_cross_core_wait_flag(4, "PIPE_V", slot)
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
                                                score_even, score_odd = S.vld2(qk_ub[slot, r, 0], "DINTLV_B32")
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
                                                S.vst2(qk_ub[slot, r, 0], p_even, p_odd)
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
                                                score_even, score_odd = S.vld2(qk_ub[slot, r, 0], "DINTLV_B32")
                                                scaled_even = S.vmuls(score_even, T.float32(scale), full)
                                                scaled_odd = S.vmuls(score_odd, T.float32(scale), full)
                                                lse_b = S.vld(lse_ub[r, 0], "BRC_B32")
                                                p_even = S.vexp(S.vsub(scaled_even, lse_b, full), full)
                                                p_odd = S.vexp(S.vsub(scaled_odd, lse_b, full), full)
                                                S.vst2(qk_ub[slot, r, 0], p_even, p_odd)
                                                p_even_b = S.vcvt(p_even, "bfloat16", full,
                                                                  round="ROUND_R", sat=False, part=0, mode="MODE_ZEROING")
                                                p_odd_b = S.vcvt(p_odd, "bfloat16", full,
                                                                 round="ROUND_R", sat=False, part=1, mode="MODE_ZEROING")
                                                p_merged = S.vor(T.reinterpret(p_even_b, "uint16x128"),
                                                                 T.reinterpret(p_odd_b, "uint16x128"), b16)
                                                S.vsts(p_ub[r, 0], T.reinterpret(p_merged, "bfloat16x128"),
                                                       b16, "NORM_B16")
                                    T.ascend_pipe_barrier("PIPE_V")
                                    T.copy(p_ub, p_nz[:vec_q, :])
                                    _manual_sync("V_MTE3", 0)
                                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 10 + slot)
                                    T.dual_copy(p_nz[:vec_q, :], p_l1[slot, :, :])
                                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4 + slot)
                                    T.ascend_cross_core_wait_flag(4, "PIPE_V", 2 + slot)
                                    with T.SimdVF():
                                        for i, j in T.Parallel(vec_q, block_k):
                                            dp_ub[slot, i, j] = (dp_ub[slot, i, j] - delta_ub[i]) * qk_ub[slot, i, j] * scale
                                    T.ascend_pipe_barrier("PIPE_V")
                                    with T.SimtVF(threads=threads):
                                        for i, j in T.Parallel(vec_q, block_k):
                                            ds_ub[i, j] = T.cast(dp_ub[slot, i, j], dtype)
                                    T.ascend_pipe_barrier("PIPE_V")
                                    T.copy(ds_ub, ds_nz[:vec_q, :])
                                    _manual_sync("V_MTE3", 0)
                                    T.dual_copy(ds_nz[:vec_q, :], ds_l1[slot, :, :])
                                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 6 + slot)
                                    T.ascend_cross_core_set_flag(4, "PIPE_V", 8 + slot)
                                    # The staging NZ buffers are single-slot;
                                    # wait for both MTE3 readers before reuse.
                                    _manual_sync("MTE3_V", 0)
                                    _manual_sync("V_MTE2", 0)
                        with T.Cube():
                            T.ascend_wait_flag("M_MTE1", 0)
                            T.ascend_wait_flag("FIX_M", 0)
                            T.ascend_wait_flag("FIX_M", 1)
                            for slot in T.unroll(2):
                                T.ascend_wait_flag("MTE1_MTE2", slot)
                                _manual_pair_wait("PIPE_FIX", 8 + slot)
                        with T.Vector() as _sid:
                            for slot in T.unroll(2):
                                T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 10 + slot)
                    with T.Cube():
                        _manual_sync("M_FIX", 2)
                        T.set_atomic("add", "float32")
                        T.copy(dv_c, dV[bz, kv_head, k_start:k_start + block_k, :])
                        T.copy(dk_c, dK[bz, kv_head, k_start:k_start + block_k, :])
                        T.set_atomic_none()
                        T.ascend_pipe_barrier("PIPE_ALL")
                    with T.Vector() as _sid:
                        T.ascend_pipe_barrier("PIPE_ALL")

    return flashmask_balanced_bwd
