"""FlashMask prefill backward: dynamic lengths and explicit Cube/CV pipeline."""

from typing import Any
import tilelang
from .kernel_config import launch_config
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout
from .kernel_utils import (
    _CXX_FLAGS, _NEG, _tile_dtype, _threads, _make_block_keep,
    _simdvf_reduce, simdvf_exp,
)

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
def flashmask_prefill_bwd(
    batch: int, heads_q: int, heads_kv: int, head_dim: int,
    mask_heads: int, mask_dim: int, dtype_name: str,
    softmax_scale: float, causal: bool,
    block_k: int | None = None, block_q: int | None = None,
    l2_budget_bytes: int = 128 * 1024 * 1024,
) -> Any:
    """Lengths bind from tensor shapes, never from the factory cache key."""
    expected_q, expected_k, reduction_chunk = launch_config(dtype_name, head_dim)
    block_q = expected_q if block_q is None else block_q
    block_k = expected_k if block_k is None else block_k
    if (block_q, block_k, causal, mask_dim) != (expected_q, expected_k, False, 2):
        raise ValueError("flashmask_prefill_bwd requires dtype/D-specific tiles and noncausal R2")
    original_layout = (dtype_name, head_dim, block_q, block_k) == ("bfloat16", 128, 64, 128)
    fast_half = dtype_name in ("bfloat16", "float16") and block_q == 64 and block_k in (64, 128)
    d_chunks = tuple((off, min(reduction_chunk, head_dim - off)) for off in range(0, head_dim, reduction_chunk))
    element_bytes = 4 if dtype_name == "float32" else 2
    operand_rows_b = max(block_k, head_dim)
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
    def flashmask_prefill_bwd(
        Q: T.Tensor(q_shape, dtype), K: T.Tensor(kv_shape, dtype),
        V: T.Tensor(kv_shape, dtype), dO: T.Tensor(q_shape, dtype),
        LSE: T.Tensor(lse_shape, "float32"), Delta: T.Tensor(delta_shape, "float32"),
        Bounds: T.Tensor(bounds_shape, "int32"),
        QRange: T.Tensor([batch, mask_heads, num_kv_blocks, 2], "int32"),
        Extrema: T.Tensor(ext_shape, "float32"),
        dQ: T.Tensor(q_shape, "float32"), dK: T.Tensor(kv_shape, "float32"),
        dV: T.Tensor(kv_shape, "float32"),
        Prefix: T.Tensor([num_tasks + 1 + batch * heads_kv * (num_kv_blocks + 1)], "int64"),
    ):
        with T.Kernel(32) as cid:
            k_l1 = T.alloc_l1((block_k, head_dim), dtype)
            v_l1 = T.alloc_l1((block_k, head_dim), dtype)
            kt_l1 = T.alloc_l1((head_dim, block_k), dtype)
            qd_slots = 4 if fast_half else 2
            q_l1 = T.alloc_l1((qd_slots, block_q, head_dim), dtype)
            do_l1 = T.alloc_l1((qd_slots, block_q, head_dim), dtype)
            p_l1 = T.alloc_l1((2, block_q, block_k), dtype)
            ds_l1 = T.alloc_l1((2, block_q, block_k), dtype)
            # Two physical operand slots. Compact regions start at each slot's
            # origin; QK/dP split the head reduction for the smaller geometry.
            # L0B needs max(BK,D) rows for both score and gradient products.
            # The largest typed allocation is 64 KiB (FP32/D256 L0B).
            a_l0 = T.alloc_l0a((2, block_k, reduction_chunk), dtype)
            b_l0 = T.alloc_l0b((2, operand_rows_b, reduction_chunk), dtype)
            qk_c = T.alloc_l0c((block_q, block_k), "float32")
            # Independent score outputs: M(dP) need not wait for FIXP(QK).
            # FIX_M 0 owns qk_c, 1 owns dq_c, and 3 owns dp_c.
            dp_c = T.alloc_l0c((block_q, block_k), "float32")
            dk_c = T.alloc_l0c((block_k, head_dim), "float32")
            dv_c = T.alloc_l0c((block_k, head_dim), "float32")
            dq_slots = 2 if (fast_half and head_dim <= 192) else 1
            dq_c = T.alloc_l0c((dq_slots, block_q, head_dim), "float32")
            vec_q = block_q // 2
            qk_ub = T.alloc_shared((2, vec_q, block_k), "float32")
            dp_ub = T.alloc_shared((2, vec_q, block_k), "float32")
            p_ub = T.alloc_shared((vec_q, block_k), dtype)
            ds_ub = T.alloc_shared((vec_q, block_k), dtype)
            meta_rows = 2 * vec_q if fast_half else vec_q
            lse_ub = T.alloc_shared((meta_rows, 1), "float32")
            delta_ub = T.alloc_shared((meta_rows,), "float32")
            ext_ub = T.alloc_shared((2, mask_dim), "float32")
            b0 = T.alloc_shared((block_k,), "int32")
            b1 = T.alloc_shared((block_k,), "int32")
            p_nz = T.alloc_shared((vec_q + 1, block_k), dtype)
            ds_nz = T.alloc_shared((vec_q + 1, block_k), dtype)
            T.annotate_layout({p_nz: make_ascend_compact_nz_layout(p_nz),
                               ds_nz: make_ascend_compact_nz_layout(ds_nz)})
            # Seed operand ownership once per kernel, not once per head.
            # All head/task segments issue an even number of MMADs, so the
            # next segment resumes with slot 0 while preserving both tokens.
            with T.Cube():
                if dtype_name == "float32":
                    T.set_hf32_mode(None)
                T.ascend_set_flag("M_MTE1", 0)
                T.ascend_set_flag("M_MTE1", 1)
            # Cache reuse sections keep cores near the same query head.
            # Count Q/dO/dQ/LSE/Delta + K/V/dK/dV; this is a capacity
            # heuristic, not a claim that all bytes reside simultaneously.
            footprint = (T.cast(seq_q, "int64") * batch * heads_q * (head_dim * (2 * element_bytes + 4) + 8)
                         + T.cast(seq_k, "int64") * batch * heads_kv * head_dim * (2 * element_bytes + 8))
            use_sections = footprint > l2_budget_bytes
            # Adaptive Q-head group size per cache reuse section: keep active Q-side
            # working set (Q+dO+dQ+LSE+Delta) within 5/8 of L2 budget (~80 MiB on 128 MiB L2)
            # so 4K/8K/16K/32K avoid over-splitting KV reloads while 64K stays at 1 Q head/section.
            q_head_bytes = T.cast(seq_q, "int64") * (head_dim * (2 * element_bytes + 4) + 8)
            q_target = T.cast(l2_budget_bytes, "int64") * 5 // 8
            g_sec = T.alloc_var("int32", init=1)
            for cand in T.unroll(1, groups + 1):
                if groups % cand == 0:
                    if T.cast(cand, "int64") * q_head_bytes <= q_target:
                        g_sec = cand
            sec_per_b = heads_q // g_sec
            num_sections = T.if_then_else(use_sections, batch * sec_per_b, 1)
            scale_p = T.if_then_else(use_sections, T.cast(g_sec, "int64"), T.int64(1))
            for section in range(num_sections):
                # Capacity predicate uses runtime lengths; it does not enter the JIT key.
                bz_sec = section // sec_per_b
                sec_in_b = section % sec_per_b
                kvh_sec = (sec_in_b * g_sec) // groups
                head_base_sec = sec_in_b * g_sec
                prefix_offset = T.if_then_else(use_sections,
                    num_tasks + 1 + (bz_sec * heads_kv + kvh_sec) * (num_kv_blocks + 1), 0)
                section_tasks = T.if_then_else(use_sections, num_kv_blocks, num_tasks)
                total = Prefix[prefix_offset + section_tasks] * scale_p
                rank = T.if_then_else(use_sections, (cid + 32 - section % 32) % 32, cid)
                work_begin = total * rank // 32
                work_end = total * (rank + 1) // 32
                search_lo = T.alloc_var("int32", init=0)
                search_hi = T.alloc_var("int32", init=section_tasks)
                while search_lo < search_hi:
                    mid = (search_lo + search_hi) // 2
                    if Prefix[prefix_offset + mid + 1] * scale_p <= work_begin:
                        search_lo = mid + 1
                    else:
                        search_hi = mid
                first_task = T.alloc_var("int32", init=search_lo)
                search_lo = 0
                search_hi = section_tasks
                while search_lo < search_hi:
                    mid = (search_lo + search_hi) // 2
                    if Prefix[prefix_offset + mid] * scale_p < work_end:
                        search_lo = mid + 1
                    else:
                        search_hi = mid
                last_task = search_lo
                for base in range(first_task, last_task):
                    task_begin = Prefix[prefix_offset + base] * scale_p
                    task_end = Prefix[prefix_offset + base + 1] * scale_p
                    local_begin = T.max(work_begin, task_begin) - task_begin
                    local_end = T.min(work_end, task_end) - task_begin
                    if local_end > local_begin:
                        kv_head = T.if_then_else(use_sections, kvh_sec, (base // num_kv_blocks) % heads_kv)
                        by_kv = T.if_then_else(use_sections, base, base % num_kv_blocks)
                        bz = T.if_then_else(use_sections, bz_sec, base // (heads_kv * num_kv_blocks))
                        mh = 0 if mask_heads == 1 else kv_head
                        k_start = by_kv * block_k
                        q_lo = QRange[bz, mh, by_kv, 0]
                        q_count = QRange[bz, mh, by_kv, 1] + 1 - q_lo
                        first_head = T.cast(local_begin // q_count, "int32")
                        last_head = T.cast((local_end - 1) // q_count, "int32")

                        if original_layout:
                            total_local = T.cast(local_end - local_begin, "int32")
                            init_h_val = T.cast(local_begin // q_count, "int32")
                            init_q_val = T.cast(local_begin - init_h_val * q_count, "int32")
                            c_pf_h = T.alloc_var("int32", init=init_h_val)
                            c_pf_q = T.alloc_var("int32", init=init_q_val)
                            c_old_h = T.alloc_var("int32", init=init_h_val)
                            c_old_q = T.alloc_var("int32", init=init_q_val)
                            c_cur_h = T.alloc_var("int32", init=init_h_val)
                            c_cur_q = T.alloc_var("int32", init=init_q_val)
                            v_pf_h = T.alloc_var("int32", init=init_h_val)
                            v_pf_q = T.alloc_var("int32", init=init_q_val)
                            v_cur_q = T.alloc_var("int32", init=init_q_val)
                            v_qstart = T.alloc_var("int32", init=0)
                            with T.Cube():
                                T.ascend_set_flag("FIX_M", 0)
                                T.ascend_set_flag("FIX_M", 1)
                                T.ascend_set_flag("FIX_M", 2)
                                T.ascend_set_flag("FIX_M", 3)
                                for s in T.unroll(4):
                                    T.ascend_set_flag("MTE1_MTE2", s)
                                for slot in T.unroll(2):
                                    _manual_pair_set("PIPE_MTE1", 10 + slot)
                                T.copy(K[bz, kv_head, k_start:k_start + block_k, :], k_l1)
                                T.copy(V[bz, kv_head, k_start:k_start + block_k, :], v_l1)
                                T.copy(K[bz, kv_head, k_start:k_start + block_k, :], kt_l1, transpose=True)
                                head0 = T.if_then_else(use_sections, head_base_sec + c_pf_h, kv_head * groups + c_pf_h)
                                qi0 = q_lo + c_pf_q
                                T.ascend_wait_flag("MTE1_MTE2", 0)
                                T.copy(Q[bz, head0, qi0*block_q:(qi0+1)*block_q, :], q_l1[0, :, :])
                                T.ascend_set_flag("MTE2_MTE1", 0)
                                T.copy(dO[bz, head0, qi0*block_q:(qi0+1)*block_q, :], do_l1[0, :, :])
                                T.ascend_set_flag("MTE2_MTE1", 4)
                                c_pf_q = c_pf_q + 1
                                if c_pf_q == q_count:
                                    c_pf_q = 0
                                    c_pf_h = c_pf_h + 1
                            with T.Vector() as _sid:
                                T.copy(Bounds[bz, mh, 0, k_start:k_start + block_k], b0)
                                T.copy(Bounds[bz, mh, 1, k_start:k_start + block_k], b1)
                                T.copy(Extrema[bz, mh, by_kv, :, :], ext_ub)
                                _manual_sync("MTE2_V", 0)
                                _manual_sync("MTE2_S", 0)
                                for slot in T.unroll(2):
                                    T.ascend_cross_core_set_flag(4, "PIPE_V", 8 + slot)
                                v_head0 = T.if_then_else(use_sections, head_base_sec + v_pf_h, kv_head * groups + v_pf_h)
                                row_begin0 = (q_lo + v_pf_q) * block_q + _sid * vec_q
                                T.copy(LSE[bz, v_head0, row_begin0:row_begin0 + vec_q, :], lse_ub[:vec_q, :])
                                T.copy(Delta[bz, v_head0, row_begin0:row_begin0 + vec_q], delta_ub[:vec_q])
                                T.ascend_set_flag("MTE2_V", 0)
                                v_pf_q = v_pf_q + 1
                                if v_pf_q == q_count:
                                    v_pf_q = 0
                                    v_pf_h = v_pf_h + 1
                            for step in range(total_local + 1):
                                with T.Cube():
                                    if step + 1 < total_local:
                                        next_qslot = (step + 1) % 4
                                        pf_head = T.if_then_else(use_sections, head_base_sec + c_pf_h, kv_head * groups + c_pf_h)
                                        pf_qi = q_lo + c_pf_q
                                        T.ascend_wait_flag("MTE1_MTE2", next_qslot)
                                        T.copy(Q[bz, pf_head, pf_qi*block_q:(pf_qi+1)*block_q, :], q_l1[next_qslot, :, :])
                                        T.ascend_set_flag("MTE2_MTE1", next_qslot)
                                        T.copy(dO[bz, pf_head, pf_qi*block_q:(pf_qi+1)*block_q, :], do_l1[next_qslot, :, :])
                                        T.ascend_set_flag("MTE2_MTE1", 4 + next_qslot)
                                        c_pf_q = c_pf_q + 1
                                        if c_pf_q == q_count:
                                            c_pf_q = 0
                                            c_pf_h = c_pf_h + 1
                                    if step < total_local:
                                        slot = step % 2
                                        qslot = step % 4
                                        T.ascend_wait_flag("M_MTE1", 0)
                                        T.ascend_wait_flag("MTE2_MTE1", qslot)
                                        T.copy(q_l1[qslot, :, :], a_l0[0, :block_q, :])
                                        T.copy(k_l1, b_l0[0, :, :])
                                        _manual_sync("MTE1_M", 0)
                                        T.ascend_wait_flag("FIX_M", 0)
                                        T.gemm(a_l0[0, :block_q, :], b_l0[0, :, :], qk_c, transpose_B=True, clear_accum=True)
                                        T.ascend_set_flag("M_MTE1", 0)
                                        _manual_sync("M_FIX", 0)
                                        _manual_pair_wait("PIPE_FIX", 8 + slot)
                                        T.dual_copy(qk_c, qk_ub[slot, :, :])
                                        _manual_pair_set("PIPE_FIX", slot)
                                        T.ascend_set_flag("FIX_M", 0)
                                        T.ascend_wait_flag("M_MTE1", 1)
                                        T.ascend_wait_flag("MTE2_MTE1", 4 + qslot)
                                        T.copy(do_l1[qslot, :, :], a_l0[1, :block_q, :])
                                        T.copy(v_l1, b_l0[1, :, :])
                                        _manual_sync("MTE1_M", 1)
                                        T.ascend_wait_flag("FIX_M", 3)
                                        T.gemm(a_l0[1, :block_q, :], b_l0[1, :, :], dp_c, transpose_B=True, clear_accum=True)
                                        T.ascend_set_flag("M_MTE1", 1)
                                        _manual_sync("M_FIX", 3)
                                        T.dual_copy(dp_c, dp_ub[slot, :, :])
                                        _manual_pair_set("PIPE_FIX", 2 + slot)
                                        T.ascend_set_flag("FIX_M", 3)
                                    if step > 0:
                                        prev = (step - 1) % 2
                                        prev_qslot = (step - 1) % 4
                                        old_head = T.if_then_else(use_sections, head_base_sec + c_old_h, kv_head * groups + c_old_h)
                                        old_qi = q_lo + c_old_q
                                        clear = (step == 1)
                                        T.ascend_wait_flag("M_MTE1", 0)
                                        T.copy(do_l1[prev_qslot, :, :], b_l0[0, :head_dim, :block_q], transpose=True)
                                        _manual_pair_wait("PIPE_MTE1", 4 + prev)
                                        T.copy(p_l1[prev, :, :], a_l0[0, :, :block_q], transpose=True)
                                        _manual_sync("MTE1_M", 0)
                                        T.gemm(a_l0[0, :, :block_q], b_l0[0, :head_dim, :block_q], dv_c, transpose_B=True, clear_accum=clear)
                                        T.ascend_set_flag("M_MTE1", 0)
                                        if step == total_local:
                                            _manual_sync("M_FIX", 2)
                                            T.set_atomic("add", "float32")
                                            T.copy(dv_c, dV[bz, kv_head, k_start:k_start + block_k, :])
                                            T.set_atomic_none()
                                        T.ascend_wait_flag("M_MTE1", 1)
                                        T.copy(q_l1[prev_qslot, :, :], b_l0[1, :head_dim, :block_q], transpose=True)
                                        _manual_pair_wait("PIPE_MTE1", 6 + prev)
                                        T.copy(ds_l1[prev, :, :], a_l0[1, :, :block_q], transpose=True)
                                        T.ascend_set_flag("MTE1_MTE2", prev_qslot)
                                        _manual_sync("MTE1_M", 1)
                                        T.gemm(a_l0[1, :, :block_q], b_l0[1, :head_dim, :block_q], dk_c, transpose_B=True, clear_accum=clear)
                                        T.ascend_set_flag("M_MTE1", 1)
                                        if step == total_local:
                                            _manual_sync("M_FIX", 2)
                                            T.set_atomic("add", "float32")
                                            T.copy(dk_c, dK[bz, kv_head, k_start:k_start + block_k, :])
                                            T.set_atomic_none()
                                        T.ascend_wait_flag("M_MTE1", 0)
                                        T.copy(ds_l1[prev, :, :block_q], a_l0[0, :block_q, :block_q])
                                        T.copy(kt_l1[:, :block_q], b_l0[0, :head_dim, :block_q])
                                        _manual_sync("MTE1_M", 0)
                                        T.ascend_wait_flag("FIX_M", 1 + prev)
                                        T.gemm(a_l0[0, :block_q, :block_q], b_l0[0, :head_dim, :block_q], dq_c[prev, :, :], transpose_B=True, clear_accum=True)
                                        T.ascend_set_flag("M_MTE1", 0)
                                        T.ascend_wait_flag("M_MTE1", 1)
                                        T.copy(ds_l1[prev, :, block_q:], a_l0[1, :block_q, :block_q])
                                        T.copy(kt_l1[:, block_q:], b_l0[1, :head_dim, :block_q])
                                        _manual_sync("MTE1_M", 1)
                                        _manual_pair_set("PIPE_MTE1", 10 + prev)
                                        T.gemm(a_l0[1, :block_q, :block_q], b_l0[1, :head_dim, :block_q], dq_c[prev, :, :], transpose_B=True, clear_accum=False)
                                        T.ascend_set_flag("M_MTE1", 1)
                                        _manual_sync("M_FIX", 1)
                                        T.set_atomic("add", "float32")
                                        T.copy(dq_c[prev, :, :], dQ[bz, old_head, old_qi*block_q:(old_qi+1)*block_q, :])
                                        T.set_atomic_none()
                                        T.ascend_set_flag("FIX_M", 1 + prev)
                                    c_old_h = c_cur_h
                                    c_old_q = c_cur_q
                                    c_cur_q = c_cur_q + 1
                                    if c_cur_q == q_count:
                                        c_cur_q = 0
                                        c_cur_h = c_cur_h + 1
                                with T.Vector() as _sid:
                                    if step < total_local:
                                        slot = step % 2
                                        meta_base = slot * vec_q
                                        v_qstart = (q_lo + v_cur_q) * block_q
                                        if step + 1 < total_local:
                                            next_slot = (step + 1) % 2
                                            next_base = next_slot * vec_q
                                            next_head = T.if_then_else(use_sections, head_base_sec + v_pf_h, kv_head * groups + v_pf_h)
                                            next_row = (q_lo + v_pf_q) * block_q + _sid * vec_q
                                            if step > 0:
                                                T.ascend_wait_flag("V_MTE2", next_slot)
                                            T.copy(LSE[bz, next_head, next_row:next_row + vec_q, :],
                                                   lse_ub[next_base:next_base + vec_q, :])
                                            T.copy(Delta[bz, next_head, next_row:next_row + vec_q],
                                                   delta_ub[next_base:next_base + vec_q])
                                            T.ascend_set_flag("MTE2_V", next_slot)
                                            v_pf_q = v_pf_q + 1
                                            if v_pf_q == q_count:
                                                v_pf_q = 0
                                                v_pf_h = v_pf_h + 1
                                        T.ascend_wait_flag("MTE2_V", slot)
                                        T.ascend_cross_core_wait_flag(4, "PIPE_V", slot)
                                        q_start = v_qstart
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
                                                    lse_b = S.vld(lse_ub[meta_base + r, 0], "BRC_B32")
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
                                                    lse_b = S.vld(lse_ub[meta_base + r, 0], "BRC_B32")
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
                                            full = S.pset(32, "PAT_ALL")
                                            b16 = S.pset(16, "PAT_VL128")
                                            for r in range(vec_q):
                                                de, do = S.vld2(dp_ub[slot, r, 0], "DINTLV_B32")
                                                pe, po = S.vld2(qk_ub[slot, r, 0], "DINTLV_B32")
                                                delta = S.vld(delta_ub[meta_base + r], "BRC_B32")
                                                se = S.vmuls(S.vmul(S.vsub(de, delta, full), pe, full), T.float32(scale), full)
                                                so = S.vmuls(S.vmul(S.vsub(do, delta, full), po, full), T.float32(scale), full)
                                                be = S.vcvt(se, "bfloat16", full, round="ROUND_R", sat=False, part=0, mode="MODE_ZEROING")
                                                bo = S.vcvt(so, "bfloat16", full, round="ROUND_R", sat=False, part=1, mode="MODE_ZEROING")
                                                bf = S.vor(T.reinterpret(be, "uint16x128"), T.reinterpret(bo, "uint16x128"), b16)
                                                S.vsts(ds_ub[r, 0], T.reinterpret(bf, "bfloat16x128"), b16, "NORM_B16")
                                        if step + 2 < total_local:
                                            T.ascend_set_flag("V_MTE2", slot)
                                        T.ascend_pipe_barrier("PIPE_V")
                                        T.copy(ds_ub, ds_nz[:vec_q, :])
                                        _manual_sync("V_MTE3", 0)
                                        T.dual_copy(ds_nz[:vec_q, :], ds_l1[slot, :, :])
                                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 6 + slot)
                                        T.ascend_cross_core_set_flag(4, "PIPE_V", 8 + slot)
                                        _manual_sync("MTE3_V", 0)
                                        v_cur_q = v_cur_q + 1
                                        if v_cur_q == q_count:
                                            v_cur_q = 0
                            with T.Cube():
                                T.ascend_wait_flag("FIX_M", 0)
                                T.ascend_wait_flag("FIX_M", 1)
                                T.ascend_wait_flag("FIX_M", 2)
                                T.ascend_wait_flag("FIX_M", 3)
                                for s in T.unroll(4):
                                    T.ascend_wait_flag("MTE1_MTE2", s)
                                for slot in T.unroll(2):
                                    _manual_pair_wait("PIPE_FIX", 8 + slot)
                                T.ascend_pipe_barrier("PIPE_ALL")
                            with T.Vector() as _sid:
                                for slot in T.unroll(2):
                                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 10 + slot)
                                T.ascend_pipe_barrier("PIPE_ALL")
                        elif fast_half:
                            total_local = T.cast(local_end - local_begin, "int32")
                            init_h_val = T.cast(local_begin // q_count, "int32")
                            init_q_val = T.cast(local_begin - init_h_val * q_count, "int32")
                            c_pf_h = T.alloc_var("int32", init=init_h_val)
                            c_pf_q = T.alloc_var("int32", init=init_q_val)
                            c_old_h = T.alloc_var("int32", init=init_h_val)
                            c_old_q = T.alloc_var("int32", init=init_q_val)
                            c_cur_h = T.alloc_var("int32", init=init_h_val)
                            c_cur_q = T.alloc_var("int32", init=init_q_val)
                            v_pf_h = T.alloc_var("int32", init=init_h_val)
                            v_pf_q = T.alloc_var("int32", init=init_q_val)
                            v_cur_q = T.alloc_var("int32", init=init_q_val)
                            v_qstart = T.alloc_var("int32", init=0)
                            out_vtype = "bfloat16x128" if dtype_name == "bfloat16" else "float16x128"
                            with T.Cube():
                                T.ascend_set_flag("FIX_M", 0)
                                T.ascend_set_flag("FIX_M", 1)
                                if dq_slots == 2:
                                    T.ascend_set_flag("FIX_M", 2)
                                T.ascend_set_flag("FIX_M", 3)
                                for s in T.unroll(4):
                                    T.ascend_set_flag("MTE1_MTE2", s)
                                for slot in T.unroll(2):
                                    _manual_pair_set("PIPE_MTE1", 10 + slot)
                                T.copy(K[bz, kv_head, k_start:k_start + block_k, :], k_l1)
                                T.copy(V[bz, kv_head, k_start:k_start + block_k, :], v_l1)
                                T.copy(K[bz, kv_head, k_start:k_start + block_k, :], kt_l1, transpose=True)
                                head0 = T.if_then_else(use_sections, head_base_sec + c_pf_h, kv_head * groups + c_pf_h)
                                qi0 = q_lo + c_pf_q
                                T.ascend_wait_flag("MTE1_MTE2", 0)
                                T.copy(Q[bz, head0, qi0*block_q:(qi0+1)*block_q, :], q_l1[0, :, :])
                                T.ascend_set_flag("MTE2_MTE1", 0)
                                T.copy(dO[bz, head0, qi0*block_q:(qi0+1)*block_q, :], do_l1[0, :, :])
                                T.ascend_set_flag("MTE2_MTE1", 4)
                                c_pf_q = c_pf_q + 1
                                if c_pf_q == q_count:
                                    c_pf_q = 0
                                    c_pf_h = c_pf_h + 1
                            with T.Vector() as _sid:
                                T.copy(Bounds[bz, mh, 0, k_start:k_start + block_k], b0)
                                T.copy(Bounds[bz, mh, 1, k_start:k_start + block_k], b1)
                                T.copy(Extrema[bz, mh, by_kv, :, :], ext_ub)
                                _manual_sync("MTE2_V", 0)
                                _manual_sync("MTE2_S", 0)
                                for slot in T.unroll(2):
                                    T.ascend_cross_core_set_flag(4, "PIPE_V", 8 + slot)
                                v_head0 = T.if_then_else(use_sections, head_base_sec + v_pf_h, kv_head * groups + v_pf_h)
                                row_begin0 = (q_lo + v_pf_q) * block_q + _sid * vec_q
                                T.copy(LSE[bz, v_head0, row_begin0:row_begin0 + vec_q, :], lse_ub[:vec_q, :])
                                T.copy(Delta[bz, v_head0, row_begin0:row_begin0 + vec_q], delta_ub[:vec_q])
                                T.ascend_set_flag("MTE2_V", 0)
                                v_pf_q = v_pf_q + 1
                                if v_pf_q == q_count:
                                    v_pf_q = 0
                                    v_pf_h = v_pf_h + 1
                            for step in range(total_local + 1):
                                with T.Cube():
                                    if step + 1 < total_local:
                                        next_qslot = (step + 1) % 4
                                        pf_head = T.if_then_else(use_sections, head_base_sec + c_pf_h, kv_head * groups + c_pf_h)
                                        pf_qi = q_lo + c_pf_q
                                        T.ascend_wait_flag("MTE1_MTE2", next_qslot)
                                        T.copy(Q[bz, pf_head, pf_qi*block_q:(pf_qi+1)*block_q, :], q_l1[next_qslot, :, :])
                                        T.ascend_set_flag("MTE2_MTE1", next_qslot)
                                        T.copy(dO[bz, pf_head, pf_qi*block_q:(pf_qi+1)*block_q, :], do_l1[next_qslot, :, :])
                                        T.ascend_set_flag("MTE2_MTE1", 4 + next_qslot)
                                        c_pf_q = c_pf_q + 1
                                        if c_pf_q == q_count:
                                            c_pf_q = 0
                                            c_pf_h = c_pf_h + 1
                                    if step < total_local:
                                        slot = step % 2
                                        qslot = step % 4
                                        T.ascend_wait_flag("MTE2_MTE1", qslot)
                                        if head_dim <= reduction_chunk:
                                            T.ascend_wait_flag("M_MTE1", 0)
                                            T.copy(q_l1[qslot, :, :head_dim], a_l0[0, :block_q, :head_dim])
                                            T.copy(k_l1[:, :head_dim], b_l0[0, :block_k, :head_dim])
                                            _manual_sync("MTE1_M", 0)
                                            T.ascend_wait_flag("FIX_M", 0)
                                            T.gemm(a_l0[0, :block_q, :head_dim], b_l0[0, :block_k, :head_dim], qk_c, transpose_B=True, clear_accum=True)
                                            T.ascend_set_flag("M_MTE1", 0)
                                        else:
                                            T.ascend_wait_flag("FIX_M", 0)
                                            for dc_off, dc_len in d_chunks:
                                                T.ascend_wait_flag("M_MTE1", 0)
                                                T.copy(q_l1[qslot, :, dc_off:dc_off + dc_len], a_l0[0, :block_q, :dc_len])
                                                T.copy(k_l1[:, dc_off:dc_off + dc_len], b_l0[0, :block_k, :dc_len])
                                                _manual_sync("MTE1_M", 0)
                                                T.gemm(a_l0[0, :block_q, :dc_len], b_l0[0, :block_k, :dc_len], qk_c, transpose_B=True, clear_accum=(dc_off == 0))
                                                T.ascend_set_flag("M_MTE1", 0)
                                        _manual_sync("M_FIX", 0)
                                        _manual_pair_wait("PIPE_FIX", 8 + slot)
                                        T.dual_copy(qk_c, qk_ub[slot, :, :])
                                        _manual_pair_set("PIPE_FIX", slot)
                                        T.ascend_set_flag("FIX_M", 0)
                                        T.ascend_wait_flag("MTE2_MTE1", 4 + qslot)
                                        if head_dim <= reduction_chunk:
                                            T.ascend_wait_flag("M_MTE1", 1)
                                            T.copy(do_l1[qslot, :, :head_dim], a_l0[1, :block_q, :head_dim])
                                            T.copy(v_l1[:, :head_dim], b_l0[1, :block_k, :head_dim])
                                            _manual_sync("MTE1_M", 1)
                                            T.ascend_wait_flag("FIX_M", 3)
                                            T.gemm(a_l0[1, :block_q, :head_dim], b_l0[1, :block_k, :head_dim], dp_c, transpose_B=True, clear_accum=True)
                                            T.ascend_set_flag("M_MTE1", 1)
                                        else:
                                            T.ascend_wait_flag("FIX_M", 3)
                                            for dc_off, dc_len in d_chunks:
                                                T.ascend_wait_flag("M_MTE1", 1)
                                                T.copy(do_l1[qslot, :, dc_off:dc_off + dc_len], a_l0[1, :block_q, :dc_len])
                                                T.copy(v_l1[:, dc_off:dc_off + dc_len], b_l0[1, :block_k, :dc_len])
                                                _manual_sync("MTE1_M", 1)
                                                T.gemm(a_l0[1, :block_q, :dc_len], b_l0[1, :block_k, :dc_len], dp_c, transpose_B=True, clear_accum=(dc_off == 0))
                                                T.ascend_set_flag("M_MTE1", 1)
                                        _manual_sync("M_FIX", 3)
                                        T.dual_copy(dp_c, dp_ub[slot, :, :])
                                        _manual_pair_set("PIPE_FIX", 2 + slot)
                                        T.ascend_set_flag("FIX_M", 3)
                                    if step > 0:
                                        prev = (step - 1) % 2
                                        prev_qslot = (step - 1) % 4
                                        old_head = T.if_then_else(use_sections, head_base_sec + c_old_h, kv_head * groups + c_old_h)
                                        old_qi = q_lo + c_old_q
                                        clear = (step == 1)
                                        T.ascend_wait_flag("M_MTE1", 0)
                                        T.copy(do_l1[prev_qslot, :, :], b_l0[0, :head_dim, :block_q], transpose=True)
                                        _manual_pair_wait("PIPE_MTE1", 4 + prev)
                                        T.copy(p_l1[prev, :, :], a_l0[0, :block_k, :block_q], transpose=True)
                                        _manual_sync("MTE1_M", 0)
                                        T.gemm(a_l0[0, :block_k, :block_q], b_l0[0, :head_dim, :block_q], dv_c, transpose_B=True, clear_accum=clear)
                                        T.ascend_set_flag("M_MTE1", 0)
                                        if step == total_local:
                                            _manual_sync("M_FIX", 2)
                                            T.set_atomic("add", "float32")
                                            T.copy(dv_c, dV[bz, kv_head, k_start:k_start + block_k, :])
                                            T.set_atomic_none()
                                        T.ascend_wait_flag("M_MTE1", 1)
                                        T.copy(q_l1[prev_qslot, :, :], b_l0[1, :head_dim, :block_q], transpose=True)
                                        _manual_pair_wait("PIPE_MTE1", 6 + prev)
                                        T.copy(ds_l1[prev, :, :], a_l0[1, :block_k, :block_q], transpose=True)
                                        T.ascend_set_flag("MTE1_MTE2", prev_qslot)
                                        _manual_sync("MTE1_M", 1)
                                        T.gemm(a_l0[1, :block_k, :block_q], b_l0[1, :head_dim, :block_q], dk_c, transpose_B=True, clear_accum=clear)
                                        T.ascend_set_flag("M_MTE1", 1)
                                        if step == total_local:
                                            _manual_sync("M_FIX", 2)
                                            T.set_atomic("add", "float32")
                                            T.copy(dk_c, dK[bz, kv_head, k_start:k_start + block_k, :])
                                            T.set_atomic_none()
                                        dq_idx = prev if dq_slots == 2 else 0
                                        dq_flag = (1 + prev) if dq_slots == 2 else 1
                                        if block_k == 128:
                                            T.ascend_wait_flag("M_MTE1", 0)
                                            T.copy(ds_l1[prev, :, :block_q], a_l0[0, :block_q, :block_q])
                                            T.copy(kt_l1[:, :block_q], b_l0[0, :head_dim, :block_q])
                                            _manual_sync("MTE1_M", 0)
                                            T.ascend_wait_flag("FIX_M", dq_flag)
                                            T.gemm(a_l0[0, :block_q, :block_q], b_l0[0, :head_dim, :block_q], dq_c[dq_idx, :, :], transpose_B=True, clear_accum=True)
                                            T.ascend_set_flag("M_MTE1", 0)
                                            T.ascend_wait_flag("M_MTE1", 1)
                                            T.copy(ds_l1[prev, :, block_q:], a_l0[1, :block_q, :block_q])
                                            T.copy(kt_l1[:, block_q:], b_l0[1, :head_dim, :block_q])
                                            _manual_sync("MTE1_M", 1)
                                            _manual_pair_set("PIPE_MTE1", 10 + prev)
                                            T.gemm(a_l0[1, :block_q, :block_q], b_l0[1, :head_dim, :block_q], dq_c[dq_idx, :, :], transpose_B=True, clear_accum=False)
                                            T.ascend_set_flag("M_MTE1", 1)
                                        else:
                                            T.ascend_wait_flag("M_MTE1", 0)
                                            T.copy(ds_l1[prev, :, :block_k], a_l0[0, :block_q, :block_k])
                                            T.copy(kt_l1[:, :block_k], b_l0[0, :head_dim, :block_k])
                                            _manual_sync("MTE1_M", 0)
                                            _manual_pair_set("PIPE_MTE1", 10 + prev)
                                            T.ascend_wait_flag("FIX_M", dq_flag)
                                            T.gemm(a_l0[0, :block_q, :block_k], b_l0[0, :head_dim, :block_k], dq_c[dq_idx, :, :], transpose_B=True, clear_accum=True)
                                            T.ascend_set_flag("M_MTE1", 0)
                                        _manual_sync("M_FIX", 1)
                                        T.set_atomic("add", "float32")
                                        T.copy(dq_c[dq_idx, :, :], dQ[bz, old_head, old_qi*block_q:(old_qi+1)*block_q, :])
                                        T.set_atomic_none()
                                        T.ascend_set_flag("FIX_M", dq_flag)
                                    c_old_h = c_cur_h
                                    c_old_q = c_cur_q
                                    c_cur_q = c_cur_q + 1
                                    if c_cur_q == q_count:
                                        c_cur_q = 0
                                        c_cur_h = c_cur_h + 1
                                with T.Vector() as _sid:
                                    if step < total_local:
                                        slot = step % 2
                                        meta_base = slot * vec_q
                                        v_qstart = (q_lo + v_cur_q) * block_q
                                        if step + 1 < total_local:
                                            next_slot = (step + 1) % 2
                                            next_base = next_slot * vec_q
                                            next_head = T.if_then_else(use_sections, head_base_sec + v_pf_h, kv_head * groups + v_pf_h)
                                            next_row = (q_lo + v_pf_q) * block_q + _sid * vec_q
                                            if step > 0:
                                                T.ascend_wait_flag("V_MTE2", next_slot)
                                            T.copy(LSE[bz, next_head, next_row:next_row + vec_q, :],
                                                   lse_ub[next_base:next_base + vec_q, :])
                                            T.copy(Delta[bz, next_head, next_row:next_row + vec_q],
                                                   delta_ub[next_base:next_base + vec_q])
                                            T.ascend_set_flag("MTE2_V", next_slot)
                                            v_pf_q = v_pf_q + 1
                                            if v_pf_q == q_count:
                                                v_pf_q = 0
                                                v_pf_h = v_pf_h + 1
                                        T.ascend_wait_flag("MTE2_V", slot)
                                        T.ascend_cross_core_wait_flag(4, "PIPE_V", slot)
                                        q_start = v_qstart
                                        fast = block_keep(ext_ub, q_start, by_kv)
                                        if block_k == 128:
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
                                                        lse_b = S.vld(lse_ub[meta_base + r, 0], "BRC_B32")
                                                        p_even = S.vexp(S.vsub(scaled_even, lse_b, full), full)
                                                        p_odd = S.vexp(S.vsub(scaled_odd, lse_b, full), full)
                                                        S.vst2(qk_ub[slot, r, 0], p_even, p_odd)
                                                        p_even_b = S.vcvt(p_even, dtype_name, full,
                                                                          round="ROUND_R", sat=False, part=0, mode="MODE_ZEROING")
                                                        p_odd_b = S.vcvt(p_odd, dtype_name, full,
                                                                         round="ROUND_R", sat=False, part=1, mode="MODE_ZEROING")
                                                        p_merged = S.vor(T.reinterpret(p_even_b, "uint16x128"),
                                                                         T.reinterpret(p_odd_b, "uint16x128"), b16)
                                                        S.vsts(p_ub[r, 0], T.reinterpret(p_merged, out_vtype),
                                                               b16, "NORM_B16")
                                            else:
                                                with T.SimdVF():
                                                    full = S.pset(32, "PAT_ALL")
                                                    b16 = S.pset(16, "PAT_VL128")
                                                    for r in range(vec_q):
                                                        score_even, score_odd = S.vld2(qk_ub[slot, r, 0], "DINTLV_B32")
                                                        scaled_even = S.vmuls(score_even, T.float32(scale), full)
                                                        scaled_odd = S.vmuls(score_odd, T.float32(scale), full)
                                                        lse_b = S.vld(lse_ub[meta_base + r, 0], "BRC_B32")
                                                        p_even = S.vexp(S.vsub(scaled_even, lse_b, full), full)
                                                        p_odd = S.vexp(S.vsub(scaled_odd, lse_b, full), full)
                                                        S.vst2(qk_ub[slot, r, 0], p_even, p_odd)
                                                        p_even_b = S.vcvt(p_even, dtype_name, full,
                                                                          round="ROUND_R", sat=False, part=0, mode="MODE_ZEROING")
                                                        p_odd_b = S.vcvt(p_odd, dtype_name, full,
                                                                         round="ROUND_R", sat=False, part=1, mode="MODE_ZEROING")
                                                        p_merged = S.vor(T.reinterpret(p_even_b, "uint16x128"),
                                                                         T.reinterpret(p_odd_b, "uint16x128"), b16)
                                                        S.vsts(p_ub[r, 0], T.reinterpret(p_merged, out_vtype),
                                                               b16, "NORM_B16")
                                        else:
                                            if fast == 0:
                                                with T.SimdVF():
                                                    full = S.pset(32, "PAT_ALL")
                                                    upper = S.vld(b0[0])
                                                    lower = S.vld(b1[0])
                                                    masked = S.vdup(T.float32(-2.0e30), "float32", full)
                                                    for r in range(vec_q):
                                                        row = q_start + _sid * vec_q + r
                                                        keep = S.pand(S.vcmps(upper, row, full, op="gt"),
                                                                      S.vcmps(lower, row, full, op="le"), full)
                                                        scaled = S.vmuls(S.vld(qk_ub[slot, r, 0]), T.float32(scale), full)
                                                        score = S.vsel(scaled, masked, keep)
                                                        lse_b = S.vld(lse_ub[meta_base + r, 0], "BRC_B32")
                                                        prob = S.vexp(S.vsub(score, lse_b, full), full)
                                                        S.vsts(qk_ub[slot, r, 0], prob, full)
                                            else:
                                                with T.SimdVF():
                                                    full = S.pset(32, "PAT_ALL")
                                                    for r in range(vec_q):
                                                        scaled = S.vmuls(S.vld(qk_ub[slot, r, 0]), T.float32(scale), full)
                                                        lse_b = S.vld(lse_ub[meta_base + r, 0], "BRC_B32")
                                                        prob = S.vexp(S.vsub(scaled, lse_b, full), full)
                                                        S.vsts(qk_ub[slot, r, 0], prob, full)
                                            T.ascend_pipe_barrier("PIPE_V")
                                            with T.SimdVF():
                                                full = S.pset(32, "PAT_ALL")
                                                b16 = S.pset(16, "PAT_VL128")
                                                for r2 in range(vec_q // 2):
                                                    pe, po = S.vld2(qk_ub[slot, r2 * 2, 0], "DINTLV_B32")
                                                    be = S.vcvt(pe, dtype_name, full, round="ROUND_R", sat=False, part=0, mode="MODE_ZEROING")
                                                    bo = S.vcvt(po, dtype_name, full, round="ROUND_R", sat=False, part=1, mode="MODE_ZEROING")
                                                    pm = S.vor(T.reinterpret(be, "uint16x128"), T.reinterpret(bo, "uint16x128"), b16)
                                                    S.vsts(p_ub[r2 * 2, 0], T.reinterpret(pm, out_vtype), b16, "NORM_B16")
                                        T.ascend_pipe_barrier("PIPE_V")
                                        T.copy(p_ub, p_nz[:vec_q, :])
                                        _manual_sync("V_MTE3", 0)
                                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 10 + slot)
                                        T.dual_copy(p_nz[:vec_q, :], p_l1[slot, :, :])
                                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4 + slot)
                                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 2 + slot)
                                        if block_k == 128:
                                            with T.SimdVF():
                                                full = S.pset(32, "PAT_ALL")
                                                b16 = S.pset(16, "PAT_VL128")
                                                for r in range(vec_q):
                                                    de, do = S.vld2(dp_ub[slot, r, 0], "DINTLV_B32")
                                                    pe, po = S.vld2(qk_ub[slot, r, 0], "DINTLV_B32")
                                                    delta = S.vld(delta_ub[meta_base + r], "BRC_B32")
                                                    se = S.vmuls(S.vmul(S.vsub(de, delta, full), pe, full), T.float32(scale), full)
                                                    so = S.vmuls(S.vmul(S.vsub(do, delta, full), po, full), T.float32(scale), full)
                                                    be = S.vcvt(se, dtype_name, full, round="ROUND_R", sat=False, part=0, mode="MODE_ZEROING")
                                                    bo = S.vcvt(so, dtype_name, full, round="ROUND_R", sat=False, part=1, mode="MODE_ZEROING")
                                                    bf = S.vor(T.reinterpret(be, "uint16x128"), T.reinterpret(bo, "uint16x128"), b16)
                                                    S.vsts(ds_ub[r, 0], T.reinterpret(bf, out_vtype), b16, "NORM_B16")
                                        else:
                                            with T.SimdVF():
                                                full = S.pset(32, "PAT_ALL")
                                                for r in range(vec_q):
                                                    dv_v = S.vld(dp_ub[slot, r, 0])
                                                    pv_v = S.vld(qk_ub[slot, r, 0])
                                                    delta = S.vld(delta_ub[meta_base + r], "BRC_B32")
                                                    sv = S.vmuls(S.vmul(S.vsub(dv_v, delta, full), pv_v, full), T.float32(scale), full)
                                                    S.vsts(dp_ub[slot, r, 0], sv, full)
                                            T.ascend_pipe_barrier("PIPE_V")
                                            with T.SimdVF():
                                                full = S.pset(32, "PAT_ALL")
                                                b16 = S.pset(16, "PAT_VL128")
                                                for r2 in range(vec_q // 2):
                                                    se, so = S.vld2(dp_ub[slot, r2 * 2, 0], "DINTLV_B32")
                                                    be = S.vcvt(se, dtype_name, full, round="ROUND_R", sat=False, part=0, mode="MODE_ZEROING")
                                                    bo = S.vcvt(so, dtype_name, full, round="ROUND_R", sat=False, part=1, mode="MODE_ZEROING")
                                                    bf = S.vor(T.reinterpret(be, "uint16x128"), T.reinterpret(bo, "uint16x128"), b16)
                                                    S.vsts(ds_ub[r2 * 2, 0], T.reinterpret(bf, out_vtype), b16, "NORM_B16")
                                        if step + 2 < total_local:
                                            T.ascend_set_flag("V_MTE2", slot)
                                        T.ascend_pipe_barrier("PIPE_V")
                                        T.copy(ds_ub, ds_nz[:vec_q, :])
                                        _manual_sync("V_MTE3", 0)
                                        T.dual_copy(ds_nz[:vec_q, :], ds_l1[slot, :, :])
                                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 6 + slot)
                                        T.ascend_cross_core_set_flag(4, "PIPE_V", 8 + slot)
                                        _manual_sync("MTE3_V", 0)
                                        v_cur_q = v_cur_q + 1
                                        if v_cur_q == q_count:
                                            v_cur_q = 0
                            with T.Cube():
                                T.ascend_wait_flag("FIX_M", 0)
                                T.ascend_wait_flag("FIX_M", 1)
                                if dq_slots == 2:
                                    T.ascend_wait_flag("FIX_M", 2)
                                T.ascend_wait_flag("FIX_M", 3)
                                for s in T.unroll(4):
                                    T.ascend_wait_flag("MTE1_MTE2", s)
                                for slot in T.unroll(2):
                                    _manual_pair_wait("PIPE_FIX", 8 + slot)
                                T.ascend_pipe_barrier("PIPE_ALL")
                            with T.Vector() as _sid:
                                for slot in T.unroll(2):
                                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 10 + slot)
                                T.ascend_pipe_barrier("PIPE_ALL")
                        else:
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
                                by_head = T.if_then_else(use_sections, head_base_sec + head, kv_head * groups + head)
                                q_begin = q_lo + T.cast(T.max(0, local_begin - head * q_count), "int32")
                                q_end = q_lo + T.cast(T.min(q_count, local_end - head * q_count), "int32")
                                count = q_end - q_begin
                                # Seed two empty slots. Every token is drained below,
                                # including the slot not used by a one-tile segment.
                                with T.Cube():
                                    T.ascend_set_flag("FIX_M", 0)
                                    T.ascend_set_flag("FIX_M", 1)
                                    T.ascend_set_flag("FIX_M", 3)
                                    for slot in T.unroll(2):
                                        T.ascend_set_flag("MTE1_MTE2", slot)
                                        _manual_pair_set("PIPE_MTE1", 10 + slot)
                                with T.Vector() as _sid:
                                    for slot in T.unroll(2):
                                        T.ascend_cross_core_set_flag(4, "PIPE_V", 8 + slot)
                                    if original_layout:
                                        row_begin = q_begin * block_q + _sid * vec_q
                                        T.copy(LSE[bz, by_head, row_begin:row_begin + vec_q, :],
                                               lse_ub[:vec_q, :])
                                        T.copy(Delta[bz, by_head, row_begin:row_begin + vec_q],
                                               delta_ub[:vec_q])
                                        T.ascend_set_flag("MTE2_V", 0)
                                # Explicit prologue/steady state/epilogue: score(i)
                                # overlaps vector(i) and gradient(i-1).
                                for step in range(count + 1):
                                    with T.Cube():
                                        if step < count:
                                            slot = step % 2
                                            qi = q_begin + step
                                            T.ascend_wait_flag("MTE1_MTE2", slot)
                                            if original_layout:
                                                if step != 0 or head == first_head:
                                                    T.copy(Q[bz, by_head, qi*block_q:(qi+1)*block_q, :], q_l1[slot, :, :])
                                                    T.ascend_set_flag("MTE2_MTE1", 0)
                                                    T.copy(dO[bz, by_head, qi*block_q:(qi+1)*block_q, :], do_l1[slot, :, :])
                                                else:
                                                    # Both tiles were enqueued in order at the previous head's tail.
                                                    T.ascend_set_flag("MTE2_MTE1", 0)
                                                T.ascend_set_flag("MTE2_MTE1", 1)
                                                T.ascend_wait_flag("MTE2_MTE1", 0)
                                            else:
                                                T.copy(Q[bz, by_head, qi*block_q:(qi+1)*block_q, :], q_l1[slot, :, :])
                                                T.copy(dO[bz, by_head, qi*block_q:(qi+1)*block_q, :], do_l1[slot, :, :])
                                                _manual_sync("MTE2_MTE1", 0)
                                            if original_layout:
                                                T.ascend_wait_flag("M_MTE1", 0)
                                                T.copy(q_l1[slot, :, :], a_l0[0, :block_q, :])
                                                T.copy(k_l1, b_l0[0, :, :])
                                                _manual_sync("MTE1_M", 0)
                                                T.ascend_wait_flag("FIX_M", 0)
                                                T.gemm(a_l0[0, :block_q, :], b_l0[0, :, :], qk_c, transpose_B=True, clear_accum=True)
                                                T.ascend_set_flag("M_MTE1", 0)
                                            else:
                                                T.ascend_wait_flag("FIX_M", 0)
                                                for dc in T.unroll(head_dim // reduction_chunk):
                                                    T.ascend_wait_flag("M_MTE1", 0)
                                                    T.copy(q_l1[slot, :, dc*reduction_chunk:(dc+1)*reduction_chunk], a_l0[0, :block_q, :reduction_chunk])
                                                    T.copy(k_l1[:, dc*reduction_chunk:(dc+1)*reduction_chunk], b_l0[0, :block_k, :reduction_chunk])
                                                    _manual_sync("MTE1_M", 0)
                                                    T.gemm(a_l0[0, :block_q, :reduction_chunk], b_l0[0, :block_k, :reduction_chunk], qk_c, transpose_B=True, clear_accum=(dc == 0))
                                                    T.ascend_set_flag("M_MTE1", 0)
                                            _manual_sync("M_FIX", 0)
                                            _manual_pair_wait("PIPE_FIX", 8 + slot)
                                            T.dual_copy(qk_c, qk_ub[slot, :, :])
                                            _manual_pair_set("PIPE_FIX", slot)
                                            T.ascend_set_flag("FIX_M", 0)
                                            if original_layout:
                                                T.ascend_wait_flag("M_MTE1", 1)
                                                T.ascend_wait_flag("MTE2_MTE1", 1)
                                                T.copy(do_l1[slot, :, :], a_l0[1, :block_q, :])
                                                T.copy(v_l1, b_l0[1, :, :])
                                                _manual_sync("MTE1_M", 1)
                                                T.ascend_wait_flag("FIX_M", 3)
                                                T.gemm(a_l0[1, :block_q, :], b_l0[1, :, :], dp_c, transpose_B=True, clear_accum=True)
                                                T.ascend_set_flag("M_MTE1", 1)
                                            else:
                                                T.ascend_wait_flag("FIX_M", 3)
                                                for dc in T.unroll(head_dim // reduction_chunk):
                                                    T.ascend_wait_flag("M_MTE1", 1)
                                                    T.copy(do_l1[slot, :, dc*reduction_chunk:(dc+1)*reduction_chunk], a_l0[1, :block_q, :reduction_chunk])
                                                    T.copy(v_l1[:, dc*reduction_chunk:(dc+1)*reduction_chunk], b_l0[1, :block_k, :reduction_chunk])
                                                    _manual_sync("MTE1_M", 1)
                                                    T.gemm(a_l0[1, :block_q, :reduction_chunk], b_l0[1, :block_k, :reduction_chunk], dp_c, transpose_B=True, clear_accum=(dc == 0))
                                                    T.ascend_set_flag("M_MTE1", 1)
                                            _manual_sync("M_FIX", 3)
                                            T.dual_copy(dp_c, dp_ub[slot, :, :])
                                            _manual_pair_set("PIPE_FIX", 2 + slot)
                                            T.ascend_set_flag("FIX_M", 3)
                                        if step > 0:
                                            prev = (step - 1) % 2
                                            old_qi = q_begin + step - 1
                                            clear = (step == 1) if head == first_head else False
                                            # P is handed off before dS, allowing dV
                                            # to start while the vector finishes dS.
                                            T.ascend_wait_flag("M_MTE1", 0)
                                            if original_layout:
                                                T.copy(do_l1[prev, :, :], b_l0[0, :head_dim, :block_q], transpose=True)
                                            _manual_pair_wait("PIPE_MTE1", 4 + prev)
                                            T.copy(p_l1[prev, :, :], a_l0[0, :, :block_q], transpose=True)
                                            if not original_layout:
                                                T.copy(do_l1[prev, :, :], b_l0[0, :head_dim, :block_q], transpose=True)
                                            _manual_sync("MTE1_M", 0)
                                            T.gemm(a_l0[0, :, :block_q], b_l0[0, :head_dim, :block_q], dv_c, transpose_B=True, clear_accum=clear)
                                            T.ascend_set_flag("M_MTE1", 0)
                                            if original_layout and step == count and head == last_head:
                                                _manual_sync("M_FIX", 2)
                                                T.set_atomic("add", "float32")
                                                T.copy(dv_c, dV[bz, kv_head, k_start:k_start + block_k, :])
                                                T.set_atomic_none()
                                            T.ascend_wait_flag("M_MTE1", 1)
                                            if original_layout:
                                                T.copy(q_l1[prev, :, :], b_l0[1, :head_dim, :block_q], transpose=True)
                                            _manual_pair_wait("PIPE_MTE1", 6 + prev)
                                            T.copy(ds_l1[prev, :, :], a_l0[1, :, :block_q], transpose=True)
                                            if not original_layout:
                                                T.copy(q_l1[prev, :, :], b_l0[1, :head_dim, :block_q], transpose=True)
                                            # Q/dO are no longer read from L1 after dK operands.
                                            # Release this slot now; dQ only reads dS/kt.
                                            # P/dS keep their separate cross-core lifetime below.
                                            T.ascend_set_flag("MTE1_MTE2", prev)
                                            _manual_sync("MTE1_M", 1)
                                            T.gemm(a_l0[1, :, :block_q], b_l0[1, :head_dim, :block_q], dk_c, transpose_B=True, clear_accum=clear)
                                            T.ascend_set_flag("M_MTE1", 1)
                                            if original_layout and step == count and head == last_head:
                                                _manual_sync("M_FIX", 2)
                                                T.set_atomic("add", "float32")
                                                T.copy(dk_c, dK[bz, kv_head, k_start:k_start + block_k, :])
                                                T.set_atomic_none()
                                            T.ascend_wait_flag("M_MTE1", 0)
                                            T.copy(ds_l1[prev, :, :block_q], a_l0[0, :block_q, :block_q])
                                            T.copy(kt_l1[:, :block_q], b_l0[0, :head_dim, :block_q])
                                            _manual_sync("MTE1_M", 0)
                                            T.ascend_wait_flag("FIX_M", 1)
                                            T.gemm(a_l0[0, :block_q, :block_q], b_l0[0, :head_dim, :block_q], dq_c[0, :, :], transpose_B=True, clear_accum=True)
                                            T.ascend_set_flag("M_MTE1", 0)
                                            T.ascend_wait_flag("M_MTE1", 1)
                                            T.copy(ds_l1[prev, :, block_q:], a_l0[1, :block_q, :block_q])
                                            T.copy(kt_l1[:, block_q:], b_l0[1, :head_dim, :block_q])
                                            _manual_sync("MTE1_M", 1)
                                            _manual_pair_set("PIPE_MTE1", 10 + prev)
                                            T.gemm(a_l0[1, :block_q, :block_q], b_l0[1, :head_dim, :block_q], dq_c[0, :, :], transpose_B=True, clear_accum=False)
                                            T.ascend_set_flag("M_MTE1", 1)
                                            _manual_sync("M_FIX", 1)
                                            T.set_atomic("add", "float32")
                                            T.copy(dq_c[0, :, :], dQ[bz, by_head, old_qi*block_q:(old_qi+1)*block_q, :])
                                            T.set_atomic_none()
                                            T.ascend_set_flag("FIX_M", 1)
                                    with T.Vector() as _sid:
                                        if step < count:
                                            slot = step % 2
                                            qi = q_begin + step
                                            meta_base = slot * vec_q if original_layout else 0
                                            if original_layout:
                                                # Queue metadata for the next tile before waiting on this tile.
                                                # The next destination is independent of the MTE3 NZ staging.
                                                if step + 1 < count:
                                                    next_slot = (step + 1) % 2
                                                    next_base = next_slot * vec_q
                                                    next_row = (qi + 1) * block_q + _sid * vec_q
                                                    if step > 0:
                                                        T.ascend_wait_flag("V_MTE2", next_slot)
                                                    T.copy(LSE[bz, by_head, next_row:next_row + vec_q, :],
                                                           lse_ub[next_base:next_base + vec_q, :])
                                                    T.copy(Delta[bz, by_head, next_row:next_row + vec_q],
                                                           delta_ub[next_base:next_base + vec_q])
                                                    T.ascend_set_flag("MTE2_V", next_slot)
                                                T.ascend_wait_flag("MTE2_V", slot)
                                            else:
                                                T.copy(LSE[bz, by_head, qi*block_q + _sid*vec_q:qi*block_q + (_sid+1)*vec_q, :], lse_ub)
                                                T.copy(Delta[bz, by_head, qi*block_q + _sid*vec_q:qi*block_q + (_sid+1)*vec_q], delta_ub)
                                                _manual_sync("MTE2_V", 0)
                                            T.ascend_cross_core_wait_flag(4, "PIPE_V", slot)
                                            q_start = qi * block_q
                                            fast = block_keep(ext_ub, q_start, by_kv)
                                            if original_layout:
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
                                                            lse_b = S.vld(lse_ub[meta_base + r, 0], "BRC_B32")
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
                                                            lse_b = S.vld(lse_ub[meta_base + r, 0], "BRC_B32")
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
                                                    upper = S.vld(b0[0])
                                                    lower = S.vld(b1[0])
                                                    masked = S.vdup(T.float32(-2.0e30), "float32", full)
                                                    for r in range(vec_q):
                                                        row = q_start + _sid * vec_q + r
                                                        keep = S.pand(S.vcmps(upper, row, full, op="gt"),
                                                                      S.vcmps(lower, row, full, op="le"), full)
                                                        raw = S.vld(qk_ub[slot, r, 0])
                                                        scaled = S.vmuls(raw, T.float32(scale), full)
                                                        score = S.vsel(scaled, masked, keep)
                                                        lse_b = S.vld(lse_ub[meta_base + r, 0], "BRC_B32")
                                                        prob = S.vexp(S.vsub(score, lse_b, full), full)
                                                        S.vsts(qk_ub[slot, r, 0], prob, full)
                                                T.ascend_pipe_barrier("PIPE_V")
                                                with T.SimtVF(threads=threads):
                                                    for i, j in T.Parallel(vec_q, block_k):
                                                        p_ub[i, j] = T.cast(qk_ub[slot, i, j], dtype)
                                            T.ascend_pipe_barrier("PIPE_V")
                                            T.copy(p_ub, p_nz[:vec_q, :])
                                            _manual_sync("V_MTE3", 0)
                                            T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 10 + slot)
                                            T.dual_copy(p_nz[:vec_q, :], p_l1[slot, :, :])
                                            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4 + slot)
                                            T.ascend_cross_core_wait_flag(4, "PIPE_V", 2 + slot)
                                            with T.SimdVF():
                                                for i, j in T.Parallel(vec_q, block_k):
                                                    dp_ub[slot, i, j] = (dp_ub[slot, i, j] - delta_ub[meta_base + i]) * qk_ub[slot, i, j] * scale
                                            # dS has the final read of this tile's row metadata.
                                            if original_layout:
                                                if step + 2 < count:
                                                    T.ascend_set_flag("V_MTE2", slot)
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
                                            if not original_layout:
                                                _manual_sync("V_MTE2", 0)
                                with T.Cube():
                                    if original_layout:
                                        if head < last_head:
                                            # MTE1's last reader of slot 0 is the dK input load.
                                            # A following head in this KV task starts at q_lo.
                                            T.ascend_wait_flag("MTE1_MTE2", 0)
                                            next_q = q_lo * block_q
                                            T.copy(Q[bz, by_head+1, next_q:next_q+block_q, :], q_l1[0, :, :])
                                            T.copy(dO[bz, by_head+1, next_q:next_q+block_q, :], do_l1[0, :, :])
                                    T.ascend_wait_flag("FIX_M", 0)
                                    T.ascend_wait_flag("FIX_M", 1)
                                    T.ascend_wait_flag("FIX_M", 3)
                                    for slot in T.unroll(2):
                                        if not original_layout or slot != 0 or head == last_head:
                                            T.ascend_wait_flag("MTE1_MTE2", slot)
                                        _manual_pair_wait("PIPE_FIX", 8 + slot)
                                with T.Vector() as _sid:
                                    if original_layout:
                                        # The next head restarts at slot 0. Its MTE2
                                        # may not overwrite metadata still read by V.
                                        _manual_sync("V_MTE2", 2)
                                    for slot in T.unroll(2):
                                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 10 + slot)
                            with T.Cube():
                                if not original_layout:
                                    _manual_sync("M_FIX", 2)
                                    T.set_atomic("add", "float32")
                                    T.copy(dv_c, dV[bz, kv_head, k_start:k_start + block_k, :])
                                    T.copy(dk_c, dK[bz, kv_head, k_start:k_start + block_k, :])
                                    T.set_atomic_none()
                                T.ascend_pipe_barrier("PIPE_ALL")
                            with T.Vector() as _sid:
                                T.ascend_pipe_barrier("PIPE_ALL")

            with T.Cube():
                T.ascend_wait_flag("M_MTE1", 0)
                T.ascend_wait_flag("M_MTE1", 1)

    return flashmask_prefill_bwd
