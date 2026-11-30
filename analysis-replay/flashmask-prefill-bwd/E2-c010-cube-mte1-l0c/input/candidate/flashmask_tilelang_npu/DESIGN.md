# DESIGN: flashmask_tilelang_npu (Ascend 950 / dav-3510, target="ascend")

English comments in code. Layout mirrors `flashmask_tilelang_910b`.

## 1. Operator

`flashmask_attention(query, key, value, startend_row_indices, *, causal, softmax_scale, block_m, block_n)`

- BSHD layout. `query [B, Sq, Hq, D]`, `key/value [B, Sk, Hkv, D]`, GQA `Hq = G * Hkv`.
- Mask is key-major `startend_row_indices [B, Hm, Sk, Dm]`, int32, `Hm in (1, Hkv)`.
- Allowed-position semantics (identical to `flashmask_tilelang_910b`):
  - D=1 causal: keep `q_i < b0`.
  - D=2 causal: keep `q_i < b0 or q_i >= b1`, plus `k <= q + (Sk - Sq)`.
  - D=2 noncausal: keep `q_i < b0 and q_i >= b1`.
  - D=4 noncausal: NOT( in[b0,b1) or in[b2,b3) ).
- Outputs: `out [B, Sq, Hq, D]` (dtype), `lse [B, Hq, Sq]` (float32) for backward recompute.

## 2. File layout

- `kernels.py` — forward kernel `get_forward_kernel` (mixed Cube/Vector, dav-3510).
- `backward.py` — `get_backward_kernel` (one kernel, fast + mask compilations) and
  `get_delta_kernel` (dead on this backend: its Bisheng binary fails to load, so the
  interface keeps the delta reduction in torch).
- `block_metadata.py` — host torch extrema reduction `compute_block_metadata`
  (`[B, Hm, Dm, Sk]` bound-major -> `[B, Hm, Skb, Dm, 2]` (max, min)).
- `interface.py` — host validation, tile planning (`_mask_plan` fast/mask/bwd spans),
  autograd Function `_FlashMaskAttention`.
- `BACKEND_BUG_NOTES.md` — compiler issues found on this toolchain.
- Reference golden lives in the repo-root `flashmask_reference.py` (shared by all
  backends), unlike 910B which carries its own `reference.py`.

## 3. Programming model (dav-3510, per `tilelang/examples/ascend/flash_attention`)

- `@tilelang.jit(target="ascend", out_idx=[...])`, `T.MixedKernel(block_num, sids=n)`.
- Forward fast kernel: `block_m=128` split into two 64-row AIV halves (`split_vec`,
  `vec_m = block_m // 2`, `sids=2`); SIMD softmax via `T.SimdVF` (vld2 DINTLV scores,
  vexpdif, vcvt part0/1, vor, vsstb compact-NZ P), explicit `T.Stage` schedule ported
  from the official `kv_manual` vector `[0,1,1,1,3,5,6,3,6,6,6,7,7]`.
- Masked kernel: one AIV (`sids=1`), full-tile UB buffers, `T.serial` K loop, keep-mask
  arithmetic with `T.reducer` softmax (the select-in-reducer `T.if_then_else` is
  miscompiled on this toolchain; keep is computed as its own SimtVF).
- The online-softmax resume contract: the fast kernel ignores PrevO/PrevLSE (init
  `m=-1e30, l=1, o=0`); the masked kernel resumes from them. Two kernels always
  launch (fast then mask); empty ranges iterate nothing — no host `.item()` sync.
- Device-side range iteration only: `KRange`/`QRange` spans are read from GM; dead
  tiles are exact no-ops. Never special-case "dense" as a host-side choice.

## 4. Tile planning (interface)

- `mask_m/mask_n` clamp to `_BWD_BLOCK = 64` (the masked kernel does not compile above
  64x64 on this toolchain).
- Fast forward tile `_FAST_FWD_TILE` (env `FLASHMASK_FAST_TILE`, default 128,128):
  taken when the head dim fits the SIMD path (`head_dim <= 128`, see §5) and the padded
  shapes divide; coarse fast tiles that are only partly visible fall back to fine mask
  tiles via the cached `cover` plan.
- Backward: `fast_bq = 128` (fp16/bf16, D=64, seq_q % 128 == 0); `fast_bk = 128` when
  also `seq_k % 128 == 0`. The 128-row plan pairs adjacent 64-K tiles; mixed tiles go
  to the mask kernel. Cache key includes both tile sizes.
- GQA-flat backward: one block per KV head loads K/V/K^T once and accumulates dK/dV
  across the group (`for head in range(groups)` device loop); fast path plain-copies
  dK/dV once per KV tile, mask path atomic-adds.

## 5. Head-dim support

- The SIMD fast path is validated for `head_dim == 64` (D=64 benchmarks) and mirrors
  `examples/ascend/flash_attention/core.py`, which is hardwired to `head_dim == 128`
  with `block 128x128` (`ROWS = 64` per AIV). The 64-row query tile must NOT be
  M-split to 32 rows per AIV at D=128 — that configuration produced wrong results
  (L0C dual-destination drain mismatch); fast tiles are therefore 128x128 at D=128.
- Backward keeps `head_dim == 64` for the 128-wide staged shared-L0 tiles; D=128
  backward runs the 64-wide tile plan.

## 6. Numerics

- Online softmax: `m` init `-1e30` (finite), `l` init `1.0`; empty K range yields
  `lse = -1e30`, `out = 0`. LSE epilogue is a SimtVF (`log(l)+m`, `O/l`, `l==0` guard).
- `T.if_then_else` must stay outside reducer loops (select-in-reducer miscompile).
- dQ is fp32 atomic (`T.set_atomic("add", "float32")` + `T.copy`); dK/dV on the fast
  path are plain overwrite (ranges are disjoint between the two launches).
- Accumulators written once per outer iteration (`dk_c`/`dv_c`) must stay version 1
  across the Q pipeline and the head loop, or the running sum is swapped away.

## 7. Known compiler constraints (see BACKEND_BUG_NOTES.md)

- GM->L1 `T.copy` stride must bind the uint8 overload (codegen fix landed in the
  installed `.so`); do not "fix" the UB-side cast.
- `T.dual_copy` L0C->UB is hardware dual-destination; dav-950 does not support dtype
  conversion on that path (fp32 L0C must land in fp32 UB).
- No ascend `AtomicAddImpl`: use `T.set_atomic` + `T.copy` + `T.set_atomic_none()`.
- A SimdVF local named `half` shadows the C++ `half` type; use `vl32`.
- `verify_buffer_init` warns `p_ub read before initialization` on vsts-only stores —
  false positive when `vsstb`/`vsts` are in the device kernel.

## 8. Performance notes (S=8192, bf16, vs `npu_fusion_attention`)

- D=64 GQA-4: dense fwd+bwd 2.479 ms, 75%-empty fwd+bwd 1.427 ms (fused 1.988 ms).
- D=128 wgov4 (this package's weak spot): flashmask fwd ~28 ms vs fused dense ~3.2 ms
  at S=8192, scaling ~linearly to 1730 ms vs 272 ms at S=65536. Structural levers
  (mirroring the 910B performance pass): D=128 fast-tile SIMD path, separate
  dq/dkdv backward kernels without atomics, larger persistent tiles.