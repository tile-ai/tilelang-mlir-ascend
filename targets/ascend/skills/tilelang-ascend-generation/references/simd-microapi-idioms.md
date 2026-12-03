# Ascend 256B `SimdVF` & DMA Authoring Idioms

Use these minimal TileLang-Ascend patterns as the **default starting point** for dense contiguous Vector workloads on Ascend 950 instead of falling back to GPU-style `T.SimtVF` + `asc_shfl_xor` + scalar GM reads.

All APIs below (`from tilelang.ascend.language import simd as S`) are verified against the flagship kernels in `targets/ascend/examples/attention/prefill_fwd_dense.py` and `prefill_bwd_dense.py`. Always verify any additional intrinsics against the task's bound TileLang checkout.

## Why Not `SimtVF`-Only?

| Pattern | Hardware Path | Typical Failure Mode |
| --- | --- | --- |
| **Anti-pattern**: `with T.SimtVF(threads=...)` + `T.get_thread_binding()` + scalar `GM[...]` reads + `asc_shfl_xor` | Per-lane scalar/SIMT execution + uncoalesced GM traffic | Wastes 256B Vector throughput and DMA bandwidth (e.g. `< 10%` BWU / `< 5%` Vector peak on dense `128×128` UB states). |
| **Default**: `T.copy` (GM↔UB DMA) + `with T.SimdVF():` + 256B `S.vld`/`S.vsts`/`S.vmul`/`S.vmadd` | Hardware MTE2/MTE3 DMA + full 256B SIMD vector width (`VL = 64` FP32 lanes) | Full contiguous DMA bursts, zero thread-collective shuffles, compiler/hardware pipelining enabled. |

---

## Idiom 1: Contiguous DMA (`T.copy`) + 256B `SimdVF` Elementwise / Cast

Stage inputs into UB (`T.alloc_shared`) with `T.copy`, compute in 64-element FP32 vectors (`256 B`), and write back via `T.copy`:

```python
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

VL = 64  # 64 x FP32 = 256B full Ascend 950 SIMD vector width

# Inside T.Kernel(...)
x_ub = T.alloc_shared((ROWS, COLS), "float32")
y_ub = T.alloc_shared((ROWS, COLS), "bfloat16")  # or "float16" / "float32"

T.copy(X[b, 0:ROWS, 0:COLS], x_ub)
with T.SimdVF():
    full = S.pset(32, "PAT_ALL")
    for r in range(ROWS):
        for c in range(0, COLS, VL):
            v = S.vld(x_ub[r, c], "NORM")
            scaled = S.vmuls(v, T.float32(scale), full)
            # FP32 store: S.vsts(out_fp32[r, c], scaled, full, "NORM_B32")
            # Packed BF16/FP16 store:
            S.vsts(y_ub[r, c], S.vcvt(scaled, "bfloat16", full), full, "PK_B32")
T.copy(y_ub, Y[b, 0:ROWS, 0:COLS])
```

- When reading back a UB address written earlier inside the **same** `T.SimdVF()`, insert `S.mem_bar("VST_VLD")` between the store and the subsequent load.

---

## Idiom 2: Columnwise Vector Reduction (Zero `asc_shfl_xor`)

When reducing along the row axis (`K` / `T`) across `COLS` independent output columns (where `COLS` is a multiple of `VL = 64`, e.g. `128`), keep vector accumulators in registers with `S.alloc_local((1,), "float32")` and unroll 2–4× to hide pipeline latency:

```python
with T.SimdVF():
    full = S.pset(32, "PAT_ALL")
    z = S.vdup(T.float32(0.0), "float32", full)
    acc0 = S.alloc_local((1,), "float32")
    acc1 = S.alloc_local((1,), "float32")
    acc0[0] = z
    acc1[0] = z
    for k in range(0, K_DIM, 2):
        acc0[0] = S.vadd(acc0[0], S.vld(buf_ub[k, 0], "NORM"), full)
        acc1[0] = S.vadd(acc1[0], S.vld(buf_ub[k + 1, 0], "NORM"), full)
    total = S.vadd(acc0[0], acc1[0], full)
    S.vsts(out_ub[0], total, full, "NORM_B32")
```

- Notice: for `vmax` / `vadd` / `vexpdif` reductions across a column dimension (such as transposed attention scores or `k^T @ S` state contractions), each lane independently reduces its own column—no warp shuffle or cross-lane collective is needed.

---

## Idiom 3: Broadcast-Scalar Scale, Fused `S.vmadd`, and UB-Resident State Update

For recurrent state / SSM / linear-attention / online-softmax updates of shape `[DK, DV]` (e.g. `128×128` FP32 = `64 KiB`, fitting directly in UB), broadcast per-row scalars (`exp(g[r])`, `k[r]`, `q[r]`, `alpha[r]`) via `"BRC_B32"` across full 256B `DV` strips:

```python
# Stage state_ub[DK, DV], decay_ub[DK], k_ub[DK], delta_ub[DV] into UB via T.copy first.
with T.SimdVF():
    full = S.pset(32, "PAT_ALL")
    z = S.vdup(T.float32(0.0), "float32", full)
    pred0 = S.alloc_local((1,), "float32")
    pred1 = S.alloc_local((1,), "float32")
    pred0[0] = z
    pred1[0] = z
    # Pass 1: decay state in UB and compute pred[0:128] = sum_r (state[r, :] * k[r])
    for r in range(DK):
        g_b = S.vld(decay_ub[r], "BRC_B32")   # broadcast 1 FP32 -> 64 lanes
        k_b = S.vld(k_ub[r], "BRC_B32")
        s0 = S.vmul(S.vld(state_ub[r, 0], "NORM"), g_b, full)
        s1 = S.vmul(S.vld(state_ub[r, VL], "NORM"), g_b, full)
        S.vsts(state_ub[r, 0], s0, full, "NORM_B32")
        S.vsts(state_ub[r, VL], s1, full, "NORM_B32")
        pred0[0] = S.vadd(pred0[0], S.vmul(s0, k_b, full), full)
        pred1[0] = S.vadd(pred1[0], S.vmul(s1, k_b, full), full)
    S.mem_bar("VST_VLD")

    # Pass 2 (fused rescale/accumulate pattern via in-place S.vmadd: acc = acc * a + cur):
    # acc_v[0] = S.vld(accum_ub[r, 0], "NORM")
    # S.vmadd(acc_v[0], alpha_b, cur_v, full)
    # S.vsts(accum_ub[r, 0], acc_v[0], full, "NORM_B32")
```

- Keep `exp` / `ln` / `vdiv` / `vsel` masked safely on non-full tails or empty rows using `S.vcmps(..., op="gt")` + `S.vsel(valid_v, fallback_v, mask)` (see `prefill_fwd_dense.py`).

---

## Idiom 4: Isolate Irregular Indexing as a Tiny `SimtVF` Before Dense `SimdVF`

When inputs require scattered / indirect GM addressing (paged KV tables, ragged indices, sparse gather):

1. Use a **minimal** `T.SimtVF` stage (or supported indexed DMA) **only** to gather/pack into a contiguous UB buffer.
2. Run all subsequent math, reductions, and epilogues in **256B `T.SimdVF`** (or **Cube `T.gemm`**) on that contiguous buffer.
3. Never let one irregular index calculation drag the entire dense arithmetic loop into `T.SimtVF`.
