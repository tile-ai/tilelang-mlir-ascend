---
id: family/attention
layer: family
target: [all]
kind: playbook
status: active
---

# Attention Family Playbook

Covers Flash Prefill Forward, Flash Prefill Backward, GQA/MQA, Split-KV Decode, and causal, sliding-window, prefix, or sparse mask variants.

## 1. Algorithmic Architecture Selection

| Variant | Recommended Loop Organization | Primary Bottleneck | Key Algorithmic Lever |
| --- | --- | --- | --- |
| **Prefill Forward** | Outer `Q` tile resident in on-chip accumulators; inner loop streams `K`/`V` tiles with online softmax (`m`, `l`, `O` in `FP32`) | Matrix throughput at long `seq_len`; softmax/vector ratio at small tiles | Skip fully masked `K/V` blocks before loading; overlap `QK^T` and `PV` across pipeline stages |
| **Prefill Backward** | Outer `K/V` tile with resident `dK/dV` accumulators (`KV-outer`); inner loop streams `Q/dO` and writes `dQ` via atomic add or deterministic split buffer | Accumulator pressure + `dQ` writeback contention + `P`/`dS` recomputation | Keep `dK/dV` resident on-chip instead of atomic-updating GM per tile; order `dQ` updates to minimize atomic hotspots |
| **GQA / MQA** | Share `K/V` loads across grouped `Q` heads (`g = H_q / H_kv`) | Memory bandwidth for `K/V` (especially in decode) | Pack grouped `Q` heads into the same matrix M-tile when `seq_q` is small; avoid `Q-outer` backward traversal that multiplies `K/V` traffic by `g` |
| **Decode (Small `seq_q`)** | Split-KV across compute units + single fused reduction epilogue | Off-chip `K/V` bandwidth + low CTA occupancy at small batch | Tune split count to fill compute units evenly (`B * H_kv * splits` aligned to core count) without blowing up partial-reduction workspace traffic |

## 2. Common Pitfalls & Full-Matrix Generalization

1. **Mask & dynamic-shape edge cases**: Always test fully masked/empty rows (guard `exp(-inf)` and `0 / 0` normalization), non-aligned `seq_q`/`seq_k` tails, and in-place mutation of block-mask / page-table tensors to verify metadata cache invalidation.
2. **Head-dimension scaling**: Do not fall back to tiny scalar tiles for non-`D128` head dimensions; partition into tiered fast paths (e.g., `D <= 128` vs. `D = 160/192/256`) after re-checking on-chip memory budgets.
3. **Barrier safety in fused decode**: Any kernel using a cross-core global barrier must never launch a grid larger than the device's concurrent physical compute units, or it will deadlock.
4. **Known algorithmic dead ends to verify before investing**:
   - Dropping resident `dK/dV` accumulators in backward to chase larger tiles usually backfires from per-tile atomic traffic.
   - `Q-outer` backward traversal under high GQA ratios inflates `K/V` off-chip reads proportionally to group size.
   - Over-packing `Q` tiles in decode can double split-KV workspace writes without lowering `K/V` reads.
