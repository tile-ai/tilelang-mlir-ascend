# TileLang Harness Core Knowledge Base

Target-agnostic foundations, algorithmic operator-family playbooks, and card templates shared across all backends. Hardware-specific micro-architecture patterns and falsified directions live under `targets/<target>/knowledge/`.

Query this index and any active target's knowledge pack together via `tilelang-harness kb --target <target> --query "<topic>"`.

## Foundations

| Card | Scope | When to Read |
| --- | --- | --- |
| [foundations/eval-invariants.md](foundations/eval-invariants.md) | `all` | Always — non-negotiable accuracy, sentinel, cache-invalidation, and timing invariants |
| [foundations/roofline-workflow.md](foundations/roofline-workflow.md) | `all` | Before editing — compute vs. memory ceiling framing and falsification-first iteration |
| [foundations/shape-regimes.md](foundations/shape-regimes.md) | `all` | Before freezing `spec.json` — splitting shape regimes, project vs. group organization, and timing metric choice |
| [foundations/tiling-and-memory.md](foundations/tiling-and-memory.md) | `all` | When choosing schedules, loop order, multi-buffering, and on-chip memory budgets |

## Operator Families

| Playbook | Scope | Covers |
| --- | --- | --- |
| [families/attention/PLAYBOOK.md](families/attention/PLAYBOOK.md) | `all` | Flash Prefill Fwd/Bwd, GQA/MQA, Split-KV Decode, causal/window/prefix/sparse masks |
| [families/gemm/PLAYBOOK.md](families/gemm/PLAYBOOK.md) | `all` | GEMM, Batched GEMM (BMM), quantized mixed-precision GEMM (W4A8 / W4A16 / FP8) |
| [families/conv/PLAYBOOK.md](families/conv/PLAYBOOK.md) | `all` | Grouped 1D/ND convolution, implicit GEMM lowering, strided/dilated unfold |
| [families/reduction-norm/PLAYBOOK.md](families/reduction-norm/PLAYBOOK.md) | `all` | Softmax, RMSNorm, LayerNorm, TopK, and fused normalization epilogues |

## Templates (for `tilelang-distill`)

- [templates/pattern-card.md](templates/pattern-card.md) — Verified optimization pattern with measured delta and boundary conditions.
- [templates/falsified-card.md](templates/falsified-card.md) — Disproven direction with quantitative failure mechanism.
- [templates/family-playbook.md](templates/family-playbook.md) — New operator-family playbook scaffold.
