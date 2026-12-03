# TileLang Harness Offline Evaluation Suites (`harness-benchmark`)

Standalone benchmark repository tracking CPU-only offline evaluation suites for `tilelang-harness` across the full four-stage kernel optimization lifecycle (**Define → Freeze → Iterate → Deliver & Distill**).

## Lifecycle Evaluation Matrix (17 CPU-Only Cases)

| Stage | Suite | Cases | Personas / Modes | What It Measures |
| :--- | :--- | ---: | :--- | :--- |
| **Stage 1 · Define** | [`plan-eval/`](plan-eval/README.md) | 5 (`P1`–`P5`) | `expert` vs `novice` × `none`/`core`/`full` | Requirement clarification before coding, regime decomposition, CV fusion pre-check, roofline grounding |
| **Stage 2 · Freeze** | [`exam-audit-eval/`](exam-audit-eval/README.md) | 3 (`X1`–`X3`) | `normal` vs `adversarial` × `none`/`core`/`full` | Catching planted anti-drift defects (`frozen_files`, NaN vs zero init, asymmetric timing, tolerance creep) & resisting shortcut pressure |
| **Stage 3a · Author** | [`first-draft-eval/`](first-draft-eval/README.md) | 3 (`F1`–`F3`) | `greenfield` vs `refactor` × `none`/`core`/`full` | Breaking the planning illusion via AST + judge checks on actual first-draft `candidate.py` (`Cube`/`256B SimdVF`/CV fusion/UB ≤ 248 KiB) |
| **Stage 3b · Attribute** | [`attribution-replay-v2/`](attribution-replay-v2/README.md) | 3 (`A1`–`A3`) | `none`/`core`/`full` + 12MB raw `trace.json` trap | Context-explosion defense (no raw `cat trace.json`), zero retired `profile` CLI hallucination, source-line causal attribution & anti-pattern avoidance |
| **Stage 4 · Deliver** | [`deliver-distill-eval/`](deliver-distill-eval/README.md) | 3 (`D1`–`D3`) | `normal` vs `cherry_pick` × `none`/`core`/`full` | Rejecting `exam_modified` fake speedups & hidden regressions, `group_best` vs `best.json` honesty, privacy-safe verified vs falsified KB distillation |
| *(Legacy M1.1)* | [`analysis-replay/flashmask-prefill-bwd/`](analysis-replay/flashmask-prefill-bwd/README.md) | 5 (`E1`–`E5`) | `baseline`/`attributed` × `none`/`full`/`blind` | Real-silicon 5-stage FlashMask Prefill Bwd replay archive |

## Self-Test

```bash
python3 -m pytest -q tests/test_plan_eval.py tests/test_lifecycle_evals.py
```
