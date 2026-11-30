# Operator Harness Offline Replay Benchmarks (`harness-benchmark`)

Standalone orphan branch tracking real-silicon offline replay evaluation suites for `tilelang-mlir-ascend` Operator Harness (`harness` branch), kept separate from the main product code history so large profiling traces and historical checkpoints never bloat code PRs.

## Suites

- [`analysis-replay/flashmask-prefill-bwd/`](analysis-replay/flashmask-prefill-bwd/README.md): M1.1 5-stage Ascend 950DT read-only `analysis` replay suite (`E1 (C000)` -> `E5 (C036)`, grounded against the `98.5%` MFU `C037` reference) with orthogonal `baseline|attributed` × `none|full|blind` sandbox exporter (`export_view.py`) and LLM-as-Judge template (`JUDGE_PROMPT.md`).

## Quick Usage

```bash
# Export closed-book baseline (uninstrumented) vs attributed (mark_stamp + InstrTimeline) sandboxes
python3 analysis-replay/flashmask-prefill-bwd/export_view.py \
  --case E4 --profile baseline --install-skills blind \
  --harness-repo ../tilelang-mlir-ascend --out /tmp/eval_e4_baseline_blind

python3 analysis-replay/flashmask-prefill-bwd/export_view.py \
  --case E4 --profile attributed --install-skills blind \
  --harness-repo ../tilelang-mlir-ascend --out /tmp/eval_e4_attributed_blind
```

## Self-Test

```bash
python3 -m pytest -q
```
