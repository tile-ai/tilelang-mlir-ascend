# Windowed TopK: stage one

Adapted from [TileOPs PR #81](https://github.com/yyttt6/TileOPs/pull/81),
source `22d5fe9cabc1cd5799fefad4efbd08b44395ed66`.

This first independently usable stage provides input preparation and exact
window-aware FP32 ordering keys. It does not yet expose a TopK selection op.
The kernel follows the existing sampling key conversion pattern and uses
NPUIR Developer mode. No TileOPs package or second-stage module is required.

```python
from examples.topk_select import prepare_topk_inputs

# scores: float32[B,Q,N,G]; starts/ends: int32[B,Q], on the same device.
prepared = prepare_topk_inputs(scores, starts, ends, top_k=1024)
keys = prepared.ordered_keys()  # NPU int64[B*Q*G,N]
```

Rows use B,Q,G order. Windows are half-open and shared across groups. Reversed
windows are empty; bounds outside [0,N] are rejected. Window validation currently
synchronizes on NPU. Invalid keys are -1, below all valid score keys. NaNs rank
first, infinities retain their order, and signed zeros have the same key.
Preparation preserves input bits and owns its normalized tensors. The per-row
`limits` count is min(K, max(end-start, 0)). Zero batch/query/group axes are legal.

Set `TILELANG_ASCEND_MODE=Developer` before importing TileLang, then run:

```bash
python -m pytest examples/topk_select/test_prepare.py -q
```

CPU contract tests do not need TileLang or an NPU. Device tests skip only when
hardware is absent; compilation/runtime failures remain failures. NPU compilation,
execution and performance have not been validated on the development host.

## Two-PR delivery plan

1. This PR: input/window contracts, exact ordering keys, independent tests.
2. After the first PR merges: selection and index output, public TopK dispatch,
   resident/streaming adaptations and the source boundary regressions. Rebase
   onto the merged main before the second push so its PR contains only stage two.

Each PR must stay below 1000 changed lines, counting additions plus deletions.
The second stage has not been pushed. The source's hardware timing receipts
do not validate either NPUIR stage.
