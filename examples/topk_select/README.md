# Exact windowed TopK on Ascend NPUIR

Adapted from [TileOPs PR #81](https://github.com/yyttt6/TileOPs/pull/81),
source `22d5fe9cabc1cd5799fefad4efbd08b44395ed66`.

The standalone operator accepts FP32 scores and int32 per-query window bounds.
It uses NPUIR Developer mode and has no TileOPs registry dependency.
Input preparation and the optional ordering-key API remain independently usable.

```python
from examples.topk_select import TopKSelectFwdOp, prepare_topk_inputs

# scores: float32[B,Q,N,G]; starts/ends: int32[B,Q], on the same device.
indices = TopKSelectFwdOp(top_k=1024)(scores, starts, ends)  # int32[B,Q,G,1024]
prepared = prepare_topk_inputs(scores, starts, ends, top_k=1024)
keys = prepared.ordered_keys()  # Optional int64[B*Q*G,N] ordering keys.
```

Rows use B,Q,G order. Windows are half-open and shared across groups. Reversed
windows are empty; bounds outside [0,N] are rejected. Window validation currently
synchronizes on NPU. Invalid keys are -1, below all valid score keys. NaNs rank
first, infinities retain their order, and signed zeros have the same key.
Preparation preserves input bits and owns its normalized tensors. The per-row
`limits` count is min(K, max(end-start, 0)). Zero batch/query/group axes are legal.
Selection returns absolute indices, pads short windows with N, and resolves
full-key ties using the lowest absolute indices. Output order is unspecified;
the selected set is deterministic. Neither scores nor bounds are modified.

## Selection paths

| Source PR file | NPUIR adaptation |
| --- | --- |
| `radix_select.py` | Four exact byte-histogram rounds with int32 counts; grouped/large-row fallback. |
| `simd_select.py` | Keep normalized row keys in UB when the workspace estimate fits 96 KiB. |
| `streaming_select.py` | Scan bounded tiles with a partial final tile; emit disjoint accepted ranges before refining the next byte. |
| `topk_select.py` | Public callable and resident/streaming/general dispatch. |
| `test_topk_select_ascend.py` | Standalone `test_topk_select.py` with source boundaries and forced-plan checks. |

Auto dispatch prefers resident rows, then streaming for single-group long rows,
then the general selector. Pass `implementation="resident"`, `"streaming"`, or
`"radix"` to force a plan; invalid resident/streaming plans raise `ValueError`.

CANN 8.5.0 CI exposed incorrect results for the selector's full-tile path:
N=16384 returned only padding with tiles of 512 or 1024, while tile 1056
returned the correct indices. Streaming/general plans now choose the first
32-aligned size from 1024 through 1184 that does not divide N. These candidates'
least common multiple exceeds the supported int32 row length, so a partial
final tile always exists. Resident buffers likewise include an unused padded
tail. Selection disables automatic multi-buffering, matching the successful
device control. The precise backend pass responsible remains unidentified;
this is an operator workaround, not a compiler fix.

The original `SimdVF/dhistv2` and SIMT atomics are replaced with NPUIR scalar
histogram updates and vector buffer initialization. Exact FP32 ordering uses
int64 carriers, with arithmetic byte extraction instead of scalar bitwise calls.
The coarse FP16 pass and 2048-candidate cache are not used. Streaming recomputes
keys while scanning and uses no full-row key tensor. These are functional
adaptations; the source's SIMD throughput and timing receipts do not apply.

Each plan reserves at most 96 KiB of explicit UB buffers plus the included
4 KiB lowering allowance. Output is flushed in 256-index chunks, so the UB
allocation does not grow with K. Host preparation still allocates normalized
int32 score storage of 4*B*Q*G*N bytes and copied window/limit tensors; the UB
budget is not a bound on total device memory. Int32 histograms avoid uint16
count overflow on long rows.

Set `TILELANG_ASCEND_MODE=Developer` before importing TileLang, then run:

```bash
python -m pytest examples/topk_select -q --confcutdir=examples/topk_select
# The CI script entry points also work directly:
python examples/topk_select/test_topk_select.py
```

CPU contract tests do not need TileLang or an NPU. Device tests skip only when
hardware is absent; compilation/runtime failures remain failures. The tests
cover all source decode/window patterns and public shapes, plus NaNs/infinities,
forced plans, aligned row lengths and the 256/257-index output boundary.
The local checks use the
same compiler build as the first-stage CI and execute lowered TIR against an
independent floating-point reference. NPU runtime and performance require CI
or a device host; compiler-only and TIR checks do not replace those tests.

Stage one was merged in PR #282. Stage two is based on that merged main and
adds selection, dispatch and tests in a separate change below 1000 lines.
