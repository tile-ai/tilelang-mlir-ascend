---
id: pattern/<short-kebab-name>
layer: pattern
target: [all | <target-slug>]
kind: hw-pattern
status: active
---

# <Pattern Title>

## Trigger Signal & Symptoms

- Measurable roofline, profiler, or hardware counter signals indicating this bottleneck.

## Physical Mechanism

1. Explain quantitatively why this pattern works (reduced off-chip traffic, hidden latency, eliminated barrier stalls, or improved occupancy).

## Implementation Notes & Constraints

- Key tiling, layout, synchronization, precision, and on-chip memory budget constraints.
- Reference runnable examples by relative path if available (e.g., `` `example/...` ``).

## When Not to Apply

- Shapes, dtypes, hardware generations, or bottleneck regimes where this pattern is neutral or harmful.

## Verification Checklist

- Correctness boundary cases, profiler/roofline metrics to confirm, and expected before/after signature.
