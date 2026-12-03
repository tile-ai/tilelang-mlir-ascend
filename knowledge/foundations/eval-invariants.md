---
id: foundation/eval-invariants
layer: foundation
target: [all]
kind: methodology
status: active
---

# Physical Evaluation Invariants

These invariants prevent false positives in numerical verification and false speedups in benchmarking across every hardware backend.

## 1. Match the model's output initialization

Initialize accumulated and partially written outputs as the model does. For full overwrites, a sentinel can reveal skipped writes. Check every required output against the independent reference at the declared tolerances.

## 2. Independent High-Precision Reference

- Compute the reference independently of the candidate kernel—typically in `FP32` (with numerically stable reductions) and never sharing the candidate's tiling or masking code.
- Always cover tiny hand-checkable shapes, non-aligned tail dimensions, fully masked/empty rows, non-contiguous strided inputs, and non-default streams when applicable.
- For `FP32` verification, explicitly control reduced-precision tensor-core modes (e.g., TF32 / fast-math) so rounding shortcuts do not mask errors or distort peak throughput denominators.

## 3. In-Place Dynamic Metadata Invalidation

- **Failure mode prevented**: Shape, mask, or block-table metadata caches keyed only on pointer addresses or tensor shapes return stale plans when callers overwrite contents in place.
- **Rule**: Run at least two back-to-back calls reusing the exact same buffer address with mutated metadata contents and assert the output tracks the mutated input.

## 4. Correctness Gate Before Formal Timing

- Any correctness failure terminates benchmarking immediately. Preserve the failing case and inputs; never record performance numbers from a numerically incorrect candidate.

## 5. Same-Session Interleaved AB/BA Timing & Clock Normalization

- **Failure mode prevented**: Thermal throttling, dynamic boost clocks, and background jitter routinely shift latencies by 5%–15% across separate runs.
- **Rule**: Run baseline (`A`) and candidate (`B`) interleaved in the same session (`AB` / `BA` rounds) with identical warmups and fixed repeats. Record raw samples (median/min/mean/max) and normalize MFU/BWU against actual operating frequency when hardware telemetry reports clock drift.

## 6. Hash-Lock Unchanged Fast Paths

- When extending a kernel to new dtypes, head dimensions, or tail shapes, hash the generated kernel artifact (SHA-256) for untouched primary specializations to prove zero silent regressions.

## 7. Decouple Execution from Offline Analysis

- Keep on-device runs minimal: execute, synchronize, and persist raw timings/traces. Run aggregation, trace parsing, and roofline math offline so a parsing bug never destroys a long benchmark run.
- For multi-engine or concurrent-stream kernels, measure total wall span `max(end) - min(start)`—never sum overlapping engine durations.

## 8. Pin Toolchains & Isolate JIT Caches

- Record compiler, driver, and TileLang versions alongside every run. Point JIT/compilation caches to an isolated writable directory per job to prevent cross-run contamination or read-only container failures.
