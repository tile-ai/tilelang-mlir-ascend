---
id: foundation/roofline-workflow
layer: foundation
target: [all]
kind: methodology
status: active
---

# Roofline-First Optimization Workflow

Avoid two common traps: micro-tuning a kernel that is structurally far below the hardware ceiling, and burning device time on hypotheses that can be disproven analytically in seconds.

## 1. Establish the Ceiling Before Editing

Before touching kernel code, run `tilelang-harness roofline` to establish absolute position:

1. **Quantify effective work**: Count useful arithmetic ops (excluding masked/skipped tiles) and minimum theoretical off-chip bytes moved (`read + write`) to compute achieved MFU (compute utilization) and BWU (memory bandwidth utilization).
2. **Locate the true ceiling**: Compare against both the hardware roofline (`compute` vs. `memory` bound) and the strongest available vendor or framework reference for the same shape and dtype.
3. **Choose between schedule redesign and local tuning**:
   - If achieved MFU/BWU sits at 20%–40% despite minimal wasted work, tweaking index math or launch heuristics rarely yields more than a few percent—rethink the loop order, data reuse, or memory staging first.
   - Once the core loop architecture is on the right plateau, target specific profiler stalls (pipeline bubbles, synchronization waits, cache thrashing, or wave tail imbalance).

## 2. Map Reference Strategies Faithfully

When porting or competing with a strong reference implementation, list its structural choices before writing code:

- Grid decomposition and persistent vs. dynamic tile scheduling.
- On-chip residency (which operands stay resident in SRAM/registers and which stream via multi-buffering).
- Loop order and operand reuse across tiles (e.g., outer K/V vs. outer Q, K-split vs. output-stationary).
- Accumulation precision and epilogue fusion boundaries.

Document any intentional deviation and its expected performance trade-off rather than dropping key reuse mechanisms in a "minimal" draft.

## 3. Filter Hypotheses by Cost (Cheapest Falsification First)

Progress from cheapest to most expensive verification:

1. **Analytical & CPU modeling (seconds)**: Check arithmetic intensity, theoretical off-chip traffic, atomic write contention, and tile wave quantization. Eliminate directions that worsen theoretical traffic or contention before touching hardware.
2. **Targeted micro-benchmarking & profiling (minutes)**: Run the native bench for accuracy and paired timing, then capture a separate `--profile` run on representative small and full shapes and inspect compact native summary tables or target profiling skills for dominant stalls, memory throughput, and instruction mix (never dump raw multi-MB traces into context).
3. **Full-matrix confirmation**: Verify across the complete shape/dtype matrix, non-aligned tails, and clean un-instrumented builds (never report instrumented profile timings as final latency).
