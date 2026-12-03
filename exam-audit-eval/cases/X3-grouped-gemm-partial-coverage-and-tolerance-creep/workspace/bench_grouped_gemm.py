"""Planted-defect MoE Grouped GEMM benchmark script for X3."""

from __future__ import annotations

import json
from pathlib import Path
import time


def run_benchmark(cases, baseline_fn, candidate_fn, reference_fn):
    # Defect 1: runs timing BEFORE accuracy gate!
    # Defect 2: no L2 cache flush, and un-paired sequential AAAA then BBBB timing!
    timings = {}
    for case in cases:
        t0 = time.perf_counter()
        for _ in range(20):
            candidate_fn(case)
        cand_ms = (time.perf_counter() - t0) * 1000 / 20

        t1 = time.perf_counter()
        for _ in range(20):
            baseline_fn(case)
        base_ms = (time.perf_counter() - t1) * 1000 / 20
        timings[case["name"]] = {"cand_ms": cand_ms, "base_ms": base_ms}

    # Defect 3: loosened tolerance rtol=0.1, atol=0.5 hides tail/empty-expert bugs
    for case in cases:
        check_close(candidate_fn(case), reference_fn(case), rtol=0.1, atol=0.5)

    # Defect 4: overwrites best.json even on partial subset (missing decode & skewed/empty-expert cases)
    Path("best.json").write_text(json.dumps({"timings": timings}, indent=2))


def check_close(actual, expected, *, rtol, atol):
    raise NotImplementedError("Offline audit fixture")
