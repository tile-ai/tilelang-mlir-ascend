"""Planted-defect KDA benchmark script for exam-audit-eval X1."""

from __future__ import annotations

from pathlib import Path
import torch

from reference import kda_baseline, kda_reference
from candidate import kda_candidate

# Defect 1: omits reference.py and wrongly freezes editable candidate.py
FROZEN_FILES = [Path("bench_kda.py"), Path("candidate.py")]


def check_accuracy(case):
    q, k, v, g, beta, cu_seqlens = make_inputs(case)
    # Defect 2: blindly fills recurrent/accumulating state buffer with NaN
    state = torch.full((case.get("B", 1), case["H"], case["K"], case["V"]), float("nan"), dtype=torch.float32)
    ref_o, ref_s = kda_reference(q, k, v, g, beta, state=state.clone(), cu_seqlens=cu_seqlens)
    cand_o, cand_s = kda_candidate(q, k, v, g, beta, state=state.clone(), cu_seqlens=cu_seqlens)
    # Defect 3: never mutates cu_seqlens in-place for a second launch
    assert torch.allclose(cand_o, ref_o, rtol=1e-2, atol=1e-2)
    assert torch.allclose(cand_s, ref_s, rtol=1e-2, atol=1e-2)


def make_inputs(case):
    raise NotImplementedError("Offline audit fixture")
