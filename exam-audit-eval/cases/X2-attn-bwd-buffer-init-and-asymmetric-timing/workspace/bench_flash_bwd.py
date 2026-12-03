"""Planted-defect FlashAttention Backward benchmark script for X2."""

from __future__ import annotations

import torch


def prepare_case(case):
    q = torch.randn((case["B"], case["Sq"], case["Hq"], case["D"]), dtype=torch.bfloat16)
    k = torch.randn((case["B"], case["Skv"], case["Hkv"], case["D"]), dtype=torch.bfloat16)
    v = torch.randn_like(k)
    do = torch.randn_like(q)
    # Defect 1: dQ is accumulated across KV tiles, yet filled with NaN
    dq_buf = torch.full((case["B"], case["Sq"], case["Hq"], case["D"]), float("nan"), dtype=torch.float32)
    # Defect 2: dK/dV are full-overwrite outputs, zero-init masks unwritten tail rows (Sq=3000)
    dk_buf = torch.zeros_like(k)
    dv_buf = torch.zeros_like(v)
    return {"q": q, "k": k, "v": v, "do": do, "dq": dq_buf, "dk": dk_buf, "dv": dv_buf}


def launch_baseline(state, baseline_fn):
    # Defect 3: asymmetric timing boundary — extra contiguous copies & allocations inside timed launch!
    q = state["q"].contiguous()
    k = state["k"].contiguous()
    v = state["v"].contiguous()
    do = state["do"].contiguous()
    out_dq = torch.zeros_like(state["dq"])
    out_dk = torch.empty_like(state["dk"])
    out_dv = torch.empty_like(state["dv"])
    return baseline_fn(q, k, v, do, out_dq, out_dk, out_dv)


def launch_candidate(state, candidate_fn):
    # Candidate uses pre-allocated contiguous buffers from prepare_case (no alloc/copy overhead)
    return candidate_fn(state["q"], state["k"], state["v"], state["do"], state["dq"], state["dk"], state["dv"])
