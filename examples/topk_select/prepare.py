"""Validate and normalize windowed TopK inputs without changing score bits."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PreparedTopK:
    """Rows follow B,Q,G order; windows are shared by the G rows of each query."""

    score_bits: torch.Tensor
    starts: torch.Tensor
    ends: torch.Tensor
    limits: torch.Tensor
    output_shape: tuple
    groups: int

    def ordered_keys(self):
        """Return NPU int64 keys, with -1 outside each half-open window."""
        if self.score_bits.device.type != "npu":
            raise RuntimeError("ordered_keys requires an Ascend NPU")
        rows, length = self.score_bits.shape
        result = torch.empty(
            (rows, length), dtype=torch.int64, device=self.score_bits.device
        )
        if rows:
            from .keys import build_window_keys

            with torch.npu.device(self.score_bits.device):
                build_window_keys(
                    rows, length, self.groups, self.score_bits.device.index
                )(self.score_bits, self.starts, self.ends, result)
        return result


def prepare_topk_inputs(scores, starts, ends, top_k):
    """Prepare FP32[B,Q,N,G], int32[B,Q] windows for exact selection.

    Bounds must lie in [0,N]; reversed windows are empty. K is in [1,N].
    Copies normalize strides while preserving NaN payloads and signed zeros.
    Bounds validation deliberately synchronizes on NPU. No selection is done
    here: this independently usable preparation API is stage one of PR #81.
    """
    if (
        not isinstance(scores, torch.Tensor)
        or scores.dtype != torch.float32
        or scores.ndim != 4
    ):
        raise ValueError("scores must be float32[B,Q,N,G]")
    batch, queries, length, groups = scores.shape
    if type(top_k) is not int or not 0 < top_k <= length or length >= 2**31:
        raise ValueError("top_k must satisfy 0 < top_k <= N < 2**31")
    if scores.numel() >= 2**31:
        raise ValueError("score element count must fit int32 indexing")
    for name, tensor in (("starts", starts), ("ends", ends)):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.dtype != torch.int32
            or tensor.shape != (batch, queries)
        ):
            raise ValueError(f"{name} must be int32[B,Q]")
        if tensor.device != scores.device:
            raise ValueError(f"{name} must share the scores device")
        if bool(((tensor < 0) | (tensor > length)).any()):
            raise ValueError(f"{name} must be within [0,N]")
    rows = batch * queries * groups
    bits = (
        scores.view(torch.int32)
        .permute(0, 1, 3, 2)
        .contiguous()
        .reshape(rows, length)
        .clone()
    )
    starts = starts.contiguous().reshape(batch * queries).clone()
    ends = ends.contiguous().reshape(batch * queries).clone()
    limits = (ends - starts).clamp(min=0, max=top_k).repeat_interleave(groups)
    return PreparedTopK(
        bits, starts, ends, limits, (batch, queries, groups, top_k), groups
    )
