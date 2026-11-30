"""Standalone public windowed TopK interface; no TileOPs registry dependency."""

import torch

from .prepare import prepare_topk_inputs
from .plans import select_implementation


def topk_select(scores, starts, ends, top_k, *, implementation="auto"):
    prepared = prepare_topk_inputs(scores, starts, ends, top_k)
    if scores.device.type != "npu":
        raise RuntimeError("topk_select requires an Ascend NPU")
    rows, length = prepared.score_bits.shape
    output = torch.empty(prepared.output_shape, dtype=torch.int32, device=scores.device)
    choice = select_implementation(length, top_k, prepared.groups, implementation)
    if not rows:
        return output
    from .radix_select import topk_select_ascend
    from .simd_select import topk_select_simd
    from .streaming_select import topk_select_streaming

    factory = {
        "radix": topk_select_ascend,
        "resident": topk_select_simd,
        "streaming": topk_select_streaming,
    }[choice]
    with torch.npu.device(scores.device):
        factory(rows, length, top_k, prepared.groups, scores.device.index)(
            prepared.score_bits,
            prepared.starts,
            prepared.ends,
            output.reshape(rows, top_k),
        )
    return output


class TopKSelectFwdOp:
    """Return int32[B,Q,G,K] indices; N pads short windows, order is unspecified."""

    def __init__(self, top_k, *, implementation="auto"):
        self.top_k = top_k
        self.implementation = implementation

    def __call__(self, scores, starts, ends):
        return topk_select(
            scores, starts, ends, self.top_k, implementation=self.implementation
        )
