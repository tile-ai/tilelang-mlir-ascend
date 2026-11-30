"""Streaming single-group radix refinement with early index emission."""

from .radix_select import build_selector
from .plans import TILE, WORKSPACE_LIMIT, workspace_bytes

STREAMING_WORKSPACE_LIMIT = WORKSPACE_LIMIT


def streaming_workspace_bytes(top_k):
    return workspace_bytes(TILE)


def topk_select_streaming(rows, length, top_k, groups, device):
    if groups != 1:
        raise ValueError("streaming early emission requires a single group")
    return build_selector(rows, length, top_k, groups, TILE, False, True, device)
