"""Resident-row adaptation of the source SIMD selector to NPUIR."""

from .radix_select import build_selector
from .plans import WORKSPACE_LIMIT, selection_tile, workspace_bytes

SIMD_WORKSPACE_LIMIT = WORKSPACE_LIMIT


def simd_workspace_bytes(length, top_k, groups):
    # Preparation has already made each group contiguous; output is chunked.
    return workspace_bytes(selection_tile(length, True))


def topk_select_simd(rows, length, top_k, groups, device):
    if (
        length >= 65536
        or simd_workspace_bytes(length, top_k, groups) > SIMD_WORKSPACE_LIMIT
    ):
        raise ValueError("resident plan exceeds its 96 KiB workspace budget")
    return build_selector(rows, length, top_k, groups, True, False, device)
