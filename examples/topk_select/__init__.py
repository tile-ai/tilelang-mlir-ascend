"""Windowed TopK building blocks; selection dispatch follows in stage two."""

from .prepare import PreparedTopK, prepare_topk_inputs

__all__ = ["PreparedTopK", "prepare_topk_inputs"]
