"""Standalone TileLang NPU implementation of FlashMask attention."""

from .interface import flashmask_attention
from flashmask_reference import (
    flashmask_attention_reference,
    flashmask_boolean_mask,
)

__all__ = [
    "flashmask_attention",
    "flashmask_attention_reference",
    "flashmask_boolean_mask",
]
