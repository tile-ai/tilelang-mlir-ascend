"""Pluggable knowledge retrieval and distillation."""

from .local import LocalMarkdownKB, default_knowledge_dir
from .protocol import KnowledgeBackend
from .registry import resolve_kb_backend

__all__ = ["KnowledgeBackend", "LocalMarkdownKB", "default_knowledge_dir", "resolve_kb_backend"]
