"""Select a built-in backend or invoke a configured plugin factory."""

import importlib
import importlib.metadata
import importlib.util
import inspect
import os
import sys
from pathlib import Path
from uuid import uuid4

from .local import LocalMarkdownKB
from .protocol import KnowledgeBackend


def _factory(spec, repo_root):
    if ":" not in spec:
        for ep in importlib.metadata.entry_points(group="tilelang_harness.kb_backends"):
            if ep.name == spec:
                return ep.load()
        raise ValueError(f"unknown knowledge backend: {spec!r}")

    source, attr = spec.rsplit(":", 1)
    if not source or not all(part.isidentifier() for part in attr.split(".")):
        raise ValueError(f"invalid knowledge backend: {spec!r}")
    if source.endswith(".py"):
        path = Path(source).expanduser()
        if repo_root is not None and not path.is_absolute() and not path.is_file():
            path = Path(repo_root) / path
        module_spec = importlib.util.spec_from_file_location(f"_tilelang_kb_{uuid4().hex}", path)
        if module_spec is None or module_spec.loader is None:
            raise ValueError(f"invalid backend module path: {path}")
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[module_spec.name] = module
        try:
            module_spec.loader.exec_module(module)
        finally:
            del sys.modules[module_spec.name]
    else:
        module = importlib.import_module(source)
    factory = module
    for part in attr.split("."):
        factory = getattr(factory, part)
    return factory


def resolve_kb_backend(spec: str | None = None, *, target_manifest=None, repo_root: Path | None = None,
                       core_knowledge_dir: Path | None = None, project: str | None = None) -> KnowledgeBackend | None:
    if spec is None:
        spec = os.environ.get("TILELANG_HARNESS_KB_BACKEND") or "local"
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("knowledge backend spec must be a non-empty string")
    spec = spec.strip()
    if spec == "local":
        return LocalMarkdownKB(target_manifest=target_manifest, repo_root=repo_root,
                               core_knowledge_dir=core_knowledge_dir, project=project)
    if spec == "none":
        return None
    factory = _factory(spec, repo_root)
    params = inspect.signature(factory).parameters
    variadic = any(p.kind == p.VAR_KEYWORD for p in params.values())
    kwargs = {}
    for key, value in dict(target_manifest=target_manifest, repo_root=repo_root, project=project).items():
        p = params.get(key)
        if p and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) or variadic and key != "project":
            kwargs[key] = value
    backend = factory(**kwargs)
    if not isinstance(backend, KnowledgeBackend) or not isinstance(backend.name, str) or not backend.name.strip():
        raise TypeError("factory must return a KnowledgeBackend with a non-empty name")
    return backend
