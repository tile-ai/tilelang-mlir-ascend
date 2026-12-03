"""Target-independent operations for offline analysis."""

from pathlib import Path

from tilelang_harness.kb import default_knowledge_dir, resolve_kb_backend
from tilelang_harness.spi import discover_targets, load_target

from .history import DEFAULT_HISTORY, append_history, resolve_history_path, sanitize_json, validate_slug


def _complete(operation, target, arguments, history, execute, *, project=None, run=None):
    history_path = None
    try:
        if project is not None:
            validate_slug(project, "project")
        if run is not None:
            validate_slug(run, "run")
        history_path = resolve_history_path(history, project=project, run=run)
        result = sanitize_json(execute())
        ok = True
        error = None
    except Exception as exc:
        result, ok, error = None, False, str(exc) or type(exc).__name__
    response = {"operation": operation, "target": target, "ok": ok, "result": result, "error": error}
    arguments = dict(arguments, project=project, run=run)
    arguments = {key: value for key, value in arguments.items() if value is not None}
    append_history({"target": target, **arguments}, response, history=history_path)
    return response


def _load_target(target, targets_dir):
    try:
        return load_target(target, targets_dir)
    except KeyError as exc:
        if exc.args == (target,):
            raise ValueError(f"unknown target: {target!r}") from None
        raise


def run_roofline(target, device, ops, bytes_moved, duration_ms, *, dtype="fp32", engine="default",
                 project=None, run=None, history=DEFAULT_HISTORY, targets_dir=None, actual_ops=None, layer_bytes=None):
    arguments = dict(device=device, ops=ops, bytes_moved=bytes_moved, duration_ms=duration_ms,
                     dtype=dtype, engine=engine)

    if actual_ops is not None:
        arguments["actual_ops"] = actual_ops
    if layer_bytes is not None:
        arguments["layer_bytes"] = layer_bytes

    def execute():
        plugin = _load_target(target, targets_dir)
        if plugin.hardware is None:
            raise ValueError(f"target {target!r} does not support roofline")
        return plugin.hardware.compute_roofline(**arguments)

    return _complete("roofline", target, arguments, history, execute,
                     project=project, run=run)


def run_kb(target=None, *, query=None, read=None, distill=None, kb_backend=None, limit=None,
           project=None, run=None, history=DEFAULT_HISTORY, targets_dir=None, core_knowledge_dir=None):
    def execute():
        manifest = discover_targets(targets_dir).get(target) if target else None
        if target is not None and manifest is None:
            raise ValueError(f"unknown target: {target!r}")
        if manifest and manifest.status == "placeholder":
            raise ValueError(f"target {target!r} is a placeholder")
        if distill is not None and read is not None:
            raise ValueError("distill and read are mutually exclusive")
        backend = resolve_kb_backend(kb_backend, target_manifest=manifest,
                                     repo_root=Path(__file__).resolve().parents[3],
                                     core_knowledge_dir=core_knowledge_dir, project=project)
        if backend is None:
            if distill is not None or read is not None:
                raise ValueError("knowledge backend is disabled (none)")
            return {"backend": "none", "disabled": True, "paths": [], "items": [], "content": None}
        if distill is not None:
            if not isinstance(distill, dict):
                raise ValueError("distill must be an object")
            return {"backend": backend.name, "distilled": backend.distill(distill, target=target)}
        items = backend.search(query or "", target=target, limit=20 if limit is None else limit)
        content = backend.read(read, target=target) if read is not None else None
        return {"backend": backend.name, "paths": [item["id"] for item in items], "items": items, "content": content}

    arguments = dict(query=query, read=read, distill=distill, kb_backend=kb_backend, limit=limit)
    return _complete("kb", target, arguments, history, execute, project=project, run=run)
