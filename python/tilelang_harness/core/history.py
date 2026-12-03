"""JSON encoding and append-only operation history."""

import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

HISTORY_SCHEMA = "tilelang-harness/history@1"
DEFAULT_HISTORY = object()
RUNTIME_DIR = ".tilelang-harness"
DEFAULT_PROJECT = "_adhoc"
_DEFAULT_RUN_ID = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-p{os.getpid()}"


def validate_slug(value: str, label: str = "slug") -> str:
    if (not isinstance(value, str) or ".." in value
            or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,63}", value)):
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def resolve_project(project: str | None = None) -> str:
    if project is None:
        project = os.environ.get("TILELANG_HARNESS_PROJECT", "").strip() or DEFAULT_PROJECT
    return validate_slug(project, "project")


def resolve_run(run: str | None = None) -> str:
    if run is None:
        run = os.environ.get("TILELANG_HARNESS_RUN", "").strip() or _DEFAULT_RUN_ID
    return validate_slug(run, "run")


def sanitize_json(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: sanitize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(item) for item in value]
    return value


def dumps_json(value):
    return json.dumps(sanitize_json(value), allow_nan=False, ensure_ascii=False)


def resolve_history_path(history=DEFAULT_HISTORY, *, project=None, run=None) -> Path | None:
    if history is None:
        return None
    if history is DEFAULT_HISTORY:
        history = os.environ.get("TILELANG_HARNESS_HISTORY", "").strip()
        if not history:
            return Path(RUNTIME_DIR) / resolve_project(project) / "runs" / resolve_run(run) / "history.jsonl"
    return Path(history).expanduser()


def append_history(arguments, response, *, history=DEFAULT_HISTORY, project=None, run=None) -> Path | None:
    path = resolve_history_path(history, project=project, run=run)
    if path is not None:
        record = {
            "schema": HISTORY_SCHEMA,
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "arguments": arguments,
            "response": response,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(dumps_json(record) + "\n")
    return path
