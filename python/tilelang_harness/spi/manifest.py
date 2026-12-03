"""Target metadata shared by discovery and adapters."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "tilelang-harness/target@1"
VALID_STATUSES = frozenset({"active", "placeholder"})
VALID_CAPABILITIES = frozenset({"runtime", "roofline", "knowledge"})


@dataclass(frozen=True)
class TargetManifest:
    schema: str
    name: str
    display_name: str
    status: str
    adapter: str | None = None
    capabilities: tuple[str, ...] = ()
    hardware_catalog: str | None = None
    knowledge_dir: str | None = None
    skills_dir: str | None = None
    description: str = ""
    root: Path | None = None


def validate_manifest(data: Mapping[str, Any], *, root: Path | None = None) -> TargetManifest:
    if not isinstance(data, Mapping):
        raise ValueError("target manifest must be an object")
    allowed = {field.name for field in fields(TargetManifest)} - {"root"}
    for key in data:
        if key not in allowed:
            raise ValueError(f"unknown manifest field: {key!r}")
    if data.get("schema") != SCHEMA_VERSION:
        raise ValueError(f"expected schema {SCHEMA_VERSION!r}")
    name = data.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_-]*", name):
        raise ValueError("invalid target name")
    display = data.get("display_name")
    if not isinstance(display, str) or not display.strip():
        raise ValueError("display_name must be a non-empty string")
    status = data.get("status")
    if not isinstance(status, str) or status not in VALID_STATUSES:
        raise ValueError(f"invalid status: {status!r}")

    adapter = data.get("adapter")
    if status == "active":
        if not isinstance(adapter, str) or adapter.count(":") != 1:
            raise ValueError("active target requires an adapter of the form source:factory")
        source, factory = adapter.split(":")
        if source.endswith(".py"):
            rel = Path(source)
            valid_source = rel.name != ".py" and not rel.is_absolute() and ".." not in rel.parts
        else:
            valid_source = all(part.isidentifier() for part in source.split("."))
        if not valid_source or not factory.isidentifier():
            raise ValueError(f"invalid adapter: {adapter!r}")
    elif adapter is not None:
        raise ValueError("placeholder adapter must be null")

    capabilities = data.get("capabilities", ())
    if not isinstance(capabilities, (list, tuple)) or any(
        not isinstance(item, str) or item not in VALID_CAPABILITIES for item in capabilities
    ):
        raise ValueError("capabilities must be a sequence of valid capability names")
    for key in ("hardware_catalog", "knowledge_dir", "skills_dir"):
        value = data.get(key)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{key} must be a non-empty path string or null")
    if not isinstance(data.get("description", ""), str):
        raise ValueError("description must be a string")
    values = dict(data, capabilities=tuple(dict.fromkeys(capabilities)))
    return TargetManifest(**values, root=root)


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate manifest field: {key}")
        result[key] = value
    return result


def load_manifest(path: Path) -> TargetManifest:
    path = Path(path).resolve()
    if path.is_dir():
        path = path / "target.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
        return validate_manifest(data, root=path.parent)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
