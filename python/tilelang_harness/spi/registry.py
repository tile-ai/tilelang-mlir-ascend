"""Discover target metadata and load the selected adapter on demand."""

import importlib
import importlib.metadata
import importlib.util
import os
import sys
from pathlib import Path
from uuid import uuid4

from .manifest import TargetManifest, load_manifest
from .protocols import TargetPlugin


def default_targets_dir() -> Path:
    override = os.environ.get("TILELANG_HARNESS_TARGETS_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[3] / "targets"


def discover_targets(
    targets_dir: Path | None = None, *, include_entry_points: bool = True
) -> dict[str, TargetManifest]:
    directory = Path(targets_dir) if targets_dir is not None else default_targets_dir()
    targets = {}
    for path in sorted(directory.glob("*/target.json")):
        if path.parent.name.startswith("_"):
            continue
        manifest = load_manifest(path)
        if manifest.name in targets:
            raise ValueError(f"duplicate filesystem target: {manifest.name!r}")
        targets[manifest.name] = manifest

    if include_entry_points:
        for entry in importlib.metadata.entry_points(group="tilelang_harness.targets"):
            # Distribution file metadata is available without importing plugin code.
            for record in getattr(entry.dist, "files", None) or ():
                if record.parts[-2:] == (entry.name, "target.json"):
                    manifest = load_manifest(entry.dist.locate_file(record))
                    if manifest.name == entry.name:
                        targets.setdefault(entry.name, manifest)
    return targets


def list_active_targets(
    targets_dir: Path | None = None, *, include_entry_points: bool = True
) -> list[TargetManifest]:
    targets = discover_targets(targets_dir, include_entry_points=include_entry_points)
    return [target for target in targets.values() if target.status == "active"]


def list_placeholder_targets(
    targets_dir: Path | None = None, *, include_entry_points: bool = True
) -> list[TargetManifest]:
    targets = discover_targets(targets_dir, include_entry_points=include_entry_points)
    return [target for target in targets.values() if target.status == "placeholder"]


def load_target(
    name: str, targets_dir: Path | None = None, *, include_entry_points: bool = True
) -> TargetPlugin:
    manifests = discover_targets(targets_dir, include_entry_points=include_entry_points)
    manifest = manifests.get(name)
    if manifest is None and include_entry_points:
        # Legacy callable providers are loaded only on explicit selection.
        for entry in importlib.metadata.entry_points(group="tilelang_harness.targets"):
            if entry.name == name:
                provider = entry.load()
                value = provider() if callable(provider) else provider
                manifest = load_manifest(value) if isinstance(value, Path) else value
                if not isinstance(manifest, TargetManifest) or manifest.name != name:
                    raise ValueError(f"invalid manifest for {name!r}")
                break
    if manifest is None:
        raise KeyError(name)
    if manifest.status == "placeholder":
        raise ValueError(f"target {name!r} is a placeholder and has no runtime adapter")
    if not manifest.adapter:
        raise ValueError(f"target {name!r} requires an adapter")
    source, factory = manifest.adapter.split(":")
    if source.endswith(".py"):
        if manifest.root is None:
            raise ValueError(f"relative adapter {source!r} requires a manifest root")
        path = manifest.root / source
        spec = importlib.util.spec_from_file_location(f"_tilelang_target_{name}_{uuid4().hex}", path)
        if spec is None or spec.loader is None:
            raise ValueError(f"invalid adapter path: {path}")
        module = importlib.util.module_from_spec(spec)
        # Class decorators can look up the defining module while the file executes.
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
        finally:
            del sys.modules[spec.name]
    else:
        module = importlib.import_module(source)
    plugin = getattr(module, factory)(manifest)
    if not isinstance(plugin, TargetPlugin):
        raise TypeError(f"factory {manifest.adapter!r} must return a TargetPlugin")
    return plugin
