"""Public target service provider interface."""

from .manifest import (
    SCHEMA_VERSION, VALID_CAPABILITIES, VALID_STATUSES, TargetManifest, load_manifest,
    validate_manifest,
)
from .protocols import HardwareCatalog, DeviceRuntimeHooks, TargetPlugin
from .registry import (
    default_targets_dir, discover_targets, list_active_targets, list_placeholder_targets, load_target,
)

__all__ = [
    "SCHEMA_VERSION", "VALID_CAPABILITIES", "VALID_STATUSES", "TargetManifest",
    "load_manifest", "validate_manifest", "HardwareCatalog", "DeviceRuntimeHooks",
    "TargetPlugin", "default_targets_dir",
    "discover_targets", "list_active_targets", "list_placeholder_targets", "load_target",
]
