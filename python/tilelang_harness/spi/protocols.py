"""Structural interfaces for target plugins."""

from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .manifest import TargetManifest


@runtime_checkable
class DeviceRuntimeHooks(Protocol):
    def check_environment(self) -> dict: ...
    def synchronize(self) -> None: ...
    def flush_cache(self) -> bool: ...
    def read_clocks_mhz(self) -> float | None: ...
    def time_callable(self, fn: Callable) -> float: ...
    def capture_profile(self, fn: Callable, output_dir: Path) -> Path: ...
    def check_fallback(self, fn: Callable) -> dict: ...


@runtime_checkable
class HardwareCatalog(Protocol):
    def list_devices(self) -> list[str]: ...

    def get_device(self, device: str) -> dict[str, Any]: ...

    def compute_roofline(
        self, *, device: str, ops: int, bytes_moved: int, duration_ms: float,
        dtype: str = "fp32", engine: str = "default",
        actual_ops: int | None = None, layer_bytes: dict[str, int] | None = None,
    ) -> dict[str, Any]: ...


@runtime_checkable
class TargetPlugin(Protocol):
    name: str
    manifest: TargetManifest
    runtime: DeviceRuntimeHooks | None
    hardware: HardwareCatalog | None
