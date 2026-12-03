"""Implement the optional roles advertised in target.json before activation."""
from dataclasses import dataclass

from tilelang_harness.spi import DeviceRuntimeHooks, HardwareCatalog, TargetManifest


@dataclass
class Plugin:
    manifest: TargetManifest
    runtime: DeviceRuntimeHooks | None = None
    hardware: HardwareCatalog | None = None

    @property
    def name(self):
        return self.manifest.name


def create_plugin(manifest):
    return Plugin(manifest)
