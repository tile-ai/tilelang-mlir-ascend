import json
from dataclasses import replace
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import pytest

from tilelang_harness.spi import (
    DeviceRuntimeHooks, TargetPlugin,
    default_targets_dir, discover_targets, list_active_targets, list_placeholder_targets,
    load_manifest, load_target, validate_manifest,
)

ROOT = Path(__file__).resolve().parents[2]
TARGETS = ROOT / "targets"
FIXTURES = ROOT / "tests/fixtures/targets"
LOCAL = {"targets_dir": TARGETS, "include_entry_points": False}


@pytest.fixture
def cpu():
    return load_target("cpu", FIXTURES, include_entry_points=False)


def test_discovery(monkeypatch, tmp_path):
    monkeypatch.delenv("TILELANG_HARNESS_TARGETS_DIR", raising=False)
    assert default_targets_dir() == TARGETS
    assert set(discover_targets(**LOCAL)) == {"ascend", "cuda", "rocm"}
    assert [m.name for m in list_active_targets(**LOCAL)] == ["ascend"]
    assert [m.name for m in list_placeholder_targets(**LOCAL)] == ["cuda", "rocm"]
    monkeypatch.setenv("TILELANG_HARNESS_TARGETS_DIR", str(tmp_path))
    assert discover_targets(include_entry_points=False) == {}
    with pytest.raises(KeyError):
        load_target("absent", **LOCAL)


@pytest.mark.parametrize("name", ["cuda", "rocm"])
def test_placeholder(name):
    manifest = discover_targets(**LOCAL)[name]
    assert manifest.status == "placeholder" and manifest.capabilities == ()
    assert manifest.adapter is manifest.hardware_catalog is manifest.knowledge_dir is None
    assert not list(manifest.root.rglob("*.py"))
    with pytest.raises(ValueError, match="placeholder"):
        load_target(name, **LOCAL)


def test_runtime(cpu):
    assert isinstance(cpu, TargetPlugin)
    assert isinstance(cpu.runtime, DeviceRuntimeHooks)


@pytest.mark.parametrize("patch", [
    {"schema": "v2"}, {"status": "pending"}, {"adapter": None}, {"adapter": "bad"},
    {"adapter": "../escape.py:create_plugin"}, {"adapter": ".py:create_plugin"},
    {"status": "placeholder"}, {"capabilities": ["unknown"]}, {"capabilities": "verify"},
    {"name": "1bad"}, {"name": "CPU"}, {"unexpected": 5}, {"root": "."},
])
def test_invalid_manifest(patch):
    data = json.loads((FIXTURES / "cpu/target.json").read_text())
    with pytest.raises(ValueError):
        validate_manifest({**data, **patch})


def test_load_manifest(tmp_path):
    data = json.loads((FIXTURES / "cpu/target.json").read_text())
    path = tmp_path / "target.json"
    path.write_text(json.dumps({**data, "capabilities": ["runtime", "roofline", "runtime"]}))
    manifest = load_manifest(tmp_path)
    assert manifest == load_manifest(path) and manifest.root == tmp_path
    assert manifest.capabilities == ("runtime", "roofline")
    for invalid in ('{"schema":', '{"name":"x","name":"y"}', '[]'):
        path.write_text(invalid)
        with pytest.raises(ValueError):
            load_manifest(path)


def test_entry_point_adapters(monkeypatch, tmp_path):
    cpu = load_manifest(FIXTURES / "cpu")
    extra = replace(cpu, name="extra", adapter="dummy_adapter:create_plugin")
    path = tmp_path / "target.json"
    data = json.loads((FIXTURES / "cpu/target.json").read_text())
    path.write_text(json.dumps({**data, "adapter": "dummy_adapter.py:create_plugin"}))
    source = (FIXTURES / "cpu/adapter.py").read_text()
    (tmp_path / "dummy_adapter.py").write_text("from __future__ import annotations\n" + source)

    def entries(*, group):
        assert group == "tilelang_harness.targets"
        return [SimpleNamespace(name="extra", dist=SimpleNamespace(files=[]), load=lambda: lambda: extra), SimpleNamespace(name="cpu", dist=SimpleNamespace(files=[]), load=lambda: lambda: path)]

    monkeypatch.setattr(metadata, "entry_points", entries)
    monkeypatch.syspath_prepend(str(tmp_path))
    assert load_target("extra", TARGETS).manifest == extra
    assert load_target("cpu", tmp_path).manifest.root == tmp_path
    assert load_target("cpu", FIXTURES).manifest == cpu
    monkeypatch.setattr("dummy_adapter.create_plugin", lambda manifest: object())
    with pytest.raises(TypeError, match="TargetPlugin"):
        load_target("extra", TARGETS)


def test_core_is_vendor_neutral():
    forbidden = (b"ascend", b"cann", b"torch_npu", b"aicpu", b"msprof")
    for path in (ROOT / "python/tilelang_harness").rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            content = path.read_bytes().lower()
            assert not any(word in content for word in forbidden), path
