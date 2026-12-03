import json
import math
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from tilelang_harness import spi

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "targets/ascend"
DEVICE = "ascend950dt-36"


@pytest.fixture(scope="module")
def plugin():
    return spi.load_target("ascend", ROOT / "targets", include_entry_points=False)


def test_spi_and_lazy_load(plugin):
    for obj, protocol in [(plugin, spi.TargetPlugin), (plugin.hardware, spi.HardwareCatalog),
                          (plugin.runtime, spi.DeviceRuntimeHooks)]:
        assert isinstance(obj, protocol)
    assert plugin.manifest.root == PACK and plugin.name == "ascend"
    assert set(plugin.manifest.capabilities) == {"runtime", "roofline", "knowledge"}
    probe = """
import sys
from tilelang_harness import spi
class NoVendorImport:
    def find_spec(self, fullname, *args):
        if fullname in ('torch', 'torch_npu'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, NoVendorImport())
plugin = spi.load_target('ascend')
assert plugin.hardware.list_devices()
assert 'torch_npu' not in sys.modules and 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", probe], check=True,
                   env={**os.environ, "PYTHONPATH": str(ROOT / "python"),
                        "TILELANG_HARNESS_TARGETS_DIR": str(PACK.parent)})


def test_catalog(plugin):
    hw = plugin.hardware
    assert hw.list_devices() == ["ascend950dt-28", "ascend950dt-32", DEVICE, "ascend950pr-28",
                                 "ascend950pr-32"]
    spec = hw.get_device(DEVICE.upper())
    assert spec["cube_peaks_tflops"]["bf16"] == 486 and spec["vector_peaks_tflops"]["fp32"] == 30
    assert spec["family"] == "950dt" and spec["peak_source"] and spec["nominal"]
    for alias in ("Ascend950DT_9591", "ascend950DT_9591.INI"):
        sku = hw.get_device(alias)
        assert sku["device"] == DEVICE and sku["aic_cores"] == 36 and sku["aiv_cores"] == 72
        assert sku["raw_config"]["SoCInfo"]["cube_core_cnt"] == "36"
        assert sku["memory_bandwidth_gbps"] == 4000
    for key, bw in (("Ascend950PR_957b", 1400), ("ascend950pr-28", 1600), ("Ascend950PR_9579", 1600)):
        assert hw.get_device(key)["memory_bandwidth_gbps"] == bw
    assert hw.get_device("Ascend950DT_950x")["cube_peaks_tflops"] == {}
    with pytest.raises(ValueError, match="unknown"):
        hw.get_device("Ascend950DT_9999")


def test_verified_sku_bandwidth(plugin, tmp_path):
    directory = tmp_path / "custom"
    directory.mkdir()
    (directory / "peaks.json").write_bytes((PACK / "hardware/peaks.json").read_bytes())
    catalog = json.loads((PACK / "hardware/hardware.json").read_bytes())
    variant = next(v for v in catalog["variants"] if v["config_file"] == "Ascend950PR_957b.ini")
    variant["verified_main_memory_bandwidth_gbps"] = 1234.5
    (directory / "hardware.json").write_text(json.dumps(catalog))
    hardware = type(plugin.hardware)(replace(plugin.manifest, root=tmp_path, hardware_catalog="custom"))
    r = hardware.compute_roofline(device="Ascend950PR_957b", ops=1, bytes_moved=1, duration_ms=1)
    assert r["memory_bandwidth_gbps"] == 1234.5 and r["nominal"] is False


@pytest.mark.parametrize("dtype,engine,selected,peak,traffic,bound", [
    ("fp16", "default", "cube", 486000, 100, "compute"),
    ("BF16", "CUBE", "cube", 486000, 1_000_000, "memory"),
    ("fp32", "default", "vector", 30000, 100, "compute"),
    ("fp16", "vector", "vector", 60000, 1_000_000, "memory"),
])
def test_roofline(plugin, dtype, engine, selected, peak, traffic, bound):
    r = plugin.hardware.compute_roofline(device="Ascend950DT_9591", ops=2_000_000, bytes_moved=traffic,
                                         duration_ms=2, dtype=dtype, engine=engine)
    assert r == {"device": DEVICE, "dtype": dtype.lower(), "engine": selected, "peak_gflops": peak,
                 "memory_bandwidth_gbps": 4000, "arithmetic_intensity": 2_000_000 / traffic,
                 "achieved_gflops": 1, "achieved_gbps": traffic / 2_000_000,
                 "mfu_percent": 100 / peak, "bwu_percent": 100 * (traffic / 2_000_000) / 4000,
                 "bottleneck": bound, "nominal": True}


def test_roofline_boundaries(plugin):
    roofline = plugin.hardware.compute_roofline
    args = dict(device=DEVICE, ops=0, bytes_moved=0, duration_ms=1)
    assert roofline(**args)["arithmetic_intensity"] == 0
    assert roofline(**{**args, "ops": 1})["arithmetic_intensity"] == math.inf
    for key in ("ops", "bytes_moved", "duration_ms"):
        for value in (-1, True, "3", math.inf, math.nan):
            with pytest.raises(ValueError):
                roofline(**{**args, key: value})
    for patch in ({"duration_ms": 0}, {"engine": "warp"}, {"engine": "cube", "dtype": "fp32"},
                  {"dtype": "fp64"}, {"device": "Ascend950DT_950x"}):
        with pytest.raises(ValueError):
            roofline(**{**args, **patch})


def test_measurement_hooks(plugin):
    calls, ticks = [], iter([0, .125, 1, 1.25])
    sync = lambda: calls.append("sync")
    backend = type(plugin.runtime)(sync_fn=sync)
    backend.synchronize()
    report = backend.measure(lambda: calls.append("fn"), warmup=1, repeats=2, timer_fn=ticks.__next__)
    assert calls == ["sync", "fn", "sync", "fn", "sync", "fn", "sync"]
    assert report == {"backend": "ascend", "unit": "ms", "warmup": 1, "repeats": 2,
                      "samples_ms": [125, 250], "median_ms": 187.5, "mean_ms": 187.5,
                      "min_ms": 125, "max_ms": 250}
    assert plugin.runtime.measure(lambda: 4, warmup=0, repeats=1,
                                      measure_fn=lambda fn: fn())["samples_ms"] == [4]
    for opts in ({"warmup": True}, {"repeats": False}, {"warmup": -1}, {"repeats": 0}, {"repeats": 1.5}):
        with pytest.raises(ValueError):
            plugin.runtime.measure(lambda: None, **opts)


def test_no_runtime(plugin, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    env = plugin.runtime.check_environment()
    assert env["torch_npu"] is env["npu_available"] is env["ok"] is False
    assert env["device_count"] == 0 and env["reason"] and env["platform"] and env["python"]
    assert "cann_home" in env and isinstance(env["msprof_available"], bool)
    for run in (plugin.runtime.synchronize, lambda: plugin.runtime.measure(lambda: None),
                lambda: plugin.runtime.capture_profile(lambda: None, None)):
        with pytest.raises(RuntimeError, match="torch_npu unavailable"):
            run()


def test_runtime_capture(plugin, monkeypatch, tmp_path):
    calls = []

    def export(path):
        calls.append("export")
        Path(path).write_text(json.dumps([{"ph": "X", "pid": "core0", "tid": 1, "ts": "0", "dur": "5", "name": "MatMul"}]))

    @contextmanager
    def profile(*, activities):
        assert activities == ["NPU"]
        calls.append("start")
        yield SimpleNamespace(export_chrome_trace=export)
        calls.append("stop")

    runtime = SimpleNamespace(
        npu=SimpleNamespace(is_available=lambda: True, synchronize=lambda: calls.append("sync")),
        profiler=SimpleNamespace(profile=profile, ProfilerActivity=SimpleNamespace(NPU="NPU")),
    )
    monkeypatch.setitem(sys.modules, "torch_npu", runtime)
    trace_path = plugin.runtime.capture_profile(lambda: calls.append("fn"), tmp_path)
    assert calls == ["start", "fn", "sync", "stop", "export"]
    assert trace_path.is_file() and json.loads(trace_path.read_text())[0]["name"] == "MatMul"
    calls.clear()
    measured = plugin.runtime.measure(lambda: calls.append("fn"), warmup=1, repeats=2)
    assert calls == ["fn", "sync", "fn", "sync", "fn", "sync"] and measured["min_ms"] >= 0


def test_output_verification(plugin):
    verify = plugin.runtime.verify_output
    tensor = SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: [1, 1.5]))
    assert verify({"x": tensor}, {"x": (1, 2)}, atol=0.5) == {
        "ok": True, "checked_elements": 2, "max_abs_err": 0.5, "max_rel_err": 0.25,
        "rtol": 1e-3, "atol": 0.5, "reason": None}
    for a, b in [(tensor, [1, 2]), (math.nan, 1), (math.inf, math.inf), (True, 1),
                 ([[1], 2], [1, 2]), ([1], [1, 2]), ({"x": 1}, {"y": 1})]:
        r = verify(a, b)
        assert r["ok"] is False and r["reason"]
    assert verify(2, 0)["max_rel_err"] == math.inf
    with pytest.raises(ValueError):
        verify(1, 1, rtol=math.nan)


def test_fallback_detection(plugin, tmp_path):
    check = plugin.runtime.check_no_aicpu_fallback
    assert check(["MMAD", {"engine": "AICORE"}]) == {
        "ok": True, "aicpu_status": "not_used", "matches": [], "reason": None}
    text = "AICPU ai_cpu libaicpu_kernels.so AICPU_tf_kernels AICPU_CUST_KERNELS"
    path = tmp_path / "kernels.txt"
    path.write_text(text)
    for payload in (path, str(path), text, [{"tasks": [text]}]):
        r = check(payload)
        assert r["ok"] is False and r["aicpu_status"] == "detected" and r["reason"]
        assert [m.lower() for m in r["matches"]] == [
            "aicpu", "ai_cpu", "aicpu_kernels", "aicpu_tf_kernels", "aicpu_cust_kernels"]


def test_baselines():
    catalog = (PACK / "baselines.yaml").read_text()
    assert catalog.startswith("schema: tilelang-harness/baselines@1\ntarget: ascend\nrepositories:\n")
    entries = re.findall(r"  - name: (\S+)\n    url: (\S+)\n    category: (\S+)\n    scope: (.+)\n", catalog)
    expected = {"cann/ops-transformer", "cann/ops-nn", "cann/ops-math", "cann/ops-cv",
                "cann/ascend-transformer-boost", "cann/catlass", "sgl-project/sgl-kernel-npu",
                "vllm-project/vllm-ascend", "cann/cann-samples", "cann/asc-devkit"}
    assert len(entries) == len(expected) and {e[0] for e in entries} == expected
    for name, url, _, _ in entries:
        host = "gitcode.com" if name.startswith("cann/") else "github.com"
        assert url == f"https://{host}/{name}"


def test_knowledge_cards():
    root = PACK / "knowledge"
    cards = list(root.rglob("*.md"))
    assert {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_dir()} == {
        "patterns", "patterns/falsified"}
    assert {p.parent for p in cards} == {root / "patterns", root / "patterns/falsified"}
    for card in cards:
        layer = "falsified" if card.parent.name == "falsified" else "pattern"
        text = card.read_text(encoding="utf-8")
        assert "/home/" not in text and "/Users/" not in text and card.name != "INDEX.md"
        front = re.match(r"^---\n((?:[a-z_]+: [^\n]+\n)+)---\n", text)
        assert front, card
        fields = dict(line.split(": ", 1) for line in front[1].splitlines())
        assert fields["id"] == f"{layer}/{card.stem}" and fields["layer"] == layer
        assert fields["arch"] == "[Ascend950]" and fields["status"] == "active"
        for link in re.findall(r"\]\((?!https?://)([^)#]+)(?:#[^)]*)?\)", text):
            assert (card.parent / link).is_file(), (card, link)


def test_runtime_event_flush_and_clocks(plugin, monkeypatch):
    calls = []

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self):
            calls.append("record")

        def synchronize(self):
            calls.append("end sync")

        def elapsed_time(self, end):
            return 0.125

    npu = SimpleNamespace(is_available=lambda: True, current_device=lambda: 0,
                          get_device_properties=lambda i: SimpleNamespace(l2_cache_size=32),
                          Event=Event, synchronize=lambda: calls.append("sync"))
    buffer = SimpleNamespace(device=SimpleNamespace(index=0), fill_=lambda _: calls.append("fill"))

    def allocate(size, **kwargs):
        assert size == 64 and kwargs == {"device": "npu", "dtype": "uint8"}
        calls.append("allocate")
        return buffer

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=npu))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(empty=allocate, uint8="uint8"))
    runtime = type(plugin.runtime)()
    assert runtime.flush_cache() and runtime.flush_cache()
    assert runtime.read_clocks_mhz() is None
    assert runtime.time_callable(lambda: calls.append("kernel")) == .125
    assert calls == ["allocate", "fill", "sync", "fill", "sync", "record", "kernel", "record", "end sync"]


@pytest.mark.parametrize("events,allowed", [
    ([], False), ([{"ph": "X", "cat": "kernel", "name": "MMAD"}], True),
    ([{"ph": "X", "cat": "kernel", "name": "AICPU"}], False)])
def test_fallback_requires_device_events(plugin, monkeypatch, events, allowed):
    def capture(fn, directory):
        path = directory / "trace.json"
        path.write_text(json.dumps({"traceEvents": events}))
        return path

    monkeypatch.setattr(plugin.runtime, "capture_profile", capture)
    assert plugin.runtime.check_fallback(lambda: None)["ok"] is allowed


def test_unknown_cache_and_override(plugin, monkeypatch):
    allocations = []
    buffer = SimpleNamespace(fill_=lambda value: None)
    npu = SimpleNamespace(is_available=lambda: True, current_device=lambda: 0,
                          get_device_name=lambda _: "other", synchronize=lambda: None)
    def allocate(size, **kwargs):
        allocations.append(size)
        if size == 1024:
            raise RuntimeError("NPU out of memory")
        return buffer
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=npu))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(empty=allocate, uint8="uint8"))
    runtime = type(plugin.runtime)(catalog=plugin.hardware)
    monkeypatch.delenv("TILELANG_HARNESS_FLUSH_BYTES", raising=False)
    assert runtime.flush_cache() is False and allocations == [128 * 1024**2]
    monkeypatch.setenv("TILELANG_HARNESS_FLUSH_BYTES", "512")
    assert runtime.flush_cache() and allocations[-1] == 512
    monkeypatch.setenv("TILELANG_HARNESS_FLUSH_BYTES", "1024")
    assert not runtime.flush_cache() and not runtime.flush_cache() and allocations.count(1024) == 1
    monkeypatch.setenv("TILELANG_HARNESS_FLUSH_BYTES", "-1")
    with pytest.raises(ValueError, match="positive"):
        runtime.flush_cache()


def test_profile_handler_and_fallback_categories(plugin, monkeypatch, tmp_path):
    events = [{"ph": "X", "cat": "AI_VECTOR_CORE", "name": "Mul"}]
    launches = []
    def handler(directory):
        def write(_prof):
            path = Path(directory) / "worker" / "ASCEND_PROFILER_OUTPUT"
            path.mkdir(parents=True)
            (path / "trace_view.json").write_text(json.dumps({"traceEvents": events}))
        return write
    @contextmanager
    def profile(*, activities, on_trace_ready):
        yield object()
        on_trace_ready(None)
    npu = SimpleNamespace(is_available=lambda: True, synchronize=lambda: None)
    profiler = SimpleNamespace(profile=profile, tensorboard_trace_handler=handler,
                               ProfilerActivity=SimpleNamespace(NPU="NPU"))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=npu, profiler=profiler))
    assert plugin.runtime.check_fallback(lambda: launches.append(1))["ok"]
    events[0]["cat"] = "ascend_hardware"
    events[0]["args"] = {"Task Type": "AI Core"}
    assert plugin.runtime.check_fallback(lambda: launches.append(1))["ok"]
    events[0]["args"] = {"Task Type": "DMA"}
    assert not plugin.runtime.check_fallback(lambda: launches.append(1))["ok"]
    events[0]["name"] = "aicpu"
    assert plugin.runtime.check_fallback(lambda: launches.append(1))["aicpu_status"] == "detected"
    assert launches == [1] * 4


def test_fallback_failure_preservation(plugin, monkeypatch, tmp_path):
    hw_pid, cpu_pid = 153353664, 153353471
    metas = [
        {"ph": "M", "pid": hw_pid, "tid": 0, "name": "process_name", "args": {"name": "Ascend Hardware"}},
        {"ph": "M", "pid": hw_pid, "tid": 61, "name": "thread_name", "args": {"name": "Stream 61"}},
        {"ph": "M", "pid": cpu_pid, "tid": 1, "name": "thread_name", "args": {"name": "Thread 1"}},
    ]
    trace_events = [
        *metas,
        {"ph": "X", "pid": hw_pid, "tid": 61, "ts": "100.0", "dur": 50.557,
         "name": "kda_recurrence_kernel", "args": {"Task Type": "KERNEL_AIVEC"}},
        {"ph": "X", "pid": hw_pid, "tid": 61, "ts": "160.0", "dur": 1.25,
         "name": "sdma_copy", "args": {"Task Type": "SDMA_SQE"}},
    ]

    current = [trace_events]

    def fake_capture(fn, directory):
        fn()
        path = Path(directory) / "trace.json"
        path.write_text(json.dumps(current[0]))
        return path

    monkeypatch.setattr(plugin.runtime, "capture_profile", fake_capture)
    ok_dir = tmp_path / "ok_fail_dir"
    assert plugin.runtime.check_fallback(lambda: None, failure_dir=ok_dir)["ok"] is True
    assert not ok_dir.exists()

    # Failure cases: empty, CPU-only, SDMA-only, and AICPU all fail and preserve raw trace.
    for slug, bad_events, expected_reason in [
        ("empty", [], "missing device kernel events"),
        ("cpu_only", [*metas, {"ph": "X", "pid": cpu_pid, "tid": 1, "ts": 1, "dur": 2, "name": "aten::mul", "args": {}}],
         "missing device kernel events"),
        ("sdma_only", [*metas, {"ph": "X", "pid": hw_pid, "tid": 61, "ts": 1, "dur": 2, "name": "sdma",
                                "args": {"Task Type": "SDMA_SQE"}}], "missing device kernel events"),
        ("aicpu", [*metas, {"ph": "X", "pid": hw_pid, "tid": 61, "ts": 1, "dur": 2, "name": "AICPU_op",
                            "args": {"Task Type": "AI_CPU"}}], "AICPU fallback marker detected"),
    ]:
        current[0] = bad_events
        fail_dir = tmp_path / f"fail_{slug}"
        res = plugin.runtime.check_fallback(lambda: None, failure_dir=fail_dir)
        assert res["ok"] is False and res["reason"] == expected_reason
        assert Path(res["trace"]).is_file() and Path(res["trace"]).parent == fail_dir


def test_capture_preserves_any_csv(plugin, monkeypatch, tmp_path):
    csv_body = "Name,Type,Duration(us)\nkda_dma_state_kernel,AI_VECTOR_CORE,25.27\n"

    def handler(directory):
        def write(_prof):
            out = Path(directory) / "worker" / "ASCEND_PROFILER_OUTPUT"
            out.mkdir(parents=True)
            (out / "trace_view.json").write_text(json.dumps([
                {"ph": "M", "pid": 1, "tid": 0, "name": "process_name", "args": {"name": "Ascend Hardware"}},
                {"ph": "X", "pid": 1, "tid": 1, "ts": 0, "dur": 25.27, "name": "kda_dma_state_kernel",
                 "args": {"Task Type": "AI_VECTOR_CORE"}},
            ]))
            (out / "kernel_details.csv").write_text(csv_body)
            (out / "future_table.csv").write_text("col\nval\n")
        return write

    @contextmanager
    def profile(*, activities, on_trace_ready):
        yield object()
        on_trace_ready(None)

    npu = SimpleNamespace(is_available=lambda: True, synchronize=lambda: None)
    profiler = SimpleNamespace(profile=profile, tensorboard_trace_handler=handler,
                               ProfilerActivity=SimpleNamespace(NPU="NPU"))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=npu, profiler=profiler))

    batch = tmp_path / "profile" / ("b" * 32)
    for idx in ("0", "1"):
        trace = plugin.runtime.capture_profile(lambda: None, batch / idx)
        assert trace.is_file() and (batch / idx / "kernel_details.csv").is_file()
        assert (batch / idx / "future_table.csv").is_file()
