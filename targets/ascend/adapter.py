"""Ascend target SPI. Catalog lookup runs offline; vendor SDKs load lazily inside runtime hooks."""

import importlib
import importlib.util
import inspect
import json
import math
import os
import platform
import re
import shutil
import statistics
import tempfile
import time
from pathlib import Path

from tilelang_harness.spi import TargetManifest


_NON_COMPUTE_TASKS = {"dma", "sdma", "sdma_sqe", "pcie_dma", "pcie_dma_sqe"}


def _nonnegative(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return value


class AscendHardwareCatalog:
    def __init__(self, manifest):
        root = manifest.root / (manifest.hardware_catalog or "hardware")
        self.peaks = json.loads((root / "peaks.json").read_text(encoding="utf-8"))
        hardware = json.loads((root / "hardware.json").read_text(encoding="utf-8"))
        self.variants = {Path(v["config_file"]).stem.lower(): v for v in hardware["variants"]}

    def list_devices(self):
        return sorted(f"ascend{family}-{cores}" for family, rows in self.peaks["devices"].items()
                      for cores in rows)

    def get_device(self, device):
        if not isinstance(device, str):
            raise ValueError(f"unknown Ascend device: {device!r}")
        key = device.strip().lower()
        variant = self.variants.get(key.removesuffix(".ini"))
        raw = variant["raw_config"] if variant else {}
        soc = raw.get("SoCInfo", {})
        if variant:
            family = key.split("_")[0].removeprefix("ascend")
            cores = soc["cube_core_cnt"]
        elif key in self.list_devices():
            family, cores = key.removeprefix("ascend").split("-")
        else:
            raise ValueError(f"unknown Ascend device: {device!r}")
        peaks = self.peaks["devices"][family].get(cores, {})
        bandwidth = variant and variant["verified_main_memory_bandwidth_gbps"]
        nominal = bandwidth is None
        if nominal:
            bandwidth = 4000.0 if family == "950dt" else 1600.0
            if family == "950pr" and int(soc.get("memory_size", 0)) == 112 * 2**30:
                bandwidth = 1400.0
        device_id = f"ascend{family}-{cores}" if peaks else Path(variant["config_file"]).stem
        return {"device": device_id, "family": family, "aic_cores": int(cores),
                "aiv_cores": int(soc.get("vector_core_cnt") or peaks["aiv_cores"]),
                "cube_peaks_tflops": peaks.get("cube", {}), "vector_peaks_tflops": peaks.get("vector", {}),
                "memory_bandwidth_gbps": bandwidth, "nominal": nominal,
                "peak_source": self.peaks["source_url"] if peaks else None,
                **({"raw_config": raw} if variant else {})}

    def compute_roofline(self, *, device, ops, bytes_moved, duration_ms, dtype="fp32", engine="default",
                         actual_ops=None, layer_bytes=None):
        spec = self.get_device(device)
        for name, value in (("ops", ops), ("bytes_moved", bytes_moved), ("duration_ms", duration_ms)):
            _nonnegative(value, name)
        if not duration_ms:
            raise ValueError("duration_ms must be positive")
        if not isinstance(dtype, str) or not isinstance(engine, str):
            raise ValueError("dtype and engine must be strings")
        dtype, engine = dtype.strip().lower(), engine.strip().lower()
        if engine == "default":
            engine = "cube" if dtype in spec["cube_peaks_tflops"] else "vector"
        if engine not in ("cube", "vector") or dtype not in spec[f"{engine}_peaks_tflops"]:
            raise ValueError(f"unsupported engine/dtype for {device}: {engine}/{dtype}")
        peak = spec[f"{engine}_peaks_tflops"][dtype] * 1000.0
        bandwidth = spec["memory_bandwidth_gbps"]
        intensity = ops / bytes_moved if bytes_moved else (math.inf if ops else 0.0)
        gflops, gbps = ops / (duration_ms * 1e6), bytes_moved / (duration_ms * 1e6)
        extra = {}
        if actual_ops is not None:
            _nonnegative(actual_ops, "actual_ops")
            extra["actual_gflops"] = actual_ops / (duration_ms * 1e6)
        if layer_bytes is not None:
            if not isinstance(layer_bytes, dict):
                raise ValueError("layer_bytes must be an object")
            extra["layer_gbps"] = {layer: _nonnegative(count, layer) / (duration_ms * 1e6)
                                   for layer, count in layer_bytes.items()}
        return {**extra, "device": spec["device"], "dtype": dtype, "engine": engine, "nominal": spec["nominal"],
                "peak_gflops": peak, "memory_bandwidth_gbps": bandwidth, "arithmetic_intensity": intensity,
                "achieved_gflops": gflops, "achieved_gbps": gbps, "mfu_percent": 100 * gflops / peak,
                "bwu_percent": 100 * gbps / bandwidth,
                "bottleneck": "compute" if intensity >= peak / bandwidth else "memory"}


def _runtime():
    try:
        runtime = importlib.import_module("torch_npu")
        if runtime.npu.is_available():
            return runtime
    except Exception as exc:
        raise RuntimeError(f"torch_npu unavailable on this host: {exc}") from exc
    raise RuntimeError("Ascend NPU unavailable on this host")


class AscendMeasurementBackend:
    """timer_fn returns seconds. measure_fn(fn) runs one sample and returns milliseconds."""

    def __init__(self, *, sync_fn=None, timer_fn=None, measure_fn=None):
        self.sync_fn, self.timer_fn, self.measure_fn = sync_fn, timer_fn, measure_fn

    def synchronize(self):
        if self.sync_fn is not None:
            self.sync_fn()
        elif self.timer_fn is None and self.measure_fn is None:
            _runtime().npu.synchronize()

    def measure(self, fn, *, warmup=3, repeats=10, **options):
        if type(warmup) is not int or warmup < 0 or type(repeats) is not int or repeats < 1:
            raise ValueError("warmup and repeats must be integers with warmup >= 0 and repeats >= 1")
        timer = options.get("timer_fn", self.timer_fn)
        measure = options.get("measure_fn", self.measure_fn)
        sync = options.get("sync_fn", self.sync_fn)
        if sync is None:
            sync = _runtime().npu.synchronize if timer is None and measure is None else lambda: None
        timer = timer or time.perf_counter
        for _ in range(warmup):
            fn()
        sync()
        samples = []
        for _ in range(repeats):
            if measure is None:
                start = timer()
                fn()
                sync()
                elapsed = (timer() - start) * 1000
            else:
                elapsed = measure(fn)
            samples.append(_nonnegative(elapsed, "sample duration"))
        return {"backend": "ascend", "unit": "ms", "warmup": warmup, "repeats": repeats,
                "samples_ms": samples, "median_ms": statistics.median(samples),
                "mean_ms": statistics.mean(samples), "min_ms": min(samples), "max_ms": max(samples)}


class AscendTargetVerifier:
    def check_environment(self):
        env = {"ok": False, "python": platform.python_version(), "platform": platform.platform(),
               "torch_npu": False, "npu_available": False, "device_count": 0,
               "cann_home": os.getenv("ASCEND_HOME_PATH") or os.getenv("ASCEND_TOOLKIT_HOME"),
               "msprof_available": shutil.which("msprof") is not None, "reason": None}
        try:
            env["torch_npu"] = importlib.util.find_spec("torch_npu") is not None
            if not env["torch_npu"]:
                raise RuntimeError("torch_npu unavailable on this host")
            env["device_count"] = _runtime().npu.device_count()
            env["ok"] = env["npu_available"] = env["device_count"] > 0
            if not env["ok"]:
                env["reason"] = "No Ascend NPU devices found"
        except Exception as exc:
            env["reason"] = str(exc)
        return env

    def verify_output(self, actual, expected, *, rtol=1e-3, atol=1e-3):
        _nonnegative(rtol, "rtol")
        _nonnegative(atol, "atol")
        max_abs = max_rel = 0.0
        checked, reason = 0, None

        def unpack(value):
            if hasattr(value, "cpu"):
                value = value.cpu()
            return value.tolist() if hasattr(value, "tolist") else value

        def compare(a, b):
            nonlocal max_abs, max_rel, checked, reason
            a, b = unpack(a), unpack(b)
            if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
                for key in b:
                    compare(a[key], b[key])
            elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
                for left, right in zip(a, b):
                    compare(left, right)
            elif type(a) in (int, float) and type(b) in (int, float):
                checked += 1
                if not (math.isfinite(a) and math.isfinite(b)):
                    max_abs = max_rel = math.inf
                    reason = reason or "non-finite value"
                    return
                error = abs(a - b)
                max_abs = max(max_abs, error)
                max_rel = max(max_rel, error / abs(b) if b else (math.inf if error else 0.0))
                if error > atol + rtol * abs(b):
                    reason = reason or "tolerance exceeded"
            else:
                reason = reason or "shape, keys, or scalar type mismatch"

        compare(actual, expected)
        return {"ok": reason is None, "max_abs_err": max_abs, "max_rel_err": max_rel,
                "checked_elements": checked, "rtol": rtol, "atol": atol, "reason": reason}

    def check_no_aicpu_fallback(self, payload):
        if isinstance(payload, str):
            try:
                if Path(payload).is_file():
                    payload = Path(payload)
            except (ValueError, OSError):
                pass  # A log string need not be a valid filename.
        if isinstance(payload, Path):
            payload = payload.read_text(encoding="utf-8-sig")
        if not isinstance(payload, str):
            payload = json.dumps(payload, ensure_ascii=False)
        matches = re.findall(r"ai_?cpu(?:_(?:tf_|cust_)?kernels)?", payload, re.I)
        return {"ok": not matches, "aicpu_status": "detected" if matches else "not_used",
                "matches": matches, "reason": "AICPU fallback marker detected" if matches else None}


class AscendRuntime(AscendMeasurementBackend, AscendTargetVerifier):
    def __init__(self, *, catalog=None, **options):
        super().__init__(**options)
        self.catalog = catalog
        self._cache_buffer = None
        self._cache_key = None
        self._cache_oom = False

    def check_environment(self):
        env = super().check_environment()
        if env["ok"]:
            runtime = _runtime()
            env.update(device=runtime.npu.get_device_name(runtime.npu.current_device()),
                       runtime_version=getattr(runtime, "__version__", None))
            if "TILELANG_HARNESS_FLUSH_BYTES" in os.environ:
                env["flush_bytes"] = int(os.environ["TILELANG_HARNESS_FLUSH_BYTES"])
        return env

    def time_callable(self, fn):
        npu = _runtime().npu
        start, end = npu.Event(enable_timing=True), npu.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)

    def _flush_size(self, npu, device):
        override = os.getenv("TILELANG_HARNESS_FLUSH_BYTES")
        if override is not None:
            if not override.isascii() or not override.isdecimal() or int(override) <= 0:
                raise ValueError("TILELANG_HARNESS_FLUSH_BYTES must be a positive byte count")
            return int(override), True
        probe = getattr(npu, "get_device_properties", None)
        try:
            props = probe(device) if probe else None
        except (NotImplementedError, AttributeError):
            props = None
        size = getattr(props, "L2_cache_size", None) or getattr(props, "l2_cache_size", None)
        if not size and self.catalog is not None:
            variant = self.catalog.variants.get(npu.get_device_name(device).lower())
            if variant:
                size = int(variant["raw_config"]["SoCInfo"]["l2_size"])
        if size and size > 0:
            return 2 * size, True
        # An eviction sweep is still useful on unknown SKUs. Its coverage is unverified.
        return 128 * 1024**2, False

    def flush_cache(self):
        npu = _runtime().npu
        device = npu.current_device()
        size, verified = self._flush_size(npu, device)
        key = (device, size)
        if self._cache_key != key:
            self._cache_buffer = None
            self._cache_oom = False
            self._cache_key = key
        if self._cache_oom:
            return False
        torch = importlib.import_module("torch")
        try:
            if self._cache_buffer is None:
                self._cache_buffer = torch.empty(size, dtype=torch.uint8, device="npu")
            self._cache_buffer.fill_(1)
            self.synchronize()
        except (MemoryError, RuntimeError) as exc:
            if not isinstance(exc, MemoryError) and "out of memory" not in str(exc).lower():
                raise
            self._cache_buffer = None
            self._cache_oom = True
            return False
        return verified

    def read_clocks_mhz(self):
        probe = getattr(_runtime().npu, "clock_rate", None)
        try:
            return probe() if callable(probe) else None
        except (RuntimeError, NotImplementedError):
            return None

    def _accepts_kwarg(self, fn, name):
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    def _persist_failure_artifacts(self, output_dir, failure_dir):
        if failure_dir is None:
            return None
        dest = Path(failure_dir)
        dest.mkdir(parents=True, exist_ok=True)
        saved_trace = None
        for src in sorted(Path(output_dir).iterdir()):
            if src.is_file() and (src.name == "trace.json" or src.suffix.lower() == ".csv"):
                target = dest / src.name
                shutil.copy2(src, target)
                if src.name == "trace.json":
                    saved_trace = str(target)
        return saved_trace

    def check_fallback(self, fn, *, failure_dir=None):
        with tempfile.TemporaryDirectory() as output:
            out = Path(output)
            trace = self.capture_profile(fn, out)
            raw = json.loads(trace.read_text(encoding="utf-8-sig"))
            events = raw.get("traceEvents", []) if isinstance(raw, dict) else raw
            complete = [e for e in events if isinstance(e, dict) and e.get("ph") == "X"]
            processes = {e.get("pid"): str((e.get("args") or {}).get("name", ""))
                         for e in events if isinstance(e, dict) and e.get("ph") == "M" and e.get("name") == "process_name"}
            lanes = {(e.get("pid"), e.get("tid")): str((e.get("args") or {}).get("name", ""))
                     for e in events if isinstance(e, dict) and e.get("ph") == "M" and e.get("name") == "thread_name"}
            active_lanes = [lanes.get((e.get("pid"), e.get("tid")), "") for e in complete]
            csv_path = out / "kernel_details.csv"
            scan = [complete, active_lanes, csv_path.read_text(encoding="utf-8-sig")] if csv_path.is_file() else [complete, active_lanes]
            fallback = self.check_no_aicpu_fallback(scan)
            if not fallback["ok"]:
                saved = self._persist_failure_artifacts(out, failure_dir)
                return {**fallback, **({"trace": saved} if saved else {})}
            if csv_path.is_file() and len(csv_path.read_text(encoding="utf-8-sig").splitlines()) > 1:
                return fallback
            for event in complete:
                args = event.get("args") if isinstance(event.get("args"), dict) else {}
                cat = str(event.get("cat", "") or "").strip().lower()
                task_type = str(args.get("Task Type") or args.get("task_type") or "").strip().lower()
                proc = processes.get(event.get("pid"), "").strip().lower()
                if task_type in _NON_COMPUTE_TASKS:
                    continue
                if "hardware" in proc or task_type or (cat and cat not in ("cpu", "python", "ascend_hardware")):
                    return fallback
            saved = self._persist_failure_artifacts(out, failure_dir)
            return {"ok": False, "reason": "missing device kernel events",
                    **({"trace": saved} if saved else {})}

    def capture_profile(self, fn, output_dir):
        runtime = _runtime()
        out = Path(output_dir) if output_dir is not None else Path(tempfile.mkdtemp(prefix="ascend_profile_"))
        out.mkdir(parents=True, exist_ok=True)
        trace = out / "trace.json"
        profiler = runtime.profiler
        # Both exporters write to a fresh directory so a failed or silent export
        # cannot return a trace from a previous capture.
        with tempfile.TemporaryDirectory(dir=out) as stage:
            options = {"activities": [profiler.ProfilerActivity.NPU]}
            handler = getattr(profiler, "tensorboard_trace_handler", None)
            if callable(handler):
                options["on_trace_ready"] = handler(stage)
            if self._accepts_kwarg(profiler.profile, "schedule") and callable(getattr(profiler, "schedule", None)):
                options["schedule"] = profiler.schedule(wait=0, warmup=0, active=1, repeat=1)
            with profiler.profile(**options) as prof:
                fn()
                runtime.npu.synchronize()
                if "schedule" in options and callable(getattr(prof, "step", None)):
                    prof.step()
            traces = [p for p in Path(stage).rglob("*.json") if p.name in {"trace_view.json", "trace.json"}]
            if not traces and callable(getattr(prof, "export_chrome_trace", None)):
                direct = Path(stage) / "export.json"
                prof.export_chrome_trace(str(direct))
                traces = [direct] if direct.is_file() else []
            if len(traces) != 1 or not traces[0].stat().st_size:
                raise RuntimeError("profiler did not produce one nonempty Chrome trace")
            traces[0].replace(trace)
            for csv_file in sorted(Path(stage).rglob("*.csv")):
                if csv_file.is_file() and csv_file.stat().st_size:
                    dest = out / csv_file.name
                    if not dest.exists():
                        csv_file.replace(dest)
        return trace


class AscendTargetPlugin:
    def __init__(self, manifest):
        self.manifest, self.name = manifest, manifest.name
        self.hardware = AscendHardwareCatalog(manifest)
        self.runtime = AscendRuntime(catalog=self.hardware)


def create_plugin(manifest: TargetManifest) -> AscendTargetPlugin:
    return AscendTargetPlugin(manifest)
