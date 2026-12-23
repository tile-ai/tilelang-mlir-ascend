"""End-to-end NPUIR latency, logical I/O and optional device-memory sampling.

Run explicitly with pytest. Normal test discovery excludes benchmark modules.
"""

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from time import perf_counter

import pytest
import torch

if __name__ == "__main__":
    if __package__:
        from ._test_runner import run_file
    else:
        from _test_runner import run_file

    raise SystemExit(run_file(__file__))

from .verification import require_npu_support
from .workloads import Case, load_cases

WARMUPS = 3
SAMPLES = 15


@dataclass(frozen=True)
class Traffic:
    """Minimum public input/output bytes. Intermediate transfers are excluded."""

    inputs: int
    outputs: int

    @property
    def total(self) -> int:
        return self.inputs + self.outputs

    def gigabytes_per_second(self, median_us: float) -> float:
        if not math.isfinite(median_us) or median_us <= 0:
            raise ValueError("expected a positive finite duration")
        return self.total / (median_us * 1000)


def tensor_bytes(tensors):
    """A scalar result and a tuple result share the same accounting rules."""
    if isinstance(tensors, torch.Tensor):
        tensors = (tensors,)
    return sum(x.numel() * x.element_size() for x in tensors)


def logical_traffic(case: Case) -> Traffic:
    elements = math.prod(case.shape)
    float_bytes = torch.empty((), dtype=case.dtype).element_size()
    params = math.prod(case.scale_shape) * 4
    if case.is_decode:
        return Traffic(elements + params, elements * float_bytes)
    inputs = elements * float_bytes
    if case.name == "SmoothQuantFwdOp":
        inputs += case.shape[-1] * 4
    codes = elements // 2 if case.name.startswith("INT4") else elements
    return Traffic(inputs, codes + params)


@dataclass(frozen=True)
class MemorySample:
    """Device-wide free bytes and the allocations visible to the torch allocator."""

    invocation: int
    free: int
    allocated: int
    reserved: int

    @classmethod
    def capture(cls, device, invocation):
        index = device.current_device()
        free, _ = device.mem_get_info(index)
        return cls(
            invocation,
            free,
            device.memory_allocated(index),
            device.memory_reserved(index),
        )

    def display(self):
        print(
            f"[MEM] call {self.invocation} free MiB {self.free // 2**20} "
            f"allocated MiB {self.allocated // 2**20} reserved MiB {self.reserved // 2**20}",
            flush=True,
        )


@dataclass(frozen=True)
class Measurement:
    samples_us: tuple[float, ...]
    traffic: Traffic
    memory: tuple[MemorySample, ...]

    @property
    def median_us(self):
        return median(self.samples_us)

    def record(self, case: Case) -> dict:
        """Diagnostic runs never publish a benchmark latency."""
        result = {
            "case": case.id,
            "label": case.label,
            "shape": list(case.shape),
            "options": {k: str(v) for k, v in case.options.items()},
            "traffic_bytes": asdict(self.traffic),
            "warmups": WARMUPS,
        }
        if self.memory:
            result.update(
                mode="memory",
                memory_bytes=[asdict(row) for row in self.memory],
                free_bytes_lost=self.memory[WARMUPS - 1].free - self.memory[-1].free,
            )
        else:
            result.update(
                mode="latency",
                samples_us=list(self.samples_us),
                median_us=self.median_us,
                logical_gbps=self.traffic.gigabytes_per_second(self.median_us),
            )
        return result


def measure(op, args, device, traffic, trace=False):
    """Use the same three warmups and fifteen synchronized calls as the original."""
    history = []
    if tensor_bytes(args) != traffic.inputs:
        raise AssertionError("unexpected input byte count")
    for iteration in range(WARMUPS):
        output = op(*args)
        if iteration == 0 and tensor_bytes(output) != traffic.outputs:
            raise AssertionError("unexpected output byte count")
        del output
        if trace:
            device.synchronize()
            sample = MemorySample.capture(device, iteration + 1)
            history.append(sample)
            sample.display()
    device.synchronize()
    durations = []
    for iteration in range(SAMPLES):
        start = perf_counter()
        op(*args)
        device.synchronize()
        durations.append((perf_counter() - start) * 1e6)
        if trace:
            sample = MemorySample.capture(device, WARMUPS + iteration + 1)
            history.append(sample)
            sample.display()
    return Measurement(tuple(durations), traffic, tuple(history))


def save_record(record, path):
    """Append each completed case so earlier observations survive a later failure."""
    with Path(path).open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, allow_nan=False) + "\n")


@pytest.mark.parametrize("case", load_cases(), ids=lambda c: c.id)
def test_latency(case, npu):
    require_npu_support(case.name)
    args = case.inputs("npu")
    op = case.operator()
    diagnostic = os.getenv("QUANT_TRACE_MEMORY") == "1"
    measurement = measure(op, args, npu, logical_traffic(case), trace=diagnostic)
    record = measurement.record(case)
    if diagnostic:
        print("Free MiB lost from call 3 to last:", record["free_bytes_lost"] / 2**20)
    else:
        print(
            f"{case.name} {case.label} {case.dtype_name} median_us={record['median_us']:.2f} "
            f"logical_GB_per_s={record['logical_gbps']:.2f}"
        )
    destination = os.getenv("QUANT_RESULTS")
    if destination:
        save_record(record, destination)
