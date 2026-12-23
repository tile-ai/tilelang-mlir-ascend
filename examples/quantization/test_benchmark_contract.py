"""Check the benchmark protocol without timing a host substitute for an NPU."""

import json
from dataclasses import replace

import pytest
import torch

if __name__ == "__main__":
    if __package__:
        from ._test_runner import run_file
    else:
        from _test_runner import run_file

    raise SystemExit(run_file(__file__))

from .bench_quantization import (
    SAMPLES,
    WARMUPS,
    Traffic,
    logical_traffic,
    measure,
    save_record,
    tensor_bytes,
)
from .reference import reference
from .workloads import load_cases


def test_byte_accounting_for_all_layouts():
    for case in load_cases():
        if case.name.startswith("INT4"):
            shape = (1, 2 * case.group_size)
        elif len(case.shape) == 4:
            shape = (1, 2, 3, 32)
        else:
            shape = (2, 129)
        small = replace(case, shape=shape)
        args = small.inputs()
        outputs = reference(small.name, args, **small.options)
        assert logical_traffic(small) == Traffic(
            tensor_bytes(args), tensor_bytes(outputs)
        )


def test_memory_regression_shape_bytes():
    traffic = logical_traffic(load_cases()[10])
    assert traffic.inputs == 448 * 2**20
    assert traffic.outputs == 224 * 2**20 + 8192 * 4


@pytest.mark.parametrize("invalid", [0, -1, float("inf"), float("nan")])
def test_invalid_duration(invalid):
    with pytest.raises(ValueError, match="duration"):
        Traffic(1024, 512).gigabytes_per_second(invalid)


def test_decimal_bandwidth_units():
    assert Traffic(1000, 2000).gigabytes_per_second(1.5) == 2


class CounterDevice:
    def __init__(self):
        self.syncs = 0

    def synchronize(self):
        self.syncs += 1

    def current_device(self):
        return 0

    def mem_get_info(self, _index):
        return 1024 - self.syncs, 1024

    def memory_allocated(self, _index):
        return 2

    def memory_reserved(self, _index):
        return 4


def test_timing_protocol(monkeypatch, tmp_path):
    calls = []

    def op(x):
        calls.append(x)
        return x

    clock = iter([v for i in range(SAMPLES) for v in (i, i + 0.000002)])
    monkeypatch.setattr(
        ".".join([__package__, "bench_quantization", "perf_counter"]),
        lambda: next(clock),
    )
    device = CounterDevice()
    result = measure(op, (torch.ones(1),), device, Traffic(4, 4))
    assert len(calls) == WARMUPS + SAMPLES
    assert device.syncs == SAMPLES + 1
    record = result.record(load_cases()[0])
    assert record["median_us"] == pytest.approx(2)
    assert len(record["samples_us"]) == SAMPLES
    path = tmp_path / "results.jsonl"
    save_record(record, path)
    save_record(record, path)
    assert [json.loads(line) for line in path.read_text().splitlines()] == [
        record,
        record,
    ]


def test_diagnostics_exclude_latency_fields():
    result = measure(
        torch.clone, (torch.ones(1),), CounterDevice(), Traffic(4, 4), trace=True
    )
    record = result.record(load_cases()[10])
    assert len(record["memory_bytes"]) == 18
    assert record["memory_bytes"][2]["invocation"] == 3
    assert record["free_bytes_lost"] == 16
    assert "median_us" not in record
    assert "logical_gbps" not in record


def test_missing_manifest_results():
    from .report import summarize

    with pytest.raises(ValueError, match="missing="):
        summarize({}, load_cases())


def test_duplicate_results(tmp_path):
    from .report import read_records

    path = tmp_path / "duplicates.jsonl"
    entry = {"case": "example", "mode": "latency"}
    save_record(entry, path)
    save_record(entry, path)
    with pytest.raises(ValueError, match="duplicate result"):
        read_records(path)


def test_reject_memory_report(tmp_path):
    from .report import read_records

    path = tmp_path / "memory.jsonl"
    save_record({"mode": "memory"}, path)
    with pytest.raises(ValueError, match="expected latency"):
        read_records(path)


def test_report_integrity(tmp_path):
    import csv
    from .bench_quantization import Measurement
    from .report import export, read_records, summarize

    path = tmp_path / "all.jsonl"
    cases = load_cases()
    samples = tuple(float(i) for i in range(1, 16))
    for case in cases:
        row = Measurement(samples, logical_traffic(case), ()).record(case)
        save_record(row, path)
    output = tmp_path / "table.csv"
    export(path, output)
    with output.open() as stream:
        results = list(csv.DictReader(stream))
    assert [r["case"] for r in results] == [case.id for case in cases]
    assert float(results[10]["median_us"]) == 8
    assert results[10]["shape"] == "8192x28672"
    with pytest.raises(FileExistsError):
        export(path, output)
    records = read_records(path)
    records[cases[-1].id]["median_us"] = 1
    with pytest.raises(ValueError, match="invalid median"):
        summarize(records, cases)
