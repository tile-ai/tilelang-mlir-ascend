"""Validate a completed JSONL benchmark and export a per-workload CSV."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import median

if __package__:
    from .workloads import load_cases
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from quantization.workloads import load_cases


def read_records(path: Path):
    """Reject partial files, duplicate observations and mixed diagnostic runs."""
    observed = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON on line {number}") from exc
        if record.get("mode") != "latency":
            raise ValueError(f"expected latency data on line {number}")
        key = record["case"]
        if key in observed:
            raise ValueError(f"duplicate result {key}")
        observed[key] = record
    return observed


def summarize(records, cases):
    """Validate the workload list and recompute metrics from raw microseconds."""
    expected = {case.id for case in cases}
    if set(records) != expected:
        missing = sorted(expected - records.keys())
        extra = sorted(records.keys() - expected)
        raise ValueError(f"case mismatch: missing={missing}, extra={extra}")
    rows = []
    for case in cases:
        record = records[case.id]
        if tuple(record["shape"]) != case.shape or record["label"] != case.label:
            raise ValueError(f"case metadata mismatch for {case.id}")
        if record["options"] != {k: str(v) for k, v in case.options.items()}:
            raise ValueError(f"incorrect operator options for {case.id}")
        samples = record["samples_us"]
        if len(samples) != 15 or record["warmups"] != 3:
            raise ValueError(f"unexpected sample count for {case.id}")
        if not all(math.isfinite(x) and x > 0 for x in samples):
            raise ValueError(f"invalid latency for {case.id}")
        duration = median(samples)
        if duration != record["median_us"]:
            raise ValueError(f"invalid median for {case.id}")
        inputs = record["traffic_bytes"]["inputs"]
        outputs = record["traffic_bytes"]["outputs"]
        if min(inputs, outputs) <= 0:
            raise ValueError(f"invalid traffic for {case.id}")
        rate = (inputs + outputs) / (duration * 1000)
        if not math.isclose(rate, record["logical_gbps"]):
            raise ValueError(f"invalid I/O rate for {case.id}")
        rows.append(
            {
                "case": case.id,
                "op": case.name,
                "label": case.label,
                "shape": "x".join(map(str, case.shape)),
                "dtype": case.dtype_name,
                "group_size": case.options.get("group_size", ""),
                "input_bytes": inputs,
                "output_bytes": outputs,
                "min_us": min(samples),
                "median_us": duration,
                "max_us": max(samples),
                "logical_GB_per_s": rate,
            }
        )
    return rows


def export(source: Path, destination: Path):
    rows = summarize(read_records(source), load_cases())
    with destination.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Validated {len(rows)} latency records. Wrote {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if len(sys.argv) == 1:
        # The examples runner invokes each entry point without a result file.
        cases = load_cases()
        print(
            f"Manifest: {len(cases)} cases across {len({case.name for case in cases})} operators"
        )
        parser.print_help()
        return
    parser.add_argument(
        "source", type=Path, help="JSONL from one complete benchmark run"
    )
    parser.add_argument("output", type=Path, help="New CSV path")
    args = parser.parse_args()
    export(args.source, args.output)


if __name__ == "__main__":
    main()
