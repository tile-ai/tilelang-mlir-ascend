"""Run the source cases in their original order, preserving spec numbers."""

import json
import os
from collections import Counter
from dataclasses import replace

import pytest
import torch

if __name__ == "__main__":
    if __package__:
        from ._test_runner import run_file
    else:
        from _test_runner import run_file

    raise SystemExit(run_file(__file__))

from . import __all__ as public_ops
from .reference import reference
from .verification import check, compare
from .workloads import MANIFEST, Case, load_cases

CASES = load_cases()


def test_manifest_coverage():
    assert len(CASES) == 71
    assert len({case.id for case in CASES}) == len(CASES)
    assert set(case.name for case in CASES) == set(public_ops)
    assert Counter(case.name for case in CASES) == {
        "INT8QuantPerTensorFwdOp": 8,
        "INT8QuantPerChannelFwdOp": 8,
        "INT8QuantPerBlockFwdOp": 8,
        "INT8DequantPerTensorFwdOp": 7,
        "INT8DequantPerChannelFwdOp": 7,
        "INT8DequantPerBlockFwdOp": 6,
        "SmoothQuantFwdOp": 7,
        "INT4QuantPerGroupFwdOp": 8,
        "FP8QuantPerBlockFwdOp": 7,
        "FP8QuantFwdOp": 5,
    }


def test_workspace_regression_case():
    case = CASES[10]
    assert case.id == "INT8QuantPerChannelFwdOp-spec10-bfloat16"
    assert case.shape == (8192, 28672)
    assert case.label == "llama-70b-mlp-down"


def test_duplicate_cases_are_rejected(tmp_path):
    row = json.loads(MANIFEST.read_text())["cases"][0]
    file = tmp_path / "duplicates.json"
    file.write_text(json.dumps({"cases": [row, row]}))
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(file)


def test_incorrect_dtype_direction():
    with pytest.raises(ValueError, match="missing fields"):
        Case.from_record(
            0,
            dict(
                op="INT8DequantPerTensorFwdOp",
                shape=[2, 128],
                label="bad",
                dtype="float16",
            ),
        )


@pytest.mark.parametrize("shape", [(0, 1), (-1, 3), (1,), (1, 2, 3)])
def test_invalid_manifest_shape(shape):
    with pytest.raises(ValueError, match="positive dimensions"):
        replace(CASES[0], shape=shape)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_reference_contract(case):
    """Exercise all dtype/option combinations cheaply on reduced CPU shapes."""
    shape = (1, 3, 2, case.shape[-1]) if len(case.shape) == 4 else (3, 259)
    if case.name.startswith("INT4"):
        shape = (2, case.group_size * 2)
    small = replace(case, shape=shape)
    assert type(small.operator()).__name__ == small.name
    args = small.inputs()
    outputs = reference(small.name, args, **small.options)
    if small.is_decode:
        assert args[1].shape == small.scale_shape
        assert outputs.dtype == small.dtype and outputs.shape == shape
        return
    q, scale = outputs[::-1] if small.name == "FP8QuantFwdOp" else outputs
    assert scale.dtype == torch.float32 and scale.shape == small.scale_shape
    assert q.dtype == (
        torch.float8_e4m3fn if small.name.startswith("FP8") else torch.int8
    )
    assert q.shape == (
        (shape[0], shape[1] // 2) if small.name.startswith("INT4") else shape
    )


@pytest.mark.parametrize("name", public_ops)
def test_smoke(name, npu):
    shape = (
        (1, 5, 2, 64)
        if name == "FP8QuantFwdOp"
        else (5, 258 if name.startswith("INT4") else 131)
    )
    case = Case(name, shape, torch.float16, "smoke", 0, 86)
    args = case.inputs()
    args[0][0].zero_()
    check(case.operator(), *args)


def test_scale_tolerance_has_no_absolute_floor():
    with pytest.raises(AssertionError):
        compare(
            "INT8QuantPerTensorFwdOp",
            (torch.zeros(1),),
            (torch.tensor([1e-30]),),
            manifest=True,
        )


def test_strict_code_switch(monkeypatch):
    name = "INT8QuantPerChannelFwdOp"
    got = torch.tensor([1], dtype=torch.int8)
    expected = torch.tensor([2], dtype=torch.int8)
    monkeypatch.delenv("TILEOPS_STRICT_CODES", raising=False)
    compare(name, got, expected, manifest=True)
    monkeypatch.setenv("TILEOPS_STRICT_CODES", "1")
    with pytest.raises(AssertionError):
        compare(name, got, expected, manifest=True)


if os.getenv("TILEOPS_QUANT_FULL") == "1":

    @pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
    def test_manifest_accuracy(case, npu):
        check(case.operator(), *case.inputs(), manifest=True)
