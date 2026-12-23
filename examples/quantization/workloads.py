"""Standalone cases shared by correctness tests and latency measurements."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from . import __all__ as public_ops
from . import ops
from .int4_quant import validate_group_size

MANIFEST = Path(__file__).with_name("manifest_cases.json")
DTYPES = {str(dtype).split(".")[-1]: dtype for dtype in ops.FLOAT_DTYPES}


@dataclass(frozen=True)
class Case:
    """One fully expanded workload, including its stable source index."""

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    label: str
    index: int
    group_size: int = 128

    def __post_init__(self):
        if self.name not in public_ops:
            raise ValueError(f"unknown operation {self.name}")
        rank = 4 if self.name == "FP8QuantFwdOp" else 2
        if len(self.shape) != rank or any(
            type(d) is not int or d <= 0 for d in self.shape
        ):
            raise ValueError(f"expected {rank} positive dimensions")
        if self.dtype not in ops.FLOAT_DTYPES:
            raise ValueError(f"unsupported dtype {self.dtype}")
        if not self.label:
            raise ValueError("missing workload label")
        if self.name == "INT4QuantPerGroupFwdOp":
            validate_group_size(self.group_size)
            if self.shape[-1] % self.group_size:
                raise ValueError("group_size must divide K")

    @property
    def is_decode(self) -> bool:
        return "Dequant" in self.name

    @property
    def dtype_name(self) -> str:
        return str(self.dtype).split(".")[-1]

    @property
    def id(self) -> str:
        return f"{self.name}-spec{self.index}-{self.dtype_name}"

    @property
    def options(self) -> dict:
        if self.is_decode:
            return {"out_dtype": self.dtype}
        if self.name == "INT4QuantPerGroupFwdOp":
            return {"group_size": self.group_size}
        return {}

    def operator(self):
        """Construct the public class with the options relevant to it."""
        return getattr(ops, self.name)(**self.options)

    @property
    def scale_shape(self) -> tuple[int, ...]:
        if self.name == "FP8QuantFwdOp":
            return self.shape[:-1]
        m, k = self.shape
        if self.name == "FP8QuantPerBlockFwdOp":
            return ((m + 127) // 128, (k + 127) // 128)
        if self.name == "INT4QuantPerGroupFwdOp":
            return (m * k // self.group_size, 2)
        if "Tensor" in self.name:
            return (1,)
        if "Block" in self.name:
            return (m, (k + 127) // 128)
        return (m,)

    def inputs(self, device="cpu") -> tuple[torch.Tensor, ...]:
        """Generate the original distributions without a TileOPs installation."""
        if self.is_decode:
            q = torch.randint(-127, 128, self.shape, device=device, dtype=torch.int8)
            scale = torch.rand(self.scale_shape, device=device, dtype=torch.float32)
            return q, scale * 0.01 + 1e-4
        x = torch.randn(self.shape, dtype=self.dtype, device=device)
        if self.name == "SmoothQuantFwdOp":
            smooth = torch.rand(self.shape[-1], device=device, dtype=torch.float32)
            return x, smooth + 0.5
        return (x,)

    @classmethod
    def from_record(cls, index: int, record: dict):
        """Reject malformed rows instead of silently dropping a dtype or group."""
        name = record["op"]
        dtype_key = "out_dtype" if "Dequant" in name else "dtype"
        keys = {"op", "label", "shape", dtype_key}
        if name == "INT4QuantPerGroupFwdOp":
            keys.add("group_size")
        if set(record) != keys:
            raise ValueError(
                f"spec{index} unexpected or missing fields: {set(record) ^ keys}"
            )
        return cls(
            name=name,
            shape=tuple(record["shape"]),
            dtype=DTYPES[record[dtype_key]],
            label=record["label"],
            index=index,
            group_size=record.get("group_size", 128),
        )


def load_cases(path: Path = MANIFEST) -> tuple[Case, ...]:
    """Preserve the ordering of the original 71 expanded manifest entries."""
    data = json.loads(path.read_text(encoding="utf-8"))
    seen = set()
    cases = []
    for i, record in enumerate(data["cases"]):
        case = Case.from_record(i, record)
        key = (case.name, case.shape, case.dtype, case.group_size, case.label)
        if key in seen:
            raise ValueError(f"duplicate manifest entry {case.id}")
        seen.add(key)
        cases.append(case)
    return tuple(cases)
