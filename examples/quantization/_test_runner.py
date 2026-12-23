"""Launch a single quantization file as a package-aware pytest suite."""

import os
import sys
from pathlib import Path

import pytest


def run_file(filename: str) -> int:
    """Preserve pytest selection flags and propagate failures to examples/run_all.py."""
    path = Path(filename).resolve()
    sys.path.insert(0, str(path.parent.parent))
    os.environ["TILELANG_ASCEND_MODE"] = "Developer"
    return pytest.main(
        [str(path), "-q", "-s", f"--confcutdir={path.parent}", *sys.argv[1:]]
    )
