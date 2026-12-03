import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from tilelang_harness.autopilot import evidence


PACKAGE = Path(evidence.__file__).resolve().parent


def test_guardrails_and_source_identities():
    for path in PACKAGE.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            content = path.read_bytes().lower()
            for token in (b"ascend", b"cann", b"torch_npu", b"aicpu", b"msprof", b"sys.path"):
                assert token not in content, path

    def hash_files(directory, relative_to):
        return {p.relative_to(relative_to).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in directory.rglob("*.py") if "__pycache__" not in p.parts}

    assert evidence.evaluator_identity() == hash_files(PACKAGE, PACKAGE)
    files = hash_files(PACKAGE, PACKAGE.parent) | hash_files(PACKAGE.parent / "spi", PACKAGE.parent)
    assert evidence.bundle_identity() == hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def test_toolkit_imports_are_independent(tmp_path):
    code = """import sys
import tilelang_harness
import tilelang_harness.spi
assert not any(m.startswith('tilelang_harness.autopilot') for m in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True, cwd=tmp_path,
                   env=dict(os.environ, PYTHONPATH=str(PACKAGE.parents[1])))
