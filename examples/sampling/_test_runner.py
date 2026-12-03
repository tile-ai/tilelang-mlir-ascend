"""Run disjoint sampling test groups within the example runner's per-script limit."""

import os
import sys
from pathlib import Path

DRAW_TESTS = "philox or draw_stages or sampling_from_probs or SamplingFromProbsFwdOp"
CHAIN_TESTS = "chain_speculative or ChainSpeculativeSamplingFwdOp"
TEST_GROUPS = {
    "masks": f"not ({DRAW_TESTS} or {CHAIN_TESTS})",
    "draws": DRAW_TESTS,
    "chain": CHAIN_TESTS,
}


def run_group(group):
    import pytest

    test_file = Path(__file__).with_name("test_sampling.py")
    sys.path.insert(0, str(test_file.parents[2]))
    os.environ["TILELANG_ASCEND_MODE"] = "Developer"
    return pytest.main(
        [
            str(test_file),
            "-x",
            "-vv",
            "-s",
            f"--confcutdir={test_file.parent}",
            "-k",
            TEST_GROUPS[group],
            *sys.argv[1:],
        ]
    )
