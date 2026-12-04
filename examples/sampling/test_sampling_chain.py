"""CI entry point for speculative sampling and accepted-prefix regressions."""

if __name__ == "__main__":
    from _test_runner import run_group

    raise SystemExit(run_group("chain"))
