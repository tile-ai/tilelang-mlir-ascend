"""Manage an autopilot project or its search ledger."""

import argparse
import sys

from . import projectctl, searchctl


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="python -m tilelang_harness.autopilot", description=__doc__)
    parser.add_argument("command", choices=("project", "search"))
    command = parser.parse_args(argv[:1]).command
    if command == "project":
        return projectctl.main(argv[1:])
    return searchctl.main(argv[1:])
