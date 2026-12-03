"""Command-line interface for the core toolkit."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from . import bench
from .core import operations
from .core.history import dumps_json


def main(argv=None):
    parser = argparse.ArgumentParser(prog="tilelang-harness")
    commands = parser.add_subparsers(dest="command", required=True)
    verbs = {}
    for name in ("roofline", "kb"):
        verb = commands.add_parser(name, argument_default=argparse.SUPPRESS)
        verb.add_argument("--target", required=name != "kb")
        verb.add_argument("--project", metavar="SLUG")
        verb.add_argument("--run", metavar="SLUG")
        history = verb.add_mutually_exclusive_group()
        history.add_argument("--history", metavar="PATH")
        history.add_argument("--no-history", dest="history", action="store_const", const=None)
        verbs[name] = verb

    promote = commands.add_parser("promote", argument_default=argparse.SUPPRESS)
    promote.add_argument("--project", required=True, metavar="SLUG")
    promote.add_argument("--run", required=True, metavar="SLUG")
    promote.add_argument("--evaluation-id", metavar="ID")

    roofline = verbs["roofline"]
    roofline.add_argument("--device", required=True)
    roofline.add_argument("--ops", type=int, required=True)
    roofline.add_argument("--bytes-moved", type=int, required=True)
    roofline.add_argument("--duration-ms", type=float, required=True)
    roofline.add_argument("--actual-ops", type=int)
    roofline.add_argument("--layer-bytes", type=json.loads, metavar="JSON_OBJECT")
    roofline.add_argument("--dtype")
    roofline.add_argument("--engine")

    verbs["kb"].add_argument("--query")
    verbs["kb"].add_argument("--read")
    verbs["kb"].add_argument("--distill", metavar="JSON_OR_@FILE")
    verbs["kb"].add_argument("--kb-backend", metavar="SPEC")
    verbs["kb"].add_argument("--limit", type=int, metavar="N")

    arguments = vars(parser.parse_args(argv))
    name = arguments.pop("command")
    if name == "promote":
        try:
            outcome = bench.promote_evaluation(**arguments)
            print(dumps_json(dict(operation="promote", target=None, ok=True, result=outcome, error=None)))
            return 0
        except (OSError, ValueError) as exc:
            print(dumps_json(dict(operation="promote", target=None, ok=False, result=None, error=str(exc))))
            return 1
    if name == "kb" and "distill" in arguments:
        try:
            raw = arguments["distill"]
            if raw.startswith("@"):
                raw = Path(raw[1:]).read_text(encoding="utf-8")
            arguments["distill"] = json.loads(raw)
            if not isinstance(arguments["distill"], dict):
                raise ValueError("distill must be an object")
        except (OSError, ValueError) as exc:
            print(dumps_json(dict(operation=name, target=arguments.get("target"), ok=False,
                                  result=None, error=str(exc))))
            return 1

    try:
        with redirect_stdout(sys.stderr):
            envelope = getattr(operations, f"run_{name}")(**arguments)
    except OSError as exc:
        print(f"could not write history: {exc}", file=sys.stderr)
        return 1
    print(dumps_json(envelope))
    return 0 if envelope["ok"] else 1
