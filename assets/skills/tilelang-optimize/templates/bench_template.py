"""Copy this file and candidate.py to the operator workspace and run there."""
import argparse
import json
from pathlib import Path

from tilelang_harness.bench import Case, freeze_baseline, resolve_runtime, run_suite
from tilelang_harness.core import RUNTIME_DIR, resolve_project

from candidate import kernel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="vector-square")
    parser.add_argument("--target", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--case", action="append", dest="cases", metavar="NAME",
                        help="select a case for diagnostics; repeat for multiple cases")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    runtime = resolve_runtime(args.target)
    # The backend loads its device extension before torch resolves the device type.
    env = runtime.check_environment()
    if not env["ok"]:
        raise RuntimeError(env["reason"])
    import torch

    device = torch.device(args.device)
    if device.index is not None:
        getattr(torch, device.type).set_device(device)

    root = Path(RUNTIME_DIR) / resolve_project(args.project)
    root.mkdir(parents=True, exist_ok=True)
    spec_path = root / "spec.json"
    if not spec_path.exists():
        spec_path.write_text(json.dumps({"device": args.device, "dtype": "float32",
            "timing": "device launch", "output_initialization": "fresh full overwrite",
            "cases": {"odd-tail": {"size": 1025, "weight": 1}}, "rtol": 1e-5, "atol": 1e-6}, indent=2))
    spec = json.loads(spec_path.read_text())
    if spec["device"] != args.device:
        raise ValueError("selected device must match spec.json")

    def reference(x):
        return x.square()

    def case(size):
        host = torch.linspace(-2, 2, size, dtype=torch.float32)
        expected = host.double().square().float()

        def check(fn):
            # For output arguments, initialize exactly as the model does.
            actual = fn(host.to(args.device)).cpu()
            torch.testing.assert_close(actual, expected, rtol=spec["rtol"], atol=spec["atol"])

        def prepare(fn):
            x = host.to(args.device)
            return lambda: fn(x)

        return Case(check, prepare)

    selected = args.cases or list(spec["cases"])
    if unknown := set(selected) - spec["cases"].keys():
        parser.error(f"unknown cases: {sorted(unknown)}")
    if args.freeze and set(selected) != spec["cases"].keys():
        parser.error("--freeze requires all declared cases")
    options = dict(project=args.project, target=args.target, runtime=runtime, baseline=reference,
                   cases={name: case(spec["cases"][name]["size"]) for name in selected})
    exam = Path(__file__).resolve().relative_to(Path.cwd().resolve())
    if args.freeze:
        result = freeze_baseline(**options, frozen_files=[exam])
    else:
        result = run_suite(**options, candidate=kernel, candidate_files=[exam.with_name("candidate.py")],
                           profile=args.profile)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
