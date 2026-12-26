"""Run from the repository root with python -m experiments.histoflow_four."""
from argparse import ArgumentParser, ArgumentTypeError
from pathlib import Path

from .cache import extract, make_plan
from .data import canonical


def arms(text):
    options = ["peer", "transition", "binding", "response"]
    selected = options if text == "all" else text.split(",")
    if len(set(selected)) != len(selected) or not set(selected) <= set(options):
        raise ArgumentTypeError(f"Expected all or distinct comma-separated values from {options}")
    return selected


def main():
    parser = ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="cmd", required=True)
    inspect = cmd.add_parser("plan", help="Inspect grouped splits without loading a model")
    build = cmd.add_parser("extract", help="Measure natural and counterfactual features")
    fit = cmd.add_parser("score", help="Train, calibrate, rank and evaluate")
    for p in (inspect, build):
        p.add_argument("--controlled", action="store_true", help="Built-in four-depot switch test")
        p.add_argument("--train", type=Path)
        p.add_argument("--test", type=Path)
        p.add_argument("--train-groups", type=int, default=0)
        p.add_argument("--test-groups", type=int, default=0)
        p.add_argument("--split-seed", type=int, default=142)
        p.add_argument("--strip-templates", action="store_true", help="Remove synthetic BFCL status/result text")
    for p in (build, fit):
        p.add_argument("--out", required=True, type=Path)
        p.add_argument("--device", default="cpu")
        p.add_argument("--arms", type=arms, default="all" if p == build else None,
                       help="all or a comma-separated subset of peer,transition,binding,response")
    build.add_argument("--model", type=Path, required=True, help="Local model directory")
    build.add_argument("--revision", default="local", help="Record weight provenance, e.g. commit ID")
    build.add_argument("--dtype", choices=("auto", "float32", "bfloat16", "float16"), default="auto")
    build.add_argument("--max-length", type=int, default=16384)
    build.add_argument("--layers", type=int, nargs=4, help="Four distinct zero-based layer indices")
    build.add_argument("--delta", type=float, default=.25)
    build.add_argument("--chunk", type=int, default=2, help="H4 interventions per replay")
    build.add_argument("--prefill", type=int, default=512)
    fit.add_argument("--cache", type=Path, required=True)
    fit.add_argument("--source", type=Path, help="Optional other domain for clean training and calibration")
    fit.add_argument("--target-cal", action="store_true", help="Use target's held-out clean calibration split")
    fit.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    fit.add_argument("--epochs", type=int, default=140)
    fit.add_argument("--k-z", type=int, default=16)
    fit.add_argument("--k-t", type=int, default=8)
    fit.add_argument("--alpha", type=float, default=.10)
    fit.add_argument("--aggregation", choices=("soft_margin", "raw_max"), default="soft_margin")
    fit.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.cmd == "plan":
        print(canonical(make_plan(args)[1]))
    elif args.cmd == "extract":
        extract(args)
    else:
        from .score import score
        score(args)


if __name__ == "__main__":
    main()
