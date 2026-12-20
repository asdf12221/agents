"""One checkpoint at a time. Pass the reference model (e.g. Qwen3-8B) first."""

import argparse
from pathlib import Path
import subprocess
import sys
from run_retention import STAGES, hashes
from retention.report import compare
from mechanisms.stats import read


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", type=Path, nargs="+")
    ap.add_argument("--stage", choices=STAGES, default="smoke")
    ap.add_argument(
        "--protocols",
        choices=("native", "shared", "legacy"),
        nargs="+",
        default=["native", "shared"],
    )
    ap.add_argument("--out", type=Path, default=Path("outputs/retention"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--audit", action="store_true")
    a = ap.parse_args()
    if a.stage == "replay" and a.protocols != ["legacy"]:
        ap.error("Use --stage replay --protocols legacy to diagnose the prior batch")
    if len({m.resolve().name for m in a.models}) != len(a.models):
        ap.error("Model directories must have distinct names")
    for protocol in a.protocols:
        folders = []
        for m in a.models:
            folder = (
                a.out
                / m.resolve().name
                / (a.stage + "-" + protocol + ("-audit" if a.audit else ""))
            )
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("run_retention.py")),
                    "--model",
                    str(m),
                    "--protocol",
                    protocol,
                    "--stage",
                    a.stage,
                    "--device",
                    a.device,
                    "--out",
                    str(a.out),
                ]
                + (["--audit"] if a.audit else []),
                check=True,
            )
            folders.append(folder)
        if a.audit:
            for i in range(STAGES[a.stage][0]):
                fields = ["semantic", "history", "gold", "foil"] + (
                    [] if protocol == "native" else ["rendered"]
                )
                keys = [
                    sorted(tuple(r[k] for k in fields) for r in read(f / f"{i:05d}.json"))
                    for f in folders
                ]
                if any(x != keys[0] for x in keys):
                    raise ValueError(f"Model inputs differ at task {i}")
        elif protocol != "legacy":
            for other in folders[1:]:
                compare(folders[0], other, a.out, hashes())


if __name__ == "__main__":
    main()
