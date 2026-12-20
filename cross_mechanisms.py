"""Run the same parts sequentially in separate processes to release GPU memory."""

import argparse
from pathlib import Path
import subprocess
import sys

from run_mechanisms import STAGES, PARTS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    p.add_argument("--stage", default="smoke", choices=STAGES)
    p.add_argument("--style", default="native", choices=("native", "plain"))
    p.add_argument("--parts", nargs="+", choices=PARTS, default=["track"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, default=Path("outputs/mechanisms"))
    p.add_argument("--audit", action="store_true")
    p.add_argument("--n", type=int)
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    names = [x.resolve().name for x in (a.left, a.right)]
    if names[0] == names[1]:
        p.error("Use two distinct model directory names")
    n, seed = STAGES[a.stage]
    if a.n is not None:
        n = a.n
    if a.seed is not None:
        seed = a.seed
    common = [sys.executable, str(Path(__file__).with_name("run_mechanisms.py"))]
    tag = f"{a.stage}-{a.style}-g6-s{seed}-n{n}"
    for path in (a.left, a.right):
        cmd = common + [
            "--model",
            str(path),
            "--out",
            str(a.out),
            "--stage",
            a.stage,
            "--style",
            a.style,
            "--device",
            a.device,
            "--n",
            str(n),
            "--seed",
            str(seed),
            "--parts",
            *a.parts,
        ]
        subprocess.run(cmd + (["--audit"] if a.audit else []), check=True)
    if not a.audit:
        for part in a.parts:
            where = a.out / "comparison" / ("-vs-".join(names)) / tag
            subprocess.run(
                common
                + [
                    "--compare",
                    *[str(a.out / name / tag / part) for name in names],
                    "--out",
                    str(where),
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
