"""Exploratory within-task comparisons of H1 partner controls between checkpoints."""
from __future__ import annotations

from pathlib import Path
import argparse

from .data import read_jsonl
from .cache import dump, load
from .h1_eval import development, ERROR_KINDS
from .metrics import compare

CONTRASTS = (("link", "peer"), ("link", "rotate_state"), ("link", "rotate_text"),
             ("link", "no_length"), ("no_length", "no_length_rotated"))


def differences(root, seed, dataset):
    names = sorted({k for pair in CONTRASTS for k in pair})
    by_arm = {arm: read_jsonl(root / (dataset + "_factors") / str(seed) / (arm + ".jsonl"))
              for arm in names}
    if len({len(v) for v in by_arm.values()}) != 1:
        raise ValueError("Mismatched inputs")
    out = {}
    for a, b in CONTRASTS:
        subset = []
        for r, s in zip(by_arm[a], by_arm[b]):
            if any(r[k] != s[k] for k in ("uid", "sid", "positive")):
                raise ValueError("Unpaired events")
            if dataset == "cp" and development(r["sid"]):
                continue
            row = dict(uid=r["uid"], sid=r["sid"])
            for k in ("hit1", "caught", "false_alarm"):
                row[k] = int(r[k]) - int(s[k])
            subset.append(row)
        out[a + "_minus_" + b] = subset
    return out


def run(root, dataset):
    models = ["Qwen3-1.7B", "Qwen3-4B"]
    info = [load(root / m / (dataset + "_factors") / "manifest.json") for m in models]
    if any(info[0][k] != info[1][k] for k in ("plan_sha", "seeds", "alpha", "partition", "test")):
        raise ValueError("Compare matched models only")
    seeds = info[0]["seeds"]
    arrays = [[differences(root / m, s, dataset) for s in seeds] for m in models]
    def one(skip_error=False):
        out = {}
        for k in arrays[0][0]:
            sets = [[[row for row in z[k] if not skip_error or not row["uid"].endswith(ERROR_KINDS)]
                     for z in arm] for arm in arrays]
            out[k] = compare(sets[0], sets[1], 4000, 241)
        return out
    summary = dict(first=models[0], second=models[1], seeds=seeds, delta_of_deltas=one())
    if dataset == "cp":
        summary["no_error_delta_of_deltas"] = one(True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh output")
    dump(args.out, {d: run(args.root, d) for d in ("cp", "inj")})
