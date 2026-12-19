"""Recompute historical paired counts. Standard library only, no model needed."""

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from itertools import product
from pathlib import Path


def placement(i):
    """Replay binding_data.make_group at 4a47cc5 up to its order draw."""
    rng = random.Random(hashlib.sha256(f"family-92417-{i}".encode()).hexdigest())
    rng.sample(list("123456789"), 4)
    sources = rng.sample(["A", "B"], 2)
    rng.randrange(100, 900)
    rng.sample(range(100, 999), 8)
    rng.sample(range(60), 8)
    return sources, rng.sample([0, 1], 2)[0] == 0


def historical(path):
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    settings = summary["settings"]
    if (settings["seed"], settings["gap"], settings["mode"]) != (92417, 6, "copy"):
        raise ValueError("this reanalysis is for the uploaded source study only")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest["code"]["binding_data"]
        != "f2bff9d97f11eb0eda3b71a6e078e255bb26eed53bec453e664c7b9a7e870a04"
    ):
        raise ValueError("unrecognized historical generator")
    n = settings["n"]
    with (path / "paired.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {(int(x["family"]), int(x["depth"]), int(x["query"])): x for x in rows}
    if len(index) != len(rows) or set(index) != set(product(range(n), range(4), (1, -1))):
        raise ValueError("expected a complete, unique 4 by 2 grid per task")

    def state(i, d):
        early, late = (index[i, d, q] for q in (1, -1))
        sources, first = placement(i)
        if [early["requested_source"], late["requested_source"]] != sources:
            raise ValueError("source order disagrees with historical generator")
        m, v = float(early["margin"]), float(late["margin"])
        pair = early["choice"], late["choice"]
        ok = pair == ("foil", "correct")
        a, b, c, e = [
            float(x[key] or "nan") for key in ("natural_pre", "natural_end") for x in (early, late)
        ]
        valid = (
            ok
            and bool(early["prefix"])
            and early["prefix"] == late["prefix"]
            and all(map(math.isfinite, (a, b, c, e)))
        )
        return dict(
            route_hits=int(early["route_exact"]) + int(late["route_exact"]),
            tool_hits=pair.count("correct"),
            both=pair == ("correct", "correct"),
            fixed_late=ok,
            response_pos=m + v > 0,
            moving_in_fixed=ok and m + v > 0,
            strict_moving=ok and m + v > 0 and m < 0 < v,
            same_prefix_fixed=valid,
            both_turn=valid and a > 0 > b and c < 0 < e,
            target_first=first,
            early_hit_first=first and pair[0] == "correct",
            target_second=not first,
            early_hit_second=not first and pair[0] == "correct",
        )

    table = [[state(i, d) for d in range(4)] for i in range(n)]
    for d in range(4):
        counts = {key: sum(x[d][key] for x in table) for key in table[0][d]}
        old = summary["patterns"][str(d)]
        if (counts["both"], counts["fixed_late"]) != (old["both_correct"], old["always_last"]):
            raise ValueError("disagreement with archived counts")
        # These last coefficients need cells absent from paired.csv. Read
        # explicitly from the original report, never reconstruct by imputation.
        coeffs = {
            key: summary["estimates"][f"depth{d}/{key}"]["mean"]
            for key in ("factor_binding", "factor_recency", "entity")
        }
        yield dict(
            model=path.parents[1].name,
            depth=d,
            families=n,
            **counts,
            d0_both_to_d_late=sum(x[0]["both"] and x[d]["fixed_late"] for x in table),
            late_all_depths=sum(all(y["fixed_late"] for y in x) for x in table),
            **coeffs,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results/source_study",
    )
    base = p.parse_args().root
    rows = [
        r for model in ("qwen1_7b", "qwen4b", "qwen8b") for r in historical(base / model / "confirm/run")
    ]
    w = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
