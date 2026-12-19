"""Compute contrasts within complete task grids before resampling tasks."""

from collections import defaultdict
from math import isfinite

from explorations.design_pairs import KEYS, cells


def avg(rows, fn):
    return sum(fn(r) for r in rows) / len(rows)


def check(rows, part, i):
    expected = set(cells(part))
    actual = {tuple(r[k] for k in KEYS) for r in rows}
    if (
        len(rows) != len(expected)
        or actual != expected
        or any(r["family"] != i or r["mode"] != part for r in rows)
    ):
        raise ValueError(f"Missing, duplicate or mislabelled rows: {part}, task {i}")


def select(rows, **where):
    selected = [r for r in rows if all(r[k] == v for k, v in where.items())]
    if not selected:
        raise ValueError(f"Empty cell {where}")
    return selected


def pairs(rows, exclude):
    table = defaultdict(list)
    for r in rows:
        table[tuple(r[k] for k in KEYS if k != exclude)].append(r)
    return table.values()


def behavior(rows):
    """Rows contain one cue and one intervention arm at a time."""
    two = []
    for pair in pairs(rows, "q"):
        a, b = sorted(pair, key=lambda r: -r["q"] * r["o"])
        if (
            a["q"] != -b["q"]
            or a["gold"] != b["foil"]
            or a["foil"] != b["gold"]
            or a["history"] != b["history"]
        ):
            raise ValueError("Mismatched opposite requests")
        early, late = a["choice"], b["choice"]
        two.append(
            dict(
                both=early == late == "correct",
                fixed_late=early == "foil" and late == "correct",
                fixed_early=early == "correct" and late == "foil",
                early_correct=early == "correct",
                late_correct=late == "correct",
                strict_margin_both=min(a["margin"], b["margin"]) > 0,
            )
        )
    return dict(
        B=avg(rows, lambda r: r["margin"]),
        R=avg(rows, lambda r: -r["q"] * r["o"] * r["margin"]),
        **{
            k: avg(rows, lambda r: r["choice"] == k)
            for k in ("correct", "foil", "other", "invalid")
        },
        **{k: avg(two, lambda r: r[k]) for k in two[0]},
    )


def changes(before, after):
    # Each caller supplies aligned lists keyed by all non-treatment factors.
    if len(before) != len(after):
        raise ValueError("Unmatched treatment")
    a = b = 0
    for x, y in zip(before, after):
        if any(x[k] != y[k] for k in ("family", "d", "v", "o", "q", "alt", "gold", "foil")):
            raise ValueError("Treatment changed requested value")
        a += x["choice"] != "correct" and y["choice"] == "correct"
        b += x["choice"] == "correct" and y["choice"] != "correct"
    n = len(before)
    return dict(rescue=a / n, damage=b / n, changed=(a + b) / n, net=(a - b) / n)


def summarize(rows, part, metrics):
    out = {}
    for d in (0, 3):
        sides = []
        for slot in (1, 2):
            sub = select(rows, d=d, slot=slot)
            val = metrics(sub)
            sides.append(val)
            for k, v in val.items():
                out[f"d{d}/s{slot}/{k}"] = v
            # Also check changing only the requested item with the same history.
            if part != "anchor":
                for alt in (0, 1):
                    for k, v in metrics(select(sub, alt=alt)).items():
                        out[f"d{d}/item{alt}/s{slot}/{k}"] = v
        first, second = sides
        for k, v in first.items():
            out[f"d{d}/s1_minus_s2/{k}"] = v - second[k]
            out[f"d{d}/mean/{k}"] = (v + second[k]) / 2
            if part != "anchor":
                for slot0 in (1, 2):
                    # X is first in block iff Y is second. Hold the history fixed.
                    out[f"d{d}/fixed_history_xslot{slot0}/s1_minus_s2/{k}"] = (
                        out[f"d{d}/item{slot0 - 1}/s1/{k}"] - out[f"d{d}/item{2 - slot0}/s2/{k}"]
                    )
    for k in first:
        out["depth_by_slot/" + k] = out["d0/s1_minus_s2/" + k] - out["d3/s1_minus_s2/" + k]
    if not all(isfinite(x) for x in out.values()):
        raise ValueError("Non-finite estimate")
    return out
