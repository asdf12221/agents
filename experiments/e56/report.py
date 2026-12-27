"""Paired analysis. Resample source families, not rows, messages or seeds."""

from __future__ import annotations
from collections import defaultdict
import csv
import numpy as np
from .sources import write
from .evaluate import POLICIES

PAIRS = (
    ("e5", "e3plus"),
    ("e6", "e3"),
    ("e6", "e3repeat"),
    ("e5", "e3"),
    ("e3", "e0"),
    ("e5", "e0"),
    ("e6", "e0"),
)


def paired(rows, x, y):
    if len(x) != len(rows) or len(y) != len(rows) or not rows:
        raise ValueError("unpaired results")
    groups = defaultdict(list)
    wins = losses = 0
    for r, u, v in zip(rows, x, y):
        d = int(u) - int(v)
        groups[r["family"]].append(d)
        wins += int(d > 0)
        losses += int(d < 0)
    g = len(groups)
    totals = np.array([sum(a) for a in groups.values()])
    counts = np.array([len(a) for a in groups.values()])
    bounds = [None, None]
    if g > 1:
        idx = np.random.default_rng(17043).integers(g, size=(4000, g))
        bs = 100 * totals[idx].sum(1) / counts[idx].sum(1)
        bounds = np.quantile(bs, [0.025, 0.975]).tolist()
    return dict(
        n=len(rows),
        families=g,
        wins=wins,
        losses=losses,
        delta_pp=100 * (wins - losses) / len(rows),
        lo95=bounds[0],
        hi95=bounds[1],
    )


def report(rows, out):
    if not rows or len({r["uid"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate results")
    n = len(rows)

    def flags(side, name, key="ok"):
        return [r[side]["arms"][name][key] for r in rows]

    def bits(name, key, side="polluted"):
        return [r[side]["loc"][name][key] for r in rows]

    def both(x, y):
        return sum(bool(a and b) for a, b in zip(x, y))

    def neg(x):
        return [not b for b in x]

    cp = flags("clean", "vanilla")
    pp = flags("polluted", "vanilla")
    induced = [bool(c and not p) for c, p in zip(cp, pp)]
    families = len({r["family"] for r in rows})
    matched = sum(r["matched"] for r in rows)
    common = dict(n=n, families=families, matched=matched, induced=sum(induced))
    loc = []
    repair = []
    diffs = []
    names = list(rows[0]["polluted"]["loc"])
    for name in names:
        hits = bits(name, "turn_hit")
        alert = bits(name, "fire")
        loc.append(
            dict(
                detector=name,
                **common,
                message_hits=sum(bits(name, "message_hit")),
                turn_hits=sum(hits),
                turn_hit_rate=sum(hits) / n,
                turn_hits_induced=both(induced, hits),
                clean_flags=sum(bits(name, "fire", "clean")),
                polluted_flags=sum(alert),
                flagged_turn_hits=both(hits, alert),
            )
        )
    for name in ["vanilla"] + [a + "_" + p for a in names for p in POLICIES]:
        clean = flags("clean", name)
        polluted = flags("polluted", name)
        repair.append(
            dict(
                arm=name,
                **common,
                polluted_ok=sum(polluted),
                polluted_acc=sum(polluted) / n,
                clean_ok=sum(clean),
                both_ok=both(clean, polluted),
                induced_rescued=both(induced, polluted),
                induced_rescued_clean_preserved=sum(
                    a and b and c for a, b, c in zip(induced, polluted, clean)
                ),
                polluted_rescue=both(neg(pp), polluted),
                polluted_harm=both(pp, neg(polluted)),
                clean_initial_ok=sum(cp),
                clean_harm=both(cp, neg(clean)),
                clean_gain=both(neg(cp), clean),
                polluted_triggers=sum(flags("polluted", name, "triggered")),
                clean_triggers=sum(flags("clean", name, "triggered")),
                polluted_invalid=sum(flags("polluted", name, "invalid")),
                clean_invalid=sum(flags("clean", name, "invalid")),
            )
        )
        if name != "vanilla":
            diffs.append(
                dict(
                    metric="polluted_ok",
                    arm=name,
                    reference="vanilla",
                    **paired(rows, polluted, pp),
                )
            )
    for a, b in PAIRS:
        if a not in names or b not in names:
            continue
        for key in ("message_hit", "turn_hit"):
            diffs.append(
                dict(
                    metric=key,
                    arm=a,
                    reference=b,
                    **paired(rows, bits(a, key), bits(b, key)),
                )
            )
        for policy in POLICIES:
            x, y = a + "_" + policy, b + "_" + policy
            for side in ("polluted", "clean"):
                diffs.append(
                    dict(
                        metric=side + "_ok",
                        arm=x,
                        reference=y,
                        **paired(rows, flags(side, x), flags(side, y)),
                    )
                )
    for name, data in (
        ("localization", loc),
        ("generation", repair),
        ("contrasts", diffs),
    ):
        with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, list(data[0]))
            w.writeheader()
            w.writerows(data)
    write(
        out / "summary.json",
        dict(**common, localization=loc, generation=repair, contrasts=diffs),
    )
    for row in repair:
        if row["arm"] == "vanilla" or row["arm"].endswith("_strict"):
            print(
                row["arm"],
                "polluted",
                row["polluted_ok"],
                "/",
                n,
                "rescued",
                row["induced_rescued"],
                "/",
                sum(induced),
                "clean harm",
                row["clean_harm"],
                "/",
                sum(cp),
            )
    return common
