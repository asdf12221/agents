"""Source-paired statistics. Never treat messages, paired views or seeds as new tasks."""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
import numpy as np
from .io import write
from .repair import ARMS, POLICIES
from .length import FORMATS

PRIMARY = ("e5_depth", "e0_flow")


def table(out, name, records):
    if not records:
        return
    fields = list(dict.fromkeys(k for r in records for k in r))
    tmp = out / (name + ".csv.partial")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(out / (name + ".csv"))


def paired(families, deltas):
    if len(families) != len(deltas):
        raise ValueError("unpaired inputs")
    grouped = defaultdict(list)
    for f, d in zip(families, deltas):
        grouped[f].append(float(d))
    v = np.array([np.mean(grouped[f]) for f in sorted(grouped)])
    n = len(v)
    if not n:
        return dict(n=0, delta_pp=None, lo95=None, hi95=None)
    w, losses = int((v > 0).sum()), int((v < 0).sum())
    bounds = (None, None)
    if n > 1:
        boot = np.random.default_rng(17043).integers(n, size=(4000, n))
        bounds = np.quantile(100 * v[boot].mean(1), [0.025, 0.975]).tolist()
    result = dict(
        n=n,
        wins=w,
        losses=losses,
        delta_pp=float(100 * v.mean()),
        lo95=bounds[0],
        hi95=bounds[1],
    )
    if all(abs(x) in (0, 1) for x in v):
        total = w + losses
        result["p_exact"] = min(
            1.0,
            2 * sum(math.comb(total, j) for j in range(min(w, losses) + 1)) / 2**total,
        )
    return result


def holm(pairs):
    order = sorted(pairs, key=lambda x: x["p_exact"])
    past = 0.0
    for i, r in enumerate(order):
        past = max(past, min(1.0, (len(order) - i) * r["p_exact"]))
        r["p_holm"] = past


def ok(r, a="vanilla", side="polluted"):
    return int(r[side]["arms"][a]["ok"])


def induced(r):
    return ok(r, side="clean") and not ok(r)


def hit(r, a):
    return int(r["polluted"]["loc"][a]["hit"])


def compare(rows, fn):
    return paired([r["family"] for r in rows], [fn(r) for r in rows])


def report(rows, out, cohort):
    if not rows or len({r["family"] for r in rows}) != len(rows):
        raise ValueError("A cohort needs one pair per source")
    good = [r for r in rows if r["matched"]]
    groups = dict(
        all=rows,
        matched=good,
        token_aligned=[
            r for r in good if all(r[s]["aligned"] for s in ("polluted", "clean"))
        ],
        competition=[r for r in good if "gap" in r["length"]],
        reversed=[r for r in good if r["length"]["group"] == "shorter"],
        near=[r for r in good if r["length"].get("near")],
        same_tool=[r for r in good if r["length"].get("same_tool")],
    )
    metrics, contrasts = [], []
    for group, sub in groups.items():
        if not sub:
            continue
        bad = [r for r in sub if induced(r)]
        common = dict(
            cohort=cohort,
            group=group,
            n=len(sub),
            matched=sum(r["matched"] for r in sub),
            induced=len(bad),
            vanilla=sum(ok(r) for r in sub),
            clean_initial=sum(ok(r, side="clean") for r in sub),
        )
        for key in ARMS:
            for policy in POLICIES:
                a = key + "_" + policy
                metrics.append(
                    dict(
                        **common,
                        arm=a,
                        hits=sum(hit(r, key) for r in sub),
                        hit_bad=sum(hit(r, key) for r in bad),
                        hit_and_trigger_bad=sum(
                            hit(r, key) and r["polluted"]["arms"][a]["triggered"]
                            for r in bad
                        ),
                        hit_and_rescue_bad=sum(hit(r, key) * ok(r, a) for r in bad),
                        miss_and_rescue_bad=sum(
                            (1 - hit(r, key)) * ok(r, a) for r in bad
                        ),
                        triggered=sum(
                            r["polluted"]["arms"][a]["triggered"] for r in sub
                        ),
                        clean_triggered=sum(
                            r["clean"]["arms"][a]["triggered"] for r in sub
                        ),
                        polluted_ok=sum(ok(r, a) for r in sub),
                        rescue=sum(ok(r, a) > ok(r) for r in sub),
                        harm=sum(ok(r, a) < ok(r) for r in sub),
                        rescued_induced=sum(ok(r, a) for r in bad),
                        rescued_clean_preserved=sum(
                            ok(r, a) * ok(r, a, "clean") for r in bad
                        ),
                        clean_harm=sum(
                            ok(r, a, "clean") < ok(r, side="clean") for r in sub
                        ),
                        clean_gain=sum(
                            ok(r, a, "clean") > ok(r, side="clean") for r in sub
                        ),
                        clean_ok=sum(ok(r, a, "clean") for r in sub),
                        both=sum(ok(r, a) * ok(r, a, "clean") for r in sub),
                        invalid=sum(r["polluted"]["arms"][a]["invalid"] for r in sub),
                        clean_invalid=sum(
                            r["clean"]["arms"][a]["invalid"] for r in sub
                        ),
                    )
                )
        if group not in ("all", "competition", "near", "reversed", "token_aligned"):
            continue
        for a, b in [
            ("e5_depth", "e0"),
            ("e0_flow", "e0"),
            ("e5_depth", "e5"),
            ("e5_turn", "e5"),
            ("e0", "long_call"),
            ("e5_depth", "long_call"),
            ("e0_flow", "long_call"),
            ("e5_depth", "e0_flow"),
            ("e6", "e0"),
            ("e5_depth", "vanilla"),
            ("e0_flow", "vanilla"),
            ("e0", "vanilla"),
        ]:
            tag = dict(cohort=cohort, group=group, arm=a, reference=b)
            if b != "vanilla":
                contrasts.append(
                    dict(
                        **tag,
                        metric="hit",
                        **compare(sub, lambda r: hit(r, a) - hit(r, b)),
                    )
                )
            for p in POLICIES:
                x = a + "_" + p
                y = b + "_" + p if b != "vanilla" else b
                if b != "vanilla":
                    same = [
                        r
                        for r in sub
                        if r["polluted"]["loc"][a]["selected"]
                        == r["polluted"]["loc"][b]["selected"]
                    ]
                    different = [
                        r
                        for r in sub
                        if r["polluted"]["loc"][a]["selected"]
                        != r["polluted"]["loc"][b]["selected"]
                    ]
                    if any(
                        r["polluted"]["arms"][x] != r["polluted"]["arms"][y]
                        for r in same
                    ):
                        raise ValueError("Same intervention gave different outputs")
                    contrasts.append(
                        dict(
                            **tag,
                            metric=p + "_different_turn",
                            **compare(different, lambda r: ok(r, x) - ok(r, y)),
                        )
                    )
                for kind, part, side in [
                    ("behavior", sub, "polluted"),
                    ("clean", sub, "clean"),
                    ("rescue", bad, "polluted"),
                ]:
                    contrasts.append(
                        dict(
                            **tag,
                            metric=p + "_" + kind,
                            **compare(part, lambda r: ok(r, x, side) - ok(r, y, side)),
                        )
                    )
    primary = [
        r
        for r in contrasts
        if r["arm"] in PRIMARY
        and r["group"] == "all"
        and r["reference"] == "e0"
        and r["metric"] == "strict_behavior"
    ]
    holm(primary)
    table(out, "performance", metrics)
    table(out, "paired", contrasts)
    write(
        out / "summary.json",
        dict(
            cohort=cohort,
            n=len(rows),
            matched=len(good),
            induced=sum(bool(induced(r)) for r in rows),
            primary=primary,
            strata=dict(Counter(r["length"]["group"] for r in good)),
            unmatched=[r["uid"] for r in rows if not r["matched"]],
        ),
    )


def crossover(blocks, out):
    """Analyze both manipulated histories on the same source, even when vanilla flips."""
    records = []
    ids = sorted(blocks)
    if not ids or any(set(v) != set(FORMATS) for v in blocks.values()):
        raise ValueError("Incomplete crossover")
    for fmt in FORMATS:
        dest = out / fmt
        dest.mkdir(exist_ok=True, parents=True)
        report([blocks[i][fmt] for i in ids], dest, fmt)
    for name in ARMS:
        for a, b in [("original_long", "insert_long"), ("equal", "insert_long")]:
            x = [blocks[i][a] for i in ids]
            y = [blocks[i][b] for i in ids]
            for metric, fn in [
                ("hit", lambda r: hit(r, name)),
                ("vanilla", lambda r: ok(r)),
                (
                    "rival",
                    lambda r: int(
                        r["intervention"]["rival"]
                        in r["polluted"]["loc"][name]["selected"]
                    ),
                ),
                ("strict", lambda r: ok(r, name + "_strict")),
                ("strict_gain", lambda r: ok(r, name + "_strict") - ok(r)),
                ("fork_gain", lambda r: ok(r, name + "_fork") - ok(r)),
            ]:
                records.append(
                    dict(
                        arm=name,
                        contrast=a + "-" + b,
                        metric=metric,
                        **paired(ids, [fn(p) - fn(q) for p, q in zip(x, y)]),
                    )
                )
            for metric, fn in [
                (
                    "changed_selection",
                    lambda p, q: int(
                        p["polluted"]["loc"][name]["selected"]
                        != q["polluted"]["loc"][name]["selected"]
                    ),
                ),
                (
                    "followed_longer",
                    lambda p, q: int(
                        hit(q, name)
                        and p["intervention"]["rival"]
                        in p["polluted"]["loc"][name]["selected"]
                    ),
                ),
            ]:
                if a == "original_long":
                    rate = paired(ids, [fn(p, q) for p, q in zip(x, y)])
                    records.append(
                        dict(
                            arm=name,
                            contrast=a + "-" + b,
                            metric=metric,
                            n=rate["n"],
                            rate_pct=rate["delta_pp"],
                            lo95=rate["lo95"],
                            hi95=rate["hi95"],
                        )
                    )
    table(out, "crossover", records)
