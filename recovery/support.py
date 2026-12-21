"""Exploratory overlap-weighted contrast with whole-task bootstrap.
Separate from the stricter within-task matches. Never substitute one for the other."""

from collections import defaultdict
import numpy as np
from .plan import primary


def overlap(rows, n, rescue=False, width=0.5):
    # columns per task: rows, sum of outcomes, sum of margins, each for prior=0,1
    bins = defaultdict(lambda: np.zeros((n, 6)))
    for x in rows:
        if not primary(x) or not x["eligible"]:
            continue
        if rescue:
            if x["actual"]:
                continue
            margin, side, g, y = x["C1"], x["end"], x["ever"], x["center_net"]
        else:
            margin, side, g, y = x["mid"], x["side"], x["prior"], x["actual"]
        if margin >= 0 or side not in ("early", "late"):
            continue
        r = bins[x["schema"], side, int(-margin / width)][x["family"]]
        r[g] += 1
        r[2 + g] += y
        r[4 + g] += margin
    both = [v for v in bins.values() if np.all(v[:, :2].sum(0) > 0)]
    ret = dict(bins=len(bins), common_bins=len(both), width=width)
    if not both:
        return ret
    counts = np.sum(both, axis=0)[:, :2]
    ret.update(rows=counts.sum(0).astype(int).tolist(), tasks=(counts > 0).sum(0).tolist())
    # Only originally overlapping bins can have overlap in a bootstrap sample.
    draws = np.random.default_rng(49031).multinomial(n, np.full(n, 1 / n), size=5000)
    weights = np.vstack((np.ones(n), draws))
    num = np.zeros((len(weights), 3))
    for block in both:
        idx = block[:, :2].sum(1) > 0
        a, b, ya, yb, ma, mb = (weights[:, idx] @ block[idx]).T
        den = np.maximum(a + b, 1)
        num[:, 0] += (a * yb - b * ya) / den
        num[:, 1] += (a * mb - b * ma) / den
        num[:, 2] += a * b / den
    mask = num[1:, 2] > 0
    ret.update(
        difference=float(num[0, 0] / num[0, 2]),
        gap=float(num[0, 1] / num[0, 2]),
        valid_draws=int(mask.sum()),
    )
    if mask.sum() >= 4950 and min(ret["tasks"]) >= 20:
        ret["ci95"] = np.quantile(num[1:, 0][mask] / num[1:, 2][mask], [0.025, 0.975]).tolist()
    return ret
