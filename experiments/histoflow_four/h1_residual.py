"""Remove predictable metadata effects before scoring a call/return pair."""
from __future__ import annotations

import numpy as np

from .data import digest
from .h1 import Events, Histories, RoleScaler, WITHOUT_LENGTH, ROLES, CALL
from .metrics import relative, pvalue

ARMS = ("residual", "rotated", "alone", "link", "no_length")
SEEDS = (42, 43, 44)


def design_info(e):
    """Observed nuisance covariates, never the gold span or a clean test twin."""
    n = len(e.roles)
    p = e.partners()
    own = e.values[:, 28:]
    mate = np.zeros_like(own)
    mate[p >= 0] = own[p[p >= 0]]
    return np.column_stack((own, mate, np.arange(n) / max(1, n-1),
                            np.full(n, np.log1p(n)), e.query[:, 5], (p >= 0).astype(float)))


class Adjust:
    """Clean-fit ridge residuals per role. A fixed pooled fallback for rare roles."""

    @staticmethod
    def terms(x, mu, scale):
        z = np.clip((x - mu) / scale, -5, 5)
        return np.column_stack((z, z*z, z[:, 0]*z[:, 1], z[:, 2]*z[:, 3], z[:, 0]*z[:, 2]))

    def __init__(self, events):
        z = np.vstack([design_info(e) for e in events])
        x = np.vstack([e.values[:, WITHOUT_LENGTH] for e in events])
        roles = np.concatenate([e.roles for e in events])
        self.models = {}
        for role in range(len(ROLES)):
            mask = roles == role
            if mask.sum() < 32:
                mask = np.ones_like(mask)
            a, b = z[mask], x[mask]
            mu, sd = a.mean(0), np.maximum(a.std(0), .05)
            f = self.terms(a, mu, sd)
            center = f.mean(0)
            f -= center
            w = np.linalg.solve(f.T @ f + 10*np.eye(f.shape[1]), f.T @ (b-b.mean(0)))
            self.models[role] = mu, sd, center, w, b.mean(0)

    def apply(self, e):
        z = design_info(e)
        values = np.zeros_like(e.values)
        for role in np.unique(e.roles):
            mask = np.flatnonzero(e.roles == role)
            mu, sd, center, w, baseline = self.models[role]
            cols = np.ix_(mask, WITHOUT_LENGTH)
            values[cols] = e.values[cols] - baseline - (self.terms(z[mask], mu, sd) - center) @ w
        # No length, overlap, or position field is directly supplied to the flow.
        return Events(values, e.roles, e.query[:, :len(ROLES)], e.calls)


class Adjusted(Histories):
    def __init__(self, original):
        fit = Adjust(original.train)
        self.train = [fit.apply(x) for x in original.train]
        self.views = [fit.apply(x) for x in original.views]
        self.train_role, self.role = original.train_role, original.role
        self.splits = original.splits
        self.scaler = RoleScaler.fit(np.vstack([e.values for e in self.train]), self.train_role)

    def design(self, items, variant):
        def make(e):
            x = self.scaler.transform(e.values, e.roles)[:, WITHOUT_LENGTH]
            p = e.partners(rotate=variant == "rotated")
            partner = np.zeros_like(x)
            if variant != "alone":
                partner[p >= 0] = x[p[p >= 0]]
            return x, np.column_stack((e.query, partner))
        pairs = [make(e) for e in items]
        return tuple(np.vstack(a).astype(np.float32) for a in zip(*pairs))


def pair_indices(e):
    return [(int(i), int(i)+1) for i in e.calls]


def score_view(e, distance):
    s = relative(distance, "soft_margin")
    pairs = pair_indices(e)
    values = [max(s[i], s[j]) for i, j in pairs]
    return s, pairs, np.asarray(values)


def rank_first(values, uid):
    if not len(values):
        return None
    # A tie key must be shared between variants, have no edit/answer suffix.
    return int(min(range(len(values)), key=lambda j: (-values[j], digest([uid, j]))))


def predict(events, dist, ncal, keys):
    # Calibrate on max over *all messages*. Pair selection abstains on unpaired tops.
    data = [score_view(e, d) for e, d in zip(events, dist, strict=True)]
    if len(keys) != len(data)-ncal or ncal < 1:
        raise ValueError("Unaligned calibration or scoring inputs")
    cal = np.array([a.max() for a, _, _ in data[:ncal]])
    out = []
    for (s, pairs, ranked), key in zip(data[ncal:], keys, strict=True):
        first = rank_first(s, key)
        pair = next((k for k, pair in enumerate(pairs) if first in pair), None)
        pv = pvalue(cal, s[first])
        out.append(dict(top=first, pair=pair, p=pv, alarm=bool(pv <= .10), score=float(s[first]),
                        pair_scores=ranked.tolist(), scores=s.tolist()))
    return out


def by_slot(distances, nfit):
    """Standardize against a fixed slot's clean fitting scores, never calibration/test."""
    x = np.asarray(distances, dtype=float)
    if x.ndim != 2 or x.shape[1] != 8 or nfit < 8 or nfit >= len(x):
        raise ValueError("Require eight messages and at least eight clean fitting histories")
    mu = np.median(x[:nfit], axis=0)
    mad = 1.4826 * np.median(np.abs(x[:nfit]-mu), axis=0)
    return (x[nfit:]-mu)/np.maximum(mad, 1e-5)


def detectors(fit, cal, views, keys, args):
    extra = len(fit) if getattr(args, "slot_gap", False) else 0
    base = Histories(fit, fit[:extra]+cal+views)
    adj = Adjusted(base)
    events = base.views[extra:]
    sizes = len(cal)
    outputs, models = {}, {}
    raw = {}
    for name in ARMS:
        obj = base if name in ("link", "no_length") else adj
        per_seed = []
        models[name] = []
        for seed in SEEDS:
            result, details = obj.fit_score(name, seed, args)
            models[name].append(dict(seed=seed, **details))
            per_seed.append(np.concatenate(result[name])[:, 0])
        agg = np.mean(per_seed, axis=0)
        raw[name] = np.split(agg, base.splits)
        outputs[name] = predict(events, raw[name][extra:], sizes, keys)
        print("scored", name, flush=True)
    if extra:
        a, b, c = [np.asarray(raw[k]) for k in ("residual", "alone", "rotated")]
        for name, distances in {"gap":(a-b)[extra:], "slot_gap":by_slot(a-b,extra),
                                "slot_wrong":by_slot(c-b,extra), "slot":by_slot(a,extra)}.items():
            outputs[name] = predict(events, distances, sizes, keys)
    meta = dict(longest=[np.where(e.roles == CALL, np.rint(np.expm1(e.values[:, 28])), 0.)
                         for e in events],
                overlap=[e.values[:, 29] for e in events],
                last=[np.where(e.roles == CALL, np.arange(len(e.roles))+1., 0.) for e in events])
    for arm, distances in meta.items():
        outputs[arm] = predict(events, distances, sizes, keys)
    return outputs, models
