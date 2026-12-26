"""Clean-only H1 variants for the existing one-decision probe cache.

All representations below depend on a single history and clean fit statistics.
They never see identifiers, a paired clean test history, answers or edit labels.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from ..histoflow_v4_slim_v4.flow_v4_slim import HistoFlowV4SlimV4

CALL = 4
ROLES = ("user", "assistant", "tool", "other", "call")
VARIANTS = ("link", "unlinked", "rotated", "link_peers", "no_length", "metadata")
FACTORS = ("link", "rotated", "rotate_state", "rotate_text", "zero_state",
           "no_length", "no_length_rotated")
# One log-mass and one log-density together reveal log(sequence / span length).
# Drop density at all four layers for the no-length sensitivity analysis.
WITHOUT_LENGTH = [i for i in range(28) if i % 7 != 1]


@dataclass
class Events:
    values: np.ndarray
    roles: np.ndarray
    query: np.ndarray
    calls: np.ndarray

    @classmethod
    def parse(cls, view):
        ctx = np.asarray(view["context"], dtype=np.float64)
        x = np.asarray(view["state"], dtype=np.float64)
        if ctx.ndim != 2 or not len(ctx) or ctx.shape[1] != 7 or x.shape != (len(ctx), 4, 7):
            raise ValueError("Expected nonempty [n,7] context and [n,4,7] states")
        roles = ctx[:, :4]
        if (not np.isfinite(ctx).all() or not np.isfinite(x).all()
                or (ctx[:, 4] <= 0).any() or (ctx[:, 5] < 0).any()
                or not np.isin(roles, [0, 1]).all() or not (roles.sum(1) == 1).all()):
            raise ValueError("Invalid state, roles, or lengths")
        role = roles.argmax(1)
        # Structural proxy only. A run of additional tool messages stays unpaired.
        calls = np.flatnonzero((role[:-1] == 1) & (role[1:] == 2))
        role[calls] = CALL
        values = np.column_stack([x.reshape(len(ctx), 28), np.log1p(ctx[:, 4]), ctx[:, 6]])
        query = np.column_stack([np.eye(len(ROLES))[role], np.log1p(ctx[:, 5]), ctx[:, 6]])
        return cls(values, role, query, calls)

    def partners(self, rotate=False):
        result = np.full(len(self.roles), -1, dtype=int)
        replies = self.calls + 1
        if rotate:
            replies = np.roll(replies, 1)
        result[self.calls] = replies
        result[replies] = self.calls
        return result

    def design(self, scaler, variant):
        if variant not in VARIANTS + FACTORS:
            raise ValueError("Unsupported H1 variant")
        z = scaler.transform(self.values, self.roles)
        p = self.partners(rotate=variant in ("rotated", "no_length_rotated"))
        other = np.zeros_like(z)
        if variant != "unlinked":
            other[p >= 0] = z[p[p >= 0]]
        if variant in ("rotate_state", "rotate_text"):
            shift = self.partners(rotate=True)
            cols = slice(0, 28) if variant == "rotate_state" else slice(28, 30)
            other[p >= 0, cols] = z[shift[p >= 0], cols]
        if variant == "zero_state":
            other[:, :28] = 0.
        if variant in ("no_length", "no_length_rotated"):
            target = z[:, WITHOUT_LENGTH]
            other = other[:, WITHOUT_LENGTH + [29]]
        elif variant == "metadata":
            target, other = z[:, 28:29], other[:, 28:]
        else:
            target = z[:, :29]
        cond = [self.query]
        if variant == "link_peers":
            # Keep the opposite side of the exchange separate from the peer pool.
            refs = np.zeros_like(z)
            for i, role in enumerate(self.roles):
                mask = self.roles == role
                mask[i] = False
                if mask.any():
                    refs[i] = np.median(z[mask], axis=0)
            cond.append(refs)
        cond.append(other)
        return target, np.column_stack(cond)


@dataclass
class RoleScaler:
    center: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, x, roles):
        if len(x) < 2 or len(x) != len(roles):
            raise ValueError("Insufficient fit data")
        location, scale = [], []
        for role in range(len(ROLES)):
            data = x[roles == role]
            if len(data) < 8:
                data = x
            med = np.median(data, axis=0)
            mad = 1.4826 * np.median(abs(data - med), axis=0)
            location.append(med)
            scale.append(np.where(mad > 1e-5, mad, np.maximum(data.std(0), 1e-5)))
        return cls(np.asarray(location), np.asarray(scale))

    def transform(self, x, roles):
        return (x - self.center[roles]) / self.scale[roles]


@dataclass
class RoleMetric:
    scaler: RoleScaler
    covariance: np.ndarray

    @classmethod
    def fit(cls, fit_pull, fit_roles):
        a = fit_pull.astype(np.float64)
        scaler = RoleScaler.fit(a, fit_roles)
        ref = np.clip(scaler.transform(a, fit_roles), -10, 10)
        matrices = []
        for role in range(len(ROLES)):
            group = ref[fit_roles == role]
            if len(group) < 8:
                group = ref
            cov = np.atleast_2d(np.cov(group, rowvar=False))
            diag = np.diag(np.maximum(np.diag(cov), 1e-3))
            matrices.append(.85 * cov + .15 * diag + 1e-3 * np.eye(a.shape[1]))
        return cls(scaler, np.stack(matrices))

    def score(self, pull, roles):
        values = np.clip(self.scaler.transform(pull.astype(np.float64), roles), -10, 10)
        out = np.empty(len(values))
        for role in np.unique(roles):
            z = values[roles == role]
            quadratic = np.sum(np.linalg.solve(self.covariance[role], z.T).T * z, axis=1)
            out[roles == role] = np.sqrt(np.maximum(quadratic, 0) / z.shape[1] + 1e-8)
        return out


def role_distance(fit_pull, fit_roles, pull, roles):
    """Regularized Mahalanobis distance of the signed conditional prediction error."""
    return RoleMetric.fit(fit_pull, fit_roles).score(pull, roles)


def linear_errors(b, c, y, w):
    """Same target and conditioning as link, with one clean ridge regressor."""
    mu = c.mean(axis=0)
    sigma = np.maximum(c.std(axis=0), 1e-5)
    train = np.clip((c - mu) / sigma, -8, 8).astype(np.float64)
    test = np.clip((w - mu) / sigma, -8, 8).astype(np.float64)
    center = b.astype(np.float64).mean(axis=0)
    weights = np.linalg.solve(train.T @ train + np.eye(c.shape[1]), train.T @ (b - center))
    return train @ weights + center - b, test @ weights + center - y


class Histories:
    def __init__(self, fit, views):
        self.train = [Events.parse(v) for v in fit]
        self.views = [Events.parse(v) for v in views]
        if not self.train or not self.views:
            raise ValueError("Missing train or evaluation histories")
        self.train_role = np.concatenate([e.roles for e in self.train])
        self.role = np.concatenate([e.roles for e in self.views])
        self.scaler = RoleScaler.fit(np.concatenate([e.values for e in self.train]), self.train_role)
        self.splits = np.cumsum([len(e.roles) for e in self.views[:-1]])

    def split(self, scores):
        if scores.shape != self.role.shape or not np.isfinite(scores).all():
            raise ValueError("Invalid H1 event scores")
        return np.split(scores[:, None], self.splits)

    def design(self, items, variant):
        targets, conditions = zip(*(e.design(self.scaler, variant) for e in items))
        return tuple(np.concatenate(a).astype(np.float32) for a in (targets, conditions))

    def controls(self):
        b, c = self.design(self.train, "link")
        y, w = self.design(self.views, "link")
        fit_error, error = linear_errors(b, c, y, w)
        log_lengths = np.concatenate([e.values[:, 28] for e in self.views])
        lengths = np.rint(np.expm1(log_lengths))
        return dict(
            linear_link=self.split(role_distance(fit_error, self.train_role, error, self.role)),
            role_length=self.split(np.abs(y[:, 28]).astype(float)),
            longest_call=self.split(np.where(self.role == CALL, lengths, 0.)),
            longest_message=self.split(lengths),
        )

    def fit_model(self, variant, seed, args):
        b, c = self.design(self.train, variant)
        model = HistoFlowV4SlimV4(b.shape[1], c.shape[1], epochs=args.epochs, seed=seed,
                                  device=args.device, k_t=args.k_t, k_z=args.k_z, common_noise=True)
        losses = model.fit(b, c)
        if not np.isfinite(losses).all():
            raise ValueError("Invalid Flow loss")
        _, fit_pull = model.extract_residuals(b, c)
        meta = dict(parameters=model.num_parameters(), fit_events=len(b), b_dim=b.shape[1],
                    c_dim=c.shape[1], loss_first=losses[0], loss_last=losses[-1])
        return model, RoleMetric.fit(fit_pull, self.train_role), meta

    def fit_score(self, variant, seed, args):
        start = perf_counter()
        model, metric, meta = self.fit_model(variant, seed, args)
        y, w = self.design(self.views, variant)
        unsigned, pull = model.extract_residuals(y, w)
        scores = metric.score(pull, self.role)
        results = {variant: self.split(scores)}
        if variant == "link":
            l2 = model.score_from_residuals(unsigned, pull, "pull_l2")
            results["link_l2"] = self.split(l2)
        meta["seconds"] = round(perf_counter() - start, 3)
        return results, meta
