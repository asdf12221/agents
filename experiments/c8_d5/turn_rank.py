"""Clean-only calibration of anomaly scores for assistant/tool interactions."""

from __future__ import annotations

import numpy as np

from ..agentflow_traj.data_native import ROLES
from ..d5_replay.legacy import build_atomic_tool_turns


def _units(view):
    roles = [ROLES[i] for i in np.argmax(view["role_oh"], axis=1)]
    return build_atomic_tool_turns([{"role": role} for role in roles])


def _pairs(view):
    """One observation per call, independent of how many tool replies follow it."""
    z = np.asarray(view["z_raw"], dtype=np.float64)
    for unit in _units(view):
        if len(unit) > 1:
            yield z[unit[0]], z[unit[1:]].mean(axis=0)


def _scale(x):
    center = np.median(x, axis=0)
    width = np.median(abs(x - center), axis=0) * 1.4826
    return center, np.maximum(width, 0.05)


class PairRank:
    """Predict reply features from call features separately at each depth.

    Fit only on clean fit views. Use separate clean calibration histories to put
    the two score streams on comparable scales. No test-batch normalization.
    """

    def __init__(self, fit, cal, cal_scores):
        pairs = [pair for view in fit for pair in _pairs(view)]
        self.count = len(pairs)
        if len(cal) != len(cal_scores):
            raise ValueError("calibration length mismatch")
        self.enabled = False
        self.n_cal = 0
        if self.count < 12:
            return
        x, y = (np.stack(a) for a in zip(*pairs))
        self.mx, self.sx = _scale(x)
        self.my, self.sy = _scale(y)
        x = self._design(x)
        y = (y - self.my) / self.sy
        # A separate ridge regression per depth, with an unpenalized intercept.
        eye = np.eye(x.shape[-1])
        eye[-1, -1] = 0
        gram = np.einsum("nki,nkj->kij", x, x)
        self.beta = np.linalg.solve(gram + 0.1 * len(x) * eye, np.einsum("nki,nkj->kij", x, y))
        residual = y - np.einsum("nki,kij->nkj", x, self.beta)
        self.center, self.width = _scale(residual)
        # Compare complete transactions with complete transactions. Standalone
        # assistant messages and orphan tools keep their C8 score unchanged.
        ref = []
        for view, scores in zip(cal, cal_scores):
            for unit in _units(view):
                if len(unit) > 1:
                    ref.append(
                        (max(float(scores[i]) for i in unit), self.surprise(view["z_raw"], unit))
                    )
        self.n_cal = len(ref)
        if len(ref) < 8:
            return
        self.base, self.spread = _scale(np.array(ref))
        self.enabled = True

    def _design(self, x):
        z = np.clip((x - self.mx) / self.sx, -6.0, 6.0)
        return np.concatenate([z, np.ones((*z.shape[:-1], 1))], axis=-1)

    def surprise(self, z, unit):
        x = self._design(np.asarray(z[unit[0]], dtype=np.float64))
        y = (np.asarray(z)[list(unit[1:])].mean(axis=0) - self.my) / self.sy
        err = y - np.einsum("ki,kij->kj", x, self.beta)
        return float(np.log1p(((err - self.center) / self.width) ** 2).mean())

    def combine(self, raw, z, unit):
        if len(unit) < 2 or not self.enabled:
            return raw, None
        surprise = self.surprise(z, unit)
        # Project the reply-surprise score into C8 units before averaging.
        equivalent = self.base[0] + self.spread[0] * (surprise - self.base[1]) / self.spread[1]
        return float((raw + equivalent) * 0.5), surprise


def rank_turns(prompt, turns, pred, view, ranker):
    """All outputs are in original message coordinates, never token or cache IDs."""
    if pred is None or not turns:
        return [], [], []
    scores = np.asarray(pred["scores"])
    z = view["z_raw"]
    if (
        len(scores) != len(prompt.events)
        or len(z) != len(scores)
        or not np.isfinite(scores).all()
        or not np.isfinite(z).all()
    ):
        raise ValueError("invalid event alignment or nonfinite features")
    lookup = {m: i for i, m in enumerate(prompt.events)}
    stats = []
    for unit, _ in turns:
        indices = [lookup[j] for j in unit]
        raw = float(max(scores[indices]))
        joint, surprise = ranker.combine(raw, z, indices)
        if not np.isfinite(joint):
            raise ValueError("nonfinite turn score")
        stats.append(dict(messages=unit, c8=raw, reply=surprise, pair=joint))

    def order(key):
        # Preserve the v2 tie-break (later unit first).
        return sorted(range(len(stats)), key=lambda j: (stats[j][key], j), reverse=True)

    return order("c8"), order("pair"), stats
