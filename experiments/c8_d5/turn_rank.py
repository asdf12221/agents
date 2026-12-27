"""Clean-only HistoFlow C8 variants. All localization ends before decoding."""

from __future__ import annotations

import numpy as np

from ..agentflow_traj.data_native import ROLES
from ..d5_replay.legacy import build_atomic_tool_turns
from .detector import (
    SweetSpotFlowDetector,
    agg_layers,
    calibration,
    decide,
    fit_components,
    fuse_clean_standardized,
)

LOCATORS = ("c8", "c8_masked", "c8_linked")
DEFAULT = "c8_linked"
# The zero-channel control and isolated components are diagnostic rankings only.
RANKINGS = LOCATORS + ("c8_zero", "fm_c8", "fm_masked", "fm_linked", "nll")


def turn_view(view):
    """Build the Flow target, outside reference and separate partner condition.

    Recompute references from raw trajectories. Reusing another event's z_diff
    could bring the held-out interaction back through that event's median.
    """
    z = np.asarray(view["z_raw"], dtype=np.float32)
    roles = np.argmax(view["role_oh"], axis=1)
    if len(roles) != len(z) or not np.isfinite(z).all():
        raise ValueError("invalid HistoFlow trajectories")
    groups = build_atomic_tool_turns([{"role": ROLES[i]} for i in roles])
    x, med, mad = (view[k].copy() for k in ("z_diff", "p_med", "p_mad"))
    partner = np.zeros_like(z)
    present = np.zeros((len(z), 1), dtype=np.float32)
    pairs = 0
    for unit in groups:
        if len(unit) < 2:
            # Standalone messages keep the original C8 input.
            continue
        pairs += 1
        outside = np.ones(len(z), dtype=bool)
        outside[unit] = False
        obs = z[outside]
        center = np.median(obs, axis=0) if len(obs) else np.zeros_like(z[0])
        weight = 0.35 if len(obs) == 1 else 1.0
        x[unit] = weight * (z[unit] - center)
        for i in unit:
            med[i] = mad[i] = 0
            if len(obs):
                same = roles[outside] == roles[i]
                pool = (obs[same] if same.any() else obs) - center
                med[i] = np.median(pool, axis=0)
                mad[i] = 1.4826 * np.median(np.abs(pool - med[i]), axis=0)
        # A call sees the mean reply. Each reply sees only its parent call.
        # Use identical centering for both directions and never include self.
        partner[unit[0]] = x[unit[1:]].mean(axis=0)
        partner[unit[1:]] = x[unit[0]]
        present[unit] = 1
    return dict(view, z_diff=x, p_med=med, p_mad=mad, partner=partner, present=present, pairs=pairs)


class LinkedFlow(SweetSpotFlowDetector):
    """Use the original FM estimator, loss, EMA, noise pairs and depth encoder."""

    def __init__(self, *, linked, **kwargs):
        super().__init__(**kwargs)
        self.linked = linked

    def _pack(self, vs):
        x, peers, context = super()._pack(vs)
        link = np.concatenate([v["partner"] for v in vs])
        present = np.concatenate([v["present"] for v in vs])
        if not self.linked:
            link = np.zeros_like(link)
        return (
            x,
            np.concatenate([peers, link], axis=-1),
            np.concatenate([context, present], axis=-1),
        )


def train_histoflow(train, cal, seed, device, epochs=90):
    """Fit on clean source histories and freeze all calibration before inference."""
    if not train or not cal:
        raise ValueError("need independent clean fit and calibration sets")
    base, shape = fit_components(train, seed, device, epochs)
    fit_turns = [turn_view(v) for v in train]
    cal_turns = [turn_view(v) for v in cal]
    fit_pairs = sum(v["pairs"] for v in fit_turns)
    cal_pairs = sum(v["pairs"] for v in cal_turns)
    enabled = bool(fit_pairs and cal_pairs)
    stats = dict(
        fit_turns=fit_pairs,
        cal_turns=cal_pairs,
        linked_enabled=enabled,
        fallback=None if enabled else "c8 (no paired fit or calibration support)",
        epochs=epochs,
        seed=seed,
    )
    models = {}
    if enabled:
        params = dict(epochs=epochs, seed=seed, device=device)
        models["c8_masked"] = SweetSpotFlowDetector(**params)
        models["c8_zero"] = LinkedFlow(linked=False, **params)
        models["c8_linked"] = LinkedFlow(linked=True, **params)
        for model in models.values():
            model.fit(fit_turns)

    def components(views, turns):
        nll = agg_layers(shape.score_layer_nlls(views), "k2_late")
        fm = {"c8": base.score_views(views)}
        for name, model in models.items():
            fm[name] = model.score_views(turns)
        return fm, nll

    fm_ref, nll_ref = components(cal, cal_turns)

    def fuse(name, fm, nll):
        return fuse_clean_standardized(fm_ref[name], nll_ref, fm, nll, w_a=0.5)

    clean_scores = {name: fuse(name, values, nll_ref) for name, values in fm_ref.items()}
    ref = calibration(cal, clean_scores["c8"])

    def predict(views):
        if not views:
            return []
        fm, nll = components(views, [turn_view(v) for v in views] if enabled else [])
        hybrid = {name: fuse(name, values, nll) for name, values in fm.items()}
        streams = {
            **{key: hybrid.get(key, hybrid["c8"]) for key in LOCATORS + ("c8_zero",)},
            "fm_c8": fm["c8"],
            "fm_masked": fm.get("c8_masked", fm["c8"]),
            "fm_linked": fm.get("c8_linked", fm["c8"]),
            "nll": nll,
        }
        if any(len(s) != len(views) for s in streams.values()):
            raise ValueError("HistoFlow view count mismatch")
        records = []
        for j, v in enumerate(views):
            # Keep the legacy single-message index and p-value for v2 controls only.
            pred = decide(v, hybrid["c8"][j], ref)
            pred["variants"] = {
                k: np.asarray(s[j]).tolist() for k, s in streams.items() if k != "c8"
            }
            records.append(pred)
        return records

    return stats, predict, clean_scores


def rank_turns(prompt, turns, pred):
    """One score per interaction, max over messages with the original v2 tie rule."""
    if pred is None or not turns:
        return {k: [] for k in RANKINGS}, []
    streams = {"c8": pred["scores"], **pred["variants"]}
    if set(streams) != set(RANKINGS) or any(
        np.shape(s) != (len(prompt.events),) or not np.isfinite(s).all() for s in streams.values()
    ):
        raise ValueError("invalid HistoFlow event scores")
    lookup = {m: i for i, m in enumerate(prompt.events)}
    stats = []
    for unit, _ in turns:
        indices = [lookup[j] for j in unit]
        scores = {key: float(max(values[i] for i in indices)) for key, values in streams.items()}
        stats.append(dict(messages=unit, **scores))
    ranks = {
        key: sorted(range(len(stats)), key=lambda j: (stats[j][key], j), reverse=True)
        for key in RANKINGS
    }
    return ranks, stats
