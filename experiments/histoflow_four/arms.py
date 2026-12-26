"""Separate conditional flows, no learned combination or tuning on target labels."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from experiments.histoflow_v4_slim_v4.flow_v4_slim import HistoFlowV4SlimV4

HYPOTHESES = ("peer", "transition", "binding", "response")


@dataclass
class Design:
    target: np.ndarray      # [events, slots, d]
    condition: np.ndarray   # [events, slots, c]


def matrices(view, name):
    x = np.asarray(view["state"], dtype=np.float32)
    c = np.asarray(view["context"], dtype=np.float32)
    n = len(x)
    if x.shape != (n, 4, 7) or c.shape != (n, 7):
        raise ValueError("Wrong feature dimensions")
    flat = x.reshape(n, -1)
    if name == "peer":
        # Leave-one-out conditioning, before fitting and scoring, rather than
        # subtracting a median from scalar anomaly scores.
        side = np.zeros((n, 2 * flat.shape[1] + 1), dtype=np.float32)
        for i, indices in enumerate(view["peers"]):
            if i in indices or any(j < 0 or j >= n for j in indices):
                raise ValueError("Invalid peer list")
            if indices:
                pool = flat[indices]
                med = np.median(pool, axis=0)
                side[i] = np.r_[med, np.median(np.abs(pool - med), axis=0), np.log1p(len(indices))]
        c = np.column_stack([c, side])
    elif name in ("transition", "no_previous"):
        fixed = np.repeat(c[:, None], 3, axis=1)
        slot = np.broadcast_to(np.eye(3, dtype=np.float32), (n, 3, 3))
        previous = x[:, :-1] if name == "transition" else np.zeros_like(x[:, :-1])
        # Shared net, one conditional likelihood proxy for each adjacent layer pair.
        return Design(x[:, 1:], np.concatenate((fixed, slot, previous), axis=2))
    elif name == "binding":
        flat = np.array(view["change"], dtype=np.float32).reshape(n, -1)
    elif name == "response":
        flat = np.array(view["response"], dtype=np.float32)
        c = np.column_stack([c, x[:, 1]])   # pre-edit pivot features
    elif name != "static":
        raise ValueError(name)
    return Design(flat[:, None], c[:, None])


def controls(view, arms):
    x = np.asarray(view["state"])
    c = np.asarray(view["context"])
    scores = dict(recent=np.arange(len(x), dtype=float), length=c[:, 4], overlap=c[:, 6],
                  write_jump=x[:, -1, 3] - x[:, 0, 3])
    if "peer" in arms:
        scores["peer_distance"] = np.array([
            np.linalg.norm(x[i] - np.median(x[js], axis=0)) if js else 0.
            for i, js in enumerate(view["peers"])])
    if "transition" in arms:
        scores["step_size"] = np.linalg.norm(np.diff(x, axis=1), axis=2).max(axis=1)
    if "binding" in arms:
        scores["change_size"] = np.linalg.norm(view["change"], axis=(1, 2))
    if "response" in arms:
        scores["response_size"] = np.asarray(view["response"])[:, 0]
    return scores


def design(views, arm):
    rows = [matrices(v, arm) for v in views]
    b = np.concatenate([r.target for r in rows])
    c = np.concatenate([r.condition for r in rows])
    if not np.isfinite(b).all() or not np.isfinite(c).all():
        raise ValueError("Non-finite features")
    return b.reshape(-1, b.shape[2]), c.reshape(-1, c.shape[2]), b.shape[1]


def fit_score(fit, views, arm, seed, args):
    """Inputs here are feature-only views. Fit transforms and velocity only on fit."""
    start = perf_counter()
    b, c, slots = design(fit, arm)
    if len(b) < 2:
        raise ValueError("Need at least two clean training examples")
    net = HistoFlowV4SlimV4(b.shape[1], c.shape[1], epochs=args.epochs, device=args.device,
                            seed=seed, k_z=args.k_z, k_t=args.k_t, common_noise=True)
    losses = net.fit(b, c)
    if not np.isfinite(losses).all():
        raise ValueError("Non-finite flow loss")
    train_seconds = perf_counter() - start
    # Normalize the three transition scores separately, using training only.
    def project(y, z):
        a, p = net.extract_residuals(y, z)
        return net.score_from_residuals(a, p, score_mode="pull_l2").reshape(-1, slots)

    y, z, _ = design(views, arm)
    scores = project(y, z)
    if slots > 1:
        reference = project(b, c)
        mid = np.median(reference, axis=0)
        spread = 1.4826 * np.median(np.abs(reference - mid), axis=0)
        scores = (scores - mid) / np.where(spread > 1e-5, spread, np.maximum(reference.std(0), 1e-5))
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite scores")
    by_view = np.split(scores, np.cumsum([len(v["state"]) for v in views[:-1]]))
    info = dict(parameters=net.num_parameters(), targets=len(b), b_dim=b.shape[1], c_dim=c.shape[1],
                seconds=round(train_seconds, 3), loss_first=losses[0], loss_last=losses[-1])
    return by_view, info
