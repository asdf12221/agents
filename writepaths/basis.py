"""Layerwise, task-balanced natural discovery. No edited trajectory is used for fitting."""

from collections import defaultdict
import numpy as np
import torch
from recovery.intervene import locations
from retention.report import path, both
from .plan import RANK, MIN_TASKS


def group(pair):
    a, b = pair
    loc = locations(a)
    z = path(a.r, b.r, a.p, len(a.ctx.blocks))
    mid = min(x.r["trajectory"][2 * len(loc["near"])] for x in pair)
    off = z["p_both"] and mid <= 0
    return dict(event=z["event"], off=off, mid=mid, C0=z["C0"], C1=z["C1"])


def collect(pair, samples, smoke=False):
    a, b = pair
    z = group(pair)
    if not smoke and not (both(a.r, b.r) and z["C1"] > 0):
        return
    name = "recovery" if z["off"] else "acquired" if z["event"] == "acquired" else None
    if name is None and not smoke:
        return
    w = torch.stack(
        [(a.mlp[j].float() - b.mlp[j].float()).flatten() for j in locations(a)["far"]]
    )
    for label in ("recovery", "acquired") if smoke else (name,):
        samples[label].append(w.cpu().numpy())


def readout(ctx):
    # Direct pairwise digit-logit differences in the residual before final RMSNorm.
    ids = [ctx.tok.encode(str(i), add_special_tokens=False) for i in range(10)]
    if any(len(v) != 1 for v in ids) or len({v[0] for v in ids}) != 10:
        raise ValueError("Expected single-token digits")
    w = ctx.model.get_output_embeddings().weight[[v[0] for v in ids]].float()
    norm = ctx.model.model.norm.weight.float()
    return ((w[1:] - w[:1]) * norm).cpu().numpy()


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def fit(arrays, read, smoke=False):
    data = defaultdict(list)
    ids = defaultdict(list)
    for i, task in enumerate(arrays):
        for k, x in task.items():
            if len(x):
                # One prespecified observation per contributing family, no repeated-task weighting.
                data[k].append(x[i % len(x)])
                ids[k].append(i)
    size = min(len(data[k]) for k in ("recovery", "acquired"))
    info = dict(
        tasks=dict(ids),
        used=size,
        rank=1 if smoke else RANK,
        smoke=smoke,
        available=False,
    )
    if size < (1 if smoke else MIN_TASKS):
        return {}, info
    rank = info["rank"]
    q = np.linalg.qr(read.astype(float).T, mode="reduced")[0]
    rng = np.random.default_rng(51943)
    bases = {}
    for label in ("recovery", "acquired", "raw", "random"):
        x = np.stack(data[label if label == "acquired" else "recovery"][:size]).astype(
            float
        )
        if label == "random":
            x = rng.normal(size=x.shape)
        layers = []
        for block in x.transpose(1, 0, 2):
            if label != "raw":
                block = block - (block @ q) @ q.T
            _, s, v = np.linalg.svd(unit(block), full_matrices=False)
            if len(s) < rank or s[rank - 1] < 1e-7:
                info["reason"] = "rank deficient"
                return {}, info
            layers.append(v[:rank])
        bases[label] = np.stack(layers).astype("float32")
    info["available"] = True
    info["overlap"] = {
        k: (
            ((bases[k] @ bases["recovery"].transpose(0, 2, 1)) ** 2).sum((1, 2)) / rank
        ).tolist()
        for k in ("acquired", "random", "raw")
    }
    return bases, info


def project(dx, b):
    return (dx @ b.T) @ b


def orthogonal(dx, b, noise):
    v = noise - project(noise, b)
    return v * dx.norm() / v.norm().clamp_min(1e-20)
