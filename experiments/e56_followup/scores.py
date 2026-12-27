"""Preserve the original fused ranks. Recover each frozen component without refitting."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from ..c8_d5.detector import (
    DepthNLLDetector,
    SweetSpotFlowDetector,
    agg_layers,
    fuse_clean_standardized,
)
from ..e56.sources import read, sha, stable
from pilot_v3b_paradigms import _SweetSpotFlowNet
from pilot_v4_nll_variants import _TrajSetLOOMVTNet

FROZEN = ("e0", "e5", "e6")
ALL = FROZEN + ("e3", "e3plus", "e3repeat")


def zscore(x, ref):
    a = np.concatenate(ref)
    scale = max(float(np.quantile(a, 0.75) - np.quantile(a, 0.25)), 1e-4)
    return (np.asarray(x) - np.median(a)) / scale


class Pair:
    def __init__(self, flow, depth, cal_f, cal_d):
        self.flow = flow
        self.depth = depth
        self.cal_f = cal_f
        self.cal_d = cal_d

    def score(self, views):
        f = self.flow.score_views(views)
        d = agg_layers(self.depth.score_layer_nlls(views), "k2_late")
        both = fuse_clean_standardized(self.cal_f, self.cal_d, f, d)
        out = []
        for x, y, z in zip(f, d, both):
            vals = dict(
                flow=zscore(x, self.cal_f), depth=zscore(y, self.cal_d), fused=z
            )
            if any(not np.isfinite(a).all() for a in vals.values()):
                raise ValueError("Nonfinite detector output")
            out.append({k: a.tolist() for k, a in vals.items()})
        return out


def checkpoint(folder, name, device, expected):
    state = torch.load(
        Path(folder) / (name + ".pt"), map_location="cpu", weights_only=True
    )
    meta = state["metadata"]
    if meta != expected:
        raise ValueError("Wrong training split, model or seed: " + name)
    flow = SweetSpotFlowDetector(seed=42, device=device)
    depth = DepthNLLDetector(device=device, use_set_loo=True, full_cov=True, df=4.0)
    flow.ema = _SweetSpotFlowNet(8, 10, 20, 5, ch=64).to(device).eval()
    depth.net = _TrajSetLOOMVTNet(8, 10, 5, h_dim=48, full_cov=True).to(device).eval()
    flow.ema.load_state_dict(state["flow_ema"])
    depth.net.load_state_dict(state["depth_net"])
    for obj, field in [(flow, "flow_stats"), (depth, "depth_stats")]:
        obj.stats = {k: tuple(a.numpy() for a in v) for k, v in state[field].items()}
    return Pair(
        flow,
        depth,
        *[
            [v.numpy() for v in state["calibration_" + key]]
            for key in ("flow", "depth")
        ],
    )


def restore(work, original, bank, device):
    det = read(original / "detection.json")
    run = read(original / "complete.json")
    tag = det["cache_key"]
    if tag != run["train_key"] or run["n"] != 96:
        raise ValueError("E56 anchor must be a completed pilot")
    folder = work / "detectors" / tag[:32]
    ids = read(original / "training.json")["ids"]
    ids["e0"] = bank["split_ids"]["fit"]
    fits, stored, hashes = {}, {}, {}
    for name in ALL:
        path = folder / (name + ".json")
        info = read(path)
        meta = dict(
            arm=name,
            model="qwen3_1.7b",
            seed=42,
            epochs=90,
            fit_hash=stable(ids[name]),
            cal_hash=stable(bank["split_ids"]["cal"]),
            base=tag,
        )
        meta["signature"] = stable(meta)
        if (
            info["signature"] != meta["signature"]
            or sha(folder / (name + ".pt")) != info["checkpoint_sha"]
            or stable(info["predictions"]) != det["r4"][name]["score_sha"]
        ):
            raise ValueError("Changed predictor: " + name)
        hashes[name] = [sha(path), info["checkpoint_sha"]]
        if name in FROZEN:
            fits[name] = checkpoint(folder, name, device, meta)
        stored[name] = info["predictions"]
    return fits, stored, hashes


def select_index(scores, view):
    mask = np.flatnonzero(view["is_non_user"])
    return int(mask[np.argmax(np.asarray(scores)[mask])]) if len(mask) else None


def frozen_scores(fits, bank, indices, stored):
    """Index by original R4 row. Store the archived fusion, even on a near-tie."""
    out = {str(i): {} for i in indices}
    checks = {}
    for side in ("clean", "polluted"):
        vs = [bank[side][i] for i in indices]
        for i in indices:
            out[str(i)][side] = {}
        for name, pair in fits.items():
            agree, err = 0, []
            for i, v, result in zip(indices, vs, pair.score(vs)):
                original = stored[name][side][i]
                ix = select_index(original["scores"], v)
                if ix is not None and ix != original["index"]:
                    raise ValueError("Stored score ordering changed")
                agree += int(select_index(result["fused"], v) == ix)
                err.append(
                    float(
                        np.max(np.abs(np.subtract(result["fused"], original["scores"])))
                    )
                )
                result["fused"] = original["scores"]
                out[str(i)][side][name] = result
            checks[name + "_" + side] = dict(n=len(vs), agree=agree, max_abs=max(err))
            if max(err) > 0.05 or agree < 0.97 * len(vs):
                raise ValueError(f"Component replay drift {name} {side} {checks}")
    return dict(values=out, checks=checks)
