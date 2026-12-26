"""Fit a small H1-Link detector or score unlabeled, single-view probe JSONL."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

from ..histoflow_v4_slim_v4.flow_v4_slim import HistoFlowV4SlimV4
from .cache import read_cache, version
from .data import canonical, digest
from .h1 import Events, Histories, RoleMetric, RoleScaler
from .metrics import decision, relative

TRANSFORMS = ("b_loc", "b_scale", "c_loc", "c_scale", "mad_scale")


def profile(signature):
    """Comparable between mirrors of the same model; no absolute paths in exports."""
    if signature["controlled"] and signature.get("readout") != "code_all":
        raise ValueError("Re-extract old controlled caches with the aligned readout")
    return dict(model=Path(signature["model"]).name, layers=signature["layers"],
                dtype=signature["dtype"], files=digest(signature["files"]),
                revision=signature["model_revision"], transformers=signature["transformers"],
                readout=signature.get("readout", "request"),
                strip_templates=signature["strip_templates"])


@dataclass
class Detector:
    scaler: RoleScaler
    net: HistoFlowV4SlimV4
    metric: RoleMetric
    cal: np.ndarray
    meta: dict

    @classmethod
    def fit(cls, fit, cal, signature, args):
        history = Histories(fit, cal)
        net, metric, training = history.fit_model("link", args.seed, args)
        y, c = history.design(history.views, "link")
        _, p = net.extract_residuals(y, c)
        scores = history.split(metric.score(p, history.role))
        reference = np.asarray([relative(s[:, 0], "soft_margin").max() for s in scores])
        meta = dict(format="h1-link-v1", profile=profile(signature), plan_sha=signature["plan_sha"],
                    git=version(), seed=args.seed, epochs=args.epochs, k_z=args.k_z, k_t=args.k_t,
                    fit=len(fit), cal=len(cal), aggregation="soft_margin", **training)
        return cls(history.scaler, net, metric, reference, meta)

    def save(self, path):
        weights = (self.net.eval_net if self.net.eval_net is not None else self.net.net).state_dict()
        arrays = {"net." + k: v.detach().cpu().numpy() for k, v in weights.items()}
        arrays.update({name: getattr(self.net, name) for name in TRANSFORMS})
        path = Path(path)
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as out:
            np.savez_compressed(out, **arrays, meta=canonical(self.meta), cal=self.cal,
                                location=self.scaler.center, scale=self.scaler.scale,
                                pull_location=self.metric.scaler.center, pull_scale=self.metric.scaler.scale,
                                covariance=self.metric.covariance)

    @classmethod
    def load(cls, path, device="cpu"):
        with np.load(path, allow_pickle=False) as arrays:
            meta = json.loads(arrays["meta"].item())
            if (meta["format"] != "h1-link-v1" or (meta["b_dim"], meta["c_dim"]) != (29, 37)
                    or meta["aggregation"] != "soft_margin"):
                raise ValueError("Unsupported H1 archive")
            if any(not np.isfinite(arrays[k]).all() for k in arrays.files if k != "meta"):
                raise ValueError("Invalid archive tensors")
            if arrays["cal"].shape != (meta["cal"],) or not len(arrays["cal"]):
                raise ValueError("Bad calibration data")
            # Loading a scorer should not reseed the caller's global generator.
            with torch.random.fork_rng():
                net = HistoFlowV4SlimV4(29, 37, device=device, k_z=meta["k_z"], k_t=meta["k_t"],
                                        common_noise=True)
            net.net.load_state_dict({k[4:]: torch.from_numpy(arrays[k])
                                     for k in arrays.files if k.startswith("net.")})
            for key in TRANSFORMS:
                setattr(net, key, arrays[key])
            scaler = RoleScaler(arrays["location"], arrays["scale"])
            metric = RoleMetric(RoleScaler(arrays["pull_location"], arrays["pull_scale"]),
                                arrays["covariance"])
            return cls(scaler, net, metric, arrays["cal"], meta)

    def predict(self, view, *, signature, alpha=.10, tie_key="", positions=None):
        """Score one cached feature view. No clean twin, task id or answer required."""
        if self.meta["profile"] != profile(signature):
            raise ValueError("Incompatible model, probe settings or readout")
        if not 0 < alpha < 1:
            raise ValueError("Invalid alpha")
        e = Events.parse(view)
        target, condition = e.design(self.scaler, "link")
        _, p = self.net.extract_residuals(target.astype(np.float32), condition.astype(np.float32))
        scores = self.metric.score(p, e.roles)
        if positions is None:
            positions = list(range(len(scores)))
        if len(positions) != len(scores):
            raise ValueError("One position required per message")
        return decision(scores[:, None], self.cal, alpha, self.meta["aggregation"], tie_key, positions)


def export(args):
    if args.epochs < 1 or args.k_t < 1 or args.k_z < 2 or args.k_z % 2:
        raise ValueError("Check epochs and quadrature")
    rows, info, _ = read_cache(args.cache)
    sig = info["signature"]
    profile(sig)
    by_split = {k: [r for r in rows if r["split"] == k] for k in ("fit", "cal")}
    for key in ("clean_hash", "sid"):
        if {r[key] for r in by_split["fit"]} & {r[key] for r in by_split["cal"]}:
            raise ValueError("Fit/calibration overlap")
    detector = Detector.fit([r["clean"] for r in by_split["fit"]],
                            [r["clean"] for r in by_split["cal"]], sig, args)
    detector.save(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    train = cmd.add_parser("fit", help="Export one seed from the clean fit and calibration splits")
    train.add_argument("--cache", required=True, type=Path)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--epochs", type=int, default=140)
    train.add_argument("--k-t", type=int, default=8)
    train.add_argument("--k-z", type=int, default=16)
    score = cmd.add_parser("predict", help="Each JSONL row is one state/context view")
    score.add_argument("--input", required=True, type=Path)
    score.add_argument("--manifest", required=True, type=Path, help="Probe manifest for input views")
    score.add_argument("--weights", required=True, type=Path)
    score.add_argument("--alpha", type=float, default=.10)
    for sub in (train, score):
        sub.add_argument("--device", default="cpu")
        sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output path")
    if args.command == "fit":
        export(args)
    else:
        detector = Detector.load(args.weights, args.device)
        sig = json.loads(args.manifest.read_text(encoding="utf8"))["signature"]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.input.open(encoding="utf-8-sig") as inp, args.out.open("x", encoding="utf8") as out:
            for line in inp:
                v = json.loads(line)
                pred = detector.predict(v, signature=sig, alpha=args.alpha, positions=v.get("positions"))
                out.write(canonical(pred) + "\n")


if __name__ == "__main__":
    main()
