"""Replay the C8 branch without fitting new representations or reading test labels at inference."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from ..d5_replay.protocol import digest, save

# These unchanged research scripts at 4a72ecf use sibling imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agentflow_traj"))
from extractor_traj import NativeTrajExtractor as NativeTrajExtractor
from pilot_v3b_paradigms import SweetSpotFlowDetector, build_sweetspot_view
from pilot_v4_nll_variants import DepthNLLDetector, agg_layers
from run_final_agenttraj_suite import (
    DS,
    avg_metrics,
    eval_predictions,
    fuse_clean_standardized,
)

MODELS = ("qwen3_1.7b", "qwen3_4b", "llama32_3b", "gemma2_2b")
FIELDS = ("hit1", "hit3", "trAUC", "evAUC", "recall", "fpr", "caught", "tpr10")
REFERENCE = Path(__file__).resolve().parents[2] / "results/c8_d5"
WEIGHTS = dict(zip(MODELS, ("Qwen3-1.7B", "Qwen3-4B", "Llama-3.2-3B-Instruct", "gemma-2-2b-it")))


def read_cache(path, model):
    # R4 stores NumPy arrays. Only open the user's own locally produced cache.
    data = torch.load(path, map_location="cpu", weights_only=False)
    meta = data["meta"]
    if Path(meta["model"]).name != WEIGHTS[model] or len(meta["checkpoints"]) != 8:
        raise ValueError(f"cache model/depth mismatch: {path}")
    parts = {k: [r for r in data["records"] if r["split"] == k] for k in ("fit", "cal", "test")}
    fam = [set(r["sid"] for r in a) for a in parts.values()]
    if any(not a for a in fam) or sum(map(len, fam)) != len(set.union(*fam)):
        raise ValueError(f"empty split or family leakage in {path}")
    if len({r["uid"] for r in parts["test"]}) != len(parts["test"]):
        raise ValueError(f"duplicate test uid in {path}")

    def views(split, side="clean"):
        return [build_sweetspot_view(r[side], len_free=True) for r in parts[split]]

    return dict(
        fit=views("fit"),
        cal=views("cal"),
        clean=views("test"),
        polluted=views("test", "polluted"),
        test=parts["test"],
        train_ids=fam[0] | fam[1],
        split_ids={s: [str(r["sid"]) for r in parts[s]] for s in ("fit", "cal")},
        meta=meta,
    )


def fit_components(train, seed, device, epochs):
    """Original FM and depth-NLL fits, shared by the C8 replay and v3 ablations."""
    flow = SweetSpotFlowDetector(epochs=epochs, seed=seed, device=device)
    flow.fit(train)
    shape = DepthNLLDetector(
        epochs=epochs, seed=seed, device=device, use_set_loo=True, full_cov=True, df=4.0
    )
    shape.fit(train)
    return flow, shape


def train_c8(train, cal, seed, device, epochs=90, *, export=None):
    """Fit and calibrate exclusively on clean features. Return a reusable scoring function."""
    if not train or not cal:
        raise ValueError("need independent clean fit and calibration sets")
    flow, shape = fit_components(train, seed, device, epochs)

    def components(v):
        return flow.score_views(v), agg_layers(shape.score_layer_nlls(v), "k2_late")

    a, b = components(cal)
    c = fuse_clean_standardized(a, b, a, b, w_a=0.5)
    if export is not None:
        export(flow, shape, a, b)

    def predict(views):
        x, y = components(views)
        z = fuse_clean_standardized(a, b, x, y, w_a=0.5)
        if len(z) != len(views) or any(not np.isfinite(s).all() for s in z):
            raise ValueError("C8 invalid target scores")
        return z

    return c, predict


def fit_c8(bank, sources, targets, seed, device, epochs=90):
    train = [v for d in sources for v in bank[d]["fit"]]
    cal = [v for d in sources for v in bank[d]["cal"]]
    c, predict = train_c8(train, cal, seed, device, epochs)
    results = {}
    for target in targets:
        pair = []
        for side in ("clean", "polluted"):
            pair.append(predict(bank[target][side]))
        results[target] = pair
    return cal, c, results


def summarize(bank, ds, pack, agg):
    cal, c, targets = pack
    tc, tp = targets[ds]
    d = bank[ds]
    return eval_predictions(
        cal, c, d["test"], d["clean"], tc, d["polluted"], tp, scope="non_user", agg=agg, alpha=0.10
    )


def project(view, s):
    """R4 log_ratio_q20 and stable, original candidate index. No eligible => no intervention."""
    s = np.asarray(s)
    mask = view["is_non_user"]
    if len(s) != len(mask) or not len(s) or not np.isfinite(s).all():
        raise ValueError("invalid score count or value")
    ix = np.flatnonzero(mask) if mask.any() else np.arange(len(s))
    x = s[ix]
    r = np.log(np.maximum(x, 0.01) / max(float(np.quantile(x, 0.20)), 0.01))
    return int(ix[np.argmax(r)]), float(r.max())


def calibration(cal, c):
    ref = np.asarray([project(v, s)[1] for v, s in zip(cal, c)])
    if not len(ref) or len(c) != len(cal) or not np.isfinite(ref).all():
        raise ValueError("invalid calibration")
    return ref


def decide(v, s, ref):
    i, z = project(v, s)
    p = (1 + int((ref >= z).sum())) / (len(ref) + 1)
    return dict(
        index=i,
        score=z,
        p=p,
        fire=bool(p <= 0.1 and v["is_non_user"].any()),
        scores=np.asarray(s).tolist(),
    )


def decisions(bank, ds, pack):
    cal, c, scores = pack
    ref = calibration(cal, c)
    out = {r["uid"]: {} for r in bank[ds]["test"]}
    for side, arrays in zip(("clean", "polluted"), scores[ds]):
        for uid, v, s in zip(out, bank[ds][side], arrays):
            out[uid][side] = decide(v, s, ref)
    return out


def report_rows(tag, bank, sources, ds, packs, reference):
    ids = set.union(*(bank[s]["train_ids"] for s in sources))
    fam = {r["sid"] for r in bank[ds]["test"]}
    for agg in ("raw_max", "log_ratio_q20"):
        stats = avg_metrics([summarize(bank, ds, p, agg) for p in packs])
        key = f"{tag}/{ds}/{agg}"
        old = reference.get(key, {})
        rec = dict(
            source=tag,
            target=ds,
            agg=agg,
            n=len(bank[ds]["test"]),
            families=len(fam),
            train_test_sid_overlap=len(ids & fam),
            **stats,
        )
        for m in FIELDS:
            rec["r4_" + m] = old.get(m)
            rec["delta_" + m] = round(stats[m] - old[m], 6) if old else None
        yield rec


def main():
    ap = argparse.ArgumentParser(description="Aligned C8 detection metrics, no LM generation")
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    ref = json.loads((REFERENCE / "c8_r4.json").read_text())[args.model]
    cache = args.root / "results/agentflow_traj/caches" / args.model
    files = {s: cache / (s + ".pt") for s in DS}
    bank = {s: read_cache(p, args.model) for s, p in files.items()}
    seeds = [42, 43, 44]
    save(
        out / "inputs.json",
        dict(
            model=args.model,
            seeds=seeds,
            epochs=90,
            torch=str(torch.__version__),
            cache={s: digest(p) for s, p in files.items()},
            command=sys.argv,
        ),
    )
    table = []
    for s in DS:
        for tag, sources, targets in ((s, [s], DS), ("LODO", [t for t in DS if t != s], [s])):
            print("fit", sources, "->", targets, flush=True)
            packs = [fit_c8(bank, sources, targets, seed, args.device) for seed in seeds]
            for ds in targets:
                table.extend(report_rows(tag, bank, sources, ds, packs, ref))
            with (out / "compare.csv").open("w", newline="", encoding="utf8") as f:
                w = csv.DictWriter(f, fieldnames=list(table[0]))
                w.writeheader()
                w.writerows(table)
    save(
        out / "complete.json",
        dict(count=len(table), max_abs_delta=max(abs(r["delta_" + m]) for r in table for m in FIELDS)),
    )


if __name__ == "__main__":
    main()
