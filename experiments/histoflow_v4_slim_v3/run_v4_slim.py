#!/usr/bin/env python3
"""Drop-in Runner for HistoFlow v4-Slim v3 on existing `v3_features_cache_<tag>.npz` (Zero Extra LLM Prefill).

Compares v2 baseline (`vel`, Uniform t, `raw_sum`) directly against v3 upgrades:
  - Clean-manifold projection (`x1_proj`) + Near-data Beta(2.5, 1) training + Antithetic sampling
  - Per-coordinate residual standardization (`raw_sum` vs `sum_excess` vs `l2_excess` vs `topk_excess`)
  - Trajectory aggregation (`raw_max` vs `soft_margin` vs `peak_margin`)
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from flow_v4_slim import HistoFlowV4SlimV3, compute_relative_event_scores


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    _, inv, cnts = np.unique(s, return_inverse=True, return_counts=True)
    if np.any(cnts > 1):
        for u_idx in np.where(cnts > 1)[0]:
            mask = inv == u_idx
            ranks[mask] = ranks[mask].mean()
    n_p, n_n = float(len(pos)), float(len(neg))
    return float((ranks[y == 1].sum() - n_p * (n_p + 1.0) / 2.0) / (n_p * n_n))


def _auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s)
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    prec = tp / np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    return float((prec * (y_sorted == 1)).sum() / n_pos)


def evaluate_scores(
    event_scores: np.ndarray,
    labels: np.ndarray,
    traj_keys: Sequence[str],
    sample_ids: Sequence[str],
    views: Sequence[str],
    pollution_types: Sequence[str],
    *,
    agg_mode: str = "soft_margin",
    conformal_det: Optional[HistoFlowV4SlimV3] = None,
    alpha: float = 0.10,
    ptype_filter: Optional[str] = None,
) -> Dict[str, float]:
    rel_scores = compute_relative_event_scores(event_scores, traj_keys, mode=agg_mode)

    n = len(rel_scores)
    mask = np.ones(n, dtype=bool)
    if ptype_filter is not None:
        mask = np.array(
            [(v == "clean") or (pt == ptype_filter) for v, pt in zip(views, pollution_types)],
            dtype=bool,
        )

    sc, lb = rel_scores[mask], labels[mask]
    sids = [sample_ids[i] for i in range(n) if mask[i]]
    vws = [views[i] for i in range(n) if mask[i]]

    traj_max: Dict[Tuple[str, str], float] = {}
    traj_events: Dict[str, List[Tuple[float, int]]] = defaultdict(list)
    for s_val, y_val, sid, vw in zip(sc, lb, sids, vws):
        key = (sid, vw)
        if key not in traj_max or s_val > traj_max[key]:
            traj_max[key] = float(s_val)
        if vw == "polluted":
            traj_events[sid].append((float(s_val), int(y_val)))

    t_y, t_s, clean_max, poll_max = [], [], [], []
    for (_, vw), mx in traj_max.items():
        if vw == "polluted":
            t_y.append(1)
            t_s.append(mx)
            poll_max.append(mx)
        else:
            t_y.append(0)
            t_s.append(mx)
            clean_max.append(mx)

    tpr10 = (
        float(np.mean([1.0 if x > float(np.quantile(clean_max, 0.90)) else 0.0 for x in poll_max]))
        if (clean_max and poll_max)
        else 0.0
    )
    h1, h3 = [], []
    for evs in traj_events.values():
        if not any(y == 1 for _, y in evs):
            continue
        evs_s = sorted(evs, key=lambda x: x[0], reverse=True)
        h1.append(1.0 if evs_s[0][1] == 1 else 0.0)
        h3.append(1.0 if any(y == 1 for _, y in evs_s[:3]) else 0.0)

    out = {
        "event_auroc": _auroc(lb, sc),
        "event_auprc": _auprc(lb, sc),
        "traj_auroc": _auroc(np.array(t_y), np.array(t_s)),
        "tpr_at_10fpr": tpr10,
        "hit1": float(np.mean(h1)) if h1 else 0.0,
        "hit3": float(np.mean(h3)) if h3 else 0.0,
    }
    if conformal_det is not None and agg_mode in conformal_det.cal_traj_scores and clean_max and poll_max:
        p_clean = conformal_det.conformal_pvalues(np.array(clean_max), mode=agg_mode)
        p_poll = conformal_det.conformal_pvalues(np.array(poll_max), mode=agg_mode)
        out["conformal_clean_fpr"] = float(np.mean(p_clean <= alpha))
        out["conformal_poll_tpr"] = float(np.mean(p_poll <= alpha))
    return out


def get_tier(cache: Dict[str, Any], pfx: str, name: str) -> np.ndarray:
    b = cache[f"{pfx}_base_v2"].astype(np.float32)
    if name == "D1_12d_dyn_only":
        return b[:, 14:26]
    if name == "D4_28d_whitebox_phys":
        return np.concatenate(
            [b[:, 14:26], cache[f"{pfx}_f_r1_3"].astype(np.float32), cache[f"{pfx}_f_r3_5"].astype(np.float32)],
            axis=1,
        )
    raise ValueError(name)


def run_v4_slim_v3(
    cache: Dict[str, Any],
    *,
    epochs: int = 140,
    seed: int = 42,
    device: str = "cpu",
) -> Dict[str, Any]:
    tr_pfx = "tr" if "tr_base_v2" in cache else "fit"
    te_pfx = "te" if "te_base_v2" in cache else "test"

    tk_cal = [str(x) for x in cache["cal_traj_keys"].tolist()]
    tk_te = [str(x) for x in cache[f"{te_pfx}_traj_keys"].tolist()]
    cc_tr = cache[f"{tr_pfx}_ctx_current"].astype(np.float32)
    cc_cal = cache["cal_ctx_current"].astype(np.float32)
    cc_te = cache[f"{te_pfx}_ctx_current"].astype(np.float32)

    y_te = cache[f"{te_pfx}_labels"].astype(np.int32)
    sids_te = [str(x) for x in cache[f"{te_pfx}_sample_ids"].tolist()]
    views_te = [str(x) for x in cache[f"{te_pfx}_views"].tolist()]
    ptypes_te = [str(x) for x in cache[f"{te_pfx}_pollution_types"].tolist()]
    n_te_trajs = max(1, len(set(tk_te)))

    tier_names = ["D1_12d_dyn_only", "D4_28d_whitebox_phys"]
    # Compare v2 reference vs v3 (x1_proj + Beta(2.5,1) + antithetic)
    model_specs = [
        ("v2_ref_vel", dict(t_train_alpha=1.0, score_space="vel", antithetic=False)),
        ("v3_vel_anti", dict(t_train_alpha=1.0, score_space="vel", antithetic=True)),
        ("v3_x1proj_anti", dict(t_train_alpha=1.0, score_space="x1_proj", antithetic=True)),
    ]
    coord_aggs = ("raw_sum", "sum_excess", "l2_excess", "topk_excess")
    traj_aggs = ("raw_max", "soft_margin", "peak_margin")

    results: Dict[str, Any] = {"overall": {}, "wrong": {}, "insufficient": {}, "meta": {}}
    for tname in tier_names:
        x_tr = get_tier(cache, tr_pfx, tname)
        x_cal = get_tier(cache, "cal", tname)
        x_te = get_tier(cache, te_pfx, tname)
        for mname, mkw in model_specs:
            det = HistoFlowV4SlimV3(
                b_dim=x_tr.shape[1],
                c_dim=cc_tr.shape[1],
                epochs=epochs,
                seed=seed,
                device=device,
                **mkw,
            )
            t0 = time.time()
            det.fit(x_tr, c_clean=cc_tr)
            fit_sec = time.time() - t0

            cal_coord = det.raw_coord_residuals(x_cal, c=cc_cal)
            if device == "cuda":
                torch.cuda.synchronize()
            t1 = time.time()
            te_coord = det.raw_coord_residuals(x_te, c=cc_te)
            if device == "cuda":
                torch.cuda.synchronize()
            infer_ms = (time.time() - t1) * 1000.0 / n_te_trajs

            for cagg in coord_aggs:
                cal_sc = det.aggregate_coord_scores(cal_coord, coord_agg=cagg)
                te_sc = det.aggregate_coord_scores(te_coord, coord_agg=cagg)
                det.fit_conformal(cal_sc, tk_cal, modes=traj_aggs)

                for tagg in traj_aggs:
                    arm = f"{tname}__{mname}__{cagg}__{tagg}"
                    ov = evaluate_scores(
                        te_sc, y_te, tk_te, sids_te, views_te, ptypes_te, agg_mode=tagg, conformal_det=det
                    )
                    results["overall"][arm] = ov
                    results["wrong"][arm] = evaluate_scores(
                        te_sc, y_te, tk_te, sids_te, views_te, ptypes_te, agg_mode=tagg, ptype_filter="wrong"
                    )
                    results["insufficient"][arm] = evaluate_scores(
                        te_sc, y_te, tk_te, sids_te, views_te, ptypes_te, agg_mode=tagg, ptype_filter="insufficient"
                    )
                    results["meta"][arm] = {
                        "dim": int(x_tr.shape[1]),
                        "model_spec": mname,
                        "coord_agg": cagg,
                        "traj_agg": tagg,
                        "num_params": int(det.num_parameters()),
                        "fit_sec": round(fit_sec, 2),
                        "infer_ms_per_traj": round(infer_ms, 3),
                    }
                    if tagg in ("raw_max", "soft_margin"):
                        print(
                            f"[{arm:<56}] Ev={ov['event_auroc']*100:5.2f}% Tr={ov['traj_auroc']*100:5.2f}% "
                            f"H1={ov['hit1']*100:5.2f}% T10={ov['tpr_at_10fpr']*100:5.2f}% "
                            f"FPR={ov.get('conformal_clean_fpr', 0)*100:5.2f}%",
                            flush=True,
                        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Run HistoFlow v4-Slim v3 on existing v3/v4 NPZ cache.")
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cache = dict(np.load(args.cache, allow_pickle=True))
    res = run_v4_slim_v3(cache, epochs=args.epochs, seed=args.seed, device=args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved v3 results to {args.out}")


if __name__ == "__main__":
    main()
