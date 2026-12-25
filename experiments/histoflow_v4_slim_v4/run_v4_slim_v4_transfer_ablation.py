#!/usr/bin/env python3
"""Transfer (Zero-Shot + Conformal-Only N=50 Recalibration) & Module Ablation for HistoFlow v4-Slim v4.

Ablates all v4 modules on D4_28d_whitebox_phys across ContextPollute, BFCL MT In-Domain, and Transfer:
  1. Model specs:
     - v3_beta25_noema    : alpha=2.5, ema=0.0,   shrinkage=0.15 (v3 winner)
     - v4_beta25_ema      : alpha=2.5, ema=0.995, shrinkage=0.15 (adds EMA)
     - v4_beta40_noema    : alpha=4.0, ema=0.0,   shrinkage=0.15 (beta=4.0 without EMA)
     - v4_beta40_ema      : alpha=4.0, ema=0.995, shrinkage=0.15 (v4 full beta=4.0 + EMA)
     - v4_beta25_ema_sh00 : alpha=2.5, ema=0.995, shrinkage=0.00 (ablate Mahalanobis shrinkage)
     - v4_beta25_ema_sh50 : alpha=2.5, ema=0.995, shrinkage=0.50 (stronger shrinkage)
  2. Score modes: l2_excess (v3) vs pull_l2 vs pull_maha vs hybrid_maha_l2
  3. Traj aggs: raw_max vs soft_margin vs peak_margin
  4. Transfer: strict zero_shot vs conformal-only N=50 recalibration
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from flow_v4_slim import HistoFlowV4SlimV4, group_indices_by_traj
from run_v4_slim import evaluate_scores, get_tier


MODEL_SPECS: List[Tuple[str, Dict[str, Any]]] = [
    ("v3_beta25_noema",    dict(t_train_alpha=2.5, ema_decay=0.0,   shrinkage=0.15)),
    ("v4_beta25_ema",      dict(t_train_alpha=2.5, ema_decay=0.995, shrinkage=0.15)),
    ("v4_beta40_noema",    dict(t_train_alpha=4.0, ema_decay=0.0,   shrinkage=0.15)),
    ("v4_beta40_ema",      dict(t_train_alpha=4.0, ema_decay=0.995, shrinkage=0.15)),
    ("v4_beta25_ema_sh00", dict(t_train_alpha=2.5, ema_decay=0.995, shrinkage=0.00)),
    ("v4_beta25_ema_sh50", dict(t_train_alpha=2.5, ema_decay=0.995, shrinkage=0.50)),
]
SCORE_MODES = ("l2_excess", "pull_l2", "pull_maha", "hybrid_maha_l2")
TRAJ_AGGS = ("raw_max", "soft_margin", "peak_margin")


def _subsample_clean_trajs(
    x: np.ndarray, c: np.ndarray, traj_keys: Sequence[str], n_trajs: int, seed: int
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    groups = group_indices_by_traj(traj_keys)
    rng = np.random.default_rng(seed)
    n_take = min(n_trajs, len(groups))
    chosen = rng.choice(len(groups), size=n_take, replace=False)
    idx = [i for g_idx in chosen for i in groups[int(g_idx)]]
    return x[idx], c[idx], [traj_keys[i] for i in idx]


def _unpack(cache: Dict[str, Any], tier: str):
    tr_pfx = "tr" if "tr_base_v2" in cache else "fit"
    te_pfx = "te" if "te_base_v2" in cache else "test"
    return (
        get_tier(cache, tr_pfx, tier),
        get_tier(cache, "cal", tier),
        get_tier(cache, te_pfx, tier),
        cache[f"{tr_pfx}_ctx_current"].astype(np.float32),
        cache["cal_ctx_current"].astype(np.float32),
        cache[f"{te_pfx}_ctx_current"].astype(np.float32),
        [str(x) for x in cache["cal_traj_keys"].tolist()],
        [str(x) for x in cache[f"{tr_pfx}_traj_keys"].tolist()],
        [str(x) for x in cache[f"{te_pfx}_traj_keys"].tolist()],
        cache[f"{te_pfx}_labels"].astype(np.int32),
        [str(x) for x in cache[f"{te_pfx}_sample_ids"].tolist()],
        [str(x) for x in cache[f"{te_pfx}_views"].tolist()],
        [str(x) for x in cache[f"{te_pfx}_pollution_types"].tolist()],
    )


def run_v4_ablation_transfer(
    cp_cache: Dict[str, Any],
    bfcl_cache: Dict[str, Any],
    *,
    tier: str = "D4_28d_whitebox_phys",
    n_recal_trajs: int = 50,
    epochs: int = 140,
    seed: int = 42,
    device: str = "cuda",
) -> Dict[str, Any]:
    cp_tr, cp_cal, cp_te, cc_cp_tr, cc_cp_cal, cc_cp_te, tk_cp_cal, _, tk_cp_te, y_cp, sid_cp, vw_cp, pt_cp = _unpack(cp_cache, tier)
    bf_tr, bf_cal, bf_te, cc_bf_tr, cc_bf_cal, cc_bf_te, tk_bf_cal, tk_bf_tr, tk_bf_te, y_bf, sid_bf, vw_bf, pt_bf = _unpack(bfcl_cache, tier)
    x_recal, cc_recal, tk_recal = _subsample_clean_trajs(bf_tr, cc_bf_tr, tk_bf_tr, n_recal_trajs, seed)

    out: Dict[str, Any] = {
        "tier": tier,
        "contextpollute": {},
        "bfcl_mt_indomain": {},
        "bfcl_mt_transfer_zs": {},
        "bfcl_mt_transfer_recal_conformal": {},
        "meta": {},
    }

    for mname, mkw in MODEL_SPECS:
        det_cp = HistoFlowV4SlimV4(
            b_dim=cp_tr.shape[1], c_dim=cc_cp_tr.shape[1], epochs=epochs, seed=seed, device=device, **mkw
        )
        t0 = time.time()
        det_cp.fit(cp_tr, c_clean=cc_cp_tr)
        fit_s = time.time() - t0
        cal_cp_a, cal_cp_p = det_cp.extract_residuals(cp_cal, c=cc_cp_cal)
        te_cp_a, te_cp_p = det_cp.extract_residuals(cp_te, c=cc_cp_te)
        rec_a, rec_p = det_cp.extract_residuals(x_recal, c=cc_recal)
        xfe_a, xfe_p = det_cp.extract_residuals(bf_te, c=cc_bf_te)

        det_bf = HistoFlowV4SlimV4(
            b_dim=bf_tr.shape[1], c_dim=cc_bf_tr.shape[1], epochs=epochs, seed=seed, device=device, **mkw
        )
        det_bf.fit(bf_tr, c_clean=cc_bf_tr)
        cal_bf_a, cal_bf_p = det_bf.extract_residuals(bf_cal, c=cc_bf_cal)
        te_bf_a, te_bf_p = det_bf.extract_residuals(bf_te, c=cc_bf_te)

        for smode in SCORE_MODES:
            cal_cp_s = det_cp.score_from_residuals(cal_cp_a, cal_cp_p, score_mode=smode)
            te_cp_s = det_cp.score_from_residuals(te_cp_a, te_cp_p, score_mode=smode)
            det_cp.fit_conformal(cal_cp_s, tk_cp_cal, modes=TRAJ_AGGS)

            te_xfer_s = det_cp.score_from_residuals(xfe_a, xfe_p, score_mode=smode)
            rec_s = det_cp.score_from_residuals(rec_a, rec_p, score_mode=smode)
            det_rc = copy.deepcopy(det_cp)
            det_rc.fit_conformal(rec_s, tk_recal, modes=TRAJ_AGGS)

            cal_bf_s = det_bf.score_from_residuals(cal_bf_a, cal_bf_p, score_mode=smode)
            te_bf_s = det_bf.score_from_residuals(te_bf_a, te_bf_p, score_mode=smode)
            det_bf.fit_conformal(cal_bf_s, tk_bf_cal, modes=TRAJ_AGGS)

            for tagg in TRAJ_AGGS:
                arm = f"{mname}__{smode}__{tagg}"
                out["contextpollute"][arm] = evaluate_scores(te_cp_s, y_cp, tk_cp_te, sid_cp, vw_cp, pt_cp, agg_mode=tagg, conformal_det=det_cp)
                out["bfcl_mt_indomain"][arm] = evaluate_scores(te_bf_s, y_bf, tk_bf_te, sid_bf, vw_bf, pt_bf, agg_mode=tagg, conformal_det=det_bf)
                out["bfcl_mt_transfer_zs"][arm] = evaluate_scores(te_xfer_s, y_bf, tk_bf_te, sid_bf, vw_bf, pt_bf, agg_mode=tagg, conformal_det=det_cp)
                out["bfcl_mt_transfer_recal_conformal"][arm] = evaluate_scores(te_xfer_s, y_bf, tk_bf_te, sid_bf, vw_bf, pt_bf, agg_mode=tagg, conformal_det=det_rc)

        out["meta"][mname] = dict(num_params=int(det_cp.num_parameters()), fit_cp_sec=round(fit_s, 2), **mkw)
        cp_m = out["contextpollute"][f"{mname}__hybrid_maha_l2__soft_margin"]
        bf_m = out["bfcl_mt_indomain"][f"{mname}__hybrid_maha_l2__raw_max"]
        rc_m = out["bfcl_mt_transfer_recal_conformal"][f"{mname}__hybrid_maha_l2__soft_margin"]
        print(
            f"[V4-ABL {mname:<18}] CP(Ev={cp_m['event_auroc']*100:5.2f} Tr={cp_m['traj_auroc']*100:5.2f} H1={cp_m['hit1']*100:5.2f} T10={cp_m['tpr_at_10fpr']*100:5.2f} FPR={cp_m['conformal_clean_fpr']*100:5.2f}) | "
            f"BFCL(Tr={bf_m['traj_auroc']*100:5.2f} H1={bf_m['hit1']*100:5.2f} T10={bf_m['tpr_at_10fpr']*100:5.2f}) | "
            f"XFER(Tr={rc_m['traj_auroc']*100:5.2f} FPR={rc_m['conformal_clean_fpr']*100:5.2f})",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cp-cache", type=Path, required=True)
    ap.add_argument("--bfcl-cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tier", type=str, default="D4_28d_whitebox_phys")
    ap.add_argument("--n-recal-trajs", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cp = dict(np.load(args.cp_cache, allow_pickle=True))
    bf = dict(np.load(args.bfcl_cache, allow_pickle=True))
    res = run_v4_ablation_transfer(cp, bf, tier=args.tier, n_recal_trajs=args.n_recal_trajs, epochs=args.epochs, seed=args.seed, device=args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved v4 ablation+transfer to {args.out}")


if __name__ == "__main__":
    main()
