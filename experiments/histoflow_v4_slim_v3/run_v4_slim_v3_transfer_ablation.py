#!/usr/bin/env python3
"""Transfer (Zero-Shot + Conformal-Only N=50 Recalibration) & Module Ablation for HistoFlow v4-Slim v3.

Tests on D4_28d_whitebox_phys (and D1_12d_dyn_only for transfer):
  1. Model-level ablations:
     - v3_x1proj_anti_u1   : score_space="x1_proj", antithetic=True,  t_train_alpha=1.0  (v3 default)
     - v3_x1proj_noanti    : score_space="x1_proj", antithetic=False, t_train_alpha=1.0  (ablate antithetic)
     - v3_vel_anti         : score_space="vel",     antithetic=True,  t_train_alpha=1.0  (ablate x1_proj)
     - v2_ref_vel          : score_space="vel",     antithetic=False, t_train_alpha=1.0  (v2 reference)
     - v3_x1proj_beta25    : score_space="x1_proj", antithetic=True,  t_train_alpha=2.5  (Beta(2.5,1) training)
  2. Coordinate residual standardization ablations:
     - raw_sum (v2) vs sum_excess vs l2_excess vs topk_excess
  3. Trajectory aggregation ablations:
     - raw_max vs soft_margin (beta=0.5) vs peak_margin (beta=1.0)
  4. Cross-domain transfer (ContextPollute -> BFCL Multi-Turn):
     - strict zero_shot vs conformal-only N=50 target-clean recalibration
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

from flow_v4_slim import HistoFlowV4SlimV3, group_indices_by_traj
from run_v4_slim import evaluate_scores, get_tier


MODEL_SPECS: List[Tuple[str, Dict[str, Any]]] = [
    ("v3_x1proj_anti_u1", dict(score_space="x1_proj", antithetic=True,  t_train_alpha=1.0)),
    ("v3_x1proj_noanti",  dict(score_space="x1_proj", antithetic=False, t_train_alpha=1.0)),
    ("v3_vel_anti",       dict(score_space="vel",     antithetic=True,  t_train_alpha=1.0)),
    ("v2_ref_vel",        dict(score_space="vel",     antithetic=False, t_train_alpha=1.0)),
    ("v3_x1proj_beta25",  dict(score_space="x1_proj", antithetic=True,  t_train_alpha=2.5)),
]
COORD_AGGS = ("raw_sum", "sum_excess", "l2_excess", "topk_excess")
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


def run_v3_ablation_transfer(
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
        # 1) Fit on ContextPollute -> eval CP + Transfer (ZS + Conformal-Only Recal N=50)
        det_cp = HistoFlowV4SlimV3(
            b_dim=cp_tr.shape[1], c_dim=cc_cp_tr.shape[1], epochs=epochs, seed=seed, device=device, **mkw
        )
        t0 = time.time()
        det_cp.fit(cp_tr, c_clean=cc_cp_tr)
        fit_s = time.time() - t0
        cal_cp_c = det_cp.raw_coord_residuals(cp_cal, c=cc_cp_cal)
        te_cp_c = det_cp.raw_coord_residuals(cp_te, c=cc_cp_te)
        recal_bf_c = det_cp.raw_coord_residuals(x_recal, c=cc_recal)
        te_bf_xfer_c = det_cp.raw_coord_residuals(bf_te, c=cc_bf_te)

        # 2) Fit on BFCL MT -> eval BFCL MT in-domain
        det_bf = HistoFlowV4SlimV3(
            b_dim=bf_tr.shape[1], c_dim=cc_bf_tr.shape[1], epochs=epochs, seed=seed, device=device, **mkw
        )
        det_bf.fit(bf_tr, c_clean=cc_bf_tr)
        cal_bf_c = det_bf.raw_coord_residuals(bf_cal, c=cc_bf_cal)
        te_bf_c = det_bf.raw_coord_residuals(bf_te, c=cc_bf_te)

        for cagg in COORD_AGGS:
            # CP
            cal_cp_s = det_cp.aggregate_coord_scores(cal_cp_c, coord_agg=cagg)
            te_cp_s = det_cp.aggregate_coord_scores(te_cp_c, coord_agg=cagg)
            det_cp.fit_conformal(cal_cp_s, tk_cp_cal, modes=TRAJ_AGGS)

            # Transfer ZS & Conformal-Only Recal (frozen weights & scalers!)
            te_xfer_s = det_cp.aggregate_coord_scores(te_bf_xfer_c, coord_agg=cagg)
            recal_bf_s = det_cp.aggregate_coord_scores(recal_bf_c, coord_agg=cagg)
            det_rc = copy.deepcopy(det_cp)
            det_rc.fit_conformal(recal_bf_s, tk_recal, modes=TRAJ_AGGS)

            # BFCL MT in-domain
            cal_bf_s = det_bf.aggregate_coord_scores(cal_bf_c, coord_agg=cagg)
            te_bf_s = det_bf.aggregate_coord_scores(te_bf_c, coord_agg=cagg)
            det_bf.fit_conformal(cal_bf_s, tk_bf_cal, modes=TRAJ_AGGS)

            for tagg in TRAJ_AGGS:
                arm = f"{mname}__{cagg}__{tagg}"
                out["contextpollute"][arm] = evaluate_scores(te_cp_s, y_cp, tk_cp_te, sid_cp, vw_cp, pt_cp, agg_mode=tagg, conformal_det=det_cp)
                out["bfcl_mt_indomain"][arm] = evaluate_scores(te_bf_s, y_bf, tk_bf_te, sid_bf, vw_bf, pt_bf, agg_mode=tagg, conformal_det=det_bf)
                out["bfcl_mt_transfer_zs"][arm] = evaluate_scores(te_xfer_s, y_bf, tk_bf_te, sid_bf, vw_bf, pt_bf, agg_mode=tagg, conformal_det=det_cp)
                out["bfcl_mt_transfer_recal_conformal"][arm] = evaluate_scores(te_xfer_s, y_bf, tk_bf_te, sid_bf, vw_bf, pt_bf, agg_mode=tagg, conformal_det=det_rc)

        out["meta"][mname] = dict(num_params=int(det_cp.num_parameters()), fit_cp_sec=round(fit_s, 2), **mkw)
        cp_m = out["contextpollute"][f"{mname}__l2_excess__soft_margin"]
        bf_m = out["bfcl_mt_indomain"][f"{mname}__l2_excess__raw_max"]
        rc_m = out["bfcl_mt_transfer_recal_conformal"][f"{mname}__l2_excess__soft_margin"]
        print(
            f"[V3-ABL {mname:<18}] CP(Ev={cp_m['event_auroc']*100:5.2f} Tr={cp_m['traj_auroc']*100:5.2f} H1={cp_m['hit1']*100:5.2f} FPR={cp_m['conformal_clean_fpr']*100:5.2f}) | "
            f"BFCL(Tr={bf_m['traj_auroc']*100:5.2f} H1={bf_m['hit1']*100:5.2f} FPR={bf_m['conformal_clean_fpr']*100:5.2f}) | "
            f"XFER_RC(Tr={rc_m['traj_auroc']*100:5.2f} H1={rc_m['hit1']*100:5.2f} FPR={rc_m['conformal_clean_fpr']*100:5.2f})",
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
    res = run_v3_ablation_transfer(cp, bf, tier=args.tier, n_recal_trajs=args.n_recal_trajs, epochs=args.epochs, seed=args.seed, device=args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved v3 ablation+transfer to {args.out}")


if __name__ == "__main__":
    main()
