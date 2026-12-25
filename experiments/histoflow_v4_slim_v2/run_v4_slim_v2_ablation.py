#!/usr/bin/env python3
"""Leave-One-Module-Out Ablation for HistoFlow v4-Slim v2 (on D4_28d_whitebox_phys).

Ablates all 4 v2 upgrades cleanly on ContextPollute, BFCL Multi-Turn (in-domain),
and BFCL Multi-Turn Transfer (zero-shot / conformal-only recal / full recal):
  1. Peer-Centered Residual Flow (`delta` vs `none` vs `concat` vs `delta_noc`)
  2. Within-Trajectory Relative Peak (`raw_max` vs `peak_margin` vs `peak_z`)
  3. Robust Median/MAD Scaling (`robust_scale=True` vs `False`)
  4. Soft Clipping (`clip_limit=8.0` vs `0.0`) & Weight Decay (`1e-4` vs `0.0`)
  5. Transfer Target-Clean Recalibration (`zero_shot` vs `conformal_only` vs `scaler_plus_conformal`)
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from flow_v4_slim import HistoFlowV4SlimV2
from run_v4_slim import evaluate_scores, get_tier
from run_v4_slim_transfer import _subsample_clean_trajs


ABLATION_VARIANTS: List[Tuple[str, Dict[str, Any]]] = [
    ("full_v2_delta",   dict(peer_mode="delta",     robust_scale=True,  clip_limit=8.0, weight_decay=1e-4)),
    ("wo_peer_delta",   dict(peer_mode="none",      robust_scale=True,  clip_limit=8.0, weight_decay=1e-4)),
    ("peer_v1_concat",  dict(peer_mode="concat",    robust_scale=True,  clip_limit=8.0, weight_decay=1e-4)),
    ("wo_query_ctx",    dict(peer_mode="delta_noc", robust_scale=True,  clip_limit=8.0, weight_decay=1e-4)),
    ("wo_robust_scale", dict(peer_mode="delta",     robust_scale=False, clip_limit=8.0, weight_decay=1e-4)),
    ("wo_soft_clip",    dict(peer_mode="delta",     robust_scale=True,  clip_limit=0.0, weight_decay=1e-4)),
    ("wo_weight_decay", dict(peer_mode="delta",     robust_scale=True,  clip_limit=8.0, weight_decay=0.0)),
]
AGG_MODES = ("raw_max", "peak_margin", "peak_z")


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
        [str(x) for x in cache[f"{tr_pfx}_traj_keys"].tolist()],
        [str(x) for x in cache["cal_traj_keys"].tolist()],
        [str(x) for x in cache[f"{te_pfx}_traj_keys"].tolist()],
        cache[f"{te_pfx}_labels"].astype(np.int32),
        [str(x) for x in cache[f"{te_pfx}_sample_ids"].tolist()],
        [str(x) for x in cache[f"{te_pfx}_views"].tolist()],
        [str(x) for x in cache[f"{te_pfx}_pollution_types"].tolist()],
    )


def run_ablation(
    cp_cache: Dict[str, Any],
    bfcl_cache: Dict[str, Any],
    *,
    tier: str = "D4_28d_whitebox_phys",
    n_recal_trajs: int = 50,
    epochs: int = 140,
    seed: int = 42,
    device: str = "cuda",
) -> Dict[str, Any]:
    cp_tr, cp_cal, cp_te, cc_cp_tr, cc_cp_cal, cc_cp_te, tk_cp_tr, tk_cp_cal, tk_cp_te, y_cp, sid_cp, vw_cp, pt_cp = _unpack(cp_cache, tier)
    bf_tr, bf_cal, bf_te, cc_bf_tr, cc_bf_cal, cc_bf_te, tk_bf_tr, tk_bf_cal, tk_bf_te, y_bf, sid_bf, vw_bf, pt_bf = _unpack(bfcl_cache, tier)

    x_recal, cc_recal, tk_recal = _subsample_clean_trajs(bf_tr, cc_bf_tr, tk_bf_tr, n_recal_trajs, seed)

    out: Dict[str, Any] = {
        "tier": tier,
        "contextpollute": {},
        "bfcl_mt_indomain": {},
        "bfcl_mt_transfer_zs": {},
        "bfcl_mt_transfer_recal_conformal_only": {},
        "bfcl_mt_transfer_recal_full": {},
        "meta": {},
    }

    for vname, kw in ABLATION_VARIANTS:
        # 1) Fit on ContextPollute -> eval CP + Transfer (ZS, recal conformal-only, recal full)
        det_cp = HistoFlowV4SlimV2(
            b_dim=cp_tr.shape[1], c_dim=cc_cp_tr.shape[1], epochs=epochs, seed=seed, device=device, **kw
        )
        t0 = time.time()
        det_cp.fit(cp_tr, tk_cp_tr, c_clean=cc_cp_tr)
        fit_cp_s = time.time() - t0
        cal_cp_sc, _ = det_cp.score_with_attribution(cp_cal, tk_cp_cal, c=cc_cp_cal)
        det_cp.fit_conformal(cal_cp_sc, tk_cp_cal, modes=AGG_MODES)
        te_cp_sc, _ = det_cp.score_with_attribution(cp_te, tk_cp_te, c=cc_cp_te)

        # Transfer ZS
        zs_sc, _ = det_cp.score_with_attribution(bf_te, tk_bf_te, c=cc_bf_te)
        # Transfer Recal Conformal-Only (update_scalers=False)
        det_rc_conf = copy.deepcopy(det_cp)
        det_rc_conf.recalibrate_target_clean(x_recal, tk_recal, c_tgt_clean=cc_recal, update_scalers=False)
        rc_conf_sc, _ = det_rc_conf.score_with_attribution(bf_te, tk_bf_te, c=cc_bf_te)
        # Transfer Recal Full (update_scalers=True)
        det_rc_full = copy.deepcopy(det_cp)
        det_rc_full.recalibrate_target_clean(x_recal, tk_recal, c_tgt_clean=cc_recal, update_scalers=True)
        rc_full_sc, _ = det_rc_full.score_with_attribution(bf_te, tk_bf_te, c=cc_bf_te)

        # 2) Fit on BFCL MT -> eval BFCL MT in-domain
        det_bf = HistoFlowV4SlimV2(
            b_dim=bf_tr.shape[1], c_dim=cc_bf_tr.shape[1], epochs=epochs, seed=seed, device=device, **kw
        )
        det_bf.fit(bf_tr, tk_bf_tr, c_clean=cc_bf_tr)
        cal_bf_sc, _ = det_bf.score_with_attribution(bf_cal, tk_bf_cal, c=cc_bf_cal)
        det_bf.fit_conformal(cal_bf_sc, tk_bf_cal, modes=AGG_MODES)
        te_bf_sc, _ = det_bf.score_with_attribution(bf_te, tk_bf_te, c=cc_bf_te)

        for agg in AGG_MODES:
            arm = f"{vname}__{agg}"
            out["contextpollute"][arm] = evaluate_scores(te_cp_sc, y_cp, tk_cp_te, sid_cp, vw_cp, pt_cp, agg_mode=agg, conformal_det=det_cp)
            out["bfcl_mt_indomain"][arm] = evaluate_scores(te_bf_sc, y_bf, tk_bf_te, sid_bf, vw_bf, pt_bf, agg_mode=agg, conformal_det=det_bf)
            out["bfcl_mt_transfer_zs"][arm] = evaluate_scores(zs_sc, y_bf, tk_bf_te, sid_bf, vw_bf, pt_bf, agg_mode=agg, conformal_det=det_cp)
            out["bfcl_mt_transfer_recal_conformal_only"][arm] = evaluate_scores(rc_conf_sc, y_bf, tk_bf_te, sid_bf, vw_bf, pt_bf, agg_mode=agg, conformal_det=det_rc_conf)
            out["bfcl_mt_transfer_recal_full"][arm] = evaluate_scores(rc_full_sc, y_bf, tk_bf_te, sid_bf, vw_bf, pt_bf, agg_mode=agg, conformal_det=det_rc_full)

        out["meta"][vname] = dict(num_params=int(det_cp.num_parameters()), fit_cp_sec=round(fit_cp_s, 2), **kw)
        cp_pm = out["contextpollute"][f"{vname}__peak_margin"]
        bf_pm = out["bfcl_mt_indomain"][f"{vname}__peak_margin"]
        rc_pm = out["bfcl_mt_transfer_recal_full"][f"{vname}__peak_margin"]
        print(
            f"[ABL {vname:<16}] CP(Ev={cp_pm['event_auroc']*100:5.2f} Tr={cp_pm['traj_auroc']*100:5.2f} FPR={cp_pm['conformal_clean_fpr']*100:5.2f}) | "
            f"BFCL(Tr={bf_pm['traj_auroc']*100:5.2f} H1={bf_pm['hit1']*100:5.2f} FPR={bf_pm['conformal_clean_fpr']*100:5.2f}) | "
            f"XFER_RC(Tr={rc_pm['traj_auroc']*100:5.2f} H1={rc_pm['hit1']*100:5.2f} FPR={rc_pm['conformal_clean_fpr']*100:5.2f})",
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
    res = run_ablation(cp, bf, tier=args.tier, n_recal_trajs=args.n_recal_trajs, epochs=args.epochs, seed=args.seed, device=args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved ablation to {args.out}")


if __name__ == "__main__":
    main()
