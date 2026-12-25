#!/usr/bin/env python3
"""Cross-Dataset Transfer for HistoFlow v4-Slim v2:
Evaluates BOTH:
  1) Strict Zero-Shot Transfer (`zero_shot`): trained & calibrated ONLY on source cache (ContextPollute)
  2) Zero-Retrain Unsupervised Target-Clean Recalibration (`recal_N50`): Flow weights 100% frozen,
     updates only robust scalers + Split Conformal thresholds using N unlabeled clean target trajs.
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

from flow_v4_slim import HistoFlowV4SlimV2, group_indices_by_traj
from run_v4_slim import evaluate_scores, get_tier


def _subsample_clean_trajs(
    x: np.ndarray, c: np.ndarray, traj_keys: Sequence[str], n_trajs: int, seed: int
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    groups = group_indices_by_traj(traj_keys)
    rng = np.random.default_rng(seed)
    n_take = min(n_trajs, len(groups))
    chosen = rng.choice(len(groups), size=n_take, replace=False)
    idx = [i for g_idx in chosen for i in groups[int(g_idx)]]
    return x[idx], c[idx], [traj_keys[i] for i in idx]


def run_transfer_v2(
    src_cache: Dict[str, Any],
    tgt_cache: Dict[str, Any],
    *,
    include_d5: bool = True,
    n_recal_trajs: int = 50,
    epochs: int = 140,
    seed: int = 42,
    device: str = "cuda",
) -> Dict[str, Any]:
    tr_pfx = "tr" if "tr_base_v2" in src_cache else "fit"
    tgt_tr_pfx = "tr" if "tr_base_v2" in tgt_cache else "fit"
    te_pfx = "te" if "te_base_v2" in tgt_cache else "test"

    tk_tr = [str(x) for x in src_cache[f"{tr_pfx}_traj_keys"].tolist()]
    tk_cal = [str(x) for x in src_cache["cal_traj_keys"].tolist()]
    tk_tgt_pool = [str(x) for x in tgt_cache[f"{tgt_tr_pfx}_traj_keys"].tolist()]
    tk_te = [str(x) for x in tgt_cache[f"{te_pfx}_traj_keys"].tolist()]

    cc_tr = src_cache[f"{tr_pfx}_ctx_current"].astype(np.float32)
    cc_cal = src_cache["cal_ctx_current"].astype(np.float32)
    cc_tgt_pool = tgt_cache[f"{tgt_tr_pfx}_ctx_current"].astype(np.float32)
    cc_te = tgt_cache[f"{te_pfx}_ctx_current"].astype(np.float32)

    y_te = tgt_cache[f"{te_pfx}_labels"].astype(np.int32)
    sids_te = [str(x) for x in tgt_cache[f"{te_pfx}_sample_ids"].tolist()]
    views_te = [str(x) for x in tgt_cache[f"{te_pfx}_views"].tolist()]
    ptypes_te = [str(x) for x in tgt_cache[f"{te_pfx}_pollution_types"].tolist()]
    n_te_trajs = max(1, len(set(tk_te)))

    tier_names = ["D1_12d_dyn_only", "D4_28d_whitebox_phys"]
    if include_d5:
        tier_names.append("D5_36d_compact")

    model_configs = [
        ("point_robust", "none"),
        ("delta_peer", "delta"),
        ("delta_noc", "delta_noc"),
    ]
    agg_modes = ("raw_max", "peak_margin", "peak_z")

    results: Dict[str, Any] = {"zero_shot": {}, f"recal_N{n_recal_trajs}": {}, "meta": {}}
    for tname in tier_names:
        x_tr = get_tier(src_cache, tr_pfx, tname)
        x_cal = get_tier(src_cache, "cal", tname)
        x_tgt_pool = get_tier(tgt_cache, tgt_tr_pfx, tname)
        x_te = get_tier(tgt_cache, te_pfx, tname)

        x_recal, cc_recal, tk_recal = _subsample_clean_trajs(
            x_tgt_pool, cc_tgt_pool, tk_tgt_pool, n_recal_trajs, seed
        )

        for cname, peer_mode in model_configs:
            det = HistoFlowV4SlimV2(
                b_dim=x_tr.shape[1],
                c_dim=cc_tr.shape[1],
                peer_mode=peer_mode,
                epochs=epochs,
                seed=seed,
                device=device,
            )
            t0 = time.time()
            det.fit(x_tr, tk_tr, c_clean=cc_tr)
            fit_sec = time.time() - t0

            # 1) Strict Zero-Shot
            cal_sc, _ = det.score_with_attribution(x_cal, tk_cal, c=cc_cal)
            det.fit_conformal(cal_sc, tk_cal, modes=agg_modes)
            zs_sc, _ = det.score_with_attribution(x_te, tk_te, c=cc_te)

            # 2) Zero-Retrain Target-Clean Recalibration (frozen flow weights)
            det_recal = copy.deepcopy(det)
            det_recal.recalibrate_target_clean(x_recal, tk_recal, c_tgt_clean=cc_recal, update_scalers=True)
            rc_sc, _ = det_recal.score_with_attribution(x_te, tk_te, c=cc_te)

            for agg in agg_modes:
                arm = f"{tname}__{cname}__{agg}"
                ov_zs = evaluate_scores(
                    zs_sc, y_te, tk_te, sids_te, views_te, ptypes_te, agg_mode=agg, conformal_det=det
                )
                ov_rc = evaluate_scores(
                    rc_sc, y_te, tk_te, sids_te, views_te, ptypes_te, agg_mode=agg, conformal_det=det_recal
                )
                results["zero_shot"][arm] = ov_zs
                results[f"recal_N{n_recal_trajs}"][arm] = ov_rc
                results["meta"][arm] = {
                    "dim": int(x_tr.shape[1]),
                    "peer_mode": peer_mode,
                    "agg_mode": agg,
                    "n_recal_trajs": int(n_recal_trajs),
                    "num_params": int(det.num_parameters()),
                    "fit_sec": round(fit_sec, 2),
                }
                print(
                    f"[ZS  {arm:<44}] TrAUC={ov_zs['traj_auroc']*100:5.2f}% Hit@1={ov_zs['hit1']*100:5.2f}% "
                    f"CleanFPR={ov_zs.get('conformal_clean_fpr', 0)*100:6.2f}% | "
                    f"[RC{n_recal_trajs}] TrAUC={ov_rc['traj_auroc']*100:5.2f}% Hit@1={ov_rc['hit1']*100:5.2f}% "
                    f"CleanFPR={ov_rc.get('conformal_clean_fpr', 0)*100:5.2f}% PollTPR={ov_rc.get('conformal_poll_tpr', 0)*100:5.2f}%",
                    flush=True,
                )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-cache", type=Path, required=True)
    ap.add_argument("--tgt-cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--include-d5", action="store_true")
    ap.add_argument("--n-recal-trajs", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    src = dict(np.load(args.src_cache, allow_pickle=True))
    tgt = dict(np.load(args.tgt_cache, allow_pickle=True))
    res = run_transfer_v2(
        src,
        tgt,
        include_d5=args.include_d5,
        n_recal_trajs=args.n_recal_trajs,
        epochs=args.epochs,
        seed=args.seed,
        device=args.device,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved transfer v2 results to {args.out}")


if __name__ == "__main__":
    main()
