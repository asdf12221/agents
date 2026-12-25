#!/usr/bin/env python3
"""Zero-shot Cross-Dataset Transfer for HistoFlow v4-Slim:
Fit & calibrate ONLY on source cache (ContextPollute), evaluate on target cache (BFCL Multi-Turn).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from flow_v4_slim import HistoFlowV4Slim
from run_v4_slim import evaluate_scores


def _get_tier(cache: Dict[str, Any], pfx: str, name: str) -> np.ndarray:
    b = cache[f"{pfx}_base_v2"].astype(np.float32)
    if name == "D1_12d_dyn_only":
        return b[:, 14:26]
    if name == "D4_28d_whitebox_phys":
        return np.concatenate(
            [b[:, 14:26], cache[f"{pfx}_f_r1_3"].astype(np.float32), cache[f"{pfx}_f_r3_5"].astype(np.float32)],
            axis=1,
        )
    if name == "D5_36d_compact":
        return np.concatenate(
            [b[:, 0:14], b[:, 14:26], cache[f"{pfx}_f_r3_5"].astype(np.float32), b[:, 26:31]],
            axis=1,
        )
    raise ValueError(name)


def run_transfer(
    src_cache: Dict[str, Any],
    tgt_cache: Dict[str, Any],
    *,
    include_d5: bool = True,
    epochs: int = 140,
    seed: int = 42,
    device: str = "cuda",
) -> Dict[str, Any]:
    tr_pfx = "tr" if "tr_base_v2" in src_cache else "fit"
    te_pfx = "te" if "te_base_v2" in tgt_cache else "test"

    tk_tr = [str(x) for x in src_cache[f"{tr_pfx}_traj_keys"].tolist()]
    tk_cal = [str(x) for x in src_cache["cal_traj_keys"].tolist()]
    tk_te = [str(x) for x in tgt_cache[f"{te_pfx}_traj_keys"].tolist()]
    cc_tr = src_cache[f"{tr_pfx}_ctx_current"].astype(np.float32)
    cc_cal = src_cache["cal_ctx_current"].astype(np.float32)
    cc_te = tgt_cache[f"{te_pfx}_ctx_current"].astype(np.float32)

    y_te = tgt_cache[f"{te_pfx}_labels"].astype(np.int32)
    sids_te = [str(x) for x in tgt_cache[f"{te_pfx}_sample_ids"].tolist()]
    views_te = [str(x) for x in tgt_cache[f"{te_pfx}_views"].tolist()]
    ptypes_te = [str(x) for x in tgt_cache[f"{te_pfx}_pollution_types"].tolist()]
    n_te_trajs = max(1, len(set(tk_te)))

    tier_names = ["D1_12d_dyn_only", "D4_28d_whitebox_phys"]
    if include_d5:
        tier_names.append("D5_36d_compact")

    configs = [
        ("single_point_t70", False, 0.70, 0.95),
        ("single_peer_t70", True, 0.70, 0.95),
        ("single_peer_full_t", True, 0.05, 0.95),
    ]

    results: Dict[str, Any] = {"overall": {}, "wrong": {}, "insufficient": {}, "meta": {}}
    for tname in tier_names:
        x_tr = _get_tier(src_cache, tr_pfx, tname)
        x_cal = _get_tier(src_cache, "cal", tname)
        x_te = _get_tier(tgt_cache, te_pfx, tname)
        for cname, use_peer, t_min, t_max in configs:
            arm = f"{tname}__{cname}"
            det = HistoFlowV4Slim(
                b_dim=x_tr.shape[1],
                c_dim=cc_tr.shape[1],
                use_peer_ctx=use_peer,
                epochs=epochs,
                seed=seed,
                device=device,
            )
            t0 = time.time()
            det.fit(x_tr, tk_tr, c_clean=cc_tr)
            fit_sec = time.time() - t0

            cal_sc, _ = det.score_with_attribution(x_cal, tk_cal, c=cc_cal, t_min=t_min, t_max=t_max)
            det.fit_conformal(cal_sc, tk_cal)

            if device == "cuda":
                torch.cuda.synchronize()
            t1 = time.time()
            te_sc, _ = det.score_with_attribution(x_te, tk_te, c=cc_te, t_min=t_min, t_max=t_max)
            if device == "cuda":
                torch.cuda.synchronize()
            infer_ms = (time.time() - t1) * 1000.0 / n_te_trajs

            ov = evaluate_scores(te_sc, y_te, sids_te, views_te, ptypes_te, conformal_det=det)
            results["overall"][arm] = ov
            results["wrong"][arm] = evaluate_scores(te_sc, y_te, sids_te, views_te, ptypes_te, ptype_filter="wrong")
            results["insufficient"][arm] = evaluate_scores(te_sc, y_te, sids_te, views_te, ptypes_te, ptype_filter="insufficient")
            results["meta"][arm] = {
                "dim": int(x_tr.shape[1]),
                "use_peer_ctx": bool(use_peer),
                "t_range": [t_min, t_max],
                "num_params": int(det.num_parameters()),
                "fit_sec": round(fit_sec, 2),
                "infer_ms_per_traj": round(infer_ms, 3),
            }
            print(
                f"[XFER {arm:<40}] EvAUC={ov['event_auroc']*100:5.2f}% TrAUC={ov['traj_auroc']*100:5.2f}% "
                f"Hit@1={ov['hit1']*100:5.2f}% TPR@10={ov['tpr_at_10fpr']*100:5.2f}% ({infer_ms:.2f} ms/traj)",
                flush=True,
            )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-cache", type=Path, required=True)
    ap.add_argument("--tgt-cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--include-d5", action="store_true")
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    src = dict(np.load(args.src_cache, allow_pickle=True))
    tgt = dict(np.load(args.tgt_cache, allow_pickle=True))
    res = run_transfer(src, tgt, include_d5=args.include_d5, epochs=args.epochs, seed=args.seed, device=args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved transfer results to {args.out}")


if __name__ == "__main__":
    main()
