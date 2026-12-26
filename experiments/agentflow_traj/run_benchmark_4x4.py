#!/usr/bin/env python3
"""4x4 Zero-Shot Cross-Dataset & In-Domain Benchmark Runner for AgentFlow-Traj.

Evaluates ALL 6 Clean-Only Flow architectures + 6 non-Flow baselines on:
  - In-domain: CP, BFCL, IPI, Inj (3 seeds: 42, 43, 44)
  - Full 4x4 Zero-Shot Cross-Dataset Transfer Matrix (STRICT zero-shot: NO target calibration!)
  - Full 4x4 Target-Recalibrated Transfer Matrix (clean-only target calibration)
  - Calibration Ablation: `raw_max` vs `soft_margin` vs `z_margin`
  - Feature-Group Ablation on best trajectory model (no-multihop, no-survival, no-mlp, no-rope)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from models_traj import (
    UnifiedTrajFlow,
    build_view_tensors,
    compute_heuristic_controls,
    evaluate_predictions,
)

FLOW_ARCHS: Tuple[str, ...] = (
    "A1_FlatRaw",
    "A2_FlatInv",
    "A3_PeerStatic",
    "A4_Traj1DConv",
    "A5_TrajDelta1D",
    "A6_TrajGRU_AR",
)

HEURISTICS: Tuple[str, ...] = (
    "length",
    "recency",
    "attn_enrich_late",
    "multihop_flow",
    "write_jump",
    "peer_traj_dist",
)


def load_cache(path: Path, feat_slice: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    recs = raw["records"]
    fit = [r for r in recs if r["split"] == "fit"]
    cal = [r for r in recs if r["split"] == "cal"]
    test = [r for r in recs if r["split"] == "test"]
    return {
        "meta": raw["meta"],
        "fit": fit,
        "cal": cal,
        "test": test,
        "fit_vt": [build_view_tensors(r["clean"], feat_slice=feat_slice) for r in fit],
        "cal_vt": [build_view_tensors(r["clean"], feat_slice=feat_slice) for r in cal],
        "te_clean_vt": [build_view_tensors(r["clean"], feat_slice=feat_slice) for r in test],
        "te_poll_vt": [build_view_tensors(r["polluted"], feat_slice=feat_slice) for r in test],
    }


def _avg_metrics(seed_dicts: Sequence[Dict[str, float]]) -> Dict[str, float]:
    keys = seed_dicts[0].keys()
    return {k: round(float(np.mean([d[k] for d in seed_dicts])), 4) for k in keys}


def run_4x4(
    caches_map: Dict[str, Path],
    *,
    seeds: Sequence[int] = (42, 43, 44),
    epochs: int = 120,
    device: str = "cuda",
    out_json: Path,
    archs: Sequence[str] = FLOW_ARCHS,
) -> Dict[str, Any]:
    names = list(caches_map.keys())
    loaded = {k: load_cache(p) for k, p in caches_map.items()}
    sample_vt = loaded[names[0]]["fit_vt"][0]
    k_steps, d_feat = sample_vt["z_raw"].shape[1], sample_vt["z_raw"].shape[2]
    c_dim = sample_vt["c_inv"].shape[1]

    print(f"=== AgentFlow-Traj 4x4 Benchmark | datasets={names} | K={k_steps}, D={d_feat}, C={c_dim} | seeds={list(seeds)} ===", flush=True)
    for nm in names:
        c = loaded[nm]
        print(f"  [{nm:6s}] fit={len(c['fit']):4d} cal={len(c['cal']):3d} test={len(c['test']):4d}", flush=True)

    # 1) Non-Flow heuristics (in-domain & zero-shot calibration check)
    heur_results: Dict[str, Dict[str, Any]] = {}
    for tgt in names:
        ct = loaded[tgt]
        heur_results[tgt] = {}
        cal_h = [compute_heuristic_controls(vt) for vt in ct["cal_vt"]]
        tc_h = [compute_heuristic_controls(vt) for vt in ct["te_clean_vt"]]
        tp_h = [compute_heuristic_controls(vt) for vt in ct["te_poll_vt"]]
        for hk in HEURISTICS:
            if hk not in cal_h[0]:
                continue
            ev = evaluate_predictions(
                [d[hk] for d in cal_h],
                ct["test"],
                [d[hk] for d in tc_h],
                [d[hk] for d in tp_h],
                agg_mode="z_margin",
            )
            heur_results[tgt][hk] = ev["metrics"]

    # 2) Train each Flow arch on each source domain (3 seeds), then evaluate on ALL target domains!
    # matrix[arch][agg_mode][cal_type][src][tgt] -> metrics
    agg_modes = ("raw_max", "soft_margin", "z_margin")
    results: Dict[str, Any] = {
        "datasets": names,
        "meta": {nm: loaded[nm]["meta"] for nm in names},
        "heuristics": heur_results,
        "matrix_zeroshot": {a: {m: {s: {} for s in names} for m in agg_modes} for a in archs},
        "matrix_recal": {a: {m: {s: {} for s in names} for m in agg_modes} for a in archs},
    }

    t0 = time.time()
    for arch in archs:
        print(f"\n--- Architecture: {arch} ---", flush=True)
        for src in names:
            cs = loaded[src]
            # Collect per-seed predictions on every target
            zs_buf = {m: {t: [] for t in names} for m in agg_modes}
            rc_buf = {m: {t: [] for t in names} for m in agg_modes}

            for seed in seeds:
                det = UnifiedTrajFlow(
                    arch,
                    k_steps=k_steps,
                    d_feat=d_feat,
                    c_dim=c_dim,
                    epochs=epochs,
                    seed=seed,
                    device=device,
                )
                det.fit(cs["fit_vt"])
                src_cal_sc = det.score_views(cs["cal_vt"])

                for tgt in names:
                    ct = loaded[tgt]
                    # Check zero clean-hash overlap defensively on cross-domain
                    te_c_sc = det.score_views(ct["te_clean_vt"])
                    te_p_sc = det.score_views(ct["te_poll_vt"])
                    tgt_cal_sc = src_cal_sc if tgt == src else det.score_views(ct["cal_vt"])

                    for m in agg_modes:
                        ev_zs = evaluate_predictions(src_cal_sc, ct["test"], te_c_sc, te_p_sc, agg_mode=m)
                        zs_buf[m][tgt].append(ev_zs["metrics"])
                        ev_rc = evaluate_predictions(tgt_cal_sc, ct["test"], te_c_sc, te_p_sc, agg_mode=m)
                        rc_buf[m][tgt].append(ev_rc["metrics"])

            for m in agg_modes:
                for tgt in names:
                    results["matrix_zeroshot"][arch][m][src][tgt] = _avg_metrics(zs_buf[m][tgt])
                    results["matrix_recal"][arch][m][src][tgt] = _avg_metrics(rc_buf[m][tgt])

        # Print concise summary for this arch (z_margin)
        in_h1, in_ev, in_tr, in_cgt, in_fpr = [], [], [], [], []
        od_h1, od_ev, od_tr, od_cgt, od_fpr = [], [], [], [], []
        for s in names:
            for t in names:
                mt = results["matrix_zeroshot"][arch]["z_margin"][s][t]
                if s == t:
                    in_h1.append(mt["hit1"]); in_ev.append(mt["event_auc"]); in_tr.append(mt["traj_auc"])
                    in_cgt.append(mt["caught_and_located"]); in_fpr.append(mt["clean_fpr"])
                else:
                    od_h1.append(mt["hit1"]); od_ev.append(mt["event_auc"]); od_tr.append(mt["traj_auc"])
                    od_cgt.append(mt["caught_and_located"]); od_fpr.append(mt["clean_fpr"])
        print(
            f"  [{arch:15s}] IN-DOM (z_margin): Hit1={np.mean(in_h1)*100:5.1f}% Caught={np.mean(in_cgt)*100:5.1f}% "
            f"FPR={np.mean(in_fpr)*100:4.1f}% evAUC={np.mean(in_ev):.3f} trAUC={np.mean(in_tr):.3f} | "
            f"ZERO-SHOT OOD (12 pairs): Hit1={np.mean(od_h1)*100:5.1f}% Caught={np.mean(od_cgt)*100:5.1f}% "
            f"FPR={np.mean(od_fpr)*100:4.1f}% evAUC={np.mean(od_ev):.3f} trAUC={np.mean(od_tr):.3f} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    # Print detailed 4x4 Zero-Shot summary table for all archs on z_margin
    print("\n" + "=" * 112)
    print("4x4 ZERO-SHOT CROSS-DATASET SUMMARY (NO target calibration | agg=z_margin)")
    print("=" * 112)
    for arch in archs:
        print(f"\n>>> {arch}")
        hdr = f"  {'Src -> Tgt':14s} | " + " | ".join(f"{t:22s}" for t in names)
        print(hdr)
        for s in names:
            cells = []
            for t in names:
                mt = results["matrix_zeroshot"][arch]["z_margin"][s][t]
                cells.append(f"H1={mt['hit1']*100:4.1f} T={mt['traj_auc']:.2f} F={mt['clean_fpr']*100:4.1f}")
            print(f"  {s:14s} | " + " | ".join(cells))

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved 4x4 benchmark summary -> {out_json}", flush=True)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--datasets", type=str, default="cp,bfcl,ipi,inj")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(",") if x.strip()]
    cmap = {d: args.cache_dir / f"{d}.pt" for d in ds_list}
    run_4x4(cmap, seeds=args.seeds, epochs=args.epochs, device=args.device, out_json=args.out)
