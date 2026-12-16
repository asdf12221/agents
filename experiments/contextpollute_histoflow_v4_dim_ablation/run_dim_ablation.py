#!/usr/bin/env python3
"""HistoFlow v4 (V10 Dual-View) Dimensionality & Latency Ablation (8 Tiers, Zero Extra Prefill).

Fixes the winning V10_dual_Point_Seq architecture (0.5*z(Point Copula-CNF) + 0.5*z(CausalSeq-CNF),
with near-data t in [0.70, 0.95] + Factorized Block Flow + Exact CNF RK4 NLL) and systematically
prunes / compresses feature dimensionality from 71d down to 12d:

  - D1_12d_dyn_only      : 12d (pure base dyn_v2, 1 block)
  - D2_24d_clean_svd     : 24d (71d compressed via clean-train-only per-block PCA: 8 + 8 + 8)
  - D3_26d_struct_dyn    : 26d (14 struct + 12 dyn_v2, no PCA, no v3 extra features)
  - D4_28d_whitebox_phys : 28d (pure frozen-LLM internal physics: 12 dyn_v2 + 11 R1-3 + 5 R3-5; ZERO text rules / PCA)
  - D5_36d_compact_3blk  : 36d (14 struct + 17 [dyn_v2 + R3-5] + 5 top-PCA)
  - D6_42d_base_v2       : 42d (classic base_v2: 14 struct + 12 dyn_v2 + 16 PCA; ZERO new v3 feature dims)
  - D7_58d_lean          : 58d (14 struct + 28 [dyn_v2 + R1-3 + R3-5] + 16 PCA)
  - D8_71d_full_V10      : 71d (full ALL_5_blocks upper-bound reference)

Directly loads existing `v3_features_cache_<tag>.npz` and logs exact inference latency (ms/traj).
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

from flow_v4_models import FactorizedHistoFlowV4, fisher_conformal_fusion, zscore_fuse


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
    scores: np.ndarray,
    labels: np.ndarray,
    sample_ids: Sequence[str],
    views: Sequence[str],
    pollution_types: Sequence[str],
    *,
    ptype_filter: Optional[str] = None,
) -> Dict[str, float]:
    n = len(scores)
    mask = np.ones(n, dtype=bool)
    if ptype_filter is not None:
        mask = np.array(
            [(v == "clean") or (pt == ptype_filter) for v, pt in zip(views, pollution_types)],
            dtype=bool,
        )

    sc, lb = scores[mask], labels[mask]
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

    return {
        "event_auroc": _auroc(lb, sc),
        "event_auprc": _auprc(lb, sc),
        "traj_auroc": _auroc(np.array(t_y), np.array(t_s)),
        "tpr_at_10fpr": tpr10,
        "hit1": float(np.mean(h1)) if h1 else 0.0,
        "hit3": float(np.mean(h3)) if h3 else 0.0,
    }


def _clean_svd_compress(
    X_tr: np.ndarray,
    X_cal: np.ndarray,
    X_te: np.ndarray,
    k: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit zero-leakage standardized SVD strictly on clean train split and project to k dims."""
    mu = X_tr.mean(axis=0, keepdims=True).astype(np.float64)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-4).astype(np.float64)
    Z_tr = (X_tr.astype(np.float64) - mu) / sd
    Z_cal = (X_cal.astype(np.float64) - mu) / sd
    Z_te = (X_te.astype(np.float64) - mu) / sd
    _, _, vt = np.linalg.svd(Z_tr, full_matrices=False)
    k_eff = min(int(k), vt.shape[0])
    proj = vt[:k_eff].T  # [D, k_eff]
    return (
        (Z_tr @ proj).astype(np.float32),
        (Z_cal @ proj).astype(np.float32),
        (Z_te @ proj).astype(np.float32),
    )


def build_dim_tiers(cache: Dict[str, Any]) -> List[Tuple[str, int, np.ndarray, np.ndarray, np.ndarray, List[List[int]]]]:
    """Returns list of (arm_name, total_dim, X_tr, X_cal, X_te, block_indices)."""
    def _get(prefix: str) -> Dict[str, np.ndarray]:
        b = cache[f"{prefix}_base_v2"].astype(np.float32)
        return {
            "struct": b[:, 0:14],
            "dyn_v2": b[:, 14:26],
            "pca16": b[:, 26:42],
            "pca5": b[:, 26:31],
            "r1_3": cache[f"{prefix}_f_r1_3"].astype(np.float32),
            "r2_1": cache[f"{prefix}_f_r2_1"].astype(np.float32),
            "r2_5": cache[f"{prefix}_f_r2_5"].astype(np.float32),
            "r3_2": cache[f"{prefix}_f_r3_2"].astype(np.float32),
            "r3_5": cache[f"{prefix}_f_r3_5"].astype(np.float32),
        }

    tr_pfx = "tr" if "tr_base_v2" in cache else "fit"
    te_pfx = "te" if "te_base_v2" in cache else "test"
    tr, cal, te = _get(tr_pfx), _get("cal"), _get(te_pfx)

    def _cat_blocks(block_keys: Sequence[Sequence[str]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[List[int]]]:
        tr_parts, cal_parts, te_parts, b_idx = [], [], [], []
        offset = 0
        for grp in block_keys:
            g_tr = np.concatenate([tr[k] for k in grp], axis=1)
            g_cal = np.concatenate([cal[k] for k in grp], axis=1)
            g_te = np.concatenate([te[k] for k in grp], axis=1)
            d = g_tr.shape[1]
            tr_parts.append(g_tr)
            cal_parts.append(g_cal)
            te_parts.append(g_te)
            b_idx.append(list(range(offset, offset + d)))
            offset += d
        return (
            np.concatenate(tr_parts, axis=1),
            np.concatenate(cal_parts, axis=1),
            np.concatenate(te_parts, axis=1),
            b_idx,
        )

    tiers: List[Tuple[str, int, np.ndarray, np.ndarray, np.ndarray, List[List[int]]]] = []

    # 1. D1: 12d pure dyn_v2
    xtr, xcal, xte, bidx = _cat_blocks([["dyn_v2"]])
    tiers.append(("D1_12d_dyn_only", xtr.shape[1], xtr, xcal, xte, bidx))

    # 2. D2: 24d Clean-train-only per-block SVD compression of full 71d (8 + 8 + 8)
    s_tr, s_cal, s_te = _clean_svd_compress(tr["struct"], cal["struct"], te["struct"], k=8)
    dyn_all_tr = np.concatenate([tr["dyn_v2"], tr["r1_3"], tr["r2_1"], tr["r2_5"], tr["r3_2"], tr["r3_5"]], axis=1)
    dyn_all_cal = np.concatenate([cal["dyn_v2"], cal["r1_3"], cal["r2_1"], cal["r2_5"], cal["r3_2"], cal["r3_5"]], axis=1)
    dyn_all_te = np.concatenate([te["dyn_v2"], te["r1_3"], te["r2_1"], te["r2_5"], te["r3_2"], te["r3_5"]], axis=1)
    d_tr, d_cal, d_te = _clean_svd_compress(dyn_all_tr, dyn_all_cal, dyn_all_te, k=8)
    p_tr, p_cal, p_te = _clean_svd_compress(tr["pca16"], cal["pca16"], te["pca16"], k=8)
    tiers.append((
        "D2_24d_clean_svd",
        24,
        np.concatenate([s_tr, d_tr, p_tr], axis=1),
        np.concatenate([s_cal, d_cal, p_cal], axis=1),
        np.concatenate([s_te, d_te, p_te], axis=1),
        [list(range(0, 8)), list(range(8, 16)), list(range(16, 24))],
    ))

    # 3. D3: 26d struct + dyn_v2 (no PCA, no v3 extra)
    xtr, xcal, xte, bidx = _cat_blocks([["struct"], ["dyn_v2"]])
    tiers.append(("D3_26d_struct_dyn", xtr.shape[1], xtr, xcal, xte, bidx))

    # 4. D4: 28d pure white-box LLM internal physics (ZERO structural rules, ZERO PCA)
    xtr, xcal, xte, bidx = _cat_blocks([["dyn_v2"], ["r1_3", "r3_5"]])
    tiers.append(("D4_28d_whitebox_phys", xtr.shape[1], xtr, xcal, xte, bidx))

    # 5. D5: 36d compact 3-modality (14 struct + 17 [dyn_v2 + R3-5] + 5 top-PCA)
    xtr, xcal, xte, bidx = _cat_blocks([["struct"], ["dyn_v2", "r3_5"], ["pca5"]])
    tiers.append(("D5_36d_compact_3blk", xtr.shape[1], xtr, xcal, xte, bidx))

    # 6. D6: 42d classic base_v2 (ZERO new v3 feature dimensions)
    xtr, xcal, xte, bidx = _cat_blocks([["struct"], ["dyn_v2"], ["pca16"]])
    tiers.append(("D6_42d_base_v2", xtr.shape[1], xtr, xcal, xte, bidx))

    # 7. D7: 58d lean (base_v2 + R1-3 + R3-5)
    xtr, xcal, xte, bidx = _cat_blocks([["struct"], ["dyn_v2", "r1_3", "r3_5"], ["pca16"]])
    tiers.append(("D7_58d_lean", xtr.shape[1], xtr, xcal, xte, bidx))

    # 8. D8: 71d full V10 upper-bound reference
    xtr, xcal, xte, bidx = _cat_blocks([["struct"], ["dyn_v2", "r1_3", "r2_1", "r2_5", "r3_2", "r3_5"], ["pca16"]])
    tiers.append(("D8_71d_full_V10", xtr.shape[1], xtr, xcal, xte, bidx))

    return tiers


def run_dim_ablation(
    cache: Dict[str, Any],
    *,
    epochs: int = 140,
    n_steps: int = 8,
    seed: int = 42,
    device: str = "cpu",
) -> Dict[str, Any]:
    tr_pfx = "tr" if "tr_ctx_origin" in cache else "fit"
    te_pfx = "te" if "te_ctx_origin" in cache else "test"

    co_tr, cc_tr = cache[f"{tr_pfx}_ctx_origin"].astype(np.float32), cache[f"{tr_pfx}_ctx_current"].astype(np.float32)
    co_cal, cc_cal = cache["cal_ctx_origin"].astype(np.float32), cache["cal_ctx_current"].astype(np.float32)
    co_te, cc_te = cache[f"{te_pfx}_ctx_origin"].astype(np.float32), cache[f"{te_pfx}_ctx_current"].astype(np.float32)

    tk_tr = [str(x) for x in cache[f"{tr_pfx}_traj_keys"].tolist()]
    tk_cal = [str(x) for x in cache["cal_traj_keys"].tolist()]
    tk_te = [str(x) for x in cache[f"{te_pfx}_traj_keys"].tolist()]

    y_te = cache[f"{te_pfx}_labels"].astype(np.int32)
    sids_te = [str(x) for x in cache[f"{te_pfx}_sample_ids"].tolist()]
    views_te = [str(x) for x in cache[f"{te_pfx}_views"].tolist()]
    ptypes_te = [str(x) for x in cache[f"{te_pfx}_pollution_types"].tolist()]
    n_te_trajs = max(1, len(set(tk_te)))
    c_dim = co_tr.shape[1]

    tiers = build_dim_tiers(cache)
    results: Dict[str, Any] = {"overall": {}, "wrong": {}, "insufficient": {}, "meta": {}}

    for arm, dim, X_tr, X_cal, X_te, blk_idx in tiers:
        t_fit0 = time.time()
        # View 1: Point-Anomaly Copula-CNF
        v_point = FactorizedHistoFlowV4(
            blk_idx, full_b_dim=dim, c_dim=c_dim,
            use_copula=True, use_causal_seq=False,
            epochs=epochs, seed=seed, device=device,
        )
        v_point.fit(X_tr, co_tr, cc_tr, tk_tr)

        # View 2: Causal Sequence Transition CNF
        v_seq = FactorizedHistoFlowV4(
            blk_idx, full_b_dim=dim, c_dim=c_dim,
            use_copula=False, use_causal_seq=True,
            epochs=epochs, seed=seed, device=device,
        )
        v_seq.fit(X_tr, co_tr, cc_tr, tk_tr)
        fit_sec = time.time() - t_fit0

        # Calibrate on clean cal split
        pt_cal_comps = v_point.score_components(X_cal, co_cal, cc_cal, tk_cal, t_min=0.70, t_max=0.95, include_nll=True, n_steps=n_steps)
        sq_cal_comps = v_seq.score_components(X_cal, co_cal, cc_cal, tk_cal, t_min=0.70, t_max=0.95, include_nll=True, n_steps=n_steps)

        # Time test inference cleanly
        if device == "cuda":
            torch.cuda.synchronize()
        t_inf0 = time.time()
        pt_te_comps = v_point.score_components(X_te, co_te, cc_te, tk_te, t_min=0.70, t_max=0.95, include_nll=True, n_steps=n_steps)
        sq_te_comps = v_seq.score_components(X_te, co_te, cc_te, tk_te, t_min=0.70, t_max=0.95, include_nll=True, n_steps=n_steps)
        pt_te, pt_cal = fisher_conformal_fusion(pt_te_comps, pt_cal_comps)
        sq_te, sq_cal = fisher_conformal_fusion(sq_te_comps, sq_cal_comps)
        fused_te = zscore_fuse(pt_te, pt_cal, sq_te, sq_cal, w_a=0.5)
        if device == "cuda":
            torch.cuda.synchronize()
        infer_ms_per_traj = (time.time() - t_inf0) * 1000.0 / n_te_trajs

        results["overall"][arm] = evaluate_scores(fused_te, y_te, sids_te, views_te, ptypes_te)
        results["wrong"][arm] = evaluate_scores(fused_te, y_te, sids_te, views_te, ptypes_te, ptype_filter="wrong")
        results["insufficient"][arm] = evaluate_scores(fused_te, y_te, sids_te, views_te, ptypes_te, ptype_filter="insufficient")
        results["meta"][arm] = {
            "dim": int(dim),
            "block_dims": [len(b) for b in blk_idx],
            "fit_sec": round(fit_sec, 2),
            "infer_ms_per_traj": round(infer_ms_per_traj, 3),
        }
        print(
            f"  [{arm:<22}] dim={dim:2d} blocks={str([len(b) for b in blk_idx]):<14} "
            f"| Hit@1={results['overall'][arm]['hit1']*100:5.2f}% | EvAUC={results['overall'][arm]['event_auroc']*100:5.2f}% "
            f"| TPR10={results['overall'][arm]['tpr_at_10fpr']*100:5.2f}% | infer={infer_ms_per_traj:5.2f} ms/traj"
        )
    return results


def print_table(results: Dict[str, Any], title: str) -> None:
    print("\n" + "=" * 136)
    print(title)
    print("=" * 136)
    hdr = (
        f"{'Arm':<22} | {'Dim':>3} | {'EvAUC':>6} | {'TrAUC':>6} | {'TPR@10':>6} | "
        f"{'Hit@1 (d vs 71d)':>16} | {'Hit@3':>6} | {'W-H1':>6} | {'I-H1':>6} | {'ms/tr':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    ref_h1 = results["overall"]["D8_71d_full_V10"]["hit1"]
    for arm, ov in results["overall"].items():
        w = results["wrong"][arm]
        ins = results["insufficient"][arm]
        meta = results["meta"][arm]
        dh1 = (ov["hit1"] - ref_h1) * 100.0
        d_str = "   ---" if arm == "D8_71d_full_V10" else f"{dh1:+6.2f}"
        print(
            f"{arm:<22} | {meta['dim']:3d} | {ov['event_auroc']*100:5.2f}% | {ov['traj_auroc']*100:5.2f}% | "
            f"{ov['tpr_at_10fpr']*100:5.2f}% | {ov['hit1']*100:5.2f}% ({d_str}) | {ov['hit3']*100:5.2f}% | "
            f"{w['hit1']*100:5.2f}% | {ins['hit1']*100:5.2f}% | {meta['infer_ms_per_traj']:6.2f}"
        )


def aggregate_5models(results_root: Path) -> None:
    tags = ["qwen1_7b", "qwen4b", "qwen8b", "hermes3_8b", "llama31_8b"]
    loaded: Dict[str, Dict[str, Any]] = {}
    for t in tags:
        p = results_root / f"histoflow_v4_dim_ablation_{t}" / "dim_ablation_ood600.json"
        if p.exists():
            loaded[t] = json.loads(p.read_text(encoding="utf-8"))
    if not loaded:
        print(f"[WARN] No dim_ablation_ood600.json found under {results_root}")
        return

    first = next(iter(loaded.values()))
    arms = list(first["overall"].keys())
    n_m = len(loaded)
    ref_h1 = float(np.mean([loaded[t]["overall"]["D8_71d_full_V10"]["hit1"] for t in loaded])) * 100.0
    ref_ms = float(np.mean([loaded[t]["meta"]["D8_71d_full_V10"]["infer_ms_per_traj"] for t in loaded]))

    print("\n" + "=" * 142)
    print(f"HistoFlow v4 (V10) Dimensionality Pruning Leaderboard ({n_m}-Model Macro Average: {', '.join(loaded.keys())})")
    print("=" * 142)
    hdr = (
        f"{'Arm':<22} | {'Dim':>3} | {'EvAUC':>6} | {'TrAUC':>6} | {'TPR10':>6} | "
        f"{'Hit@1 (d vs 71d)':>16} | {'Hit@3':>6} | {'W-H1':>5} | {'I-H1':>5} | {'ms/tr':>6} | {'Speed':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for arm in arms:
        dim = first["meta"][arm]["dim"]
        ev = float(np.mean([loaded[t]["overall"][arm]["event_auroc"] for t in loaded])) * 100.0
        tr = float(np.mean([loaded[t]["overall"][arm]["traj_auroc"] for t in loaded])) * 100.0
        tp = float(np.mean([loaded[t]["overall"][arm]["tpr_at_10fpr"] for t in loaded])) * 100.0
        h1 = float(np.mean([loaded[t]["overall"][arm]["hit1"] for t in loaded])) * 100.0
        h3 = float(np.mean([loaded[t]["overall"][arm]["hit3"] for t in loaded])) * 100.0
        wh1 = float(np.mean([loaded[t]["wrong"][arm]["hit1"] for t in loaded])) * 100.0
        ih1 = float(np.mean([loaded[t]["insufficient"][arm]["hit1"] for t in loaded])) * 100.0
        ms = float(np.mean([loaded[t]["meta"][arm]["infer_ms_per_traj"] for t in loaded]))
        spd = ref_ms / max(ms, 1e-6)
        d_str = "   ---" if arm == "D8_71d_full_V10" else f"{h1 - ref_h1:+6.2f}"
        print(
            f"{arm:<22} | {dim:3d} | {ev:5.2f}% | {tr:5.2f}% | {tp:5.2f}% | "
            f"{h1:5.2f}% ({d_str}) | {h3:5.2f}% | {wh1:5.2f} | {ih1:5.2f} | {ms:6.2f} | {spd:4.2f}x"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-cache", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--n-steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--aggregate-root", type=Path, default=None)
    args = ap.parse_args()

    if args.aggregate_root is not None:
        aggregate_5models(args.aggregate_root)
        return

    assert args.feature_cache is not None and args.feature_cache.exists(), f"Missing cache: {args.feature_cache}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Loading {args.feature_cache} | device={device} | epochs={args.epochs} | rk4_steps={args.n_steps}")
    npz = np.load(args.feature_cache, allow_pickle=True)
    cache = {k: npz[k] for k in npz.files}

    results = run_dim_ablation(cache, epochs=args.epochs, n_steps=args.n_steps, seed=args.seed, device=device)
    print_table(results, f"HistoFlow v4 (V10) Dimensionality Ablation — {args.feature_cache.name}")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[INFO] Saved results to {args.out_json}")


if __name__ == "__main__":
    main()
