#!/usr/bin/env python3
"""HistoFlow v4 Grand Synthesis 12-Arm Selection Ablation (Zero Extra LLM Prefill).

Directly loads the pre-extracted `v3_features_cache_<tag>.npz` from Detector v3 and
evaluates 12 clean, non-redundant arms combining:
  - Route A (FM Math 8_ALL): Near-data t50/t70 + 3-Block Factorized Flow + Exact CNF RK4 NLL
  - Route B (Detector v3 Winners): Native Chat Template + Lean vs ALL_5_blocks + Copula + CausalSeq
  - Dual-View Unsupervised Fusion & Decoupled Gate/Localize Deployment

Also provides `--aggregate-dir` mode to compute the 5-model macro average & 5/5 win-rate
leaderboard automatically once all 5 models finish.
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

from flow_v4_models import (
    FactorizedHistoFlowV4,
    FlowBlockV4,
    fisher_conformal_fusion,
    zscore_fuse,
)


# ---------------------------------------------------------------------------
# Metrics (Exact match to v2/v3 evaluation protocol + decoupled gate/loc support)
# ---------------------------------------------------------------------------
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
    loc_scores: np.ndarray,
    labels: np.ndarray,
    sample_ids: Sequence[str],
    views: Sequence[str],
    pollution_types: Sequence[str],
    *,
    gate_scores: Optional[np.ndarray] = None,
    ptype_filter: Optional[str] = None,
) -> Dict[str, float]:
    g_src = gate_scores if gate_scores is not None else loc_scores
    n = len(loc_scores)
    mask = np.ones(n, dtype=bool)
    if ptype_filter is not None:
        mask = np.array(
            [(v == "clean") or (pt == ptype_filter) for v, pt in zip(views, pollution_types)],
            dtype=bool,
        )

    sc_loc = loc_scores[mask]
    sc_gate = g_src[mask]
    lb = labels[mask]
    sids = [sample_ids[i] for i in range(n) if mask[i]]
    vws = [views[i] for i in range(n) if mask[i]]

    traj_max: Dict[Tuple[str, str], float] = {}
    traj_events: Dict[str, List[Tuple[float, int]]] = defaultdict(list)
    for sg, sl, y_val, sid, vw in zip(sc_gate, sc_loc, lb, sids, vws):
        key = (sid, vw)
        if key not in traj_max or sg > traj_max[key]:
            traj_max[key] = float(sg)
        if vw == "polluted":
            traj_events[sid].append((float(sl), int(y_val)))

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
        "event_auroc": _auroc(lb, sc_loc),
        "event_auprc": _auprc(lb, sc_loc),
        "traj_auroc": _auroc(np.array(t_y), np.array(t_s)),
        "tpr_at_10fpr": tpr10,
        "hit1": float(np.mean(h1)) if h1 else 0.0,
        "hit3": float(np.mean(h3)) if h3 else 0.0,
    }


# ---------------------------------------------------------------------------
# Feature Matrix & Physical Block Slicing
# ---------------------------------------------------------------------------
def _assemble_features(cache: Dict[str, Any], prefix: str, mode: str) -> Tuple[np.ndarray, List[List[int]]]:
    """Build feature matrix and 3 physical modality block index lists.

    base_v2 (42d) layout from feature_extractor_v3:
      [0:14]  -> Structural (14d)
      [14:26] -> LLM Dynamics v2 (12d)
      [26:42] -> Semantic PCA (16d)
    Additional blocks appended after 42:
      - mode == 'base': 42d
      - mode == 'lean': base_v2 (42) + f_r1_3 (11) + f_r3_5 (5) = 58d
      - mode == 'all5': base_v2 (42) + f_r1_3 (11) + f_r2_1 (4) + f_r2_5 (5) + f_r3_2 (4) + f_r3_5 (5) = 71d
    """
    base = cache[f"{prefix}_base_v2"].astype(np.float32)
    assert base.shape[1] == 42, f"Expected base_v2 dim 42, got {base.shape[1]}"
    if mode == "base":
        X = base
    elif mode == "lean":
        X = np.concatenate(
            [base, cache[f"{prefix}_f_r1_3"].astype(np.float32), cache[f"{prefix}_f_r3_5"].astype(np.float32)],
            axis=1,
        )
    elif mode == "all5":
        X = np.concatenate(
            [
                base,
                cache[f"{prefix}_f_r1_3"].astype(np.float32),
                cache[f"{prefix}_f_r2_1"].astype(np.float32),
                cache[f"{prefix}_f_r2_5"].astype(np.float32),
                cache[f"{prefix}_f_r3_2"].astype(np.float32),
                cache[f"{prefix}_f_r3_5"].astype(np.float32),
            ],
            axis=1,
        )
    else:
        raise ValueError(f"Unknown feature mode: {mode}")

    total_d = X.shape[1]
    struct_idx = list(range(0, 14))
    dyn_phys_idx = list(range(14, 26)) + list(range(42, total_d))
    pca_idx = list(range(26, 42))
    return X, [struct_idx, dyn_phys_idx, pca_idx]


def run_12_arm_v4_ablation(
    cache: Dict[str, Any],
    *,
    epochs: int = 140,
    n_steps: int = 8,
    seed: int = 42,
    device: str = "cpu",
) -> Dict[str, Dict[str, Dict[str, float]]]:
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
    c_dim = co_tr.shape[1]

    X_base_tr, _ = _assemble_features(cache, tr_pfx, "base")
    X_base_cal, _ = _assemble_features(cache, "cal", "base")
    X_base_te, _ = _assemble_features(cache, te_pfx, "base")

    X_lean_tr, blk_lean = _assemble_features(cache, tr_pfx, "lean")
    X_lean_cal, _ = _assemble_features(cache, "cal", "lean")
    X_lean_te, _ = _assemble_features(cache, te_pfx, "lean")

    X_all5_tr, blk_all5 = _assemble_features(cache, tr_pfx, "all5")
    X_all5_cal, _ = _assemble_features(cache, "cal", "all5")
    X_all5_te, _ = _assemble_features(cache, te_pfx, "all5")

    scores_map: Dict[str, Tuple[np.ndarray, Optional[np.ndarray]]] = {}

    def _fit_single_u01(X_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
        m = FlowBlockV4(X_tr.shape[1], c_dim, epochs=epochs, seed=seed, device=device)
        m.fit(X_tr, co_tr, cc_tr, tk_tr)
        return m.score_dual_residual(X_te, co_te, cc_te, tk_te, t_min=0.0, t_max=1.0)

    def _fit_and_score_fm8(
        X_tr: np.ndarray,
        X_cal: np.ndarray,
        X_te: np.ndarray,
        blk_idx: List[List[int]],
        *,
        use_copula: bool,
        use_causal_seq: bool,
        t_windows: Sequence[Tuple[str, float, float]],
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        fm = FactorizedHistoFlowV4(
            blk_idx,
            full_b_dim=X_tr.shape[1],
            c_dim=c_dim,
            use_copula=use_copula,
            use_causal_seq=use_causal_seq,
            epochs=epochs,
            seed=seed,
            device=device,
        )
        fm.fit(X_tr, co_tr, cc_tr, tk_tr)

        # Compute exact CNF NLL once per block (shared across t_windows!)
        nll_cal: List[np.ndarray] = []
        nll_te: List[np.ndarray] = []
        for blk, idxs in zip(fm.blocks, fm.block_indices):
            nll_cal.append(
                blk.score_dual_exact_nll(X_cal[:, idxs], co_cal, cc_cal, tk_cal, b_seq_full=X_cal, n_steps=n_steps)
            )
            nll_te.append(
                blk.score_dual_exact_nll(X_te[:, idxs], co_te, cc_te, tk_te, b_seq_full=X_te, n_steps=n_steps)
            )

        out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for label, t_min, t_max in t_windows:
            cal_list: List[np.ndarray] = []
            te_list: List[np.ndarray] = []
            for bi, (blk, idxs) in enumerate(zip(fm.blocks, fm.block_indices)):
                cal_list.append(
                    blk.score_dual_residual(
                        X_cal[:, idxs], co_cal, cc_cal, tk_cal, b_seq_full=X_cal, t_min=t_min, t_max=t_max
                    )
                )
                te_list.append(
                    blk.score_dual_residual(
                        X_te[:, idxs], co_te, cc_te, tk_te, b_seq_full=X_te, t_min=t_min, t_max=t_max
                    )
                )
                cal_list.append(nll_cal[bi])
                te_list.append(nll_te[bi])
            fused_te, fused_cal = fisher_conformal_fusion(te_list, cal_list)
            out[label] = (fused_te, fused_cal)
        return out

    # Stage 0 & 1: Baselines + Lean Feature Check
    t0 = time.time()
    scores_map["V0_v3_base"] = (_fit_single_u01(X_base_tr, X_base_te), None)
    scores_map["V1_v3_ALLf"] = (_fit_single_u01(X_all5_tr, X_all5_te), None)
    scores_map["V2_lean_u01"] = (_fit_single_u01(X_lean_tr, X_lean_te), None)
    print(f"  [Stage 0-1/4] Baselines & Lean u01 done in {time.time() - t0:.1f}s")

    # Stage 2: FM 8_ALL (A + B1 + B2) on ALL_5_blocks (t50 & t70) and Lean (t70)
    t1 = time.time()
    all5_fm8 = _fit_and_score_fm8(
        X_all5_tr, X_all5_cal, X_all5_te, blk_all5,
        use_copula=False, use_causal_seq=False,
        t_windows=[("t50", 0.50, 0.95), ("t70", 0.70, 0.95)],
    )
    scores_map["V3_ALLf_FM8_t50"] = (all5_fm8["t50"][0], None)
    scores_map["V4_ALLf_FM8_t70"] = (all5_fm8["t70"][0], None)

    lean_fm8 = _fit_and_score_fm8(
        X_lean_tr, X_lean_cal, X_lean_te, blk_lean,
        use_copula=False, use_causal_seq=False,
        t_windows=[("t70", 0.70, 0.95)],
    )
    scores_map["V5_lean_FM8_t70"] = (lean_fm8["t70"][0], None)
    print(f"  [Stage 2/4] FM 8_ALL factorized CNF done in {time.time() - t1:.1f}s")

    # Stage 3: Orthogonal Fusion with Copula (R2-2) & CausalSeq (R1-2)
    t2 = time.time()
    v6_res = _fit_and_score_fm8(
        X_all5_tr, X_all5_cal, X_all5_te, blk_all5,
        use_copula=True, use_causal_seq=False,
        t_windows=[("t70", 0.70, 0.95)],
    )["t70"]
    scores_map["V6_ALLf_FM8_Cop"] = (v6_res[0], None)

    v7_res = _fit_and_score_fm8(
        X_lean_tr, X_lean_cal, X_lean_te, blk_lean,
        use_copula=True, use_causal_seq=False,
        t_windows=[("t70", 0.70, 0.95)],
    )["t70"]
    scores_map["V7_lean_FM8_Cop"] = (v7_res[0], None)

    v8_res = _fit_and_score_fm8(
        X_all5_tr, X_all5_cal, X_all5_te, blk_all5,
        use_copula=False, use_causal_seq=True,
        t_windows=[("t70", 0.70, 0.95)],
    )["t70"]
    scores_map["V8_ALLf_FM8_Seq"] = (v8_res[0], None)

    v9_res = _fit_and_score_fm8(
        X_all5_tr, X_all5_cal, X_all5_te, blk_all5,
        use_copula=True, use_causal_seq=True,
        t_windows=[("t70", 0.70, 0.95)],
    )["t70"]
    scores_map["V9_ALLf_FM8_CopSeq"] = (v9_res[0], None)
    print(f"  [Stage 3/4] Copula + CausalSeq CNF done in {time.time() - t2:.1f}s")

    # Stage 4: Dual-View Unsupervised Fusion & Decoupled Deployment
    v10_te = zscore_fuse(v6_res[0], v6_res[1], v8_res[0], v8_res[1], w_a=0.5)
    scores_map["V10_dual_Point_Seq"] = (v10_te, None)
    scores_map["V11_decoupled_Gate_Loc"] = (v10_te, v8_res[0])
    print("  [Stage 4/4] Dual-View & Decoupled heads done.")

    results: Dict[str, Dict[str, Dict[str, float]]] = {"overall": {}, "wrong": {}, "insufficient": {}}
    for arm, (loc_s, gate_s) in scores_map.items():
        results["overall"][arm] = evaluate_scores(loc_s, y_te, sids_te, views_te, ptypes_te, gate_scores=gate_s)
        results["wrong"][arm] = evaluate_scores(
            loc_s, y_te, sids_te, views_te, ptypes_te, gate_scores=gate_s, ptype_filter="wrong"
        )
        results["insufficient"][arm] = evaluate_scores(
            loc_s, y_te, sids_te, views_te, ptypes_te, gate_scores=gate_s, ptype_filter="insufficient"
        )
    return results


def print_table(results: Dict[str, Dict[str, Dict[str, float]]], title: str) -> None:
    print("\n" + "=" * 124)
    print(title)
    print("=" * 124)
    hdr = (
        f"{'Arm':<24} | {'EvAUC':>6} | {'EvPR':>6} | {'TrAUC':>6} | {'TPR@10':>6} | "
        f"{'Hit@1 (d)':>14} | {'Hit@3':>6} | {'Wrong H@1':>9} | {'Insuff H@1':>10}"
    )
    print(hdr)
    print("-" * len(hdr))
    base_h1 = results["overall"]["V0_v3_base"]["hit1"]
    for arm, ov in results["overall"].items():
        w = results["wrong"][arm]
        ins = results["insufficient"][arm]
        dh1 = (ov["hit1"] - base_h1) * 100.0
        d_str = "   ---" if arm == "V0_v3_base" else f"{dh1:+6.2f}"
        print(
            f"{arm:<24} | {ov['event_auroc']*100:5.2f}% | {ov['event_auprc']*100:5.2f}% | "
            f"{ov['traj_auroc']*100:5.2f}% | {ov['tpr_at_10fpr']*100:5.2f}% | "
            f"{ov['hit1']*100:5.2f}% ({d_str}) | {ov['hit3']*100:5.2f}% | "
            f"{w['hit1']*100:8.2f}% | {ins['hit1']*100:9.2f}%"
        )


def aggregate_5models(results_root: Path) -> None:
    tags = ["qwen1_7b", "qwen4b", "qwen8b", "hermes3_8b", "llama31_8b"]
    loaded: Dict[str, Dict[str, Any]] = {}
    for t in tags:
        p = results_root / f"histoflow_v4_ablation_{t}" / "v4_ablation_ood600.json"
        if p.exists():
            loaded[t] = json.loads(p.read_text(encoding="utf-8"))
    if not loaded:
        print(f"[WARN] No v4_ablation_ood600.json found under {results_root}")
        return

    first = next(iter(loaded.values()))
    arms = list(first["overall"].keys())
    n_m = len(loaded)
    print("\n" + "=" * 134)
    print(f"HistoFlow v4 Selection Leaderboard ({n_m}-Model Macro Average: {', '.join(loaded.keys())})")
    print("=" * 134)
    hdr = (
        f"{'Arm':<24} | {'EvAUC':>6} {'(d)':>6} | {'TrAUC':>6} {'(d)':>6} | "
        f"{'TPR10':>6} {'(d)':>6} | {'Hit@1':>6} {'(d)':>6} | {'Hit@3':>6} | {'W-H1':>5} | {'I-H1':>5} | {'WinH1':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    base_ev = float(np.mean([loaded[t]["overall"]["V0_v3_base"]["event_auroc"] for t in loaded])) * 100.0
    base_tr = float(np.mean([loaded[t]["overall"]["V0_v3_base"]["traj_auroc"] for t in loaded])) * 100.0
    base_tp = float(np.mean([loaded[t]["overall"]["V0_v3_base"]["tpr_at_10fpr"] for t in loaded])) * 100.0
    base_h1 = float(np.mean([loaded[t]["overall"]["V0_v3_base"]["hit1"] for t in loaded])) * 100.0

    for arm in arms:
        ev = float(np.mean([loaded[t]["overall"][arm]["event_auroc"] for t in loaded])) * 100.0
        tr = float(np.mean([loaded[t]["overall"][arm]["traj_auroc"] for t in loaded])) * 100.0
        tp = float(np.mean([loaded[t]["overall"][arm]["tpr_at_10fpr"] for t in loaded])) * 100.0
        h1 = float(np.mean([loaded[t]["overall"][arm]["hit1"] for t in loaded])) * 100.0
        h3 = float(np.mean([loaded[t]["overall"][arm]["hit3"] for t in loaded])) * 100.0
        wh1 = float(np.mean([loaded[t]["wrong"][arm]["hit1"] for t in loaded])) * 100.0
        ih1 = float(np.mean([loaded[t]["insufficient"][arm]["hit1"] for t in loaded])) * 100.0
        wins = sum(
            1 for t in loaded if loaded[t]["overall"][arm]["hit1"] >= loaded[t]["overall"]["V0_v3_base"]["hit1"]
        )
        print(
            f"{arm:<24} | {ev:5.2f}% {ev-base_ev:+5.2f} | {tr:5.2f}% {tr-base_tr:+5.2f} | "
            f"{tp:5.2f}% {tp-base_tp:+5.2f} | {h1:5.2f}% {h1-base_h1:+5.2f} | "
            f"{h3:5.2f}% | {wh1:5.2f} | {ih1:5.2f} | {wins}/{n_m}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-cache", type=Path, default=None, help="Path to v3_features_cache_<tag>.npz")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--n-steps", type=int, default=8, help="RK4 ODE steps for exact CNF NLL")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--aggregate-root", type=Path, default=None, help="If set, aggregate all 5 models under this results root")
    args = ap.parse_args()

    if args.aggregate_root is not None:
        aggregate_5models(args.aggregate_root)
        return

    assert args.feature_cache is not None and args.feature_cache.exists(), (
        f"Missing --feature-cache: {args.feature_cache}"
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Loading {args.feature_cache} | device={device} | epochs={args.epochs} | rk4_steps={args.n_steps}")
    npz = np.load(args.feature_cache, allow_pickle=True)
    cache = {k: npz[k] for k in npz.files}

    results = run_12_arm_v4_ablation(
        cache, epochs=args.epochs, n_steps=args.n_steps, seed=args.seed, device=device
    )
    print_table(results, f"HistoFlow v4 12-Arm Selection Ablation — {args.feature_cache.name}")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[INFO] Saved results to {args.out_json}")


if __name__ == "__main__":
    main()
