#!/usr/bin/env python3
"""Master Detector v3 Individual & Cross-Method Combination Ablation (21 Arms, Zero Pollution Labels).

Covers ALL 9 requested principled upgrades:
  - R1-2: Causal Sequence Transition Flow p(b_i | h_{<i}, c)
  - R1-3: Native Chat Template + Top-k NLL Needle + Exact Q_last.K_i Attention + Token Entropy
  - R2-1: Logit Lens Cross-Layer KL/JS Divergence
  - R2-2: Conditional Copula Flow (Rank-Gauss Marginal Transform)
  - R2-3: Mondrian Event-Type Stratified Conformal Calibration
  - R2-4: Denoising Pullback Distance ||b - b_hat(c)||
  - R2-5: Head-Level Sparse KV Aggregation (Top-4 / Max / Std across heads)
  - R3-2: Residual-Stream Subspace Leverage Score & LOO Residual
  - R3-5: Cross-Layer Residual Flow Acceleration & Curvature

Extracts ALL feature blocks in ONE prefill pass and caches to `.npz` for instant re-runs.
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

from event_parser import ParsedTrajectory, parse_row_dual_view
from feature_extractor_v3 import ExtractedV3Batch, HistoFlowV3FeatureExtractor
from flow_detectors_v3 import (
    UnifiedFlowDetectorV3,
    fisher_fuse_pvalues,
    global_conformal_pvalues,
    mondrian_conformal_pvalues,
    score_from_pvalues,
)


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    uniq, inv, cnts = np.unique(s, return_inverse=True, return_counts=True)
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
        mask = np.array([(v == "clean") or (pt == ptype_filter) for v, pt in zip(views, pollution_types)], dtype=bool)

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
    for (sid, vw), mx in traj_max.items():
        if vw == "polluted":
            t_y.append(1); t_s.append(mx); poll_max.append(mx)
        else:
            t_y.append(0); t_s.append(mx); clean_max.append(mx)

    tpr10 = float(np.mean([1.0 if x > float(np.quantile(clean_max, 0.90)) else 0.0 for x in poll_max])) if (clean_max and poll_max) else 0.0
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


def _pack(b: ExtractedV3Batch, prefix: str) -> Dict[str, Any]:
    return {
        f"{prefix}_base_v2": b.base_v2,
        f"{prefix}_f_r1_3": b.f_r1_3,
        f"{prefix}_f_r2_1": b.f_r2_1,
        f"{prefix}_f_r2_5": b.f_r2_5,
        f"{prefix}_f_r3_2": b.f_r3_2,
        f"{prefix}_f_r3_5": b.f_r3_5,
        f"{prefix}_ctx_origin": b.ctx_origin,
        f"{prefix}_ctx_current": b.ctx_current,
        f"{prefix}_labels": b.labels,
        f"{prefix}_event_types": np.array(b.event_types, dtype=object),
        f"{prefix}_sample_ids": np.array(b.sample_ids, dtype=object),
        f"{prefix}_traj_keys": np.array(b.traj_keys, dtype=object),
        f"{prefix}_views": np.array(b.views, dtype=object),
        f"{prefix}_pollution_types": np.array(b.pollution_types, dtype=object),
    }


def _load_items(path: Path, views: Sequence[str]) -> List[Tuple[ParsedTrajectory, List[Dict[str, Any]], Optional[List[Dict[str, Any]]]]]:
    items = []
    with path.open(encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            tools = row.get("current_tools") or row.get("tools") or None
            cln, pol = parse_row_dual_view(row, idx=idx)
            if "clean" in views:
                items.append((cln, row["original_context"], tools))
            if "polluted" in views:
                items.append((pol, row["polluted_context"], tools))
    return items


def extract_or_load_v3_cache(
    train_path: Path,
    test_path: Path,
    cache_path: Optional[Path],
    *,
    backend: str,
    model_path: Optional[str],
    v3_dir: str,
    max_length: int,
    cal_frac: float = 0.25,
    seed: int = 42,
) -> Dict[str, Any]:
    if cache_path is not None and cache_path.exists():
        print(f"[INFO] Loading cached v3 features from {cache_path}")
        npz = np.load(cache_path, allow_pickle=True)
        return {k: npz[k] for k in npz.files}

    train_items = _load_items(train_path, views=("clean",))
    test_items = _load_items(test_path, views=("polluted", "clean"))
    overlap = len({t.seed_id for t, _, _ in train_items} & {t.seed_id for t, _, _ in test_items})
    print(f"[INFO] Train clean={len(train_items)}, Test={len(test_items)}, Seed overlap={overlap}")

    hf_model = hf_tok = None
    if backend == "hf_attn_dynamics":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        assert model_path is not None
        hf_tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa", local_files_only=True
        ).eval()

    # Zero-leakage seed-grouped split matching HistoFlow v2.1 (cal_frac=0.20 by unique seed_id)
    train_seeds = sorted({t.seed_id for t, _, _ in train_items})
    test_seeds = {t.seed_id for t, _, _ in test_items}
    rng = np.random.default_rng(seed)
    perm_seeds = rng.permutation(len(train_seeds))
    n_cal_seeds = max(1, int(round(len(train_seeds) * 0.20)))
    cal_seed_set = {train_seeds[i] for i in perm_seeds[:n_cal_seeds]}
    fit_seed_set = {train_seeds[i] for i in perm_seeds[n_cal_seeds:]}
    cal_items = [item for item in train_items if item[0].seed_id in cal_seed_set]
    fit_items = [item for item in train_items if item[0].seed_id in fit_seed_set]
    print(
        f"[INFO] Zero-Leakage Seed Audit: fit_seeds={len(fit_seed_set)} ({len(fit_items)} trajs), "
        f"cal_seeds={len(cal_seed_set)} ({len(cal_items)} trajs), ood_seeds={len(test_seeds)} | "
        f"overlap(fit,cal)={len(fit_seed_set & cal_seed_set)}, overlap(fit,ood)={len(fit_seed_set & test_seeds)}, "
        f"overlap(cal,ood)={len(cal_seed_set & test_seeds)}"
    )

    t0 = time.perf_counter()
    ext = HistoFlowV3FeatureExtractor(
        backend=backend, pca_dim=16, hf_model=hf_model, hf_tokenizer=hf_tok, v3_dir=v3_dir, max_length=max_length
    )
    fit_b, cal_b, tst_b = ext.fit_and_extract(fit_items, cal_items, test_items, skip_system=True)
    print(f"[INFO] Unified v3 single-pass extraction done in {time.perf_counter() - t0:.1f}s")

    data: Dict[str, Any] = {"seed_overlap": np.array(overlap, dtype=np.int32)}
    data.update(_pack(fit_b, "fit"))
    data.update(_pack(cal_b, "cal"))
    data.update(_pack(tst_b, "test"))
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, **data)
        print(f"[INFO] Saved v3 feature cache to {cache_path}")

    del hf_model, hf_tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return data


def _concat_blocks(data: Dict[str, Any], prefix: str, blocks: Sequence[str]) -> np.ndarray:
    return np.concatenate([data[f"{prefix}_{bk}"] for bk in blocks], axis=1).astype(np.float32)


def run_master_ablation(
    data: Dict[str, Any],
    *,
    epochs: int = 140,
    device: str = "cpu",
    seed: int = 42,
) -> Dict[str, Any]:
    co_fit, cc_fit = data["fit_ctx_origin"], data["fit_ctx_current"]
    co_cal, cc_cal = data["cal_ctx_origin"], data["cal_ctx_current"]
    co_tst, cc_tst = data["test_ctx_origin"], data["test_ctx_current"]
    tk_fit = [str(x) for x in data["fit_traj_keys"]]
    tk_cal = [str(x) for x in data["cal_traj_keys"]]
    tk_tst = [str(x) for x in data["test_traj_keys"]]
    et_cal = [str(x) for x in data["cal_event_types"]]
    et_tst = [str(x) for x in data["test_event_types"]]
    y_tst = data["test_labels"]
    sids_tst = [str(x) for x in data["test_sample_ids"]]
    vws_tst = [str(x) for x in data["test_views"]]
    pts_tst = [str(x) for x in data["test_pollution_types"]]
    c_dim = co_fit.shape[1]

    def _fit_and_score(
        blocks: Sequence[str],
        *,
        use_copula: bool = False,
        use_causal_seq: bool = False,
        need_pullback: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        bf = _concat_blocks(data, "fit", blocks)
        bc = _concat_blocks(data, "cal", blocks)
        bt = _concat_blocks(data, "test", blocks)
        det = UnifiedFlowDetectorV3(
            bf.shape[1], c_dim, use_copula=use_copula, use_causal_seq=use_causal_seq,
            epochs=epochs, seed=seed, device=device,
        )
        det.fit(bf, co_fit, cc_fit, tk_fit)
        sc_cal = det.score_residual(bc, co_cal, cc_cal, tk_cal)
        sc_tst = det.score_residual(bt, co_tst, cc_tst, tk_tst)
        pb_cal = pb_tst = None
        if need_pullback:
            pb_cal = det.score_pullback(bc, co_cal, cc_cal, tk_cal)
            pb_tst = det.score_pullback(bt, co_tst, cc_tst, tk_tst)
        return sc_cal, sc_tst, pb_cal, pb_tst

    arm_scores: Dict[str, np.ndarray] = {}

    # --- A. Zero-Training Pure Signals ---
    arm_scores["01_zero_R3_2_leverage"] = data["test_f_r3_2"][:, 2]  # LOO subspace residual
    arm_scores["02_zero_R3_5_accel"] = data["test_f_r3_5"][:, 4]     # Cross-layer accel jump
    arm_scores["03_zero_R2_1_logitlens"] = data["test_f_r2_1"][:, 2] # Logit lens KL jump

    # --- B. Baseline + Single Feature Block Ablations (Fixed Standard FlowCAD) ---
    t0 = time.perf_counter()
    b_cal, b_tst, b_pb_cal, b_pb_tst = _fit_and_score(["base_v2"], need_pullback=True)
    arm_scores["00_baseline_v2_1"] = b_tst
    arm_scores["11_alg_R2_3_mondrian"] = score_from_pvalues(mondrian_conformal_pvalues(b_tst, et_tst, b_cal, et_cal))
    arm_scores["12_alg_R2_4_pullback"] = b_pb_tst

    for name, bks in [
        ("04_feat_plus_R1_3_qk_ent", ["base_v2", "f_r1_3"]),
        ("05_feat_plus_R2_1_logitlens", ["base_v2", "f_r2_1"]),
        ("06_feat_plus_R2_5_head_sp", ["base_v2", "f_r2_5"]),
        ("07_feat_plus_R3_2_leverage", ["base_v2", "f_r3_2"]),
        ("08_feat_plus_R3_5_accel", ["base_v2", "f_r3_5"]),
    ]:
        _, st, _, _ = _fit_and_score(bks)
        arm_scores[name] = st

    all_blocks = ["base_v2", "f_r1_3", "f_r2_1", "f_r2_5", "f_r3_2", "f_r3_5"]
    af_cal, af_tst, af_pb_cal, af_pb_tst = _fit_and_score(all_blocks, need_pullback=True)
    arm_scores["09_feat_ALL_5_blocks"] = af_tst
    print(f"  [Phase 1/3] Feature ablations done in {time.perf_counter() - t0:.1f}s")

    # --- C. Single Algorithm Ablations on Base Features ---
    t0 = time.perf_counter()
    _, cop_b_tst, _, _ = _fit_and_score(["base_v2"], use_copula=True)
    arm_scores["10_alg_R2_2_copula"] = cop_b_tst

    _, seq_b_tst, _, _ = _fit_and_score(["base_v2"], use_causal_seq=True)
    arm_scores["13_alg_R1_2_causal_seq"] = seq_b_tst
    print(f"  [Phase 2/3] Single algorithm ablations done in {time.perf_counter() - t0:.1f}s")

    # --- D. Cross-Method Combinations (All Features x Algorithm Upgrades) ---
    t0 = time.perf_counter()
    arm_scores["15_cross_ALLf_Mondrian"] = score_from_pvalues(mondrian_conformal_pvalues(af_tst, et_tst, af_cal, et_cal))
    arm_scores["16_cross_ALLf_Pullback"] = af_pb_tst

    acop_cal, acop_tst, acop_pb_cal, acop_pb_tst = _fit_and_score(all_blocks, use_copula=True, need_pullback=True)
    arm_scores["14_cross_ALLf_Copula"] = acop_tst
    arm_scores["18_cross_ALLf_Cop_Mon_PB"] = fisher_fuse_pvalues([
        mondrian_conformal_pvalues(acop_tst, et_tst, acop_cal, et_cal),
        mondrian_conformal_pvalues(acop_pb_tst, et_tst, acop_pb_cal, et_cal),
    ])

    aseq_cal, aseq_tst, _, _ = _fit_and_score(all_blocks, use_causal_seq=True)
    arm_scores["17_cross_ALLf_CausalSeq"] = aseq_tst

    grand_cal, grand_tst, grand_pb_cal, grand_pb_tst = _fit_and_score(
        all_blocks, use_copula=True, use_causal_seq=True, need_pullback=True
    )
    arm_scores["19_cross_ALLf_Seq_Cop_Mon"] = score_from_pvalues(
        mondrian_conformal_pvalues(grand_tst, et_tst, grand_cal, et_cal)
    )
    arm_scores["20_cross_GRAND_ALL_9"] = fisher_fuse_pvalues([
        mondrian_conformal_pvalues(grand_tst, et_tst, grand_cal, et_cal),
        mondrian_conformal_pvalues(grand_pb_tst, et_tst, grand_pb_cal, et_cal),
    ])
    print(f"  [Phase 3/3] Cross-method combinations done in {time.perf_counter() - t0:.1f}s")

    # Order cleanly by numeric prefix
    ordered = sorted(arm_scores.items(), key=lambda x: x[0])
    results: Dict[str, Any] = {"overall": {}, "wrong": {}, "insufficient": {}}
    for name, sc in ordered:
        results["overall"][name] = evaluate_scores(sc, y_tst, sids_tst, vws_tst, pts_tst)
        results["wrong"][name] = evaluate_scores(sc, y_tst, sids_tst, vws_tst, pts_tst, ptype_filter="wrong")
        results["insufficient"][name] = evaluate_scores(sc, y_tst, sids_tst, vws_tst, pts_tst, ptype_filter="insufficient")
    return results


def print_master_table(results: Dict[str, Any], title: str) -> None:
    print("\n" + "=" * 124)
    print(title)
    print("=" * 124)
    base = results["overall"]["00_baseline_v2_1"]
    print(
        f"{'Arm':28s} | {'EvAUC':>6s} | {'EvPR':>6s} | {'TrAUC':>6s} | {'TPR@10':>6s} | "
        f"{'Hit@1 (d)':>14s} | {'Hit@3':>6s} | {'Wrong H@1':>9s} | {'Insuff H@1':>10s}"
    )
    print("-" * 124)
    for name, m in results["overall"].items():
        mw, mi = results["wrong"][name], results["insufficient"][name]
        dh1 = (m["hit1"] - base["hit1"]) * 100.0
        dh1_s = "---" if name == "00_baseline_v2_1" else f"{dh1:+5.2f}"
        print(
            f"{name:28s} | {m['event_auroc']*100:5.2f}% | {m['event_auprc']*100:5.2f}% | "
            f"{m['traj_auroc']*100:5.2f}% | {m['tpr_at_10fpr']*100:5.2f}% | "
            f"{m['hit1']*100:5.2f}% ({dh1_s:>6s}) | {m['hit3']*100:5.2f}% | "
            f"{mw['hit1']*100:8.2f}% | {mi['hit1']*100:9.2f}%"
        )


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Master Detector v3 (9-Module Individual & Cross-Method Ablation)")
    ap.add_argument("--train-data", type=str, required=True)
    ap.add_argument("--test-data", type=str, required=True)
    ap.add_argument("--backend", type=str, default="hf_attn_dynamics", choices=["lightweight", "hf_attn_dynamics"])
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    ap.add_argument("--feature-cache", type=str, default=None)
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--max-length", type=int, default=16384)
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    data = extract_or_load_v3_cache(
        Path(args.train_data), Path(args.test_data),
        Path(args.feature_cache) if args.feature_cache else None,
        backend=args.backend, model_path=args.model, v3_dir=args.v3_dir,
        max_length=args.max_length, seed=args.seed,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = run_master_ablation(data, epochs=args.epochs, device=device, seed=args.seed)
    print_master_table(results, f"Master Detector v3 — 9-Module Individual & Cross-Method Ablation ({args.model or args.backend})")

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[INFO] Saved master ablation JSON to {out_p}")


if __name__ == "__main__":
    main()
