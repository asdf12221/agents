#!/usr/bin/env python3
"""HistoFlow v2 — Zero-Leakage Training, Multi-Layer Dynamics Eval & Checkpoint Export.

Strict zero-leakage protocol:
1. Extracts canonical `seed_id` (top-level or nested `provenance.seed_id`).
2. Splits `--val-data` 80/20 by `seed_id` into `fit_clean` and `cal_clean`.
3. Trains ALL detectors exclusively on clean `original_context` from `fit_clean`.
4. Fits PrecisionGatedCalibrator exclusively on clean `original_context` from `cal_clean`.
5. Evaluates blind on `--ood-data` (paired `original_context` + `polluted_context`) with
   overall metrics, per-`pollution_type` breakdown, and Stage II Zero-OOD LOO localization.
6. Exports a self-contained checkpoint (`--save-ckpt`) for closed-loop HistoFlow-PVM.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from counterfactual_localizer_v2 import localize_trajectory_v2
from event_parser import ParsedTrajectory, extract_row_seed_id, parse_row_dual_view
from feature_extractor_v2 import ExtractedEventBatch, HistoFlowV2FeatureExtractor
from flow_detectors_v2 import (
    ConditionalMahalanobisDetector,
    ConditionalMeanMLPDetector,
    ConditionalTCCMDetector,
    DualTemporalFlowCAD,
    PrecisionGatedCalibrator,
)


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = y_true.astype(np.int64)
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    if pos == 0 or neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    y_sorted = y[order]
    s_sorted = y_score[order]
    ranks = np.arange(1, len(y) + 1, dtype=np.float64)
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    sum_pos_ranks = float(ranks[y_sorted == 1].sum())
    return float((sum_pos_ranks - pos * (pos + 1) / 2.0) / (pos * neg))


def _auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = y_true.astype(np.int64)
    pos = int((y == 1).sum())
    if pos == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / pos
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float = 0.10) -> float:
    neg = y_score[y_true == 0]
    pos = y_score[y_true == 1]
    if len(neg) == 0 or len(pos) == 0:
        return 0.0
    thr = float(np.quantile(neg, 1.0 - target_fpr))
    return float(np.mean(pos > thr))


def _benign_retention_at_recall(y_true: np.ndarray, y_score: np.ndarray, target_recall: float = 0.90) -> float:
    neg = y_score[y_true == 0]
    pos = y_score[y_true == 1]
    if len(neg) == 0 or len(pos) == 0:
        return 1.0
    thr = float(np.quantile(pos, 1.0 - target_recall))
    return float(np.mean(neg <= thr))


def compute_metrics(batch: ExtractedEventBatch, scores: np.ndarray) -> Dict[str, float]:
    y = batch.labels
    ev_auroc = _auroc(y, scores)
    ev_auprc = _auprc(y, scores)
    ben_ret90 = _benign_retention_at_recall(y, scores, 0.90)

    # Trajectory-level max-pool aggregation
    traj_scores: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    traj_labels: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for sid, vw, sc, lb in zip(batch.sample_ids, batch.views, scores, y):
        traj_scores[(sid, vw)].append(float(sc))
        traj_labels[(sid, vw)].append(int(lb))

    tr_y, tr_s = [], []
    hit1_list, hit3_list = [], []
    for key, sc_list in traj_scores.items():
        lb_list = traj_labels[key]
        is_poll = 1 if key[1] == "polluted" else 0
        tr_y.append(is_poll)
        tr_s.append(max(sc_list))
        if is_poll == 1 and any(lb == 1 for lb in lb_list):
            order = np.argsort(-np.array(sc_list))
            hit1_list.append(1.0 if lb_list[int(order[0])] == 1 else 0.0)
            top3 = [lb_list[int(k)] for k in order[: min(3, len(order))]]
            hit3_list.append(1.0 if any(v == 1 for v in top3) else 0.0)

    tr_y_arr = np.array(tr_y, dtype=np.int64)
    tr_s_arr = np.array(tr_s, dtype=np.float32)
    return {
        "event_auroc": ev_auroc,
        "event_auprc": ev_auprc,
        "benign_ret_at_90rec": ben_ret90,
        "traj_auroc": _auroc(tr_y_arr, tr_s_arr),
        "tpr_at_10fpr": _tpr_at_fpr(tr_y_arr, tr_s_arr, 0.10),
        "hit1": float(np.mean(hit1_list)) if hit1_list else 0.0,
        "hit3": float(np.mean(hit3_list)) if hit3_list else 0.0,
    }


def compute_per_pollution_type_metrics(
    batch: ExtractedEventBatch, scores: np.ndarray
) -> Dict[str, Dict[str, float]]:
    clean_mask = np.array([v == "clean" for v in batch.views], dtype=bool)
    ptypes = sorted({pt for pt, vw in zip(batch.pollution_types, batch.views) if vw == "polluted"})
    out: Dict[str, Dict[str, float]] = {}
    for pt in ptypes:
        poll_mask = np.array([(v == "polluted" and p == pt) for v, p in zip(batch.views, batch.pollution_types)], dtype=bool)
        mask = clean_mask | poll_mask
        sub = ExtractedEventBatch(
            behavior=batch.behavior[mask],
            ctx_origin=batch.ctx_origin[mask],
            ctx_current=batch.ctx_current[mask],
            schema_scores=batch.schema_scores[mask],
            state_scores=batch.state_scores[mask],
            labels=batch.labels[mask],
            sample_ids=[x for x, m in zip(batch.sample_ids, mask) if m],
            turn_indices=[x for x, m in zip(batch.turn_indices, mask) if m],
            views=[x for x, m in zip(batch.views, mask) if m],
            pollution_types=[x for x, m in zip(batch.pollution_types, mask) if m],
            behavior_field_names=batch.behavior_field_names,
        )
        m = compute_metrics(sub, scores[mask])
        m["n_poll_events"] = int(poll_mask.sum())
        m["n_pos_events"] = int(batch.labels[poll_mask].sum())
        out[pt] = m
    return out


def split_val_by_seed(
    rows: Sequence[Dict[str, Any]], cal_ratio: float = 0.20, seed: int = 42
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], set, set]:
    by_seed: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for i, r in enumerate(rows):
        sid = extract_row_seed_id(r, fallback=f"val_{i}")
        by_seed[sid].append(r)
    all_seeds = sorted(by_seed.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(all_seeds))
    n_cal = max(1, int(round(len(all_seeds) * cal_ratio)))
    cal_seeds = {all_seeds[int(i)] for i in perm[:n_cal]}
    fit_seeds = {all_seeds[int(i)] for i in perm[n_cal:]}
    fit_rows = [r for s in sorted(fit_seeds) for r in by_seed[s]]
    cal_rows = [r for s in sorted(cal_seeds) for r in by_seed[s]]
    return fit_rows, cal_rows, fit_seeds, cal_seeds


def load_jsonl(path: Path, max_rows: int = 0) -> List[Dict[str, Any]]:
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    return rows[:max_rows] if max_rows > 0 else rows


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="HistoFlow v2 — Zero-Leakage Training & Blind OOD Eval")
    ap.add_argument("--val-data", type=str, required=True, help="Path to val.jsonl (clean trajectories only for fit/cal)")
    ap.add_argument("--ood-data", type=str, required=True, help="Path to blind test_ood_600.jsonl")
    ap.add_argument("--backend", type=str, default="lightweight", choices=["lightweight", "hf_attn_dynamics"])
    ap.add_argument("--model", type=str, default="", help="HF model name or local path (for hf_attn_dynamics)")
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--pca-dim", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--k-z", type=int, default=16)
    ap.add_argument("--k-t", type=int, default=8)
    ap.add_argument("--w-origin", type=float, default=0.20)
    ap.add_argument("--w-current", type=float, default=0.80)
    ap.add_argument("--schema-boost", type=float, default=0.0)
    ap.add_argument("--state-boost", type=float, default=0.0)
    ap.add_argument("--max-val-rows", type=int, default=0)
    ap.add_argument("--max-ood-rows", type=int, default=0)
    ap.add_argument("--cf-max-samples", type=int, default=100, help="Number of OOD polluted trajectories for Stage II LOO eval")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save-ckpt", type=str, default="", help="Optional path to save trained HistoFlow v2 checkpoint (.pt)")
    ap.add_argument("--out-json", type=str, default="", help="Optional path to save full JSON metrics")
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    val_rows = load_jsonl(Path(args.val_data), args.max_val_rows)
    ood_rows = load_jsonl(Path(args.ood_data), args.max_ood_rows)

    fit_rows, cal_rows, fit_seeds, cal_seeds = split_val_by_seed(val_rows, cal_ratio=0.20, seed=args.seed)
    ood_seeds = {extract_row_seed_id(r, fallback=f"ood_{i}") for i, r in enumerate(ood_rows)}
    ov_fit_cal = len(fit_seeds & cal_seeds)
    ov_fit_ood = len(fit_seeds & ood_seeds)
    ov_cal_ood = len(cal_seeds & ood_seeds)

    print("=" * 100)
    print(f"HistoFlow v2 | backend={args.backend} | device={args.device} | epochs={args.epochs}")
    print(
        f"Zero-Leakage Seed Audit: fit_seeds={len(fit_seeds)}, cal_seeds={len(cal_seeds)}, "
        f"ood_seeds={len(ood_seeds)} | overlap(fit,cal)={ov_fit_cal}, "
        f"overlap(fit,ood)={ov_fit_ood}, overlap(cal,ood)={ov_cal_ood}"
    )
    if ov_fit_cal > 0 or ov_fit_ood > 0 or ov_cal_ood > 0:
        print("[WARNING] Non-zero seed overlap detected; filtering overlapping OOD seeds would be required.")
    print("=" * 100)

    hf_model, hf_tok = None, None
    if args.backend == "hf_attn_dynamics":
        if not args.model:
            raise ValueError("--model is required when --backend hf_attn_dynamics")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"Loading HF model for internal dynamics extraction: {args.model}")
        hf_tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        hf_model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map={"": 0} if torch.cuda.is_available() else None,
            attn_implementation="sdpa",
            local_files_only=True,
        ).eval()

    fit_clean_trajs = [parse_row_dual_view(r, i)[0] for i, r in enumerate(fit_rows)]
    cal_clean_trajs = [parse_row_dual_view(r, i)[0] for i, r in enumerate(cal_rows)]
    ood_pairs = [parse_row_dual_view(r, i) for i, r in enumerate(ood_rows)]
    ood_all_trajs: List[ParsedTrajectory] = []
    ood_poll_trajs: List[ParsedTrajectory] = []
    for ct, pt in ood_pairs:
        ood_all_trajs.extend([ct, pt])
        ood_poll_trajs.append(pt)

    extractor = HistoFlowV2FeatureExtractor(
        backend=args.backend,
        pca_dim=args.pca_dim,
        hf_model=hf_model,
        hf_tokenizer=hf_tok,
        max_length=args.max_length,
    )
    print(f"Extracting features for fit_clean ({len(fit_clean_trajs)} trajs)...")
    extractor.fit(fit_clean_trajs)
    fit_batch = extractor.extract_many(fit_clean_trajs, skip_system=True)
    print(f"Extracting features for cal_clean ({len(cal_clean_trajs)} trajs)...")
    cal_batch = extractor.extract_many(cal_clean_trajs, skip_system=True)
    print(f"Extracting features for blind OOD ({len(ood_pairs)} pairs / {len(ood_all_trajs)} trajs)...")
    ood_batch = extractor.extract_many(ood_all_trajs, skip_system=True)

    b_dim = fit_batch.behavior.shape[1]
    c_dim = fit_batch.ctx_current.shape[1]
    print(
        f"Feature dims: behavior={b_dim} (14 struct + 12 dynamics + {args.pca_dim} PCA), context={c_dim} | "
        f"fit_events={len(fit_batch.behavior)}, cal_events={len(cal_batch.behavior)}, "
        f"ood_events={len(ood_batch.behavior)} (pos={int(ood_batch.labels.sum())})"
    )

    # 1. Train Dual-Temporal Flow-CAD (Main HistoFlow v2 model)
    dual_flow = DualTemporalFlowCAD(
        behavior_dim=b_dim,
        context_dim=c_dim,
        k_z=args.k_z,
        k_t=args.k_t,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
    )
    dual_flow.fit(fit_batch.behavior, fit_batch.ctx_origin, fit_batch.ctx_current)

    cal_dt = dual_flow.score(
        cal_batch.behavior, cal_batch.ctx_origin, cal_batch.ctx_current,
        w_origin=args.w_origin, w_current=args.w_current,
    )
    calibrator = PrecisionGatedCalibrator(schema_boost=args.schema_boost, state_boost=args.state_boost)
    calibrator.fit(cal_dt.combined_score, cal_batch.schema_scores, cal_batch.state_scores)

    ood_dt = dual_flow.score(
        ood_batch.behavior, ood_batch.ctx_origin, ood_batch.ctx_current,
        w_origin=args.w_origin, w_current=args.w_current,
    )
    ood_fused, ood_pvals = calibrator.score_and_pvalues(
        ood_dt.combined_score, ood_batch.schema_scores, ood_batch.state_scores
    )

    # 2. Train Baselines on identical fit_clean
    tccm = ConditionalTCCMDetector(
        b_dim, c_dim, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed, device=args.device
    )
    tccm.fit(fit_batch.behavior, fit_batch.ctx_current)
    ood_tccm = tccm.score(ood_batch.behavior, ood_batch.ctx_current)

    mean_mlp = ConditionalMeanMLPDetector(
        b_dim, c_dim, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed, device=args.device
    )
    mean_mlp.fit(fit_batch.behavior, fit_batch.ctx_current)
    ood_mlp = mean_mlp.score(ood_batch.behavior, ood_batch.ctx_current)

    mahal = ConditionalMahalanobisDetector()
    mahal.fit(fit_batch.behavior, fit_batch.ctx_current)
    ood_mahal = mahal.score(ood_batch.behavior, ood_batch.ctx_current)

    ood_rules = (0.6 * ood_batch.schema_scores + 0.4 * ood_batch.state_scores).astype(np.float32)

    methods = [
        ("HistoFlow v2.1 (PureFlowCal)", ood_fused),
        ("Flow-CAD (Dual-Temporal)", ood_dt.combined_score),
        ("Flow-CAD (Current-Only)", ood_dt.current_score),
        ("Flow-CAD (Origin-Only)", ood_dt.origin_score),
        ("TCCM (One-Step Contraction)", ood_tccm),
        ("Conditional-Mean MLP", ood_mlp),
        ("Conditional Mahalanobis", ood_mahal),
        ("Deterministic Rules Only", ood_rules),
    ]

    print("\n[Blind OOD Evaluation — Overall Results]")
    hdr = f"{'Method':<30} | {'EvAUROC':>7} | {'EvAUPRC':>7} | {'BenRet90':>8} | {'TrAUROC':>7} | {'TPR@10%':>7} | {'Hit@1':>6} | {'Hit@3':>6}"
    print(hdr)
    print("-" * len(hdr))
    results_dict: Dict[str, Any] = {"overall": {}, "per_pollution_type": {}, "stage2_loo": {}}
    for name, sc in methods:
        m = compute_metrics(ood_batch, sc)
        results_dict["overall"][name] = m
        print(
            f"{name:<30} | {m['event_auroc']:7.4f} | {m['event_auprc']:7.4f} | "
            f"{m['benign_ret_at_90rec']:8.3f} | {m['traj_auroc']:7.4f} | "
            f"{m['tpr_at_10fpr']:7.3f} | {100*m['hit1']:5.1f}% | {100*m['hit3']:5.1f}%"
        )

    # 3. Per-pollution-type diagnostic breakdown
    per_pt = compute_per_pollution_type_metrics(ood_batch, ood_fused)
    results_dict["per_pollution_type"] = per_pt
    if per_pt:
        print("\n[HistoFlow v2 — Per-Pollution-Type Breakdown]")
        phdr = f"{'Pollution Type':<30} | {'PosEv':>5} | {'EvAUROC':>7} | {'EvAUPRC':>7} | {'TrAUROC':>7} | {'TPR@10%':>7} | {'Hit@1':>6} | {'Hit@3':>6}"
        print(phdr)
        print("-" * len(phdr))
        for pt, m in per_pt.items():
            print(
                f"{pt:<30} | {m['n_pos_events']:5d} | {m['event_auroc']:7.4f} | {m['event_auprc']:7.4f} | "
                f"{m['traj_auroc']:7.4f} | {m['tpr_at_10fpr']:7.3f} | {100*m['hit1']:5.1f}% | {100*m['hit3']:5.1f}%"
            )

    # 4. Stage II Zero-OOD LOO Counterfactual Localization Eval
    if args.cf_max_samples > 0 and ood_poll_trajs:
        cf_sub = ood_poll_trajs[: args.cf_max_samples]
        s1_hit1, s2_hit1, s2_hit3 = [], [], []
        for pt in cf_sub:
            if not pt.event_polluted_labels or not any(v == 1 for v in pt.event_polluted_labels):
                continue
            cands = localize_trajectory_v2(pt, extractor, dual_flow, top_k=3)
            if not cands:
                continue
            # Stage I top-1 among candidates
            s1_top = max(cands, key=lambda c: c.stage1_anomaly)
            s2_top = cands[0]
            s1_hit1.append(1.0 if pt.event_polluted_labels[s1_top.turn_idx] == 1 else 0.0)
            s2_hit1.append(1.0 if pt.event_polluted_labels[s2_top.turn_idx] == 1 else 0.0)
            s2_hit3.append(1.0 if any(pt.event_polluted_labels[c.turn_idx] == 1 for c in cands[:3]) else 0.0)

        st2 = {
            "n_eval": len(s2_hit1),
            "stage1_hit1": float(np.mean(s1_hit1)) if s1_hit1 else 0.0,
            "stage2_loo_hit1": float(np.mean(s2_hit1)) if s2_hit1 else 0.0,
            "stage2_loo_hit3": float(np.mean(s2_hit3)) if s2_hit3 else 0.0,
        }
        results_dict["stage2_loo"] = st2
        print(
            f"\n[Stage II Zero-OOD LOO Counterfactual (N={st2['n_eval']})] "
            f"Stage-I Hit@1={100*st2['stage1_hit1']:.1f}% -> "
            f"Stage-II LOO Hit@1={100*st2['stage2_loo_hit1']:.1f}% | "
            f"Hit@3={100*st2['stage2_loo_hit3']:.1f}%"
        )

    # 5. Save checkpoint for closed-loop HistoFlow-PVM
    if args.save_ckpt:
        ckpt_path = Path(args.save_ckpt)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "histoflow_v2",
            "backend": args.backend,
            "model_name": args.model,
            "pca_dim": args.pca_dim,
            "w_origin": args.w_origin,
            "w_current": args.w_current,
            "extractor": extractor.state_dict(),
            "dual_flow": dual_flow.state_dict(),
            "calibrator": calibrator.state_dict(),
        }
        torch.save(payload, ckpt_path)
        print(f"\nSaved HistoFlow v2 checkpoint -> {ckpt_path}")

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        results_dict["meta"] = {
            "backend": args.backend,
            "model": args.model,
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
            "seed_overlap_fit_ood": ov_fit_ood,
        }
        out_p.write_text(json.dumps(results_dict, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved metrics JSON -> {out_p}")


if __name__ == "__main__":
    main()
