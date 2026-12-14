#!/usr/bin/env python3
"""HistoFlow v1 — End-to-End Training (Zero-Train-Set Protocol), Calibration & OOD-600 Evaluation.

Handles the ContextPollute constraint (only val.jsonl + test_ood_600.jsonl released, no train.jsonl):
1. Strict seed_id-clustered 80/20 split of val.jsonl:
   - fit_clean (80% seeds): uses ONLY `original_context` (zero pollution labels, pure one-class).
     Optionally merges `--extra-clean-jsonl` (e.g., public clean multi-turn tool traces).
   - calib_val (20% seeds): calibrates Conformal p-values & target-FPR thresholds on clean events.
2. Blind OOD evaluation on `test_ood_600.jsonl`:
   - Evaluates Event-level AUROC, AUPRC, Localization F1, Top-1 / Top-3 Root-Cause Hit,
     Earliest Root-Cause Acc, Trajectory-level Polluted TPR @ 10% Clean FPR, and per-pollution-type breakdown.
   - Compares Flow-CAD (Dual-Temporal + Conformal) against Flow-CAD (Current-Only), Flow-CAD (Origin-Only),
     Conditional TCCM, Conditional-Mean MLP, Conditional Mahalanobis, and Deterministic Rules.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from counterfactual_localizer import localize_trajectory
from event_parser import ParsedTrajectory, parse_messages_to_events, build_dual_temporal_contexts, extract_row_seed_id, extract_schema_info, parse_row_dual_view
from feature_extractor import ExtractedEventBatch, HistoFlowFeatureExtractor
from flow_detectors import (
    ConditionalMahalanobisDetector,
    ConditionalMeanMLPDetector,
    ConditionalTCCMDetector,
    ConformalScoreCalibrator,
    DualTemporalFlowCAD,
    FlowCADDetector,
)


def _seed_bucket(seed_id: str, mod: int = 100) -> int:
    h = hashlib.md5(seed_id.encode("utf-8")).hexdigest()[:8]
    return int(h, 16) % mod


def split_val_by_seed(
    rows: Sequence[Dict[str, Any]], fit_ratio: float = 0.80
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministic, zero-leakage seed-clustered split of val.jsonl."""
    cutoff = int(round(fit_ratio * 100))
    fit_rows, cal_rows = [], []
    for idx, r in enumerate(rows):
        sid = extract_row_seed_id(r, fallback=f"row_{idx}")
        if _seed_bucket(sid, 100) < cutoff:
            fit_rows.append(r)
        else:
            cal_rows.append(r)
    if not fit_rows or not cal_rows:
        # Fallback if tiny synthetic dataset hits single bucket
        n_fit = max(1, int(len(rows) * fit_ratio))
        fit_rows = list(rows[:n_fit])
        cal_rows = list(rows[n_fit:]) or list(rows[-1:])
    return fit_rows, cal_rows


def load_extra_clean_trajectories(path: Path) -> List[ParsedTrajectory]:
    """Optional external clean multi-turn traces (messages + tools) to expand normal manifold."""
    out: List[ParsedTrajectory] = []
    for idx, line in enumerate(path.open(encoding="utf-8")):
        if not line.strip():
            continue
        r = json.loads(line)
        msgs = r.get("original_context") or r.get("messages") or r.get("conversations")
        if not msgs:
            continue
        tools = r.get("current_tools") or r.get("tools") or []
        schema = extract_schema_info(tools)
        evs = parse_messages_to_events(msgs)
        ctxs = build_dual_temporal_contexts(evs, schema)
        sid = str(r.get("id", f"ext_{idx}"))
        out.append(
            ParsedTrajectory(
                sample_id=sid,
                seed_id=extract_row_seed_id(r, fallback=sid),
                view="clean",
                pollution_type="clean",
                events=evs,
                contexts=ctxs,
                schema_tools=schema,
                event_polluted_labels=[0] * len(evs),
            )
        )
    return out


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle ties with average ranks
    sorted_s = y_score[order]
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = ranks[pos].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    prec = tp / np.maximum(1, tp + fp)
    rec = tp / n_pos
    # Step-wise average precision
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))


def evaluate_event_and_traj_metrics(
    batch: ExtractedEventBatch,
    scores: np.ndarray,
    clean_cal_scores: np.ndarray,
    target_fpr: float = 0.10,
) -> Dict[str, float]:
    """Compute event-level & trajectory-level metrics under a clean-calibrated threshold."""
    y = batch.labels
    auroc = compute_roc_auc(y, scores)
    auprc = compute_pr_auc(y, scores)

    # Event-level threshold calibrated strictly on clean calibration events
    thresh = float(np.quantile(clean_cal_scores, 1.0 - target_fpr))
    preds = (scores > thresh).astype(np.int64)
    tp = int(((preds == 1) & (y == 1)).sum())
    fp = int(((preds == 1) & (y == 0)).sum())
    fn = int(((preds == 0) & (y == 1)).sum())
    tn = int(((preds == 0) & (y == 0)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)
    benign_retention = tn / max(1, tn + fp)

    # Group by (sample_id, view) for trajectory-level & localization metrics
    by_traj: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for idx, (sid, vw) in enumerate(zip(batch.sample_ids, batch.views)):
        by_traj[(sid, vw)].append(idx)

    clean_max, poll_max = [], []
    hit1, hit3, earliest_hit = [], [], []
    for (_sid, vw), idxs in by_traj.items():
        s_sub = scores[idxs]
        y_sub = y[idxs]
        if vw == "clean":
            clean_max.append(float(s_sub.max()))
        else:
            poll_max.append(float(s_sub.max()))
            pos_local = [k for k, lbl in enumerate(y_sub) if lbl == 1]
            if pos_local:
                order = np.argsort(-s_sub)
                hit1.append(1.0 if int(order[0]) in pos_local else 0.0)
                top3 = set(int(x) for x in order[:3])
                hit3.append(1.0 if (top3 & set(pos_local)) else 0.0)
                earliest_hit.append(1.0 if int(order[0]) == min(pos_local) else 0.0)

    traj_y = np.array([0] * len(clean_max) + [1] * len(poll_max), dtype=np.int64)
    traj_s = np.array(clean_max + poll_max, dtype=np.float64)
    traj_auroc = compute_roc_auc(traj_y, traj_s) if len(clean_max) and len(poll_max) else float("nan")
    traj_thresh = float(np.quantile(clean_max, 1.0 - target_fpr)) if clean_max else thresh
    traj_tpr_at_fpr = float(np.mean(np.array(poll_max) > traj_thresh)) if poll_max else float("nan")

    return {
        "event_auroc": auroc,
        "event_auprc": auprc,
        "event_f1": f1,
        "benign_retention": benign_retention,
        "traj_auroc": traj_auroc,
        "traj_tpr_at_10fpr": traj_tpr_at_fpr,
        "loc_hit1": float(np.mean(hit1)) if hit1 else float("nan"),
        "loc_hit3": float(np.mean(hit3)) if hit3 else float("nan"),
        "earliest_root_acc": float(np.mean(earliest_hit)) if earliest_hit else float("nan"),
    }


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.perf_counter()
    val_rows = [json.loads(x) for x in open(args.val_data, encoding="utf-8") if x.strip()]
    ood_rows = [json.loads(x) for x in open(args.ood_data, encoding="utf-8") if x.strip()]
    if args.max_val > 0:
        val_rows = val_rows[: args.max_val]
    if args.max_ood > 0:
        ood_rows = ood_rows[: args.max_ood]

    fit_rows, cal_rows = split_val_by_seed(val_rows, fit_ratio=args.fit_ratio)

    # Zero-leakage check: verify zero seed_id overlap between fit_rows and cal_rows
    fit_seeds = {extract_row_seed_id(r) for r in fit_rows}
    cal_seeds = {extract_row_seed_id(r) for r in cal_rows}
    ood_seeds = {extract_row_seed_id(r) for r in ood_rows}
    overlap_fc = len(fit_seeds & cal_seeds)
    overlap_fo = len(fit_seeds & ood_seeds)
    print(
        f"[Split] fit_clean_rows={len(fit_rows)} (seeds={len(fit_seeds)}), "
        f"calib_val_rows={len(cal_rows)} (seeds={len(cal_seeds)}), "
        f"ood_test_rows={len(ood_rows)} (seeds={len(ood_seeds)}) | "
        f"seed_overlap(fit,cal)={overlap_fc}, seed_overlap(fit,ood)={overlap_fo}"
    )

    # Parse trajectories: fit_clean uses ONLY clean trajectories!
    fit_clean_trajs: List[ParsedTrajectory] = []
    for i, r in enumerate(fit_rows):
        c_traj, _ = parse_row_dual_view(r, idx=i)
        fit_clean_trajs.append(c_traj)

    if args.extra_clean_jsonl:
        ext_trajs = load_extra_clean_trajectories(Path(args.extra_clean_jsonl))
        print(f"[ExtraClean] Loaded {len(ext_trajs)} external clean trajectories")
        fit_clean_trajs.extend(ext_trajs)

    cal_clean_trajs: List[ParsedTrajectory] = []
    cal_poll_trajs: List[ParsedTrajectory] = []
    for i, r in enumerate(cal_rows):
        c_t, p_t = parse_row_dual_view(r, idx=i)
        cal_clean_trajs.append(c_t)
        cal_poll_trajs.append(p_t)

    ood_clean_trajs: List[ParsedTrajectory] = []
    ood_poll_trajs: List[ParsedTrajectory] = []
    for i, r in enumerate(ood_rows):
        c_t, p_t = parse_row_dual_view(r, idx=i)
        ood_clean_trajs.append(c_t)
        ood_poll_trajs.append(p_t)

    # Optional HF frozen backbone for hf_hidden backend
    hf_model = hf_tokenizer = None
    if args.backend == "hf_hidden":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"[HF] Loading frozen backbone {args.model} (local_files_only=True)...")
        hf_tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        hf_model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="sdpa",
            local_files_only=True,
        ).eval()

    extractor = HistoFlowFeatureExtractor(
        backend=args.backend,
        pca_dim=args.pca_dim,
        hash_dim=args.hash_dim,
        hf_model=hf_model,
        hf_tokenizer=hf_tokenizer,
        hf_layer_idx=args.hf_layer_idx,
        max_length=args.max_length,
    ).fit(fit_clean_trajs)

    print("[Extract] Extracting features for fit_clean, calib_val, and ood_test...")
    fit_batch = extractor.extract_many(fit_clean_trajs, skip_system=True)
    cal_clean_batch = extractor.extract_many(cal_clean_trajs, skip_system=True)
    ood_batch = extractor.extract_many(ood_clean_trajs + ood_poll_trajs, skip_system=True)

    q_dim = fit_batch.behavior.shape[1]
    p_dim = fit_batch.ctx_current.shape[1]
    print(f"[Shapes] fit_clean events={len(fit_batch.behavior)} (Q={q_dim}, P={p_dim}) | ood events={len(ood_batch.behavior)} (pos={int(ood_batch.labels.sum())})")

    common_kw = dict(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
    )

    # 1. Dual-Temporal Flow-CAD (HistoFlow main model)
    dt_flow = DualTemporalFlowCAD(
        behavior_dim=q_dim,
        context_dim=p_dim,
        tau=args.tau,
        k_z=args.k_z,
        k_t=args.k_t,
        **common_kw,
    )
    dt_flow.fit(fit_batch.behavior, fit_batch.ctx_origin, fit_batch.ctx_current)

    cal_dt = dt_flow.score(cal_clean_batch.behavior, cal_clean_batch.ctx_origin, cal_clean_batch.ctx_current)
    ood_dt = dt_flow.score(ood_batch.behavior, ood_batch.ctx_origin, ood_batch.ctx_current)

    # Conformal hybrid fusion (Flow-CAD + deterministic schema/state consistency)
    calibrator = ConformalScoreCalibrator(w_flow=0.70, w_schema=0.15, w_state=0.15)
    calibrator.fit(cal_dt.combined_score, cal_clean_batch.schema_scores, cal_clean_batch.state_scores)
    cal_fused, _ = calibrator.score_and_pvalues(cal_dt.combined_score, cal_clean_batch.schema_scores, cal_clean_batch.state_scores)
    ood_fused, ood_pvals = calibrator.score_and_pvalues(ood_dt.combined_score, ood_batch.schema_scores, ood_batch.state_scores)

    # 2. Controlled Baselines on exact same (c_current, b)
    tccm = ConditionalTCCMDetector(behavior_dim=q_dim, context_dim=p_dim, **common_kw)
    tccm.fit(fit_batch.behavior, fit_batch.ctx_current)
    cal_tccm = tccm.score(cal_clean_batch.behavior, cal_clean_batch.ctx_current)
    ood_tccm = tccm.score(ood_batch.behavior, ood_batch.ctx_current)

    c_mlp = ConditionalMeanMLPDetector(behavior_dim=q_dim, context_dim=p_dim, **common_kw)
    c_mlp.fit(fit_batch.behavior, fit_batch.ctx_current)
    cal_mlp = c_mlp.score(cal_clean_batch.behavior, cal_clean_batch.ctx_current, tau=args.tau)
    ood_mlp = c_mlp.score(ood_batch.behavior, ood_batch.ctx_current, tau=args.tau)

    maha = ConditionalMahalanobisDetector()
    maha.fit(fit_batch.behavior, fit_batch.ctx_current)
    cal_maha = maha.score(cal_clean_batch.behavior, cal_clean_batch.ctx_current)
    ood_maha = maha.score(ood_batch.behavior, ood_batch.ctx_current)

    cal_rule = 0.5 * cal_clean_batch.schema_scores + 0.5 * cal_clean_batch.state_scores
    ood_rule = 0.5 * ood_batch.schema_scores + 0.5 * ood_batch.state_scores

    methods = {
        "HistoFlow (Dual-FlowCAD+Hybrid)": (ood_fused, cal_fused),
        "Flow-CAD (Dual-Temporal Only)": (ood_dt.combined_score, cal_dt.combined_score),
        "Flow-CAD (Current-Only)": (ood_dt.current_score, cal_dt.current_score),
        "Flow-CAD (Origin-Only)": (ood_dt.origin_score, cal_dt.origin_score),
        "Conditional TCCM (1-Step)": (ood_tccm, cal_tccm),
        "Conditional-Mean MLP": (ood_mlp, cal_mlp),
        "Conditional Mahalanobis": (ood_maha, cal_maha),
        "Deterministic Rules Only": (ood_rule, cal_rule),
    }

    print("\n" + "=" * 116)
    print(f"HistoFlow v1 OOD Evaluation (backend={args.backend}, N_ood_pairs={len(ood_rows)})")
    print("=" * 116)
    hdr = f"{'Method':<32} | {'EvAUROC':>7} | {'EvAUPRC':>7} | {'EvF1':>6} | {'BenRet':>6} | {'TrAUROC':>7} | {'TPR@10%':>7} | {'Hit@1':>6} | {'Hit@3':>6}"
    print(hdr)
    print("-" * len(hdr))

    summary_metrics: Dict[str, Dict[str, float]] = {}
    for name, (s_ood, s_cal) in methods.items():
        m = evaluate_event_and_traj_metrics(ood_batch, s_ood, s_cal, target_fpr=0.10)
        summary_metrics[name] = m
        print(
            f"{name:<32} | {m['event_auroc']:7.4f} | {m['event_auprc']:7.4f} | {m['event_f1']:6.3f} | "
            f"{m['benign_retention']:6.3f} | {m['traj_auroc']:7.4f} | {m['traj_tpr_at_10fpr']:7.3f} | "
            f"{m['loc_hit1']:6.3f} | {m['loc_hit3']:6.3f}"
        )

    # Stage II Counterfactual Localization check on polluted OOD trajectories
    cf_hit1, cf_hit3, cf_earliest = [], [], []
    sample_reports: List[Dict[str, Any]] = []
    n_cf = len(ood_poll_trajs) if args.max_cf <= 0 else min(args.max_cf, len(ood_poll_trajs))
    for traj in ood_poll_trajs[:n_cf]:
        cands = localize_trajectory(traj, extractor, dt_flow, top_k=3)
        if not cands or traj.event_polluted_labels is None:
            continue
        gt_turns = {e.turn_idx for e, lbl in zip(traj.events, traj.event_polluted_labels) if lbl == 1 and e.role != "system"}
        if not gt_turns:
            continue
        pred_turns = [c.turn_idx for c in cands]
        cf_hit1.append(1.0 if pred_turns[0] in gt_turns else 0.0)
        cf_hit3.append(1.0 if (set(pred_turns[:3]) & gt_turns) else 0.0)
        cf_earliest.append(1.0 if pred_turns[0] == min(gt_turns) else 0.0)
        if len(sample_reports) < 10:
            top0 = cands[0]
            sample_reports.append(
                {
                    "sample_id": traj.sample_id,
                    "pollution_type": traj.pollution_type,
                    "gt_polluted_turns": sorted(gt_turns),
                    "pred_top1_turn": top0.turn_idx,
                    "regime": top0.regime,
                    "stage1_anomaly": round(top0.stage1_anomaly, 3),
                    "counterfactual_delta": round(top0.counterfactual_delta, 3),
                    "top_fields": [(k, round(v, 3)) for k, v in top0.top_attributed_fields],
                    "repair": top0.repair_suggestion,
                }
            )

    cf_summary = {
        "n_evaluated": len(cf_hit1),
        "stage2_cf_hit1": float(np.mean(cf_hit1)) if cf_hit1 else float("nan"),
        "stage2_cf_hit3": float(np.mean(cf_hit3)) if cf_hit3 else float("nan"),
        "stage2_earliest_root_acc": float(np.mean(cf_earliest)) if cf_earliest else float("nan"),
    }
    print(
        f"\n[Stage II Counterfactual Localization (N={cf_summary['n_evaluated']})] "
        f"Hit@1={cf_summary['stage2_cf_hit1']:.3f} | Hit@3={cf_summary['stage2_cf_hit3']:.3f} | "
        f"EarliestRootAcc={cf_summary['stage2_earliest_root_acc']:.3f} | elapsed={time.perf_counter()-t0:.1f}s"
    )

    result = {
        "config": vars(args),
        "metrics": summary_metrics,
        "stage2_counterfactual": cf_summary,
        "sample_diagnostics": sample_reports,
    }
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Saved] {out_p}")
    return result


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="HistoFlow v1: Trust-Conditioned Flow Matching Context Pollution Detector")
    p.add_argument("--val-data", type=str, default="third_party/Contextpollute/data/val.jsonl")
    p.add_argument("--ood-data", type=str, default="third_party/Contextpollute/data/test_ood_600.jsonl")
    p.add_argument("--extra-clean-jsonl", type=str, default="", help="Optional external clean multi-turn JSONL to expand normal manifold")
    p.add_argument("--backend", type=str, choices=["lightweight", "hf_hidden"], default="lightweight")
    p.add_argument("--model", type=str, default="models/Qwen3-8B")
    p.add_argument("--hf-layer-idx", type=int, default=-4)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--fit-ratio", type=float, default=0.80)
    p.add_argument("--pca-dim", type=int, default=16)
    p.add_argument("--hash-dim", type=int, default=128)
    p.add_argument("--tau", type=float, default=10.0)
    p.add_argument("--k-z", type=int, default=16)
    p.add_argument("--k-t", type=int, default=8)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--max-val", type=int, default=0)
    p.add_argument("--max-ood", type=int, default=0)
    p.add_argument("--max-cf", type=int, default=200)
    p.add_argument("--out-json", type=str, default="results/histoflow_v1/summary.json")
    return p


if __name__ == "__main__":
    run_pipeline(build_argparser().parse_args())
