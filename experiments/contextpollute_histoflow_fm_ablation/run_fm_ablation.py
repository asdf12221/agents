#!/usr/bin/env python3
"""Controlled Factorial Ablation for Flow Matching Math Upgrades (Zero Dataset Tricks).

Evaluates on OOD-600 (zero polluted training samples, zero seed overlap):
  0. baseline_u01             : Original HistoFlow v2.1 (ReLU, joint 42d, t ~ U[0, 1])
  1. A_near_t50_95            : Upgrade A only — Near-data sampling t ~ U[0.50, 0.95]
  2. A_near_t70_95            : Upgrade A only — Tighter near-data t ~ U[0.70, 0.95]
  3. B1_factorized_u01        : Upgrade B1 only — Dynamics/Struct (26d) + PCA (16d) factorized + Fisher fusion
  4. B2_exact_cnf_nll         : Upgrade B2 only — SiLU + 8-step RK4 exact -log p(b|c) (joint 42d)
  5. AB1_fact_near_t50_95     : A + B1 combined — Factorized blocks + near-data t ~ U[0.50, 0.95]
  6. B1B2_fact_exact_cnf      : B1 + B2 combined — Factorized blocks + exact CNF -log p(b|c)
  7. AB2_joint_near_plus_cnf  : A + B2 combined — Joint near-data residual + exact CNF Fisher fusion
  8. ALL_fact_near_plus_cnf   : A + B1 + B2 combined — Factorized near-data + factorized exact CNF Fisher fusion

Also caches extracted `hf_attn_dynamics` features to `.npz` so subsequent ablations run in seconds!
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


def load_trajectories_from_jsonl(path: Path, views: Sequence[str] = ("clean", "polluted")) -> List[ParsedTrajectory]:
    out: List[ParsedTrajectory] = []
    with path.open(encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            clean_t, poll_t = parse_row_dual_view(json.loads(line), idx=idx)
            if "clean" in views:
                out.append(clean_t)
            if "polluted" in views:
                out.append(poll_t)
    return out
from feature_extractor_v2 import ExtractedEventBatch, HistoFlowV2FeatureExtractor
from flow_fm_ablation_models import (
    DualTemporalGeneralFlow,
    fisher_conformal_fusion,
)


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # Average ties
    uniq, inv, cnts = np.unique(s, return_inverse=True, return_counts=True)
    if np.any(cnts > 1):
        for u_idx in np.where(cnts > 1)[0]:
            mask = inv == u_idx
            ranks[mask] = ranks[mask].mean()
    sum_pos = ranks[y == 1].sum()
    n_p, n_n = float(len(pos)), float(len(neg))
    return float((sum_pos - n_p * (n_p + 1.0) / 2.0) / (n_p * n_n))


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

    sc = scores[mask]
    lb = labels[mask]
    sids = [sample_ids[i] for i in range(n) if mask[i]]
    vws = [views[i] for i in range(n) if mask[i]]

    ev_auroc = _auroc(lb, sc)
    ev_auprc = _auprc(lb, sc)

    # Trajectory-level max score & Hit@1 / Hit@3 on polluted trajectories
    traj_max: Dict[Tuple[str, str], float] = {}
    traj_events: Dict[str, List[Tuple[float, int]]] = defaultdict(list)
    for s_val, y_val, sid, vw in zip(sc, lb, sids, vws):
        key = (sid, vw)
        if key not in traj_max or s_val > traj_max[key]:
            traj_max[key] = float(s_val)
        if vw == "polluted":
            traj_events[sid].append((float(s_val), int(y_val)))

    t_y, t_s = [], []
    clean_max, poll_max = [], []
    for (sid, vw), mx in traj_max.items():
        if vw == "polluted":
            t_y.append(1)
            t_s.append(mx)
            poll_max.append(mx)
        else:
            t_y.append(0)
            t_s.append(mx)
            clean_max.append(mx)

    traj_auroc = _auroc(np.array(t_y), np.array(t_s))
    if clean_max and poll_max:
        thr10 = float(np.quantile(clean_max, 0.90))
        tpr10 = float(np.mean([1.0 if x > thr10 else 0.0 for x in poll_max]))
    else:
        tpr10 = 0.0

    hit1_list, hit3_list = [], []
    for sid, evs in traj_events.items():
        if not any(y == 1 for _, y in evs):
            continue
        evs_sorted = sorted(evs, key=lambda x: x[0], reverse=True)
        hit1_list.append(1.0 if evs_sorted[0][1] == 1 else 0.0)
        hit3_list.append(1.0 if any(y == 1 for _, y in evs_sorted[:3]) else 0.0)

    return {
        "event_auroc": ev_auroc,
        "event_auprc": ev_auprc,
        "traj_auroc": traj_auroc,
        "tpr_at_10fpr": tpr10,
        "hit1": float(np.mean(hit1_list)) if hit1_list else 0.0,
        "hit3": float(np.mean(hit3_list)) if hit3_list else 0.0,
    }


def _pack_batch(batch: ExtractedEventBatch, prefix: str) -> Dict[str, Any]:
    return {
        f"{prefix}_behavior": batch.behavior,
        f"{prefix}_ctx_origin": batch.ctx_origin,
        f"{prefix}_ctx_current": batch.ctx_current,
        f"{prefix}_labels": batch.labels,
        f"{prefix}_sample_ids": np.array(batch.sample_ids, dtype=object),
        f"{prefix}_views": np.array(batch.views, dtype=object),
        f"{prefix}_pollution_types": np.array(batch.pollution_types, dtype=object),
    }


def _extract_or_load_features(
    train_path: Path,
    test_path: Path,
    cache_path: Optional[Path],
    *,
    backend: str,
    model_path: Optional[str],
    max_length: int,
    cal_frac: float = 0.25,
    seed: int = 42,
) -> Tuple[Dict[str, Any], int]:
    if cache_path is not None and cache_path.exists():
        print(f"[INFO] Loading cached features from {cache_path}")
        npz = np.load(cache_path, allow_pickle=True)
        data = {k: npz[k] for k in npz.files}
        dyn_end = int(data["dyn_end"])
        return data, dyn_end

    train_clean = load_trajectories_from_jsonl(train_path, views=("clean",))
    test_all = load_trajectories_from_jsonl(test_path, views=("polluted", "clean"))

    train_seeds = {t.seed_id for t in train_clean}
    test_seeds = {t.seed_id for t in test_all}
    overlap = len(train_seeds & test_seeds)
    print(f"[INFO] Train clean trajs={len(train_clean)}, Test trajs={len(test_all)}, Seed overlap={overlap}")

    hf_model = hf_tokenizer = None
    if backend == "hf_attn_dynamics":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        assert model_path is not None
        hf_tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="sdpa",
            local_files_only=True,
        ).eval()

    extractor = HistoFlowV2FeatureExtractor(
        backend=backend,
        pca_dim=16,
        hf_model=hf_model,
        hf_tokenizer=hf_tokenizer,
        max_length=max_length,
    )

    # Zero-leakage seed-grouped split matching HistoFlow v2.1 (cal_frac=0.20 by unique seed_id)
    unique_train_seeds = sorted(train_seeds)
    rng = np.random.default_rng(seed)
    perm_seeds = rng.permutation(len(unique_train_seeds))
    n_cal_seeds = max(1, int(round(len(unique_train_seeds) * 0.20)))
    cal_seed_set = {unique_train_seeds[i] for i in perm_seeds[:n_cal_seeds]}
    fit_seed_set = {unique_train_seeds[i] for i in perm_seeds[n_cal_seeds:]}
    cal_trajs = [t for t in train_clean if t.seed_id in cal_seed_set]
    fit_trajs = [t for t in train_clean if t.seed_id in fit_seed_set]
    print(
        f"[INFO] Zero-Leakage Seed Audit: fit_seeds={len(fit_seed_set)} ({len(fit_trajs)} trajs), "
        f"cal_seeds={len(cal_seed_set)} ({len(cal_trajs)} trajs), ood_seeds={len(test_seeds)} | "
        f"overlap(fit,cal)={len(fit_seed_set & cal_seed_set)}, overlap(fit,ood)={len(fit_seed_set & test_seeds)}, "
        f"overlap(cal,ood)={len(cal_seed_set & test_seeds)}"
    )

    t0 = time.perf_counter()
    extractor.fit(fit_trajs)
    fit_batch = extractor.extract_many(fit_trajs, skip_system=True)
    cal_batch = extractor.extract_many(cal_trajs, skip_system=True)
    test_batch = extractor.extract_many(test_all, skip_system=True)
    print(f"[INFO] Feature extraction done in {time.perf_counter() - t0:.1f}s | behavior_dim={fit_batch.behavior.shape[1]}")

    # Behavior layout: 14 struct + 12 internal dynamics = 26 dims, followed by 16 PCA dims
    dyn_end = 14 + len(HistoFlowV2FeatureExtractor.DYN_FIELD_NAMES)
    data: Dict[str, Any] = {"dyn_end": np.array(dyn_end, dtype=np.int32), "seed_overlap": np.array(overlap, dtype=np.int32)}
    data.update(_pack_batch(fit_batch, "fit"))
    data.update(_pack_batch(cal_batch, "cal"))
    data.update(_pack_batch(test_batch, "test"))

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, **data)
        print(f"[INFO] Saved feature cache to {cache_path}")

    del hf_model, hf_tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return data, dyn_end


def run_ablation_suite(
    data: Dict[str, Any],
    dyn_end: int,
    *,
    w_origin: float = 0.20,
    w_current: float = 0.80,
    epochs: int = 150,
    ode_steps: int = 8,
    device: str = "cpu",
    seed: int = 42,
) -> Dict[str, Any]:
    b_fit, co_fit, cc_fit = data["fit_behavior"], data["fit_ctx_origin"], data["fit_ctx_current"]
    b_cal, co_cal, cc_cal = data["cal_behavior"], data["cal_ctx_origin"], data["cal_ctx_current"]
    b_tst, co_tst, cc_tst = data["test_behavior"], data["test_ctx_origin"], data["test_ctx_current"]
    y_tst = data["test_labels"]
    sids_tst = [str(x) for x in data["test_sample_ids"]]
    vws_tst = [str(x) for x in data["test_views"]]
    pts_tst = [str(x) for x in data["test_pollution_types"]]

    c_dim = co_fit.shape[1]
    b_dim = b_fit.shape[1]
    sem_dim = b_dim - dyn_end
    assert sem_dim > 0, f"Expected PCA block > 0, got b_dim={b_dim}, dyn_end={dyn_end}"

    print(f"[INFO] Running factorial FM ablation on {device} | b_dim={b_dim} (dyn+struct={dyn_end}, pca={sem_dim}), c_dim={c_dim}")

    # 1. Joint ReLU Flow (Baseline & Upgrade A)
    t0 = time.perf_counter()
    joint_relu = DualTemporalGeneralFlow(b_dim, c_dim, activation="relu", epochs=epochs, seed=seed, device=device)
    joint_relu.fit(b_fit, co_fit, cc_fit)
    s_base_cal = joint_relu.score_residual(b_cal, co_cal, cc_cal, w_origin=w_origin, w_current=w_current, t_min=0.0, t_max=1.0)
    s_base_tst = joint_relu.score_residual(b_tst, co_tst, cc_tst, w_origin=w_origin, w_current=w_current, t_min=0.0, t_max=1.0)

    s_a50_cal = joint_relu.score_residual(b_cal, co_cal, cc_cal, w_origin=w_origin, w_current=w_current, t_min=0.50, t_max=0.95)
    s_a50_tst = joint_relu.score_residual(b_tst, co_tst, cc_tst, w_origin=w_origin, w_current=w_current, t_min=0.50, t_max=0.95)

    s_a70_cal = joint_relu.score_residual(b_cal, co_cal, cc_cal, w_origin=w_origin, w_current=w_current, t_min=0.70, t_max=0.95)
    s_a70_tst = joint_relu.score_residual(b_tst, co_tst, cc_tst, w_origin=w_origin, w_current=w_current, t_min=0.70, t_max=0.95)
    print(f"  [1/4] Joint ReLU (Baseline + Upgrade A) done in {time.perf_counter() - t0:.1f}s")

    # 2. Factorized ReLU Flows (Upgrade B1 & A+B1)
    t0 = time.perf_counter()
    dyn_relu = DualTemporalGeneralFlow(dyn_end, c_dim, activation="relu", epochs=epochs, seed=seed, device=device)
    sem_relu = DualTemporalGeneralFlow(sem_dim, c_dim, activation="relu", epochs=epochs, seed=seed + 1, device=device)
    dyn_relu.fit(b_fit[:, :dyn_end], co_fit, cc_fit)
    sem_relu.fit(b_fit[:, dyn_end:], co_fit, cc_fit)

    # B1 (U[0,1])
    sd_u01_cal = dyn_relu.score_residual(b_cal[:, :dyn_end], co_cal, cc_cal, w_origin=w_origin, w_current=w_current, t_min=0.0, t_max=1.0)
    sd_u01_tst = dyn_relu.score_residual(b_tst[:, :dyn_end], co_tst, cc_tst, w_origin=w_origin, w_current=w_current, t_min=0.0, t_max=1.0)
    ss_u01_cal = sem_relu.score_residual(b_cal[:, dyn_end:], co_cal, cc_cal, w_origin=w_origin, w_current=w_current, t_min=0.0, t_max=1.0)
    ss_u01_tst = sem_relu.score_residual(b_tst[:, dyn_end:], co_tst, cc_tst, w_origin=w_origin, w_current=w_current, t_min=0.0, t_max=1.0)
    s_b1_tst = fisher_conformal_fusion([sd_u01_tst, ss_u01_tst], [sd_u01_cal, ss_u01_cal])

    # A + B1 (U[0.50, 0.95])
    sd_a50_cal = dyn_relu.score_residual(b_cal[:, :dyn_end], co_cal, cc_cal, w_origin=w_origin, w_current=w_current, t_min=0.50, t_max=0.95)
    sd_a50_tst = dyn_relu.score_residual(b_tst[:, :dyn_end], co_tst, cc_tst, w_origin=w_origin, w_current=w_current, t_min=0.50, t_max=0.95)
    ss_a50_cal = sem_relu.score_residual(b_cal[:, dyn_end:], co_cal, cc_cal, w_origin=w_origin, w_current=w_current, t_min=0.50, t_max=0.95)
    ss_a50_tst = sem_relu.score_residual(b_tst[:, dyn_end:], co_tst, cc_tst, w_origin=w_origin, w_current=w_current, t_min=0.50, t_max=0.95)
    s_ab1_tst = fisher_conformal_fusion([sd_a50_tst, ss_a50_tst], [sd_a50_cal, ss_a50_cal])
    print(f"  [2/4] Factorized ReLU (B1 + A+B1) done in {time.perf_counter() - t0:.1f}s")

    # 3. Joint Smooth SiLU Flow -> Exact CNF NLL (Upgrade B2 & A+B2)
    t0 = time.perf_counter()
    joint_silu = DualTemporalGeneralFlow(b_dim, c_dim, activation="silu", epochs=epochs, seed=seed, device=device)
    joint_silu.fit(b_fit, co_fit, cc_fit)
    s_b2_cal = joint_silu.score_exact_nll(b_cal, co_cal, cc_cal, w_origin=w_origin, w_current=w_current, n_steps=ode_steps)
    s_b2_tst = joint_silu.score_exact_nll(b_tst, co_tst, cc_tst, w_origin=w_origin, w_current=w_current, n_steps=ode_steps)
    s_ab2_tst = fisher_conformal_fusion([s_a50_tst, s_b2_tst], [s_a50_cal, s_b2_cal])
    print(f"  [3/4] Joint SiLU Exact CNF NLL (B2 + A+B2) done in {time.perf_counter() - t0:.1f}s")

    # 4. Factorized Smooth SiLU Flows -> Factorized Exact CNF NLL (B1+B2 & ALL)
    t0 = time.perf_counter()
    dyn_silu = DualTemporalGeneralFlow(dyn_end, c_dim, activation="silu", epochs=epochs, seed=seed, device=device)
    sem_silu = DualTemporalGeneralFlow(sem_dim, c_dim, activation="silu", epochs=epochs, seed=seed + 1, device=device)
    dyn_silu.fit(b_fit[:, :dyn_end], co_fit, cc_fit)
    sem_silu.fit(b_fit[:, dyn_end:], co_fit, cc_fit)

    sd_cnf_cal = dyn_silu.score_exact_nll(b_cal[:, :dyn_end], co_cal, cc_cal, w_origin=w_origin, w_current=w_current, n_steps=ode_steps)
    sd_cnf_tst = dyn_silu.score_exact_nll(b_tst[:, :dyn_end], co_tst, cc_tst, w_origin=w_origin, w_current=w_current, n_steps=ode_steps)
    ss_cnf_cal = sem_silu.score_exact_nll(b_cal[:, dyn_end:], co_cal, cc_cal, w_origin=w_origin, w_current=w_current, n_steps=ode_steps)
    ss_cnf_tst = sem_silu.score_exact_nll(b_tst[:, dyn_end:], co_tst, cc_tst, w_origin=w_origin, w_current=w_current, n_steps=ode_steps)

    s_b1b2_tst = fisher_conformal_fusion([sd_cnf_tst, ss_cnf_tst], [sd_cnf_cal, ss_cnf_cal])
    s_all_tst = fisher_conformal_fusion(
        [sd_a50_tst, ss_a50_tst, sd_cnf_tst, ss_cnf_tst],
        [sd_a50_cal, ss_a50_cal, sd_cnf_cal, ss_cnf_cal],
    )
    print(f"  [4/4] Factorized SiLU Exact CNF NLL (B1+B2 + ALL) done in {time.perf_counter() - t0:.1f}s")

    arm_scores = {
        "0_baseline_u01": s_base_tst,
        "1_A_near_t50_95": s_a50_tst,
        "2_A_near_t70_95": s_a70_tst,
        "3_B1_factorized_u01": s_b1_tst,
        "3a_B1_dyn_only_u01": sd_u01_tst,
        "4_B2_exact_cnf_nll": s_b2_tst,
        "5_AB1_fact_near_t50": s_ab1_tst,
        "5a_AB1_dyn_only_t50": sd_a50_tst,
        "6_B1B2_fact_exact_cnf": s_b1b2_tst,
        "7_AB2_near_plus_cnf": s_ab2_tst,
        "8_ALL_fact_near_cnf": s_all_tst,
    }

    results: Dict[str, Any] = {"overall": {}, "wrong": {}, "insufficient": {}}
    for name, sc in arm_scores.items():
        results["overall"][name] = evaluate_scores(sc, y_tst, sids_tst, vws_tst, pts_tst)
        results["wrong"][name] = evaluate_scores(sc, y_tst, sids_tst, vws_tst, pts_tst, ptype_filter="wrong")
        results["insufficient"][name] = evaluate_scores(sc, y_tst, sids_tst, vws_tst, pts_tst, ptype_filter="insufficient")

    return results


def print_ablation_table(results: Dict[str, Any], title: str) -> None:
    print("\n" + "=" * 120)
    print(title)
    print("=" * 120)
    base = results["overall"]["0_baseline_u01"]
    print(
        f"{'Arm':26s} | {'EvAUC':>6s} | {'EvPR':>6s} | {'TrAUC':>6s} | {'TPR@10':>6s} | "
        f"{'Hit@1 (d)':>14s} | {'Hit@3':>6s} | {'Wrong H@1':>9s} | {'Insuff H@1':>10s}"
    )
    print("-" * 120)
    for name, m in results["overall"].items():
        mw = results["wrong"][name]
        mi = results["insufficient"][name]
        dh1 = (m["hit1"] - base["hit1"]) * 100.0
        dh1_s = "---" if name == "0_baseline_u01" else f"{dh1:+5.2f}"
        print(
            f"{name:26s} | {m['event_auroc']*100:5.2f}% | {m['event_auprc']*100:5.2f}% | "
            f"{m['traj_auroc']*100:5.2f}% | {m['tpr_at_10fpr']*100:5.2f}% | "
            f"{m['hit1']*100:5.2f}% ({dh1_s:>6s}) | {m['hit3']*100:5.2f}% | "
            f"{mw['hit1']*100:8.2f}% | {mi['hit1']*100:9.2f}%"
        )


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Flow Matching Math Upgrades Factorial Ablation")
    ap.add_argument("--train-data", type=str, required=True)
    ap.add_argument("--test-data", type=str, required=True)
    ap.add_argument("--backend", type=str, default="hf_attn_dynamics", choices=["lightweight", "hf_attn_dynamics"])
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--feature-cache", type=str, default=None)
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--max-length", type=int, default=16384)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--ode-steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    data, dyn_end = _extract_or_load_features(
        Path(args.train_data),
        Path(args.test_data),
        Path(args.feature_cache) if args.feature_cache else None,
        backend=args.backend,
        model_path=args.model,
        max_length=args.max_length,
        seed=args.seed,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = run_ablation_suite(
        data,
        dyn_end,
        epochs=args.epochs,
        ode_steps=args.ode_steps,
        device=device,
        seed=args.seed,
    )
    print_ablation_table(results, f"Flow Matching Math Upgrades Ablation (OOD-600) — {args.model or args.backend}")

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[INFO] Saved ablation JSON to {out_p}")


if __name__ == "__main__":
    main()
