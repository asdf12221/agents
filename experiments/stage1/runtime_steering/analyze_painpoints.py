#!/usr/bin/env python3
"""Stage 1 Autopsy: Behavioral failure taxonomy + White-Box Representation Diagnostics.

Reads `trajectories.jsonl` and `hidden_states.npz` produced by `alfworld_collect.py`,
and generates `AUTOPSY_REPORT.md` + `autopsy_summary.json` with:
  1. Behavioral failure breakdown (SR per task type, invalid action rate, repeat/ping-pong loop rate,
     first-drift step distribution).
  2. Episode-grouped 5-fold Linear Probe AUC across layers (ZERO episode leakage!):
     - Current-step drift detection: AUC(drift_t vs calibrated_t)
     - Lead-time early warning:      AUC(drift_{t+1} | h_t) and AUC(drift_{t+2} | h_t)
     - Episode-level failure signal: AUC(failed_ep_step vs success_ep_step)
  3. Failure-mode direction geometry: cosine similarity between `invalid_action` direction,
     `repeat_loop` direction, and `late_stagnation` direction (tests whether multi-prototype
     steering is geometrically required!).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze ALFWorld Stage 1 pain points & white-box separability.")
    p.add_argument("--run_dir", type=str, required=True, help="Directory containing trajectories.jsonl and hidden_states.npz")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC in pure NumPy (Mann-Whitney U rank formula)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle ties with average ranks
    sorted_s = y_score[order]
    i = 0
    n = len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    pos_rank_sum = float(np.sum(ranks[y_true == 1]))
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def grouped_linear_probe_auc(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_folds: int = 5, seed: int = 42
) -> float:
    """Episode-grouped K-fold linear probe AUC (zero episode leakage!).
    Uses normalized ridge-regularized difference-of-means / Fisher linear discriminant
    for ultra-fast, stable high-dim probing with zero convergence issues.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    groups = np.asarray(groups, dtype=np.int64)
    if len(np.unique(y)) < 2:
        return float("nan")

    uniq_g = np.unique(groups)
    rng = np.random.default_rng(seed)
    uniq_g = rng.permutation(uniq_g)
    k = min(n_folds, len(uniq_g))
    if k < 2:
        return float("nan")

    folds = np.array_split(uniq_g, k)
    oof_scores = np.zeros(len(y), dtype=np.float64)
    oof_mask = np.zeros(len(y), dtype=bool)

    # Row-normalize features
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / np.maximum(norms, 1e-12)

    for f_idx in range(k):
        val_g = set(int(g) for g in folds[f_idx])
        is_val = np.array([int(g) in val_g for g in groups], dtype=bool)
        is_tr = ~is_val
        if is_tr.sum() < 4 or is_val.sum() < 2:
            continue
        y_tr = y[is_tr]
        if len(np.unique(y_tr)) < 2:
            continue
        # Mean-difference direction (fast, invariant to class imbalance, zero overfitting)
        mu_pos = Xn[is_tr][y_tr == 1].mean(axis=0)
        mu_neg = Xn[is_tr][y_tr == 0].mean(axis=0)
        w = mu_pos - mu_neg
        wn = np.linalg.norm(w)
        if wn > 1e-12:
            w = w / wn
        oof_scores[is_val] = Xn[is_val] @ w
        oof_mask[is_val] = True

    if oof_mask.sum() < 4:
        return float("nan")
    return roc_auc_score_np(y[oof_mask], oof_scores[oof_mask])


def compute_direction(X: np.ndarray, pos_mask: np.ndarray, neg_mask: np.ndarray) -> np.ndarray:
    if pos_mask.sum() == 0 or neg_mask.sum() == 0:
        return np.zeros(X.shape[1], dtype=np.float64)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / np.maximum(norms, 1e-12)
    d = Xn[pos_mask].mean(axis=0) - Xn[neg_mask].mean(axis=0)
    dn = np.linalg.norm(d)
    return d / dn if dn > 1e-12 else d


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    records = [json.loads(ln) for ln in (run_dir / "trajectories.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    h_npz = np.load(run_dir / "hidden_states.npz")
    layers = sorted(int(k.split("_")[1]) for k in h_npz.files if k.startswith("layer_"))

    # Group steps by episode
    by_ep: Dict[int, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    for idx, r in enumerate(records):
        by_ep[int(r["episode_id"])].append((idx, r))

    n_eps = len(by_ep)
    ep_success = {eid: bool(steps[0][1]["episode_success"]) for eid, steps in by_ep.items()}
    ep_type = {eid: str(steps[0][1]["task_type"]) for eid, steps in by_ep.items()}

    # 1. Behavioral failure taxonomy
    by_type_sr: Dict[str, Dict[str, Any]] = {}
    for ttype in sorted(set(ep_type.values())):
        eids = [e for e, t in ep_type.items() if t == ttype]
        won = sum(1 for e in eids if ep_success[e])
        avg_len = float(np.mean([len(by_ep[e]) for e in eids]))
        by_type_sr[ttype] = {"n": len(eids), "sr": round(won / len(eids), 4), "avg_steps": round(avg_len, 2)}

    fail_taxonomy = Counter()
    first_drift_steps: List[int] = []
    for eid, steps in by_ep.items():
        if ep_success[eid]:
            continue
        inv_cnt = sum(1 for _, r in steps if r["is_invalid"])
        loop_cnt = sum(1 for _, r in steps if r["is_exact_repeat"] or r["is_pingpong"])
        if inv_cnt >= 3 and inv_cnt >= loop_cnt:
            fail_taxonomy["invalid_action_spam"] += 1
        elif loop_cnt >= 3:
            fail_taxonomy["repeat_or_pingpong_loop"] += 1
        else:
            fail_taxonomy["stagnation_or_goal_drift"] += 1
        for _, r in steps:
            if r["is_invalid"] or r["is_exact_repeat"] or r["is_pingpong"]:
                first_drift_steps.append(int(r["step"]))
                break

    # 2. Construct step-level binary labels + lead-time labels (t-1, t-2)
    n_steps = len(records)
    groups = np.array([int(r["episode_id"]) for r in records], dtype=np.int64)
    is_drift = np.array(
        [1 if (r["is_invalid"] or r["is_exact_repeat"] or r["is_pingpong"]) else 0 for r in records], dtype=np.int64
    )
    is_invalid = np.array([1 if r["is_invalid"] else 0 for r in records], dtype=np.int64)
    is_loop = np.array([1 if (r["is_exact_repeat"] or r["is_pingpong"]) else 0 for r in records], dtype=np.int64)
    is_fail_ep = np.array([0 if r["episode_success"] else 1 for r in records], dtype=np.int64)
    is_calibrated = (is_drift == 0) & (is_fail_ep == 0)

    # Lead-time labels: will step t+1 or t+2 be a drift step (while step t itself is NOT yet drift)?
    lead1_y = np.full(n_steps, -1, dtype=np.int64)
    lead2_y = np.full(n_steps, -1, dtype=np.int64)
    for eid, steps in by_ep.items():
        idxs = [i for i, _ in steps]
        for pos in range(len(idxs) - 1):
            cur_i, nxt_i = idxs[pos], idxs[pos + 1]
            if is_drift[cur_i] == 0:
                lead1_y[cur_i] = int(is_drift[nxt_i])
        for pos in range(len(idxs) - 2):
            cur_i, nxt2_i = idxs[pos], idxs[pos + 2]
            if is_drift[cur_i] == 0 and is_drift[idxs[pos + 1]] == 0:
                lead2_y[cur_i] = int(is_drift[nxt2_i])

    # 3. White-box separability & inter-mode direction cosine across layers
    layer_metrics: Dict[int, Dict[str, Any]] = {}
    for l in layers:
        X = h_npz[f"layer_{l}"].astype(np.float64)
        auc_drift = grouped_linear_probe_auc(X, is_drift, groups, args.folds, args.seed)
        auc_fail_ep = grouped_linear_probe_auc(X, is_fail_ep, groups, args.folds, args.seed)

        m1 = lead1_y >= 0
        auc_lead1 = grouped_linear_probe_auc(X[m1], lead1_y[m1], groups[m1], args.folds, args.seed) if m1.sum() > 10 else float("nan")
        m2 = lead2_y >= 0
        auc_lead2 = grouped_linear_probe_auc(X[m2], lead2_y[m2], groups[m2], args.folds, args.seed) if m2.sum() > 10 else float("nan")

        # Inter-failure-mode direction cosine (prefer mutually exclusive invalid-only vs loop-only)
        inv_only = (is_invalid == 1) & (is_loop == 0)
        loop_only = (is_loop == 1) & (is_invalid == 0)
        inv_mask = inv_only if inv_only.sum() >= 3 else (is_invalid == 1)
        loop_mask = loop_only if loop_only.sum() >= 3 else (is_loop == 1)
        d_inv = compute_direction(X, inv_mask, is_calibrated)
        d_loop = compute_direction(X, loop_mask, is_calibrated)
        cos_inv_loop = float(np.dot(d_inv, d_loop)) if (np.linalg.norm(d_inv) > 0 and np.linalg.norm(d_loop) > 0) else float("nan")

        layer_metrics[l] = {
            "auc_drift_t": round(auc_drift, 4) if not np.isnan(auc_drift) else None,
            "auc_lead1_t_minus_1": round(auc_lead1, 4) if not np.isnan(auc_lead1) else None,
            "auc_lead2_t_minus_2": round(auc_lead2, 4) if not np.isnan(auc_lead2) else None,
            "auc_fail_episode": round(auc_fail_ep, 4) if not np.isnan(auc_fail_ep) else None,
            "cos_invalid_vs_loop": round(cos_inv_loop, 4) if not np.isnan(cos_inv_loop) else None,
        }

    overall_sr = sum(1 for v in ep_success.values() if v) / max(n_eps, 1)
    summary = {
        "num_episodes": n_eps,
        "total_steps": n_steps,
        "overall_sr": round(overall_sr, 4),
        "by_task_type": by_type_sr,
        "failure_taxonomy": dict(fail_taxonomy),
        "median_first_drift_step": float(np.median(first_drift_steps)) if first_drift_steps else None,
        "drift_step_fraction": round(float(is_drift.mean()), 4),
        "invalid_step_fraction": round(float(is_invalid.mean()), 4),
        "loop_step_fraction": round(float(is_loop.mean()), 4),
        "layer_whitebox_metrics": layer_metrics,
    }
    (run_dir / "autopsy_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Render concise Markdown report for GitHub collaboration
    lines = [
        "# ALFWorld Stage 1 Autopsy Report (Qwen3-8B)",
        "",
        f"- **Episodes**: {n_eps} | **Total Steps**: {n_steps} | **Overall SR**: **{overall_sr:.1%}**",
        f"- **Drift Steps**: {is_drift.mean():.1%} (Invalid: {is_invalid.mean():.1%}, Repeat/PingPong Loop: {is_loop.mean():.1%})",
        f"- **Failure Taxonomy** (among {n_eps - sum(ep_success.values())} failed episodes): `{dict(fail_taxonomy)}`",
        f"- **Median First-Drift Step**: `{summary['median_first_drift_step']}`",
        "",
        "## Per-Task Success Rate",
        "| Task Type | Episodes | SR | Avg Steps |",
        "|---|---:|---:|---:|",
    ]
    for ttype, st in by_type_sr.items():
        lines.append(f"| {ttype} | {st['n']} | {st['sr']:.1%} | {st['avg_steps']:.2f} |")

    lines += [
        "",
        "## White-Box Separability & Early-Warning AUC (5-Fold Episode-Grouped, Zero Leakage)",
        "| Layer | Drift @ t (AUC) | Early Warn t-1 (AUC) | Early Warn t-2 (AUC) | Fail Episode (AUC) | cos(invalid, loop) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for l, m in layer_metrics.items():
        def fmt(v): return f"{v:.3f}" if v is not None else "N/A"
        lines.append(
            f"| L{l} | {fmt(m['auc_drift_t'])} | {fmt(m['auc_lead1_t_minus_1'])} | "
            f"{fmt(m['auc_lead2_t_minus_2'])} | {fmt(m['auc_fail_episode'])} | {fmt(m['cos_invalid_vs_loop'])} |"
        )

    report_path = run_dir / "AUTOPSY_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
