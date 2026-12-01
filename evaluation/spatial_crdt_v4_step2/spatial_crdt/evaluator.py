"""Evaluation summary for SpatialCRDT v4 (Step-1), tracking retraction, occlusion dispatch, and wire bytes."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from .coordinator import RunTrace


def _safe_mean(vals: List[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None]
    return round(sum(clean) / len(clean), 4) if clean else None


def summarize_traces(traces: List[RunTrace]) -> Dict[str, Any]:
    n = len(traces)
    if n == 0:
        return {"n": 0, "strict_accuracy": 0.0}

    strict_acc = sum(1 for t in traces if t.correct) / n
    missing_rate = sum(1 for t in traces if t.missing_answer) / n
    gcr = sum(1 for t in traces if t.geo_consistent) / n

    abstain_rate = sum(1 for t in traces if t.audit_status_final == "DISCONNECTED_ABSTAIN") / n
    insuff_rate = sum(1 for t in traces if t.audit_status_final == "INSUFFICIENT_EVIDENCE") / n
    conflict_rate = sum(1 for t in traces if t.audit_status_final == "FAILED_CONFLICT") / n

    all_statuses = [st for t in traces for st in t.parse_statuses_round0]
    m = len(all_statuses)
    valid_json_rate = (sum(1 for s in all_statuses if s == "valid_json") / m) if m else None
    truncated_rate = (sum(1 for s in all_statuses if s == "truncated") / m) if m else None
    empty_patch_rate = (sum(1 for s in all_statuses if s == "empty") / m) if m else None

    oi_items = [t.order_invariant for t in traces if t.order_invariant is not None]
    oir = (sum(1 for x in oi_items if x) / len(oi_items)) if oi_items else None

    return {
        "n": n,
        "strict_accuracy": round(strict_acc, 4),
        "missing_answer_rate": round(missing_rate, 4),
        "geo_pass_rate": round(gcr, 4),
        "disconnected_abstain_rate": round(abstain_rate, 4),
        "insufficient_evidence_rate": round(insuff_rate, 4),
        "conflict_rate": round(conflict_rate, 4),
        "order_invariance_rate": round(oir, 4) if oir is not None else None,
        "avg_comm_tokens": round(sum(t.comm_tokens for t in traces) / n, 2),
        "avg_wire_bytes": round(sum(t.wire_bytes_total for t in traces) / n, 1),
        "avg_rounds": round(sum(t.rounds_used for t in traces) / n, 2),
        "avg_ops_final": round(sum(t.total_ops_final for t in traces) / n, 2),
        "total_retracted_relation_dots": sum(t.retracted_relation_dots_count for t in traces),
        "total_occlusion_queries_dispatched": sum(t.occlusion_queries_dispatched for t in traces),
        "total_occlusion_verified_seen": sum(t.occlusion_verified_seen for t in traces),
        "total_occlusion_not_seen_or_uncertain": sum(t.occlusion_not_seen_or_uncertain for t in traces),
        "total_blocked_cross_agent_retractions": sum(t.blocked_cross_agent_retractions for t in traces),
        "total_blocked_inactive_retractions": sum(t.blocked_inactive_retractions for t in traces),
        "total_blocked_unassigned_task_closures": sum(t.blocked_unassigned_task_closures for t in traces),
        "total_gated_out_guess_ops": sum(t.gated_out_guess_ops for t in traces),
        "round0_valid_json_rate": round(valid_json_rate, 4) if valid_json_rate is not None else None,
        "round0_truncated_rate": round(truncated_rate, 4) if truncated_rate is not None else None,
        "round0_empty_patch_rate": round(empty_patch_rate, 4) if empty_patch_rate is not None else None,
        "gt_yaw_mae_deg": _safe_mean([t.yaw_mae_deg for t in traces]),
        "gt_xy_rmse_m": _safe_mean([t.xy_rmse_m for t in traces]),
        "gt_bearing_acc": _safe_mean([t.bearing_acc for t in traces]),
        "gt_entity_coverage": _safe_mean([t.entity_coverage for t in traces]),
    }


def paired_bootstrap_ci(
    method_traces: List[RunTrace],
    baseline_traces: List[RunTrace],
    num_resamples: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    m_map = {t.sample_id: (1.0 if t.correct else 0.0) for t in method_traces}
    b_map = {t.sample_id: (1.0 if t.correct else 0.0) for t in baseline_traces}
    common = sorted(set(m_map.keys()) & set(b_map.keys()))
    if not common:
        return {"n_paired": 0, "mean_delta": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    diffs = [m_map[sid] - b_map[sid] for sid in common]
    n = len(diffs)
    mean_delta = sum(diffs) / n
    rng = random.Random(seed)
    boot: List[float] = []
    for _ in range(num_resamples):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boot.append(s)
    boot.sort()
    lo = boot[int(0.025 * num_resamples)]
    hi = boot[int(0.975 * num_resamples)]
    return {
        "n_paired": n,
        "mean_delta": round(mean_delta, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
    }
