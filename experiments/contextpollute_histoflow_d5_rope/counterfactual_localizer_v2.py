"""HistoFlow v2 — Zero-OOD Leave-One-Out Counterfactual Localizer + Dependency Backtracking.

Fixes v1's synthetic-template OOD bug:
- Instead of injecting an artificial `[role aligned with current request]` placeholder
  string (which was severely OOD for Qwen3-8B), v2 performs pure structural deletion
  (Leave-One-Out) of candidate event i and measures downstream anomaly reduction Delta_i
  specifically on events j > i in the History Dependency Graph.
- Applies root-cause ancestor credit: when a downstream event j is anomalous and shares
  entities/tools with an earlier anomalous ancestor i < j, credit flows back to root i.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from event_parser import ParsedTrajectory, StructuredEvent, build_dual_temporal_contexts
from feature_extractor_v2 import HistoFlowV2FeatureExtractor
from flow_detectors_v2 import DualTemporalFlowCAD


@dataclass
class LocalizationCandidateV2:
    turn_idx: int
    role: str
    event_type: str
    stage1_anomaly: float
    loo_downstream_delta: float
    ancestor_credit: float
    localize_score: float
    regime: str
    downstream_dependents: List[int]
    top_attributed_fields: List[Tuple[str, float]]
    repair_suggestion: str


def build_dependency_graph(events: Sequence[StructuredEvent]) -> Dict[int, List[int]]:
    adj: Dict[int, List[int]] = {e.turn_idx: [] for e in events}
    for i in range(len(events)):
        ei = events[i]
        if ei.role == "system":
            continue
        for j in range(i + 1, len(events)):
            ej = events[j]
            ent_hit = bool(ei.entities and (ei.entities & ej.entities))
            tool_hit = bool(ei.tool_name and ej.tool_name and ei.tool_name == ej.tool_name)
            if ent_hit or tool_hit:
                adj[ei.turn_idx].append(ej.turn_idx)
    return adj


def _make_loo_trajectory(traj: ParsedTrajectory, drop_turn_idx: int) -> Tuple[ParsedTrajectory, List[int]]:
    """Pure structural Leave-One-Out deletion (zero synthetic OOD text)."""
    kept_events: List[StructuredEvent] = []
    orig_turn_map: List[int] = []
    raw_kept = [e for e in traj.events if e.turn_idx != drop_turn_idx]
    n_new = max(1, len(raw_kept))
    for new_i, ev in enumerate(raw_kept):
        kept_events.append(
            StructuredEvent(
                turn_idx=new_i,
                role=ev.role,
                event_type=ev.event_type,
                text=ev.text,
                tool_name=ev.tool_name,
                arg_keys=set(ev.arg_keys),
                entities=set(ev.entities),
                has_error=ev.has_error,
                is_trusted_source=ev.is_trusted_source,
                char_len=ev.char_len,
                rel_pos=new_i / max(1, n_new - 1),
            )
        )
        orig_turn_map.append(ev.turn_idx)

    new_ctxs = build_dual_temporal_contexts(kept_events, traj.schema_tools)
    cf_traj = ParsedTrajectory(
        sample_id=f"{traj.sample_id}_loo_{drop_turn_idx}",
        seed_id=traj.seed_id,
        view=traj.view,
        pollution_type=traj.pollution_type,
        events=kept_events,
        contexts=new_ctxs,
        schema_tools=traj.schema_tools,
        event_polluted_labels=None,
    )
    return cf_traj, orig_turn_map


def _suggest_repair(regime: str, top_fields: List[Tuple[str, float]], ev: StructuredEvent) -> str:
    top_names = {k for k, _ in top_fields[:3]}
    if "schema_inconsistency" in top_names:
        return "schema_mismatch: strip or update deprecated tool/parameter schema"
    if "nll_mean" in top_names or "nll_jump_traj" in top_names or "nll_p90" in top_names:
        return "surprisal_spike: isolate high-perplexity injected or format-drifted span"
    if regime == "stale_obsolete" or "ent_overlap_latest_user" in top_names:
        return "stale_entity_or_history: attenuate superseded historical turn via reversible RoPE"
    if not ev.is_trusted_source and ("ent_ungrounded_ratio" in top_names or "state_inconsistency" in top_names):
        return "unverified_assistant_claim: replace with authoritative tool ledger state"
    return "soft_attenuation: apply reversible fullband/Nyquist RoPE aging weight"


def localize_trajectory_v2(
    traj: ParsedTrajectory,
    extractor: HistoFlowV2FeatureExtractor,
    detector: DualTemporalFlowCAD,
    top_k: int = 3,
    w_stage1: float = 0.80,
    w_loo: float = 0.15,
    w_ancestor: float = 0.05,
) -> List[LocalizationCandidateV2]:
    """Run Stage I scoring + zero-OOD LOO counterfactual refinement on Top-K candidates."""
    batch = extractor.extract_trajectory(traj, skip_system=True)
    if len(batch.behavior) == 0:
        return []

    dt_scores = detector.score(batch.behavior, batch.ctx_origin, batch.ctx_current)
    s1 = dt_scores.combined_score
    s1_scale = max(float(np.std(s1)), 1e-4)
    adj = build_dependency_graph(traj.events)
    ev_by_turn = {e.turn_idx: e for e in traj.events}
    turn_to_s1 = {ti: float(sc) for ti, sc in zip(batch.turn_indices, s1)}
    field_names = batch.behavior_field_names

    k_eff = min(top_k, len(s1))
    top_local_indices = np.argsort(-s1)[:k_eff]

    candidates: List[LocalizationCandidateV2] = []
    for loc_idx in top_local_indices:
        t_idx = batch.turn_indices[int(loc_idx)]
        ev = ev_by_turn[t_idx]
        deps = adj.get(t_idx, [])
        # Downstream dependents (or all strictly later turns if graph has no explicit edge)
        down_turns = set(deps) if deps else {ti for ti in batch.turn_indices if ti > t_idx}

        if down_turns and len(traj.events) > 2:
            cf_traj, orig_turn_map = _make_loo_trajectory(traj, t_idx)
            cf_batch = extractor.extract_trajectory(cf_traj, skip_system=True)
            if len(cf_batch.behavior) > 0:
                cf_s1 = detector.score(cf_batch.behavior, cf_batch.ctx_origin, cf_batch.ctx_current).combined_score
                cf_turn_to_s1 = {
                    orig_turn_map[cf_ti]: float(sc)
                    for cf_ti, sc in zip(cf_batch.turn_indices, cf_s1)
                }
                common = [dt for dt in down_turns if dt in turn_to_s1 and dt in cf_turn_to_s1]
                if common:
                    base_mean = float(np.mean([turn_to_s1[dt] for dt in common]))
                    cf_mean = float(np.mean([cf_turn_to_s1[dt] for dt in common]))
                    loo_delta = max(0.0, base_mean - cf_mean)
                else:
                    loo_delta = 0.0
            else:
                loo_delta = 0.0
        else:
            loo_delta = 0.0

        # Ancestor credit: reward earlier root candidates whose downstream dependents are also anomalous
        dep_scores = [turn_to_s1[dt] for dt in deps if dt in turn_to_s1]
        anc_credit = float(np.mean(dep_scores)) if dep_scores else 0.0

        # Normalized combination so Stage II refines without corrupting Stage I scale
        s1_val = float(s1[int(loc_idx)])
        loc_score = w_stage1 * s1_val + w_loo * min(loo_delta, 2.0 * s1_scale) + w_ancestor * anc_credit

        attr_vec = dt_scores.current_attr[int(loc_idx)]
        top_f_idx = np.argsort(-attr_vec)[:4]
        top_fields = [(field_names[int(j)], float(attr_vec[int(j)])) for j in top_f_idx]
        regime = dt_scores.regimes[int(loc_idx)]

        candidates.append(
            LocalizationCandidateV2(
                turn_idx=t_idx,
                role=ev.role,
                event_type=ev.event_type,
                stage1_anomaly=s1_val,
                loo_downstream_delta=loo_delta,
                ancestor_credit=anc_credit,
                localize_score=loc_score,
                regime=regime,
                downstream_dependents=deps,
                top_attributed_fields=top_fields,
                repair_suggestion=_suggest_repair(regime, top_fields, ev),
            )
        )

    candidates.sort(key=lambda c: c.localize_score, reverse=True)
    return candidates
