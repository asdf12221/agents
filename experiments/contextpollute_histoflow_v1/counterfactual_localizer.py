"""HistoFlow v1 — Stage II: Dependency Graph & Counterfactual Flow-Based Localization.

Separates Anomaly Detection (Stage I) from Root-Cause Localization (Stage II):
- Builds a lightweight entity/tool History Dependency Graph G = (V, E).
- Performs Flow-Space Counterfactual Replacement on Top-K anomalous candidates:
  replaces candidate event e_i with a neutral/trusted-aligned substitute e_tilde_i,
  recomputes downstream Flow-CAD anomaly energy, and measures drop Delta_i.
- Optionally incorporates LLM decision distribution JS-divergence I_i when a frozen
  causal LM is provided.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from event_parser import (
    ParsedTrajectory,
    StructuredEvent,
    build_dual_temporal_contexts,
)
from feature_extractor import HistoFlowFeatureExtractor
from flow_detectors import DualTemporalFlowCAD


@dataclass
class LocalizationCandidate:
    turn_idx: int
    role: str
    event_type: str
    stage1_anomaly: float
    counterfactual_delta: float
    js_divergence: float
    localize_score: float
    regime: str
    downstream_dependents: List[int]
    top_attributed_fields: List[Tuple[str, float]]
    repair_suggestion: str


def build_dependency_graph(events: Sequence[StructuredEvent]) -> Dict[int, List[int]]:
    """Directed edges u -> v (u < v) if v references an entity or tool introduced by u."""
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


def _make_counterfactual_trajectory(
    traj: ParsedTrajectory, target_turn_idx: int
) -> ParsedTrajectory:
    """Replace target event with a structurally matched neutral/trusted substitute."""
    new_events: List[StructuredEvent] = []
    # Latest user intent text/entities for corrective alignment
    user_evs = [e for e in traj.events if e.role == "user"]
    ref_user = user_evs[-1] if user_evs else traj.events[-1]

    for ev in traj.events:
        if ev.turn_idx == target_turn_idx:
            # Corrective replacement: keep role/structure, align entities & text to trusted user context
            neutral_text = f"[{ev.role} aligned with current request] {ref_user.text[:160]}"
            new_events.append(
                StructuredEvent(
                    turn_idx=ev.turn_idx,
                    role=ev.role,
                    event_type=ev.event_type,
                    text=neutral_text,
                    tool_name="",
                    arg_keys=set(),
                    entities=set(ref_user.entities),
                    has_error=False,
                    is_trusted_source=True,
                    char_len=len(neutral_text),
                    rel_pos=ev.rel_pos,
                )
            )
        else:
            new_events.append(ev)

    new_ctxs = build_dual_temporal_contexts(new_events, traj.schema_tools)
    return ParsedTrajectory(
        sample_id=traj.sample_id,
        seed_id=traj.seed_id,
        view=traj.view,
        pollution_type=traj.pollution_type,
        events=new_events,
        contexts=new_ctxs,
        schema_tools=traj.schema_tools,
        event_polluted_labels=traj.event_polluted_labels,
    )


def _suggest_repair(regime: str, top_fields: List[Tuple[str, float]], ev: StructuredEvent) -> str:
    top_names = {k for k, _ in top_fields[:3]}
    if "schema_inconsistency" in top_names:
        return "schema_mismatch: strip or update deprecated tool/parameter schema"
    if regime == "stale_obsolete" or "ent_overlap_latest_user" in top_names:
        return "stale_entity_or_history: attenuate/age out superseded historical turn"
    if not ev.is_trusted_source and ("ent_ungrounded_ratio" in top_names or "state_inconsistency" in top_names):
        return "unverified_assistant_claim: replace with authoritative tool ledger state"
    if regime == "origin_corrupted":
        return "origin_corrupted_event: isolate injected or conflicting content"
    return "soft_attenuation: apply reversible Nyquist RoPE aging weight"


def localize_trajectory(
    traj: ParsedTrajectory,
    extractor: HistoFlowFeatureExtractor,
    detector: DualTemporalFlowCAD,
    top_k: int = 3,
    alpha: float = 0.55,
    beta: float = 0.25,
    gamma: float = 0.20,
    js_replay_fn: Optional[Callable[[ParsedTrajectory, ParsedTrajectory], float]] = None,
) -> List[LocalizationCandidate]:
    """Run Stage I scoring + Stage II counterfactual replacement on Top-K candidates."""
    batch = extractor.extract_trajectory(traj, skip_system=True)
    if len(batch.behavior) == 0:
        return []

    dt_scores = detector.score(batch.behavior, batch.ctx_origin, batch.ctx_current)
    s1 = dt_scores.combined_score
    adj = build_dependency_graph(traj.events)
    ev_by_turn = {e.turn_idx: e for e in traj.events}
    field_names = batch.behavior_field_names

    k_eff = min(top_k, len(s1))
    top_local_indices = np.argsort(-s1)[:k_eff]

    candidates: List[LocalizationCandidate] = []
    for loc_idx in top_local_indices:
        t_idx = batch.turn_indices[int(loc_idx)]
        ev = ev_by_turn[t_idx]
        # Downstream events strictly after t_idx
        down_mask = np.array([ti > t_idx for ti in batch.turn_indices], dtype=bool)
        base_down = float(s1[down_mask].mean()) if down_mask.any() else float(s1[int(loc_idx)])

        cf_traj = _make_counterfactual_trajectory(traj, t_idx)
        cf_batch = extractor.extract_trajectory(cf_traj, skip_system=True)
        cf_scores = detector.score(cf_batch.behavior, cf_batch.ctx_origin, cf_batch.ctx_current).combined_score
        cf_down = float(cf_scores[down_mask].mean()) if down_mask.any() else float(cf_scores[int(loc_idx)])
        delta_i = max(0.0, base_down - cf_down)

        js_i = float(js_replay_fn(traj, cf_traj)) if js_replay_fn is not None else 0.0

        # Additive field attribution from current-context Flow-CAD
        attr_vec = dt_scores.current_attr[int(loc_idx)]
        top_f_idx = np.argsort(-attr_vec)[:4]
        top_fields = [(field_names[int(j)], float(attr_vec[int(j)])) for j in top_f_idx]

        regime = dt_scores.regimes[int(loc_idx)]
        loc_score = alpha * float(s1[int(loc_idx)]) + beta * js_i + gamma * delta_i

        candidates.append(
            LocalizationCandidate(
                turn_idx=t_idx,
                role=ev.role,
                event_type=ev.event_type,
                stage1_anomaly=float(s1[int(loc_idx)]),
                counterfactual_delta=delta_i,
                js_divergence=js_i,
                localize_score=loc_score,
                regime=regime,
                downstream_dependents=adj.get(t_idx, []),
                top_attributed_fields=top_fields,
                repair_suggestion=_suggest_repair(regime, top_fields, ev),
            )
        )

    candidates.sort(key=lambda c: c.localize_score, reverse=True)
    return candidates
