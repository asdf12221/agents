"""Provenance-tagged shared landmark correspondence matcher for SpatialCRDT v3.

Fixes the v2 entity-ID mismatch (where `red_cube` vs `red_target_cube` were treated as distinct entities,
leaving 120/160 GT objects unmatched). Operates deterministically and order-independently over active
OR-Set observations so CRDT ACI laws remain strictly preserved.
"""

from __future__ import annotations

import re
from typing import Dict, List, Set, Tuple

from .crdt_state import AliasLink, EntityObservation, SpatialCRDTState

STOP_TOKENS = {"the", "a", "an", "obj", "object", "entity", "target", "anchor", "landmark", "item"}
COLOR_TOKENS = {"red", "blue", "green", "gray", "grey", "white", "black", "yellow", "brown", "orange", "purple"}


def normalize_entity_tokens(text: str) -> Set[str]:
    """Extract normalized semantic tokens from an entity_id or label."""
    parts = re.split(r"[^a-z0-9]+", text.lower())
    out = set()
    for p in parts:
        if not p or p in STOP_TOKENS or p.isdigit():
            continue
        if p == "grey":
            p = "gray"
        if p in ("box", "block"):
            p = "cube"
        if p in ("partition", "divider"):
            p = "wall"
        out.add(p)
    return out


def entity_token_signature(entity_id: str, observations: List[EntityObservation]) -> Set[str]:
    tokens = normalize_entity_tokens(entity_id)
    for obs in observations:
        tokens |= normalize_entity_tokens(obs.label)
        for _, v in obs.attributes:
            tokens |= normalize_entity_tokens(v)
    return tokens


def match_shared_landmarks(
    state: SpatialCRDTState,
    min_jaccard: float = 0.5,
) -> List[AliasLink]:
    """Deterministically link cross-agent entity aliases sharing color+noun or high token overlap.

    Returns newly emitted provenance-tagged `AliasLink` objects and adds them to `state`.
    """
    alive_nodes: List[Tuple[str, Set[str], Set[str]]] = []
    for eid in sorted(state.entities.keys()):
        node = state.entities[eid]
        if not node.is_alive:
            continue
        obs_list = node.active_observations
        sig = entity_token_signature(eid, obs_list)
        agents = {o.agent_id for o in obs_list}
        alive_nodes.append((eid, sig, agents))

    candidates = []
    degree: Dict[str, int] = {}
    for i, (eid_a, sig_a, ag_a) in enumerate(alive_nodes):
        for eid_b, sig_b, ag_b in alive_nodes[i + 1:]:
            if not ag_a or not ag_b or ag_a & ag_b:
                continue
            inter = sig_a & sig_b
            colors_a, colors_b = sig_a & COLOR_TOKENS, sig_b & COLOR_TOKENS
            if len(colors_a) != 1 or colors_a != colors_b or not (inter - COLOR_TOKENS):
                continue
            jacc = len(inter) / len(sig_a | sig_b)
            if jacc < min_jaccard:
                continue
            candidates.append(AliasLink(eid_a, eid_b, "semantic_landmark_match",
                                        round(min(0.95, 0.5 + 0.5 * jacc), 4),
                                        f"shared_tokens={sorted(inter)}"))
            degree[eid_a] = degree.get(eid_a, 0) + 1
            degree[eid_b] = degree.get(eid_b, 0) + 1
    # Abstain on ambiguous correspondences. Materialize only on a disposable inference copy.
    emitted = [a for a in candidates if degree[a.entity_a] == degree[a.entity_b] == 1]
    for alias in emitted:
        state.add_alias_link(alias)
    return emitted


def match_gt_entities(gt_ids, candidate_ids):
    """One-to-one diagnostic; exact IDs first, then unique color+noun matches."""
    left = set(candidate_ids)
    matches = {gid: gid for gid in gt_ids if gid in left}
    left -= set(matches.values())
    pending = {}
    for gid in sorted(set(gt_ids) - set(matches)):
        gt = normalize_entity_tokens(gid)
        colors = gt & COLOR_TOKENS
        if len(colors) != 1:
            continue
        options = []
        for cid in sorted(left):
            pred = entity_token_signature(cid, candidate_ids[cid])
            if colors != pred & COLOR_TOKENS or not ((gt & pred) - COLOR_TOKENS):
                continue
            options.append((len(gt & pred) / len(gt | pred), cid))
        options.sort(reverse=True)
        if options and (len(options) == 1 or options[0][0] > options[1][0]):
            pending[gid] = options[0][1]
    matches.update({g: c for g, c in pending.items() if list(pending.values()).count(c) == 1})
    return matches


def match_entity_id_to_gt(
    gt_eid: str,
    candidate_ids: Dict[str, List[EntityObservation]],
) -> str | None:
    """Match a ground-truth entity ID (e.g. `red_target_cube`) to a canonical CRDT entity ID."""
    if gt_eid in candidate_ids:
        return gt_eid
    gt_sig = normalize_entity_tokens(gt_eid)
    gt_colors = gt_sig & COLOR_TOKENS
    best_cid = None
    best_score = 0.0
    for cid in sorted(candidate_ids.keys()):
        c_sig = entity_token_signature(cid, candidate_ids[cid])
        if not c_sig:
            continue
        c_colors = c_sig & COLOR_TOKENS
        if gt_colors and c_colors and not (gt_colors & c_colors):
            continue
        inter = gt_sig & c_sig
        if not inter:
            continue
        score = len(inter) / len(gt_sig | c_sig)
        # Boost when both color and noun match
        if gt_colors and (gt_colors & c_colors) and len(inter) >= 2:
            score += 0.35
        if score > best_score and score >= 0.45:
            best_score = score
            best_cid = cid
    return best_cid
