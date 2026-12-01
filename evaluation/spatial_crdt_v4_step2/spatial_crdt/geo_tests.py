"""Abstention-Safe 4-State Geometric Unit Tests for SpatialCRDT v3.

Key v3 Scientific Fix (from v2 MaRiO 200 + Rendered-GT 40 audit):
  - Never force disconnected agent frames to emit a guessed VLM camera yaw just to pass audit!
  - Explicit 4-state `status`:
      * "PASSED": All expected frames have verified poses AND 0 geometric conflicts.
      * "DISCONNECTED_ABSTAIN": Valid local evidence exists, >=1 frame lacks verified extrinsics,
                                and 0 geometric conflicts. Keeps disconnected frames safely unrotated
                                without triggering blind yaw-guess repair!
      * "INSUFFICIENT_EVIDENCE": Empty state (0 entities and 0 relations).
      * "FAILED_CONFLICT": Real geometric contradiction on verified frames or within-frame relations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .crdt_state import BlindSpotTask, SpatialCRDTState
from .patches import make_short_task_id

OPPOSITE_PREDICATES = {
    "left_of": "right_of",
    "right_of": "left_of",
    "in_front_of": "behind",
    "behind": "in_front_of",
    "above": "below",
    "below": "above",
}


@dataclass
class GeometricTestResult:
    name: str
    passed: bool
    insufficient_evidence: bool = False
    disconnected_abstain: bool = False
    violations: List[str] = field(default_factory=list)
    emitted_tasks: List[BlindSpotTask] = field(default_factory=list)


@dataclass
class GeometricAuditReport:
    results: List[GeometricTestResult]

    @property
    def has_conflicts(self) -> bool:
        return any(
            (not r.passed) and (not r.insufficient_evidence) and (not r.disconnected_abstain)
            for r in self.results
        )

    @property
    def is_insufficient_evidence(self) -> bool:
        return any(r.insufficient_evidence for r in self.results)

    @property
    def is_disconnected_abstain(self) -> bool:
        return any(r.disconnected_abstain for r in self.results)

    @property
    def status(self) -> str:
        """4-state audit outcome: FAILED_CONFLICT | INSUFFICIENT_EVIDENCE | DISCONNECTED_ABSTAIN | PASSED."""
        if self.has_conflicts:
            return "FAILED_CONFLICT"
        if self.is_insufficient_evidence:
            return "INSUFFICIENT_EVIDENCE"
        if self.is_disconnected_abstain:
            return "DISCONNECTED_ABSTAIN"
        return "PASSED"

    @property
    def all_passed(self) -> bool:
        return self.status == "PASSED"

    @property
    def should_trigger_repair(self) -> bool:
        """Only trigger repair on real geometric conflicts or empty state — NEVER on DISCONNECTED_ABSTAIN."""
        return self.status in ("FAILED_CONFLICT", "INSUFFICIENT_EVIDENCE")

    @property
    def num_violations(self) -> int:
        return sum(
            len(r.violations)
            for r in self.results
            if not r.insufficient_evidence and not r.disconnected_abstain
        )

    @property
    def blind_spot_tasks(self) -> List[BlindSpotTask]:
        tasks: List[BlindSpotTask] = []
        for r in self.results:
            tasks.extend(r.emitted_tasks)
        return tasks

    def summary_dict(self) -> Dict[str, object]:
        return {
            "status": self.status,
            "all_passed": self.all_passed,
            "should_trigger_repair": self.should_trigger_repair,
            "num_violations": self.num_violations,
            "tests": {
                r.name: {
                    "passed": r.passed,
                    "insufficient_evidence": r.insufficient_evidence,
                    "disconnected_abstain": r.disconnected_abstain,
                    "violations": r.violations,
                    "num_tasks": len(r.emitted_tasks),
                }
                for r in self.results
            },
        }


def test_evidence_coverage(
    state: SpatialCRDTState,
    expected_agents: Sequence[str] = (),
    verified_only: bool = True,
) -> GeometricTestResult:
    """Unit Test 0: Separate empty state (INSUFFICIENT_EVIDENCE) from uncalibrated frames (DISCONNECTED_ABSTAIN)."""
    canon_entities = state.canonical_entities()
    active_rels = state.active_relations()
    frame_tfs = state.compute_canonical_frame_transforms(verified_only=verified_only)

    if len(canon_entities) == 0 and len(active_rels) == 0:
        targets = tuple(sorted(expected_agents)) if expected_agents else (state.canonical_frame,)
        return GeometricTestResult(
            name="evidence_coverage",
            passed=False,
            insufficient_evidence=True,
            violations=["Empty CRDT state: 0 entities and 0 relations parsed."],
            emitted_tasks=[
                BlindSpotTask(
                    task_id="cov:empty_state",
                    kind="insufficient_evidence",
                    target_agents=targets,
                    entities=(),
                    question="No structured entities or relations were extracted. Emit a compact JSON patch with key landmarks.",
                    priority=1.0,
                )
            ],
        )

    disconnected = [a for a in expected_agents if a not in frame_tfs]
    if disconnected:
        # Abstain cleanly — DO NOT emit a task forcing VLM to guess yaw!
        return GeometricTestResult(
            name="evidence_coverage",
            passed=False,
            disconnected_abstain=True,
            violations=[f"Frames abstained (no verified extrinsics to {state.canonical_frame}): {disconnected}"],
            emitted_tasks=[],
        )

    return GeometricTestResult(name="evidence_coverage", passed=True)


def test_frame_cycle_consistency(
    state: SpatialCRDTState,
    trans_tol_m: float = 0.75,
    yaw_tol_deg: float = 20.0,
    yaw_only: bool = False,
    verified_only: bool = True,
) -> GeometricTestResult:
    """Unit Test 1: Check 2-cycles & 3-cycles over active (verified) frame edges."""
    fused = state.fused_frame_edges(verified_only=verified_only)
    violations: List[str] = []
    tasks: List[BlindSpotTask] = []

    checked_pairs: Set[Tuple[str, str]] = set()
    for (u, v), (tf_uv, _) in sorted(fused.items()):
        pair = (u, v) if u < v else (v, u)
        if pair in checked_pairs or (v, u) not in fused:
            continue
        checked_pairs.add(pair)
        tf_vu, _ = fused[(v, u)]
        loop = tf_uv.compose(tf_vu)
        t_err, a_err = loop.distance_to_identity()
        failed = (a_err > yaw_tol_deg) if yaw_only else (t_err > trans_tol_m or a_err > yaw_tol_deg)
        if failed:
            violations.append(f"2-cycle mismatch ({u}<->{v}): trans_err={t_err:.2f}m, yaw_err={a_err:.1f}deg")
            tasks.append(
                BlindSpotTask(
                    task_id=f"cycle2:{pair[0]}:{pair[1]}",
                    kind="cycle_conflict",
                    target_agents=pair,
                    entities=(),
                    question=f"Coordinate frame mismatch between {pair[0]} and {pair[1]} (yaw_err={a_err:.1f}deg). Re-verify shared landmarks.",
                    priority=1.0,
                )
            )

    frames = sorted({f for pair in fused.keys() for f in pair})
    for i, a in enumerate(frames):
        for j in range(i + 1, len(frames)):
            b = frames[j]
            for k in range(j + 1, len(frames)):
                c = frames[k]
                if (a, b) in fused and (b, c) in fused and (c, a) in fused:
                    loop = fused[(c, a)][0].compose(fused[(b, c)][0]).compose(fused[(a, b)][0])
                    t_err, a_err = loop.distance_to_identity()
                    failed = (a_err > yaw_tol_deg) if yaw_only else (t_err > trans_tol_m or a_err > yaw_tol_deg)
                    if failed:
                        violations.append(f"3-cycle mismatch ({a}->{b}->{c}->{a}): trans_err={t_err:.2f}m, yaw_err={a_err:.1f}deg")
                        tasks.append(
                            BlindSpotTask(
                                task_id=f"cycle3:{a}:{b}:{c}",
                                kind="cycle_conflict",
                                target_agents=(a, b, c),
                                entities=(),
                                question=f"3-agent loop closure failed for ({a}, {b}, {c}). Re-check shared landmarks.",
                                priority=1.0,
                            )
                        )

    return GeometricTestResult(
        name="frame_cycle_consistency",
        passed=len(violations) == 0,
        violations=violations,
        emitted_tasks=tasks,
    )


def _rotate_planar_predicate(pred: str, yaw_deg: float) -> Optional[str]:
    local_vecs = {
        "right_of": (1.0, 0.0),
        "left_of": (-1.0, 0.0),
        "in_front_of": (0.0, 1.0),
        "behind": (0.0, -1.0),
    }
    if pred in ("above", "below"):
        return pred
    if pred not in local_vecs:
        return None
    vx, vy = local_vecs[pred]
    rad = math.radians(yaw_deg)
    cx = math.cos(rad) * vx - math.sin(rad) * vy
    cy = math.sin(rad) * vx + math.cos(rad) * vy
    if abs(cx) >= abs(cy) and abs(cx) >= math.cos(math.radians(35.0)):
        return "right_of" if cx > 0 else "left_of"
    if abs(cy) > abs(cx) and abs(cy) >= math.cos(math.radians(35.0)):
        return "in_front_of" if cy > 0 else "behind"
    return None


def test_relational_consistency(state: SpatialCRDTState, verified_only: bool = True) -> GeometricTestResult:
    """Unit Test 2: Check antisymmetry & transitivity ONLY across verified-connected frames."""
    frame_tfs = state.compute_canonical_frame_transforms(verified_only=verified_only)
    violations: List[str] = []
    tasks: List[BlindSpotTask] = []

    claims_by_scope: Dict[str, Dict] = {}
    canon_claims: Dict[Tuple[str, str], Dict[str, List[Tuple[str, float]]]] = {}
    for dot, r in state.active_relations().items():
        if r.predicate not in OPPOSITE_PREDICATES:
            continue
        sub = state.resolve_entity_id(r.subject_id)
        obj = state.resolve_entity_id(r.object_id)
        if sub == obj:
            continue
        tf = frame_tfs.get(r.frame_id)
        local = claims_by_scope.setdefault(r.frame_id, {})
        for bucket, pred in [(local, r.predicate)] + (
            [(canon_claims, _rotate_planar_predicate(r.predicate, tf.yaw_deg))]
            if tf is not None and abs(tf.yaw_deg / 90 - round(tf.yaw_deg / 90)) < 1e-6 else []
        ):
            if pred is None:
                continue
            bucket.setdefault((sub, obj), {}).setdefault(pred, []).append((r.agent_id, r.confidence, dot))
            opp = OPPOSITE_PREDICATES[pred]
            bucket.setdefault((obj, sub), {}).setdefault(opp, []).append((r.agent_id, r.confidence, dot))

    for scope, claims in [*sorted(claims_by_scope.items()), ("team", canon_claims)]:
        seen_conflicts: Set[Tuple[str, str, str]] = set()
        for (sub, obj), pred_map in sorted(claims.items()):
            for pred, opp in (("left_of", "right_of"), ("in_front_of", "behind"), ("above", "below")):
                if pred in pred_map and opp in pred_map:
                    key = (min(sub, obj), max(sub, obj), pred)
                    if key in seen_conflicts:
                        continue
                    seen_conflicts.add(key)
                    agents_involved = tuple(sorted({a for a, _, _ in pred_map[pred]} | {a for a, _, _ in pred_map[opp]}))
                    conflict_dots = sorted({d for _, _, d in pred_map[pred]} | {d for _, _, d in pred_map[opp]})
                    violations.append(f"Relational contradiction on ({sub}, {obj}): both {pred} and {opp} (dots={conflict_dots})")
                    tasks.append(
                        BlindSpotTask(
                            task_id=make_short_task_id("rel", scope, key[0], key[1], pred),
                            kind="relation_conflict",
                            target_agents=agents_involved,
                            entities=(key[0], key[1]),
                            question=(
                                f"Conflicting relation between {sub} and {obj} ({pred} vs {opp}); "
                                f"conflicting_dots={conflict_dots}. Re-verify and retract the wrong dot(s) via supersedes_dots/rep or retract_relation_dots."
                            ),
                            priority=0.95,
                        )
                    )

        for pred in ("left_of", "in_front_of", "above"):
            edges: Dict[str, Set[str]] = {}
            edge_agents: Dict[Tuple[str, str], Set[str]] = {}
            edge_dots: Dict[Tuple[str, str], Set[str]] = {}
            for (u, v), pred_map in claims.items():
                if pred in pred_map and OPPOSITE_PREDICATES[pred] not in pred_map:
                    edges.setdefault(u, set()).add(v)
                    edge_agents[(u, v)] = {a for a, _, _ in pred_map[pred]}
                    edge_dots[(u, v)] = {d for _, _, d in pred_map[pred]}
            for a in sorted(edges.keys()):
                for b in sorted(edges.get(a, ())):
                    for c in sorted(edges.get(b, ())):
                        if a in edges.get(c, ()):
                            cyc = tuple(sorted((a, b, c)))
                            tid = make_short_task_id("trn", scope, pred, cyc[0], cyc[1], cyc[2])
                            if any(t.task_id == tid for t in tasks):
                                continue
                            involved = tuple(
                                sorted(
                                    edge_agents.get((a, b), set())
                                    | edge_agents.get((b, c), set())
                                    | edge_agents.get((c, a), set())
                                )
                            )
                            violations.append(f"Transitivity cycle for {pred}: {a}->{b}->{c}->{a}")
                            tasks.append(
                                BlindSpotTask(
                                    task_id=tid,
                                    kind="relation_conflict",
                                    target_agents=involved,
                                    entities=cyc,
                                    question=(
                                f"Cyclic {pred} ordering among {cyc}; "
                                f"conflicting_dots={sorted(edge_dots.get((a, b), set()) | edge_dots.get((b, c), set()) | edge_dots.get((c, a), set()))}. "
                                f"Retract the wrong dot(s) via supersedes_dots/rep or retract_relation_dots."
                            ),
                                    priority=0.9,
                                )
                            )

    return GeometricTestResult(
        name="relational_consistency",
        passed=len(violations) == 0,
        violations=violations,
        emitted_tasks=tasks,
    )


def test_metric_and_depth_consistency(state: SpatialCRDTState, slack_m: float = 0.5) -> GeometricTestResult:
    """Unit Test 3: Metric triangle inequality + same-frame `closer_than` acyclicity."""
    violations: List[str] = []
    tasks: List[BlindSpotTask] = []

    dists: Dict[Tuple[str, str], List[Tuple[float, str]]] = {}
    # Scope `closer_than` per frame_id! (A can be closer than B from agent_0 while B is closer than A from agent_1!)
    closer_by_frame: Dict[str, Dict[str, Set[str]]] = {}
    closer_agents: Dict[Tuple[str, str, str], Set[str]] = {}
    closer_dots: Dict[Tuple[str, str, str], Set[str]] = {}

    for dot, r in state.active_relations().items():
        u = state.resolve_entity_id(r.subject_id)
        v = state.resolve_entity_id(r.object_id)
        if u == v:
            continue
        if r.predicate == "distance_m" and r.value is not None and r.value >= 0:
            pair = (u, v) if u < v else (v, u)
            dists.setdefault(pair, []).append((float(r.value), r.agent_id))
        elif r.predicate == "closer_than":
            closer_by_frame.setdefault(r.frame_id, {}).setdefault(u, set()).add(v)
            closer_agents.setdefault((r.frame_id, u, v), set()).add(r.agent_id)
            closer_dots.setdefault((r.frame_id, u, v), set()).add(dot)

    mean_d = {p: sum(v for v, _ in vals) / len(vals) for p, vals in dists.items()}
    nodes = sorted({x for p in mean_d.keys() for x in p})
    for i, a in enumerate(nodes):
        for j in range(i + 1, len(nodes)):
            b = nodes[j]
            for k in range(j + 1, len(nodes)):
                c = nodes[k]
                p_ab, p_bc, p_ac = (a, b), (b, c), (a, c)
                if p_ab in mean_d and p_bc in mean_d and p_ac in mean_d:
                    dab, dbc, dac = mean_d[p_ab], mean_d[p_bc], mean_d[p_ac]
                    longest = max(dab, dbc, dac)
                    others = dab + dbc + dac - longest
                    if longest > others + slack_m:
                        agents = tuple(
                            sorted(
                                {ag for _, ag in dists[p_ab]}
                                | {ag for _, ag in dists[p_bc]}
                                | {ag for _, ag in dists[p_ac]}
                            )
                        )
                        violations.append(f"Triangle inequality violated for ({a},{b},{c})")
                        tasks.append(
                            BlindSpotTask(
                                task_id=f"triangle:{a}:{b}:{c}",
                                kind="triangle_conflict",
                                target_agents=agents,
                                entities=(a, b, c),
                                question=f"Distance estimates among {a}, {b}, {c} violate triangle inequality.",
                                priority=0.85,
                            )
                        )

    for fid, edges in sorted(closer_by_frame.items()):
        seen_2cyc: Set[Tuple[str, str]] = set()
        for u, vs in sorted(edges.items()):
            for v in sorted(vs):
                if u in edges.get(v, set()):
                    pair = (min(u, v), max(u, v))
                    if pair in seen_2cyc:
                        continue
                    seen_2cyc.add(pair)
                    agents = tuple(sorted(closer_agents.get((fid, u, v), set()) | closer_agents.get((fid, v, u), set())))
                    violations.append(f"Within-frame depth contradiction in {fid}: {u} <-> {v}")
                    tasks.append(
                        BlindSpotTask(
                            task_id=make_short_task_id("dep", fid, pair[0], pair[1]),
                            kind="depth_conflict",
                            target_agents=agents,
                            entities=pair,
                            question=(
                                f"Within-frame depth contradiction in {fid} between {pair[0]} and {pair[1]}; "
                                f"conflicting_dots={sorted(closer_dots.get((fid, u, v), set()) | closer_dots.get((fid, v, u), set()))}. "
                                f"Retract the wrong dot(s) via supersedes_dots/rep or retract_relation_dots."
                            ),
                            priority=0.85,
                        )
                    )

    return GeometricTestResult(
        name="metric_and_depth_consistency",
        passed=len(violations) == 0,
        violations=violations,
        emitted_tasks=tasks,
    )


def test_visibility_and_occlusion(
    state: SpatialCRDTState,
    ray_width_m: float = 0.35,
    verified_only: bool = True,
) -> GeometricTestResult:
    """Unit Test 4: Occlusion & visibility consistency over verified frames."""
    frame_tfs = state.compute_canonical_frame_transforms(verified_only=verified_only)
    ent_pos = state.canonical_entity_positions(verified_only=verified_only)
    violations: List[str] = []
    tasks: List[BlindSpotTask] = []

    all_agents = sorted(frame_tfs.keys())
    cam_pos = {fid: tf.transform_point(0.0, 0.0) for fid, tf in frame_tfs.items()}

    for _, r in state.active_relations().items():
        if r.predicate not in ("occludes", "visible_from"):
            continue
        sub = state.resolve_entity_id(r.subject_id)
        obj = state.resolve_entity_id(r.object_id)
        if r.predicate == "occludes" and r.agent_id in cam_pos:
            seen_by = {o.agent_id for o in state.canonical_entities().get(obj, [])}
            unobstructed_peers = tuple(sorted(a for a in all_agents if a != r.agent_id))
            if len(seen_by) == 0 and unobstructed_peers:
                violations.append(f"Entity {obj} occluded by {sub} from {r.agent_id} with no peer observation yet")
                tasks.append(
                    BlindSpotTask(
                        task_id=make_short_task_id("voc", r.agent_id, sub, obj),
                        kind="occlusion_query",
                        target_agents=unobstructed_peers,
                        entities=tuple(sorted((sub, obj))),
                        question=f"{obj} is occluded behind {sub} from {r.agent_id}. Can {unobstructed_peers} locate {obj}?",
                        priority=0.9,
                    )
                )
        elif r.predicate == "visible_from" and sub in ent_pos and r.agent_id in cam_pos:
            cx, cy = cam_pos[r.agent_id]
            tx, ty = ent_pos[sub]
            dx, dy = tx - cx, ty - cy
            seg_len = math.hypot(dx, dy)
            if seg_len < 1e-3:
                continue
            for other_id, (ox, oy) in sorted(ent_pos.items()):
                if other_id == sub:
                    continue
                proj = ((ox - cx) * dx + (oy - cy) * dy) / (seg_len * seg_len)
                if 0.1 < proj < 0.9:
                    px, py = cx + proj * dx, cy + proj * dy
                    perp = math.hypot(ox - px, oy - py)
                    if perp < ray_width_m:
                        violations.append(f"Visibility conflict: {other_id} blocks {r.agent_id}'s line-of-sight to {sub}")
                        peers = tuple(sorted(a for a in all_agents if a != r.agent_id)) or (r.agent_id,)
                        tasks.append(
                            BlindSpotTask(
                                task_id=make_short_task_id("vry", r.agent_id, other_id, sub),
                                kind="occlusion_query",
                                target_agents=peers,
                                entities=tuple(sorted((other_id, sub))),
                                question=f"Ray check flags {other_id} blocking {r.agent_id}'s view of {sub}. Confirm positions.",
                                priority=0.85,
                            )
                        )

    return GeometricTestResult(
        name="visibility_and_occlusion",
        passed=len(violations) == 0,
        violations=violations,
        emitted_tasks=tasks,
    )


def run_geometric_unit_tests(
    state: SpatialCRDTState,
    expected_agents: Sequence[str] = (),
    schema_mode: str = "discrete_bearing",
    verified_only: bool = True,
    trans_tol_m: float = 0.75,
    yaw_tol_deg: float = 20.0,
    triangle_slack_m: float = 0.5,
    ray_width_m: float = 0.35,
) -> GeometricAuditReport:
    results = [
        test_evidence_coverage(state, expected_agents=expected_agents, verified_only=verified_only),
        test_frame_cycle_consistency(
            state,
            trans_tol_m=trans_tol_m,
            yaw_tol_deg=yaw_tol_deg,
            yaw_only=(schema_mode == "discrete_bearing"),
            verified_only=verified_only,
        ),
        test_relational_consistency(state, verified_only=verified_only),
        test_metric_and_depth_consistency(state, slack_m=triangle_slack_m),
        test_visibility_and_occlusion(state, ray_width_m=ray_width_m, verified_only=verified_only),
    ]
    return GeometricAuditReport(results=results)
