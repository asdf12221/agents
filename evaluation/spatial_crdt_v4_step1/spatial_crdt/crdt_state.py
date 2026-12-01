"""Formal Conflict-Free Replicated Data Type (CRDT) for 3D multi-agent scene states (v3).

Upgrades from v2:
  - Provenance-tagged `FrameEdge.provenance` (`gt_oracle` | `vggt_geometry` | `landmark_triangulation` | `vlm_guess`).
  - Provenance-tagged `AliasLink` OR-Set for auditable cross-agent landmark correspondences.
  - Abstention-safe `compute_canonical_frame_transforms(verified_only=True)`: refuses to rotate peer
    frames using unverified `vlm_guess` transforms when geometric evidence is absent, explicitly surfacing
    `DISCONNECTED_FRAMES` in `to_python_scene_code()`.

Strictly preserves Commutativity, Associativity, and Idempotence (ACI).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

VERIFIED_POSE_PROVENANCES = {"gt_oracle", "vggt_geometry", "landmark_triangulation"}

BEARING_SECTOR_TO_DEG: Dict[str, float] = {
    "front": 0.0,
    "front_left": 45.0,
    "left": 90.0,
    "back_left": 135.0,
    "back": 180.0,
    "back_right": -135.0,
    "right": -90.0,
    "front_right": -45.0,
}

DEG_TO_BEARING_SECTOR: Tuple[Tuple[float, str], ...] = (
    (0.0, "front"),
    (45.0, "front_left"),
    (90.0, "left"),
    (135.0, "back_left"),
    (180.0, "back"),
    (-135.0, "back_right"),
    (-90.0, "right"),
    (-45.0, "front_right"),
)


def normalize_angle_deg(angle: float) -> float:
    wrapped = (float(angle) + 180.0) % 360.0 - 180.0
    if math.isclose(wrapped, -180.0, abs_tol=1e-9):
        return 180.0
    return round(wrapped, 6)


def bearing_deg_to_sector(angle_deg: float) -> str:
    a = normalize_angle_deg(angle_deg)
    best_sec = "front"
    best_dist = 999.0
    for deg, sec in DEG_TO_BEARING_SECTOR:
        diff = abs(normalize_angle_deg(a - deg))
        if diff < best_dist:
            best_dist = diff
            best_sec = sec
    return best_sec


def xy_to_bearing_sector(x: float, y: float) -> str:
    deg = math.degrees(math.atan2(-x, y))
    return bearing_deg_to_sector(deg)


@dataclass(frozen=True)
class SE2Transform:
    """2D planar rigid transform (x, y in meters, yaw in degrees, CCW positive)."""

    tx: float
    ty: float
    yaw_deg: float

    def compose(self, other: "SE2Transform") -> "SE2Transform":
        rad = math.radians(self.yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        tx = c * other.tx - s * other.ty + self.tx
        ty = s * other.tx + c * other.ty + self.ty
        yaw = normalize_angle_deg(self.yaw_deg + other.yaw_deg)
        return SE2Transform(tx=round(tx, 6), ty=round(ty, 6), yaw_deg=yaw)

    def inverse(self) -> "SE2Transform":
        rad = math.radians(self.yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        tx = -(c * self.tx + s * self.ty)
        ty = s * self.tx - c * self.ty
        return SE2Transform(
            tx=round(tx, 6),
            ty=round(ty, 6),
            yaw_deg=normalize_angle_deg(-self.yaw_deg),
        )

    def transform_point(self, x: float, y: float) -> Tuple[float, float]:
        rad = math.radians(self.yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        return (c * x - s * y + self.tx, s * x + c * y + self.ty)

    def distance_to_identity(self) -> Tuple[float, float]:
        return (math.hypot(self.tx, self.ty), abs(normalize_angle_deg(self.yaw_deg)))

    def to_dict(self) -> Dict[str, float]:
        return {
            "tx": round(float(self.tx), 6),
            "ty": round(float(self.ty), 6),
            "yaw_deg": normalize_angle_deg(self.yaw_deg),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SE2Transform":
        return cls(
            tx=round(float(data.get("tx", 0.0)), 6),
            ty=round(float(data.get("ty", 0.0)), 6),
            yaw_deg=normalize_angle_deg(float(data.get("yaw_deg", 0.0))),
        )


@dataclass(frozen=True)
class EntityObservation:
    dot: str
    agent_id: str
    frame_id: str
    label: str
    position_xy: Optional[Tuple[float, float]] = None
    bearing_sector: Optional[str] = None
    depth_rank: Optional[int] = None
    depth_m: Optional[float] = None
    confidence: float = 0.8
    attributes: Tuple[Tuple[str, str], ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dot": self.dot,
            "agent_id": self.agent_id,
            "frame_id": self.frame_id,
            "label": self.label,
            "position_xy": list(self.position_xy) if self.position_xy is not None else None,
            "bearing_sector": self.bearing_sector,
            "depth_rank": self.depth_rank,
            "depth_m": self.depth_m,
            "confidence": round(float(self.confidence), 6),
            "attributes": dict(self.attributes),
        }


@dataclass
class EntityNode:
    entity_id: str
    observations: Dict[str, EntityObservation] = field(default_factory=dict)
    tombstones: Set[str] = field(default_factory=set)

    @property
    def active_observations(self) -> List[EntityObservation]:
        return [
            self.observations[dot]
            for dot in sorted(self.observations.keys())
            if dot not in self.tombstones
        ]

    @property
    def is_alive(self) -> bool:
        return len(self.active_observations) > 0

    def merge_from(self, other: "EntityNode") -> None:
        for dot, obs in other.observations.items():
            self.observations[dot] = max(self.observations.get(dot, obs), obs, key=repr)
        self.tombstones |= other.tombstones


@dataclass(frozen=True)
class AliasLink:
    """Provenance-tagged cross-view landmark equivalence link."""

    entity_a: str
    entity_b: str
    provenance: str = "vlm_patch"  # vlm_patch | semantic_landmark_match | vggt_3d_match
    confidence: float = 0.8
    evidence: str = ""

    def canonical_pair(self) -> Tuple[str, str]:
        return (self.entity_a, self.entity_b) if self.entity_a < self.entity_b else (self.entity_b, self.entity_a)

    def to_dict(self) -> Dict[str, Any]:
        a, b = self.canonical_pair()
        return {
            "entity_a": a,
            "entity_b": b,
            "provenance": self.provenance,
            "confidence": round(float(self.confidence), 4),
            "evidence": self.evidence,
        }


@dataclass(frozen=True)
class FrameEdge:
    """Dot-tagged SE(2) relative transform with explicit geometric provenance."""

    dot: str
    agent_id: str
    src_frame: str
    dst_frame: str
    transform: SE2Transform
    confidence: float = 0.8
    provenance: str = "vlm_guess"  # gt_oracle | vggt_geometry | landmark_triangulation | vlm_guess

    @property
    def is_verified(self) -> bool:
        return self.provenance in VERIFIED_POSE_PROVENANCES

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dot": self.dot,
            "agent_id": self.agent_id,
            "src_frame": self.src_frame,
            "dst_frame": self.dst_frame,
            "transform": self.transform.to_dict(),
            "confidence": round(float(self.confidence), 6),
            "provenance": self.provenance,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FrameEdge":
        return cls(
            dot=str(data["dot"]),
            agent_id=str(data["agent_id"]),
            src_frame=str(data["src_frame"]),
            dst_frame=str(data["dst_frame"]),
            transform=SE2Transform.from_dict(data["transform"]),
            confidence=round(float(data.get("confidence", 0.8)), 6),
            provenance=str(data.get("provenance", "vlm_guess")),
        )


@dataclass(frozen=True)
class RelationFactor:
    dot: str
    agent_id: str
    frame_id: str
    subject_id: str
    predicate: str
    object_id: str
    confidence: float = 0.8
    value: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dot": self.dot,
            "agent_id": self.agent_id,
            "frame_id": self.frame_id,
            "subject_id": self.subject_id,
            "predicate": self.predicate,
            "object_id": self.object_id,
            "confidence": round(float(self.confidence), 6),
            "value": round(float(self.value), 6) if self.value is not None else None,
        }


@dataclass(frozen=True)
class BlindSpotTask:
    task_id: str
    kind: str
    target_agents: Tuple[str, ...]
    entities: Tuple[str, ...]
    question: str
    priority: float = 1.0
    resolved: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "kind": self.kind,
            "target_agents": list(self.target_agents),
            "entities": list(self.entities),
            "question": self.question,
            "priority": round(float(self.priority), 6),
            "resolved": bool(self.resolved),
        }


class SpatialCRDTState:
    """Join-semilattice state S = (E, F, G, U) with provenance-aware abstention."""

    def __init__(self, scene_id: str = "scene_0", canonical_frame: str = "agent_0") -> None:
        self.scene_id: str = scene_id
        self.canonical_frame: str = canonical_frame
        self.entities: Dict[str, EntityNode] = {}
        self.alias_links: Set[Tuple[str, str]] = set()
        self.alias_records: Dict[Tuple[str, str, str], AliasLink] = {}
        self.frame_edges: Dict[str, FrameEdge] = {}
        self.frame_tombstones: Set[str] = set()
        self.relations: Dict[str, RelationFactor] = {}
        self.relation_tombstones: Set[str] = set()
        self.blind_spots: Dict[str, BlindSpotTask] = {}
        self.resolved_blind_spots: Set[str] = set()
        self.agent_summaries: Dict[str, str] = {}

    def add_entity_observation(self, entity_id: str, obs: EntityObservation) -> None:
        node = self.entities.setdefault(entity_id, EntityNode(entity_id=entity_id))
        node.observations[obs.dot] = obs

    def remove_entity_dots(self, entity_id: str, dots: Iterable[str]) -> None:
        node = self.entities.setdefault(entity_id, EntityNode(entity_id=entity_id))
        node.tombstones.update(str(d) for d in dots)

    def link_alias(self, entity_a: str, entity_b: str, provenance: str = "vlm_patch") -> None:
        if entity_a == entity_b:
            return
        self.add_alias_link(AliasLink(entity_a=entity_a, entity_b=entity_b, provenance=provenance))

    def add_alias_link(self, link: AliasLink) -> None:
        a, b = link.canonical_pair()
        if a == b:
            return
        self.alias_links.add((a, b))
        key = (a, b, link.provenance)
        existing = self.alias_records.get(key)
        if existing is None or (link.confidence, link.evidence or "") > (existing.confidence, existing.evidence or ""):
            self.alias_records[key] = AliasLink(
                entity_a=a,
                entity_b=b,
                provenance=link.provenance,
                confidence=link.confidence,
                evidence=link.evidence,
            )

    def add_frame_edge(self, edge: FrameEdge) -> None:
        self.frame_edges[edge.dot] = edge

    def retract_frame_dots(self, dots: Iterable[str]) -> None:
        self.frame_tombstones.update(str(d) for d in dots)

    def add_relation(self, factor: RelationFactor) -> None:
        self.relations[factor.dot] = factor

    def retract_relation_dots(self, dots: Iterable[str]) -> None:
        self.relation_tombstones.update(str(d) for d in dots)

    def add_agent_summary(self, dot: str, text: str) -> None:
        cleaned = str(text).strip()
        if cleaned:
            self.agent_summaries[dot] = cleaned[:280]

    def active_frame_edges(self, verified_only: bool = False) -> Dict[str, FrameEdge]:
        return {
            dot: edge
            for dot, edge in sorted(self.frame_edges.items())
            if dot not in self.frame_tombstones and (not verified_only or edge.is_verified)
        }

    def active_relations(self) -> Dict[str, RelationFactor]:
        return {
            dot: rel
            for dot, rel in sorted(self.relations.items())
            if dot not in self.relation_tombstones
        }

    def open_blind_spots(self) -> List[BlindSpotTask]:
        return [
            t for tid, t in sorted(self.blind_spots.items())
            if not t.resolved and tid not in self.resolved_blind_spots
        ]

    def add_blind_spot(self, task: BlindSpotTask) -> None:
        existing = self.blind_spots.get(task.task_id)
        if existing is None:
            self.blind_spots[task.task_id] = task
        else:
            merged_resolved = existing.resolved or task.resolved or (task.task_id in self.resolved_blind_spots)
            self.blind_spots[task.task_id] = BlindSpotTask(
                task_id=task.task_id,
                kind=min(existing.kind, task.kind),
                target_agents=tuple(sorted(set(existing.target_agents) | set(task.target_agents))),
                entities=tuple(sorted(set(existing.entities) | set(task.entities))),
                question=min(existing.question, task.question),
                priority=max(existing.priority, task.priority),
                resolved=merged_resolved,
            )
        if task.resolved:
            self.resolved_blind_spots.add(task.task_id)

    def resolve_blind_spot(self, task_id: str) -> None:
        self.resolved_blind_spots.add(task_id)
        if task_id in self.blind_spots:
            t = self.blind_spots[task_id]
            self.blind_spots[task_id] = BlindSpotTask(
                task_id=t.task_id,
                kind=t.kind,
                target_agents=t.target_agents,
                entities=t.entities,
                question=t.question,
                priority=t.priority,
                resolved=True,
            )

    def resolve_entity_id(self, entity_id: str) -> str:
        parent: Dict[str, str] = {}

        def find(x: str) -> str:
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b in sorted(self.alias_links):
            ra, rb = find(a), find(b)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb
        return find(entity_id)

    def canonical_entities(self) -> Dict[str, List[EntityObservation]]:
        grouped: Dict[str, List[EntityObservation]] = {}
        for eid in sorted(self.entities.keys()):
            node = self.entities[eid]
            if not node.is_alive:
                continue
            cid = self.resolve_entity_id(eid)
            grouped.setdefault(cid, []).extend(node.active_observations)
        for cid in grouped:
            grouped[cid].sort(key=lambda o: o.dot)
        return grouped

    def total_active_ops(self) -> int:
        ent_ops = sum(len(v) for v in self.canonical_entities().values())
        return ent_ops + len(self.active_frame_edges()) + len(self.active_relations())

    def fused_frame_edges(self, verified_only: bool = True) -> Dict[Tuple[str, str], Tuple[SE2Transform, float]]:
        """Fuse active FrameEdges per directed pair. Defaults to `verified_only=True` to block VLM yaw guesses."""
        buckets: Dict[Tuple[str, str], List[FrameEdge]] = {}
        for _, edge in self.active_frame_edges(verified_only=verified_only).items():
            buckets.setdefault((edge.src_frame, edge.dst_frame), []).append(edge)

        fused: Dict[Tuple[str, str], Tuple[SE2Transform, float]] = {}
        for pair, edges in sorted(buckets.items()):
            w_sum = sum(max(e.confidence, 1e-3) for e in edges)
            tx = sum(e.transform.tx * max(e.confidence, 1e-3) for e in edges) / w_sum
            ty = sum(e.transform.ty * max(e.confidence, 1e-3) for e in edges) / w_sum
            sin_sum = sum(math.sin(math.radians(e.transform.yaw_deg)) * max(e.confidence, 1e-3) for e in edges)
            cos_sum = sum(math.cos(math.radians(e.transform.yaw_deg)) * max(e.confidence, 1e-3) for e in edges)
            yaw = normalize_angle_deg(math.degrees(math.atan2(sin_sum, cos_sum)))
            avg_conf = min(1.0, w_sum / len(edges))
            fused[pair] = (SE2Transform(tx=round(tx, 6), ty=round(ty, 6), yaw_deg=yaw), round(avg_conf, 6))
        return fused

    def compute_canonical_frame_transforms(self, verified_only: bool = True) -> Dict[str, SE2Transform]:
        fused = self.fused_frame_edges(verified_only=verified_only)
        adj: Dict[str, List[Tuple[str, SE2Transform, float]]] = {}
        for (src, dst), (tf, conf) in fused.items():
            adj.setdefault(src, []).append((dst, tf, conf))
            adj.setdefault(dst, []).append((src, tf.inverse(), conf))

        best_cost: Dict[str, float] = {self.canonical_frame: 0.0}
        best_tf: Dict[str, SE2Transform] = {self.canonical_frame: SE2Transform(0.0, 0.0, 0.0)}
        frames = set(adj.keys()) | {self.canonical_frame}
        for _ in range(len(frames)):
            updated = False
            for u in sorted(frames):
                for v, tf_u_to_v, conf in sorted(adj.get(u, []), key=lambda x: x[0]):
                    if v in best_cost:
                        step_cost = -math.log(max(conf, 1e-4))
                        cand_cost = best_cost[v] + step_cost
                        if u not in best_cost or cand_cost < best_cost[u] - 1e-9:
                            best_cost[u] = cand_cost
                            best_tf[u] = best_tf[v].compose(tf_u_to_v)
                            updated = True
            if not updated:
                break
        return best_tf

    def canonical_entity_positions(self, verified_only: bool = True) -> Dict[str, Tuple[float, float]]:
        frame_tfs = self.compute_canonical_frame_transforms(verified_only=verified_only)
        grouped = self.canonical_entities()
        positions: Dict[str, Tuple[float, float]] = {}
        for cid, obs_list in sorted(grouped.items()):
            weighted_pts: List[Tuple[float, float, float]] = []
            for obs in obs_list:
                if obs.position_xy is None:
                    continue
                tf = frame_tfs.get(obs.frame_id)
                if tf is None:
                    continue
                gx, gy = tf.transform_point(obs.position_xy[0], obs.position_xy[1])
                weighted_pts.append((gx, gy, max(obs.confidence, 1e-3)))
            if weighted_pts:
                w_tot = sum(w for _, _, w in weighted_pts)
                mx = sum(x * w for x, _, w in weighted_pts) / w_tot
                my = sum(y * w for _, y, w in weighted_pts) / w_tot
                positions[cid] = (round(mx, 4), round(my, 4))
        return positions

    def canonical_entity_bearings(self, verified_only: bool = True) -> Dict[str, Tuple[str, Optional[float]]]:
        frame_tfs = self.compute_canonical_frame_transforms(verified_only=verified_only)
        grouped = self.canonical_entities()
        out: Dict[str, Tuple[str, Optional[float]]] = {}
        for cid, obs_list in sorted(grouped.items()):
            sin_s, cos_s, w_s = 0.0, 0.0, 0.0
            dr_sum, dr_w = 0.0, 0.0
            for obs in obs_list:
                tf = frame_tfs.get(obs.frame_id)
                if tf is None:
                    continue
                # A ray and an ordinal rank do not identify a point under camera translation.
                if obs.position_xy is not None:
                    gx, gy = tf.transform_point(*obs.position_xy)
                    sec = xy_to_bearing_sector(gx, gy)
                    canon_deg = BEARING_SECTOR_TO_DEG[sec]
                elif obs.frame_id == self.canonical_frame and obs.bearing_sector in BEARING_SECTOR_TO_DEG:
                    canon_deg = BEARING_SECTOR_TO_DEG[obs.bearing_sector]
                else:
                    continue
                w = max(obs.confidence, 1e-3)
                sin_s += math.sin(math.radians(canon_deg)) * w
                cos_s += math.cos(math.radians(canon_deg)) * w
                w_s += w
                if obs.frame_id == self.canonical_frame and obs.depth_rank is not None:
                    dr_sum += float(obs.depth_rank) * w
                    dr_w += w
            if w_s > 0:
                mean_deg = math.degrees(math.atan2(sin_s, cos_s))
                mean_dr = round(dr_sum / dr_w, 2) if dr_w > 0 else None
                out[cid] = (bearing_deg_to_sector(mean_deg), mean_dr)
        return out

    def merge(self, other: "SpatialCRDTState") -> "SpatialCRDTState":
        return merge_states(self, other)

    def copy(self) -> "SpatialCRDTState":
        return copy.deepcopy(self)

    def canonical_dict(self) -> Dict[str, Any]:
        entities_out = {}
        for eid in sorted(self.entities.keys()):
            node = self.entities[eid]
            entities_out[eid] = {
                "observations": {
                    dot: node.observations[dot].to_dict()
                    for dot in sorted(node.observations.keys())
                },
                "tombstones": sorted(node.tombstones),
            }
        return {
            "scene_id": self.scene_id,
            "canonical_frame": self.canonical_frame,
            "entities": entities_out,
            "alias_links": [list(p) for p in sorted(self.alias_links)],
            "alias_records": [
                self.alias_records[k].to_dict() for k in sorted(self.alias_records.keys())
            ],
            "frame_edges": {
                dot: self.frame_edges[dot].to_dict()
                for dot in sorted(self.frame_edges.keys())
            },
            "frame_tombstones": sorted(self.frame_tombstones),
            "relations": {
                dot: self.relations[dot].to_dict()
                for dot in sorted(self.relations.keys())
            },
            "relation_tombstones": sorted(self.relation_tombstones),
            "blind_spots": {
                tid: self.blind_spots[tid].to_dict()
                for tid in sorted(self.blind_spots.keys())
            },
            "resolved_blind_spots": sorted(self.resolved_blind_spots),
            "agent_summaries": {
                dot: self.agent_summaries[dot]
                for dot in sorted(self.agent_summaries.keys())
            },
        }

    def state_hash(self) -> str:
        payload = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_python_scene_code(self, verified_only: bool = True, expected_agents: Iterable[str] = ()) -> str:
        frame_tfs = self.compute_canonical_frame_transforms(verified_only=verified_only)
        disconnected = sorted(a for a in set(expected_agents) if a not in frame_tfs)
        lines = [
            f"# SpatialCRDT v3 Executable Scene State (scene_id={self.scene_id!r})",
            f"CANONICAL_FRAME = {self.canonical_frame!r}",
            f"VERIFIED_CONNECTED_FRAMES = {sorted(frame_tfs.keys())!r}",
            f"DISCONNECTED_FRAMES_ABSTAINED = {disconnected!r}",
            "",
            "ENTITIES = {",
        ]
        canon_pos = self.canonical_entity_positions(verified_only=verified_only)
        canon_bear = self.canonical_entity_bearings(verified_only=verified_only)
        for cid, obs_list in sorted(self.canonical_entities().items()):
            labels = sorted({o.label for o in obs_list})
            seen_by = sorted({o.agent_id for o in obs_list})
            local_cues = {
                o.agent_id: {"bearing": o.bearing_sector, "depth_rank": o.depth_rank, "xy": o.position_xy}
                for o in obs_list
            }
            lines.append(
                f"    {cid!r}: {{'labels': {labels!r}, 'seen_by': {seen_by!r}, "
                f"'canonical_xy': {canon_pos.get(cid)!r}, 'canonical_bearing_depth': {canon_bear.get(cid)!r}, "
                f"'local_obs': {local_cues!r}}},"
            )
        lines.append("}")
        lines.append("")
        lines.append("# VGGT translations have arbitrary scale; local_xy and metric positions are not on that scale.")
        lines.append("# Ordinal depth ranks and image bearings are local to the observer.")
        lines.append("VERIFIED_FRAME_TRANSFORMS = {")
        for fid, tf in sorted(frame_tfs.items()):
            lines.append(f"    {fid!r}: {{'tx': {tf.tx}, 'ty': {tf.ty}, 'yaw_deg': {tf.yaw_deg}}},")
        lines.append("}")
        if self.alias_records:
            lines.append("")
            lines.append("SHARED_LANDMARK_LINKS = [")
            for k in sorted(self.alias_records.keys()):
                rec = self.alias_records[k]
                lines.append(f"    {rec.to_dict()!r},")
            lines.append("]")
        lines.append("")
        lines.append("RELATIONS = [")
        for dot, r in self.active_relations().items():
            sub = self.resolve_entity_id(r.subject_id)
            obj = self.resolve_entity_id(r.object_id)
            lines.append(
                f"    ({sub!r}, {r.predicate!r}, {obj!r}, {{'dot': {dot!r}, 'frame': {r.frame_id!r}, 'agent': {r.agent_id!r}, 'conf': {r.confidence}, 'val': {r.value!r}}}),"
            )
        lines.append("]")
        if self.agent_summaries:
            lines.append("")
            lines.append("AGENT_VIEW_SUMMARIES = {")
            for dot in sorted(self.agent_summaries.keys()):
                lines.append(f"    {dot!r}: {self.agent_summaries[dot]!r},")
            lines.append("}")
        open_bs = self.open_blind_spots()
        if open_bs:
            lines.append("")
            lines.append("OPEN_BLIND_SPOTS = [")
            for t in open_bs:
                lines.append(f"    {t.to_dict()!r},")
            lines.append("]")
        return "\n".join(lines)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpatialCRDTState):
            return False
        return self.state_hash() == other.state_hash()


def merge_states(a: SpatialCRDTState, b: SpatialCRDTState) -> SpatialCRDTState:
    """Pure, deterministic CRDT join (a ⊔ b). Guaranteed Commutative, Associative, Idempotent."""
    if (a.scene_id, a.canonical_frame) != (b.scene_id, b.canonical_frame):
        raise ValueError("Cannot join different scenes or canonical frames")
    merged = SpatialCRDTState(scene_id=a.scene_id, canonical_frame=a.canonical_frame)
    all_eids = sorted(set(a.entities.keys()) | set(b.entities.keys()))
    for eid in all_eids:
        node = EntityNode(entity_id=eid)
        if eid in a.entities:
            node.merge_from(a.entities[eid])
        if eid in b.entities:
            node.merge_from(b.entities[eid])
        merged.entities[eid] = node

    merged.alias_links = set(a.alias_links) | set(b.alias_links)
    for rec in list(a.alias_records.values()) + list(b.alias_records.values()):
        merged.add_alias_link(rec)

    for dot in sorted(set(a.frame_edges.keys()) | set(b.frame_edges.keys())):
        merged.frame_edges[dot] = max((m[dot] for m in (a.frame_edges, b.frame_edges) if dot in m), key=repr)
    merged.frame_tombstones = set(a.frame_tombstones) | set(b.frame_tombstones)

    for dot in sorted(set(a.relations.keys()) | set(b.relations.keys())):
        merged.relations[dot] = max((m[dot] for m in (a.relations, b.relations) if dot in m), key=repr)
    merged.relation_tombstones = set(a.relation_tombstones) | set(b.relation_tombstones)

    for dot in sorted(set(a.agent_summaries.keys()) | set(b.agent_summaries.keys())):
        merged.agent_summaries[dot] = max((m[dot] for m in (a.agent_summaries, b.agent_summaries) if dot in m), key=repr)

    merged.resolved_blind_spots = set(a.resolved_blind_spots) | set(b.resolved_blind_spots)
    for tid in sorted(set(a.blind_spots.keys()) | set(b.blind_spots.keys())):
        if tid in a.blind_spots:
            merged.add_blind_spot(a.blind_spots[tid])
        if tid in b.blind_spots:
            merged.add_blind_spot(b.blind_spots[tid])
        if tid in merged.resolved_blind_spots:
            merged.resolve_blind_spot(tid)

    return merged
