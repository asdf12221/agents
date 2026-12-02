"""Minimal CRDT Shared Board and matched LWW baseline for multi-agent spatial reasoning.

Core CRDT primitives (strictly Commutative, Associative, Idempotent):
  1. Observations (OR-Set): dot-tagged visual facts + tombstones (never overwritten).
  2. Links (Monotonic Lattice): cross-view correspondence / spatial links with status
     `proposed < verified < rejected`.
  3. Queries (Monotonic Lattice): peer information requests with status `open < resolved`.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

LINK_STATUS_RANK = {"proposed": 0, "verified": 1, "rejected": 2}
QUERY_STATUS_RANK = {"open": 0, "resolved": 1}


@dataclass(frozen=True)
class Observation:
    dot: str
    agent: str
    key: str
    desc: str
    loc: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dot": self.dot,
            "agent": self.agent,
            "key": self.key,
            "desc": self.desc,
            "loc": self.loc,
        }


@dataclass(frozen=True)
class Link:
    link_id: str
    dot_a: str
    dot_b: str
    rel: str = "same_as"
    status: str = "proposed"  # proposed | verified | rejected
    by_agent: str = ""

    def canonical_endpoints(self) -> Tuple[str, str]:
        if self.rel == "same_as" and self.dot_b < self.dot_a:
            return (self.dot_b, self.dot_a)
        return (self.dot_a, self.dot_b)

    def to_dict(self) -> Dict[str, Any]:
        a, b = self.canonical_endpoints()
        return {
            "link_id": self.link_id,
            "dot_a": a,
            "dot_b": b,
            "rel": self.rel,
            "status": self.status,
            "by_agent": self.by_agent,
        }


@dataclass(frozen=True)
class Query:
    query_id: str
    from_agent: str
    to_agent: str
    question: str
    status: str = "open"  # open | resolved
    answer: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_id": self.query_id,
            "from_agent": self.from_agent,
            "to_agent": self.to_agent,
            "question": self.question,
            "status": self.status,
            "answer": self.answer,
        }


def make_link_id(dot_a: str, dot_b: str, rel: str) -> str:
    a, b = (dot_b, dot_a) if (rel == "same_as" and dot_b < dot_a) else (dot_a, dot_b)
    return f"L:{rel}:{a}:{b}"


def _join_link(a: Link, b: Link) -> Link:
    ra = LINK_STATUS_RANK.get(a.status, 0)
    rb = LINK_STATUS_RANK.get(b.status, 0)
    if rb > ra:
        return b
    if ra > rb:
        return a
    return max(a, b, key=repr)


def _join_query(a: Query, b: Query) -> Query:
    ra = QUERY_STATUS_RANK.get(a.status, 0)
    rb = QUERY_STATUS_RANK.get(b.status, 0)
    if rb > ra:
        winner_status, winner_ans = b.status, b.answer or a.answer
    elif ra > rb:
        winner_status, winner_ans = a.status, a.answer or b.answer
    else:
        winner_status = a.status
        winner_ans = max(a.answer, b.answer)
    return Query(
        query_id=a.query_id,
        from_agent=min(a.from_agent, b.from_agent),
        to_agent=min(a.to_agent, b.to_agent),
        question=min(a.question, b.question),
        status=winner_status,
        answer=winner_ans,
    )


@dataclass
class CRDTBoard:
    """State-based CRDT shared board guaranteeing Strong Eventual Consistency (ACI)."""

    scene_id: str = "scene_0"
    observations: Dict[str, Observation] = field(default_factory=dict)
    obs_tombstones: Set[str] = field(default_factory=set)
    links: Dict[str, Link] = field(default_factory=dict)
    queries: Dict[str, Query] = field(default_factory=dict)

    def copy(self) -> "CRDTBoard":
        return copy.deepcopy(self)

    def add_observation(self, obs: Observation) -> None:
        existing = self.observations.get(obs.dot)
        self.observations[obs.dot] = obs if existing is None else max(existing, obs, key=repr)

    def retract_observations(self, dots: Iterable[str]) -> None:
        self.obs_tombstones.update(str(d) for d in dots)

    def add_or_update_link(self, link: Link) -> None:
        existing = self.links.get(link.link_id)
        self.links[link.link_id] = link if existing is None else _join_link(existing, link)

    def add_or_update_query(self, q: Query) -> None:
        existing = self.queries.get(q.query_id)
        self.queries[q.query_id] = q if existing is None else _join_query(existing, q)

    def active_observations(self) -> Dict[str, Observation]:
        return {
            dot: obs
            for dot, obs in sorted(self.observations.items())
            if dot not in self.obs_tombstones
        }

    def open_queries(self) -> List[Query]:
        return [q for _, q in sorted(self.queries.items()) if q.status == "open"]

    def proposed_links(self) -> List[Link]:
        return [l for _, l in sorted(self.links.items()) if l.status == "proposed"]

    def needs_followup(self) -> bool:
        return bool(self.open_queries() or self.proposed_links())

    def canonical_dict(self) -> Dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "observations": {d: self.observations[d].to_dict() for d in sorted(self.observations)},
            "obs_tombstones": sorted(self.obs_tombstones),
            "links": {lid: self.links[lid].to_dict() for lid in sorted(self.links)},
            "queries": {qid: self.queries[qid].to_dict() for qid in sorted(self.queries)},
        }

    def state_hash(self) -> str:
        payload = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def render_board(self) -> str:
        return render_shared_board(
            active_obs=self.active_observations(),
            links=list(self.links.values()),
            queries=list(self.queries.values()),
        )


def merge_crdt(a: CRDTBoard, b: CRDTBoard) -> CRDTBoard:
    """Pure, deterministic CRDT join (a ⊔ b). Guaranteed Commutative, Associative, Idempotent."""
    if a.scene_id != b.scene_id:
        raise ValueError(f"Cannot merge different scenes: {a.scene_id} vs {b.scene_id}")
    out = CRDTBoard(scene_id=a.scene_id)
    for dot in sorted(set(a.observations) | set(b.observations)):
        cands = [m[dot] for m in (a.observations, b.observations) if dot in m]
        out.observations[dot] = max(cands, key=repr)
    out.obs_tombstones = set(a.obs_tombstones) | set(b.obs_tombstones)
    for lid in sorted(set(a.links) | set(b.links)):
        if lid in a.links:
            out.add_or_update_link(a.links[lid])
        if lid in b.links:
            out.add_or_update_link(b.links[lid])
    for qid in sorted(set(a.queries) | set(b.queries)):
        if qid in a.queries:
            out.add_or_update_query(a.queries[qid])
        if qid in b.queries:
            out.add_or_update_query(b.queries[qid])
    return out


@dataclass
class LWWBoard:
    """Matched Last-Writer-Wins baseline: overwrites observations by normalized `key` in arrival order."""

    scene_id: str = "scene_0"
    obs_by_key: Dict[str, Observation] = field(default_factory=dict)
    links: Dict[str, Link] = field(default_factory=dict)
    queries: Dict[str, Query] = field(default_factory=dict)
    overwrite_count: int = 0

    def copy(self) -> "LWWBoard":
        return copy.deepcopy(self)

    def add_observation(self, obs: Observation) -> None:
        norm_key = obs.key.strip().lower()
        if norm_key in self.obs_by_key and self.obs_by_key[norm_key].agent != obs.agent:
            self.overwrite_count += 1
        self.obs_by_key[norm_key] = obs

    def retract_observations(self, dots: Iterable[str]) -> None:
        drop = set(str(d) for d in dots)
        self.obs_by_key = {k: v for k, v in self.obs_by_key.items() if v.dot not in drop}

    def add_or_update_link(self, link: Link) -> None:
        self.links[link.link_id] = link

    def add_or_update_query(self, q: Query) -> None:
        self.queries[q.query_id] = q

    def active_observations(self) -> Dict[str, Observation]:
        return {obs.dot: obs for _, obs in sorted(self.obs_by_key.items())}

    def open_queries(self) -> List[Query]:
        return [q for _, q in sorted(self.queries.items()) if q.status == "open"]

    def proposed_links(self) -> List[Link]:
        return [l for _, l in sorted(self.links.items()) if l.status == "proposed"]

    def needs_followup(self) -> bool:
        return bool(self.open_queries() or self.proposed_links())

    def state_hash(self) -> str:
        payload = json.dumps(
            {
                "scene_id": self.scene_id,
                "obs_by_key": {k: self.obs_by_key[k].to_dict() for k in sorted(self.obs_by_key)},
                "links": {lid: self.links[lid].to_dict() for lid in sorted(self.links)},
                "queries": {qid: self.queries[qid].to_dict() for qid in sorted(self.queries)},
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def render_board(self) -> str:
        return render_shared_board(
            active_obs=self.active_observations(),
            links=list(self.links.values()),
            queries=list(self.queries.values()),
        )


def render_shared_board(
    active_obs: Dict[str, Observation],
    links: List[Link],
    queries: List[Query],
) -> str:
    """Render a clean, order-independent board summary for both CRDT and LWW modes."""
    parent: Dict[str, str] = {dot: dot for dot in active_obs}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for lk in sorted(links, key=lambda x: x.link_id):
        if lk.rel == "same_as" and lk.status == "verified" and lk.dot_a in active_obs and lk.dot_b in active_obs:
            ra, rb = find(lk.dot_a), find(lk.dot_b)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

    groups: Dict[str, List[Observation]] = {}
    for dot in sorted(active_obs):
        groups.setdefault(find(dot), []).append(active_obs[dot])

    lines: List[str] = ["SHARED OBSERVATIONS (merged by verified same_as links):"]
    if not groups:
        lines.append("  (none)")
    else:
        for idx, (root, obs_list) in enumerate(sorted(groups.items()), 1):
            if len(obs_list) == 1:
                o = obs_list[0]
                loc_str = f" | loc={o.loc}" if o.loc else ""
                lines.append(f"  #{idx} [{o.dot}] ({o.agent}) {o.key}: {o.desc}{loc_str}")
            else:
                keys = sorted({o.key for o in obs_list})
                parts = "; ".join(
                    f"[{o.dot}]({o.agent}): {o.desc}" + (f" @{o.loc}" if o.loc else "")
                    for o in sorted(obs_list, key=lambda x: x.dot)
                )
                lines.append(f"  #{idx} [SHARED {'/'.join(keys)}] {parts}")

    other_links = [
        lk for lk in sorted(links, key=lambda x: x.link_id)
        if not (lk.rel == "same_as" and lk.status == "verified")
    ]
    if other_links:
        lines.append("")
        lines.append("LINKS:")
        for lk in other_links:
            lines.append(f"  [{lk.status}] {lk.dot_a} --{lk.rel}--> {lk.dot_b}")

    if queries:
        lines.append("")
        lines.append("PEER QUERIES:")
        for q in sorted(queries, key=lambda x: x.query_id):
            if q.status == "resolved":
                lines.append(f"  [{q.query_id} RESOLVED] {q.from_agent}->{q.to_agent}: {q.question} => {q.answer}")
            else:
                lines.append(f"  [{q.query_id} OPEN] {q.from_agent}->{q.to_agent}: {q.question}")

    return "\n".join(lines)
