"""Task-agnostic compact JSON Patch protocol for Board-CRDT and Board-LWW."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

from board import CRDTBoard, Link, LWWBoard, Observation, Query, make_link_id

ALLOWED_RELS = ["same_as", "left_of", "right_of", "in_front_of", "behind", "near", "closer_than"]
ALLOWED_LINK_STATUSES = ["proposed", "verified", "rejected"]

BOARD_ROUND0_SYSTEM_PROMPT = """You are a collaborative spatial reasoning agent viewing ONLY your own egocentric image.
Output ONLY a compact JSON object: {"ops": [1..5 ops]}.
Allowed ops (general-purpose, use ONLY what helps answer the question):
- {"op":"obs","key":"short_obj_name","desc":"color/material/distinctive detail","loc":"front|left|right|back|near|far"}
- {"op":"link","a":"dot_id_1","b":"dot_id_2","rel":"same_as|left_of|right_of|in_front_of|behind|near|closer_than","st":"proposed|verified|rejected"}
- {"op":"ask","to":"helper|answerer","q":"1 short concrete question for your partner"}
Keep descriptions concise and factual. Do not guess what you cannot see."""

BOARD_ROUND1_SYSTEM_PROMPT = """You are reviewing a shared board built with your partner. You still see ONLY your own image.
Output ONLY a compact JSON object: {"ops": [0..4 ops]}.
Allowed ops:
- {"op":"obs","key":"short_obj_name","desc":"concise visual fact","loc":"front|left|right|back|near|far"}
- {"op":"link","a":"dot_id_1","b":"dot_id_2","rel":"same_as|left_of|right_of|in_front_of|behind|near|closer_than","st":"verified|rejected"}
- {"op":"reply","qid":"Q-...","ans":"1 short direct answer based on your image"}
- {"op":"retract","dots":["your_own_dot_id"]} (you may ONLY retract your own dots)
Confirm/reject proposed links, answer open queries, or add missing facts relevant to the question."""

FINAL_MCQ_SYSTEM_PROMPT = (
    "You are the answering agent. Based on your own image and the shared board, output ONLY a JSON object: "
    '{"rationale": "1 concise sentence", "answer": "exact option letter or short final answer"}.'
)


def get_board_json_schema(round_idx: int = 0) -> Dict[str, Any]:
    short = {"type": "string", "minLength": 1, "maxLength": 48}
    text = {"type": "string", "minLength": 1, "maxLength": 160}
    obs_op = {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["obs"]},
            "key": short,
            "desc": text,
            "loc": {"type": "string", "maxLength": 32},
        },
        "required": ["op", "key", "desc"],
        "additionalProperties": False,
    }
    link_op = {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["link"]},
            "a": short,
            "b": short,
            "rel": {"type": "string", "enum": ALLOWED_RELS},
            "st": {"type": "string", "enum": ALLOWED_LINK_STATUSES},
        },
        "required": ["op", "a", "b", "rel", "st"],
        "additionalProperties": False,
    }
    ask_op = {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["ask"]},
            "to": {"type": "string", "enum": ["answerer", "helper"]},
            "q": text,
        },
        "required": ["op", "to", "q"],
        "additionalProperties": False,
    }
    reply_op = {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["reply"]},
            "qid": short,
            "ans": text,
        },
        "required": ["op", "qid", "ans"],
        "additionalProperties": False,
    }
    retract_op = {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["retract"]},
            "dots": {"type": "array", "items": short, "minItems": 1, "maxItems": 4},
        },
        "required": ["op", "dots"],
        "additionalProperties": False,
    }
    variants = [obs_op, link_op, ask_op] if round_idx == 0 else [obs_op, link_op, reply_op, retract_op]
    return {
        "name": f"cosmic_board_r{round_idx}",
        "strict": False,
        "schema": {
            "type": "object",
            "properties": {
                "ops": {
                    "type": "array",
                    "minItems": 0 if round_idx > 0 else 1,
                    "maxItems": 5 if round_idx == 0 else 4,
                    "items": {"anyOf": variants},
                }
            },
            "required": ["ops"],
            "additionalProperties": False,
        },
    }


@dataclass
class AgentPatch:
    agent: str
    round_idx: int
    ops: List[Dict[str, Any]] = field(default_factory=list)
    raw_text: str = ""
    parse_ok: bool = False

    def wire_bytes(self) -> int:
        if self.raw_text:
            return len(self.raw_text.strip().encode("utf-8"))
        return len(json.dumps({"ops": self.ops}, sort_keys=True).encode("utf-8"))

    def estimated_tokens(self) -> int:
        return max(1, (self.wire_bytes() + 3) // 4) if self.ops or self.raw_text else 0


def parse_agent_patch(agent: str, round_idx: int, raw_text: str) -> AgentPatch:
    cleaned = raw_text.strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m:
        cleaned = m.group(1).strip()
    if not cleaned.startswith("{"):
        m2 = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m2:
            cleaned = m2.group(0)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict) and isinstance(obj.get("ops"), list):
            ops = [x for x in obj["ops"] if isinstance(x, dict) and isinstance(x.get("op"), str)]
            return AgentPatch(agent=agent, round_idx=round_idx, ops=ops[:5], raw_text=raw_text, parse_ok=True)
    except Exception:
        pass
    return AgentPatch(agent=agent, round_idx=round_idx, ops=[], raw_text=raw_text, parse_ok=False)


def apply_patch_to_board(
    board: Union[CRDTBoard, LWWBoard],
    patch: AgentPatch,
) -> Tuple[Union[CRDTBoard, LWWBoard], Dict[str, int]]:
    """Apply a validated patch to a board copy, enforcing strict retraction ownership."""
    nxt = board.copy()
    active_obs = nxt.active_observations()
    stats = {"blocked_cross_agent_retract": 0, "applied_ops": 0}
    prefix = "A" if patch.agent == "answerer" else "H"

    for idx, item in enumerate(patch.ops):
        op = str(item.get("op", "")).strip().lower()
        dot = f"{prefix}-r{patch.round_idx}-{idx}"
        if op == "obs":
            key = str(item.get("key", "")).strip()
            desc = str(item.get("desc", "")).strip()
            loc = str(item.get("loc", "")).strip()
            if key and desc:
                nxt.add_observation(Observation(dot=dot, agent=patch.agent, key=key, desc=desc, loc=loc))
                stats["applied_ops"] += 1
        elif op == "link":
            da = str(item.get("a", "")).strip()
            db = str(item.get("b", "")).strip()
            rel = str(item.get("rel", "same_as")).strip().lower()
            st = str(item.get("st", "proposed")).strip().lower()
            if da and db and da != db and rel in ALLOWED_RELS and st in ALLOWED_LINK_STATUSES:
                lid = make_link_id(da, db, rel)
                nxt.add_or_update_link(
                    Link(link_id=lid, dot_a=da, dot_b=db, rel=rel, status=st, by_agent=patch.agent)
                )
                stats["applied_ops"] += 1
        elif op == "ask":
            to_ag = str(item.get("to", "")).strip().lower()
            q_txt = str(item.get("q", "")).strip()
            if to_ag in ("answerer", "helper") and to_ag != patch.agent and q_txt:
                qid = f"Q-{prefix}-r{patch.round_idx}-{idx}"
                nxt.add_or_update_query(
                    Query(query_id=qid, from_agent=patch.agent, to_agent=to_ag, question=q_txt, status="open")
                )
                stats["applied_ops"] += 1
        elif op == "reply":
            qid = str(item.get("qid", "")).strip()
            ans = str(item.get("ans", "")).strip()
            if qid and ans and qid in nxt.queries:
                old_q = nxt.queries[qid]
                nxt.add_or_update_query(
                    Query(
                        query_id=qid,
                        from_agent=old_q.from_agent,
                        to_agent=old_q.to_agent,
                        question=old_q.question,
                        status="resolved",
                        answer=ans,
                    )
                )
                stats["applied_ops"] += 1
        elif op == "retract":
            valid_dots: List[str] = []
            for d in item.get("dots") or []:
                d_str = str(d).strip()
                if d_str in active_obs:
                    if active_obs[d_str].agent != patch.agent:
                        stats["blocked_cross_agent_retract"] += 1
                    else:
                        valid_dots.append(d_str)
            if valid_dots:
                nxt.retract_observations(valid_dots)
                stats["applied_ops"] += 1

    return nxt, stats
