"""Constrained JSON-Schema SpatialPatch DSL, deterministic short IDs, and Step-2 boundary enforcement.

Step-2 upgrades on top of v4_step1:
  1. Deterministic fixed-length task IDs (`occ_<8hex>`, <=16 chars) so compact `v.tid` (max 48) never overflows.
  2. `enforce_patch_boundaries()`:
       - Active-dot allowlist: rejects inactive/non-existent/future dots before tombstone insertion.
       - Ownership boundary: blocks cross-agent relation retraction by default.
       - Task-ID allowlist: only allows closing `tid`s actually dispatched to that agent.
       - Tri-state occlusion evidence gate (`seen` | `not_seen` | `uncertain`): strips target guesses
         when an agent reports `not_seen` or `uncertain`.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .crdt_state import (
    BEARING_SECTOR_TO_DEG,
    BlindSpotTask,
    EntityObservation,
    FrameEdge,
    RelationFactor,
    SE2Transform,
    SpatialCRDTState,
)

ALLOWED_OPS = {
    "add_entity",
    "link_alias",
    "assert_frame_transform",
    "assert_relation",
    "retract_frame_dots",
    "retract_relation_dots",
    "report_occlusion",
    "resolve_blind_spot",
}

ALLOWED_BEARINGS = list(BEARING_SECTOR_TO_DEG.keys())
ALLOWED_PREDICATES = [
    "left_of",
    "right_of",
    "in_front_of",
    "behind",
    "above",
    "below",
    "occludes",
    "closer_than",
    "distance_m",
    "visible_from",
]
ALLOWED_VERIFY_STATUSES = ["seen", "not_seen", "uncertain"]

COMPACT_BEARING_MAP = {
    "F": "front",
    "FL": "front_left",
    "L": "left",
    "BL": "back_left",
    "B": "back",
    "BR": "back_right",
    "R": "right",
    "FR": "front_right",
}

COMPACT_PRED_MAP = {
    "left": "left_of",
    "right": "right_of",
    "front": "in_front_of",
    "behind": "behind",
    "above": "above",
    "below": "below",
    "occ": "occludes",
    "closer": "closer_than",
    "dist": "distance_m",
    "vis": "visible_from",
}


def make_short_task_id(prefix: str, *parts: str) -> str:
    """Create a deterministic, CRDT-safe fixed-length task ID (<=16 chars, well under 48-char schema limit)."""
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{digest}"


def _object(properties, required):
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


def _op_arg_schemas(schema_mode):
    text = {"type": "string", "minLength": 1, "maxLength": 160}
    refs = {"type": "array", "items": text, "maxItems": 12}
    num = {"type": "number", "minimum": -1e6, "maximum": 1e6}
    prob = {"type": "number", "minimum": 0, "maximum": 1}
    common = dict(frame_id=text, confidence=prob)
    entity = dict(common, entity_id=text, label=text)
    transform = dict(src_frame=text, dst_frame=text, tx=num, ty=num, yaw_deg=num,
                     confidence=prob, supersedes_dots=refs)
    if schema_mode == "continuous_xy":
        entity["position_xy"] = {"type": "array", "items": num, "minItems": 2, "maxItems": 2}
        location = ("position_xy",)
    elif schema_mode == "discrete_bearing":
        entity.update(bearing_sector={"type": "string", "enum": ALLOWED_BEARINGS},
                      depth_rank={"type": "integer", "minimum": 1, "maximum": 5})
        location = ("bearing_sector", "depth_rank")
        transform.update(tx={"type": "number", "enum": [0]}, ty={"type": "number", "enum": [0]},
                         yaw_deg={"type": "number", "enum": [-180, -135, -90, -45, 0, 45, 90, 135, 180]})
    else:
        raise ValueError(f"Unknown schema {schema_mode!r}")
    return {
        "add_entity": _object(entity, ("entity_id", "frame_id", *location)),
        "link_alias": _object(dict(entity_a=text, entity_b=text), ("entity_a", "entity_b")),
        "assert_frame_transform": _object(transform, ("src_frame", "dst_frame", "tx", "ty", "yaw_deg")),
        "assert_relation": _object(dict(common, subject_id=text, object_id=text, supersedes_dots=refs,
                                          predicate={"type": "string", "enum": ALLOWED_PREDICATES},
                                          value={"anyOf": [num, {"type": "null"}]}),
                                   ("subject_id", "object_id", "predicate", "frame_id")),
        "retract_frame_dots": _object(dict(dots=refs), ("dots",)),
        "retract_relation_dots": _object(dict(dots=refs), ("dots",)),
        "report_occlusion": _object(dict(occluder_id=text, target_id=text, ask_agents=refs, priority=prob),
                                    ("occluder_id", "target_id", "ask_agents")),
        "resolve_blind_spot": _object(
            dict(
                task_id=text,
                status={"type": "string", "enum": ALLOWED_VERIFY_STATUSES},
                evidence={"type": "string", "maxLength": 120},
            ),
            ("task_id",),
        ),
    }


def get_compact_patch_json_schema(schema_mode: str = "discrete_bearing") -> Dict[str, Any]:
    """Ultra-compact xgrammar-compatible JSON Schema with tri-state blind-spot verification."""
    short_id = {"type": "string", "minLength": 1, "maxLength": 48}
    refs = {"type": "array", "items": short_id, "maxItems": 4}
    num = {"type": "number", "minimum": -1e4, "maximum": 1e4}

    if schema_mode == "continuous_xy":
        ent_variant = _object(
            {"o": {"type": "string", "enum": ["e"]}, "id": short_id, "xy": {"type": "array", "items": num, "minItems": 2, "maxItems": 2}},
            ("o", "id", "xy"),
        )
    elif schema_mode == "discrete_bearing":
        ent_variant = _object(
            {
                "o": {"type": "string", "enum": ["e"]},
                "id": short_id,
                "b": {"type": "string", "enum": list(COMPACT_BEARING_MAP.keys())},
                "d": {"type": "integer", "minimum": 1, "maximum": 5},
            },
            ("o", "id", "b", "d"),
        )
    else:
        raise ValueError(f"Unknown schema {schema_mode!r}")

    rel_variant = _object(
        {
            "o": {"type": "string", "enum": ["r"]},
            "a": short_id,
            "p": {"type": "string", "enum": list(COMPACT_PRED_MAP.keys())},
            "b": short_id,
            "rep": refs,
        },
        ("o", "a", "p", "b"),
    )
    occ_variant = _object(
        {"o": {"type": "string", "enum": ["q"]}, "occ": short_id, "tgt": short_id, "ask": refs},
        ("o", "occ", "tgt", "ask"),
    )
    retract_variant = _object(
        {"o": {"type": "string", "enum": ["x"]}, "dots": refs},
        ("o", "dots"),
    )
    resolve_variant = _object(
        {
            "o": {"type": "string", "enum": ["v"]},
            "tid": short_id,
            "st": {"type": "string", "enum": ALLOWED_VERIFY_STATUSES},
            "ev": {"type": "string", "maxLength": 96},
        },
        ("o", "tid"),
    )
    alias_variant = _object(
        {"o": {"type": "string", "enum": ["l"]}, "a": short_id, "b": short_id},
        ("o", "a", "b"),
    )

    return {
        "name": f"spatial_crdt_compact_{schema_mode}",
        "strict": False,
        "schema": _object(
            {
                "s": {"type": "string", "maxLength": 120},
                "ops": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 6,
                    "items": {"anyOf": [ent_variant, rel_variant, occ_variant, retract_variant, resolve_variant, alias_variant]},
                },
            },
            ("s", "ops"),
        ),
    }


def get_patch_json_schema(
    schema_mode: str = "discrete_bearing",
    allow_vlm_pose: bool = False,
    compact: bool = False,
) -> Dict[str, Any]:
    if compact and not allow_vlm_pose:
        return get_compact_patch_json_schema(schema_mode)
    variants = [_object(dict(op={"type": "string", "enum": [op]}, args=spec), ("op", "args"))
                for op, spec in _op_arg_schemas(schema_mode).items()
                if allow_vlm_pose or op not in {"assert_frame_transform", "retract_frame_dots"}]
    return {
        "name": f"spatial_crdt_patch_{schema_mode}",
        "strict": False,
        "schema": _object(
            {
                "view_summary": {"type": "string", "maxLength": 240},
                "ops": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 10,
                    "items": {"anyOf": variants},
                },
            },
            ("view_summary", "ops"),
        ),
    }


def _matches_schema(value, spec):
    if "anyOf" in spec:
        return any(_matches_schema(value, s) for s in spec["anyOf"])
    kind = spec["type"]
    if kind == "null":
        return value is None
    if kind == "object":
        props = spec["properties"]
        return (isinstance(value, dict) and set(spec["required"]) <= value.keys() <= props.keys()
                and all(_matches_schema(v, props[k]) for k, v in value.items()))
    if kind == "array":
        return (isinstance(value, (list, tuple)) and spec.get("minItems", 0) <= len(value) <= spec["maxItems"]
                and all(_matches_schema(x, spec["items"]) for x in value))
    if kind == "string":
        return (isinstance(value, str) and bool(value.strip())
                and len(value) <= spec.get("maxLength", math.inf)
                and ("enum" not in spec or value in spec["enum"]))
    if type(value) not in (int, float) or (type(value) is float and not math.isfinite(value)):
        return False
    return ((kind != "integer" or type(value) is int or value.is_integer())
            and ("enum" not in spec or value in spec["enum"])
            and spec.get("minimum", -math.inf) <= value <= spec.get("maximum", math.inf))


def validate_patch_ops(
    patch: "SpatialPatch",
    schema_mode: str,
    allow_vlm_pose: bool = False,
    max_ops: int = 10,
) -> "SpatialPatch":
    schemas = _op_arg_schemas(schema_mode)
    for op in patch.ops:
        if op.op in {"add_entity", "assert_relation"}:
            op.args["frame_id"] = patch.agent_id
    patch.ops = [
        op for op in patch.ops
        if op.op in schemas
        and _matches_schema(op.args, schemas[op.op])
        and (allow_vlm_pose or op.op not in {"assert_frame_transform", "retract_frame_dots"})
    ][:max_ops]
    if not patch.ops and patch.parse_status != "truncated":
        patch.parse_status = "empty"
    return patch


def enforce_patch_boundaries(
    patch: "SpatialPatch",
    state: SpatialCRDTState,
    allowed_task_ids: Optional[Set[str]] = None,
    dispatched_tasks: Optional[Dict[str, BlindSpotTask]] = None,
    allow_cross_agent_retract: bool = False,
) -> Tuple["SpatialPatch", Dict[str, int]]:
    """Enforce Step-2 ownership, active-dot, task-ID, and tri-state occlusion evidence boundaries."""
    active_rels = state.active_relations()
    stats = {
        "blocked_cross_agent_retractions": 0,
        "blocked_inactive_retractions": 0,
        "blocked_unassigned_task_closures": 0,
        "occlusion_verified_seen": 0,
        "occlusion_not_seen_or_uncertain": 0,
        "gated_out_guess_ops": 0,
    }

    # First pass: inspect resolve_blind_spot ops for tri-state occlusion gating & task allowlist
    unseen_targets: Set[str] = set()
    kept_ops_pass1: List[PatchOp] = []
    for op in patch.ops:
        if op.op == "resolve_blind_spot":
            tid = str(op.args.get("task_id", "")).strip()
            if allowed_task_ids is not None and tid not in allowed_task_ids:
                stats["blocked_unassigned_task_closures"] += 1
                continue
            status = str(op.args.get("status", "")).strip().lower()
            task = (dispatched_tasks or {}).get(tid) or state.blind_spots.get(tid)
            if task is not None and task.kind == "occlusion_query":
                if status in ("not_seen", "uncertain"):
                    stats["occlusion_not_seen_or_uncertain"] += 1
                    # Target entity is the occluded target (entities contains (occluder, target) sorted;
                    # gate out guesses about any entity from this occlusion task not previously observed by this agent)
                    already_seen = {
                        cid for cid, obs_list in state.canonical_entities().items()
                        if any(o.agent_id == patch.agent_id for o in obs_list)
                    }
                    for ent in task.entities:
                        cid = state.resolve_entity_id(ent)
                        if cid not in already_seen:
                            unseen_targets.add(ent)
                            unseen_targets.add(cid)
                elif status == "seen":
                    stats["occlusion_verified_seen"] += 1
            kept_ops_pass1.append(op)
        else:
            kept_ops_pass1.append(op)

    # Second pass: filter retractions & strip hallucinated guesses about unseen occluded targets
    final_ops: List[PatchOp] = []
    for op in kept_ops_pass1:
        if op.op == "retract_relation_dots":
            valid_dots: List[str] = []
            for d in op.args.get("dots") or []:
                d_str = str(d)
                if d_str not in active_rels:
                    stats["blocked_inactive_retractions"] += 1
                elif not allow_cross_agent_retract and active_rels[d_str].agent_id != patch.agent_id:
                    stats["blocked_cross_agent_retractions"] += 1
                else:
                    valid_dots.append(d_str)
            if valid_dots:
                final_ops.append(PatchOp(op="retract_relation_dots", args={"dots": valid_dots}))
            continue

        if op.op == "assert_relation":
            sub = str(op.args.get("subject_id", "")).strip()
            obj = str(op.args.get("object_id", "")).strip()
            if unseen_targets and (
                sub in unseen_targets
                or obj in unseen_targets
                or state.resolve_entity_id(sub) in unseen_targets
                or state.resolve_entity_id(obj) in unseen_targets
            ):
                stats["gated_out_guess_ops"] += 1
                continue
            args = dict(op.args)
            if "supersedes_dots" in args:
                valid_sup: List[str] = []
                for d in args.get("supersedes_dots") or []:
                    d_str = str(d)
                    if d_str not in active_rels:
                        stats["blocked_inactive_retractions"] += 1
                    elif not allow_cross_agent_retract and active_rels[d_str].agent_id != patch.agent_id:
                        stats["blocked_cross_agent_retractions"] += 1
                    else:
                        valid_sup.append(d_str)
                if valid_sup:
                    args["supersedes_dots"] = valid_sup
                else:
                    args.pop("supersedes_dots", None)
            final_ops.append(PatchOp(op="assert_relation", args=args))
            continue

        if op.op == "add_entity":
            eid = str(op.args.get("entity_id", "")).strip()
            if unseen_targets and (eid in unseen_targets or state.resolve_entity_id(eid) in unseen_targets):
                stats["gated_out_guess_ops"] += 1
                continue
            final_ops.append(op)
            continue

        final_ops.append(op)

    filtered = SpatialPatch(
        agent_id=patch.agent_id,
        round_idx=patch.round_idx,
        ops=final_ops,
        view_summary=patch.view_summary,
        raw_text=patch.raw_text,
        parse_status=patch.parse_status,
        is_compact=patch.is_compact,
    )
    return filtered, stats


def get_final_answer_json_schema(valid_options: List[str]) -> Dict[str, Any]:
    return {
        "name": "spatial_crdt_final_mcq",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "rationale": {"type": "string", "maxLength": 240},
                "answer": {"type": "string", "enum": sorted(set(v.upper() for v in valid_options))},
            },
            "required": ["rationale", "answer"],
            "additionalProperties": False,
        },
    }


@dataclass
class PatchOp:
    op: str
    args: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"op": self.op, "args": self.args}


@dataclass
class SpatialPatch:
    agent_id: str
    round_idx: int
    ops: List[PatchOp] = field(default_factory=list)
    view_summary: str = ""
    raw_text: str = ""
    parse_status: str = "empty"
    is_compact: bool = False

    def wire_bytes(self) -> int:
        if self.raw_text:
            return len(self.raw_text.strip().encode("utf-8"))
        return self.byte_size()

    def byte_size(self) -> int:
        payload = json.dumps(
            {
                "agent_id": self.agent_id,
                "round_idx": self.round_idx,
                "view_summary": self.view_summary,
                "ops": [o.to_dict() for o in self.ops],
            },
            sort_keys=True,
        )
        return len(payload.encode("utf-8"))

    def estimated_tokens(self) -> int:
        return max(1, (self.wire_bytes() + 3) // 4)


def _extract_code_block(text: str) -> str:
    match = re.search(r"```(?:json|python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text.strip()


def _expand_compact_op(item: Dict[str, Any], agent_id: str) -> Optional[PatchOp]:
    tag = str(item.get("o", "")).strip()
    if tag == "e":
        eid = str(item.get("id", "")).strip()
        if not eid:
            return None
        args: Dict[str, Any] = {"entity_id": eid, "label": eid.replace("_", " "), "frame_id": agent_id}
        if "xy" in item:
            args["position_xy"] = item["xy"]
        if "b" in item:
            b_val = str(item["b"]).strip().upper()
            args["bearing_sector"] = COMPACT_BEARING_MAP.get(b_val, b_val.lower())
        if "d" in item:
            args["depth_rank"] = item["d"]
        return PatchOp(op="add_entity", args=args)
    if tag == "r":
        pred_raw = str(item.get("p", "")).strip().lower()
        pred = COMPACT_PRED_MAP.get(pred_raw, pred_raw)
        args = {
            "subject_id": str(item.get("a", "")).strip(),
            "predicate": pred,
            "object_id": str(item.get("b", "")).strip(),
            "frame_id": agent_id,
        }
        if item.get("rep"):
            args["supersedes_dots"] = list(item["rep"])
        return PatchOp(op="assert_relation", args=args)
    if tag == "q":
        return PatchOp(
            op="report_occlusion",
            args={
                "occluder_id": str(item.get("occ", "")).strip(),
                "target_id": str(item.get("tgt", "")).strip(),
                "ask_agents": list(item.get("ask") or []),
            },
        )
    if tag == "x":
        return PatchOp(op="retract_relation_dots", args={"dots": list(item.get("dots") or [])})
    if tag == "v":
        v_args: Dict[str, Any] = {"task_id": str(item.get("tid", "")).strip()}
        if item.get("st"):
            v_args["status"] = str(item["st"]).strip().lower()
        if item.get("ev"):
            v_args["evidence"] = str(item["ev"]).strip()
        return PatchOp(op="resolve_blind_spot", args=v_args)
    if tag == "l":
        return PatchOp(
            op="link_alias",
            args={"entity_a": str(item.get("a", "")).strip(), "entity_b": str(item.get("b", "")).strip()},
        )
    return None


def _parse_ops_list(raw_ops: List[Any], agent_id: str) -> Tuple[List[PatchOp], bool]:
    ops: List[PatchOp] = []
    saw_compact = False
    for item in raw_ops:
        if not isinstance(item, dict):
            continue
        if "o" in item and "op" not in item:
            expanded = _expand_compact_op(item, agent_id)
            if expanded is not None:
                saw_compact = True
                ops.append(expanded)
            continue
        op_name = str(item.get("op", "")).strip()
        if op_name in ALLOWED_OPS:
            args = item.get("args")
            if not isinstance(args, dict):
                args = {k: v for k, v in item.items() if k != "op"}
            ops.append(PatchOp(op=op_name, args=args))
    return ops, saw_compact


def _salvage_truncated_json_ops(text: str, agent_id: str) -> List[PatchOp]:
    ops: List[PatchOp] = []
    decoder = json.JSONDecoder()
    idx = 0
    n = len(text)
    pattern = re.compile(r'\{\s*"(?:op|o)"\s*:')
    while idx < n:
        hit = pattern.search(text, idx)
        if hit is None:
            break
        pos = hit.start()
        try:
            obj, end = decoder.raw_decode(text, pos)
            if isinstance(obj, dict):
                if "o" in obj and "op" not in obj:
                    exp = _expand_compact_op(obj, agent_id)
                    if exp is not None:
                        ops.append(exp)
                elif obj.get("op") in ALLOWED_OPS:
                    args = obj.get("args")
                    if not isinstance(args, dict):
                        args = {k: v for k, v in obj.items() if k != "op"}
                    ops.append(PatchOp(op=str(obj["op"]), args=args))
            idx = end
        except Exception:
            idx = pos + 4
    return ops


def _parse_python_dsl(code: str) -> List[PatchOp]:
    tree = ast.parse(code, mode="exec")
    ops: List[PatchOp] = []
    for stmt in tree.body:
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
            continue
        call = stmt.value
        if isinstance(call.func, ast.Name):
            op_name = call.func.id
        elif isinstance(call.func, ast.Attribute):
            op_name = call.func.attr
        else:
            continue
        if op_name not in ALLOWED_OPS:
            continue
        kwargs: Dict[str, Any] = {}
        for kw in call.keywords:
            if kw.arg is None:
                continue
            try:
                kwargs[kw.arg] = ast.literal_eval(kw.value)
            except Exception:
                continue
        ops.append(PatchOp(op=op_name, args=kwargs))
    return ops


def parse_patch_text(agent_id: str, round_idx: int, text: str) -> SpatialPatch:
    cleaned = _extract_code_block(text)
    view_summary = ""

    json_candidate = cleaned
    if not json_candidate.startswith("{") and not json_candidate.startswith("["):
        m = re.search(r"(\{.*\}|\[.*\])", cleaned, flags=re.DOTALL)
        if m:
            json_candidate = m.group(1)
    try:
        parsed = json.loads(json_candidate)
        if isinstance(parsed, dict):
            view_summary = str(parsed.get("view_summary", parsed.get("s", ""))).strip()
            ops, is_compact = _parse_ops_list(parsed.get("ops", []), agent_id)
            if "s" in parsed and "view_summary" not in parsed:
                is_compact = True
            status = "valid_json" if ops else "empty"
            return SpatialPatch(
                agent_id=agent_id,
                round_idx=round_idx,
                ops=ops,
                view_summary=view_summary,
                raw_text=text,
                parse_status=status,
                is_compact=is_compact,
            )
        if isinstance(parsed, list):
            ops, is_compact = _parse_ops_list(parsed, agent_id)
            status = "salvaged_array" if ops else "empty"
            return SpatialPatch(
                agent_id=agent_id,
                round_idx=round_idx,
                ops=ops,
                raw_text=text,
                parse_status=status,
                is_compact=is_compact,
            )
    except Exception:
        pass

    salvaged = _salvage_truncated_json_ops(cleaned, agent_id)
    if salvaged:
        return SpatialPatch(
            agent_id=agent_id,
            round_idx=round_idx,
            ops=salvaged,
            raw_text=text,
            parse_status="truncated",
        )

    try:
        dsl_ops = _parse_python_dsl(cleaned)
        if dsl_ops:
            return SpatialPatch(
                agent_id=agent_id,
                round_idx=round_idx,
                ops=dsl_ops,
                raw_text=text,
                parse_status="salvaged_dsl",
            )
    except SyntaxError:
        pass

    looks_truncated = ("{" in cleaned and not cleaned.rstrip().endswith("}"))
    return SpatialPatch(
        agent_id=agent_id,
        round_idx=round_idx,
        ops=[],
        raw_text=text,
        parse_status="truncated" if looks_truncated else "empty",
    )


def apply_patch(state: SpatialCRDTState, patch: SpatialPatch) -> SpatialCRDTState:
    next_state = state.copy()
    if patch.view_summary:
        next_state.add_agent_summary(f"{patch.agent_id}:r{patch.round_idx}:summary", patch.view_summary)

    for idx, op in enumerate(patch.ops):
        dot = f"{patch.agent_id}:r{patch.round_idx}:op{idx}"
        a = op.args
        if op.op == "add_entity":
            eid = str(a.get("entity_id") or a.get("id") or f"obj_{idx}")
            label = str(a.get("label", eid))
            frame_id = str(a.get("frame_id", patch.agent_id))
            pos = a.get("position_xy")
            pos_tuple: Optional[Tuple[float, float]] = None
            if isinstance(pos, (list, tuple)) and len(pos) == 2:
                try:
                    pos_tuple = (round(float(pos[0]), 6), round(float(pos[1]), 6))
                except (TypeError, ValueError):
                    pos_tuple = None
            bearing = a.get("bearing_sector")
            bearing_str = str(bearing).strip().lower() if bearing else None
            if bearing_str not in BEARING_SECTOR_TO_DEG:
                bearing_str = None
            depth_rank = a.get("depth_rank")
            try:
                depth_rank_int = int(depth_rank) if depth_rank is not None else None
            except (TypeError, ValueError):
                depth_rank_int = None
            depth = a.get("depth_m")
            try:
                depth_m = round(float(depth), 6) if depth is not None else None
            except (TypeError, ValueError):
                depth_m = None
            try:
                conf = float(a.get("confidence", 0.8))
            except (TypeError, ValueError):
                conf = 0.8
            attrs_raw = a.get("attributes") or {}
            attrs = tuple(sorted((str(k), str(v)) for k, v in attrs_raw.items())) if isinstance(attrs_raw, dict) else ()
            next_state.add_entity_observation(
                eid,
                EntityObservation(
                    dot=dot,
                    agent_id=patch.agent_id,
                    frame_id=frame_id,
                    label=label,
                    position_xy=pos_tuple,
                    bearing_sector=bearing_str,
                    depth_rank=depth_rank_int,
                    depth_m=depth_m,
                    confidence=max(0.01, min(1.0, conf)),
                    attributes=attrs,
                ),
            )
        elif op.op == "link_alias":
            ea = str(a.get("entity_a", "")).strip()
            eb = str(a.get("entity_b", "")).strip()
            if ea and eb:
                next_state.link_alias(ea, eb)
        elif op.op == "assert_frame_transform":
            src = str(a.get("src_frame", patch.agent_id))
            dst = str(a.get("dst_frame", next_state.canonical_frame))
            tx = float(a.get("tx", 0.0))
            ty = float(a.get("ty", 0.0))
            yaw = float(a.get("yaw_deg", 0.0))
            conf = max(0.01, min(1.0, float(a.get("confidence", 0.8))))
            supersedes = a.get("supersedes_dots") or []
            if supersedes:
                next_state.retract_frame_dots(supersedes)
            next_state.add_frame_edge(
                FrameEdge(
                    dot=dot,
                    agent_id=patch.agent_id,
                    src_frame=src,
                    dst_frame=dst,
                    transform=SE2Transform(tx=tx, ty=ty, yaw_deg=yaw),
                    confidence=conf,
                )
            )
        elif op.op == "retract_frame_dots":
            next_state.retract_frame_dots(a.get("dots") or [])
        elif op.op == "assert_relation":
            sub = str(a.get("subject_id", "")).strip()
            pred = str(a.get("predicate", "")).strip().lower()
            obj = str(a.get("object_id", "")).strip()
            if sub and pred and obj:
                frame_id = str(a.get("frame_id", patch.agent_id))
                conf = max(0.01, min(1.0, float(a.get("confidence", 0.8))))
                val = float(a["value"]) if a.get("value") is not None else None
                supersedes = a.get("supersedes_dots") or []
                if supersedes:
                    next_state.retract_relation_dots(supersedes)
                next_state.add_relation(
                    RelationFactor(
                        dot=dot,
                        agent_id=patch.agent_id,
                        frame_id=frame_id,
                        subject_id=sub,
                        predicate=pred,
                        object_id=obj,
                        confidence=conf,
                        value=val,
                    )
                )
        elif op.op == "retract_relation_dots":
            next_state.retract_relation_dots(a.get("dots") or [])
        elif op.op == "report_occlusion":
            occluder = str(a.get("occluder_id", "unknown"))
            target = str(a.get("target_id", "unknown"))
            # Deterministic fixed-length task ID (12 chars) guaranteed <= 48-char compact schema limit!
            tid = make_short_task_id("occ", patch.agent_id, occluder, target)
            next_state.add_blind_spot(
                BlindSpotTask(
                    task_id=tid,
                    kind="occlusion_query",
                    target_agents=tuple(sorted(str(x) for x in a.get("ask_agents", []))),
                    entities=tuple(sorted([occluder, target])),
                    question=f"Agent {patch.agent_id} reports {target} is occluded by {occluder}; check your view and report st=seen|not_seen|uncertain for {target}.",
                    priority=float(a.get("priority", 0.9)),
                    resolved=False,
                )
            )
        elif op.op == "resolve_blind_spot":
            tid = str(a.get("task_id", "")).strip()
            if tid:
                next_state.resolve_blind_spot(tid)
                st_str = str(a.get("status", "")).strip().lower()
                ev_str = str(a.get("evidence", "")).strip()
                if st_str or ev_str:
                    note = f"verify[{tid}] {patch.agent_id}: st={st_str or 'resolved'}"
                    if ev_str:
                        note += f" ({ev_str})"
                    next_state.add_agent_summary(f"{dot}:verify", note)

    return next_state
