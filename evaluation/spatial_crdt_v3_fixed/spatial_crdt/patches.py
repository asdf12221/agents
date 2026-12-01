"""Constrained JSON-Schema SpatialPatch DSL and parser (v2).

Fixes v1's truncation and bare-array parsing failures by:
  1. Exporting strict JSON Schemas for vLLM `response_format={"type": "json_schema", ...}`
     for both `continuous_xy` and `discrete_bearing` representations, plus `final_answer`.
  2. Recording parse diagnostics (`parse_status`: valid_json | salvaged_array | salvaged_dsl | truncated | empty).
  3. Capping ops count in schema so VLM outputs stay compact (~150-350 tokens) well below max_tokens.
"""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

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
        "resolve_blind_spot": _object(dict(task_id=text), ("task_id",)),
    }


def get_patch_json_schema(schema_mode: str = "discrete_bearing", allow_vlm_pose: bool = False) -> Dict[str, Any]:
    """Constrain each operation to the fields of its matching tag."""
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
    """Interpret the limited JSON Schema vocabulary emitted above, including finite numeric bounds."""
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


def validate_patch_ops(patch: "SpatialPatch", schema_mode: str, allow_vlm_pose: bool = False) -> "SpatialPatch":
    """Keep only typed operations after parsing or salvage, independent of the backend."""
    schemas = _op_arg_schemas(schema_mode)
    for op in patch.ops:
        # Coordinates are egocentric; a round-0 model can confuse the named team frame with its own.
        if op.op in {"add_entity", "assert_relation"} and isinstance(op.args.get("frame_id"), str):
            op.args["frame_id"] = patch.agent_id
    patch.ops = [
        op for op in patch.ops
        if _matches_schema(op.args, schemas[op.op])
        and (allow_vlm_pose or op.op not in {"assert_frame_transform", "retract_frame_dots"})
    ][:10]
    if not patch.ops and patch.parse_status != "truncated":
        patch.parse_status = "empty"
    return patch


def get_final_answer_json_schema(valid_options: List[str]) -> Dict[str, Any]:
    """Return strict JSON Schema for final MCQ answer extraction (eliminates missing answers)."""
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
    """A single agent's structured CRDT delta patch with parse diagnostics."""

    agent_id: str
    round_idx: int
    ops: List[PatchOp] = field(default_factory=list)
    view_summary: str = ""
    raw_text: str = ""
    parse_status: str = "empty"  # valid_json | salvaged_array | salvaged_dsl | truncated | empty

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
        return max(1, (self.byte_size() + 3) // 4)


def _extract_code_block(text: str) -> str:
    match = re.search(r"```(?:json|python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text.strip()


def _parse_ops_list(raw_ops: List[Any]) -> List[PatchOp]:
    ops: List[PatchOp] = []
    for item in raw_ops:
        if not isinstance(item, dict):
            continue
        op_name = str(item.get("op", "")).strip()
        if op_name in ALLOWED_OPS:
            args = item.get("args")
            if not isinstance(args, dict):
                args = {k: v for k, v in item.items() if k != "op"}
            ops.append(PatchOp(op=op_name, args=args))
    return ops


def _salvage_truncated_json_ops(text: str) -> List[PatchOp]:
    """Recover complete op objects from a truncated JSON stream before giving up."""
    ops: List[PatchOp] = []
    # Match individual complete JSON objects containing `"op": "..."`
    decoder = json.JSONDecoder()
    idx = 0
    n = len(text)
    pattern = re.compile(r'\{\s*"op"\s*:')
    while idx < n:
        hit = pattern.search(text, idx)
        if hit is None:
            break
        pos = hit.start()
        try:
            obj, end = decoder.raw_decode(text, pos)
            if isinstance(obj, dict) and obj.get("op") in ALLOWED_OPS:
                args = obj.get("args")
                if not isinstance(args, dict):
                    args = {k: v for k, v in obj.items() if k != "op"}
                ops.append(PatchOp(op=str(obj["op"]), args=args))
            idx = end
        except Exception:
            idx = pos + 5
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
    """Parse VLM output into a SpatialPatch with explicit parse_status diagnostics."""
    cleaned = _extract_code_block(text)
    view_summary = ""

    # 1. Try strict JSON object/array parsing
    json_candidate = cleaned
    if not json_candidate.startswith("{") and not json_candidate.startswith("["):
        m = re.search(r"(\{.*\}|\[.*\])", cleaned, flags=re.DOTALL)
        if m:
            json_candidate = m.group(1)
    try:
        parsed = json.loads(json_candidate)
        if isinstance(parsed, dict):
            view_summary = str(parsed.get("view_summary", "")).strip()
            ops = _parse_ops_list(parsed.get("ops", []))
            status = "valid_json" if ops else "empty"
            return SpatialPatch(
                agent_id=agent_id,
                round_idx=round_idx,
                ops=ops,
                view_summary=view_summary,
                raw_text=text,
                parse_status=status,
            )
        if isinstance(parsed, list):
            ops = _parse_ops_list(parsed)
            status = "salvaged_array" if ops else "empty"
            return SpatialPatch(
                agent_id=agent_id,
                round_idx=round_idx,
                ops=ops,
                raw_text=text,
                parse_status=status,
            )
    except Exception:
        pass

    # 2. Try salvaging complete op objects from truncated JSON
    salvaged = _salvage_truncated_json_ops(cleaned)
    if salvaged:
        return SpatialPatch(
            agent_id=agent_id,
            round_idx=round_idx,
            ops=salvaged,
            raw_text=text,
            parse_status="truncated",
        )

    # 3. Fallback: AST-safe Python DSL calls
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
    """Apply a SpatialPatch onto a copy of `state` using deterministic causal dots."""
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
            tid = f"occ:{patch.agent_id}:{occluder}:{target}"
            next_state.add_blind_spot(
                BlindSpotTask(
                    task_id=tid,
                    kind="occlusion_query",
                    target_agents=tuple(sorted(str(x) for x in a.get("ask_agents", []))),
                    entities=tuple(sorted([occluder, target])),
                    question=f"Agent {patch.agent_id} reports {target} is occluded by {occluder}; verify visibility and bearing/position of {target}.",
                    priority=float(a.get("priority", 0.9)),
                    resolved=False,
                )
            )
        elif op.op == "resolve_blind_spot":
            tid = str(a.get("task_id", "")).strip()
            if tid:
                next_state.resolve_blind_spot(tid)

    return next_state
