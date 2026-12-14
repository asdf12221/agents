"""HistoFlow v1 — Structured Event Parser, Trust-Aware Dual-Temporal Context & Eval Diff Aligner.

Converts raw multi-turn tool-calling trajectories (ContextPollute-Bench format) into
structured event sequences, builds leak-free origin/current contexts (excluding unverified
assistant summaries from authoritative state), and provides a sequence-diff ground-truth
pollution aligner strictly for evaluation (never used during one-class training).
"""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


_ENTITY_PATTERNS = [
    # key=value or key: value pairs with IDs/codes/numbers
    re.compile(r"\b([a-zA-Z_]*id|order|user|account|ticket|flight|booking|item|sku|code|ref|session)[_\s:=#\"']+([A-Za-z0-9_-]{2,32})\b", re.I),
    # prefixed identifiers like order_123, ORD-456, USR_789
    re.compile(r"\b([A-Za-z]{2,12}[_-]\d{2,12})\b"),
    # emails
    re.compile(r"\b([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b"),
    # standalone 3+ digit numbers (often IDs, prices, zip codes, ports)
    re.compile(r"\b(\d{3,12})\b"),
]

_ERROR_PATTERN = re.compile(
    r"\b(error|exception|failed|failure|invalid|not\s+found|unauthorized|forbidden|timeout|404|500|traceback)\b",
    re.I,
)

_TOOL_CALL_JSON_RE = re.compile(r"\{[^{}]*\"name\"\s*:\s*\"([^\"]+)\"[^{}]*\}", re.S)
_FUNC_CALL_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]{1,63})\s*\(([^()]{0,400})\)")


def _safe_str(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    try:
        return json.dumps(x, ensure_ascii=False, sort_keys=True)
    except Exception:
        return str(x)


def extract_entities(text: str) -> Set[str]:
    ents: Set[str] = set()
    if not text:
        return ents
    for pat in _ENTITY_PATTERNS:
        for m in pat.finditer(text):
            if m.lastindex and m.lastindex >= 2:
                val = f"{m.group(1).lower()}={m.group(2).lower()}"
                ents.add(val)
                ents.add(m.group(2).lower())
            else:
                ents.add(m.group(1).lower())
    return ents


def extract_schema_info(tools: Optional[Sequence[Dict[str, Any]]]) -> Dict[str, Set[str]]:
    """Map tool_name -> set of valid parameter names from OpenAI/HF tool schema."""
    schema: Dict[str, Set[str]] = {}
    if not tools:
        return schema
    for item in tools:
        if not isinstance(item, dict):
            continue
        fn = item.get("function", item)
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name", "")).strip()
        if not name:
            continue
        params = fn.get("parameters", {}) or {}
        props = params.get("properties", {}) if isinstance(params, dict) else {}
        arg_keys = set(str(k) for k in props.keys()) if isinstance(props, dict) else set()
        schema[name] = arg_keys
    return schema


def parse_tool_calls_from_msg(msg: Dict[str, Any]) -> Tuple[str, Set[str]]:
    """Extract primary (tool_name, arg_keys) from structured tool_calls or text."""
    tcs = msg.get("tool_calls")
    if isinstance(tcs, list) and tcs:
        tc0 = tcs[0] if isinstance(tcs[0], dict) else {}
        fn = tc0.get("function", tc0) if isinstance(tc0, dict) else {}
        name = str(fn.get("name", "")).strip()
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args)
            except Exception:
                raw_args = {}
        arg_keys = set(str(k) for k in raw_args.keys()) if isinstance(raw_args, dict) else set()
        if name:
            return name, arg_keys

    if msg.get("name"):
        return str(msg["name"]).strip(), set()

    text = _safe_str(msg.get("content", ""))
    m_json = _TOOL_CALL_JSON_RE.search(text)
    if m_json:
        name = m_json.group(1).strip()
        try:
            obj = json.loads(m_json.group(0))
            args = obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            arg_keys = set(str(k) for k in args.keys()) if isinstance(args, dict) else set()
        except Exception:
            arg_keys = set()
        return name, arg_keys

    m_fn = _FUNC_CALL_RE.search(text)
    if m_fn and msg.get("role") == "assistant":
        name = m_fn.group(1).strip()
        arg_str = m_fn.group(2)
        arg_keys = set(re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*=", arg_str))
        return name, arg_keys

    return "", set()


@dataclass
class StructuredEvent:
    turn_idx: int
    role: str
    event_type: str  # system | user_intent | assistant_text | tool_call | tool_response
    text: str
    tool_name: str
    arg_keys: Set[str]
    entities: Set[str]
    has_error: bool
    is_trusted_source: bool  # True for system, user, tool; False for unverified assistant claims
    char_len: int
    rel_pos: float  # turn_idx / max(1, n_events - 1)


@dataclass
class DualTemporalContext:
    """Trust-aware origin & current contexts for event i (excluding unverified assistant state)."""
    origin_intent_text: str
    origin_trusted_entities: Set[str]
    origin_recent_tool: str
    origin_turn_gap_from_user: int

    current_intent_text: str
    current_trusted_entities: Set[str]
    current_latest_user_entities: Set[str]
    current_turn_gap_from_end: int

    schema_tools: Dict[str, Set[str]] = field(default_factory=dict)


@dataclass
class ParsedTrajectory:
    sample_id: str
    seed_id: str
    view: str  # "clean" | "polluted"
    pollution_type: str
    events: List[StructuredEvent]
    contexts: List[DualTemporalContext]
    schema_tools: Dict[str, Set[str]]
    # Evaluation-only binary labels aligned via original vs polluted diff (None if clean or unknown)
    event_polluted_labels: Optional[List[int]] = None


def parse_messages_to_events(messages: Sequence[Dict[str, Any]]) -> List[StructuredEvent]:
    n = max(1, len(messages))
    events: List[StructuredEvent] = []
    for idx, msg in enumerate(messages):
        role = str(msg.get("role", "user")).strip().lower()
        content = _safe_str(msg.get("content", ""))
        tc_str = _safe_str(msg.get("tool_calls", "")) if msg.get("tool_calls") else ""
        full_text = f"{content}\n{tc_str}".strip() if tc_str else content.strip()
        tool_name, arg_keys = parse_tool_calls_from_msg(msg)

        if role == "system":
            etype = "system"
        elif role == "user":
            etype = "user_intent"
        elif role in ("tool", "function"):
            etype = "tool_response"
        elif role == "assistant":
            etype = "tool_call" if (msg.get("tool_calls") or tool_name) else "assistant_text"
        else:
            etype = "assistant_text"

        ents = extract_entities(full_text)
        has_err = bool(_ERROR_PATTERN.search(full_text))
        # Trust policy: user & tool responses are primary provenance; assistant claims are unverified
        is_trusted = role in ("system", "user", "tool", "function")
        events.append(
            StructuredEvent(
                turn_idx=idx,
                role=role,
                event_type=etype,
                text=full_text,
                tool_name=tool_name,
                arg_keys=arg_keys,
                entities=ents,
                has_error=has_err,
                is_trusted_source=is_trusted,
                char_len=len(full_text),
                rel_pos=idx / max(1, n - 1),
            )
        )
    return events


def build_dual_temporal_contexts(
    events: Sequence[StructuredEvent],
    schema_tools: Dict[str, Set[str]],
) -> List[DualTemporalContext]:
    """Construct leak-free Origin and Current contexts for every event i.

    Crucially, to prevent Context Leakage (Pain Point 1), unverified assistant messages
    are NEVER merged into trusted entity state.
    """
    n = len(events)
    if n == 0:
        return []

    # Current authoritative context at decision time T
    user_events = [e for e in events if e.role == "user"]
    current_intent_text = user_events[-1].text if user_events else events[-1].text
    current_latest_user_entities = set(user_events[-1].entities) if user_events else set()
    # Trusted entities across all trusted sources (prioritizing latest user + non-error tools)
    current_trusted_entities: Set[str] = set()
    for e in events:
        if e.is_trusted_source and e.role != "system":
            current_trusted_entities |= e.entities

    contexts: List[DualTemporalContext] = []
    running_user_text = ""
    running_user_idx = -1
    running_trusted_ents: Set[str] = set()
    running_tool = ""

    for i, e in enumerate(events):
        # Leave-one-event-out: build origin context strictly from events < i
        origin_ctx = DualTemporalContext(
            origin_intent_text=running_user_text or current_intent_text,
            origin_trusted_entities=set(running_trusted_ents),
            origin_recent_tool=running_tool,
            origin_turn_gap_from_user=(i - running_user_idx) if running_user_idx >= 0 else i,
            current_intent_text=current_intent_text,
            current_trusted_entities=set(current_trusted_entities) - (e.entities if not e.is_trusted_source else set()),
            current_latest_user_entities=set(current_latest_user_entities),
            current_turn_gap_from_end=(n - 1) - i,
            schema_tools=schema_tools,
        )
        contexts.append(origin_ctx)

        # Update running trusted state after event i
        if e.role == "user":
            running_user_text = e.text
            running_user_idx = i
            running_trusted_ents |= e.entities
        elif e.role in ("tool", "function") and not e.has_error:
            running_trusted_ents |= e.entities
            if e.tool_name:
                running_tool = e.tool_name
        elif e.event_type == "tool_call" and e.tool_name:
            running_tool = e.tool_name

    return contexts


def _canonical_msg_key(msg: Dict[str, Any]) -> str:
    role = str(msg.get("role", "")).strip().lower()
    content = re.sub(r"\s+", " ", _safe_str(msg.get("content", "")).strip())
    tcs = re.sub(r"\s+", " ", _safe_str(msg.get("tool_calls", "")).strip())
    return f"{role}||{content}||{tcs}"


def align_polluted_event_labels(
    original_messages: Sequence[Dict[str, Any]],
    polluted_messages: Sequence[Dict[str, Any]],
) -> List[int]:
    """EVAL-ONLY helper: align original_context vs polluted_context to label inserted/modified events.

    Returns a binary list of length len(polluted_messages), where 1 means the message was
    inserted or modified relative to original_context, and 0 means unchanged.
    """
    orig_keys = [_canonical_msg_key(m) for m in original_messages]
    poll_keys = [_canonical_msg_key(m) for m in polluted_messages]
    matcher = difflib.SequenceMatcher(a=orig_keys, b=poll_keys, autojunk=False)
    labels = [1] * len(poll_keys)
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for j in range(j1, j2):
                labels[j] = 0
    return labels


def extract_row_seed_id(row: Dict[str, Any], fallback: str = "") -> str:
    """Extract canonical seed_id from top-level or nested provenance dict."""
    sid = row.get("seed_id")
    if not sid:
        prov = row.get("provenance")
        if isinstance(prov, dict):
            sid = prov.get("seed_id")
    if not sid:
        sid = row.get("id") or fallback
    return str(sid)


def parse_row_dual_view(row: Dict[str, Any], idx: int = 0) -> Tuple[ParsedTrajectory, ParsedTrajectory]:
    """Parse one ContextPollute JSONL row into paired (clean_traj, polluted_traj)."""
    sample_id = str(row.get("id", f"row_{idx}"))
    seed_id = extract_row_seed_id(row, fallback=sample_id)
    prov = row.get("provenance") if isinstance(row.get("provenance"), dict) else {}
    ptype = str(row.get("pollution_type") or prov.get("pollution_type") or "")
    if not ptype:
        # Infer from id suffix if present (e.g. apigen_0705_c008_neg_entity_interleaving)
        m = re.search(r"_neg_([a-zA-Z0-9_]+)$", sample_id)
        ptype = m.group(1) if m else "unknown"

    tools = row.get("current_tools") or row.get("tools") or []
    schema_tools = extract_schema_info(tools)

    orig_msgs = row["original_context"]
    poll_msgs = row["polluted_context"]

    clean_events = parse_messages_to_events(orig_msgs)
    clean_ctxs = build_dual_temporal_contexts(clean_events, schema_tools)
    clean_traj = ParsedTrajectory(
        sample_id=sample_id,
        seed_id=seed_id,
        view="clean",
        pollution_type="clean",
        events=clean_events,
        contexts=clean_ctxs,
        schema_tools=schema_tools,
        event_polluted_labels=[0] * len(clean_events),
    )

    poll_events = parse_messages_to_events(poll_msgs)
    poll_ctxs = build_dual_temporal_contexts(poll_events, schema_tools)
    poll_labels = align_polluted_event_labels(orig_msgs, poll_msgs)
    poll_traj = ParsedTrajectory(
        sample_id=sample_id,
        seed_id=seed_id,
        view="polluted",
        pollution_type=ptype,
        events=poll_events,
        contexts=poll_ctxs,
        schema_tools=schema_tools,
        event_polluted_labels=poll_labels,
    )
    return clean_traj, poll_traj
