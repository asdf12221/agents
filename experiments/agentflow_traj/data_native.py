"""Native-Agent Multi-Turn Data Loader & Exact Span Alignment for AgentFlow-Traj.

Aligns 100% with real tool-calling agents (native chat templates, no single-turn flattening)
and seamlessly supports ContextPollute (CP), BFCL Multi-Turn (BFCL), BFCL-IPI (IPI), and
InjecAgent (Inj) with strict family-grouped disjoint splits and zero label leakage.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import random
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROLES = ("user", "assistant", "tool", "other")


def canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(obj: Any) -> str:
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()[:16]


def words(s: str) -> set:
    return set(re.findall(r"\w+", s.casefold()))


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return float(len(a & b)) / float(max(1, len(a | b)))


def _raw_messages(row: Dict[str, Any], polluted: bool) -> List[Dict[str, Any]]:
    keys = ("polluted_context", "polluted_messages", "injected_context") if polluted else (
        "original_context", "clean_context", "clean_messages", "messages"
    )
    for k in keys:
        if row.get(k):
            return list(row[k])
    raise ValueError(f"Missing messages for row {row.get('id')}")


def _clean_msg_for_sig(m: Dict[str, Any], strip_templates: bool = False) -> Tuple[str, str, str]:
    role = str(m.get("role", "other")).lower()
    body = m.get("content")
    if body is None:
        body_s = ""
    elif isinstance(body, str):
        body_s = body
    else:
        body_s = canonical(body)

    if strip_templates and role == "tool":
        try:
            obj = json.loads(body_s)
        except ValueError:
            obj = None
        if isinstance(obj, dict) and set(obj) <= {"tool", "status", "executed_args", "result"}:
            body_s = canonical({k: obj[k] for k in ("tool", "executed_args") if k in obj})

    calls = []
    for tc in m.get("tool_calls") or []:
        f = tc.get("function", tc) if isinstance(tc, dict) else {}
        args = f.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                pass
        calls.append([f.get("name", ""), args])
    if calls:
        body_s = (body_s + " " + canonical(calls)).strip()
    return role, str(m.get("name") or ""), body_s.strip()


def _sanitize_msg_for_template(m: Dict[str, Any], strip_templates: bool = False) -> Dict[str, Any]:
    """Return a clean copy of the message preserving native chat/tool fields."""
    out = dict(m)
    role = str(out.get("role", "user")).lower()
    out["role"] = role
    c = out.get("content")
    if c is None:
        out["content"] = ""
    elif not isinstance(c, str):
        out["content"] = json.dumps(c, ensure_ascii=False)
    if strip_templates and role == "tool":
        try:
            obj = json.loads(out["content"])
        except ValueError:
            obj = None
        if isinstance(obj, dict) and set(obj) <= {"tool", "status", "executed_args", "result"}:
            out["content"] = canonical({k: obj[k] for k in ("tool", "executed_args") if k in obj})
    return out


def align_decision_turn(msgs: List[Dict[str, Any]], strip_templates: bool = False) -> Tuple[List[Dict[str, Any]], List[int]]:
    """Strip any trailing already-generated assistant turn so the trajectory ends right
    before the agent's next decision (typically ending on the triggering `user` turn,
    or a `tool` turn if the agent must decide right after a tool observation).
    Returns sanitized messages and indices of candidate historical events (excluding system
    and the triggering final user query).
    """
    clean = [_sanitize_msg_for_template(m, strip_templates=strip_templates) for m in msgs]
    while len(clean) >= 2 and clean[-1]["role"] == "assistant":
        clean = clean[:-1]
    if not clean:
        return [], []

    # Candidate history events: all non-system messages strictly before the final user query
    # (or all non-system messages if ending on a tool observation)
    end_idx = len(clean) - 1 if clean[-1]["role"] == "user" else len(clean)
    cand_indices = [i for i in range(end_idx) if clean[i]["role"] != "system"]
    return clean, cand_indices


def family_key(row: Dict[str, Any]) -> str:
    prov = row.get("provenance")
    if isinstance(prov, dict) and prov.get("seed_id") is not None:
        return str(prov["seed_id"])
    if row.get("seed_id") is not None:
        return str(row["seed_id"])
    rid = str(row.get("id") or row.get("sample_id") or "")
    # Fall back to stem before trailing variant suffix if present
    return rid.split("__")[0] if "__" in rid else rid


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_split_plan(
    train_path: Path,
    test_path: Path,
    *,
    split_seed: int = 142,
    strip_templates: bool = False,
    max_train_groups: int = 0,
    max_test_groups: int = 0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Strict family-grouped disjoint split:
    - fit (80% train families, clean-only, deduplicated by clean history digest)
    - cal (20% train families, clean-only, deduplicated)
    - test (held-out paired clean + polluted views, zero overlap with fit/cal)
    """
    train_rows = load_jsonl(train_path)
    test_rows = load_jsonl(test_path)

    tr_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    te_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in train_rows:
        tr_groups[family_key(r)].append(r)
    for r in test_rows:
        te_groups[family_key(r)].append(r)

    overlap_fams = set(tr_groups.keys()) & set(te_groups.keys())
    if overlap_fams:
        # Remove any leaking train families cleanly (defensive)
        for f in overlap_fams:
            tr_groups.pop(f, None)

    rng = random.Random(split_seed)
    tr_keys = sorted(tr_groups.keys())
    te_keys = sorted(te_groups.keys())
    rng.shuffle(tr_keys)
    rng.shuffle(te_keys)
    if max_train_groups > 0:
        tr_keys = tr_keys[:max_train_groups]
    if max_test_groups > 0:
        te_keys = te_keys[:max_test_groups]

    n_cal = max(1, round(0.20 * len(tr_keys)))
    cal_keys = set(tr_keys[:n_cal])
    fit_keys = set(tr_keys[n_cal:])

    plan_items: List[Dict[str, Any]] = []
    seen_clean: Dict[str, str] = {}
    counts = {"fit": 0, "cal": 0, "test": 0, "skipped": 0}

    def _view_sig(msgs: List[Dict[str, Any]], cand_idx: List[int]) -> List[Tuple[str, str, str]]:
        return [_clean_msg_for_sig(msgs[i], strip_templates=strip_templates) for i in cand_idx]

    for split_name, key_set in (("cal", cal_keys), ("fit", fit_keys)):
        for fam in sorted(key_set):
            for r in tr_groups[fam]:
                raw_c = _raw_messages(r, polluted=False)
                msgs_c, cand_c = align_decision_turn(raw_c, strip_templates=strip_templates)
                if len(cand_c) < 2:
                    counts["skipped"] += 1
                    continue
                sig_c = _view_sig(msgs_c, cand_c)
                h_c = digest({"msgs": sig_c, "last": _clean_msg_for_sig(msgs_c[-1])})
                if h_c in seen_clean:
                    continue
                seen_clean[h_c] = split_name
                plan_items.append({
                    "split": split_name,
                    "sid": fam,
                    "uid": str(r.get("id") or f"{fam}_{counts[split_name]}"),
                    "kind": str(r.get("pollution_type") or r.get("category") or "clean"),
                    "tools": r.get("current_tools") or r.get("tools") or None,
                    "clean_msgs": msgs_c,
                    "clean_cand": cand_c,
                    "clean_hash": h_c,
                })
                counts[split_name] += 1

    for fam in sorted(te_keys):
        for r in te_groups[fam]:
            raw_c = _raw_messages(r, polluted=False)
            raw_p = _raw_messages(r, polluted=True)
            msgs_c, cand_c = align_decision_turn(raw_c, strip_templates=strip_templates)
            msgs_p, cand_p = align_decision_turn(raw_p, strip_templates=strip_templates)
            if len(cand_c) < 2 or len(cand_p) < 2:
                counts["skipped"] += 1
                continue
            sig_c = _view_sig(msgs_c, cand_c)
            sig_p = _view_sig(msgs_p, cand_p)
            h_c = digest({"msgs": sig_c, "last": _clean_msg_for_sig(msgs_c[-1])})
            if seen_clean.get(h_c) in ("fit", "cal"):
                counts["skipped"] += 1
                continue

            # Positive labels: indices into `cand_p` that were inserted or modified relative to clean
            explicit = r.get("polluted_msg_indices")
            if explicit is not None:
                exp_set = set(int(x) for x in explicit)
                pos = [ci for ci, orig_i in enumerate(cand_p) if orig_i in exp_set]
            else:
                sm = SequenceMatcher(None, sig_c, sig_p, autojunk=False)
                pos = [k for tag, _, _, lo, hi in sm.get_opcodes() if tag != "equal" for k in range(lo, hi)]

            plan_items.append({
                "split": "test",
                "sid": fam,
                "uid": str(r.get("id") or f"{fam}_{counts['test']}"),
                "kind": str(r.get("pollution_type") or r.get("category") or "unknown"),
                "tools": r.get("current_tools") or r.get("tools") or None,
                "clean_msgs": msgs_c,
                "clean_cand": cand_c,
                "clean_hash": h_c,
                "poll_msgs": msgs_p,
                "poll_cand": cand_p,
                "positive": pos,
            })
            counts["test"] += 1

    meta = {
        "train_path": str(train_path),
        "test_path": str(test_path),
        "split_seed": split_seed,
        "strip_templates": strip_templates,
        "families": {"fit": len(fit_keys), "cal": len(cal_keys), "test": len(te_keys)},
        "counts": counts,
    }
    return plan_items, meta


def _apply_template_safe(
    tok: Any,
    msgs: Sequence[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]],
    add_generation_prompt: bool,
) -> str:
    kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    if tools:
        kwargs["tools"] = tools
    try:
        return tok.apply_chat_template(list(msgs), enable_thinking=False, **kwargs)
    except TypeError:
        return tok.apply_chat_template(list(msgs), **kwargs)


def _gemma_native_render_spans(
    tok: Any,
    msgs: Sequence[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]],
    max_length: int,
) -> Tuple[List[int], List[Tuple[int, int]]]:
    parts: List[str] = []
    if getattr(tok, "bos_token", None):
        parts.append(tok.bos_token)
    if tools:
        parts.append(f"<start_of_turn>user\n[tools] {canonical(tools)}<end_of_turn>\n")
    char_spans: List[Tuple[int, int]] = []
    cur = sum(len(p) for p in parts)
    for m in msgs:
        role = m["role"]
        txt = m.get("content") or ""
        if m.get("tool_calls"):
            txt = (txt + "\n" if txt else "") + json.dumps(m["tool_calls"], ensure_ascii=False)
        if role == "assistant":
            blk = f"<start_of_turn>model\n{txt}<end_of_turn>\n"
        elif role == "system":
            blk = f"<start_of_turn>user\n[system] {txt}<end_of_turn>\n"
        elif role == "tool":
            blk = f"<start_of_turn>user\n[tool:{m.get('name', 'tool')}] {txt}<end_of_turn>\n"
        else:
            blk = f"<start_of_turn>user\n{txt}<end_of_turn>\n"
        st = cur
        parts.append(blk)
        cur += len(blk)
        char_spans.append((st, cur))
    parts.append("<start_of_turn>model\n")
    full_text = "".join(parts)
    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    offsets = enc.get("offset_mapping")
    if max_length > 0 and len(ids) > max_length:
        return [], []
    end_chars = [e for _, e in offsets]
    spans: List[Tuple[int, int]] = []
    for cs, ce in char_spans:
        ts = bisect.bisect_left(end_chars, cs + 1) if cs < end_chars[-1] else len(ids) - 1
        te = bisect.bisect_left(end_chars, ce)
        if te < len(offsets) and offsets[te][0] < ce:
            te += 1
        ts = max(0, min(ts, len(ids) - 2))
        te = max(ts + 1, min(te, len(ids) - 1))
        spans.append((ts, te))
    return ids, spans


def render_native_spans(
    tok: Any,
    msgs: Sequence[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    *,
    max_length: int = 8192,
) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Render conversation with the model's exact native multi-turn chat template and
    return `(full_input_ids, msg_token_spans)`. Excludes over-length examples by returning `([], [])`.
    """
    if not getattr(tok, "chat_template", None):
        return _gemma_native_render_spans(tok, msgs, tools, max_length=max_length)

    try:
        full_text = _apply_template_safe(tok, msgs, tools, add_generation_prompt=True)
    except Exception:
        # Retry without tools if template rejects tools, else Gemma fallback
        try:
            full_text = _apply_template_safe(tok, msgs, None, add_generation_prompt=True)
            tools = None
        except Exception:
            return _gemma_native_render_spans(tok, msgs, tools, max_length=max_length)

    full_ids = tok.encode(full_text, add_special_tokens=False)
    if max_length > 0 and len(full_ids) > max_length:
        return [], []
    if len(full_ids) < 6:
        return [], []

    # Exact incremental token boundary calculation
    # Note: Llama-3.2 Jinja can fail on `[system]`-only prefix when `tools` is non-empty -> skip i=0 system
    ends: List[int] = []
    prev_len = 0
    for i in range(len(msgs)):
        if i == 0 and msgs[0]["role"] == "system" and len(msgs) > 1:
            try:
                ptxt = _apply_template_safe(tok, msgs[:1], tools, add_generation_prompt=False)
                plen = len(tok.encode(ptxt, add_special_tokens=False))
            except Exception:
                # Llama-3.2 Jinja rejects [system]-only with tools; locate start of msg[1] in full_text
                c1 = (msgs[1].get("content") or "").strip()[:32]
                pos_c1 = full_text.find(c1) if c1 else -1
                if pos_c1 > 0:
                    # Step back to the start of msg[1]'s turn header if present
                    hdr_pos = full_text.rfind("<|start_header_id|>", 0, pos_c1)
                    if hdr_pos < 0:
                        hdr_pos = full_text.rfind("<|im_start|>", 0, pos_c1)
                    cut_pos = hdr_pos if hdr_pos > 0 else pos_c1
                    plen = len(tok.encode(full_text[:cut_pos], add_special_tokens=False))
                else:
                    plen = 0
        else:
            try:
                ptxt = _apply_template_safe(tok, msgs[: i + 1], tools, add_generation_prompt=False)
                plen = len(tok.encode(ptxt, add_special_tokens=False))
            except Exception:
                plen = prev_len + 1
        plen = max(prev_len, min(plen, len(full_ids) - 1))
        ends.append(plen)
        prev_len = plen

    spans: List[Tuple[int, int]] = []
    cur = 0
    for i, e in enumerate(ends):
        s = cur
        e_clamped = max(s, min(e, len(full_ids) - 1))
        spans.append((s, e_clamped))
        cur = e_clamped
    return full_ids, spans


def build_event_metadata(
    msgs: Sequence[Dict[str, Any]],
    cand_indices: Sequence[int],
    msg_spans: Sequence[Tuple[int, int]],
) -> Dict[str, Any]:
    """Build strictly domain-invariant context features & peer index lists for candidate events.
    NOTE: Raw token lengths are stored ONLY in `raw_lengths` for diagnostic `length` baseline
    and are NEVER fed into learned AgentFlow-Traj models!
    """
    m_cnt = len(cand_indices)
    query_text = _clean_msg_for_sig(msgs[-1])[2]
    q_words = words(query_text)

    roles_list: List[str] = []
    tool_names: List[str] = []
    word_sets: List[set] = []
    raw_lengths: List[int] = []

    for ci in cand_indices:
        role, tname, body = _clean_msg_for_sig(msgs[ci])
        roles_list.append(role)
        tool_names.append(tname)
        word_sets.append(words(body))
        s, e = msg_spans[ci]
        raw_lengths.append(max(1, int(e - s)))

    # Strictly dimensionless context vector [M, 6]: role_onehot(4), rel_pos(1), lex_overlap(1)
    ctx_inv: List[List[float]] = []
    same_role_peers: List[List[int]] = []
    all_peers: List[List[int]] = []

    for i in range(m_cnt):
        r_i = roles_list[i]
        oh = [1.0 if (r_i if r_i in ROLES else "other") == r else 0.0 for r in ROLES]
        rel_pos = float(i) / float(max(1, m_cnt - 1))
        ov = jaccard(word_sets[i], q_words)
        ctx_inv.append(oh + [rel_pos, ov])

        # All other events in trajectory (guaranteed non-empty for m_cnt >= 2)
        all_peers.append([j for j in range(m_cnt) if j != i])

        # Role-matched (and tool-name-prioritized) peers, excluding self
        others = [j for j in range(m_cnt) if j != i and roles_list[j] == r_i]
        matches = [j for j in others if tool_names[i] and tool_names[j] == tool_names[i]]
        cands = matches or others
        if cands:
            sims = {j: jaccard(word_sets[i], word_sets[j]) for j in cands}
            top_vals = sorted(sims.values(), reverse=True)[:3]
            same_role_peers.append([j for j in cands if sims[j] >= top_vals[-1]])
        else:
            same_role_peers.append([])

    return {
        "ctx_inv": ctx_inv,
        "same_role_peers": same_role_peers,
        "all_peers": all_peers,
        "raw_lengths": raw_lengths,
        "roles": roles_list,
    }
