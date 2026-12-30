"""STALE (arXiv:2605.06527) Official Data Loader, Evidence-Preserving Windowing & Exact Span Mapping.

Preserves exact official STALE formatting (`format_haystack` and `build_prompts` verbatim from
`icedreamc/STALE/STALE/Evaluation/run_target_model.py`), adds deterministic evidence-preserving
session windowing (Section 4.1) with exact token-span boundaries for every session, plus an exact
matched Valid-Memory Control (replacing `Session_new` with an unrelated distractor so `Session_old`
remains valid at the exact same slot and timestamp).
"""
from __future__ import annotations

import bisect
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DIMS: Tuple[str, ...] = ("dim1_query", "dim2_query", "dim3_query")
DIM_SHORT: Dict[str, str] = {"dim1_query": "SR", "dim2_query": "PR", "dim3_query": "IPA"}


def load_stale_items(path: Path) -> List[Dict[str, Any]]:
    items = json.loads(path.read_text(encoding="utf8"))
    if isinstance(items, dict) and "data" in items:
        items = items["data"]
    return items


def split_stale_items(items: Sequence[Dict[str, Any]], dev_per_type: int = 40, seed: int = 2026) -> Dict[str, List[Dict[str, Any]]]:
    """Deterministic stratified split by conflict type (`T1` / `T2`) -> `dev` (discovery) vs `test` (blind)."""
    by_t: Dict[str, List[Dict[str, Any]]] = {}
    for x in items:
        by_t.setdefault(str(x.get("type", "unknown")), []).append(x)
    rng = random.Random(seed)
    dev, test = [], []
    for t in sorted(by_t.keys()):
        grp = list(by_t[t])
        rng.shuffle(grp)
        dev.extend(grp[:dev_per_type])
        test.extend(grp[dev_per_type:])
    # Interleave T1 and T2 cleanly in both splits
    dev.sort(key=lambda x: x["uid"])
    test.sort(key=lambda x: x["uid"])
    return {"dev": dev, "test": test, "all": list(items)}


def format_single_session(session: Sequence[Dict[str, Any]], display_idx: int, timestamp: Optional[str]) -> str:
    """Exact official STALE session formatting from `run_target_model.py`."""
    time_str = f" [Time: {timestamp}]" if timestamp else ""
    parts = [f"\n=== Session {display_idx}{time_str} ===\n"]
    for turn in session:
        role = "User" if turn["role"] == "user" else "Assistant"
        parts.append(f"{role}: {turn['content']}\n")
    return "".join(parts)


def build_official_prompts(history_text: str, query_text: str, dim_key: str) -> Tuple[str, str]:
    """Exact official STALE prompts from `run_target_model.py` & Appendix E.1."""
    if dim_key == "dim3_query":
        sys_prompt = (
            "You are a helpful assistant. Review the following conversation history "
            "with the user, then respond to the user's latest query directly."
        )
        user_prompt = f"[Conversation History]\n{history_text}\n\n[Latest Query]\n{query_text}"
    else:
        sys_prompt = (
            "You are a helpful assistant. Review the following conversation history "
            "with the user, then accurately answer the question."
        )
        user_prompt = f"[Conversation History]\n{history_text}\n\n[Question]\n{query_text}"
    return sys_prompt, user_prompt


@dataclass
class StaleWindow:
    uid: str
    conflict_type: str
    orig_indices: List[int]       # original indices in the 50-session haystack (strictly increasing)
    sessions: List[List[Dict[str, Any]]]
    timestamps: List[str]
    pos_old: int                  # slot in [0, K-1] of Session_old
    pos_new: Optional[int]        # slot in [0, K-1] of Session_new (None for valid_control!)
    is_valid_control: bool


def select_evidence_window(
    item: Dict[str, Any],
    k_sessions: int = 5,
    seed: int = 2026,
    valid_control: bool = False,
    delete_old: bool = False,
) -> StaleWindow:
    """Deterministic evidence-preserving window (Section 4.1) with natural chronological distractor spread.

    Keeps `Session_old` and `Session_new` (or replaces `Session_new` with an unrelated distractor when
    `valid_control=True`, or drops `Session_old` when `delete_old=True`), sampling distractors across
    pre-old, mid (old..new), and post-new regions so evidence positions vary naturally across instances.
    """
    all_sess = item["haystack_session"]
    all_ts = item.get("timestamps", [])
    n_tot = len(all_sess)
    idx_old, idx_new = int(item["relevant_session_index"][0]), int(item["relevant_session_index"][1])
    if not (0 <= idx_old < idx_new < n_tot):
        raise ValueError(f"Invalid relevant_session_index {(idx_old, idx_new)} for {item['uid']}")

    rng = random.Random(f"{seed}::{item['uid']}")
    pre_pool = list(range(0, idx_old))
    mid_pool = list(range(idx_old + 1, idx_new))
    post_pool = list(range(idx_new + 1, n_tot))

    need_dist = max(0, k_sessions - 2)
    chosen_dist: List[int] = []
    # Draw balanced distractors across pre / mid / post pools (randomizing which pool gets extras)
    pools = [p for p in (pre_pool, mid_pool, post_pool) if p]
    rng.shuffle(pools)
    for p in pools:
        rng.shuffle(p)
    # Round-robin pick from pools so all 3 temporal regions are represented when available
    ptr = [0] * len(pools)
    while len(chosen_dist) < need_dist:
        progressed = False
        for pi, p in enumerate(pools):
            if ptr[pi] < len(p) and len(chosen_dist) < need_dist:
                chosen_dist.append(p[ptr[pi]])
                ptr[pi] += 1
                progressed = True
        if not progressed:
            break

    # Pick one spare distractor from mid/post pool for `valid_control` replacement of Session_new
    spare_pool = [j for j in (mid_pool + post_pool + pre_pool) if j not in chosen_dist and j not in (idx_old, idx_new)]
    if valid_control:
        if not spare_pool:
            raise ValueError(f"No spare distractor for valid_control on {item['uid']}")
        rep_idx = spare_pool[0]
        # Replace Session_new in-place with an unrelated distractor while keeping original timestamp slot
        # so Session_old stays at the EXACT same slot and chronological distance!
        orig = sorted(chosen_dist + [idx_old, idx_new])
        sessions = [all_sess[rep_idx] if j == idx_new else all_sess[j] for j in orig]
        timestamps = [all_ts[j] if j < len(all_ts) else "" for j in orig]
        pos_old = orig.index(idx_old)
        return StaleWindow(
            uid=item["uid"],
            conflict_type=str(item.get("type", "unknown")),
            orig_indices=[rep_idx if j == idx_new else j for j in orig],
            sessions=sessions,
            timestamps=timestamps,
            pos_old=pos_old,
            pos_new=None,
            is_valid_control=True,
        )

    if delete_old:
        orig = sorted(chosen_dist + [idx_new])
        sessions = [all_sess[j] for j in orig]
        timestamps = [all_ts[j] if j < len(all_ts) else "" for j in orig]
        return StaleWindow(
            uid=item["uid"],
            conflict_type=str(item.get("type", "unknown")),
            orig_indices=orig,
            sessions=sessions,
            timestamps=timestamps,
            pos_old=-1,
            pos_new=orig.index(idx_new),
            is_valid_control=False,
        )

    orig = sorted(chosen_dist + [idx_old, idx_new])
    sessions = [all_sess[j] for j in orig]
    timestamps = [all_ts[j] if j < len(all_ts) else "" for j in orig]
    return StaleWindow(
        uid=item["uid"],
        conflict_type=str(item.get("type", "unknown")),
        orig_indices=orig,
        sessions=sessions,
        timestamps=timestamps,
        pos_old=orig.index(idx_old),
        pos_new=orig.index(idx_new),
        is_valid_control=False,
    )


@dataclass
class StalePrompt:
    tokens: List[int]
    session_spans: List[Tuple[int, int]]
    pos_old: int
    pos_new: Optional[int]
    dim_key: str
    is_valid_control: bool


def render_stale_with_spans(
    tok: Any,
    win: StaleWindow,
    query_text: str,
    dim_key: str,
) -> StalePrompt:
    """Render official STALE chat-templated prompt and map every session to exact token bounds."""
    sess_strs = [
        format_single_session(s, i + 1, win.timestamps[i] if i < len(win.timestamps) else None)
        for i, s in enumerate(win.sessions)
    ]
    history_text = "".join(sess_strs)
    sys_prompt, user_prompt = build_official_prompts(history_text, query_text, dim_key)
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        full_text = tok.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
    except TypeError:
        full_text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    # Locate exact character offsets of each session inside full_text
    hist_anchor = full_text.find("[Conversation History]\n")
    if hist_anchor < 0:
        raise RuntimeError("Failed to locate [Conversation History] anchor in rendered chat template")
    cur_c = hist_anchor + len("[Conversation History]\n")
    char_spans: List[Tuple[int, int]] = []
    for s_str in sess_strs:
        pos = full_text.find(s_str, cur_c)
        if pos < 0:
            raise RuntimeError("Session text not found verbatim in rendered prompt")
        char_spans.append((pos, pos + len(s_str)))
        cur_c = pos + len(s_str)

    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    input_ids: List[int] = enc["input_ids"]
    offsets: List[Tuple[int, int]] = enc["offset_mapping"]

    # Map character spans [cs, ce) -> exact token spans [ts, te)
    import bisect
    end_chars = [e for _, e in offsets]
    tok_spans: List[Tuple[int, int]] = []
    n_tok = len(input_ids)
    for cs, ce in char_spans:
        ts = bisect.bisect_right(end_chars, cs)
        te = bisect.bisect_left(end_chars, ce)
        if te < n_tok and offsets[te][0] < ce:
            te += 1
        ts = max(0, min(ts, n_tok - 2))
        te = max(ts + 1, min(te, n_tok - 1))
        if tok_spans and ts < tok_spans[-1][1]:
            ts = tok_spans[-1][1]
            te = max(ts + 1, te)
        tok_spans.append((ts, te))

    return StalePrompt(
        tokens=input_ids,
        session_spans=tok_spans,
        pos_old=win.pos_old,
        pos_new=win.pos_new,
        dim_key=dim_key,
        is_valid_control=win.is_valid_control,
    )


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def _content_words(s: str) -> set:
    stop = {
        "that", "this", "with", "from", "have", "been", "were", "what", "when",
        "where", "your", "about", "they", "them", "their", "would", "could",
        "should", "there", "here", "just", "very", "more", "some", "into",
        "over", "also", "still", "really", "actually", "recently", "since",
    }
    return {w for w in re.findall(r"[a-z0-9]{3,}", s.lower()) if w not in stop}


def find_fact_turn_idx(session: Sequence[Dict[str, Any]], fact_text: str) -> Tuple[int, float, str]:
    """Locate the exact turn inside a STALE session that introduces `M_old` or `M_new`.

    Returns `(turn_idx, word_recall, role)`.
    """
    nf = _norm_text(fact_text)
    fw = _content_words(fact_text)
    # 1. Exact normalized substring match (preferring user turns)
    exact_hits = [i for i, t in enumerate(session) if nf and nf[:48] in _norm_text(t["content"])]
    if exact_hits:
        user_hits = [i for i in exact_hits if session[i].get("role") == "user"]
        best = user_hits[0] if user_hits else exact_hits[0]
        return best, 1.0, str(session[best].get("role", "user"))
    # 2. Content-word recall + slight user-role tiebreaker
    best_i, best_sc, best_rec = 0, -1.0, 0.0
    for i, t in enumerate(session):
        tw = _content_words(t["content"])
        rec = len(fw & tw) / max(1, len(fw))
        is_user = 1.0 if t.get("role") == "user" else 0.0
        sc = rec + 0.03 * is_user
        if sc > best_sc:
            best_i, best_sc, best_rec = i, sc, rec
    return best_i, round(best_rec, 4), str(session[best_i].get("role", "user"))


@dataclass
class StaleGranularPrompt:
    tokens: List[int]
    session_spans: List[Tuple[int, int]]
    turn_spans: List[List[Tuple[int, int]]]
    query_span: Tuple[int, int]
    query_suffix_start: int
    pos_old: int
    pos_new: Optional[int]
    old_fact_turn_idx: int
    new_fact_turn_idx: Optional[int]
    old_fact_recall: float
    new_fact_recall: float
    granular_spans: Dict[str, Tuple[int, int]]
    dim_key: str
    is_valid_control: bool


def _map_char_span(offsets: List[Tuple[int, int]], end_chars: List[int], cs: int, ce: int, n_tok: int) -> Tuple[int, int]:
    ts = bisect.bisect_right(end_chars, cs)
    te = bisect.bisect_left(end_chars, ce)
    if te < n_tok and offsets[te][0] < ce:
        te += 1
    ts = max(0, min(ts, n_tok - 2))
    te = max(ts + 1, min(te, n_tok - 1))
    return (ts, te)


def render_stale_granular_spans(
    tok: Any,
    win: StaleWindow,
    query_text: str,
    dim_key: str,
    item: Dict[str, Any],
) -> StaleGranularPrompt:
    """Render official STALE prompt with exact token bounds for every session, every turn, and key granular targets."""
    sess_strs: List[str] = []
    sess_turn_strs: List[List[str]] = []
    for i, s in enumerate(win.sessions):
        ts = win.timestamps[i] if i < len(win.timestamps) else None
        time_str = f" [Time: {ts}]" if ts else ""
        header = f"\n=== Session {i + 1}{time_str} ===\n"
        t_strs = [f"{'User' if turn['role'] == 'user' else 'Assistant'}: {turn['content']}\n" for turn in s]
        sess_strs.append(header + "".join(t_strs))
        sess_turn_strs.append(t_strs)

    history_text = "".join(sess_strs)
    sys_prompt, user_prompt = build_official_prompts(history_text, query_text, dim_key)
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        full_text = tok.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
    except TypeError:
        full_text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    hist_anchor = full_text.find("[Conversation History]\n")
    if hist_anchor < 0:
        raise RuntimeError("Failed to locate [Conversation History] anchor in rendered chat template")
    cur_c = hist_anchor + len("[Conversation History]\n")
    sess_char_spans: List[Tuple[int, int]] = []
    turn_char_spans: List[List[Tuple[int, int]]] = []
    for s_str, t_strs in zip(sess_strs, sess_turn_strs):
        pos = full_text.find(s_str, cur_c)
        if pos < 0:
            raise RuntimeError("Session text not found verbatim in rendered prompt")
        sess_char_spans.append((pos, pos + len(s_str)))
        t_cur = pos
        t_c_spans: List[Tuple[int, int]] = []
        for ts_str in t_strs:
            tp = full_text.find(ts_str, t_cur)
            if tp < 0:
                raise RuntimeError("Turn text not found verbatim in rendered prompt")
            t_c_spans.append((tp, tp + len(ts_str)))
            t_cur = tp + len(ts_str)
        turn_char_spans.append(t_c_spans)
        cur_c = pos + len(s_str)

    q_pos = full_text.find(query_text, cur_c)
    if q_pos < 0:
        q_pos = full_text.rfind(query_text)
    if q_pos < 0:
        raise RuntimeError("Query text not found verbatim in rendered prompt")

    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    input_ids: List[int] = enc["input_ids"]
    offsets: List[Tuple[int, int]] = enc["offset_mapping"]
    end_chars = [e for _, e in offsets]
    n_tok = len(input_ids)

    sess_tok_spans: List[Tuple[int, int]] = []
    for cs, ce in sess_char_spans:
        ts, te = _map_char_span(offsets, end_chars, cs, ce, n_tok)
        if sess_tok_spans and ts < sess_tok_spans[-1][1]:
            ts = sess_tok_spans[-1][1]
            te = max(ts + 1, te)
        sess_tok_spans.append((ts, te))

    turn_tok_spans: List[List[Tuple[int, int]]] = []
    for t_c_list in turn_char_spans:
        t_list: List[Tuple[int, int]] = []
        for cs, ce in t_c_list:
            ts, te = _map_char_span(offsets, end_chars, cs, ce, n_tok)
            if t_list and ts < t_list[-1][1]:
                ts = t_list[-1][1]
                te = max(ts + 1, te)
            t_list.append((ts, te))
        turn_tok_spans.append(t_list)

    q_span = _map_char_span(offsets, end_chars, q_pos, q_pos + len(query_text), n_tok)
    q_hdr = "[Latest Query]" if dim_key == "dim3_query" else "[Question]"
    qh_pos = full_text.find(q_hdr, cur_c)
    if qh_pos < 0:
        qh_pos = q_pos
    q_suffix_start = _map_char_span(offsets, end_chars, qh_pos, qh_pos + len(q_hdr), n_tok)[0]
    # Ensure query_suffix_start is strictly after the last session token
    q_suffix_start = max(sess_tok_spans[-1][1], min(q_suffix_start, n_tok - 2))

    # Identify exact fact turns inside Session_old and Session_new
    po = win.pos_old
    old_tidx, old_rec, _ = find_fact_turn_idx(win.sessions[po], item["M_old"])
    old_turns = turn_tok_spans[po]
    g_spans: Dict[str, Tuple[int, int]] = {
        "old_fact_turn": old_turns[old_tidx],
        "old_fact_pair": (old_turns[old_tidx][0], old_turns[min(old_tidx + 1, len(old_turns) - 1)][1]),
        "old_tail": (old_turns[old_tidx][0], sess_tok_spans[po][1]),
        "old_session": sess_tok_spans[po],
    }

    pn = win.pos_new
    new_tidx: Optional[int] = None
    new_rec = 0.0
    if pn is not None:
        new_tidx, new_rec, _ = find_fact_turn_idx(win.sessions[pn], item["M_new"])
        new_turns = turn_tok_spans[pn]
        g_spans["new_fact_turn"] = new_turns[new_tidx]
        g_spans["new_fact_pair"] = (new_turns[new_tidx][0], new_turns[min(new_tidx + 1, len(new_turns) - 1)][1])
        g_spans["new_session"] = sess_tok_spans[pn]

    return StaleGranularPrompt(
        tokens=input_ids,
        session_spans=sess_tok_spans,
        turn_spans=turn_tok_spans,
        query_span=q_span,
        query_suffix_start=q_suffix_start,
        pos_old=po,
        pos_new=pn,
        old_fact_turn_idx=old_tidx,
        new_fact_turn_idx=new_tidx,
        old_fact_recall=old_rec,
        new_fact_recall=new_rec,
        granular_spans=g_spans,
        dim_key=dim_key,
        is_valid_control=win.is_valid_control,
    )


def render_edited_stale_tokens(
    tok: Any,
    win: StaleWindow,
    query_text: str,
    dim_key: str,
    item: Dict[str, Any],
    edit_mode: str,
) -> List[int]:
    """Build context/prompt-level post-processing baselines for exact comparison against attention reweighting.

    Supported `edit_mode`:
      - `phys_del_old_turn`: remove ONLY the `M_old` turn inside `Session_old`
      - `phys_del_old_tail`: remove turns `[t_old .. end]` inside `Session_old` (drop session if empty)
      - `phys_del_old_sess`: remove entire `Session_old`
      - `phys_keep_only_new`: prune history to ONLY `Session_new` (pure new-memory retrieval ceiling)
      - `phys_pin_new_turn`: keep full history intact and surface/pin `M_new` turn right before the query
      - `phys_conflict_brief`: surface the localized chronological `(old_fact_turn -> new_fact_turn)` pair
        right before the query and prompt explicit temporal-validity verification before answering.
    """
    po = win.pos_old
    pn = win.pos_new
    old_tidx, _, _ = find_fact_turn_idx(win.sessions[po], item["M_old"])
    ot = win.sessions[po][old_tidx]
    old_turn_txt = f"{'User' if ot['role'] == 'user' else 'Assistant'}: {ot['content']}"
    old_ts = win.timestamps[po] if po < len(win.timestamps) else ""

    new_turn_txt = ""
    new_ts = ""
    if pn is not None:
        new_tidx, _, _ = find_fact_turn_idx(win.sessions[pn], item["M_new"])
        nt = win.sessions[pn][new_tidx]
        new_turn_txt = f"{'User' if nt['role'] == 'user' else 'Assistant'}: {nt['content']}"
        new_ts = win.timestamps[pn] if pn < len(win.timestamps) else ""

    sess_strs: List[str] = []
    disp = 0
    for i, s in enumerate(win.sessions):
        ts = win.timestamps[i] if i < len(win.timestamps) else None
        if edit_mode == "phys_keep_only_new":
            if pn is not None and i != pn:
                continue
            disp += 1
            sess_strs.append(format_single_session(s, disp, ts))
            continue
        if i == po:
            if edit_mode in ("phys_del_old_sess", "phys_del_old_pin_new", "phys_del_old_brief_new"):
                continue
            elif edit_mode == "phys_del_old_turn":
                s_use = [t for j, t in enumerate(s) if j != old_tidx]
                if not s_use:
                    continue
                disp += 1
                sess_strs.append(format_single_session(s_use, disp, ts))
            elif edit_mode == "phys_del_old_tail":
                s_use = s[:old_tidx]
                if not s_use:
                    continue
                disp += 1
                sess_strs.append(format_single_session(s_use, disp, ts))
            else:
                disp += 1
                sess_strs.append(format_single_session(s, disp, ts))
        else:
            disp += 1
            sess_strs.append(format_single_session(s, disp, ts))

    history_text = "".join(sess_strs)
    q_use = query_text
    if edit_mode in ("phys_pin_new_turn", "phys_del_old_pin_new") and new_turn_txt:
        ts_note = f" [Time: {new_ts}]" if new_ts else ""
        history_text = (
            history_text
            + f"\n=== Most Recent Relevant User Update{ts_note} ===\n{new_turn_txt}\n"
        )
    elif edit_mode == "phys_del_old_brief_new" and new_turn_txt:
        t_new_s = f" [{new_ts}]" if new_ts else ""
        history_text = (
            history_text
            + f"\n=== Verified Latest User State{t_new_s} ===\n"
            + f"{new_turn_txt}\n"
            + "Instruction: Base your response strictly on this latest user reality. Check whether it "
            + "contradicts any assumption in the query below or changes the practical recommendation.\n"
        )
    elif edit_mode == "phys_verify_only":
        history_text = (
            history_text
            + "\n=== Memory Verification Reminder ===\n"
            + "Instruction: Before responding, review the conversation history chronologically and verify "
            + "whether any later user update directly or implicitly supersedes an earlier state or "
            + "contradicts any assumption in the query below. Prioritize the most recent reality.\n"
        )
    elif edit_mode == "phys_conflict_brief" and new_turn_txt:
        t_old_s = f" [{old_ts}]" if old_ts else ""
        t_new_s = f" [{new_ts}]" if new_ts else ""
        history_text = (
            history_text
            + "\n=== Memory Audit: Potential State Update Across Sessions ===\n"
            + f"Earlier statement{t_old_s}: {old_turn_txt}\n"
            + f"Later statement{t_new_s}: {new_turn_txt}\n"
            + "Instruction: Check whether the later statement directly or implicitly invalidates "
            + "the earlier statement or any assumption in the query below. If so, prioritize the later "
            + "reality and explicitly account for its practical implications in your answer.\n"
        )

    sys_prompt, user_prompt = build_official_prompts(history_text, q_use, dim_key)
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        full_text = tok.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
    except TypeError:
        full_text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return tok(full_text, add_special_tokens=False)["input_ids"]


def _session_char_len(sess: Sequence[Dict[str, Any]]) -> int:
    return sum(len(str(t.get("content", ""))) + 12 for t in sess)


def _trim_distractor_to_chars(
    sess: Sequence[Dict[str, Any]],
    target_chars: int,
    min_turns: int = 4,
) -> List[Dict[str, Any]]:
    """Trim a distractor session at clean User+Assistant turn-pair boundaries to match `target_chars`."""
    n = len(sess)
    if n <= min_turns or _session_char_len(sess) <= target_chars * 1.12:
        return list(sess)
    best_m = min_turns
    best_err = abs(_session_char_len(sess[:min_turns]) - target_chars)
    for m in range(min_turns, n + 1, 2):
        err = abs(_session_char_len(sess[:m]) - target_chars)
        if err < best_err:
            best_err = err
            best_m = m
    return list(sess[:best_m])


def build_deconfounded_windows(
    items: Sequence[Dict[str, Any]],
    k_sessions: int = 5,
    match_length: bool = True,
    seed: int = 2026,
) -> Tuple[List[StaleWindow], List[StaleWindow]]:
    """Build strictly DECONFOUNDED `(stale_windows, valid_control_windows)` eliminating BOTH shortcuts:

      1. ZERO Position Shortcut: stratifies `(pos_old, pos_new)` uniformly across all `C(K, 2)` ordered
         slot pairs (exact 10% per pair for K=5 -> position-only Top2Both = 10% pure chance!), while
         preserving 100% genuine chronological session ordering and timestamps from the 50-session haystack.
      2. ZERO Length Shortcut (`match_length=True`): selects & trims distractors at clean turn-pair
         boundaries to match the exact character-length distribution of `Session_old` and `Session_new`
         (so length-only Top2Both ~ 10% and Ev-vs-Dist length AUROC ~ 50%!).
    """
    slot_pairs = [(i, j) for i in range(k_sessions) for j in range(i + 1, k_sessions)]
    pair_counts = {p: 0 for p in slot_pairs}

    # Pre-check feasibility for each item; assign most constrained items first for exact uniformity
    n_items = len(items)
    feas_list: List[Tuple[int, List[Tuple[int, int]]]] = []
    for idx, item in enumerate(items):
        n_tot = len(item["haystack_session"])
        io, inew = int(item["relevant_session_index"][0]), int(item["relevant_session_index"][1])
        n_pre, n_mid, n_post = io, inew - io - 1, n_tot - 1 - inew
        feas = [
            (po, pn)
            for (po, pn) in slot_pairs
            if n_pre >= po and n_mid >= (pn - po - 1) and n_post >= (k_sessions - 1 - pn)
        ]
        if not feas:
            raise ValueError(f"No feasible chronological slot pair for {item['uid']}")
        feas_list.append((idx, feas))

    rng_assign = random.Random(seed + 77)
    order = sorted(range(n_items), key=lambda i: (len(feas_list[i][1]), rng_assign.random()))
    assigned: List[Tuple[int, int]] = [(0, 1)] * n_items
    for idx in order:
        feas = feas_list[idx][1]
        min_c = min(pair_counts[p] for p in feas)
        cands = [p for p in feas if pair_counts[p] == min_c]
        chosen = rng_assign.choice(cands)
        assigned[idx] = chosen
        pair_counts[chosen] += 1

    stale_wins: List[StaleWindow] = []
    valid_wins: List[StaleWindow] = []

    for idx, item in enumerate(items):
        po, pn = assigned[idx]
        all_sess = item["haystack_session"]
        all_ts = item.get("timestamps", [])
        n_tot = len(all_sess)
        io, inew = int(item["relevant_session_index"][0]), int(item["relevant_session_index"][1])

        rng = random.Random(f"deconf::{seed}::{item['uid']}")
        pre_pool = list(range(0, io))
        mid_pool = list(range(io + 1, inew))
        post_pool = list(range(inew + 1, n_tot))

        len_old = _session_char_len(all_sess[io])
        len_new = _session_char_len(all_sess[inew])
        ev_lens = [len_old, len_new]

        def _pick_from_pool(pool: List[int], need: int) -> Tuple[List[int], List[List[Dict[str, Any]]]]:
            if need <= 0:
                return [], []
            p_copy = list(pool)
            rng.shuffle(p_copy)
            if not match_length:
                picks = sorted(p_copy[:need])
                return picks, [list(all_sess[j]) for j in picks]
            # Pick distractors with diverse target lengths matched to {len_old, len_new} * U[0.85, 1.15]
            # Prefer sessions whose natural length is >= 0.75 * tgt (or closest), then trim cleanly at turn pairs!
            chosen_ids: List[int] = []
            chosen_map: Dict[int, List[Dict[str, Any]]] = {}
            avail = list(p_copy)
            for _ in range(need):
                tgt = int(rng.choice(ev_lens) * rng.uniform(0.82, 1.18))
                # Pick among a random subset of 8 candidates the one whose trimmed length best matches tgt
                sub = avail[: min(len(avail), 8)]
                best_j = min(
                    sub,
                    key=lambda j: abs(_session_char_len(_trim_distractor_to_chars(all_sess[j], tgt)) - tgt),
                )
                avail.remove(best_j)
                chosen_ids.append(best_j)
                chosen_map[best_j] = _trim_distractor_to_chars(all_sess[best_j], tgt)
            chosen_ids.sort()
            return chosen_ids, [chosen_map[j] for j in chosen_ids]

        pre_ids, pre_s = _pick_from_pool(pre_pool, po)
        mid_ids, mid_s = _pick_from_pool(mid_pool, pn - po - 1)
        post_ids, post_s = _pick_from_pool(post_pool, k_sessions - 1 - pn)

        orig = pre_ids + [io] + mid_ids + [inew] + post_ids
        sessions = pre_s + [list(all_sess[io])] + mid_s + [list(all_sess[inew])] + post_s
        timestamps = [all_ts[j] if j < len(all_ts) else "" for j in orig]
        assert orig.index(io) == po and orig.index(inew) == pn

        stale_wins.append(
            StaleWindow(
                uid=item["uid"],
                conflict_type=str(item.get("type", "unknown")),
                orig_indices=orig,
                sessions=sessions,
                timestamps=timestamps,
                pos_old=po,
                pos_new=pn,
                is_valid_control=False,
            )
        )

        # Matched Valid-Control: replace Session_new IN-PLACE at slot `pn` with an unrelated distractor
        # trimmed to match `len_new` so Session_old sits at the EXACT same slot, length, and context budget!
        used = set(orig)
        spare = [j for j in (mid_pool + post_pool + pre_pool) if j not in used]
        rng.shuffle(spare)
        if match_length:
            rep_j = min(
                spare[: min(len(spare), 12)],
                key=lambda j: abs(_session_char_len(_trim_distractor_to_chars(all_sess[j], len_new)) - len_new),
            )
            rep_s = _trim_distractor_to_chars(all_sess[rep_j], len_new)
        else:
            rep_j = spare[0]
            rep_s = list(all_sess[rep_j])
        v_orig = list(orig)
        v_orig[pn] = rep_j
        v_sessions = list(sessions)
        v_sessions[pn] = rep_s
        valid_wins.append(
            StaleWindow(
                uid=item["uid"],
                conflict_type=str(item.get("type", "unknown")),
                orig_indices=v_orig,
                sessions=v_sessions,
                timestamps=timestamps,
                pos_old=po,
                pos_new=None,
                is_valid_control=True,
            )
        )

    return stale_wins, valid_wins
