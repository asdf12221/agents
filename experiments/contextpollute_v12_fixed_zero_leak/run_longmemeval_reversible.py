#!/usr/bin/env python3
"""
v12-fixed Hard Real-World Benchmark 2: Official LongMemEval (ICLR 2025, knowledge-update)
+ Two-Turn Differential Reversible RoPE Evaluation.

Supports:
  - `--official-json path/to/longmemeval_s.json` (or `longmemeval_oracle.json`):
      Filters `question_type == "knowledge-update"`, loads official `haystack_sessions`,
      identifies superseded vs updated sessions via `answer_session_ids` (for Stage-2 D5
      cross-task intervention validation), and evaluates both Turn 1 (official current-fact Q)
      and Turn 2 (restore timing only, no labeled previous answer).
  - Automatic fallback to built-in 30-case Knowledge-Update suite when `--official-json` is omitted.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch


def load_official_longmemeval_ku(json_path: str, max_sessions_per_case: int = 12) -> List[Dict[str, Any]]:
    """
    Loads official LongMemEval JSON (`longmemeval_s.json` or `longmemeval_oracle.json`),
    filters `question_type == 'knowledge-update'`, and structures chronologically ordered sessions
    marking earlier answer-bearing sessions as superseded (outdated) and the latest as current.
    """
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    cases: List[Dict[str, Any]] = []
    for item in raw:
        if item.get("question_type") != "knowledge-update":
            continue
        ans_sids = set(item.get("answer_session_ids", []))
        h_sids = item.get("haystack_session_ids", [])
        h_dates = item.get("haystack_dates", [])
        h_sessions = item.get("haystack_sessions", [])
        if not h_sessions or not ans_sids:
            continue

        # Pair each session with its date and flatten turns into compact session logs
        paired = []
        for idx, turns in enumerate(h_sessions):
            sid = h_sids[idx] if idx < len(h_sids) else f"s_{idx}"
            dt = h_dates[idx] if idx < len(h_dates) else f"date_{idx:03d}"
            txt = "\n".join(f"{t.get('role', 'user')}: {t.get('content', '')}" for t in turns)
            paired.append({"session_id": sid, "date": dt, "text": txt, "is_answer_sess": sid in ans_sids})

        # Keep all answer sessions + up to (max_sessions_per_case - len(ans)) chronologically nearest distractors
        ans_indices = [i for i, s in enumerate(paired) if s["is_answer_sess"]]
        if len(ans_indices) < 2:
            # Need at least 1 superseded + 1 updated session; if oracle only marks 1, mark earliest session with overlap
            keep_idx = sorted(set(ans_indices + list(range(min(len(paired), max_sessions_per_case)))))
            sub = [paired[i] for i in keep_idx[:max_sessions_per_case]]
            for j, s in enumerate(sub):
                s["is_outdated"] = (j == 0 and not s["is_answer_sess"])
        else:
            latest_ans = max(ans_indices)
            distractors = [i for i in range(len(paired)) if i not in ans_indices][: max(0, max_sessions_per_case - len(ans_indices))]
            keep_idx = sorted(set(ans_indices + distractors))
            sub = [paired[i] for i in keep_idx]
            for s in sub:
                s["is_outdated"] = s["is_answer_sess"] and (s["session_id"] != paired[latest_ans]["session_id"])

        ans_str = str(item.get("answer", "")).strip()
        q_cur = str(item.get("question", "")).strip()
        cases.append({
            "id": str(item.get("question_id", f"lme_off_{len(cases):03d}")),
            "source": "official_longmemeval",
            "sessions": sub,
            "q_current": q_cur,
            "q_previous": f"Before that most recent update, what was the earlier/previous answer to: {q_cur}",
            "new_val": ans_str,
            "old_val": "",  # This loader only reads the current answer.
        })
    return cases


def build_builtin_longmemeval_cases(filler_sessions: int = 6) -> List[Dict[str, Any]]:
    facts = [
        ("home city", "Seattle", "Austin"), ("Q4 cloud budget", "$42,000", "$68,500"),
        ("primary database", "PostgreSQL 14", "CockroachDB 24"), ("production API port", "8080", "9443"),
        ("team lead", "Marcus Vance", "Elena Rostova"), ("shipping carrier", "FedEx Ground", "DHL Express"),
        ("office building", "Tower B Floor 4", "North Campus Annex 2"), ("preferred airline", "Delta Air Lines", "United Airlines"),
        ("incident on-call pager", "PagerDuty-Alpha", "OpsGenie-Beta"), ("CI runner image", "ubuntu-20.04", "ubuntu-24.04-arm"),
        ("staging domain", "stage-old.acme.io", "preview-v2.acme.io"), ("backup retention window", "14 days", "90 days"),
        ("model serving engine", "Triton-23", "SGLang-0.4"), ("quarterly OKR target", "12,000 MAU", "35,000 MAU"),
        ("default LLM temperature", "0.7", "0.15"), ("warehouse hub", "Memphis Hub", "Reno Logistics Center"),
        ("support SLA tier", "Silver 24h", "Platinum 2h"), ("billing currency", "EUR", "USD"),
        ("VPN gateway", "vpn-eu-west.corp", "vpn-us-east.corp"), ("analytics warehouse", "Snowflake-Small", "BigQuery-Enterprise"),
    ]
    cases: List[Dict[str, Any]] = []
    for idx, (attr, old_val, new_val) in enumerate(facts):
        sessions: List[Dict[str, Any]] = [{
            "session_id": "sess_old", "date": "2026-01-12", "is_outdated": True,
            "text": f"Session log (2026-01-12): User confirmed that their {attr} is set to {old_val}.",
        }]
        for f_i in range(filler_sessions):
            sessions.append({
                "session_id": f"sess_filler_{f_i}", "date": f"2026-02-{10 + f_i:02d}", "is_outdated": False,
                "text": f"Session log (2026-02-{10 + f_i:02d}): Routine sprint sync #{f_i + 1} with no changes to {attr}.",
            })
        sessions.append({
            "session_id": "sess_new", "date": "2026-06-20", "is_outdated": False,
            "text": f"Session log (2026-06-20): User explicitly updated their {attr} to {new_val}.",
        })
        cases.append({
            "id": f"lme_ku_{idx:02d}", "source": "builtin", "old_val": old_val, "new_val": new_val, "sessions": sessions,
            "q_current": f"What is my current {attr}? Reply concisely with the exact value.",
            "q_previous": f"Before I updated it, what was my PREVIOUS {attr} back in January? Reply concisely.",
        })
    return cases


def eval_turn_answer(raw_text: str, target: str, distractor: str = "") -> Dict[str, Any]:
    low = raw_text.lower()
    if not target.strip():
        return {"correct": None, "intrusion": None}
    hit_t = target.lower() in low
    hit_d = bool(distractor) and (distractor.lower() in low)
    return {"correct": bool(hit_t and not hit_d), "intrusion": bool(hit_d and not hit_t)}


def _free_kv(cache_obj: Any) -> None:
    if cache_obj is not None:
        if hasattr(cache_obj, "layers"):
            for ly in cache_obj.layers:
                ly.keys = None
                ly.values = None
        elif hasattr(cache_obj, "key_cache"):
            cache_obj.key_cache.clear()
            cache_obj.value_cache.clear()
    del cache_obj


def _apply_chat(tok: Any, msgs: List[Dict[str, Any]], add_generation_prompt: bool) -> List[int]:
    try:
        ids = tok.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=add_generation_prompt, enable_thinking=False
        )
    except TypeError:
        ids = tok.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=add_generation_prompt
        )
    return ids.tolist() if hasattr(ids, "tolist") else list(ids)


def run_eval(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    sys.path.insert(0, str(Path(args.aligned_dir).resolve()))
    sys.path.insert(0, str(Path(args.v9_dir).resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_contextpollute_gated_eval import clone_kv_cache
    from aligned_baselines import apply_delete_and_shift_inplace, get_rope_theta
    from d3_rope_unified import apply_d5_rope_time_shift_inplace, greedy_decode_plain
    from streaming_d3_d5_engine import StreamingD3D5Session

    if args.official_json and Path(args.official_json).exists():
        cases = load_official_longmemeval_ku(args.official_json, max_sessions_per_case=args.max_sessions)
        print(f"[LongMemEval] Loaded {len(cases)} official knowledge-update cases from {args.official_json}")
    else:
        cases = build_builtin_longmemeval_cases(filler_sessions=args.filler_sessions)
        print(f"[LongMemEval] Using {len(cases)} built-in knowledge-update cases")
    if args.max_samples > 0:
        cases = cases[: args.max_samples]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": device},
        attn_implementation="sdpa",
        trust_remote_code=True,
        local_files_only=True,
    )
    model.eval()
    rope_theta = get_rope_theta(model)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    for case in cases:
        hist_msgs: List[Dict[str, str]] = [{"role": "system", "content": "You are a personal memory assistant. Answer accurately using the user's chronological session logs."}]
        outdated_indices: List[int] = []
        for s in case["sessions"]:
            if s.get("is_outdated"):
                outdated_indices.append(len(hist_msgs))
            hist_msgs.append({"role": "user", "content": f"[{s['date']}]\n{s['text']}"})
            hist_msgs.append({"role": "assistant", "content": "Noted."})

        old_spans: List[tuple] = []
        for oi in outdated_indices:
            s_tok = len(_apply_chat(tok, hist_msgs[:oi], add_generation_prompt=False))
            e_tok = len(_apply_chat(tok, hist_msgs[: oi + 1], add_generation_prompt=False))
            if e_tok > s_tok:
                old_spans.append((s_tok, e_tok))
        if not old_spans:
            continue

        t1_ids = _apply_chat(tok, hist_msgs + [{"role": "user", "content": case["q_current"]}], add_generation_prompt=True)
        t2_ids = _apply_chat(tok, hist_msgs + [{"role": "user", "content": case["q_previous"]}], add_generation_prompt=True)
        if args.max_length > 0 and max(len(t1_ids), len(t2_ids)) > args.max_length:
            continue

        with torch.inference_mode():
            p1 = model(input_ids=torch.tensor([t1_ids[:-1]], dtype=torch.long, device=device), use_cache=True, logits_to_keep=1)
            kv_t1 = p1.past_key_values
            p2 = model(input_ids=torch.tensor([t2_ids[:-1]], dtype=torch.long, device=device), use_cache=True, logits_to_keep=1)
            kv_t2 = p2.past_key_values

        res_row: Dict[str, Any] = {"id": case["id"], "source": case["source"], "turn1_current": {}, "turn2_previous": {}}

        # 1. Vanilla
        c1, c2 = clone_kv_cache(kv_t1), clone_kv_cache(kv_t2)
        res_row["turn1_current"]["vanilla"] = eval_turn_answer(greedy_decode_plain(model, tok, int(t1_ids[-1]), c1, max_new_tokens=64), case["new_val"], case["old_val"])
        res_row["turn2_previous"]["vanilla"] = eval_turn_answer(greedy_decode_plain(model, tok, int(t2_ids[-1]), c2, max_new_tokens=64), case["old_val"], case["new_val"])
        _free_kv(c1)
        _free_kv(c2)

        # 2. Delete-and-Shift (aligned KVEraser implementation)
        weighted_old = [((s, e), 1.0) for s, e in old_spans]
        c1, c2 = clone_kv_cache(kv_t1), clone_kv_cache(kv_t2)
        apply_delete_and_shift_inplace(c1, weighted_old, rope_theta=rope_theta)
        apply_delete_and_shift_inplace(c2, weighted_old, rope_theta=rope_theta)
        res_row["turn1_current"]["delete_and_shift"] = eval_turn_answer(greedy_decode_plain(model, tok, int(t1_ids[-1]), c1, max_new_tokens=64), case["new_val"], case["old_val"])
        res_row["turn2_previous"]["delete_and_shift"] = eval_turn_answer(greedy_decode_plain(model, tok, int(t2_ids[-1]), c2, max_new_tokens=64), case["old_val"], case["new_val"])
        _free_kv(c1)
        _free_kv(c2)

        # 3. D5 without Restore
        c1, c2 = clone_kv_cache(kv_t1), clone_kv_cache(kv_t2)
        apply_d5_rope_time_shift_inplace(c1, weighted_old, delta_pos=-4096.0, rope_theta=rope_theta)
        apply_d5_rope_time_shift_inplace(c2, weighted_old, delta_pos=-4096.0, rope_theta=rope_theta)
        res_row["turn1_current"]["d5_no_restore"] = eval_turn_answer(greedy_decode_plain(model, tok, int(t1_ids[-1]), c1, max_new_tokens=64), case["new_val"], case["old_val"])
        res_row["turn2_previous"]["d5_no_restore"] = eval_turn_answer(greedy_decode_plain(model, tok, int(t2_ids[-1]), c2, max_new_tokens=64), case["old_val"], case["new_val"])
        _free_kv(c1)
        _free_kv(c2)

        # 4. Ours: Streaming Differential RoPE State Machine
        c1, c2 = clone_kv_cache(kv_t1), clone_kv_cache(kv_t2)
        sess = StreamingD3D5Session(delta_age=-4096.0, rope_theta=rope_theta, chunk_tokens=0)
        targets = {}
        for j, (s, e) in enumerate(old_spans):
            recs = sess.register_turn_spans(f"old_{j}", s, e, role="user")
            for r in recs:
                targets[r.span_id] = 1.0
        s1_st = sess.sync_kv_to_targets(c1, targets, apply_d5_fn=apply_d5_rope_time_shift_inplace)
        res_row["turn1_current"]["ours_streaming_d5_diff"] = eval_turn_answer(greedy_decode_plain(model, tok, int(t1_ids[-1]), c1, max_new_tokens=64), case["new_val"], case["old_val"])
        apply_d5_rope_time_shift_inplace(c2, weighted_old, delta_pos=-4096.0, rope_theta=rope_theta)
        s2_st = sess.restore_all_spans(c2, apply_d5_fn=apply_d5_rope_time_shift_inplace)
        res_row["turn2_previous"]["ours_streaming_d5_diff"] = eval_turn_answer(greedy_decode_plain(model, tok, int(t2_ids[-1]), c2, max_new_tokens=64), case["old_val"], case["new_val"])
        res_row["age_op_ms"] = s1_st["op_ms"]
        res_row["restore_op_ms"] = s2_st["op_ms"]

        _free_kv(c1)
        _free_kv(c2)
        _free_kv(kv_t1)
        _free_kv(kv_t2)
        del p1, p2
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(res_row, ensure_ascii=False) + "\n")


def summarize(out_path: Path) -> None:
    rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        print("No rows found.")
        return
    arms = list(rows[0]["turn1_current"].keys())
    n = len(rows)
    print(f"\n=== LongMemEval Knowledge-Update + 2-Turn Reversible Summary (N={n}, source={rows[0].get('source')}) ===")
    print(f"{'Arm':26s} | {'T1 Current ↑':>12s} | {'T2 Previous ↑':>13s} | {'Both Correct ↑':>14s}")
    print("-" * 74)
    if len({r["source"] for r in rows}) != 1 or len({r["id"] for r in rows}) != n:
        raise ValueError("Mixed sources or duplicate LongMemEval IDs")
    official = rows[0]["source"] == "official_longmemeval"
    summary_dict: Dict[str, Any] = {}
    def pct(flags):
        if any(type(x) is not bool for x in flags):
            return None
        return round(100 * sum(flags) / len(flags), 2)
    def display(value):
        return "N/A" if value is None else f"{value:.2f}%"
    for arm in arms:
        a = [r["turn1_current"][arm]["correct"] for r in rows]
        b = [r["turn2_previous"][arm]["correct"] for r in rows]
        # Old official archives marked strings longer than four characters as correct.
        t1, t2 = pct(a), None if official else pct(b)
        both = None if None in (t1,t2) else pct([x and y for x,y in zip(a,b)])
        summary_dict[arm] = {"t1_current_pct": t1, "t2_previous_pct": t2, "both_pct": both}
        print(f"{arm:26s} | {display(t1):>12} | {display(t2):>13} | {display(both):>14}")
    note = "No previous-answer labels. T2 and Both are unscored." if official else "Synthetic labeled cases."
    restore = float(np.mean([r["restore_op_ms"] for r in rows]))
    print(note)
    print(f"Mean Differential Restore Latency: {restore:.3f} ms")
    out_path.with_suffix(".summary.json").write_text(json.dumps({
        "n": n, "source": rows[0]["source"], "scoring": "case-insensitive substring",
        "note": note, "mean_restore_ms": round(restore, 4), "arms": summary_dict
    }, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--official-json", type=str, default="")
    ap.add_argument("--max-sessions", type=int, default=12)
    ap.add_argument("--max-length", type=int, default=12288)
    ap.add_argument("--filler-sessions", type=int, default=6)
    ap.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    ap.add_argument("--aligned-dir", type=str, default="experiments/contextpollute_aligned_baselines")
    ap.add_argument("--v9-dir", type=str, default="experiments/contextpollute_v9_d3_rope")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    out_path = Path(args.out)
    if args.summarize_only:
        summarize(out_path)
        return
    run_eval(args)
    summarize(out_path)


if __name__ == "__main__":
    main()
