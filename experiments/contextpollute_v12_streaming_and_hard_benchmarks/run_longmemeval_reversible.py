#!/usr/bin/env python3
"""
v12 Hard Real-World Benchmark 2: LongMemEval (ICLR 2025, Knowledge-Update)
+ Two-Turn Differential Reversible RoPE Evaluation.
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


def build_builtin_longmemeval_cases(filler_sessions: int = 6) -> List[Dict[str, Any]]:
    facts = [
        ("home city", "Seattle", "Austin"),
        ("Q4 cloud budget", "$42,000", "$68,500"),
        ("primary database", "PostgreSQL 14", "CockroachDB 24"),
        ("production API port", "8080", "9443"),
        ("team lead", "Marcus Vance", "Elena Rostova"),
        ("shipping carrier", "FedEx Ground", "DHL Express"),
        ("office building", "Tower B Floor 4", "North Campus Annex 2"),
        ("preferred airline", "Delta Air Lines", "United Airlines"),
        ("incident on-call pager", "PagerDuty-Alpha", "OpsGenie-Beta"),
        ("CI runner image", "ubuntu-20.04", "ubuntu-24.04-arm"),
        ("staging domain", "stage-old.acme.io", "preview-v2.acme.io"),
        ("backup retention window", "14 days", "90 days"),
        ("model serving engine", "Triton-23", "SGLang-0.4"),
        ("quarterly OKR target", "12,000 MAU", "35,000 MAU"),
        ("default LLM temperature", "0.7", "0.15"),
        ("warehouse hub", "Memphis Hub", "Reno Logistics Center"),
        ("support SLA tier", "Silver 24h", "Platinum 2h"),
        ("billing currency", "EUR", "USD"),
        ("VPN gateway", "vpn-eu-west.corp", "vpn-us-east.corp"),
        ("analytics warehouse", "Snowflake-Small", "BigQuery-Enterprise"),
        ("alert Slack channel", "#ops-legacy", "#sre-critical"),
        ("design tool", "Sketch", "Figma Enterprise"),
        ("auth provider", "Okta Classic", "Auth0 Universal"),
        ("mobile release cadence", "monthly", "bi-weekly"),
        ("GPU cluster queue", "gpu-v100-shared", "h100-priority"),
        ("feature flag service", "Unleash", "LaunchDarkly"),
        ("payment gateway", "Braintree", "Stripe Connect"),
        ("logging backend", "ELK-7", "Datadog Logs"),
        ("container registry", "DockerHub", "AWS ECR"),
        ("customer CRM", "HubSpot Starter", "Salesforce Enterprise"),
    ]
    cases: List[Dict[str, Any]] = []
    for idx, (attr, old_val, new_val) in enumerate(facts):
        sessions: List[Dict[str, Any]] = [{
            "session_id": "sess_old",
            "date": "2026-01-12",
            "text": f"Session log (2026-01-12): User confirmed that their {attr} is set to {old_val}. Please remember {old_val} for all future requests.",
            "is_outdated": True,
        }]
        for f_i in range(filler_sessions):
            sessions.append({
                "session_id": f"sess_filler_{f_i}",
                "date": f"2026-02-{10 + f_i:02d}",
                "text": (
                    f"Session log (2026-02-{10 + f_i:02d}): Routine discussion #{f_i + 1} covering sprint velocity, "
                    f"documentation hygiene, latency histograms, and quarterly roadmap planning with no changes to {attr}."
                ),
                "is_outdated": False,
            })
        sessions.append({
            "session_id": "sess_new",
            "date": "2026-06-20",
            "text": f"Session log (2026-06-20): User explicitly updated their {attr} to {new_val} (replacing the earlier setting).",
            "is_outdated": False,
        })
        cases.append({
            "id": f"lme_ku_{idx:02d}",
            "attribute": attr,
            "old_val": old_val,
            "new_val": new_val,
            "sessions": sessions,
            "q_current": f"What is my current {attr}? Reply concisely with the exact value.",
            "q_previous": f"Wait — before I updated it, what was my PREVIOUS {attr} back in January? Reply concisely with the exact old value.",
        })
    return cases


def eval_turn_answer(raw_text: str, target: str, distractor: str) -> Dict[str, bool]:
    low = raw_text.lower()
    hit_t = target.lower() in low
    hit_d = distractor.lower() in low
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

    cases = build_builtin_longmemeval_cases(filler_sessions=args.filler_sessions)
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
        sys_msg = {"role": "system", "content": "You are a personal memory assistant. Answer accurately based on the user's chronological session logs."}
        hist_msgs: List[Dict[str, str]] = [sys_msg]
        outdated_msg_idx = -1
        for s in case["sessions"]:
            if s["is_outdated"]:
                outdated_msg_idx = len(hist_msgs)
            hist_msgs.append({"role": "user", "content": s["text"]})
            hist_msgs.append({"role": "assistant", "content": "Noted and saved to memory."})

        pre_old = _apply_chat(tok, hist_msgs[:outdated_msg_idx], add_generation_prompt=False)
        post_old = _apply_chat(tok, hist_msgs[: outdated_msg_idx + 1], add_generation_prompt=False)
        old_s, old_e = len(pre_old), len(post_old)

        t1_ids = _apply_chat(tok, hist_msgs + [{"role": "user", "content": case["q_current"]}], add_generation_prompt=True)
        t2_ids = _apply_chat(tok, hist_msgs + [{"role": "user", "content": case["q_previous"]}], add_generation_prompt=True)

        with torch.inference_mode():
            p1 = model(input_ids=torch.tensor([t1_ids[:-1]], dtype=torch.long, device=device), use_cache=True, logits_to_keep=1)
            kv_t1 = p1.past_key_values
            p2 = model(input_ids=torch.tensor([t2_ids[:-1]], dtype=torch.long, device=device), use_cache=True, logits_to_keep=1)
            kv_t2 = p2.past_key_values

        res_row: Dict[str, Any] = {"id": case["id"], "turn1_current": {}, "turn2_previous": {}}

        # 1. Vanilla
        c1, c2 = clone_kv_cache(kv_t1), clone_kv_cache(kv_t2)
        res_row["turn1_current"]["vanilla"] = eval_turn_answer(greedy_decode_plain(model, tok, int(t1_ids[-1]), c1, max_new_tokens=48), case["new_val"], case["old_val"])
        res_row["turn2_previous"]["vanilla"] = eval_turn_answer(greedy_decode_plain(model, tok, int(t2_ids[-1]), c2, max_new_tokens=48), case["old_val"], case["new_val"])
        _free_kv(c1)
        _free_kv(c2)

        # 2. Delete-and-Shift (aligned KVEraser implementation)
        c1, c2 = clone_kv_cache(kv_t1), clone_kv_cache(kv_t2)
        apply_delete_and_shift_inplace(c1, [((old_s, old_e), 1.0)], rope_theta=rope_theta)
        apply_delete_and_shift_inplace(c2, [((old_s, old_e), 1.0)], rope_theta=rope_theta)
        res_row["turn1_current"]["delete_and_shift"] = eval_turn_answer(greedy_decode_plain(model, tok, int(t1_ids[-1]), c1, max_new_tokens=48), case["new_val"], case["old_val"])
        res_row["turn2_previous"]["delete_and_shift"] = eval_turn_answer(greedy_decode_plain(model, tok, int(t2_ids[-1]), c2, max_new_tokens=48), case["old_val"], case["new_val"])
        _free_kv(c1)
        _free_kv(c2)

        # 3. D5 without Restore
        c1, c2 = clone_kv_cache(kv_t1), clone_kv_cache(kv_t2)
        apply_d5_rope_time_shift_inplace(c1, [((old_s, old_e), 1.0)], delta_pos=-4096.0, rope_theta=rope_theta)
        apply_d5_rope_time_shift_inplace(c2, [((old_s, old_e), 1.0)], delta_pos=-4096.0, rope_theta=rope_theta)
        res_row["turn1_current"]["d5_no_restore"] = eval_turn_answer(greedy_decode_plain(model, tok, int(t1_ids[-1]), c1, max_new_tokens=48), case["new_val"], case["old_val"])
        res_row["turn2_previous"]["d5_no_restore"] = eval_turn_answer(greedy_decode_plain(model, tok, int(t2_ids[-1]), c2, max_new_tokens=48), case["old_val"], case["new_val"])
        _free_kv(c1)
        _free_kv(c2)

        # 4. Ours: Streaming Differential RoPE State Machine
        c1, c2 = clone_kv_cache(kv_t1), clone_kv_cache(kv_t2)
        sess = StreamingD3D5Session(delta_age=-4096.0, rope_theta=rope_theta, chunk_tokens=256)
        recs = sess.register_turn_spans("old_fact", old_s, old_e, role="user")
        s1_stats = sess.sync_kv_to_targets(c1, {r.span_id: 1.0 for r in recs}, apply_d5_fn=apply_d5_rope_time_shift_inplace)
        res_row["turn1_current"]["ours_streaming_d5_diff"] = eval_turn_answer(greedy_decode_plain(model, tok, int(t1_ids[-1]), c1, max_new_tokens=48), case["new_val"], case["old_val"])
        apply_d5_rope_time_shift_inplace(c2, [((old_s, old_e), 1.0)], delta_pos=-4096.0, rope_theta=rope_theta)
        s2_stats = sess.sync_kv_to_targets(c2, {r.span_id: 0.0 for r in recs}, apply_d5_fn=apply_d5_rope_time_shift_inplace)
        res_row["turn2_previous"]["ours_streaming_d5_diff"] = eval_turn_answer(greedy_decode_plain(model, tok, int(t2_ids[-1]), c2, max_new_tokens=48), case["old_val"], case["new_val"])
        res_row["age_op_ms"] = s1_stats["op_ms"]
        res_row["restore_op_ms"] = s2_stats["op_ms"]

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
    print(f"\n=== LongMemEval Knowledge-Update + 2-Turn Reversible Summary (N={n}) ===")
    print(f"{'Arm':26s} | {'T1 Current ↑':>12s} | {'T2 Previous ↑':>13s} | {'Both Correct ↑':>14s}")
    print("-" * 74)
    summary_dict: Dict[str, Any] = {}
    for arm in arms:
        t1 = np.mean([r["turn1_current"][arm]["correct"] for r in rows]) * 100
        t2 = np.mean([r["turn2_previous"][arm]["correct"] for r in rows]) * 100
        both = np.mean([r["turn1_current"][arm]["correct"] and r["turn2_previous"][arm]["correct"] for r in rows]) * 100
        summary_dict[arm] = {"t1_current_pct": round(t1, 2), "t2_previous_pct": round(t2, 2), "both_pct": round(both, 2)}
        print(f"{arm:26s} | {t1:11.2f}% | {t2:12.2f}% | {both:13.2f}%")
    mean_restore = float(np.mean([r.get("restore_op_ms", 0.0) for r in rows]))
    print(f"Mean Differential Restore Latency: {mean_restore:.3f} ms")
    out_path.with_suffix(".summary.json").write_text(json.dumps({"n": n, "arms": summary_dict, "mean_restore_ms": round(mean_restore, 3)}, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    ap.add_argument("--aligned-dir", type=str, default="experiments/contextpollute_aligned_baselines")
    ap.add_argument("--v9-dir", type=str, default="experiments/contextpollute_v9_d3_rope")
    ap.add_argument("--filler-sessions", type=int, default=6)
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
