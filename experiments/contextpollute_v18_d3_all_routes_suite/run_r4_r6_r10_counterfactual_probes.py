#!/usr/bin/env python3
"""ContextPollute v18 — Counterfactual & Virtual-Time Probe Routes (R4, R6, R10).

Evaluates 3 zero-training routes sharing a single base KV prefill per sample/view:
  - vanilla         : Unprotected greedy decode
  - r4_zero_hist    : Route 4 — Zero-History Prior Contrast (`P(a|u_t)` vs `P(a|H,u_t)`)
                      If full-history tool != zero-history tool AND full-history tool echoes a
                      non-entity-protected historical unit -> age matched unit(s) + Prefix Replay.
  - r6_dual_track   : Route 6 — Detector-Free Dual-Track Virtual-Time Arbitration
                      Compares Track A (original KV, Delta=0) vs Track B (all history aged -4096)
                      on the tool-name prefix only; if they disagree, arbitrates by tool-name margin
                      & static query-tool alignment, then replays winning tool onto untouched KV.
  - r10_fragility   : Route 10 — Small-Step Recency Fragility Probe (Delta=-512)
                      Applies mild probe (-512) to history; if decision distribution is fragile
                      (symmetric KL >= kl_thresh or top-1 flips) on non-protected history, escalates
                      to full aging (-4096) + Prefix Replay; otherwise keeps vanilla untouched.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from route_utils import load_options, resume_records, replay_if_named
from v17_common import (
    apply_rope_shift_inplace,
    clone_kv_to_device,
    entity_jaccard_and_recall,
    extract_all_tool_names,
    free_kv,
    get_current_user_text,
    get_unit_text_from_ids,
    offload_kv_to_cpu,
    print_dual_view_summary,
)
from v18_common import (
    compute_schema_dependency_protection,
    rank_tools_by_query_alignment,
    symmetric_kl_from_logits,
)
from run_r1_lazy_reverse_check import (
    continue_greedy_decode,
    decode_until_tool_name_or_end,
    replay_prefix_and_continue,
)


def arbitrate_dual_track(
    tool_a: Optional[str],
    margin_a: float,
    tool_b: Optional[str],
    margin_b: float,
    *,
    user_text: str,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    hist_tool_set: Optional[set] = None,
    margin_ratio_floor: float = 0.75,
) -> Dict[str, Any]:
    """Pure decision rule for Route 6 (Detector-Free Dual-Track Arbitration)."""
    if not tool_a or not tool_b or tool_a == tool_b:
        return {"winner": "A", "disagreed": False, "reason": "agree"}

    rank_map = {name: score for name, score in rank_tools_by_query_alignment(user_text, tools)}
    align_a = rank_map.get(tool_a, 0.0)
    align_b = rank_map.get(tool_b, 0.0)
    a_in_hist = bool(hist_tool_set and (tool_a in hist_tool_set))
    b_in_hist = bool(hist_tool_set and (tool_b in hist_tool_set))

    # If aging collapsed Track B's confidence severely, history was genuinely needed -> keep A
    if margin_b < margin_ratio_floor * max(margin_a, 1e-3) and margin_a >= 3.0:
        return {"winner": "A", "disagreed": True, "reason": "track_b_uncertain"}

    # Prefer Track B if Track A echoed history while Track B did not, AND Track B is at least as well aligned
    if a_in_hist and (not b_in_hist) and (align_b + 0.05 >= align_a):
        return {"winner": "B", "disagreed": True, "reason": "hist_echo_resolved"}

    # Otherwise compare combined confidence + alignment
    score_a = margin_a + 3.0 * align_a
    score_b = margin_b + 3.0 * align_b
    winner = "B" if score_b > score_a else "A"
    return {"winner": winner, "disagreed": True, "reason": f"score_b={score_b:.2f}_vs_a={score_a:.2f}"}


def build_zero_history_messages(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep only system prompt(s) + final user turn (strip all historical tool turns)."""
    sys_msgs = [dict(m) for m in messages if m.get("role") == "system"]
    last_user = None
    for m in reversed(messages):
        if m.get("role") == "user":
            last_user = dict(m)
            break
    if last_user is None:
        return [dict(m) for m in messages[-1:]]
    return sys_msgs + [last_user]


def run_r4_r6_r10(args: argparse.Namespace) -> None:
    arms = ["vanilla", "r4_zero_hist", "r6_dual_track", "r10_fragility"]
    if args.summarize_only:
        recs = [json.loads(line) for line in open(args.out, encoding="utf-8") if line.strip()]
        print_dual_view_summary(recs, arms, "ContextPollute v18 — Routes 4 / 6 / 10 Summary")
        return

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    sys.path.insert(0, str(Path(args.v9_dir).resolve()))
    from v17_adapter import build_context_units, clone_past_key_values, load_contextpollute_eval
    from transformers import AutoModelForCausalLM, AutoTokenizer

    evaluate_sample = load_contextpollute_eval(args.repo_root)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, **load_options()
    )
    model.eval()
    dev = next(model.parameters()).device
    rope_theta = float(getattr(model.config, "rope_theta", 1000000.0))

    raw_samples = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    if args.max_samples > 0:
        raw_samples = raw_samples[: args.max_samples]
    shard_samples = [s for idx, s in enumerate(raw_samples) if idx % args.num_shards == args.shard_idx]

    views = [v.strip() for v in args.views.split(",") if v.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records, done = resume_records(out_path, args.resume, shard_samples, views, arms)

    with open(out_path, "a" if args.resume else "w", encoding="utf-8") as fout:
        for local_i, sample in enumerate(shard_samples):
            for vw in views:
                if (sample["id"], vw) in done:
                    continue
                ctx_key = "polluted_context" if vw == "polluted" else "original_context"
                messages = sample.get(ctx_key) or sample.get("messages")
                if not messages:
                    raise ValueError("Missing view")
                tools = sample.get("current_tools") or sample.get("tools")
                units, full_ids = build_context_units(tokenizer, messages, tools)
                if args.max_length > 0 and len(full_ids) > args.max_length:
                    raise ValueError("Refusing to truncate or silently drop a sample")
                prefix_ids, last_id = full_ids[:-1], int(full_ids[-1])
                unit_spans = [(int(u["start"]), int(u["end"])) for u in units]
                unit_texts = [get_unit_text_from_ids(tokenizer, full_ids, sp) for sp in unit_spans]
                unit_tools = [extract_all_tool_names(ut) for ut in unit_texts]
                hist_tool_set = {t for ts in unit_tools for t in ts}
                user_text = get_current_user_text(messages)
                prot_info = compute_schema_dependency_protection(user_text, unit_texts, tools=tools)

                with torch.no_grad():
                    pre_out = model.model(
                        input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev),
                        use_cache=True,
                    )
                base_kv = pre_out.past_key_values
                del pre_out
                if args.offload_base_kv:
                    base_kv = offload_kv_to_cpu(base_kv)

                # --- Arm 0: Vanilla ---
                t0 = time.perf_counter()
                kv_van = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                van_p = decode_until_tool_name_or_end(model, tokenizer, last_id, kv_van, max_probe_tokens=args.max_prefix_tokens)
                van_txt = (
                    tokenizer.decode(van_p["gen_ids"], skip_special_tokens=True)
                    if van_p["finished"]
                    else continue_greedy_decode(
                        model, tokenizer, van_p["last_token"], van_p["kv_cache"], van_p["gen_ids"],
                        max_new_tokens=args.max_new_tokens,
                    )
                )
                free_kv(van_p["kv_cache"])
                van_ms = (time.perf_counter() - t0) * 1000.0
                van_eval = evaluate_sample(sample, van_txt)
                van_eval.update({"triggered": 0, "latency_ms": round(van_ms, 2)})

                arm_results: Dict[str, Dict[str, Any]] = {"vanilla": van_eval}
                van_tool = van_p["tool_name"]

                if not units:
                    for a in ("r4_zero_hist", "r6_dual_track", "r10_fragility"):
                        arm_results[a] = dict(van_eval)
                else:
                    # --- Route 4: Zero-History Prior Contrast ---
                    t4 = time.perf_counter()
                    zh_msgs = build_zero_history_messages(messages)
                    _, zh_ids = build_context_units(tokenizer, zh_msgs, tools)
                    zh_pref, zh_last = zh_ids[:-1], int(zh_ids[-1])
                    with torch.no_grad():
                        zh_out = model.model(input_ids=torch.tensor([zh_pref], dtype=torch.long, device=dev), use_cache=True)
                    zh_p = decode_until_tool_name_or_end(
                        model, tokenizer, zh_last, zh_out.past_key_values, max_probe_tokens=args.max_prefix_tokens
                    )
                    free_kv(zh_p["kv_cache"])
                    del zh_out
                    zh_tool = zh_p["tool_name"]

                    r4_matched = [
                        ui for ui, tnames in enumerate(unit_tools)
                        if van_tool and (van_tool in tnames) and (not prot_info[ui]["protected"])
                    ]
                    if zh_tool and van_tool and (zh_tool != van_tool) and r4_matched:
                        kv_r4 = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                        apply_rope_shift_inplace(
                            kv_r4, [(unit_spans[ui], 1.0) for ui in r4_matched],
                            delta_pos=args.delta_pos, rope_theta=rope_theta, use_soft_prob=False,
                        )
                        r4_p = decode_until_tool_name_or_end(
                            model, tokenizer, last_id, kv_r4, max_probe_tokens=args.max_prefix_tokens
                        )
                        r4_txt = replay_if_named(model, tokenizer, last_id, base_kv, r4_p,
                            clone_past_key_values, van_txt, args.max_new_tokens)
                        r4_eval = evaluate_sample(sample, r4_txt)
                        r4_eval.update({"triggered": 1, "latency_ms": round((time.perf_counter() - t4) * 1000.0, 2)})
                        arm_results["r4_zero_hist"] = r4_eval
                    else:
                        arm_results["r4_zero_hist"] = dict(van_eval)

                    # --- Route 6: Detector-Free Dual-Track Virtual-Time Arbitration ---
                    t6 = time.perf_counter()
                    kv_b = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                    all_spans = [(sp, 1.0) for sp in unit_spans]
                    apply_rope_shift_inplace(
                        kv_b, all_spans, delta_pos=args.delta_pos, rope_theta=rope_theta, use_soft_prob=False
                    )
                    tb_p = decode_until_tool_name_or_end(
                        model, tokenizer, last_id, kv_b, max_probe_tokens=args.max_prefix_tokens
                    )
                    free_kv(tb_p["kv_cache"])
                    arb = arbitrate_dual_track(
                        van_tool,
                        van_p["mean_margin"],
                        tb_p["tool_name"],
                        tb_p["mean_margin"],
                        user_text=user_text,
                        tools=tools,
                        hist_tool_set=hist_tool_set,
                        margin_ratio_floor=args.r6_margin_ratio,
                    )
                    if arb["winner"] == "B":
                        kv_rep6 = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                        r6_txt = replay_prefix_and_continue(
                            model, tokenizer, last_id, kv_rep6, tb_p["gen_ids"], max_new_tokens=args.max_new_tokens
                        )
                        free_kv(kv_rep6)
                        r6_eval = evaluate_sample(sample, r6_txt)
                        r6_eval.update({"triggered": 1, "latency_ms": round((time.perf_counter() - t6) * 1000.0, 2)})
                        arm_results["r6_dual_track"] = r6_eval
                    else:
                        arm_results["r6_dual_track"] = dict(van_eval)

                    # --- Route 10: Small-Step Recency Fragility Probe (Delta = -512) ---
                    t10 = time.perf_counter()
                    unprot_spans = [(unit_spans[ui], 1.0) for ui in range(len(units)) if not prot_info[ui]["protected"]]
                    if not unprot_spans:
                        arm_results["r10_fragility"] = dict(van_eval)
                    else:
                        kv_p0 = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                        with torch.no_grad():
                            l0 = model(input_ids=torch.tensor([[last_id]], dtype=torch.long, device=dev),
                                       past_key_values=kv_p0, use_cache=True).logits[0, -1, :]
                        free_kv(kv_p0)

                        kv_pm = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                        apply_rope_shift_inplace(
                            kv_pm, unprot_spans, delta_pos=args.r10_probe_delta, rope_theta=rope_theta, use_soft_prob=False
                        )
                        with torch.no_grad():
                            lm = model(input_ids=torch.tensor([[last_id]], dtype=torch.long, device=dev),
                                       past_key_values=kv_pm, use_cache=True).logits[0, -1, :]
                        free_kv(kv_pm)

                        skl = symmetric_kl_from_logits(l0, lm)
                        top1_flip = int(torch.argmax(l0).item()) != int(torch.argmax(lm).item())
                        if skl >= args.r10_kl_thresh or top1_flip:
                            kv_r10 = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                            apply_rope_shift_inplace(
                                kv_r10, unprot_spans, delta_pos=args.delta_pos, rope_theta=rope_theta, use_soft_prob=False
                            )
                            r10_p = decode_until_tool_name_or_end(
                                model, tokenizer, last_id, kv_r10, max_probe_tokens=args.max_prefix_tokens
                            )
                            r10_txt = replay_if_named(model, tokenizer, last_id, base_kv, r10_p,
                                clone_past_key_values, van_txt, args.max_new_tokens)
                            r10_eval = evaluate_sample(sample, r10_txt)
                            r10_eval.update({
                                "triggered": 1,
                                "probe_kl": round(skl, 4),
                                "latency_ms": round((time.perf_counter() - t10) * 1000.0, 2),
                            })
                            arm_results["r10_fragility"] = r10_eval
                        else:
                            r10_eval = dict(van_eval)
                            r10_eval["probe_kl"] = round(skl, 4)
                            arm_results["r10_fragility"] = r10_eval

                free_kv(base_kv)
                rec = {"sample_id": sample["id"], "seed_id": sample["provenance"]["seed_id"], "view": vw, "arms": arm_results}
                records.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()

    print_dual_view_summary(records, arms, f"ContextPollute v18 — R4/R6/R10 Shard {args.shard_idx}")


def main() -> None:
    p = argparse.ArgumentParser(description="v18 Routes 4, 6, 10 (Zero-Hist, Dual-Track, Recency Fragility)")
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--model", type=str, default="Qwen/Qwen3-8B")
    p.add_argument("--views", type=str, default="polluted,clean")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--delta-pos", type=float, default=-4096.0)
    p.add_argument("--r6-margin-ratio", type=float, default=0.75)
    p.add_argument("--r10-probe-delta", type=float, default=-512.0)
    p.add_argument("--r10-kl-thresh", type=float, default=0.12)
    p.add_argument("--max-prefix-tokens", type=int, default=36)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--max-length", type=int, default=0)
    p.add_argument("--offload-base-kv", action="store_true")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--repo-root", type=str, default="third_party/Contextpollute")
    p.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    p.add_argument("--v9-dir", type=str, default="experiments/contextpollute_v9_d3_rope")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    run_r4_r6_r10(args)


if __name__ == "__main__":
    main()
