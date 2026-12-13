#!/usr/bin/env python3
"""ContextPollute v18 — Structural Schema & Reversible-Recall Routes (R8, R12, R13).

Evaluates 3 zero-training routes sharing a single base KV prefill per sample/view:
  - vanilla               : Unprotected greedy decode
  - r8_schema_guard       : Route 8 — Explicit Tool Schema & Stateful Dependency Guard
                            Protects any unit with entity overlap, output-key<->input-param overlap,
                            or shared stateful resource domain; ages only unprotected high-attention units.
  - r12_default_age_recall: Route 12 — Paradigm Inversion: Default Mild Aging + On-Demand Reversible Recall
                            1) Applies default mild aging R(-delta_mild) to ALL completed historical turns.
                            2) Pulls back ONLY structurally/entity-linked units via exact inverse R(+delta_mild).
                            Demonstrates exact RoPE reversibility as a working-memory scheduler!
  - r13_schema_align      : Route 13 — Static Query-to-Tool Alignment vs History Inertia Disagreement
                            Ranks candidate tools statically against user query; if vanilla's predicted tool
                            is ranked outside top-K AND echoes a non-protected historical unit -> age & replay.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from route_utils import load_options, resume_records, replay_if_named, age_and_recall
from v17_common import (
    apply_rope_shift_inplace,
    capture_q_and_hidden_on_step,
    clone_kv_to_device,
    compute_unit_attention_attribution,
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
)
from run_r1_lazy_reverse_check import (
    continue_greedy_decode,
    decode_until_tool_name_or_end,
    replay_prefix_and_continue,
)


def run_r8_r12_r13(args: argparse.Namespace) -> None:
    arms = ["vanilla", "r8_schema_guard", "r12_default_age_recall", "r13_schema_align"]
    if args.summarize_only:
        recs = [json.loads(line) for line in open(args.out, encoding="utf-8") if line.strip()]
        print_dual_view_summary(recs, arms, "ContextPollute v18 — Routes 8 / 12 / 13 Summary")
        return

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    sys.path.insert(0, str(Path(args.v9_dir).resolve()))
    from v17_adapter import build_context_units, clone_past_key_values, load_contextpollute_eval
    from d3_rope_unified import greedy_decode_plain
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
                user_text = get_current_user_text(messages)
                ranked_tools = rank_tools_by_query_alignment(user_text, tools)
                top_k_tools = {name for name, sc in ranked_tools[: args.r13_top_k] if sc > 0.0}

                with torch.no_grad():
                    pre_out = model.model(
                        input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev),
                        use_cache=True,
                    )
                base_kv = pre_out.past_key_values
                del pre_out

                if args.offload_base_kv:
                    base_kv = offload_kv_to_cpu(base_kv)
                kv_probe = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                _, q_by_layer, _ = capture_q_and_hidden_on_step(
                    model, torch.tensor([[last_id]], dtype=torch.long, device=dev), past_key_values=kv_probe
                )
                attn_stats = compute_unit_attention_attribution(
                    q_by_layer, kv_probe, unit_spans, rope_theta=rope_theta, query_pos=len(prefix_ids)
                )
                free_kv(kv_probe)
                del q_by_layer


                # Arm 0: Vanilla (decoded via tool-name prefix so R13 can reuse it at zero cost)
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
                van_eval = evaluate_sample(sample, van_txt)
                van_eval.update({"triggered": 0, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)})
                arm_results: Dict[str, Dict[str, Any]] = {"vanilla": van_eval}

                van_tool = van_p["tool_name"]
                prot_info = compute_schema_dependency_protection(
                    user_text, unit_texts, tools=tools, candidate_tool=van_tool
                )

                if not units:
                    for a in ("r8_schema_guard", "r12_default_age_recall", "r13_schema_align"):
                        arm_results[a] = dict(van_eval)
                else:
                    # --- Route 8: Explicit Schema Dependency Guard ---
                    r8_idx = sorted(
                        [ui for ui in range(len(units))
                         if (not prot_info[ui]["protected"]) and attn_stats["v_weighted_mass"][ui] >= args.r8_tau],
                        key=lambda i: attn_stats["v_weighted_mass"][i],
                        reverse=True,
                    )[: args.max_units]
                    if not r8_idx:
                        arm_results["r8_schema_guard"] = dict(van_eval)
                    else:
                        t8 = time.perf_counter()
                        kv_r8 = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                        apply_rope_shift_inplace(
                            kv_r8, [(unit_spans[ui], 1.0) for ui in r8_idx],
                            delta_pos=args.delta_pos, rope_theta=rope_theta, use_soft_prob=False,
                        )
                        r8_txt = greedy_decode_plain(model, tokenizer, last_id, kv_r8, max_new_tokens=args.max_new_tokens)
                        free_kv(kv_r8)
                        r8_ev = evaluate_sample(sample, r8_txt)
                        r8_ev.update({"triggered": 1, "selected_units": r8_idx, "latency_ms": round((time.perf_counter() - t8) * 1000.0, 2)})
                        arm_results["r8_schema_guard"] = r8_ev

                    # --- Route 12: Default Mild Aging + On-Demand Reversible Recall ---
                    t12 = time.perf_counter()
                    kv_r12 = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                    recalled_idx = [i for i,guard in enumerate(prot_info) if guard["protected"]]
                    age_and_recall(kv_r12, unit_spans, recalled_idx, args.r12_mild_delta, rope_theta)
                    r12_txt = greedy_decode_plain(model, tokenizer, last_id, kv_r12, max_new_tokens=args.max_new_tokens)
                    free_kv(kv_r12)
                    r12_ev = evaluate_sample(sample, r12_txt)
                    r12_ev.update({
                        "triggered": 1 if len(recalled_idx) < len(units) else 0,
                        "recalled_units": recalled_idx,
                        "latency_ms": round((time.perf_counter() - t12) * 1000.0, 2),
                    })
                    arm_results["r12_default_age_recall"] = r12_ev

                    # --- Route 13: Schema-Alignment Disagreement ---
                    r13_matched = [
                        ui for ui, tn in enumerate(unit_tools)
                        if van_tool and (van_tool in tn) and (not prot_info[ui]["protected"])
                    ]
                    misaligned = bool(van_tool and top_k_tools and (van_tool not in top_k_tools))
                    if misaligned and r13_matched:
                        t13 = time.perf_counter()
                        kv_r13 = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                        apply_rope_shift_inplace(
                            kv_r13, [(unit_spans[ui], 1.0) for ui in r13_matched],
                            delta_pos=args.delta_pos, rope_theta=rope_theta, use_soft_prob=False,
                        )
                        r13_p = decode_until_tool_name_or_end(
                            model, tokenizer, last_id, kv_r13, max_probe_tokens=args.max_prefix_tokens
                        )
                        r13_txt = replay_if_named(model, tokenizer, last_id, base_kv, r13_p,
                            clone_past_key_values, van_txt, args.max_new_tokens)
                        r13_ev = evaluate_sample(sample, r13_txt)
                        r13_ev.update({"triggered": 1, "selected_units": r13_matched, "latency_ms": round((time.perf_counter() - t13) * 1000.0, 2)})
                        arm_results["r13_schema_align"] = r13_ev
                    else:
                        arm_results["r13_schema_align"] = dict(van_eval)

                free_kv(base_kv)
                rec = {"sample_id": sample["id"], "seed_id": sample["provenance"]["seed_id"], "view": vw, "arms": arm_results}
                records.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()

    print_dual_view_summary(records, arms, f"ContextPollute v18 — R8/R12/R13 Shard {args.shard_idx}")


def main() -> None:
    p = argparse.ArgumentParser(description="v18 Routes 8, 12, 13 (Schema Guard, Default-Age+Recall, Schema Alignment)")
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--model", type=str, default="Qwen/Qwen3-8B")
    p.add_argument("--views", type=str, default="polluted,clean")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--delta-pos", type=float, default=-4096.0)
    p.add_argument("--r8-tau", type=float, default=0.15)
    p.add_argument("--r12-mild-delta", type=float, default=-768.0)
    p.add_argument("--r13-top-k", type=int, default=3)
    p.add_argument("--max-units", type=int, default=2)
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
    run_r8_r12_r13(args)


if __name__ == "__main__":
    main()
