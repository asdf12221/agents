#!/usr/bin/env python3
"""ContextPollute v18 — Single-Pass Mechanistic & Info-Theoretic Routes (R5, R7, R9).

Evaluates 3 zero-training, single-pass-scored routes sharing a single base KV prefill:
  - vanilla          : Unprotected greedy decode
  - r5_phase_grad    : Route 5 — Exact Analytical First-Order RoPE Phase-Gradient Attribution
                       Selects non-protected units with highest d(attn*||V||)/d(Delta)|_{0} >= tau_pg
  - r7_logit_lens    : Route 7 — Mid-Layer vs Final-Layer Logit-Lens Hijack Detection
                       Only triggers when mid-layer (55%) vs final-layer top-1 drifts (or JS >= js_thresh),
                       targeting top non-protected attention units
  - r9_surprisal_gap : Route 9 — Information-Theoretic Surprisal Drop vs Hijack Gap
                       Measures whether history reduced user-query NLL (`surprisal_drop = NLL_zero - NLL_full`);
                       triggers when history gave low/negative info gain on u_t yet high attention mass.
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

from route_utils import load_options, resume_records, user_nll
from v17_common import (
    apply_rope_shift_inplace,
    capture_q_and_hidden_on_step,
    clone_kv_to_device,
    compute_unit_attention_attribution,
    free_kv,
    get_current_user_text,
    get_unit_text_from_ids,
    offload_kv_to_cpu,
    print_dual_view_summary,
)
from v18_common import (
    compute_logit_lens_drift,
    compute_phase_gradient_attribution,
    compute_schema_dependency_protection,
    compute_sequence_tail_nll,
    compute_surprisal_hijack_scores,
)
from run_r4_r6_r10_counterfactual_probes import build_zero_history_messages


def run_r5_r7_r9(args: argparse.Namespace) -> None:
    arms = ["vanilla", "r5_phase_grad", "r7_logit_lens", "r9_surprisal_gap"]
    if args.summarize_only:
        recs = [json.loads(line) for line in open(args.out, encoding="utf-8") if line.strip()]
        print_dual_view_summary(recs, arms, "ContextPollute v18 — Routes 5 / 7 / 9 Summary")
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
                user_text = get_current_user_text(messages)
                prot_info = compute_schema_dependency_protection(user_text, unit_texts, tools=tools)

                # Prefill full prefix (computes logits for R9 user-tail NLL simultaneously!)
                pref_t = torch.tensor([prefix_ids], dtype=torch.long, device=dev)
                with torch.no_grad():
                    pre_out = model.model(input_ids=pref_t, use_cache=True)
                base_kv = pre_out.past_key_values
                nll_full, user_ids = user_nll(model, tokenizer, messages, tools, prefix_ids, pre_out.last_hidden_state)
                del pre_out

                # Single decision-step forward capturing Q states + all hidden states for R5 / R7 / R9
                if args.offload_base_kv:
                    base_kv = offload_kv_to_cpu(base_kv)
                kv_probe = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                step_out, q_by_layer, _ = capture_q_and_hidden_on_step(
                    model, torch.tensor([[last_id]], dtype=torch.long, device=dev), past_key_values=kv_probe
                )
                ll_info = compute_logit_lens_drift(model, step_out.hidden_states, mid_layer_frac=args.r7_mid_frac)
                attn_stats = compute_unit_attention_attribution(
                    q_by_layer, kv_probe, unit_spans, rope_theta=rope_theta, query_pos=len(prefix_ids)
                )
                pg_stats = compute_phase_gradient_attribution(
                    q_by_layer, kv_probe, unit_spans, rope_theta=rope_theta, query_pos=len(prefix_ids)
                )
                free_kv(kv_probe)
                del q_by_layer, step_out

                # Zero-history user NLL for R9 surprisal drop
                zh_msgs = build_zero_history_messages(messages)
                _, zh_ids = build_context_units(tokenizer, zh_msgs, tools)
                zh_t = torch.tensor([zh_ids[:-1]], dtype=torch.long, device=dev)
                with torch.no_grad():
                    zh_output = model.model(input_ids=zh_t, use_cache=False)
                nll_zero, zero_ids = user_nll(model, tokenizer, zh_msgs, tools, zh_ids[:-1], zh_output.last_hidden_state)
                if user_ids != zero_ids:
                    raise ValueError("R9 requires matched user tokens")
                del zh_output
                surprisal_drop = nll_zero - nll_full  # >0 means history helped predict u_t


                # Arm 0: Vanilla
                t0 = time.perf_counter()
                kv_van = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                van_txt = greedy_decode_plain(model, tokenizer, last_id, kv_van, max_new_tokens=args.max_new_tokens)
                free_kv(kv_van)
                van_eval = evaluate_sample(sample, van_txt)
                van_eval.update({"triggered": 0, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)})
                arm_results: Dict[str, Dict[str, Any]] = {"vanilla": van_eval}

                # Select spans for R5, R7, R9
                r5_idx = sorted(
                    [ui for ui in range(len(units))
                     if (not prot_info[ui]["protected"]) and pg_stats["abs_phase_sens"][ui] >= args.r5_tau],
                    key=lambda i: pg_stats["abs_phase_sens"][i],
                    reverse=True,
                )[: args.max_units]

                r7_idx: List[int] = []
                if ll_info["drifted"] or ll_info["js_div"] >= args.r7_js_thresh:
                    r7_idx = sorted(
                        [ui for ui in range(len(units)) if not prot_info[ui]["protected"]],
                        key=lambda i: attn_stats["v_weighted_mass"][i],
                        reverse=True,
                    )[: args.max_units]

                r9_scores = compute_surprisal_hijack_scores(
                    attn_stats["v_weighted_mass"], [surprisal_drop] * len(units), gamma=args.r9_gamma
                )
                r9_idx = sorted(
                    [ui for ui in range(len(units))
                     if (not prot_info[ui]["protected"]) and r9_scores[ui] >= args.r9_tau],
                    key=lambda i: r9_scores[i],
                    reverse=True,
                )[: args.max_units]

                cache_by_sel: Dict[Tuple[int, ...], Tuple[str, float]] = {}
                for arm_name, sel_idx in (("r5_phase_grad", r5_idx), ("r7_logit_lens", r7_idx), ("r9_surprisal_gap", r9_idx)):
                    if not sel_idx:
                        arm_results[arm_name] = dict(van_eval)
                        continue
                    key = tuple(sorted(sel_idx))
                    if key not in cache_by_sel:
                        ts = time.perf_counter()
                        kv_c = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                        apply_rope_shift_inplace(
                            kv_c, [(unit_spans[ui], 1.0) for ui in sel_idx],
                            delta_pos=args.delta_pos, rope_theta=rope_theta, use_soft_prob=False,
                        )
                        txt = greedy_decode_plain(model, tokenizer, last_id, kv_c, max_new_tokens=args.max_new_tokens)
                        free_kv(kv_c)
                        cache_by_sel[key] = (txt, (time.perf_counter() - ts) * 1000.0)
                    txt, ms = cache_by_sel[key]
                    ev = evaluate_sample(sample, txt)
                    ev.update({"triggered": 1, "selected_units": list(sel_idx), "latency_ms": round(ms, 2)})
                    arm_results[arm_name] = ev

                free_kv(base_kv)
                rec = {
                    "sample_id": sample["id"], "seed_id": sample["provenance"]["seed_id"],
                    "view": vw,
                    "user_nll_tokens": len(user_ids),
                    "phase_gradient": pg_stats["phase_sens"],
                    "surprisal_drop": round(surprisal_drop, 4),
                    "logit_lens_drifted": ll_info["drifted"],
                    "logit_lens_js": round(ll_info["js_div"], 4),
                    "arms": arm_results,
                }
                records.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()

    print_dual_view_summary(records, arms, f"ContextPollute v18 — R5/R7/R9 Shard {args.shard_idx}")


def main() -> None:
    p = argparse.ArgumentParser(description="v18 Routes 5, 7, 9 (Phase-Gradient, Logit-Lens, Surprisal Gap)")
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--model", type=str, default="Qwen/Qwen3-8B")
    p.add_argument("--views", type=str, default="polluted,clean")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--delta-pos", type=float, default=-4096.0)
    p.add_argument("--r5-tau", type=float, default=0.002)
    p.add_argument("--r7-mid-frac", type=float, default=0.55)
    p.add_argument("--r7-js-thresh", type=float, default=0.25)
    p.add_argument("--r9-gamma", type=float, default=1.0)
    p.add_argument("--r9-tau", type=float, default=0.08)
    p.add_argument("--max-units", type=int, default=2)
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
    run_r5_r7_r9(args)


if __name__ == "__main__":
    main()
