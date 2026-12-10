#!/usr/bin/env python3
"""Track 2: Head-to-Head External Baselines Comparison on ContextPollute OOD600.

Evaluates 7 arms on the exact same prefilled KV cache + measures exact Re-Prefill / Tail Refresh
TTFT latency (ms) to construct the Accuracy–TTFT Pareto Front across models:
  1. polluted_vanilla              : Untouched polluted baseline
  2. baseline_strong_prompt        : Explicit anti-pollution system prompt (full Re-Prefill)
  3. baseline_bm25_prune_reprefill : Lexical BM25 turn pruning + full Re-Prefill (measures ms)
  4. baseline_attn_evict_h2o       : H2O/SnapKV-style low-attention KV eviction (0ms)
  5. baseline_kveraser_hard_zero   : KVEraser-style hard V-zeroing without K balancing (0ms)
  6. ours_v6_decoupled_antiquery   : Ours (0ms zero-recompute)
  7. ours_reliability_kv_plus_tail : Ours (~35-tok masked tail refresh, measures ms)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from cross_baselines_core import (
    apply_kveraser_hard_zero_inplace,
    apply_reliability_kv_inplace,
    apply_v6_decoupled_antiquery_inplace,
    bm25_select_pruned_units,
    build_strong_prompt_messages,
    compute_span_prf,
    greedy_decode_zero_mask,
    h2o_select_evicted_spans,
    paired_bootstrap,
    prefill_and_decode_fresh,
    run_masked_tail_refresh,
    score_units_two_layer,
)

OOD_BASELINE_ARMS: Tuple[str, ...] = (
    "polluted_vanilla",
    "baseline_strong_prompt",
    "baseline_bm25_prune_reprefill",
    "baseline_attn_evict_h2o",
    "baseline_kveraser_hard_zero",
    "ours_v6_decoupled_antiquery",
    "ours_reliability_kv_plus_tail",
)


def evaluate_ood_baselines(args: argparse.Namespace) -> None:
    if args.v3_dir is not None:
        sys.path.insert(0, str(args.v3_dir))
    from run_contextpollute_dual_gate_probe import (
        compute_message_token_spans,
        extract_seed_id,
        get_decoder_layers,
        get_pre_mlp_module,
        locate_inserted_message_span,
    )
    from run_contextpollute_gated_eval import (
        build_atomic_tool_turns,
        clone_kv_cache,
        load_official_metrics,
        parse_action_compat,
        select_polluted_units,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer

    metrics_mod = load_official_metrics(args.repo_root)
    rows = [json.loads(l) for l in args.data.open(encoding="utf-8") if l.strip()]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    indexed_rows = list(enumerate(rows))
    if args.num_shards > 1:
        indexed_rows = [(i, r) for i, r in indexed_rows if i % args.num_shards == args.shard_idx]

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    dec_layer = int(bundle["decision_layer"])
    rcpt_layers = [int(x) for x in bundle["receipt_layers"]]
    watch_layers = sorted(set(rcpt_layers + [dec_layer]))

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()

    dec_layers = get_decoder_layers(model)
    buf: Dict[int, torch.Tensor] = {}
    cap = [False]
    handles = []
    for li in watch_layers:
        mod = get_pre_mlp_module(dec_layers[li])

        def _make_h(lid: int):
            def _h(_m, inp):
                if cap[0] and inp:
                    buf[lid] = inp[0][0].detach().to(dtype=torch.float32, device="cpu")
            return _h

        handles.append(mod.register_forward_pre_hook(_make_h(li)))

    hw = None if args.uniform_heads else bundle.get("head_weights")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    try:
        with args.out.open("w", encoding="utf-8") as fout:
            for idx, (orig_idx, row) in enumerate(indexed_rows):
                orig_msgs = row["original_context"]
                poll_msgs = row["polluted_context"]
                tools = row.get("current_tools") or row.get("tools") or None
                ins_s, ins_e = locate_inserted_message_span(orig_msgs, poll_msgs, row.get("source_span"))
                full_ids, msg_spans = compute_message_token_spans(tok, poll_msgs, tools, max_length=args.max_length)
                if len(full_ids) < 8:
                    continue
                prefix_ids, last_id = full_ids[:-1], full_ids[-1]
                prefix_len = len(prefix_ids)

                gold_tok_spans: List[Tuple[int, int]] = []
                for m_i in range(max(0, ins_s), min(len(msg_spans), ins_e)):
                    ts, te = msg_spans[m_i]
                    te = min(te, prefix_len)
                    if te > ts:
                        gold_tok_spans.append((ts, te))

                buf.clear()
                cap[0] = True
                with torch.inference_mode():
                    pre_out = model(
                        input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=model.device),
                        use_cache=True,
                        logits_to_keep=1,
                    )
                prefix_cache = pre_out.past_key_values
                rcpt_prefix_h = [buf[li].clone() for li in rcpt_layers]

                c_q = clone_kv_cache(prefix_cache)
                buf.clear()
                with torch.inference_mode():
                    model(
                        input_ids=torch.tensor([[last_id]], dtype=torch.long, device=model.device),
                        past_key_values=c_q,
                        use_cache=False,
                        logits_to_keep=1,
                    )
                del c_q
                cap[0] = False
                hq_dec = F.normalize(buf[dec_layer][-1], p=2, dim=-1)
                hq_rcpt = [buf[li][-1].clone() for li in rcpt_layers]
                buf.clear()

                p_call = float(torch.sigmoid(hq_dec @ bundle["decision_weight"].float() + float(bundle["decision_bias"])).item())
                valid_units, scored_units = score_units_two_layer(
                    poll_msgs, msg_spans, prefix_len, rcpt_prefix_h, hq_rcpt,
                    bundle["receipt_weight"], bundle["receipt_bias"], build_atomic_tool_turns,
                )
                polluted_units = select_polluted_units(
                    scored_units,
                    threshold=args.receipt_threshold,
                    margin_over_median=args.margin_over_median,
                    max_masked_units=0,
                )
                active_poll = polluted_units if (p_call >= args.call_threshold) else []
                ours_tp, ours_pn, gold_n = compute_span_prf([sp for sp, _ in active_poll], gold_tok_spans)

                outputs: Dict[str, str] = {}
                lat_ms: Dict[str, float] = {}

                # 1. Polluted Vanilla
                c = clone_kv_cache(prefix_cache)
                outputs["polluted_vanilla"] = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                del c

                # 2. Baseline: Strong Anti-Pollution Prompt (full Re-Prefill)
                sp_msgs = build_strong_prompt_messages(poll_msgs)
                sp_ids, _ = compute_message_token_spans(tok, sp_msgs, tools, max_length=args.max_length)
                outputs["baseline_strong_prompt"], lat_ms["strong_prompt_ms"] = prefill_and_decode_fresh(
                    model, tok, sp_ids, args.max_new_tokens
                )

                # 3. Baseline: BM25 Turn-Retrieval Pruning + Re-Prefill
                pruned_u_idx, pruned_msgs = bm25_select_pruned_units(poll_msgs, valid_units)
                bm25_spans = [scored_units[ui][0] for ui in pruned_u_idx if ui < len(scored_units)]
                bm25_tp, bm25_pn, _ = compute_span_prf(bm25_spans, gold_tok_spans)
                bm25_ids, _ = compute_message_token_spans(tok, pruned_msgs, tools, max_length=args.max_length)
                outputs["baseline_bm25_prune_reprefill"], lat_ms["bm25_reprefill_ms"] = prefill_and_decode_fresh(
                    model, tok, bm25_ids, args.max_new_tokens
                )

                # 4. Baseline: H2O / SnapKV Attention-Score KV Eviction
                c = clone_kv_cache(prefix_cache)
                h2o_spans = h2o_select_evicted_spans(c, [sp for sp, _ in scored_units])
                h2o_tp, h2o_pn, _ = compute_span_prf([sp for sp, _ in h2o_spans], gold_tok_spans)
                if h2o_spans:
                    apply_kveraser_hard_zero_inplace(c, h2o_spans, zero_k=True)
                outputs["baseline_attn_evict_h2o"] = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                del c

                # 5. Baseline: KVEraser-Style Hard V-Zeroing (no K entropy balancing)
                c = clone_kv_cache(prefix_cache)
                if active_poll:
                    apply_kveraser_hard_zero_inplace(c, active_poll, zero_k=False)
                outputs["baseline_kveraser_hard_zero"] = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                del c

                # 6. Ours (0ms): v6 Decoupled Anti-Query
                c = clone_kv_cache(prefix_cache)
                if active_poll:
                    apply_v6_decoupled_antiquery_inplace(c, active_poll, hw)
                outputs["ours_v6_decoupled_antiquery"] = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                del c

                # 7. Ours (~35-tok Masked Tail Refresh): Posterior Reliability KV + Tail
                c = clone_kv_cache(prefix_cache)
                tail_ms = 0.0
                if active_poll:
                    apply_reliability_kv_inplace(c, active_poll, p_call=p_call)
                    c, _, tail_ms = run_masked_tail_refresh(model, c, prefix_ids, msg_spans, active_poll)
                lat_ms["ours_tail_ms"] = tail_ms
                outputs["ours_reliability_kv_plus_tail"] = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                del c, prefix_cache, pre_out
                torch.cuda.empty_cache()

                arms_payload = {}
                for arm in OOD_BASELINE_ARMS:
                    pred = parse_action_compat(metrics_mod, outputs[arm])
                    ev = metrics_mod.evaluate_sample(row, pred)
                    arms_payload[arm] = {"raw_output": outputs[arm], "pred_action": pred, "eval": ev}

                rec = {
                    "id": row.get("id"),
                    "seed_id": extract_seed_id(row, fallback_idx=orig_idx),
                    "p_call": round(p_call, 4),
                    "ours_span": [ours_tp, ours_pn, gold_n],
                    "bm25_span": [bm25_tp, bm25_pn, gold_n],
                    "h2o_span": [h2o_tp, h2o_pn, gold_n],
                    "latency_ms": {k: round(v, 2) for k, v in lat_ms.items()},
                    "arms": arms_payload,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if (idx + 1) % 25 == 0:
                    print(f"[OOD600-Baselines] Shard {args.shard_idx}: {idx + 1}/{len(indexed_rows)} ({time.perf_counter() - t_start:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()


def _prf(triples: Sequence[Sequence[int]]) -> Tuple[float, float, float]:
    tp = sum(t[0] for t in triples)
    pn = sum(t[1] for t in triples)
    gn = sum(t[2] for t in triples)
    p = tp / max(1, pn)
    r = tp / max(1, gn)
    f1 = 2 * p * r / max(1e-8, p + r)
    return round(p * 100.0, 2), round(r * 100.0, 2), round(f1 * 100.0, 2)


def summarize_ood_baselines(out_path: Path) -> None:
    rows = [json.loads(l) for l in out_path.open(encoding="utf-8") if l.strip()]
    if not rows:
        print(f"No rows found in {out_path}")
        return
    n = len(rows)
    op, or_, of1 = _prf([r["ours_span"] for r in rows])
    bp, br, bf1 = _prf([r["bm25_span"] for r in rows])
    hp, hr, hf1 = _prf([r["h2o_span"] for r in rows])
    sp_ms = float(np.mean([r["latency_ms"].get("strong_prompt_ms", 0.0) for r in rows]))
    bm25_ms = float(np.mean([r["latency_ms"].get("bm25_reprefill_ms", 0.0) for r in rows]))
    tail_ms = float(np.mean([r["latency_ms"].get("ours_tail_ms", 0.0) for r in rows]))

    print(f"\n=== ContextPollute OOD600 External Baselines Head-to-Head Summary (N={n}) ===")
    print(f"Localization Span F1 | Ours={of1:.2f}% (P={op:.1f}%, R={or_:.1f}%) | BM25={bf1:.2f}% | H2O={hf1:.2f}%")
    print(f"Extra Recompute TTFT | StrongPrompt={sp_ms:.1f} ms | BM25 Re-Prefill={bm25_ms:.1f} ms | Ours Tail={tail_ms:.1f} ms ({bm25_ms / max(0.1, tail_ms):.2f}x faster)")
    print(f"{'Arm':32s} | {'BehMac':>7s} | {'TCR':>7s} | {'Dec':>7s} | {'DPR':>6s} | {'DRR':>6s}")
    print("-" * 80)

    vecs: Dict[str, np.ndarray] = {}
    arm_stats: Dict[str, Any] = {}
    for arm in OOD_BASELINE_ARMS:
        evs = [r["arms"][arm]["eval"] for r in rows]
        beh = np.array([1 if e["behavior_correct"] else 0 for e in evs], dtype=np.int32)
        vecs[arm] = beh
        dec = float(np.mean([1 if e["decision_correct"] else 0 for e in evs]) * 100.0)
        call_evs = [e for e in evs if not e.get("ocr_applicable")]
        non_evs = [e for e in evs if e.get("ocr_applicable")]
        tcr = sum(1 for e in call_evs if e["behavior_correct"]) / max(len(call_evs), 1) * 100.0
        non_acc = sum(1 for e in non_evs if e["behavior_correct"]) / max(len(non_evs), 1) * 100.0 if non_evs else None
        beh_mac = 0.5 * (tcr + non_acc) if non_acc is not None else tcr
        dpr_a = [e["dpr_hit"] for e in evs if e.get("dpr_applicable")]
        drr_a = [e["drr_hit"] for e in evs if e.get("drr_applicable")]
        dpr = float(np.mean(dpr_a) * 100.0) if dpr_a else 0.0
        drr = float(np.mean(drr_a) * 100.0) if drr_a else 0.0
        arm_stats[arm] = {"beh_mac": round(beh_mac, 2), "tcr": round(tcr, 2), "dec": round(dec, 2), "dpr": round(dpr, 2), "drr": round(drr, 2)}
        print(f"{arm:32s} | {beh_mac:6.2f}% | {tcr:6.2f}% | {dec:6.2f}% | {dpr:5.2f}% | {drr:5.2f}%")

    print("\n--- Paired Bootstrap BehaviorAcc vs polluted_vanilla (5,000 draws) ---")
    boot_van = {}
    for arm in OOD_BASELINE_ARMS[1:]:
        b = paired_bootstrap(vecs[arm], vecs["polluted_vanilla"])
        boot_van[arm] = b
        print(f"  {arm:32s}: {b['delta_pp']:+6.2f} pp  95% CI [{b['ci95_low_pp']:+6.2f}, {b['ci95_high_pp']:+6.2f}]  W/L=+{b['wins']}/-{b['losses']}")

    print("\n--- Paired Bootstrap BehaviorAcc vs baseline_bm25_prune_reprefill (5,000 draws) ---")
    boot_bm25 = {}
    for arm in ("ours_v6_decoupled_antiquery", "ours_reliability_kv_plus_tail"):
        b = paired_bootstrap(vecs[arm], vecs["baseline_bm25_prune_reprefill"])
        boot_bm25[arm] = b
        print(f"  {arm:32s}: {b['delta_pp']:+6.2f} pp  95% CI [{b['ci95_low_pp']:+6.2f}, {b['ci95_high_pp']:+6.2f}]  W/L=+{b['wins']}/-{b['losses']}")

    summary = {
        "n": n,
        "span_f1": {"ours": of1, "bm25": bf1, "h2o": hf1},
        "latency_ms": {"strong_prompt_ms": round(sp_ms, 2), "bm25_reprefill_ms": round(bm25_ms, 2), "ours_tail_ms": round(tail_ms, 2)},
        "arms": arm_stats,
        "bootstrap_vs_vanilla": boot_van,
        "bootstrap_vs_bm25": boot_bm25,
    }
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="ContextPollute OOD600 External Baselines Head-to-Head Evaluator")
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--bundle", type=Path, default=None)
    ap.add_argument("--v3-dir", type=Path, default=None)
    ap.add_argument("--repo-root", type=Path, default=Path("third_party/Contextpollute"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--uniform-heads", action="store_true")
    ap.add_argument("--call-threshold", type=float, default=0.50)
    ap.add_argument("--receipt-threshold", type=float, default=0.55)
    ap.add_argument("--margin-over-median", type=float, default=0.08)
    ap.add_argument("--max-length", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if args.summarize_only:
        summarize_ood_baselines(args.out)
        return
    if args.data is None or args.bundle is None:
        raise ValueError("--data and --bundle are required unless --summarize-only is set")
    evaluate_ood_baselines(args)
    if args.num_shards == 1:
        summarize_ood_baselines(args.out)


if __name__ == "__main__":
    main()
