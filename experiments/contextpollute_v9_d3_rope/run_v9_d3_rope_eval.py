#!/usr/bin/env python3
"""ContextPollute v9 Unified D3 + Isometric RoPE Time-Shift Evaluator (10-Arm Ablation).

Directly integrates trained `d3_listwise_gate.pt` (95.33% / 94.33% / 93.75% OOD F1) into downstream
0ms zero-recompute defense and runs a clean 10-arm ablation across Qwen3-4B, Llama-3.1-8B, and Hermes-3-8B:

   1. polluted_vanilla   : Untouched polluted baseline
   2. v4_d5_rope4096     : Prior v4 linear gate + D5 RoPE -4096 (exact reference for D3 upgrade delta)
   3. d3_v5_kv           : D3 gate + v5 length-diluted KV
   4. d3_d2_log_prior    : D3 gate + D2 Bayesian log-prior (100% read-only KV)
   5. d3_d5_rope4096     : D3 gate + D5 RoPE -4096 (pure isometric key rotation, zero V mutation)
   6. d3_d5_rope16384    : D3 gate + D5 RoPE -16384 (deeper virtual aging for high-rope_theta / sticky models)
   7. d3_d5_plus_d2      : D3 gate + D5 RoPE -4096 + D2 log-prior (eps=0.10) — zero V mutation!
   8. d3_d5_plus_e1      : D3 gate + D5 RoPE -4096 + E1 Clean-Expectation v_bar_C (unified 2-regime!)
   9. d3_d5_d2_e1        : D3 gate + D5 RoPE -4096 + D2 (eps=0.15) + E1 (strength=0.85)
  10. d3_d5_e1_e2_guard  : D3 gate + (D5 + E1) wrapped with E2 1-token entropy auto-rollback guard
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from d3_rope_unified import (
    apply_d5_rope_time_shift_inplace,
    apply_e1_clean_expectation_v_inplace,
    apply_v5_length_diluted_kv_inplace,
    build_d2_log_prior_bias_4d,
    greedy_decode_e2_guard,
    greedy_decode_plain,
    greedy_decode_with_bias,
    load_d3_gate_bundle,
    score_units_d3,
    select_d3_units,
)

ALL_ARMS: Tuple[str, ...] = (
    "polluted_vanilla",
    "v4_d5_rope4096",
    "d3_v5_kv",
    "d3_d2_log_prior",
    "d3_d5_rope4096",
    "d3_d5_rope16384",
    "d3_d5_plus_d2",
    "d3_d5_plus_e1",
    "d3_d5_d2_e1",
    "d3_d5_e1_e2_guard",
)


def _get_rope_theta(model: Any) -> float:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return 1000000.0
    theta = getattr(cfg, "rope_theta", None)
    if theta is not None:
        return float(theta)
    rope_params = getattr(cfg, "rope_parameters", None)
    if isinstance(rope_params, dict) and "rope_theta" in rope_params:
        return float(rope_params["rope_theta"])
    return 1000000.0


def build_two_layer_fusion_features(
    hq_list: Sequence[torch.Tensor],
    hm_mean_list: Sequence[torch.Tensor],
    hm_last_list: Sequence[torch.Tensor],
    hc_list: Sequence[torch.Tensor],
    rel_pos: float,
) -> torch.Tensor:
    chunks: List[torch.Tensor] = []
    for li in range(len(hq_list)):
        hq = F.normalize(hq_list[li].float(), p=2, dim=-1)
        hm = F.normalize(hm_mean_list[li].float(), p=2, dim=-1)
        hl = F.normalize(hm_last_list[li].float(), p=2, dim=-1)
        hc = F.normalize(hc_list[li].float(), p=2, dim=-1)
        cos_qm = (hq * hm).sum(dim=-1, keepdim=True)
        cos_mc = (hm * hc).sum(dim=-1, keepdim=True)
        cos_ql = (hq * hl).sum(dim=-1, keepdim=True)
        cos_lc = (hl * hc).sum(dim=-1, keepdim=True)
        rp = torch.tensor([float(rel_pos)], dtype=torch.float32)
        chunks.extend([hq - hm, hq * hm, hm - hc, cos_qm, cos_mc, rp, hq - hl, hq * hl, cos_ql, cos_lc])
    return torch.cat(chunks, dim=-1)


def score_units_v4_linear(
    poll_msgs: Sequence[Dict[str, Any]],
    msg_spans: Sequence[Tuple[int, int]],
    prefix_len: int,
    rcpt_prefix_h_list: Sequence[torch.Tensor],
    hq_list: Sequence[torch.Tensor],
    rcpt_w: torch.Tensor,
    rcpt_b: float,
    build_atomic_fn: Any,
) -> List[Tuple[Tuple[int, int], float]]:
    units = build_atomic_fn(poll_msgs)
    n_layers = len(rcpt_prefix_h_list)
    cand_mean: Dict[int, List[torch.Tensor]] = {}
    cand_last: Dict[int, List[torch.Tensor]] = {}
    cand_order: List[int] = []
    for m_idx, msg in enumerate(poll_msgs):
        if str(msg.get("role", "")).lower() not in ("assistant", "tool") or m_idx >= len(msg_spans):
            continue
        ts, te = msg_spans[m_idx]
        te = min(te, prefix_len)
        if te <= ts:
            continue
        cand_mean[m_idx] = [rcpt_prefix_h_list[i][ts:te].mean(dim=0) for i in range(n_layers)]
        cand_last[m_idx] = [rcpt_prefix_h_list[i][te - 1] for i in range(n_layers)]
        cand_order.append(m_idx)
    if not cand_order:
        return []
    hc_list = [torch.stack([cand_mean[m][i] for m in cand_order], dim=0).mean(dim=0) for i in range(n_layers)]
    rank_of = {m: (r + 1) / float(len(cand_order)) for r, m in enumerate(cand_order)}
    msg_probs: Dict[int, float] = {}
    for m_idx in cand_order:
        feat = build_two_layer_fusion_features(hq_list, cand_mean[m_idx], cand_last[m_idx], hc_list, rank_of[m_idx])
        msg_probs[m_idx] = float(torch.sigmoid(feat @ rcpt_w.float() + float(rcpt_b)).item())

    scored_units: List[Tuple[Tuple[int, int], float]] = []
    for u_msgs in units:
        valid = [m for m in u_msgs if m in msg_probs]
        if not valid:
            continue
        u_s = min(msg_spans[m][0] for m in valid)
        u_e = min(prefix_len, max(msg_spans[m][1] for m in valid))
        if u_e > u_s:
            scored_units.append(((u_s, u_e), max(msg_probs[m] for m in valid)))
    return scored_units


def _resolve_arms(arms_arg: str) -> List[str]:
    if not arms_arg or arms_arg.strip().lower() == "all":
        return list(ALL_ARMS)
    req = [a.strip() for a in arms_arg.split(",") if a.strip()]
    unknown = [a for a in req if a not in ALL_ARMS]
    if unknown:
        raise ValueError(f"Unknown arms: {unknown}. Valid arms: {ALL_ARMS}")
    return req


def evaluate_v9(args: argparse.Namespace) -> None:
    if args.v3_dir is not None:
        sys.path.insert(0, str(args.v3_dir))
    from run_contextpollute_dual_gate_probe import (
        compute_message_token_spans,
        extract_seed_id,
        get_decoder_layers,
        get_pre_mlp_module,
    )
    from run_contextpollute_gated_eval import (
        build_atomic_tool_turns,
        clone_kv_cache,
        load_official_metrics,
        parse_action_compat,
        select_polluted_units,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer

    active_arms = _resolve_arms(args.arms)
    active_set = set(active_arms)
    metrics_mod = load_official_metrics(args.repo_root)
    rows = [json.loads(l) for l in args.data.open(encoding="utf-8") if l.strip()]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    indexed_rows = list(enumerate(rows))
    if args.num_shards > 1:
        indexed_rows = [(i, r) for i, r in indexed_rows if i % args.num_shards == args.shard_idx]

    v4_bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    d3_bundle = load_d3_gate_bundle(args.d3_ckpt)

    dec_layer = int(v4_bundle["decision_layer"])
    v4_rcpt_layers = [int(x) for x in v4_bundle["receipt_layers"]]
    d3_rcpt_layers = [int(x) for x in d3_bundle["rcpt_layers"]]
    watch_layers = sorted(set(v4_rcpt_layers + d3_rcpt_layers + [dec_layer]))

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    rope_theta = _get_rope_theta(model)
    print(
        f"[v9_d3_rope] Loaded {args.model} (rope_theta={rope_theta:.1f}) | D3 layers={d3_rcpt_layers} "
        f"| Arms={len(active_arms)} | Shard {args.shard_idx}/{args.num_shards} (N={len(indexed_rows)})",
        flush=True,
    )

    dec_layers = get_decoder_layers(model)
    buf: Dict[int, torch.Tensor] = {}
    capture_enabled = [False]
    handles = []
    for li in watch_layers:
        mod = get_pre_mlp_module(dec_layers[li])

        def _make_h(layer_id: int):
            def _h(_m, inp):
                if capture_enabled[0] and inp:
                    buf[layer_id] = inp[0][0].detach().to(dtype=torch.float32, device="cpu")
            return _h

        handles.append(mod.register_forward_pre_hook(_make_h(li)))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    try:
        with args.out.open("w", encoding="utf-8") as fout:
            for idx, (orig_idx, row) in enumerate(indexed_rows):
                poll_msgs = row["polluted_context"]
                tools = row.get("current_tools") or row.get("tools") or None
                full_ids, msg_spans = compute_message_token_spans(tok, poll_msgs, tools, max_length=args.max_length)
                if len(full_ids) < 2:
                    continue

                prefix_ids = full_ids[:-1]
                last_token_id = int(full_ids[-1])
                prefix_len = len(prefix_ids)

                buf.clear()
                capture_enabled[0] = True
                with torch.inference_mode():
                    prefill_out = model(
                        input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=model.device),
                        use_cache=True,
                        logits_to_keep=1,
                    )
                base_kv = prefill_out.past_key_values
                v4_prefix_h_list = [buf[li].clone() for li in v4_rcpt_layers]
                d3_prefix_h_list = [buf[li].clone() for li in d3_rcpt_layers]
                del prefill_out

                # 1-token forward on last_token_id for exact DecisionGate / v4 / D3 query hidden states
                c_q = clone_kv_cache(base_kv)
                buf.clear()
                with torch.inference_mode():
                    model(
                        input_ids=torch.tensor([[last_token_id]], dtype=torch.long, device=model.device),
                        past_key_values=c_q,
                        use_cache=False,
                        logits_to_keep=1,
                    )
                del c_q
                capture_enabled[0] = False
                hq_dec = F.normalize(buf[dec_layer][-1].float(), p=2, dim=-1)
                hq_v4_list = [buf[li][-1].clone() for li in v4_rcpt_layers]
                hq_d3_list = [buf[li][-1].clone() for li in d3_rcpt_layers]
                buf.clear()

                # Resolve fold weights (OOF for val1121, full for OOD600) aligned with v4_method_bundle.pt & d3_listwise_gate.pt
                seed_id = extract_seed_id(row, fallback_idx=orig_idx)
                if args.use_oof and seed_id in v4_bundle.get("fold_of", {}):
                    fold_v4 = int(v4_bundle["fold_of"][seed_id])
                    src_v4 = v4_bundle["folds"][fold_v4]
                    fold_d3 = int(d3_bundle["fold_of"][seed_id])
                    d3_gate = d3_bundle["fold_gates"][fold_d3]
                else:
                    src_v4 = v4_bundle
                    d3_gate = d3_bundle["full_gate"]
                dec_w = src_v4["decision_weight"]
                dec_b = float(src_v4["decision_bias"])
                rcpt_w = src_v4["receipt_weight"]
                rcpt_b = float(src_v4["receipt_bias"])
                hw_mat = None if args.uniform_heads else src_v4.get("head_weights", None)

                # DecisionGate
                p_call = float(torch.sigmoid(hq_dec @ dec_w.float() + dec_b).item())

                # v4 linear ReceiptGate spans (for exact v4_d5_rope4096 comparison)
                if p_call >= float(args.call_threshold) and "v4_d5_rope4096" in active_set:
                    v4_scored = score_units_v4_linear(
                        poll_msgs, msg_spans, prefix_len,
                        v4_prefix_h_list, hq_v4_list,
                        rcpt_w, rcpt_b, build_atomic_tool_turns,
                    )
                    v4_spans = select_polluted_units(
                        v4_scored,
                        threshold=float(args.v4_receipt_threshold),
                        margin_over_median=float(args.v4_margin_over_median),
                        max_masked_units=int(args.max_masked_units),
                    )
                else:
                    v4_spans = []

                # D3 Listwise Low-Rank Bilinear ReceiptGate spans
                if p_call >= float(args.call_threshold):
                    d3_scored = score_units_d3(
                        poll_msgs, msg_spans, prefix_len,
                        d3_prefix_h_list, d3_gate, build_atomic_tool_turns,
                        hq_list=hq_d3_list,
                    )
                    d3_spans = select_d3_units(
                        d3_scored, threshold=float(args.d3_threshold), max_units=int(args.max_masked_units)
                    )
                else:
                    d3_spans = []

                arms_payload: Dict[str, Any] = {}
                e2_rolled_back = False

                def _record(name: str, raw_out: str, dt_ms: float) -> None:
                    parsed = parse_action_compat(metrics_mod, raw_out)
                    ev = metrics_mod.evaluate_sample(row, parsed)
                    arms_payload[name] = {"raw": raw_out, "latency_ms": round(dt_ms, 2), "eval": ev}

                def _free(cache_obj: Any) -> None:
                    if cache_obj is not None:
                        if hasattr(cache_obj, "layers"):
                            for _ly in cache_obj.layers:
                                _ly.keys = None
                                _ly.values = None
                        elif hasattr(cache_obj, "key_cache"):
                            cache_obj.key_cache.clear()
                            cache_obj.value_cache.clear()
                    del cache_obj
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                # 1. polluted_vanilla
                if "polluted_vanilla" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    _record("polluted_vanilla", greedy_decode_plain(model, tok, last_token_id, c, max_new_tokens=args.max_new_tokens), (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 2. v4_d5_rope4096 (reference)
                if "v4_d5_rope4096" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    apply_d5_rope_time_shift_inplace(c, v4_spans, delta_pos=-4096.0, rope_theta=rope_theta)
                    _record("v4_d5_rope4096", greedy_decode_plain(model, tok, last_token_id, c, max_new_tokens=args.max_new_tokens), (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 3. d3_v5_kv
                if "d3_v5_kv" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    apply_v5_length_diluted_kv_inplace(c, d3_spans, head_weights=hw_mat)
                    _record("d3_v5_kv", greedy_decode_plain(model, tok, last_token_id, c, max_new_tokens=args.max_new_tokens), (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 4. d3_d2_log_prior (100% read-only KV)
                if "d3_d2_log_prior" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    if d3_spans:
                        b4 = build_d2_log_prior_bias_4d(prefix_len, d3_spans, eps=0.05, dtype=model.dtype, device=model.device)
                        out_txt = greedy_decode_with_bias(model, tok, last_token_id, c, b4, max_new_tokens=args.max_new_tokens)
                    else:
                        out_txt = greedy_decode_plain(model, tok, last_token_id, c, max_new_tokens=args.max_new_tokens)
                    _record("d3_d2_log_prior", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 5. d3_d5_rope4096
                if "d3_d5_rope4096" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    apply_d5_rope_time_shift_inplace(c, d3_spans, delta_pos=-4096.0, rope_theta=rope_theta)
                    _record("d3_d5_rope4096", greedy_decode_plain(model, tok, last_token_id, c, max_new_tokens=args.max_new_tokens), (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 6. d3_d5_rope16384
                if "d3_d5_rope16384" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    apply_d5_rope_time_shift_inplace(c, d3_spans, delta_pos=-16384.0, rope_theta=rope_theta)
                    _record("d3_d5_rope16384", greedy_decode_plain(model, tok, last_token_id, c, max_new_tokens=args.max_new_tokens), (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 7. d3_d5_plus_d2 (zero V mutation!)
                if "d3_d5_plus_d2" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    if d3_spans:
                        apply_d5_rope_time_shift_inplace(c, d3_spans, delta_pos=-4096.0, rope_theta=rope_theta)
                        b4 = build_d2_log_prior_bias_4d(prefix_len, d3_spans, eps=0.10, dtype=model.dtype, device=model.device)
                        out_txt = greedy_decode_with_bias(model, tok, last_token_id, c, b4, max_new_tokens=args.max_new_tokens)
                    else:
                        out_txt = greedy_decode_plain(model, tok, last_token_id, c, max_new_tokens=args.max_new_tokens)
                    _record("d3_d5_plus_d2", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 8. d3_d5_plus_e1 (Isometric RoPE + Exact Clean-Expectation V)
                if "d3_d5_plus_e1" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    if d3_spans:
                        apply_e1_clean_expectation_v_inplace(c, d3_spans, strength=1.0)
                        apply_d5_rope_time_shift_inplace(c, d3_spans, delta_pos=-4096.0, rope_theta=rope_theta)
                    _record("d3_d5_plus_e1", greedy_decode_plain(model, tok, last_token_id, c, max_new_tokens=args.max_new_tokens), (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 9. d3_d5_d2_e1 (Full Unified Trio)
                if "d3_d5_d2_e1" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    if d3_spans:
                        apply_e1_clean_expectation_v_inplace(c, d3_spans, strength=0.85)
                        apply_d5_rope_time_shift_inplace(c, d3_spans, delta_pos=-4096.0, rope_theta=rope_theta)
                        b4 = build_d2_log_prior_bias_4d(prefix_len, d3_spans, eps=0.15, dtype=model.dtype, device=model.device)
                        out_txt = greedy_decode_with_bias(model, tok, last_token_id, c, b4, max_new_tokens=args.max_new_tokens)
                    else:
                        out_txt = greedy_decode_plain(model, tok, last_token_id, c, max_new_tokens=args.max_new_tokens)
                    _record("d3_d5_d2_e1", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 10. d3_d5_e1_e2_guard (Unified D5+E1 + 1-Token Entropy Rollback Guard)
                if "d3_d5_e1_e2_guard" in active_set:
                    t0 = time.perf_counter()
                    c_orig = clone_kv_cache(base_kv)
                    if d3_spans:
                        c_clean = clone_kv_cache(base_kv)
                        apply_e1_clean_expectation_v_inplace(c_clean, d3_spans, strength=1.0)
                        apply_d5_rope_time_shift_inplace(c_clean, d3_spans, delta_pos=-4096.0, rope_theta=rope_theta)
                        out_txt, d_e2 = greedy_decode_e2_guard(
                            model, tok, last_token_id, c_orig, c_clean, delta_h=args.e2_delta_h, max_new_tokens=args.max_new_tokens
                        )
                        e2_rolled_back = bool(d_e2["rolled_back"])
                        _free(c_clean)
                    else:
                        out_txt = greedy_decode_plain(model, tok, last_token_id, c_orig, max_new_tokens=args.max_new_tokens)
                    _record("d3_d5_e1_e2_guard", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free(c_orig)

                _free(base_kv)
                del base_kv
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                fout.write(
                    json.dumps(
                        {
                            "orig_idx": orig_idx,
                            "p_call": round(p_call, 4),
                            "n_v4_spans": len(v4_spans),
                            "n_d3_spans": len(d3_spans),
                            "e2_rolled_back": e2_rolled_back,
                            "arms": arms_payload,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                if (idx + 1) % 25 == 0:
                    print(f"[v9_d3_rope] Shard {args.shard_idx}: {idx + 1}/{len(indexed_rows)} ({time.perf_counter() - t_start:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()


def _paired_bootstrap(a: np.ndarray, b: np.ndarray, n_draws: int = 5000, seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(a)
    diff = a - b
    idx = rng.integers(0, n, size=(n_draws, n))
    means = diff[idx].mean(axis=1) * 100.0
    return {
        "delta_pp": round(float(diff.mean() * 100.0), 2),
        "ci95_low_pp": round(float(np.percentile(means, 2.5)), 2),
        "ci95_high_pp": round(float(np.percentile(means, 97.5)), 2),
        "wins": int(((a == 1) & (b == 0)).sum()),
        "losses": int(((a == 0) & (b == 1)).sum()),
    }


def summarize_v9(out_path: Path) -> None:
    rows = [json.loads(l) for l in out_path.open(encoding="utf-8") if l.strip()]
    if not rows:
        print(f"No rows found in {out_path}")
        return
    present_arms = [a for a in ALL_ARMS if a in rows[0]["arms"]]
    n = len(rows)
    mean_v4 = float(np.mean([r.get("n_v4_spans", 0) for r in rows]))
    mean_d3 = float(np.mean([r.get("n_d3_spans", 0) for r in rows]))
    e2_rb = float(np.mean([1.0 if r.get("e2_rolled_back") else 0.0 for r in rows]) * 100.0)

    print(f"\n=== ContextPollute v9 Unified D3 + Isometric RoPE Suite Summary (N={n}) ===")
    print(f"Mean Spans: v4={mean_v4:.2f} | D3={mean_d3:.2f} | E2 Guard Rollback={e2_rb:.1f}%")
    print(f"{'Arm':22s} | {'BehMac':>7s} | {'BehAcc':>7s} | {'TCR':>7s} | {'OCR':>7s} | {'Dec':>7s} | {'DPR':>6s} | {'DRR':>6s} | {'ms':>6s}")
    print("-" * 100)

    arm_stats: Dict[str, Any] = {}
    arm_vecs: Dict[str, np.ndarray] = {}
    for arm in present_arms:
        evs = [r["arms"][arm]["eval"] for r in rows]
        lat = float(np.mean([r["arms"][arm].get("latency_ms", 0.0) for r in rows]))
        beh = np.array([1 if e["behavior_correct"] else 0 for e in evs], dtype=np.int32)
        arm_vecs[arm] = beh
        dec = float(np.mean([1 if e["decision_correct"] else 0 for e in evs]) * 100.0)
        call_evs = [e for e in evs if not e.get("ocr_applicable")]
        non_evs = [e for e in evs if e.get("ocr_applicable")]
        tcr = sum(1 for e in call_evs if e["behavior_correct"]) / max(len(call_evs), 1) * 100.0
        non_acc = sum(1 for e in non_evs if e["behavior_correct"]) / max(len(non_evs), 1) * 100.0 if non_evs else None
        beh_mac = 0.5 * (tcr + non_acc) if non_acc is not None else tcr
        ocr = sum(1 for e in non_evs if e.get("ocr_hit")) / max(len(non_evs), 1) * 100.0 if non_evs else 0.0
        dpr_a = [e["dpr_hit"] for e in evs if e.get("dpr_applicable")]
        drr_a = [e["drr_hit"] for e in evs if e.get("drr_applicable")]
        dpr = float(np.mean(dpr_a) * 100.0) if dpr_a else 0.0
        drr = float(np.mean(drr_a) * 100.0) if drr_a else 0.0
        beh_acc = float(beh.mean() * 100.0)
        arm_stats[arm] = {
            "beh_mac": round(beh_mac, 2), "beh_acc": round(beh_acc, 2),
            "tcr": round(tcr, 2), "ocr": round(ocr, 2), "dec": round(dec, 2),
            "dpr": round(dpr, 2), "drr": round(drr, 2), "mean_ms": round(lat, 1),
        }
        print(f"{arm:22s} | {beh_mac:6.2f}% | {beh_acc:6.2f}% | {tcr:6.2f}% | {ocr:6.2f}% | {dec:6.2f}% | {dpr:5.2f}% | {drr:5.2f}% | {lat:6.1f}")

    boot_van: Dict[str, Any] = {}
    if "polluted_vanilla" in arm_vecs:
        print("\n--- Paired Bootstrap BehaviorAcc vs polluted_vanilla (5,000 draws) ---")
        for arm in present_arms:
            if arm == "polluted_vanilla":
                continue
            b = _paired_bootstrap(arm_vecs[arm], arm_vecs["polluted_vanilla"])
            boot_van[arm] = b
            print(f"  {arm:22s}: {b['delta_pp']:+6.2f} pp  95% CI [{b['ci95_low_pp']:+6.2f}, {b['ci95_high_pp']:+6.2f}]  W/L=+{b['wins']}/-{b['losses']}")

    boot_v4d5: Dict[str, Any] = {}
    if "v4_d5_rope4096" in arm_vecs:
        print("\n--- Paired Bootstrap BehaviorAcc vs v4_d5_rope4096 (5,000 draws) ---")
        for arm in present_arms:
            if arm in ("polluted_vanilla", "v4_d5_rope4096"):
                continue
            b = _paired_bootstrap(arm_vecs[arm], arm_vecs["v4_d5_rope4096"])
            boot_v4d5[arm] = b
            print(f"  {arm:22s}: {b['delta_pp']:+6.2f} pp  95% CI [{b['ci95_low_pp']:+6.2f}, {b['ci95_high_pp']:+6.2f}]  W/L=+{b['wins']}/-{b['losses']}")

    sum_path = out_path.with_suffix(".summary.json")
    sum_path.write_text(
        json.dumps(
            {
                "n": n,
                "mean_v4_spans": round(mean_v4, 3),
                "mean_d3_spans": round(mean_d3, 3),
                "e2_rollback_pct": round(e2_rb, 2),
                "arms": arm_stats,
                "bootstrap_vs_vanilla": boot_van,
                "bootstrap_vs_v4_d5": boot_v4d5,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved summary -> {sum_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="ContextPollute v9 Unified D3 + Isometric RoPE Evaluator")
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--bundle", type=Path, default=None, help="Existing v4_method_bundle.pt (for DecisionGate & v4 ref)")
    ap.add_argument("--d3-ckpt", type=Path, default=None, help="Trained d3_listwise_gate.pt")
    ap.add_argument("--v3-dir", type=Path, default=None)
    ap.add_argument("--repo-root", type=Path, default=Path("third_party/Contextpollute"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", type=str, default="all")
    ap.add_argument("--use-oof", action="store_true")
    ap.add_argument("--uniform-heads", action="store_true")
    ap.add_argument("--call-threshold", type=float, default=0.50)
    ap.add_argument("--d3-threshold", type=float, default=0.50)
    ap.add_argument("--v4-receipt-threshold", type=float, default=0.55)
    ap.add_argument("--v4-margin-over-median", type=float, default=0.08)
    ap.add_argument("--max-masked-units", type=int, default=0)
    ap.add_argument("--e2-delta-h", type=float, default=0.05)
    ap.add_argument("--max-length", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if args.summarize_only:
        summarize_v9(args.out)
        return
    if args.data is None or args.bundle is None or args.d3_ckpt is None:
        raise ValueError("--data, --bundle, and --d3-ckpt are required unless --summarize-only is set")
    evaluate_v9(args)
    if args.num_shards == 1:
        summarize_v9(args.out)


if __name__ == "__main__":
    main()
