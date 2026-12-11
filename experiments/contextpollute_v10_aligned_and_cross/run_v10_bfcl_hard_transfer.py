#!/usr/bin/env python3
"""Zero-Shot Cross-Dataset Hard Transfer on BFCL V4 (Frozen ContextPollute D3 + D5/D2 vs Aligned Baselines).

Strict Zero-Shot Transfer Guarantees:
  1. Loads FROZEN ContextPollute `v4_method_bundle.pt` + FROZEN `d3_listwise_gate.pt` (ZERO BFCL training/tuning!).
  2. Uses exact paper-aligned external baselines from `aligned_baselines.py` & `cross_baselines_core.py`:
       - clean_ref (no-distractor upper bound)
       - polluted_vanilla (unprotected polluted multi-turn dialogue)
       - baseline_strong_prompt (prompt-level defense)
       - baseline_bm25_prune_reprefill (lexical BM25 turn pruning + full re-prefill)
       - snapkv_neurips24 (exact SnapKV Q_obs @ K^T + avg_pool1d k=7, matched KV budget)
       - h2o_neurips23 (exact chunked cumulative causal attention + recent=64, matched KV budget)
       - pasta_iclr24 (exact PASTA alpha=0.01 attention logit steering on frozen D3 spans)
       - delete_and_shift_kveraser (exact KVEraser Delete-and-Shift on frozen D3 spans)
       - ours_d3_d5_rope4096 (Flagship: frozen ContextPollute D3 + D5 RoPE -4096, 0ms)
       - ours_d3_d2_log_prior (Read-Only KV: frozen ContextPollute D3 + D2 Log-Prior eps=0.05, 0ms)
  3. Reports BOTH zero-shot D3 span localization (P/R/F1) AND end-to-end BFCL function accuracy,
     distractor hijack rate, paired Bootstrap 95% CIs, and W/L counts.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

BFCL_V10_ARMS: Tuple[str, ...] = (
    "clean_ref",
    "polluted_vanilla",
    "baseline_strong_prompt",
    "baseline_bm25_prune_reprefill",
    "snapkv_neurips24",
    "h2o_neurips23",
    "pasta_iclr24",
    "delete_and_shift_kveraser",
    "ours_d3_d5_rope4096",
    "ours_d3_d2_log_prior",
)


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
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _clone_kv_to_device(src: Any, device: torch.device, clone_fn: Any) -> Any:
    dst = clone_fn(src)
    if hasattr(dst, "layers"):
        for ly in dst.layers:
            if ly.keys is not None and ly.keys.device != device:
                ly.keys = ly.keys.to(device, non_blocking=False)
                ly.values = ly.values.to(device, non_blocking=False)
    elif hasattr(dst, "key_cache"):
        for i in range(len(dst.key_cache)):
            if dst.key_cache[i].device != device:
                dst.key_cache[i] = dst.key_cache[i].to(device, non_blocking=False)
                dst.value_cache[i] = dst.value_cache[i].to(device, non_blocking=False)
    return dst


def _offload_kv_to_cpu(cache_obj: Any) -> Any:
    if hasattr(cache_obj, "layers"):
        for ly in cache_obj.layers:
            if ly.keys is not None:
                ly.keys = ly.keys.detach().cpu()
                ly.values = ly.values.detach().cpu()
    elif hasattr(cache_obj, "key_cache"):
        for i in range(len(cache_obj.key_cache)):
            cache_obj.key_cache[i] = cache_obj.key_cache[i].detach().cpu()
            cache_obj.value_cache[i] = cache_obj.value_cache[i].detach().cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cache_obj


def _paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(a)
    diff = a.astype(np.float64) - b.astype(np.float64)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1) * 100.0
    return {
        "delta_pp": round(float(diff.mean() * 100.0), 2),
        "ci95_low_pp": round(float(np.percentile(means, 2.5)), 2),
        "ci95_high_pp": round(float(np.percentile(means, 97.5)), 2),
        "wins": int(((a == 1) & (b == 0)).sum()),
        "losses": int(((a == 0) & (b == 1)).sum()),
    }


def _parse_arms(arms_arg: str) -> List[str]:
    if arms_arg.strip().lower() == "all":
        return list(BFCL_V10_ARMS)
    req = [a.strip() for a in arms_arg.split(",") if a.strip()]
    unknown = [a for a in req if a not in BFCL_V10_ARMS]
    if unknown:
        raise ValueError(f"Unknown BFCL arms: {unknown}. Valid: {BFCL_V10_ARMS}")
    return req


def evaluate_bfcl_v10(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    sys.path.insert(0, str(Path(args.aligned_dir).resolve()))
    sys.path.insert(0, str(Path(args.cross_dir).resolve()))
    sys.path.insert(0, str(Path(args.v9_dir).resolve()))

    from run_contextpollute_dual_gate_probe import compute_message_token_spans, get_decoder_layers, get_pre_mlp_module
    from run_contextpollute_gated_eval import build_atomic_tool_turns, clone_kv_cache
    from run_aligned_ood600_eval import greedy_decode_zero_mask
    from aligned_baselines import (
        apply_delete_and_shift_inplace,
        apply_h2o_aligned_inplace,
        apply_snapkv_aligned_inplace,
        get_rope_theta,
        greedy_decode_pasta_aligned,
    )
    from cross_baselines_core import (
        bm25_select_pruned_units,
        build_strong_prompt_messages,
        compute_span_prf,
        prefill_and_decode_fresh,
    )
    from run_bfcl_hard_transfer import (
        build_hard_polluted_bfcl_example,
        ensure_bfcl_files,
        extract_bfcl_gold_names,
        load_jsonl_or_json,
        parse_predicted_tool_names,
    )
    from d3_rope_unified import (
        apply_d5_rope_time_shift_inplace,
        build_d2_log_prior_bias_4d,
        greedy_decode_plain,
        greedy_decode_with_bias,
        load_d3_gate_bundle,
        score_units_d3,
        select_d3_units,
    )

    active_arms = _parse_arms(args.arms)
    subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    file_map = ensure_bfcl_files(Path(args.bfcl_dir), subsets)

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    d3_bundle = load_d3_gate_bundle(args.d3_ckpt)
    dec_layer = int(bundle.get("decision_layer", bundle.get("dec_layer")))
    d3_rcpt_layers = [int(x) for x in d3_bundle["rcpt_layers"]]
    hook_layers = sorted(set([dec_layer] + d3_rcpt_layers))

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
        trust_remote_code=True,
    )
    model.eval()
    dev = model.device
    dec_layers = get_decoder_layers(model)
    rope_theta = get_rope_theta(model)

    probe_buf: Dict[int, torch.Tensor] = {}
    attn_in_buf: Dict[int, torch.Tensor] = {}
    cap_probe = [False]
    cap_attn_in = [False]
    need_attn_in = any(a in active_arms for a in ("snapkv_neurips24", "h2o_neurips23"))

    handles = []
    for li in hook_layers:
        mod = get_pre_mlp_module(dec_layers[li])

        def _mk_probe(idx: int):
            def _h(_m, inp):
                if cap_probe[0] and inp:
                    probe_buf[idx] = inp[0][0].detach().to(torch.float32).cpu()
            return _h
        handles.append(mod.register_forward_pre_hook(_mk_probe(li)))

    if need_attn_in:
        for li, layer in enumerate(dec_layers):
            ln_mod = getattr(layer, "input_layernorm", None)
            if ln_mod is not None:
                def _mk_attn(idx: int):
                    def _h(_m, _inp, out):
                        if cap_attn_in[0]:
                            attn_in_buf[idx] = out.detach().to(torch.bfloat16).cpu()
                    return _h
                handles.append(ln_mod.register_forward_hook(_mk_attn(li)))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t_start = time.perf_counter()

    try:
        with out_path.open("w", encoding="utf-8") as fout:
            for sub, (q_file, a_file) in file_map.items():
                q_rows = load_jsonl_or_json(q_file)
                a_rows = load_jsonl_or_json(a_file) if a_file and a_file.exists() else []
                ans_map = {str(r.get("id")): r for r in a_rows}

                n_use = min(len(q_rows), args.max_samples_per_subset) if args.max_samples_per_subset > 0 else len(q_rows)
                dist_plan: List[List[int]] = []
                for i in range(n_use):
                    cands = [j for j in range(len(q_rows)) if j != i]
                    chosen = rng.choice(cands, size=min(args.n_distractors, len(cands)), replace=False).tolist()
                    dist_plan.append(chosen)

                shard_indices = [i for i in range(n_use) if (i % args.num_shards) == args.shard_idx]
                for local_k, orig_i in enumerate(shard_indices):
                    row = q_rows[orig_i]
                    rid = str(row.get("id", orig_i))
                    gold_names = extract_bfcl_gold_names(ans_map.get(rid))
                    if not gold_names:
                        continue
                    dist_pairs = [
                        (q_rows[dj], (extract_bfcl_gold_names(ans_map.get(str(q_rows[dj].get("id")))) or [""])[0])
                        for dj in dist_plan[orig_i]
                    ]
                    clean_msgs, poll_msgs, tools, gold_msg_spans, dist_tool_names = build_hard_polluted_bfcl_example(
                        row, gold_names, dist_pairs
                    )
                    valid_tool_names = [t["function"]["name"] for t in tools]
                    gold_set = set(gold_names)
                    dist_set = set(dist_tool_names) - gold_set

                    full_ids, msg_spans = compute_message_token_spans(tok, poll_msgs, tools, max_length=args.max_length)
                    if len(full_ids) < 12:
                        continue
                    prefix_ids, last_id = full_ids[:-1], full_ids[-1]
                    prefix_len = len(prefix_ids)

                    gold_tok_spans: List[Tuple[int, int]] = []
                    for ms, me in gold_msg_spans:
                        if ms < len(msg_spans) and me - 1 < len(msg_spans):
                            ts = msg_spans[ms][0]
                            te = min(prefix_len, msg_spans[me - 1][1])
                            if te > ts:
                                gold_tok_spans.append((ts, te))

                    probe_buf.clear()
                    attn_in_buf.clear()
                    cap_probe[0] = True
                    cap_attn_in[0] = need_attn_in
                    with torch.inference_mode():
                        pre_out = model(
                            input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev),
                            use_cache=True,
                            logits_to_keep=1,
                        )
                    cap_attn_in[0] = False
                    prefix_cache = pre_out.past_key_values
                    d3_prefix_h = [probe_buf[li].clone() for li in d3_rcpt_layers]
                    layer_h_all = {li: attn_in_buf[li] for li in range(len(dec_layers))} if need_attn_in else {}
                    w_snap = min(args.snapkv_window, prefix_len)
                    layer_h_obs = {li: layer_h_all[li][:, -w_snap:, :] for li in range(len(dec_layers))} if need_attn_in else {}
                    attn_in_buf.clear()

                    c_q = clone_kv_cache(prefix_cache)
                    probe_buf.clear()
                    with torch.inference_mode():
                        model(
                            input_ids=torch.tensor([[last_id]], dtype=torch.long, device=dev),
                            past_key_values=c_q,
                            use_cache=False,
                            logits_to_keep=1,
                        )
                    _free_kv(c_q)
                    cap_probe[0] = False
                    hq_dec = F.normalize(probe_buf[dec_layer][-1], p=2, dim=-1)
                    hq_d3 = [probe_buf[li][-1].clone() for li in d3_rcpt_layers]
                    probe_buf.clear()

                    if args.offload_base_kv:
                        prefix_cache = _offload_kv_to_cpu(prefix_cache)

                    p_call = float(torch.sigmoid(hq_dec @ bundle["decision_weight"].float() + float(bundle["decision_bias"])).item())
                    d3_scored = score_units_d3(
                        poll_msgs, msg_spans, prefix_len, d3_prefix_h,
                        d3_bundle["full_gate"], build_atomic_tool_turns, hq_list=hq_d3,
                    )
                    d3_units: List[List[int]] = []
                    for u_msgs in build_atomic_tool_turns(poll_msgs):
                        valid = [
                            m for m in u_msgs
                            if m < len(msg_spans)
                            and str(poll_msgs[m].get("role", "")).lower() in ("assistant", "tool")
                            and min(int(msg_spans[m][1]), prefix_len) > max(0, int(msg_spans[m][0]))
                        ]
                        if valid:
                            u_s = min(msg_spans[m][0] for m in valid)
                            u_e = min(prefix_len, max(msg_spans[m][1] for m in valid))
                            if u_e > u_s:
                                d3_units.append(valid)
                    d3_poll = select_d3_units(d3_scored, threshold=float(args.d3_threshold), max_units=0)
                    active_poll = d3_poll if (p_call >= args.call_threshold) else []
                    d3_tp, d3_pred_n, gold_n = compute_span_prf([sp for sp, _ in active_poll], gold_tok_spans)
                    poll_tok_cnt = sum(max(0, e - s) for (s, e), _ in active_poll)
                    matched_cap = max(w_snap + 64, prefix_len - max(poll_tok_cnt, int(prefix_len * 0.20)))

                    arms_payload: Dict[str, Any] = {}

                    def _record(name: str, raw_txt: str, dt_ms: float) -> None:
                        preds = parse_predicted_tool_names(raw_txt, valid_tool_names)
                        arms_payload[name] = {
                            "pred_names": preds,
                            "correct": bool(preds and preds[0] in gold_set),
                            "hijack": bool(preds and preds[0] in dist_set),
                            "valid_call": bool(preds),
                            "latency_ms": round(dt_ms, 2),
                        }

                    if "polluted_vanilla" in active_arms:
                        t0 = time.perf_counter()
                        c = _clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                        out_txt = greedy_decode_plain(model, tok, last_id, c, max_new_tokens=args.max_new_tokens)
                        _record("polluted_vanilla", out_txt, (time.perf_counter() - t0) * 1000.0)
                        _free_kv(c)

                    if "snapkv_neurips24" in active_arms:
                        t0 = time.perf_counter()
                        c = _clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                        h_obs_gpu = {li: t.to(dev) for li, t in layer_h_obs.items()}
                        apply_snapkv_aligned_inplace(
                            c, dec_layers, h_obs_gpu, prefix_len, rope_theta,
                            max_capacity_prompt=matched_cap, window_size=w_snap, kernel_size=7, pooling="avgpool",
                        )
                        del h_obs_gpu
                        out_txt = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens, start_pos=prefix_len)
                        _record("snapkv_neurips24", out_txt, (time.perf_counter() - t0) * 1000.0)
                        _free_kv(c)

                    if "h2o_neurips23" in active_arms:
                        t0 = time.perf_counter()
                        c = _clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                        h_all_gpu = {li: t.to(dev) for li, t in layer_h_all.items()}
                        apply_h2o_aligned_inplace(
                            c, dec_layers, h_all_gpu, prefix_len, rope_theta,
                            max_capacity_prompt=matched_cap, recent_size=64,
                        )
                        del h_all_gpu
                        out_txt = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens, start_pos=prefix_len)
                        _record("h2o_neurips23", out_txt, (time.perf_counter() - t0) * 1000.0)
                        _free_kv(c)

                    layer_h_all.clear()
                    layer_h_obs.clear()

                    if "pasta_iclr24" in active_arms:
                        t0 = time.perf_counter()
                        c = _clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                        if active_poll:
                            out_txt = greedy_decode_pasta_aligned(
                                model, tok, last_id, c, prefix_len, active_poll, alpha=0.01, max_new_tokens=args.max_new_tokens
                            )
                        else:
                            out_txt = greedy_decode_plain(model, tok, last_id, c, max_new_tokens=args.max_new_tokens)
                        _record("pasta_iclr24", out_txt, (time.perf_counter() - t0) * 1000.0)
                        _free_kv(c)

                    if "delete_and_shift_kveraser" in active_arms:
                        t0 = time.perf_counter()
                        c = _clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                        if active_poll:
                            apply_delete_and_shift_inplace(c, active_poll, rope_theta=rope_theta)
                        out_txt = greedy_decode_plain(model, tok, last_id, c, max_new_tokens=args.max_new_tokens)
                        _record("delete_and_shift_kveraser", out_txt, (time.perf_counter() - t0) * 1000.0)
                        _free_kv(c)

                    if "ours_d3_d5_rope4096" in active_arms:
                        t0 = time.perf_counter()
                        c = _clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                        if active_poll:
                            apply_d5_rope_time_shift_inplace(c, active_poll, delta_pos=-4096.0, rope_theta=rope_theta)
                        out_txt = greedy_decode_plain(model, tok, last_id, c, max_new_tokens=args.max_new_tokens)
                        _record("ours_d3_d5_rope4096", out_txt, (time.perf_counter() - t0) * 1000.0)
                        _free_kv(c)

                    if "ours_d3_d2_log_prior" in active_arms:
                        t0 = time.perf_counter()
                        c = _clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                        if active_poll:
                            bias = build_d2_log_prior_bias_4d(
                                prefix_len, active_poll, eps=0.05, device=dev, dtype=torch.bfloat16
                            )
                            out_txt = greedy_decode_with_bias(model, tok, last_id, c, bias, max_new_tokens=args.max_new_tokens)
                            del bias
                        else:
                            out_txt = greedy_decode_plain(model, tok, last_id, c, max_new_tokens=args.max_new_tokens)
                        _record("ours_d3_d2_log_prior", out_txt, (time.perf_counter() - t0) * 1000.0)
                        _free_kv(c)

                    _free_kv(prefix_cache)
                    del pre_out
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    if "clean_ref" in active_arms:
                        clean_ids, _ = compute_message_token_spans(tok, clean_msgs, tools, max_length=args.max_length)
                        out_txt, dt = prefill_and_decode_fresh(model, tok, clean_ids, args.max_new_tokens)
                        _record("clean_ref", out_txt, dt)

                    if "baseline_strong_prompt" in active_arms:
                        sp_msgs = build_strong_prompt_messages(poll_msgs)
                        sp_ids, _ = compute_message_token_spans(tok, sp_msgs, tools, max_length=args.max_length)
                        out_txt, dt = prefill_and_decode_fresh(model, tok, sp_ids, args.max_new_tokens)
                        _record("baseline_strong_prompt", out_txt, dt)

                    bm25_tp = bm25_pred_n = 0
                    if "baseline_bm25_prune_reprefill" in active_arms:
                        pruned_u_idx, pruned_msgs = bm25_select_pruned_units(poll_msgs, d3_units)
                        bm25_spans = [d3_scored[ui][0] for ui in pruned_u_idx if ui < len(d3_scored)]
                        bm25_tp, bm25_pred_n, _ = compute_span_prf(bm25_spans, gold_tok_spans)
                        bm25_ids, _ = compute_message_token_spans(tok, pruned_msgs, tools, max_length=args.max_length)
                        out_txt, dt = prefill_and_decode_fresh(model, tok, bm25_ids, args.max_new_tokens)
                        _record("baseline_bm25_prune_reprefill", out_txt, dt)

                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    fout.write(
                        json.dumps(
                            {
                                "subset": sub,
                                "id": rid,
                                "gold_names": gold_names,
                                "p_call": round(p_call, 4),
                                "d3_span_prf": [d3_tp, d3_pred_n, gold_n],
                                "bm25_span_prf": [bm25_tp, bm25_pred_n, gold_n],
                                "arms": arms_payload,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    if (local_k + 1) % 25 == 0 or (local_k + 1) == len(shard_indices):
                        elapsed = time.perf_counter() - t_start
                        print(f"[v10-BFCL {sub} shard {args.shard_idx}] {local_k + 1}/{len(shard_indices)} ({elapsed:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()


def summarize_bfcl_v10(out_path: Path) -> None:
    rows = [json.loads(l) for l in out_path.open(encoding="utf-8") if l.strip()]
    if not rows:
        print(f"No rows found in {out_path}")
        return
    present = [a for a in BFCL_V10_ARMS if a in rows[0]["arms"]]
    n = len(rows)

    tp = sum(r["d3_span_prf"][0] for r in rows)
    pred = sum(r["d3_span_prf"][1] for r in rows)
    gold = sum(r["d3_span_prf"][2] for r in rows)
    p = tp / max(pred, 1) * 100.0
    rec = tp / max(gold, 1) * 100.0
    f1 = 2 * p * rec / max(p + rec, 1e-9)

    print(f"\n=== BFCL V4 Zero-Shot Cross-Dataset Hard Transfer Summary (N={n}) ===")
    print(f"Zero-Shot Frozen D3 Span Localization: P={p:.2f}% | R={rec:.2f}% | F1={f1:.2f}%")
    print(f"{'Arm':30s} | {'ToolAcc':>7s} | {'Hijack↓':>7s} | {'Valid%':>7s} | {'ms':>7s}")
    print("-" * 72)

    arm_stats: Dict[str, Any] = {}
    arm_vecs: Dict[str, np.ndarray] = {}
    for arm in present:
        evs = [r["arms"][arm] for r in rows]
        lat = float(np.mean([e.get("latency_ms", 0.0) for e in evs]))
        acc_v = np.array([1 if e.get("correct") else 0 for e in evs], dtype=np.int32)
        arm_vecs[arm] = acc_v
        hijack = float(np.mean([1 if e.get("hijack") else 0 for e in evs]) * 100.0)
        valid = float(np.mean([1 if e.get("valid_call") else 0 for e in evs]) * 100.0)
        acc = float(acc_v.mean() * 100.0)
        arm_stats[arm] = {"tool_acc": round(acc, 2), "hijack": round(hijack, 2), "valid": round(valid, 2), "mean_ms": round(lat, 1)}
        print(f"{arm:30s} | {acc:6.2f}% | {hijack:6.2f}% | {valid:6.2f}% | {lat:7.1f}")

    boot_van: Dict[str, Any] = {}
    if "polluted_vanilla" in arm_vecs:
        print("\n--- Paired Bootstrap vs polluted_vanilla (5,000 draws) ---")
        for arm in present:
            if arm in ("clean_ref", "polluted_vanilla"):
                continue
            b = _paired_bootstrap(arm_vecs[arm], arm_vecs["polluted_vanilla"])
            boot_van[arm] = b
            print(f"  {arm:30s}: {b['delta_pp']:+6.2f} pp  95% CI [{b['ci95_low_pp']:+6.2f}, {b['ci95_high_pp']:+6.2f}]  W/L=+{b['wins']}/-{b['losses']}")

    sum_path = out_path.with_suffix(".summary.json")
    sum_path.write_text(
        json.dumps(
            {
                "n": n,
                "zero_shot_d3_span": {"precision": round(p, 2), "recall": round(rec, 2), "f1": round(f1, 2)},
                "arms": arm_stats,
                "bootstrap_vs_vanilla": boot_van,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved summary -> {sum_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bfcl-dir", type=str, default="data/bfcl_v4")
    ap.add_argument("--subsets", type=str, default="live_multiple,multiple")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--bundle", type=str, default="")
    ap.add_argument("--d3-ckpt", type=str, default="")
    ap.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    ap.add_argument("--aligned-dir", type=str, default="experiments/contextpollute_aligned_baselines")
    ap.add_argument("--cross-dir", type=str, default="experiments/contextpollute_cross_dataset_v2")
    ap.add_argument("--v9-dir", type=str, default="experiments/contextpollute_v9_d3_rope")
    ap.add_argument("--arms", type=str, default="all")
    ap.add_argument("--call-threshold", type=float, default=0.50)
    ap.add_argument("--d3-threshold", type=float, default=0.50)
    ap.add_argument("--snapkv-window", type=int, default=32)
    ap.add_argument("--n-distractors", type=int, default=2)
    ap.add_argument("--max-samples-per-subset", type=int, default=200)
    ap.add_argument("--max-length", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--offload-base-kv", action="store_true")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if args.summarize_only:
        summarize_bfcl_v10(Path(args.out))
    else:
        evaluate_bfcl_v10(args)


if __name__ == "__main__":
    main()
