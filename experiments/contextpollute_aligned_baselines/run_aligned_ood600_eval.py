#!/usr/bin/env python3
"""Paper-Aligned External Baselines Head-to-Head Evaluator on ContextPollute OOD600.

Evaluates 9 arms on the exact same prefilled KV cache with zero approximations:
  1. polluted_vanilla          : Untouched polluted baseline
  2. snapkv_neurips24          : Official SnapKV (real Q_obs @ K^T, W=32, avg_pool1d k=7, per-head gather)
  3. h2o_neurips23             : Official H2O (chunked exact causal cumulative attn, recent=64 + heavy-hitters)
  4. delete_and_shift_kveraser : Official KVEraser baseline (physical delete + exact RoPE left-rotation)
  5. pasta_iclr24              : Official PASTA (`alpha=0.01` attention logit steering, zero KV mutation)
  6. instr_forgetting_kveraser : Official KVEraser App. E instruction-only forgetting
  7. local_suffix_repair_erase : Official KVEraser Sec. 5.5 local suffix repair right after erased span
  8. ours_v6_decoupled_antiq   : Ours (0ms zero-recompute)
  9. ours_reliability_plus_tail: Ours (~35-tok query-anchored masked tail refresh)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from aligned_baselines import (
    apply_delete_and_shift_inplace,
    apply_h2o_aligned_inplace,
    apply_snapkv_aligned_inplace,
    build_instruction_forgetting_messages,
    get_k_tensor,
    get_rope_theta,
    get_v_tensor,
    greedy_decode_pasta_aligned,
    iter_kv_layers,
    run_local_suffix_repair_erase,
    set_seen_tokens,
)

ALIGNED_ARMS: Tuple[str, ...] = (
    "polluted_vanilla",
    "snapkv_neurips24",
    "h2o_neurips23",
    "delete_and_shift_kveraser",
    "pasta_iclr24",
    "instr_forgetting_kveraser",
    "local_suffix_repair_erase",
    "ours_v6_decoupled_antiq",
    "ours_reliability_plus_tail",
)


def _hw_view(head_weights: Optional[torch.Tensor], li: int, vt: torch.Tensor) -> torch.Tensor:
    if head_weights is None:
        return torch.ones((1, vt.shape[1], 1, 1), device=vt.device, dtype=torch.float32)
    return head_weights[li].to(device=vt.device, dtype=torch.float32).view(1, -1, 1, 1)


def apply_v6_decoupled_antiquery_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    head_weights: Optional[torch.Tensor] = None,
    *,
    gamma_k: float = 0.60,
    gamma_v: float = 0.90,
    repel_alpha: float = 0.45,
    ref_len: float = 16.0,
    max_ref_len: float = 256.0,
    start_layer_frac: float = 0.15,
) -> None:
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    denom = math.log1p(max_ref_len / ref_len)
    for li in range(start_layer, n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = vt.shape[2]
        hw = _hw_view(head_weights, li, vt)
        q_dir = F.normalize(kt[:, :, -1:, :].float(), p=2, dim=-1) if seq_len > 0 else None
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                len_factor = max(0.20, min(1.0, math.log1p(float(e - s) / ref_len) / denom))
                k_scales = (1.0 - gamma_k * float(prob) * len_factor * hw).clamp(min=0.25)
                v_scales = (1.0 - gamma_v * float(prob) * hw).clamp(min=0.05)
                k_seg = kt[:, :, s:e, :].float()
                if q_dir is not None:
                    pos_proj = (k_seg * q_dir).sum(dim=-1, keepdim=True).clamp_min(0.0)
                    k_seg = k_seg - (repel_alpha * float(prob) * hw) * pos_proj * q_dir
                kt[:, :, s:e, :].copy_((k_seg * k_scales).to(kt.dtype))
                vt[:, :, s:e, :].mul_(v_scales.to(vt.dtype))


def apply_reliability_kv_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    p_call: float = 1.0,
    eps: float = 0.05,
    start_layer_frac: float = 0.15,
) -> None:
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    for li in range(start_layer, n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = vt.shape[2]
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                rho = max(float(eps), 1.0 - float(p_call) * float(prob))
                eta = math.log(max(1, e - s)) / math.log(max(2, seq_len))
                eta = max(0.0, min(1.0, eta))
                vt[:, :, s:e, :].mul_(rho)
                kt[:, :, s:e, :].mul_(rho ** eta)


def run_query_anchored_tail_refresh(
    model: Any,
    cache: Any,
    prefix_ids: Sequence[int],
    msg_spans: Sequence[Tuple[int, int]],
    active_poll: Sequence[Tuple[Tuple[int, int], float]],
    max_tail_tokens: int = 128,
) -> Tuple[Any, int, float]:
    prefix_len = len(prefix_ids)
    max_poll_end = max(int(sp[1]) for sp, _ in active_poll)
    last_turn_start = msg_spans[-1][0] if msg_spans else max(prefix_len - 64, 0)
    tail_start = max(max_poll_end, last_turn_start, prefix_len - max_tail_tokens)
    if not (0 < tail_start < prefix_len):
        return cache, 0, 0.0

    tail_ids = prefix_ids[tail_start:prefix_len]
    tail_len = len(tail_ids)
    if hasattr(cache, "crop"):
        cache.crop(tail_start)
    else:
        n_layers, mode = iter_kv_layers(cache)
        for li in range(n_layers):
            if mode == "layers":
                cache.layers[li].keys = cache.layers[li].keys[:, :, :tail_start, :].contiguous()
                cache.layers[li].values = cache.layers[li].values[:, :, :tail_start, :].contiguous()
            elif mode == "dynamic":
                cache.key_cache[li] = cache.key_cache[li][:, :, :tail_start, :].contiguous()
                cache.value_cache[li] = cache.value_cache[li][:, :, :tail_start, :].contiguous()
        set_seen_tokens(cache, tail_start)

    tail_mask = torch.ones((1, tail_start + tail_len), dtype=torch.long, device=model.device)
    for (ts, te), _ in active_poll:
        s, e = max(0, int(ts)), min(tail_start, int(te))
        if s < e:
            tail_mask[:, s:e] = 0

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        t_out = model(
            input_ids=torch.tensor([tail_ids], dtype=torch.long, device=model.device),
            attention_mask=tail_mask,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    new_cache = t_out.past_key_values
    del t_out, tail_mask
    return new_cache, tail_len, elapsed_ms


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


def score_units_two_layer(
    poll_msgs: Sequence[Dict[str, Any]],
    msg_spans: Sequence[Tuple[int, int]],
    prefix_len: int,
    rcpt_prefix_h_list: Sequence[torch.Tensor],
    hq_list: Sequence[torch.Tensor],
    rcpt_w: torch.Tensor,
    rcpt_b: float,
    build_atomic_fn: Any,
) -> Tuple[List[List[int]], List[Tuple[Tuple[int, int], float]]]:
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
        return [], []
    hc_list = [torch.stack([cand_mean[m][i] for m in cand_order], dim=0).mean(dim=0) for i in range(n_layers)]
    rank_of = {m: (r + 1) / float(len(cand_order)) for r, m in enumerate(cand_order)}
    msg_probs: Dict[int, float] = {}
    for m_idx in cand_order:
        feat = build_two_layer_fusion_features(hq_list, cand_mean[m_idx], cand_last[m_idx], hc_list, rank_of[m_idx])
        msg_probs[m_idx] = float(torch.sigmoid(feat @ rcpt_w.float() + float(rcpt_b)).item())

    valid_units: List[List[int]] = []
    scored_units: List[Tuple[Tuple[int, int], float]] = []
    for u_msgs in units:
        valid = [m for m in u_msgs if m in msg_probs]
        if not valid:
            continue
        u_s = min(msg_spans[m][0] for m in valid)
        u_e = min(prefix_len, max(msg_spans[m][1] for m in valid))
        if u_e > u_s:
            valid_units.append(valid)
            scored_units.append(((u_s, u_e), max(msg_probs[m] for m in valid)))
    return valid_units, scored_units


def greedy_decode_zero_mask(
    model: Any,
    tok: Any,
    last_token_id: int,
    cache: Any,
    max_new_tokens: int = 192,
    start_pos: Optional[int] = None,
) -> str:
    dev = model.device
    eos_ids = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
    for extra_tok in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(extra_tok)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)
    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []
    with torch.inference_mode():
        for step in range(max_new_tokens):
            kwargs: Dict[str, Any] = dict(input_ids=cur_token, past_key_values=cache, use_cache=True, logits_to_keep=1)
            if start_pos is not None:
                kwargs["position_ids"] = torch.tensor([[int(start_pos) + step]], dtype=torch.long, device=dev)
            out = model(**kwargs)
            cache = out.past_key_values
            nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            cur_token = torch.tensor([[nxt]], dtype=torch.long, device=dev)
    return tok.decode(gen_ids, skip_special_tokens=True)


def greedy_decode_hard_mask(
    model: Any,
    tok: Any,
    last_token_id: int,
    cache: Any,
    prefix_len: int,
    masked_spans: Sequence[Tuple[Tuple[int, int], float]],
    max_new_tokens: int = 192,
) -> str:
    dev = model.device
    eos_ids = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
    for extra_tok in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(extra_tok)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)
    attn_mask = torch.ones((1, prefix_len), dtype=torch.long, device=dev)
    for (ts, te), _ in masked_spans:
        s, e = max(0, int(ts)), min(prefix_len, int(te))
        if s < e:
            attn_mask[:, s:e] = 0
    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            attn_mask = torch.cat([attn_mask, torch.ones((1, 1), dtype=torch.long, device=dev)], dim=1)
            out = model(
                input_ids=cur_token,
                attention_mask=attn_mask,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = out.past_key_values
            nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            cur_token = torch.tensor([[nxt]], dtype=torch.long, device=dev)
    return tok.decode(gen_ids, skip_special_tokens=True)


def evaluate_aligned(args: argparse.Namespace) -> None:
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
    rope_theta = get_rope_theta(model)
    dec_layers = get_decoder_layers(model)

    # Hooks for probe layers (pre-MLP) + input_layernorm output across all layers (for exact SnapKV & H2O real Q!)
    probe_buf: Dict[int, torch.Tensor] = {}
    attn_in_buf: Dict[int, torch.Tensor] = {}
    cap_probe = [False]
    cap_attn_in = [False]
    handles = []
    for li in watch_layers:
        mod = get_pre_mlp_module(dec_layers[li])

        def _make_p(lid: int):
            def _h(_m, inp):
                if cap_probe[0] and inp:
                    probe_buf[lid] = inp[0][0].detach().to(dtype=torch.float32, device="cpu")
            return _h

        handles.append(mod.register_forward_pre_hook(_make_p(li)))

    for li, layer in enumerate(dec_layers):
        ln_mod = getattr(layer, "input_layernorm", None)
        if ln_mod is not None:
            def _make_ln(lid: int):
                def _h(_m, _inp, out):
                    if cap_attn_in[0]:
                        attn_in_buf[lid] = out.detach().to(dtype=torch.bfloat16, device="cpu")
                return _h

            handles.append(ln_mod.register_forward_hook(_make_ln(li)))

    hw = None if args.uniform_heads else bundle.get("head_weights")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0_all = time.perf_counter()
    try:
        with args.out.open("w", encoding="utf-8") as fout:
            for idx, (orig_idx, row) in enumerate(indexed_rows):
                poll_msgs = row["polluted_context"]
                tools = row.get("current_tools") or row.get("tools") or None
                full_ids, msg_spans = compute_message_token_spans(tok, poll_msgs, tools, max_length=args.max_length)
                if len(full_ids) < 12:
                    continue
                prefix_ids, last_id = full_ids[:-1], full_ids[-1]
                prefix_len = len(prefix_ids)

                probe_buf.clear()
                attn_in_buf.clear()
                cap_probe[0] = True
                cap_attn_in[0] = True
                with torch.inference_mode():
                    pre_out = model(
                        input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=model.device),
                        use_cache=True,
                        logits_to_keep=1,
                    )
                cap_attn_in[0] = False
                prefix_cache = pre_out.past_key_values
                rcpt_prefix_h = [probe_buf[li].clone() for li in rcpt_layers]
                layer_h_all = {li: attn_in_buf[li].clone() for li in range(len(dec_layers))}
                w_snap = min(args.snapkv_window, prefix_len)
                layer_h_obs = {li: layer_h_all[li][:, -w_snap:, :] for li in range(len(dec_layers))}
                attn_in_buf.clear()

                c_q = clone_kv_cache(prefix_cache)
                probe_buf.clear()
                with torch.inference_mode():
                    model(
                        input_ids=torch.tensor([[last_id]], dtype=torch.long, device=model.device),
                        past_key_values=c_q,
                        use_cache=False,
                        logits_to_keep=1,
                    )
                del c_q
                cap_probe[0] = False
                hq_dec = F.normalize(probe_buf[dec_layer][-1], p=2, dim=-1)
                hq_rcpt = [probe_buf[li][-1].clone() for li in rcpt_layers]
                probe_buf.clear()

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
                poll_tok_cnt = sum(max(0, e - s) for (s, e), _ in active_poll)
                # Matched KV budget for SnapKV & H2O: keep same number of tokens as remaining non-polluted tokens
                matched_cap = max(w_snap + 64, prefix_len - max(poll_tok_cnt, int(prefix_len * 0.20)))

                # Map active_poll spans back to message indices for Instruction-Only Forgetting
                poll_msg_indices: List[int] = []
                active_span_set = {sp for sp, _ in active_poll}
                for u_msgs, (sp, _) in zip(valid_units, scored_units):
                    if sp in active_span_set:
                        poll_msg_indices.extend(u_msgs)

                outputs: Dict[str, str] = {}
                lat_ms: Dict[str, float] = {}

                # 1. Polluted Vanilla
                c = clone_kv_cache(prefix_cache)
                outputs["polluted_vanilla"] = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                del c

                # 2. SnapKV (NeurIPS '24 — exact real Q_obs @ K^T + avg_pool1d k=7 + per-head gather; logical RoPE pos=prefix_len)
                c = clone_kv_cache(prefix_cache)
                apply_snapkv_aligned_inplace(
                    c, dec_layers, layer_h_obs, prefix_len, rope_theta,
                    max_capacity_prompt=matched_cap, window_size=w_snap, kernel_size=7, pooling="avgpool",
                )
                outputs["snapkv_neurips24"] = greedy_decode_zero_mask(
                    model, tok, last_id, c, args.max_new_tokens, start_pos=prefix_len
                )
                del c

                # 3. H2O (NeurIPS '23 — exact chunked cumulative causal attention + recent=64; logical RoPE pos=prefix_len)
                c = clone_kv_cache(prefix_cache)
                apply_h2o_aligned_inplace(
                    c, dec_layers, layer_h_all, prefix_len, rope_theta,
                    max_capacity_prompt=matched_cap, recent_size=64,
                )
                outputs["h2o_neurips23"] = greedy_decode_zero_mask(
                    model, tok, last_id, c, args.max_new_tokens, start_pos=prefix_len
                )
                del c, layer_h_all, layer_h_obs

                # 4. Delete-and-Shift (Official KVEraser baseline — physical delete + exact RoPE left-rotation)
                c = clone_kv_cache(prefix_cache)
                if active_poll:
                    apply_delete_and_shift_inplace(c, active_poll, rope_theta=rope_theta)
                outputs["delete_and_shift_kveraser"] = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                del c

                # 5. PASTA (ICLR '24 — exact alpha=0.01 attention logit steering, zero KV mutation)
                c = clone_kv_cache(prefix_cache)
                if active_poll:
                    outputs["pasta_iclr24"] = greedy_decode_pasta_aligned(
                        model, tok, last_id, c, prefix_len, active_poll, alpha=0.01, max_new_tokens=args.max_new_tokens
                    )
                else:
                    outputs["pasta_iclr24"] = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                del c

                # 7. Local Suffix Repair (Erase) (Official KVEraser Sec. 5.5 — erase polluted spans during decode!)
                c = clone_kv_cache(prefix_cache)
                rep_ms = 0.0
                if active_poll:
                    c, _, rep_ms = run_local_suffix_repair_erase(model, c, prefix_ids, active_poll, repair_window=64)
                    outputs["local_suffix_repair_erase"] = greedy_decode_hard_mask(
                        model, tok, last_id, c, prefix_len, active_poll, args.max_new_tokens
                    )
                else:
                    outputs["local_suffix_repair_erase"] = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                lat_ms["local_suffix_erase_ms"] = rep_ms
                del c

                # 8. Ours (0ms): v6 Decoupled Anti-Query
                c = clone_kv_cache(prefix_cache)
                if active_poll:
                    apply_v6_decoupled_antiquery_inplace(c, active_poll, hw)
                outputs["ours_v6_decoupled_antiq"] = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                del c

                # 9. Ours (~35-tok Query-Anchored Tail Refresh): Posterior Reliability KV + Tail
                c = clone_kv_cache(prefix_cache)
                tail_ms = 0.0
                if active_poll:
                    apply_reliability_kv_inplace(c, active_poll, p_call=p_call)
                    c, _, tail_ms = run_query_anchored_tail_refresh(model, c, prefix_ids, msg_spans, active_poll)
                lat_ms["ours_tail_ms"] = tail_ms
                outputs["ours_reliability_plus_tail"] = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                del c, prefix_cache, pre_out
                torch.cuda.empty_cache()

                # 6. Instruction-Only Forgetting (Official KVEraser App. E — run AFTER freeing prefix_cache to prevent 8B OOM)
                f_msgs = build_instruction_forgetting_messages(poll_msgs, poll_msg_indices)
                f_ids, _ = compute_message_token_spans(tok, f_msgs, tools, max_length=args.max_length)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.inference_mode():
                    f_out = model(input_ids=torch.tensor([f_ids[:-1]], dtype=torch.long, device=model.device), use_cache=True, logits_to_keep=1)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                lat_ms["instr_forgetting_ms"] = (time.perf_counter() - t0) * 1000.0
                outputs["instr_forgetting_kveraser"] = greedy_decode_zero_mask(model, tok, f_ids[-1], f_out.past_key_values, args.max_new_tokens)
                del f_out
                torch.cuda.empty_cache()

                arms_payload = {}
                for arm in ALIGNED_ARMS:
                    pred = parse_action_compat(metrics_mod, outputs[arm])
                    ev = metrics_mod.evaluate_sample(row, pred)
                    arms_payload[arm] = {"raw_output": outputs[arm], "pred_action": pred, "eval": ev}

                rec = {
                    "id": row.get("id"),
                    "seed_id": extract_seed_id(row, fallback_idx=orig_idx),
                    "p_call": round(p_call, 4),
                    "latency_ms": {k: round(v, 2) for k, v in lat_ms.items()},
                    "arms": arms_payload,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if (idx + 1) % 25 == 0:
                    print(f"[Aligned-Baselines] Shard {args.shard_idx}: {idx + 1}/{len(indexed_rows)} ({time.perf_counter() - t0_all:.1f}s)", flush=True)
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


def summarize_aligned(out_path: Path) -> None:
    rows = [json.loads(l) for l in out_path.open(encoding="utf-8") if l.strip()]
    if not rows:
        print(f"No rows found in {out_path}")
        return
    n = len(rows)
    ms_forget = float(np.mean([r["latency_ms"].get("instr_forgetting_ms", 0.0) for r in rows]))
    ms_erase = float(np.mean([r["latency_ms"].get("local_suffix_erase_ms", 0.0) for r in rows]))
    ms_tail = float(np.mean([r["latency_ms"].get("ours_tail_ms", 0.0) for r in rows]))

    print(f"\n=== Paper-Aligned External Baselines Head-to-Head Summary (N={n}) ===")
    print(f"Mean Extra Recompute | InstrForgetting={ms_forget:.1f}ms | LocalSuffix(Erase)={ms_erase:.1f}ms | OursTail={ms_tail:.1f}ms")
    print(f"{'Arm':28s} | {'BehMac':>7s} | {'TCR':>7s} | {'Dec':>7s} | {'DPR':>6s} | {'DRR':>6s}")
    print("-" * 76)

    vecs: Dict[str, np.ndarray] = {}
    arm_stats: Dict[str, Any] = {}
    for arm in ALIGNED_ARMS:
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
        print(f"{arm:28s} | {beh_mac:6.2f}% | {tcr:6.2f}% | {dec:6.2f}% | {dpr:5.2f}% | {drr:5.2f}%")

    print("\n--- Paired Bootstrap BehaviorAcc vs polluted_vanilla (5,000 draws) ---")
    boot_van = {}
    for arm in ALIGNED_ARMS[1:]:
        b = _paired_bootstrap(vecs[arm], vecs["polluted_vanilla"])
        boot_van[arm] = b
        print(f"  {arm:28s}: {b['delta_pp']:+6.2f} pp  95% CI [{b['ci95_low_pp']:+6.2f}, {b['ci95_high_pp']:+6.2f}]  W/L=+{b['wins']}/-{b['losses']}")

    summary = {
        "n": n,
        "latency_ms": {"instr_forgetting_ms": round(ms_forget, 2), "local_suffix_erase_ms": round(ms_erase, 2), "ours_tail_ms": round(ms_tail, 2)},
        "arms": arm_stats,
        "bootstrap_vs_vanilla": boot_van,
    }
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Paper-Aligned External Baselines Evaluator on ContextPollute OOD600")
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--bundle", type=Path, default=None)
    ap.add_argument("--v3-dir", type=Path, default=None)
    ap.add_argument("--repo-root", type=Path, default=Path("third_party/Contextpollute"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--uniform-heads", action="store_true")
    ap.add_argument("--snapkv-window", type=int, default=32)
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
        summarize_aligned(args.out)
        return
    if args.data is None or args.bundle is None:
        raise ValueError("--data and --bundle are required unless --summarize-only is set")
    evaluate_aligned(args)
    if args.num_shards == 1:
        summarize_aligned(args.out)


if __name__ == "__main__":
    main()
