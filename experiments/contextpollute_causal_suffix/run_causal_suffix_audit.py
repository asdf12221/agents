#!/usr/bin/env python3
"""Causal Suffix-Propagation Audit & Training-Free Mitigation Evaluator.

Directly answers the KVEraser (arXiv:2606.17034) causal-propagation critique by
comparing 6 arms side-by-side AND stratifying by pollution position (Early / Mid / Late):

  1. polluted_vanilla        : Untouched polluted baseline
  2. clean_full_recompute    : TRUE Gold Upper Bound (original_context, zero causal propagation)
  3. oracle_decode_mask      : Oracle Decode-Only Hard Mask (suffix still causally contaminated)
  4. ours_length_diluted_kv  : Zero-Oracle #14 Length-Diluted KV (zero suffix recompute)
  5. ours_plus_tail_reprefill: Plan A — #14 + Selective Final-Query-Turn Re-Prefill (O(|q|), ~3-5ms)
  6. ours_plus_causal_echo   : Plan B — #14 + Zero-Recompute Suffix Causal-Echo Orthogonal Projection

Reuses existing `v4_method_bundle.pt` directly (zero extra Stage 0 calibration).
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


def iter_kv_layers(past_key_values: Any) -> Tuple[int, str]:
    if hasattr(past_key_values, "layers"):
        return len(past_key_values.layers), "layers"
    if hasattr(past_key_values, "value_cache"):
        return len(past_key_values.value_cache), "dynamic"
    return len(past_key_values), "tuple"


def get_k_tensor(past_key_values: Any, l_idx: int, mode: str) -> torch.Tensor:
    if mode == "layers":
        return past_key_values.layers[l_idx].keys
    if mode == "dynamic":
        return past_key_values.key_cache[l_idx]
    return past_key_values[l_idx][0]


def get_v_tensor(past_key_values: Any, l_idx: int, mode: str) -> torch.Tensor:
    if mode == "layers":
        return past_key_values.layers[l_idx].values
    if mode == "dynamic":
        return past_key_values.value_cache[l_idx]
    return past_key_values[l_idx][1]


def crop_kv_cache(past_key_values: Any, keep_len: int) -> Any:
    """Safely truncate a HuggingFace DynamicCache / Cache to `keep_len` tokens."""
    if hasattr(past_key_values, "crop"):
        past_key_values.crop(keep_len)
        return past_key_values
    n_layers, mode = iter_kv_layers(past_key_values)
    for li in range(n_layers):
        if mode == "layers":
            past_key_values.layers[li].keys = past_key_values.layers[li].keys[:, :, :keep_len, :].contiguous()
            past_key_values.layers[li].values = past_key_values.layers[li].values[:, :, :keep_len, :].contiguous()
        elif mode == "dynamic":
            past_key_values.key_cache[li] = past_key_values.key_cache[li][:, :, :keep_len, :].contiguous()
            past_key_values.value_cache[li] = past_key_values.value_cache[li][:, :, :keep_len, :].contiguous()
    if hasattr(past_key_values, "_seen_tokens"):
        past_key_values._seen_tokens = keep_len
    return past_key_values


def _hw_view(head_weights: Optional[torch.Tensor], li: int, vt: torch.Tensor) -> torch.Tensor:
    if head_weights is None:
        return torch.ones((1, vt.shape[1], 1, 1), device=vt.device, dtype=torch.float32)
    return head_weights[li].to(device=vt.device, dtype=torch.float32).view(1, -1, 1, 1)


def apply_length_diluted_kv_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    head_weights: Optional[torch.Tensor] = None,
    *,
    gamma_k: float = 0.55,
    gamma_v: float = 0.90,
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
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                len_factor = max(0.20, min(1.0, math.log1p(float(e - s) / ref_len) / denom))
                k_scales = (1.0 - gamma_k * float(prob) * len_factor * hw).clamp(min=0.25).to(kt.dtype)
                v_scales = (1.0 - gamma_v * float(prob) * len_factor * hw).clamp(min=0.05).to(vt.dtype)
                kt[:, :, s:e, :].mul_(k_scales)
                vt[:, :, s:e, :].mul_(v_scales)


def apply_causal_echo_suffix_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    clean_spans: Sequence[Tuple[int, int]],
    *,
    alpha_echo: float = 0.35,
    start_layer_frac: float = 0.20,
) -> None:
    """Plan B: Zero-recompute unilateral orthogonal removal of pollution echoes in suffix V."""
    if not polluted_spans:
        return
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    max_poll_end = max(int(sp[1]) for sp, _ in polluted_spans)

    for li in range(start_layer, n_layers):
        vt = get_v_tensor(past_key_values, li, mode)  # [B, H, S, D]
        seq_len = vt.shape[2]
        if max_poll_end >= seq_len:
            continue
        p_idx_list = [t for (ts, te), _ in polluted_spans for t in range(max(0, int(ts)), min(seq_len, int(te)))]
        if not p_idx_list:
            continue
        p_idx = torch.tensor(p_idx_list, dtype=torch.long, device=vt.device)
        v_poll_mean = vt[:, :, p_idx, :].float().mean(dim=2, keepdim=True)  # [B, H, 1, D]

        c_idx_list = [t for ts, te in clean_spans for t in range(max(0, int(ts)), min(seq_len, int(te)))]
        if c_idx_list:
            c_idx = torch.tensor(c_idx_list, dtype=torch.long, device=vt.device)
            v_clean_mean = vt[:, :, c_idx, :].float().mean(dim=2, keepdim=True)
            raw_dir = v_poll_mean - v_clean_mean
        else:
            raw_dir = v_poll_mean

        u_hat = F.normalize(raw_dir, p=2, dim=-1)  # [B, H, 1, D]
        v_suf = vt[:, :, max_poll_end:seq_len, :].float()
        echo_proj = (v_suf * u_hat).sum(dim=-1, keepdim=True).clamp_min(0.0)
        v_suf_new = v_suf - alpha_echo * echo_proj * u_hat
        vt[:, :, max_poll_end:seq_len, :].copy_(v_suf_new.to(vt.dtype))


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
        if u_e <= u_s:
            continue
        scored_units.append(((u_s, u_e), max(msg_probs[m] for m in valid)))
    return scored_units


def greedy_decode_zero_mask(model: Any, tok: Any, last_token_id: int, cache: Any, max_new_tokens: int = 192) -> str:
    dev = model.device
    eos_ids = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
    for extra_tok in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(extra_tok)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)
    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            out = model(input_ids=cur_token, past_key_values=cache, use_cache=True, logits_to_keep=1)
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
    masked_spans: Sequence[Tuple[int, int]],
    max_new_tokens: int = 192,
) -> str:
    dev = model.device
    eos_ids = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
    for extra_tok in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(extra_tok)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)
    attn_mask = torch.ones((1, prefix_len), dtype=torch.long, device=dev)
    for ts, te in masked_spans:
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


def evaluate_causal_audit(args: argparse.Namespace) -> None:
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
    try:
        with args.out.open("w", encoding="utf-8") as fout:
            for idx, (orig_idx, row) in enumerate(indexed_rows):
                orig_msgs = row["original_context"]
                poll_msgs = row["polluted_context"]
                tools = row.get("current_tools") or row.get("tools") or None
                ins_s, ins_e = locate_inserted_message_span(orig_msgs, poll_msgs, row.get("source_span"))
                full_ids, msg_spans = compute_message_token_spans(tok, poll_msgs, tools, max_length=args.max_length)
                orig_ids, _ = compute_message_token_spans(tok, orig_msgs, tools, max_length=args.max_length)
                if len(full_ids) < 8 or len(orig_ids) < 8:
                    continue

                prefix_ids, last_id = full_ids[:-1], full_ids[-1]
                prefix_len = len(prefix_ids)
                oracle_span = (
                    (msg_spans[ins_s][0], min(prefix_len, msg_spans[ins_e - 1][1]))
                    if (ins_s < ins_e <= len(msg_spans))
                    else None
                )
                poll_rel_pos = (
                    0.5 * (oracle_span[0] + oracle_span[1]) / max(prefix_len, 1)
                    if oracle_span is not None
                    else -1.0
                )

                # 2. TRUE Gold Upper Bound: Clean Full-Recompute FIRST (before holding prefix_cache in VRAM -> prevents Llama-8B OOM)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.inference_mode():
                    clean_pre = model(
                        input_ids=torch.tensor([orig_ids[:-1]], dtype=torch.long, device=model.device),
                        use_cache=True,
                        logits_to_keep=1,
                    )
                torch.cuda.synchronize()
                clean_prefill_ms = (time.perf_counter() - t0) * 1000.0
                clean_raw_text = greedy_decode_zero_mask(
                    model, tok, orig_ids[-1], clean_pre.past_key_values, args.max_new_tokens
                )
                del clean_pre
                torch.cuda.empty_cache()

                # Prefill polluted context once
                buf.clear()
                capture_enabled[0] = True
                with torch.inference_mode():
                    pre_out = model(
                        input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=model.device),
                        use_cache=True,
                        logits_to_keep=1,
                    )
                prefix_cache = pre_out.past_key_values
                rcpt_prefix_h_list = [buf[li].clone() for li in rcpt_layers]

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
                capture_enabled[0] = False
                hq_dec = F.normalize(buf[dec_layer][-1], p=2, dim=-1)
                hq_rcpt_list = [buf[li][-1].clone() for li in rcpt_layers]
                buf.clear()

                seed_id = extract_seed_id(row, fallback_idx=orig_idx)
                oof_fold = None
                if args.use_oof and seed_id in bundle["fold_of"]:
                    oof_fold = int(bundle["fold_of"][seed_id])
                    src = bundle["folds"][oof_fold]
                else:
                    src = bundle

                p_call = float(torch.sigmoid(hq_dec @ src["decision_weight"].float() + float(src["decision_bias"])).item())
                call_gate_open = p_call >= args.call_threshold

                scored_units = score_units_two_layer(
                    poll_msgs, msg_spans, prefix_len, rcpt_prefix_h_list, hq_rcpt_list,
                    src["receipt_weight"], src["receipt_bias"], build_atomic_tool_turns,
                )
                polluted_units = select_polluted_units(
                    scored_units,
                    threshold=args.receipt_threshold,
                    margin_over_median=args.margin_over_median,
                    max_masked_units=args.max_masked_units,
                )
                poll_set = {sp for sp, _ in polluted_units}
                clean_spans = [sp for sp, _ in scored_units if sp not in poll_set]
                active_poll = polluted_units if call_gate_open else []
                hw = None if args.uniform_heads else src.get("head_weights")

                outputs: Dict[str, str] = {}

                # 1. Polluted Vanilla
                c1 = clone_kv_cache(prefix_cache)
                outputs["polluted_vanilla"] = greedy_decode_zero_mask(model, tok, last_id, c1, args.max_new_tokens)
                del c1

                # 2. TRUE Gold Upper Bound (already computed above with clean VRAM)
                outputs["clean_full_recompute"] = clean_raw_text

                # 3. Oracle Decode-Only Hard Mask (contaminated suffix)
                c3 = clone_kv_cache(prefix_cache)
                oracle_spans_list = [oracle_span] if (oracle_span is not None and call_gate_open) else []
                outputs["oracle_decode_mask"] = greedy_decode_hard_mask(
                    model, tok, last_id, c3, prefix_len, oracle_spans_list, args.max_new_tokens
                )
                del c3

                # 4. Ours: #14 Length-Diluted KV (zero suffix recompute)
                c4 = clone_kv_cache(prefix_cache)
                if active_poll:
                    apply_length_diluted_kv_inplace(c4, active_poll, hw)
                outputs["ours_length_diluted_kv"] = greedy_decode_zero_mask(model, tok, last_id, c4, args.max_new_tokens)
                del c4

                # 5. Plan A: #14 + Selective Final-Query-Turn Re-Prefill (O(|q|))
                c5 = clone_kv_cache(prefix_cache)
                tail_tokens_recomputed = 0
                tail_reprefill_ms = 0.0
                if active_poll:
                    apply_length_diluted_kv_inplace(c5, active_poll, hw)
                    max_poll_end = max(int(sp[1]) for sp, _ in active_poll)
                    last_turn_start = msg_spans[-1][0] if msg_spans else max(prefix_len - 64, 0)
                    # Keep tail strictly after the polluted span and bounded by max_tail_tokens
                    tail_start = max(max_poll_end, last_turn_start, prefix_len - args.max_tail_tokens)
                    if 0 < tail_start < prefix_len:
                        tail_ids = prefix_ids[tail_start:prefix_len]
                        tail_tokens_recomputed = len(tail_ids)
                        crop_kv_cache(c5, tail_start)
                        torch.cuda.synchronize()
                        t1 = time.perf_counter()
                        with torch.inference_mode():
                            t_out = model(
                                input_ids=torch.tensor([tail_ids], dtype=torch.long, device=model.device),
                                past_key_values=c5,
                                use_cache=True,
                                logits_to_keep=1,
                            )
                        torch.cuda.synchronize()
                        tail_reprefill_ms = (time.perf_counter() - t1) * 1000.0
                        c5 = t_out.past_key_values
                        del t_out
                outputs["ours_plus_tail_reprefill"] = greedy_decode_zero_mask(model, tok, last_id, c5, args.max_new_tokens)
                del c5

                # 6. Plan B: #14 + Zero-Recompute Suffix Causal-Echo Orthogonal Projection
                # IMPORTANT: run causal echo FIRST while polluted spans still hold their un-diluted V values!
                c6 = clone_kv_cache(prefix_cache)
                if active_poll:
                    apply_causal_echo_suffix_inplace(c6, active_poll, clean_spans, alpha_echo=args.alpha_echo)
                    apply_length_diluted_kv_inplace(c6, active_poll, hw)
                outputs["ours_plus_causal_echo"] = greedy_decode_zero_mask(model, tok, last_id, c6, args.max_new_tokens)
                del c6, prefix_cache, pre_out
                torch.cuda.empty_cache()

                arms_payload = {}
                for arm_name, raw_text in outputs.items():
                    pred = parse_action_compat(metrics_mod, raw_text)
                    ev = metrics_mod.evaluate_sample(row, pred)
                    arms_payload[arm_name] = {"raw_output": raw_text, "pred_action": pred, "eval": ev}

                rec = {
                    "id": row.get("id"),
                    "seed_id": seed_id,
                    "oof_fold": oof_fold,
                    "prefix_len": prefix_len,
                    "poll_rel_pos": poll_rel_pos,
                    "tail_tokens_recomputed": tail_tokens_recomputed,
                    "tail_reprefill_ms": round(tail_reprefill_ms, 3),
                    "clean_prefill_ms": round(clean_prefill_ms, 3),
                    "arms": arms_payload,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if (idx + 1) % 50 == 0:
                    print(f"[CausalAudit] Evaluated {idx + 1}/{len(indexed_rows)}...", flush=True)
    finally:
        for h in handles:
            h.remove()


def _beh_mac(records: Sequence[Dict[str, Any]], arm: str) -> float:
    all_evs = [r["arms"][arm]["eval"] for r in records]
    call_evs = [e for e in all_evs if not e.get("ocr_applicable")]
    non_evs = [e for e in all_evs if e.get("ocr_applicable")]
    tcr = sum(1 for e in call_evs if e["behavior_correct"]) / max(len(call_evs), 1) * 100.0
    non_acc = sum(1 for e in non_evs if e["behavior_correct"]) / max(len(non_evs), 1) * 100.0 if non_evs else None
    return (tcr + non_acc) / 2.0 if non_acc is not None else tcr


def summarize_causal_audit(out_path: Path, v3_dir: Optional[Path]) -> None:
    if v3_dir is not None:
        sys.path.insert(0, str(v3_dir))
    from run_contextpollute_gated_eval import paired_bootstrap_ci

    records = [json.loads(l) for l in out_path.open(encoding="utf-8") if l.strip()]
    if not records:
        print("No records found.")
        return
    arms = list(records[0]["arms"].keys())

    mean_tail_toks = float(np.mean([r.get("tail_tokens_recomputed", 0) for r in records]))
    mean_tail_ms = float(np.mean([r.get("tail_reprefill_ms", 0.0) for r in records]))
    mean_clean_ms = float(np.mean([r.get("clean_prefill_ms", 0.0) for r in records]))

    print(f"\n=== Causal Suffix-Propagation Audit Summary (N={len(records)}) ===")
    print(
        f"Mean Tail Re-Prefill: {mean_tail_toks:.1f} tokens ({mean_tail_ms:.2f} ms) "
        f"vs Clean Full Re-Prefill: {mean_clean_ms:.2f} ms"
    )
    print(f"{'Arm':26s} | {'Overall':>7s} | {'Early<33%':>9s} | {'Mid33-66%':>9s} | {'Late>66%':>8s} | {'DPR':>6s}")
    print("-" * 82)

    early = [r for r in records if 0.0 <= r.get("poll_rel_pos", -1.0) < 0.333]
    mid = [r for r in records if 0.333 <= r.get("poll_rel_pos", -1.0) < 0.667]
    late = [r for r in records if r.get("poll_rel_pos", -1.0) >= 0.667]

    summary_arms: Dict[str, Any] = {}
    for arm in arms:
        ov = _beh_mac(records, arm)
        e_v = _beh_mac(early, arm) if early else 0.0
        m_v = _beh_mac(mid, arm) if mid else 0.0
        l_v = _beh_mac(late, arm) if late else 0.0
        dpr_app = [r["arms"][arm]["eval"] for r in records if r["arms"][arm]["eval"].get("dpr_applicable")]
        dpr = sum(1 for e in dpr_app if e.get("dpr_hit")) / max(len(dpr_app), 1) * 100.0
        summary_arms[arm] = dict(overall=ov, early=e_v, mid=m_v, late=l_v, dpr=dpr)
        print(f"{arm:26s} | {ov:6.2f}% | {e_v:8.2f}% | {m_v:8.2f}% | {l_v:7.2f}% | {dpr:5.2f}%")

    print(f"Bucket counts: Early={len(early)}, Mid={len(mid)}, Late={len(late)}")
    causal_gap = summary_arms["clean_full_recompute"]["overall"] - summary_arms["oracle_decode_mask"]["overall"]
    early_gap = summary_arms["clean_full_recompute"]["early"] - summary_arms["oracle_decode_mask"]["early"]
    print(f"Causal Propagation Gap (Clean Full Recompute - Oracle Decode Mask): Overall={causal_gap:+.2f} pp | Early={early_gap:+.2f} pp")

    print("\n--- Paired Bootstrap BehaviorAcc vs polluted_vanilla (5,000 draws) ---")
    base_vec = np.array([1.0 if r["arms"]["polluted_vanilla"]["eval"]["behavior_correct"] else 0.0 for r in records])
    boot_out: Dict[str, Any] = {}
    for arm in arms:
        if arm == "polluted_vanilla":
            continue
        cur_vec = np.array([1.0 if r["arms"][arm]["eval"]["behavior_correct"] else 0.0 for r in records])
        b = paired_bootstrap_ci(cur_vec, base_vec, n_draws=5000, seed=42)
        boot_out[arm] = b
        print(
            f"  {arm:26s}: {b['delta_pp']:+6.2f} pp  "
            f"95% CI [{b['ci95_low_pp']:+6.2f}, {b['ci95_high_pp']:+6.2f}]  "
            f"W/L=+{b['wins']}/-{b['losses']}"
        )

    out_json = out_path.with_suffix(".summary.json")
    out_json.write_text(
        json.dumps(
            {
                "n": len(records),
                "bucket_counts": dict(early=len(early), mid=len(mid), late=len(late)),
                "causal_gap_pp": dict(overall=round(causal_gap, 2), early=round(early_gap, 2)),
                "latency": dict(
                    mean_tail_tokens=round(mean_tail_toks, 1),
                    mean_tail_reprefill_ms=round(mean_tail_ms, 2),
                    mean_clean_prefill_ms=round(mean_clean_ms, 2),
                ),
                "arms": summary_arms,
                "bootstrap": boot_out,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved summary -> {out_json}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Causal Suffix-Propagation Audit & Mitigation Evaluator")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--bundle", type=Path, default=None, help="Existing v4_method_bundle.pt")
    p.add_argument("--uniform-heads", action="store_true", help="Use uniform head weights (recommended for Llama-3.1-8B)")
    p.add_argument("--use-oof", action="store_true")
    p.add_argument("--v3-dir", type=Path, default=None)
    p.add_argument("--repo-root", type=Path, default=None)
    p.add_argument("--call-threshold", type=float, default=0.50)
    p.add_argument("--receipt-threshold", type=float, default=0.55)
    p.add_argument("--margin-over-median", type=float, default=0.08)
    p.add_argument("--max-masked-units", type=int, default=0)
    p.add_argument("--max-tail-tokens", type=int, default=128)
    p.add_argument("--alpha-echo", type=float, default=0.35)
    p.add_argument("--max-length", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    if a.summarize_only:
        summarize_causal_audit(a.out, a.v3_dir)
    else:
        evaluate_causal_audit(a)
        if a.num_shards == 1:
            summarize_causal_audit(a.out, a.v3_dir)
