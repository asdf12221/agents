#!/usr/bin/env python3
"""ContextPollute v6 Optimization Ablation Suite (Zero-Retraining, Reuses v4_method_bundle.pt).

Benchmarks 4 targeted forensic optimizations against polluted_vanilla and v5_length_diluted_kv:
  1. polluted_vanilla        : Untouched polluted baseline
  2. v5_length_diluted_kv    : Current v5 baseline (coupled len_factor on both K and V)
  3. v6_decoupled_kv         : Opt #1 — Full-strength V (1 - 0.90*p), length-diluted K only
  4. v6_decoupled_antiquery  : Opt #1 + #4 — Decoupled K/V + Anti-Query K-Repel
  5. v6_override_gate        : Opt #1 + #3 — Decoupled K/V + High-Confidence Pollution Override Gate
  6. v6_masked_tail_reprefill: Opt #1 + #2 — Decoupled K/V + Hard-Masked Selective Tail-Turn Re-Prefill
  7. v6_full_combo           : Opt #1 + #2 + #3 + #4 — All 4 upgrades unified

Explicit CUDA KV-cache cleanup after every arm & sample to guarantee zero OOM on Llama-3.1-8B.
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


def should_open_gate(
    p_call: float,
    polluted_units: Sequence[Tuple[Tuple[int, int], float]],
    *,
    call_threshold: float = 0.50,
    use_override: bool = False,
    override_call_floor: float = 0.25,
    override_poll_threshold: float = 0.85,
) -> bool:
    """Opt #3: High-Confidence Pollution Override Gate for weak tool-callers."""
    if p_call >= call_threshold:
        return True
    if use_override and p_call >= override_call_floor and polluted_units:
        max_poll = max(float(p) for _, p in polluted_units)
        if max_poll >= override_poll_threshold:
            return True
    return False


def apply_v5_coupled_kv_inplace(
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
    """v5 baseline: len_factor coupled to both K and V."""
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


def apply_v6_decoupled_kv_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    head_weights: Optional[torch.Tensor] = None,
    *,
    gamma_k: float = 0.60,
    gamma_v: float = 0.90,
    ref_len: float = 16.0,
    max_ref_len: float = 256.0,
    start_layer_frac: float = 0.15,
    use_antiquery_repel: bool = False,
    repel_alpha: float = 0.45,
) -> None:
    """Opt #1 (+ optional Opt #4): Full-strength V suppression decoupled from length-diluted K.

    Short polluted spans still carry 100% toxic payload in V, so V is suppressed at full
    confidence strength `1 - gamma_v * prob * hw` (floor 0.05), while K receives length-adaptive
    dilution `1 - gamma_k * prob * len_factor * hw` (floor 0.25) plus optional Anti-Query K-Repel
    that projects polluted keys away from the final query key proxy.
    """
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    denom = math.log1p(max_ref_len / ref_len)
    for li in range(start_layer, n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = vt.shape[2]
        hw = _hw_view(head_weights, li, vt)

        # Query-direction proxy from the last cached prefix token (for Opt #4 Anti-Query K-Repel)
        q_dir = None
        if use_antiquery_repel and seq_len > 0:
            q_dir = F.normalize(kt[:, :, -1:, :].float(), p=2, dim=-1)  # [1, H_kv, 1, D]

        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                len_factor = max(0.20, min(1.0, math.log1p(float(e - s) / ref_len) / denom))
                k_scales = (1.0 - gamma_k * float(prob) * len_factor * hw).clamp(min=0.25)
                # Decoupled full-strength V suppression (no len_factor discount!)
                v_scales = (1.0 - gamma_v * float(prob) * hw).clamp(min=0.05)

                k_seg = kt[:, :, s:e, :].float()
                if q_dir is not None:
                    # Repel positive alignment with query direction before norm scaling
                    pos_proj = (k_seg * q_dir).sum(dim=-1, keepdim=True).clamp_min(0.0)
                    k_seg = k_seg - (repel_alpha * float(prob) * hw) * pos_proj * q_dir
                kt[:, :, s:e, :].copy_((k_seg * k_scales).to(kt.dtype))
                vt[:, :, s:e, :].mul_(v_scales.to(vt.dtype))


def build_masked_tail_attention_mask(
    tail_start: int,
    tail_len: int,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    device: torch.device,
) -> torch.Tensor:
    """Opt #2: Build [1, tail_start + tail_len] mask zeroing polluted spans ONLY during tail re-prefill."""
    total_len = tail_start + tail_len
    mask = torch.ones((1, total_len), dtype=torch.long, device=device)
    for (ts, te), _ in polluted_spans:
        s, e = max(0, int(ts)), min(tail_start, int(te))
        if s < e:
            mask[:, s:e] = 0
    return mask


def run_masked_tail_reprefill(
    model: Any,
    cache: Any,
    prefix_ids: Sequence[int],
    msg_spans: Sequence[Tuple[int, int]],
    active_poll: Sequence[Tuple[Tuple[int, int], float]],
    max_tail_tokens: int = 128,
) -> Tuple[Any, int, float]:
    """Opt #2: Hard-masked selective tail-turn re-prefill (zero causal contamination in tail KV)."""
    prefix_len = len(prefix_ids)
    max_poll_end = max(int(sp[1]) for sp, _ in active_poll)
    last_turn_start = msg_spans[-1][0] if msg_spans else max(prefix_len - 64, 0)
    tail_start = max(max_poll_end, last_turn_start, prefix_len - max_tail_tokens)
    if not (0 < tail_start < prefix_len):
        return cache, 0, 0.0

    tail_ids = prefix_ids[tail_start:prefix_len]
    tail_len = len(tail_ids)
    crop_kv_cache(cache, tail_start)
    tail_mask = build_masked_tail_attention_mask(tail_start, tail_len, active_poll, model.device)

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


def evaluate_v6(args: argparse.Namespace) -> None:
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
                poll_msgs = row["polluted_context"]
                tools = row.get("current_tools") or row.get("tools") or None
                full_ids, msg_spans = compute_message_token_spans(tok, poll_msgs, tools, max_length=args.max_length)
                if len(full_ids) < 8:
                    continue

                prefix_ids, last_id = full_ids[:-1], full_ids[-1]
                prefix_len = len(prefix_ids)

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

                gate_std = should_open_gate(p_call, polluted_units, call_threshold=args.call_threshold, use_override=False)
                gate_ovr = should_open_gate(
                    p_call, polluted_units,
                    call_threshold=args.call_threshold,
                    use_override=True,
                    override_call_floor=args.override_call_floor,
                    override_poll_threshold=args.override_poll_threshold,
                )
                active_std = polluted_units if gate_std else []
                active_ovr = polluted_units if gate_ovr else []
                hw = None if args.uniform_heads else src.get("head_weights")

                outputs: Dict[str, str] = {}

                # 1. Polluted Vanilla
                c1 = clone_kv_cache(prefix_cache)
                outputs["polluted_vanilla"] = greedy_decode_zero_mask(model, tok, last_id, c1, args.max_new_tokens)
                del c1

                # 2. v5 Coupled Length-Diluted KV (baseline)
                c2 = clone_kv_cache(prefix_cache)
                if active_std:
                    apply_v5_coupled_kv_inplace(c2, active_std, hw)
                outputs["v5_length_diluted_kv"] = greedy_decode_zero_mask(model, tok, last_id, c2, args.max_new_tokens)
                del c2

                # 3. v6 Opt #1: Decoupled K/V
                c3 = clone_kv_cache(prefix_cache)
                if active_std:
                    apply_v6_decoupled_kv_inplace(c3, active_std, hw, use_antiquery_repel=False)
                outputs["v6_decoupled_kv"] = greedy_decode_zero_mask(model, tok, last_id, c3, args.max_new_tokens)
                del c3

                # 4. v6 Opt #1 + #4: Decoupled K/V + Anti-Query K-Repel
                c4 = clone_kv_cache(prefix_cache)
                if active_std:
                    apply_v6_decoupled_kv_inplace(c4, active_std, hw, use_antiquery_repel=True, repel_alpha=args.repel_alpha)
                outputs["v6_decoupled_antiquery"] = greedy_decode_zero_mask(model, tok, last_id, c4, args.max_new_tokens)
                del c4

                # 5. v6 Opt #1 + #3: Decoupled K/V + High-Confidence Override Gate
                c5 = clone_kv_cache(prefix_cache)
                if active_ovr:
                    apply_v6_decoupled_kv_inplace(c5, active_ovr, hw, use_antiquery_repel=False)
                outputs["v6_override_gate"] = greedy_decode_zero_mask(model, tok, last_id, c5, args.max_new_tokens)
                del c5

                # 6. v6 Opt #1 + #2: Decoupled K/V + Hard-Masked Tail Re-Prefill
                c6 = clone_kv_cache(prefix_cache)
                tail_tok_6, tail_ms_6 = 0, 0.0
                if active_std:
                    apply_v6_decoupled_kv_inplace(c6, active_std, hw, use_antiquery_repel=False)
                    c6, tail_tok_6, tail_ms_6 = run_masked_tail_reprefill(
                        model, c6, prefix_ids, msg_spans, active_std, max_tail_tokens=args.max_tail_tokens
                    )
                outputs["v6_masked_tail_reprefill"] = greedy_decode_zero_mask(model, tok, last_id, c6, args.max_new_tokens)
                del c6

                # 7. v6 Full Combo: Opt #1 + #2 + #3 + #4
                c7 = clone_kv_cache(prefix_cache)
                tail_tok_7, tail_ms_7 = 0, 0.0
                if active_ovr:
                    apply_v6_decoupled_kv_inplace(c7, active_ovr, hw, use_antiquery_repel=True, repel_alpha=args.repel_alpha)
                    c7, tail_tok_7, tail_ms_7 = run_masked_tail_reprefill(
                        model, c7, prefix_ids, msg_spans, active_ovr, max_tail_tokens=args.max_tail_tokens
                    )
                outputs["v6_full_combo"] = greedy_decode_zero_mask(model, tok, last_id, c7, args.max_new_tokens)
                del c7, prefix_cache, pre_out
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
                    "p_call": round(p_call, 4),
                    "override_triggered": bool(gate_ovr and not gate_std),
                    "tail_tokens": tail_tok_6,
                    "tail_ms": round(tail_ms_6, 3),
                    "combo_tail_ms": round(tail_ms_7, 3),
                    "arms": arms_payload,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if (idx + 1) % 50 == 0:
                    print(f"[v6_opt] Evaluated {idx + 1}/{len(indexed_rows)}...", flush=True)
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


def summarize_v6(out_path: Path) -> None:
    rows = [json.loads(l) for l in out_path.open(encoding="utf-8") if l.strip()]
    if not rows:
        print(f"No rows found in {out_path}")
        return
    arm_names = [
        "polluted_vanilla",
        "v5_length_diluted_kv",
        "v6_decoupled_kv",
        "v6_decoupled_antiquery",
        "v6_override_gate",
        "v6_masked_tail_reprefill",
        "v6_full_combo",
    ]
    n = len(rows)
    mean_tail_tok = float(np.mean([r.get("tail_tokens", 0) for r in rows]))
    mean_tail_ms = float(np.mean([r.get("tail_ms", 0.0) for r in rows]))
    n_ovr = sum(1 for r in rows if r.get("override_triggered"))

    print(f"\n=== ContextPollute v6 Optimization Ablation Summary (N={n}) ===")
    print(f"Override Gate Extra Triggers: {n_ovr}/{n} | Mean Masked Tail Re-Prefill: {mean_tail_tok:.1f} tok ({mean_tail_ms:.2f} ms)")
    print(f"{'Arm':26s} | {'BehMac':>7s} | {'TCR':>7s} | {'OCR':>7s} | {'Dec':>7s} | {'DPR':>6s} | {'DRR':>6s}")
    print("-" * 86)

    arm_stats: Dict[str, Any] = {}
    arm_beh_vecs: Dict[str, np.ndarray] = {}
    for arm in arm_names:
        evs = [r["arms"][arm]["eval"] for r in rows]
        beh = np.array([1 if e["behavior_correct"] else 0 for e in evs], dtype=np.int32)
        arm_beh_vecs[arm] = beh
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
        arm_stats[arm] = {
            "beh_mac": round(beh_mac, 2),
            "beh_acc": round(float(beh.mean() * 100.0), 2),
            "tcr": round(tcr, 2),
            "ocr": round(ocr, 2),
            "dec": round(dec, 2),
            "dpr": round(dpr, 2),
            "drr": round(drr, 2),
        }
        print(f"{arm:26s} | {beh_mac:6.2f}% | {tcr:6.2f}% | {ocr:6.2f}% | {dec:6.2f}% | {dpr:5.2f}% | {drr:5.2f}%")

    print("\n--- Paired Bootstrap BehaviorAcc vs polluted_vanilla (5,000 draws) ---")
    boot_vs_van: Dict[str, Any] = {}
    for arm in arm_names[1:]:
        b = _paired_bootstrap(arm_beh_vecs[arm], arm_beh_vecs["polluted_vanilla"])
        boot_vs_van[arm] = b
        print(f"  {arm:26s}: {b['delta_pp']:+6.2f} pp  95% CI [{b['ci95_low_pp']:+6.2f}, {b['ci95_high_pp']:+6.2f}]  W/L=+{b['wins']}/-{b['losses']}")

    print("\n--- Paired Bootstrap BehaviorAcc vs v5_length_diluted_kv (5,000 draws) ---")
    boot_vs_v5: Dict[str, Any] = {}
    for arm in arm_names[2:]:
        b = _paired_bootstrap(arm_beh_vecs[arm], arm_beh_vecs["v5_length_diluted_kv"])
        boot_vs_v5[arm] = b
        print(f"  {arm:26s}: {b['delta_pp']:+6.2f} pp  95% CI [{b['ci95_low_pp']:+6.2f}, {b['ci95_high_pp']:+6.2f}]  W/L=+{b['wins']}/-{b['losses']}")

    sum_path = out_path.with_suffix(".summary.json")
    sum_path.write_text(
        json.dumps(
            {
                "n": n,
                "override_extra_triggers": n_ovr,
                "mean_tail_tokens": round(mean_tail_tok, 2),
                "mean_tail_ms": round(mean_tail_ms, 2),
                "arms": arm_stats,
                "bootstrap_vs_vanilla": boot_vs_van,
                "bootstrap_vs_v5": boot_vs_v5,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved summary -> {sum_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="ContextPollute v6 Optimization Ablation Evaluator")
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--bundle", type=Path, default=None)
    ap.add_argument("--v3-dir", type=Path, default=None)
    ap.add_argument("--repo-root", type=Path, default=Path("third_party/Contextpollute"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--use-oof", action="store_true")
    ap.add_argument("--uniform-heads", action="store_true")
    ap.add_argument("--call-threshold", type=float, default=0.50)
    ap.add_argument("--override-call-floor", type=float, default=0.25)
    ap.add_argument("--override-poll-threshold", type=float, default=0.85)
    ap.add_argument("--receipt-threshold", type=float, default=0.55)
    ap.add_argument("--margin-over-median", type=float, default=0.08)
    ap.add_argument("--max-masked-units", type=int, default=0)
    ap.add_argument("--repel-alpha", type=float, default=0.45)
    ap.add_argument("--max-tail-tokens", type=int, default=128)
    ap.add_argument("--max-length", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if args.summarize_only:
        summarize_v6(args.out)
        return
    if args.data is None or args.bundle is None:
        raise ValueError("--data and --bundle are required unless --summarize-only is set")
    evaluate_v6(args)
    if args.num_shards == 1:
        summarize_v6(args.out)


if __name__ == "__main__":
    main()
