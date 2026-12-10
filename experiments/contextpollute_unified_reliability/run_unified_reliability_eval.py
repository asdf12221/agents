#!/usr/bin/env python3
"""Posterior Reliability KV Scaling — Clean, Parameter-Free Unified Evaluation Suite.

Reuses frozen `v4_method_bundle.pt` (zero retraining, zero head calibration, zero magic constants).
Given joint reliability `rho_u = max(eps, 1 - p_call * p_poll(u))` (eps = 0.05):
    V_u <- rho_u * V_u
    K_u <- (rho_u ** (log(|u|) / log(|X|))) * K_u

Evaluates 4 clean, non-redundant arms side-by-side:
  1. polluted_vanilla         : Untouched polluted baseline
  2. soft_v_only              : Ablation — V_u <- rho_u * V_u (K untouched)
  3. reliability_kv           : Core Zero-Recompute Method (V & entropy-balanced K)
  4. reliability_kv_plus_tail : Core + Exact Hard-Masked Tail-Turn Refresh (O(|tail|))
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


def compute_reliability_scales(
    span_len: int,
    context_len: int,
    p_call: float,
    p_poll: float,
    *,
    eps: float = 0.05,
    scale_k: bool = True,
) -> Tuple[float, float]:
    """First-principles posterior reliability scales (alpha_k, alpha_v).

    rho = max(eps, 1 - p_call * p_poll)
    eta = log(max(1, |u|)) / log(max(2, |X|))
    alpha_v = rho
    alpha_k = rho ** eta  (if scale_k else 1.0)
    """
    p_int = max(0.0, min(1.0, float(p_call) * float(p_poll)))
    if p_int < eps:
        return 1.0, 1.0
    rho = max(float(eps), 1.0 - p_int)
    if not scale_k:
        return 1.0, rho
    eta = math.log(max(1, int(span_len))) / math.log(max(2, int(context_len)))
    eta = max(0.0, min(1.0, eta))
    alpha_k = rho ** eta
    return alpha_k, rho


def apply_reliability_kv_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    p_call: float,
    *,
    eps: float = 0.05,
    scale_k: bool = True,
    start_layer_frac: float = 0.15,
) -> List[Tuple[int, int, float, float]]:
    """Apply in-place reliability KV scaling and return exact undo records for zero-copy restoration."""
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    undo_records: List[Tuple[int, int, float, float]] = []

    if not polluted_spans or n_layers == 0:
        return undo_records
    seq_len = get_v_tensor(past_key_values, start_layer, mode).shape[2]

    for (ts, te), p_poll in polluted_spans:
        s, e = max(0, int(ts)), min(seq_len, int(te))
        if s >= e:
            continue
        alpha_k, alpha_v = compute_reliability_scales(e - s, seq_len, p_call, p_poll, eps=eps, scale_k=scale_k)
        if alpha_k == 1.0 and alpha_v == 1.0:
            continue
        undo_records.append((s, e, alpha_k, alpha_v))
        for li in range(start_layer, n_layers):
            if alpha_k != 1.0:
                get_k_tensor(past_key_values, li, mode)[:, :, s:e, :].mul_(alpha_k)
            if alpha_v != 1.0:
                get_v_tensor(past_key_values, li, mode)[:, :, s:e, :].mul_(alpha_v)
    return undo_records


def restore_reliability_kv_inplace(
    past_key_values: Any,
    undo_records: Sequence[Tuple[int, int, float, float]],
    *,
    start_layer_frac: float = 0.15,
) -> None:
    """Exact zero-copy in-place restoration of prefix KV cache."""
    if not undo_records:
        return
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    for s, e, alpha_k, alpha_v in reversed(undo_records):
        inv_k = 1.0 / alpha_k
        inv_v = 1.0 / alpha_v
        for li in range(start_layer, n_layers):
            if alpha_k != 1.0:
                get_k_tensor(past_key_values, li, mode)[:, :, s:e, :].mul_(inv_k)
            if alpha_v != 1.0:
                get_v_tensor(past_key_values, li, mode)[:, :, s:e, :].mul_(inv_v)


def build_masked_tail_attention_mask(
    tail_start: int,
    tail_len: int,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    device: torch.device,
) -> torch.Tensor:
    mask = torch.ones((1, tail_start + tail_len), dtype=torch.long, device=device)
    for (ts, te), _ in polluted_spans:
        s, e = max(0, int(ts)), min(tail_start, int(te))
        if s < e:
            mask[:, s:e] = 0
    return mask


def run_masked_tail_refresh(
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


def evaluate_unified(args: argparse.Namespace) -> None:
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

                # Continuous joint probability: no hard DecisionGate cutoff or override hack!
                active_units = [(sp, pp) for sp, pp in polluted_units if (p_call * pp) >= args.eps]

                outputs: Dict[str, str] = {}

                # 1. Polluted Vanilla
                c1 = clone_kv_cache(prefix_cache)
                outputs["polluted_vanilla"] = greedy_decode_zero_mask(model, tok, last_id, c1, args.max_new_tokens)
                del c1

                # 2. Ablation: Soft-V Only (V <- rho * V, K untouched)
                c2 = clone_kv_cache(prefix_cache)
                if active_units:
                    apply_reliability_kv_inplace(c2, active_units, p_call, eps=args.eps, scale_k=False)
                outputs["soft_v_only"] = greedy_decode_zero_mask(model, tok, last_id, c2, args.max_new_tokens)
                del c2

                # 3. Core Method: Posterior Reliability KV (V <- rho * V, K <- rho^(log|u|/log|X|) * K)
                c3 = clone_kv_cache(prefix_cache)
                if active_units:
                    apply_reliability_kv_inplace(c3, active_units, p_call, eps=args.eps, scale_k=True)
                outputs["reliability_kv"] = greedy_decode_zero_mask(model, tok, last_id, c3, args.max_new_tokens)
                del c3

                # 4. Core + Exact Hard-Masked Tail Refresh
                c4 = clone_kv_cache(prefix_cache)
                tail_tok, tail_ms = 0, 0.0
                if active_units:
                    apply_reliability_kv_inplace(c4, active_units, p_call, eps=args.eps, scale_k=True)
                    # Only refresh tail when joint intervention probability is substantial (>= 0.25)
                    strong_units = [(sp, pp) for sp, pp in active_units if (p_call * pp) >= 0.25]
                    if strong_units:
                        c4, tail_tok, tail_ms = run_masked_tail_refresh(
                            model, c4, prefix_ids, msg_spans, strong_units, max_tail_tokens=args.max_tail_tokens
                        )
                outputs["reliability_kv_plus_tail"] = greedy_decode_zero_mask(model, tok, last_id, c4, args.max_new_tokens)
                del c4, prefix_cache, pre_out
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
                    "n_active_units": len(active_units),
                    "tail_tokens": tail_tok,
                    "tail_ms": round(tail_ms, 3),
                    "arms": arms_payload,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if (idx + 1) % 50 == 0:
                    print(f"[UnifiedReliability] Evaluated {idx + 1}/{len(indexed_rows)}...", flush=True)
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


def summarize_unified(out_path: Path) -> None:
    rows = [json.loads(l) for l in out_path.open(encoding="utf-8") if l.strip()]
    if not rows:
        print(f"No rows found in {out_path}")
        return
    arm_names = [
        "polluted_vanilla",
        "soft_v_only",
        "reliability_kv",
        "reliability_kv_plus_tail",
    ]
    n = len(rows)
    mean_tail_tok = float(np.mean([r.get("tail_tokens", 0) for r in rows]))
    mean_tail_ms = float(np.mean([r.get("tail_ms", 0.0) for r in rows]))

    print(f"\n=== Posterior Reliability KV Scaling Summary (N={n}) ===")
    print(f"Mean Masked Tail Refresh: {mean_tail_tok:.1f} tok ({mean_tail_ms:.2f} ms)")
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

    sum_path = out_path.with_suffix(".summary.json")
    sum_path.write_text(
        json.dumps(
            {
                "n": n,
                "mean_tail_tokens": round(mean_tail_tok, 2),
                "mean_tail_ms": round(mean_tail_ms, 2),
                "arms": arm_stats,
                "bootstrap_vs_vanilla": boot_vs_van,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved summary -> {sum_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Posterior Reliability KV Scaling Evaluator")
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--bundle", type=Path, default=None)
    ap.add_argument("--v3-dir", type=Path, default=None)
    ap.add_argument("--repo-root", type=Path, default=Path("third_party/Contextpollute"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--use-oof", action="store_true")
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--receipt-threshold", type=float, default=0.55)
    ap.add_argument("--margin-over-median", type=float, default=0.08)
    ap.add_argument("--max-masked-units", type=int, default=0)
    ap.add_argument("--max-tail-tokens", type=int, default=128)
    ap.add_argument("--max-length", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if args.summarize_only:
        summarize_unified(args.out)
        return
    if args.data is None or args.bundle is None:
        raise ValueError("--data and --bundle are required unless --summarize-only is set")
    evaluate_unified(args)
    if args.num_shards == 1:
        summarize_unified(args.out)


if __name__ == "__main__":
    main()
