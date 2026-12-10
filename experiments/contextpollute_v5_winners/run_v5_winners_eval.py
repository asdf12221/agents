#!/usr/bin/env python3
"""Focused Final Evaluator for v5 Winning K+V Modules (#14 Length-Diluted KV & #9 Anti-Query K-Repel).

Directly reuses existing `v4_method_bundle.pt` (ZERO extra Stage 0 fitting required!)
and includes explicit KV-cache cleanup to prevent OOM on Llama-3.1-8B-Instruct.

Arms evaluated side-by-side:
  1. polluted_vanilla          : Untouched baseline
  2. length_diluted_kv         : #14 Span-Length-Aware K+V Dilution (with head_weights; 80.67% Qwen3-4B OOD600)
  3. length_diluted_kv_uniform : #14 Span-Length-Aware K+V Dilution (uniform heads; zero KV calib)
  4. antiquery_k_repel         : #9  Hopfield Unilateral Key Repulsion + Soft-V (with head_weights; 80.17% OOD600)
  5. antiquery_k_repel_uniform : #9  Hopfield Unilateral Key Repulsion + Soft-V (uniform heads; zero KV calib)
  6. length_antiquery_combo    : Unified #14 log-length scaling + #9 unilateral Key repulsion + Soft-V (uniform)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_ARMS = [
    "polluted_vanilla",
    "length_diluted_kv",
    "length_diluted_kv_uniform",
    "antiquery_k_repel",
    "antiquery_k_repel_uniform",
    "length_antiquery_combo",
]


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


def _hw_view(head_weights: Optional[torch.Tensor], li: int, vt: torch.Tensor) -> torch.Tensor:
    if head_weights is None:
        return torch.ones((1, vt.shape[1], 1, 1), device=vt.device, dtype=torch.float32)
    return head_weights[li].to(device=vt.device, dtype=torch.float32).view(1, -1, 1, 1)


def _gather_clean_indices(seq_len: int, clean_spans: Sequence[Tuple[int, int]], device: torch.device) -> Optional[torch.Tensor]:
    idx: List[int] = []
    for ts, te in clean_spans:
        s, e = max(0, int(ts)), min(seq_len, int(te))
        if s < e:
            idx.extend(range(s, e))
    return torch.tensor(idx, dtype=torch.long, device=device) if idx else None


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


def apply_antiquery_k_repel_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    clean_spans: Sequence[Tuple[int, int]],
    head_weights: Optional[torch.Tensor] = None,
    *,
    gamma_k: float = 0.85,
    gamma_v: float = 0.70,
    start_layer_frac: float = 0.15,
) -> None:
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    for li in range(start_layer, n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = kt.shape[2]
        c_idx = _gather_clean_indices(seq_len, clean_spans, kt.device)
        k_clean_mean = kt[:, :, c_idx, :].float().mean(dim=2, keepdim=True) if c_idx is not None else None
        hw = _hw_view(head_weights, li, vt)
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                k_sl = kt[:, :, s:e, :].float()
                k_poll_mean = k_sl.mean(dim=2, keepdim=True)
                raw_dir = (k_poll_mean - k_clean_mean) if k_clean_mean is not None else k_poll_mean
                u_hat = F.normalize(raw_dir, p=2, dim=-1)
                dot = (k_sl * u_hat).sum(dim=-1, keepdim=True).clamp_min(0.0)
                k_new = k_sl - (gamma_k * float(prob) * hw) * dot * u_hat
                kt[:, :, s:e, :].copy_(k_new.to(kt.dtype))
                v_scales = (1.0 - gamma_v * float(prob) * hw).clamp(min=0.10).to(vt.dtype)
                vt[:, :, s:e, :].mul_(v_scales)


def apply_length_antiquery_combo_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    clean_spans: Sequence[Tuple[int, int]],
    *,
    gamma_k: float = 0.85,
    gamma_v: float = 0.85,
    ref_len: float = 16.0,
    max_ref_len: float = 256.0,
    start_layer_frac: float = 0.20,
) -> None:
    """Unified flagship: log-length-aware Hopfield unilateral Key repulsion + Soft-V (zero offline KV calib)."""
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    denom = math.log1p(max_ref_len / ref_len)
    for li in range(start_layer, n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = kt.shape[2]
        c_idx = _gather_clean_indices(seq_len, clean_spans, kt.device)
        k_clean_mean = kt[:, :, c_idx, :].float().mean(dim=2, keepdim=True) if c_idx is not None else None
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                len_factor = max(0.35, min(1.0, math.log1p(float(e - s) / ref_len) / denom))
                k_sl = kt[:, :, s:e, :].float()
                k_poll_mean = k_sl.mean(dim=2, keepdim=True)
                raw_dir = (k_poll_mean - k_clean_mean) if k_clean_mean is not None else k_poll_mean
                u_hat = F.normalize(raw_dir, p=2, dim=-1)
                dot = (k_sl * u_hat).sum(dim=-1, keepdim=True).clamp_min(0.0)
                k_new = k_sl - (gamma_k * float(prob) * len_factor) * dot * u_hat
                kt[:, :, s:e, :].copy_(k_new.to(kt.dtype))
                v_scale = max(0.10, 1.0 - gamma_v * float(prob) * len_factor)
                vt[:, :, s:e, :].mul_(v_scale)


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


def evaluate_winners(args: argparse.Namespace) -> None:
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

    selected_arms = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else list(DEFAULT_ARMS)
    if "polluted_vanilla" not in selected_arms:
        selected_arms.insert(0, "polluted_vanilla")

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
                if len(full_ids) < 8:
                    continue

                prefix_ids, last_id = full_ids[:-1], full_ids[-1]
                prefix_len = len(prefix_ids)
                oracle_span = (
                    [msg_spans[ins_s][0], min(prefix_len, msg_spans[ins_e - 1][1])]
                    if (ins_s < ins_e <= len(msg_spans))
                    else None
                )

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
                hw = src.get("head_weights")

                arms_payload: Dict[str, Any] = {}
                for arm_name in selected_arms:
                    c = clone_kv_cache(prefix_cache)
                    if active_poll and arm_name != "polluted_vanilla":
                        if arm_name == "length_diluted_kv":
                            apply_length_diluted_kv_inplace(c, active_poll, hw)
                        elif arm_name == "length_diluted_kv_uniform":
                            apply_length_diluted_kv_inplace(c, active_poll, None)
                        elif arm_name == "antiquery_k_repel":
                            apply_antiquery_k_repel_inplace(c, active_poll, clean_spans, hw)
                        elif arm_name == "antiquery_k_repel_uniform":
                            apply_antiquery_k_repel_inplace(c, active_poll, clean_spans, None)
                        elif arm_name == "length_antiquery_combo":
                            apply_length_antiquery_combo_inplace(c, active_poll, clean_spans)
                        else:
                            raise ValueError(f"Unknown arm: {arm_name}")
                    raw_text = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                    del c
                    pred = parse_action_compat(metrics_mod, raw_text)
                    ev = metrics_mod.evaluate_sample(row, pred)
                    arms_payload[arm_name] = {"raw_output": raw_text, "pred_action": pred, "eval": ev}

                del prefix_cache, pre_out
                torch.cuda.empty_cache()

                rec = {
                    "id": row.get("id"),
                    "seed_id": seed_id,
                    "oof_fold": oof_fold,
                    "decision_subtype": row.get("decision_subtype"),
                    "p_call": p_call,
                    "call_gate_open": call_gate_open,
                    "oracle_tok_span": oracle_span,
                    "pred_poll_spans": [list(sp) for sp, _ in active_poll],
                    "arms": arms_payload,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if (idx + 1) % 50 == 0:
                    print(f"[V5Winners] Evaluated {idx + 1}/{len(indexed_rows)}...", flush=True)
    finally:
        for h in handles:
            h.remove()


def summarize_jsonl(out_path: Path, v3_dir: Optional[Path]) -> None:
    if v3_dir is not None:
        sys.path.insert(0, str(v3_dir))
    from run_contextpollute_gated_eval import paired_bootstrap_ci

    records = [json.loads(l) for l in out_path.open(encoding="utf-8") if l.strip()]
    if not records:
        print("No records found.")
        return
    arms = list(records[0]["arms"].keys())

    g_tot = p_tot = hit_tot = 0
    for r in records:
        gs = r.get("oracle_tok_span")
        gset = set(range(gs[0], gs[1])) if gs and len(gs) == 2 else set()
        pset = set()
        for sp in r.get("pred_poll_spans", []):
            pset.update(range(sp[0], sp[1]))
        g_tot += len(gset)
        p_tot += len(pset)
        hit_tot += len(gset & pset)
    tok_p = hit_tot / max(p_tot, 1) * 100.0
    tok_r = hit_tot / max(g_tot, 1) * 100.0
    tok_f1 = 2 * tok_p * tok_r / max(tok_p + tok_r, 1e-6)

    print(f"\n=== v5 Winners Unified Eval Summary (N={len(records)}) ===")
    print(f"Two-Layer Fusion Span Stats: tok_P={tok_p:.2f}% | tok_R={tok_r:.2f}% | tok_F1={tok_f1:.2f}%")
    print(f"{'Arm':28s} | {'BehMac':>7s} | {'TCR':>7s} | {'OCR':>7s} | {'Dec':>7s} | {'DPR':>7s} | {'DRR':>7s}")
    print("-" * 86)

    summary_arms: Dict[str, Any] = {}
    for arm in arms:
        all_evs = [r["arms"][arm]["eval"] for r in records]
        call_evs = [e for e in all_evs if not e.get("ocr_applicable")]
        non_evs = [e for e in all_evs if e.get("ocr_applicable")]
        tcr = sum(1 for e in call_evs if e["behavior_correct"]) / max(len(call_evs), 1) * 100.0
        non_acc = sum(1 for e in non_evs if e["behavior_correct"]) / max(len(non_evs), 1) * 100.0 if non_evs else None
        beh_mac = (tcr + non_acc) / 2.0 if non_acc is not None else tcr
        ocr = sum(1 for e in non_evs if e.get("ocr_hit")) / max(len(non_evs), 1) * 100.0 if non_evs else 0.0
        dec = sum(1 for e in all_evs if e["decision_correct"]) / max(len(all_evs), 1) * 100.0
        dpr_app = [e for e in all_evs if e.get("dpr_applicable")]
        drr_app = [e for e in all_evs if e.get("drr_applicable")]
        dpr = sum(1 for e in dpr_app if e.get("dpr_hit")) / max(len(dpr_app), 1) * 100.0
        drr = sum(1 for e in drr_app if e.get("drr_hit")) / max(len(drr_app), 1) * 100.0
        summary_arms[arm] = dict(beh_mac=beh_mac, tcr=tcr, ocr=ocr, dec=dec, dpr=dpr, drr=drr)
        print(f"{arm:28s} | {beh_mac:6.2f}% | {tcr:6.2f}% | {ocr:6.2f}% | {dec:6.2f}% | {dpr:6.2f}% | {drr:6.2f}%")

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
            f"  {arm:28s}: {b['delta_pp']:+6.2f} pp  "
            f"95% CI [{b['ci95_low_pp']:+6.2f}, {b['ci95_high_pp']:+6.2f}]  "
            f"W/L=+{b['wins']}/-{b['losses']}"
        )

    out_json = out_path.with_suffix(".summary.json")
    out_json.write_text(
        json.dumps(
            {
                "n": len(records),
                "span_stats": dict(tok_P=round(tok_p, 2), tok_R=round(tok_r, 2), tok_F1=round(tok_f1, 2)),
                "arms": summary_arms,
                "bootstrap": boot_out,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved summary -> {out_json}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v5 Winners Focused Evaluator (Zero Extra Fitting)")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--bundle", type=Path, default=None, help="Existing v4_method_bundle.pt")
    p.add_argument("--arms", type=str, default="")
    p.add_argument("--use-oof", action="store_true")
    p.add_argument("--v3-dir", type=Path, default=None)
    p.add_argument("--repo-root", type=Path, default=None)
    p.add_argument("--call-threshold", type=float, default=0.50)
    p.add_argument("--receipt-threshold", type=float, default=0.55)
    p.add_argument("--margin-over-median", type=float, default=0.08)
    p.add_argument("--max-masked-units", type=int, default=0)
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
        summarize_jsonl(a.out, a.v3_dir)
    else:
        evaluate_winners(a)
        if a.num_shards == 1:
            summarize_jsonl(a.out, a.v3_dir)
