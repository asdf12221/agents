#!/usr/bin/env python3
"""ContextPollute v8 Frontier First-Principles Suite (17-Arm Evaluator: Vanilla + v5 + E1–E15).

Evaluates all 15 zero-dataset-fitting frontier operators from Batches 3, 4, and 5 side-by-side
against `polluted_vanilla` and `v5_length_diluted_kv` on the exact same prefilled KV cache:

  Baselines:
    1. polluted_vanilla            : Untouched polluted baseline
    2. v5_length_diluted_kv        : v5 length-diluted KV baseline

  Batch 3 (Exact Softmax Identity, Lossless Guard, Read-Only Query & Granularity):
    3. e1_clean_expectation_v      : E1 — Clean-Expectation V Replacement (V_P <- (1-p)V_P + p * v_bar_C)
    4. e2_entropy_rollback         : E2 — 1-Token Entropy-Increase Auto-Rollback Guard (on top of E1)
    5. e3_query_orthogonal_denoise : E3 — Query-Side Orthogonal Denoising (O(D), 100% read-only KV)
    6. e4_echo_top5_repair         : E4 — Echo-Penetration Top-5% Token Repair (sparse KV refresh)
    7. e5_subturn_intra_receipt    : E5 — Sub-Turn Intra-Receipt Denoising (token-level alpha*||V|| weighting)

  Batch 4 (Two-Phase Reversible, Intra-GQA, Zero-Detector Spotlight, Subspace & Barrier):
    8. e6_two_phase_reversible     : E6 — Two-Phase Reversible Decoding (purge routing -> restore args)
    9. e7_intra_gqa_query_steer    : E7 — Intra-GQA Query-Head Surgical Steering (read-only KV)
   10. e8_zero_det_schema_spotlight: E8 — 100% Zero-Detector Schema-Anchored Spotlight (+bias on sys+user)
   11. e9_subspace_angle_gate      : E9 — 100% Training-Free Subspace Principal-Angle & Effective-Rank Gate
   12. e10_virtual_reset_barrier   : E10 — Virtual Context-Reset Barrier (RoPE barrier + anchor V + bias)

  Batch 5 (PoE, Role Half-Life, Anisotropic Thermal, Analytical Logit-Attrib & MLP SwiGLU):
   13. e11_zero_det_poe            : E11 — 100% Zero-Detector Prior-Posterior Product-of-Experts (PoE)
   14. e12_role_memory_halflife    : E12 — 100% Zero-Detector Role-Aware Memory Half-Life (`tool` ALiBi)
   15. e13_anisotropic_thermal     : E13 — Anisotropic Thermal Smoothing (mean-preserving key variance damp)
   16. e14_analytical_logit_attrib : E14 — 100% Training-Free Zero-Backward Analytical Logit-Attribution
   17. e15_mlp_swiglu_denoise      : E15 — 100% KV-Free MLP SwiGLU Sparse Gate-Neuron Denoising

Supports preset arm groups via --arms: `all`, `batch3`, `batch4`, `batch5`, `zero_det`, or comma-list.
Explicit CUDA KV-cache cleanup after every arm & sample guarantees zero OOM on 24GB 4090s (8B models).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from v8_frontier_interventions import (
    apply_e1_clean_expectation_v_inplace,
    apply_e4_echo_top5_repair_inplace,
    apply_e5_subturn_intra_receipt_inplace,
    apply_e10_virtual_reset_barrier_inplace,
    apply_e13_anisotropic_thermal_inplace,
    apply_v5_length_diluted_kv_inplace,
    build_e8_schema_spotlight_bias_4d,
    build_e10_barrier_bias_4d,
    build_e12_role_halflife_bias_4d,
    collect_eos_ids,
    detect_polluted_units_e9_subspace_geometry,
    detect_polluted_units_e14_analytical_logit_attrib,
    greedy_decode_e2_entropy_rollback,
    greedy_decode_e3_query_orthogonal,
    greedy_decode_e6_two_phase_reversible,
    greedy_decode_e7_intra_gqa_query_steer,
    greedy_decode_e11_zero_det_poe,
    greedy_decode_e15_mlp_swiglu_denoise,
    greedy_decode_with_prefix_bias_4d,
    truncate_kv_cache_inplace,
)

ALL_ARMS: Tuple[str, ...] = (
    "polluted_vanilla",
    "v5_length_diluted_kv",
    "e1_clean_expectation_v",
    "e2_entropy_rollback",
    "e3_query_orthogonal_denoise",
    "e4_echo_top5_repair",
    "e5_subturn_intra_receipt",
    "e6_two_phase_reversible",
    "e7_intra_gqa_query_steer",
    "e8_zero_det_schema_spotlight",
    "e9_subspace_angle_gate",
    "e10_virtual_reset_barrier",
    "e11_zero_det_poe",
    "e12_role_memory_halflife",
    "e13_anisotropic_thermal",
    "e14_analytical_logit_attrib",
    "e15_mlp_swiglu_denoise",
)

ARM_PRESETS: Dict[str, Tuple[str, ...]] = {
    "all": ALL_ARMS,
    "batch3": (
        "polluted_vanilla",
        "v5_length_diluted_kv",
        "e1_clean_expectation_v",
        "e2_entropy_rollback",
        "e3_query_orthogonal_denoise",
        "e4_echo_top5_repair",
        "e5_subturn_intra_receipt",
    ),
    "batch4": (
        "polluted_vanilla",
        "v5_length_diluted_kv",
        "e6_two_phase_reversible",
        "e7_intra_gqa_query_steer",
        "e8_zero_det_schema_spotlight",
        "e9_subspace_angle_gate",
        "e10_virtual_reset_barrier",
    ),
    "batch5": (
        "polluted_vanilla",
        "v5_length_diluted_kv",
        "e11_zero_det_poe",
        "e12_role_memory_halflife",
        "e13_anisotropic_thermal",
        "e14_analytical_logit_attrib",
        "e15_mlp_swiglu_denoise",
    ),
    "zero_det": (
        "polluted_vanilla",
        "e8_zero_det_schema_spotlight",
        "e9_subspace_angle_gate",
        "e11_zero_det_poe",
        "e12_role_memory_halflife",
        "e14_analytical_logit_attrib",
    ),
}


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


def greedy_decode_plain(model: Any, tok: Any, last_token_id: int, cache: Any, max_new_tokens: int = 192) -> str:
    dev = model.device
    eos_ids = collect_eos_ids(tok)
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


def _resolve_arms(arms_arg: str) -> List[str]:
    key = (arms_arg or "all").strip().lower()
    if key in ARM_PRESETS:
        return list(ARM_PRESETS[key])
    req = [a.strip() for a in arms_arg.split(",") if a.strip()]
    unknown = [a for a in req if a not in ALL_ARMS]
    if unknown:
        raise ValueError(f"Unknown arms: {unknown}. Valid presets={list(ARM_PRESETS.keys())} or arms={ALL_ARMS}")
    return req


def evaluate_v8(args: argparse.Namespace) -> None:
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
        clone_kv_cache as _raw_clone_kv_cache,
        load_official_metrics,
        parse_action_compat,
        select_polluted_units,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer

    def _move_kv_cache_inplace(kv: Any, device: Any) -> Any:
        if hasattr(kv, "layers"):
            for layer in kv.layers:
                if getattr(layer, "keys", None) is not None:
                    layer.keys = layer.keys.to(device, non_blocking=True)
                if getattr(layer, "values", None) is not None:
                    layer.values = layer.values.to(device, non_blocking=True)
        elif hasattr(kv, "key_cache"):
            kv.key_cache = [t.to(device, non_blocking=True) for t in kv.key_cache]
            kv.value_cache = [t.to(device, non_blocking=True) for t in kv.value_cache]
        return kv

    def clone_kv_cache(kv: Any) -> Any:
        return _move_kv_cache_inplace(_raw_clone_kv_cache(kv), model.device)

    active_arms = _resolve_arms(args.arms)
    active_set = set(active_arms)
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
    rope_theta = _get_rope_theta(model)
    print(
        f"[v8_frontier] Loaded {args.model} (rope_theta={rope_theta:.1f}) | Arms={len(active_arms)} | "
        f"Shard {args.shard_idx}/{args.num_shards} (N={len(indexed_rows)})",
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
                full_ids_t = torch.tensor(full_ids, dtype=torch.long)

                # Single prefill capturing hidden states & base prefix KV cache
                buf.clear()
                capture_enabled[0] = True
                with torch.inference_mode():
                    prefill_out = model(
                        input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=model.device),
                        use_cache=True,
                        logits_to_keep=1,
                    )
                base_kv = prefill_out.past_key_values
                rcpt_h_list = [buf[li].clone() for li in rcpt_layers]
                del prefill_out

                # 1-token forward on last_token_id for exact DecisionGate / ReceiptGate query states & first-step logits
                c_q = clone_kv_cache(base_kv)
                buf.clear()
                with torch.inference_mode():
                    q_out = model(
                        input_ids=torch.tensor([[last_token_id]], dtype=torch.long, device=model.device),
                        past_key_values=c_q,
                        use_cache=False,
                        logits_to_keep=1,
                    )
                first_step_logits = q_out.logits[0, -1, :].detach().float().cpu()
                del c_q, q_out
                capture_enabled[0] = False
                hq_dec = F.normalize(buf[dec_layer][-1].float(), p=2, dim=-1)
                hq_list = [buf[li][-1].clone() for li in rcpt_layers]
                buf.clear()
                # Offload base_kv to CPU so 8B 3-cache arms (E2/E11/E15) never OOM on 24GB GPUs
                _move_kv_cache_inplace(base_kv, "cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                # Resolve fold weights (OOF for val1121, full for OOD600) aligned with v4_method_bundle.pt
                seed_id = extract_seed_id(row, fallback_idx=orig_idx)
                if args.use_oof and seed_id in bundle.get("fold_of", {}):
                    fold_id = int(bundle["fold_of"][seed_id])
                    src = bundle["folds"][fold_id]
                else:
                    src = bundle
                dec_w = src["decision_weight"]
                dec_b = float(src["decision_bias"])
                rcpt_w = src["receipt_weight"]
                rcpt_b = float(src["receipt_bias"])
                hw_mat = None if args.uniform_heads else src.get("head_weights", None)

                # Dual-Gate scoring (DecisionGate + ReceiptGate)
                p_call = float(torch.sigmoid(hq_dec @ dec_w.float() + dec_b).item())
                scored_units = score_units_two_layer(
                    poll_msgs, msg_spans, prefix_len, rcpt_h_list, hq_list, rcpt_w, rcpt_b, build_atomic_tool_turns
                )
                unit_spans_only = [sp for sp, _ in scored_units]
                if p_call >= float(args.call_threshold):
                    polluted_spans = select_polluted_units(
                        scored_units,
                        threshold=float(args.receipt_threshold),
                        margin_over_median=float(args.margin_over_median),
                        max_masked_units=int(args.max_masked_units),
                    )
                else:
                    polluted_spans = []

                # Helper to run & score any arm with strict CUDA cleanup
                arms_payload: Dict[str, Any] = {}
                diag_rec: Dict[str, Any] = {
                    "e2_rolled_back": False,
                    "e4_n_echo": 0,
                    "e6_restored_at": -1,
                    "e9_n_detected": 0,
                    "e14_n_detected": 0,
                }

                def _record_arm(name: str, raw_out: str, dt_ms: float) -> None:
                    parsed = parse_action_compat(metrics_mod, raw_out)
                    ev = metrics_mod.evaluate_sample(row, parsed)
                    arms_payload[name] = {
                        "raw": raw_out,
                        "latency_ms": round(dt_ms, 2),
                        "eval": ev,
                    }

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
                    out_txt = greedy_decode_plain(model, tok, last_token_id, c, max_new_tokens=args.max_new_tokens)
                    _record_arm("polluted_vanilla", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 2. v5_length_diluted_kv
                if "v5_length_diluted_kv" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    if polluted_spans:
                        apply_v5_length_diluted_kv_inplace(c, polluted_spans, head_weights=hw_mat)
                    out_txt = greedy_decode_plain(model, tok, last_token_id, c, max_new_tokens=args.max_new_tokens)
                    _record_arm("v5_length_diluted_kv", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 3. E1: Clean-Expectation Value Replacement
                if "e1_clean_expectation_v" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    if polluted_spans:
                        apply_e1_clean_expectation_v_inplace(c, polluted_spans, strength=args.e1_strength)
                    out_txt = greedy_decode_plain(model, tok, last_token_id, c, max_new_tokens=args.max_new_tokens)
                    _record_arm("e1_clean_expectation_v", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 4. E2: 1-Token Entropy-Increase Auto-Rollback Guard (wraps E1)
                if "e2_entropy_rollback" in active_set:
                    t0 = time.perf_counter()
                    c_orig = clone_kv_cache(base_kv)
                    if polluted_spans:
                        c_clean = clone_kv_cache(base_kv)
                        apply_e1_clean_expectation_v_inplace(c_clean, polluted_spans, strength=args.e1_strength)
                        out_txt, d2_diag = greedy_decode_e2_entropy_rollback(
                            model, tok, last_token_id, c_orig, c_clean,
                            delta_h=args.e2_delta_h, max_new_tokens=args.max_new_tokens,
                        )
                        diag_rec["e2_rolled_back"] = bool(d2_diag["rolled_back"])
                        _free(c_clean)
                    else:
                        out_txt = greedy_decode_plain(model, tok, last_token_id, c_orig, max_new_tokens=args.max_new_tokens)
                    _record_arm("e2_entropy_rollback", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free(c_orig)

                # 5. E3: Query-Side Orthogonal Denoising (Read-Only KV)
                if "e3_query_orthogonal_denoise" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    out_txt = greedy_decode_e3_query_orthogonal(
                        model, tok, last_token_id, c, polluted_spans,
                        lam=args.e3_lambda, max_new_tokens=args.max_new_tokens,
                    )
                    _record_arm("e3_query_orthogonal_denoise", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 6. E4: Echo-Penetration Top-5% Token Repair
                if "e4_echo_top5_repair" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    if polluted_spans:
                        echo_pos = apply_e4_echo_top5_repair_inplace(
                            model, full_ids_t, c, polluted_spans,
                            top_frac=args.e4_top_frac, max_tokens=args.e4_max_tokens,
                        )
                        diag_rec["e4_n_echo"] = len(echo_pos)
                    out_txt = greedy_decode_plain(model, tok, last_token_id, c, max_new_tokens=args.max_new_tokens)
                    _record_arm("e4_echo_top5_repair", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 7. E5: Sub-Turn Intra-Receipt Denoising
                if "e5_subturn_intra_receipt" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    if polluted_spans:
                        apply_e5_subturn_intra_receipt_inplace(c, polluted_spans)
                    out_txt = greedy_decode_plain(model, tok, last_token_id, c, max_new_tokens=args.max_new_tokens)
                    _record_arm("e5_subturn_intra_receipt", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 8. E6: Two-Phase Reversible Decoding
                if "e6_two_phase_reversible" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    out_txt, restored_at = greedy_decode_e6_two_phase_reversible(
                        model, tok, last_token_id, c, polluted_spans,
                        phase1_max_tokens=args.e6_phase1_tokens, max_new_tokens=args.max_new_tokens,
                    )
                    diag_rec["e6_restored_at"] = int(restored_at)
                    _record_arm("e6_two_phase_reversible", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 9. E7: Intra-GQA Query-Head Surgical Steering
                if "e7_intra_gqa_query_steer" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    out_txt = greedy_decode_e7_intra_gqa_query_steer(
                        model, tok, last_token_id, c, polluted_spans,
                        lam=args.e7_lambda, z_head_thresh=args.e7_z_head, max_new_tokens=args.max_new_tokens,
                    )
                    _record_arm("e7_intra_gqa_query_steer", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 10. E8: Zero-Detector Schema-Anchored Spotlight
                if "e8_zero_det_schema_spotlight" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    bias_e8 = build_e8_schema_spotlight_bias_4d(
                        prefix_len, poll_msgs, msg_spans,
                        beta_sys=args.e8_beta_sys, beta_usr=args.e8_beta_usr,
                        dtype=model.dtype, device=model.device,
                    )
                    out_txt = greedy_decode_with_prefix_bias_4d(
                        model, tok, last_token_id, c, bias_e8, max_new_tokens=args.max_new_tokens
                    )
                    _record_arm("e8_zero_det_schema_spotlight", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 11. E9: Subspace Principal-Angle & Effective-Rank Gate (100% Training-Free!)
                if "e9_subspace_angle_gate" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    e9_spans = detect_polluted_units_e9_subspace_geometry(
                        c, rcpt_h_list[-1], hq_list[-1], unit_spans_only,
                        layer_idx=rcpt_layers[-1], rank_r=args.e9_rank, z_threshold=args.e9_z_thresh,
                    )
                    diag_rec["e9_n_detected"] = len(e9_spans)
                    if e9_spans:
                        apply_e1_clean_expectation_v_inplace(c, e9_spans, strength=args.e1_strength)
                    out_txt = greedy_decode_plain(model, tok, last_token_id, c, max_new_tokens=args.max_new_tokens)
                    _record_arm("e9_subspace_angle_gate", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 12. E10: Virtual Context-Reset Barrier
                if "e10_virtual_reset_barrier" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    if polluted_spans:
                        apply_e10_virtual_reset_barrier_inplace(
                            c, polluted_spans,
                            delta_barrier=args.e10_delta_barrier, rope_theta=rope_theta,
                            v_blend=args.e10_v_blend,
                        )
                        bias_e10 = build_e10_barrier_bias_4d(
                            prefix_len, polluted_spans, lam_barrier=args.e10_lam_barrier,
                            dtype=model.dtype, device=model.device,
                        )
                        out_txt = greedy_decode_with_prefix_bias_4d(
                            model, tok, last_token_id, c, bias_e10, max_new_tokens=args.max_new_tokens
                        )
                    else:
                        out_txt = greedy_decode_plain(model, tok, last_token_id, c, max_new_tokens=args.max_new_tokens)
                    _record_arm("e10_virtual_reset_barrier", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 13. E11: Zero-Detector Prior-Posterior PoE Decoding
                if "e11_zero_det_poe" in active_set:
                    t0 = time.perf_counter()
                    c_post = clone_kv_cache(base_kv)
                    c_prior = clone_kv_cache(base_kv)
                    out_txt = greedy_decode_e11_zero_det_poe(
                        model, tok, last_token_id, c_post, c_prior, prefix_len, poll_msgs, msg_spans,
                        alpha_max=args.e11_alpha_max, beta_ent=args.e11_beta_ent, poe_steps=args.e11_steps,
                        max_new_tokens=args.max_new_tokens,
                    )
                    _record_arm("e11_zero_det_poe", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free(c_prior)
                    _free(c_post)

                # 14. E12: Role-Aware Memory Half-Life (`tool` role only)
                if "e12_role_memory_halflife" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    bias_e12 = build_e12_role_halflife_bias_4d(
                        prefix_len, poll_msgs, msg_spans,
                        lam_tool=args.e12_lam_tool, tau_half=args.e12_tau_half,
                        dtype=model.dtype, device=model.device,
                    )
                    out_txt = greedy_decode_with_prefix_bias_4d(
                        model, tok, last_token_id, c, bias_e12, max_new_tokens=args.max_new_tokens
                    )
                    _record_arm("e12_role_memory_halflife", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 15. E13: Anisotropic Thermal Smoothing
                if "e13_anisotropic_thermal" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    if polluted_spans:
                        apply_e13_anisotropic_thermal_inplace(
                            c, polluted_spans, eta_var=args.e13_eta_var, gamma_v=args.e13_gamma_v
                        )
                    out_txt = greedy_decode_plain(model, tok, last_token_id, c, max_new_tokens=args.max_new_tokens)
                    _record_arm("e13_anisotropic_thermal", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 16. E14: Zero-Backward Analytical Logit-Attribution (100% Training-Free!)
                if "e14_analytical_logit_attrib" in active_set:
                    t0 = time.perf_counter()
                    c = clone_kv_cache(base_kv)
                    e14_spans = detect_polluted_units_e14_analytical_logit_attrib(
                        model, c, first_step_logits, rcpt_h_list[-1], hq_list[-1],
                        unit_spans_only, top_m_layers=args.e14_top_m, z_threshold=args.e14_z_thresh,
                    )
                    diag_rec["e14_n_detected"] = len(e14_spans)
                    if e14_spans:
                        apply_e1_clean_expectation_v_inplace(c, e14_spans, strength=args.e1_strength)
                    out_txt = greedy_decode_plain(model, tok, last_token_id, c, max_new_tokens=args.max_new_tokens)
                    _record_arm("e14_analytical_logit_attrib", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free(c)

                # 17. E15: KV-Free MLP SwiGLU Sparse Gate-Neuron Denoising
                if "e15_mlp_swiglu_denoise" in active_set:
                    t0 = time.perf_counter()
                    c_orig = clone_kv_cache(base_kv)
                    c_probe = clone_kv_cache(base_kv)
                    out_txt = greedy_decode_e15_mlp_swiglu_denoise(
                        model, tok, last_token_id, c_orig, c_probe, prefix_len, polluted_spans,
                        top_k_frac=args.e15_topk_frac, damp_alpha=args.e15_damp_alpha,
                        steer_steps=args.e15_steps, max_new_tokens=args.max_new_tokens,
                    )
                    _record_arm("e15_mlp_swiglu_denoise", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free(c_probe)
                    _free(c_orig)

                # Explicit sample-level cleanup
                _free(base_kv)
                del base_kv
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                rec = {
                    "orig_idx": orig_idx,
                    "p_call": round(p_call, 4),
                    "n_polluted_spans": len(polluted_spans),
                    "diag": diag_rec,
                    "arms": arms_payload,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if (idx + 1) % 25 == 0:
                    elapsed = time.perf_counter() - t_start
                    print(f"[v8_frontier] Shard {args.shard_idx}: {idx + 1}/{len(indexed_rows)} ({elapsed:.1f}s)", flush=True)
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


def summarize_v8(out_path: Path) -> None:
    rows = [json.loads(l) for l in out_path.open(encoding="utf-8") if l.strip()]
    if not rows:
        print(f"No rows found in {out_path}")
        return
    present_arms = [a for a in ALL_ARMS if a in rows[0]["arms"]]
    n = len(rows)

    e2_rb = float(np.mean([1.0 if r.get("diag", {}).get("e2_rolled_back") else 0.0 for r in rows]) * 100.0)
    e4_ec = float(np.mean([r.get("diag", {}).get("e4_n_echo", 0) for r in rows]))
    e9_dt = float(np.mean([r.get("diag", {}).get("e9_n_detected", 0) for r in rows]))
    e14_dt = float(np.mean([r.get("diag", {}).get("e14_n_detected", 0) for r in rows]))

    print(f"\n=== ContextPollute v8 Frontier First-Principles Suite Summary (N={n}) ===")
    print(f"Diagnostics: E2 Rollback={e2_rb:.1f}% | E4 MeanEchoToks={e4_ec:.1f} | E9 DetUnits={e9_dt:.2f} | E14 DetUnits={e14_dt:.2f}")
    print(f"{'Arm':30s} | {'BehMac':>7s} | {'BehAcc':>7s} | {'TCR':>7s} | {'OCR':>7s} | {'Dec':>7s} | {'DPR':>6s} | {'DRR':>6s} | {'ms':>6s}")
    print("-" * 108)

    arm_stats: Dict[str, Any] = {}
    arm_beh_vecs: Dict[str, np.ndarray] = {}
    for arm in present_arms:
        evs = [r["arms"][arm]["eval"] for r in rows]
        lat = float(np.mean([r["arms"][arm].get("latency_ms", 0.0) for r in rows]))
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
        beh_acc = float(beh.mean() * 100.0)
        arm_stats[arm] = {
            "beh_mac": round(beh_mac, 2),
            "beh_acc": round(beh_acc, 2),
            "tcr": round(tcr, 2),
            "ocr": round(ocr, 2),
            "dec": round(dec, 2),
            "dpr": round(dpr, 2),
            "drr": round(drr, 2),
            "mean_ms": round(lat, 1),
        }
        print(
            f"{arm:30s} | {beh_mac:6.2f}% | {beh_acc:6.2f}% | {tcr:6.2f}% | {ocr:6.2f}% | "
            f"{dec:6.2f}% | {dpr:5.2f}% | {drr:5.2f}% | {lat:6.1f}"
        )

    boot_vs_van: Dict[str, Any] = {}
    if "polluted_vanilla" in arm_beh_vecs:
        print("\n--- Paired Bootstrap BehaviorAcc vs polluted_vanilla (5,000 draws) ---")
        for arm in present_arms:
            if arm == "polluted_vanilla":
                continue
            b = _paired_bootstrap(arm_beh_vecs[arm], arm_beh_vecs["polluted_vanilla"])
            boot_vs_van[arm] = b
            print(f"  {arm:30s}: {b['delta_pp']:+6.2f} pp  95% CI [{b['ci95_low_pp']:+6.2f}, {b['ci95_high_pp']:+6.2f}]  W/L=+{b['wins']}/-{b['losses']}")

    boot_vs_v5: Dict[str, Any] = {}
    if "v5_length_diluted_kv" in arm_beh_vecs:
        print("\n--- Paired Bootstrap BehaviorAcc vs v5_length_diluted_kv (5,000 draws) ---")
        for arm in present_arms:
            if arm in ("polluted_vanilla", "v5_length_diluted_kv"):
                continue
            b = _paired_bootstrap(arm_beh_vecs[arm], arm_beh_vecs["v5_length_diluted_kv"])
            boot_vs_v5[arm] = b
            print(f"  {arm:30s}: {b['delta_pp']:+6.2f} pp  95% CI [{b['ci95_low_pp']:+6.2f}, {b['ci95_high_pp']:+6.2f}]  W/L=+{b['wins']}/-{b['losses']}")

    sum_path = out_path.with_suffix(".summary.json")
    sum_path.write_text(
        json.dumps(
            {
                "n": n,
                "diagnostics": {
                    "e2_rollback_pct": round(e2_rb, 2),
                    "e4_mean_echo_tokens": round(e4_ec, 2),
                    "e9_mean_detected_units": round(e9_dt, 3),
                    "e14_mean_detected_units": round(e14_dt, 3),
                },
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
    ap = argparse.ArgumentParser(description="ContextPollute v8 Frontier First-Principles Suite Evaluator")
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--bundle", type=Path, default=None)
    ap.add_argument("--v3-dir", type=Path, default=None)
    ap.add_argument("--repo-root", type=Path, default=Path("third_party/Contextpollute"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", type=str, default="all", help="Preset (all|batch3|batch4|batch5|zero_det) or comma-list")
    ap.add_argument("--use-oof", action="store_true")
    ap.add_argument("--uniform-heads", action="store_true")
    ap.add_argument("--call-threshold", type=float, default=0.50)
    ap.add_argument("--receipt-threshold", type=float, default=0.55)
    ap.add_argument("--margin-over-median", type=float, default=0.08)
    ap.add_argument("--max-masked-units", type=int, default=0)
    # Operator hyperparameters (all principled, fixed defaults — zero dataset fitting)
    ap.add_argument("--e1-strength", type=float, default=1.0)
    ap.add_argument("--e2-delta-h", type=float, default=0.05)
    ap.add_argument("--e3-lambda", type=float, default=0.85)
    ap.add_argument("--e4-top-frac", type=float, default=0.05)
    ap.add_argument("--e4-max-tokens", type=int, default=32)
    ap.add_argument("--e6-phase1-tokens", type=int, default=24)
    ap.add_argument("--e7-lambda", type=float, default=0.90)
    ap.add_argument("--e7-z-head", type=float, default=0.50)
    ap.add_argument("--e8-beta-sys", type=float, default=0.25)
    ap.add_argument("--e8-beta-usr", type=float, default=0.45)
    ap.add_argument("--e9-rank", type=int, default=2)
    ap.add_argument("--e9-z-thresh", type=float, default=0.85)
    ap.add_argument("--e10-delta-barrier", type=float, default=-8192.0)
    ap.add_argument("--e10-v-blend", type=float, default=0.65)
    ap.add_argument("--e10-lam-barrier", type=float, default=1.50)
    ap.add_argument("--e11-alpha-max", type=float, default=0.65)
    ap.add_argument("--e11-beta-ent", type=float, default=2.0)
    ap.add_argument("--e11-steps", type=int, default=16)
    ap.add_argument("--e12-lam-tool", type=float, default=2.0)
    ap.add_argument("--e12-tau-half", type=float, default=256.0)
    ap.add_argument("--e13-eta-var", type=float, default=0.85)
    ap.add_argument("--e13-gamma-v", type=float, default=0.70)
    ap.add_argument("--e14-top-m", type=int, default=6)
    ap.add_argument("--e14-z-thresh", type=float, default=0.85)
    ap.add_argument("--e15-topk-frac", type=float, default=0.03)
    ap.add_argument("--e15-damp-alpha", type=float, default=0.75)
    ap.add_argument("--e15-steps", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if args.summarize_only:
        summarize_v8(args.out)
        return
    if args.data is None or args.bundle is None:
        raise ValueError("--data and --bundle are required unless --summarize-only is set")
    evaluate_v8(args)
    if args.num_shards == 1:
        summarize_v8(args.out)


if __name__ == "__main__":
    main()
