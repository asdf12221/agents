#!/usr/bin/env python3
"""ContextPollute v7 First-Principles Elegant Optimization Suite (12-Arm Evaluator).

Evaluates all 10 runtime-intervention directions (D1, D2, D4, D5, D6, D7, D8, D9, D10, D11)
side-by-side against `polluted_vanilla` and `v5_length_diluted_kv` on the exact same prefilled
KV cache (Direction 3 `fit_d3_listwise_gate.py` is trained & benchmarked standalone):

   1. polluted_vanilla          : Untouched polluted baseline
   2. v5_length_diluted_kv      : v5 length-diluted KV baseline
   3. d1_attn_self_routing      : D1 — Online attention-guided self-routing heads (zero offline calibration)
   4. d2_bayesian_log_prior     : D2 — Bayesian log-prior additive attention bias (zero KV mutation)
   5. d4_counterfactual_kv_cfg  : D4 — Counterfactual KV-CFG decoding on first-K decision tokens
   6. d5_rope_time_shift        : D5 — Norm-preserving RoPE virtual time-shift R(-Delta * p)
   7. d6_online_topk_v_erasure  : D6 — Online 3-step power-iteration top-k V subspace erasure
   8. d7_entropy_gated          : D7 — First-token predictive entropy adaptive gating
   9. d8_sink_redirection       : D8 — Attention-sink convex V redirection toward V_BOS
  10. d9_residual_influence_sub : D9 — First-order residual-stream causal influence subtraction (zero KV mutation)
  11. d10_toolname_disagreement : D10 — Tool-name disagreement trigger (near-zero regression guard)
  12. d11_zero_data_physical    : D11 — 100% training-free physical gate z(AttnMass)-z(CosSim) + D1 self-routing

Explicit CUDA KV-cache cleanup after every arm & sample guarantees zero OOM on Llama-3.1-8B.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from v7_elegant_interventions import (
    apply_d1_self_routing_kv_inplace,
    apply_d5_rope_time_shift_inplace,
    apply_d6_online_topk_v_erasure_inplace,
    apply_d7_entropy_gated_kv_inplace,
    apply_d8_sink_redirection_inplace,
    apply_v5_length_diluted_kv_inplace,
    detect_polluted_units_d11_zero_data,
    greedy_decode_d2_log_prior,
    greedy_decode_d4_counterfactual_cfg,
    greedy_decode_d9_residual_influence_sub,
    select_d10_disagreement_output,
)

ALL_ARMS: Tuple[str, ...] = (
    "polluted_vanilla",
    "v5_length_diluted_kv",
    "d1_attn_self_routing",
    "d2_bayesian_log_prior",
    "d4_counterfactual_kv_cfg",
    "d5_rope_time_shift",
    "d6_online_topk_v_erasure",
    "d7_entropy_gated",
    "d8_sink_redirection",
    "d9_residual_influence_sub",
    "d10_toolname_disagreement",
    "d11_zero_data_physical",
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


def _resolve_arms(arms_arg: str) -> List[str]:
    if not arms_arg or arms_arg.strip().lower() == "all":
        return list(ALL_ARMS)
    req = [a.strip() for a in arms_arg.split(",") if a.strip()]
    unknown = [a for a in req if a not in ALL_ARMS]
    if unknown:
        raise ValueError(f"Unknown arms: {unknown}. Valid arms: {ALL_ARMS}")
    # Ensure polluted_vanilla and v5_length_diluted_kv are present if d10 is requested
    if "d10_toolname_disagreement" in req:
        for dep in ("polluted_vanilla", "v5_length_diluted_kv"):
            if dep not in req:
                req.insert(0, dep)
    return req


def evaluate_v7(args: argparse.Namespace) -> None:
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
    print(f"[v7_elegant] Loaded {args.model} (rope_theta={rope_theta:.1f}) | Arms={len(active_arms)} | Shard {args.shard_idx}/{args.num_shards} (N={len(indexed_rows)})", flush=True)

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
                    q_out = model(
                        input_ids=torch.tensor([[last_id]], dtype=torch.long, device=model.device),
                        past_key_values=c_q,
                        use_cache=False,
                        logits_to_keep=1,
                    )
                first_token_logits = q_out.logits[0, -1, :].detach().cpu()
                del c_q, q_out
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

                gate_open = p_call >= args.call_threshold
                active_poll = polluted_units if gate_open else []
                hw = None if args.uniform_heads else src.get("head_weights")

                outputs: Dict[str, str] = {}
                d7_h0, d7_factor = 0.0, 1.0
                d11_n_detected = 0

                # 1. Polluted Vanilla
                if "polluted_vanilla" in active_set:
                    c = clone_kv_cache(prefix_cache)
                    outputs["polluted_vanilla"] = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                    del c

                # 2. v5 Length-Diluted KV (baseline)
                if "v5_length_diluted_kv" in active_set:
                    c = clone_kv_cache(prefix_cache)
                    if active_poll:
                        apply_v5_length_diluted_kv_inplace(c, active_poll, hw)
                    outputs["v5_length_diluted_kv"] = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                    del c

                # 3. D1: Attention-Guided Self-Routing Head Weights (zero offline calibration)
                if "d1_attn_self_routing" in active_set:
                    c = clone_kv_cache(prefix_cache)
                    if active_poll:
                        apply_d1_self_routing_kv_inplace(c, active_poll)
                    outputs["d1_attn_self_routing"] = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                    del c

                # 4. D2: Bayesian Log-Prior Attention Bias (zero KV mutation)
                if "d2_bayesian_log_prior" in active_set:
                    c = clone_kv_cache(prefix_cache)
                    if active_poll:
                        outputs["d2_bayesian_log_prior"] = greedy_decode_d2_log_prior(
                            model, tok, last_id, c, prefix_len, active_poll,
                            eps=args.d2_eps, max_new_tokens=args.max_new_tokens,
                        )
                    else:
                        outputs["d2_bayesian_log_prior"] = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                    del c

                # 5. D4: Counterfactual KV-CFG Decoding (first-K tokens)
                if "d4_counterfactual_kv_cfg" in active_set:
                    c_clean = clone_kv_cache(prefix_cache)
                    if active_poll:
                        apply_v5_length_diluted_kv_inplace(c_clean, active_poll, hw)
                        c_orig = clone_kv_cache(prefix_cache)
                        outputs["d4_counterfactual_kv_cfg"] = greedy_decode_d4_counterfactual_cfg(
                            model, tok, last_id, c_orig, c_clean,
                            gamma=args.d4_gamma, cfg_steps=args.d4_cfg_steps, max_new_tokens=args.max_new_tokens,
                        )
                        del c_orig
                    else:
                        outputs["d4_counterfactual_kv_cfg"] = greedy_decode_zero_mask(model, tok, last_id, c_clean, args.max_new_tokens)
                    del c_clean

                # 6. D5: RoPE Virtual Time-Shift (norm-preserving orthogonal rotation)
                if "d5_rope_time_shift" in active_set:
                    c = clone_kv_cache(prefix_cache)
                    if active_poll:
                        apply_d5_rope_time_shift_inplace(
                            c, active_poll, delta_pos=args.d5_delta_pos, rope_theta=rope_theta
                        )
                    outputs["d5_rope_time_shift"] = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                    del c

                # 7. D6: Online Top-k Value Subspace Erasure
                if "d6_online_topk_v_erasure" in active_set:
                    c = clone_kv_cache(prefix_cache)
                    if active_poll:
                        apply_d6_online_topk_v_erasure_inplace(c, active_poll, rank_k=args.d6_rank_k)
                    outputs["d6_online_topk_v_erasure"] = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                    del c

                # 8. D7: First-Token Predictive Entropy Adaptive Gating
                if "d7_entropy_gated" in active_set:
                    c = clone_kv_cache(prefix_cache)
                    if active_poll:
                        d7_h0, d7_factor = apply_d7_entropy_gated_kv_inplace(
                            c, active_poll, first_token_logits, head_weights=hw,
                            h_ref=args.d7_h_ref, beta=args.d7_beta,
                        )
                    outputs["d7_entropy_gated"] = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                    del c

                # 9. D8: Attention-Sink Value Redirection (convex interpolation to V_BOS)
                if "d8_sink_redirection" in active_set:
                    c = clone_kv_cache(prefix_cache)
                    if active_poll:
                        apply_d8_sink_redirection_inplace(c, active_poll, eps=args.d8_eps)
                    outputs["d8_sink_redirection"] = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                    del c

                # 10. D9: First-Order Residual-Stream Causal Influence Subtraction (zero KV mutation)
                if "d9_residual_influence_sub" in active_set:
                    c = clone_kv_cache(prefix_cache)
                    if active_poll:
                        outputs["d9_residual_influence_sub"] = greedy_decode_d9_residual_influence_sub(
                            model, tok, last_id, c, active_poll, get_decoder_layers,
                            alpha_sub=args.d9_alpha_sub, max_new_tokens=args.max_new_tokens,
                        )
                    else:
                        outputs["d9_residual_influence_sub"] = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                    del c

                # 11. D10: Tool-Name Disagreement Trigger (zero extra forward passes)
                if "d10_toolname_disagreement" in active_set:
                    outputs["d10_toolname_disagreement"] = select_d10_disagreement_output(
                        outputs["polluted_vanilla"], outputs["v5_length_diluted_kv"]
                    )

                # 12. D11: 100% Training-Free Zero-Data Physical Gate + D1 Self-Routing
                if "d11_zero_data_physical" in active_set:
                    c = clone_kv_cache(prefix_cache)
                    all_unit_spans = [sp for sp, _ in scored_units]
                    d11_poll = detect_polluted_units_d11_zero_data(
                        c,
                        rcpt_prefix_h_list[-1],
                        hq_rcpt_list[-1],
                        all_unit_spans,
                        layer_idx=rcpt_layers[-1],
                        z_threshold=args.d11_z_threshold,
                    )
                    d11_n_detected = len(d11_poll)
                    if d11_poll:
                        apply_d1_self_routing_kv_inplace(c, d11_poll)
                    outputs["d11_zero_data_physical"] = greedy_decode_zero_mask(model, tok, last_id, c, args.max_new_tokens)
                    del c

                del prefix_cache, pre_out, first_token_logits
                torch.cuda.empty_cache()

                arms_payload = {}
                for arm_name in active_arms:
                    raw_text = outputs[arm_name]
                    pred = parse_action_compat(metrics_mod, raw_text)
                    ev = metrics_mod.evaluate_sample(row, pred)
                    arms_payload[arm_name] = {"raw_output": raw_text, "pred_action": pred, "eval": ev}

                rec = {
                    "id": row.get("id"),
                    "seed_id": seed_id,
                    "oof_fold": oof_fold,
                    "p_call": round(p_call, 4),
                    "n_polluted_probe": len(active_poll),
                    "d7_h0": round(d7_h0, 4),
                    "d7_factor": round(d7_factor, 4),
                    "d11_n_detected": d11_n_detected,
                    "arms": arms_payload,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if (idx + 1) % 25 == 0:
                    elapsed = time.perf_counter() - t_start
                    print(f"[v7_elegant] Shard {args.shard_idx}: {idx + 1}/{len(indexed_rows)} ({elapsed:.1f}s)", flush=True)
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


def summarize_v7(out_path: Path) -> None:
    rows = [json.loads(l) for l in out_path.open(encoding="utf-8") if l.strip()]
    if not rows:
        print(f"No rows found in {out_path}")
        return
    present_arms = [a for a in ALL_ARMS if a in rows[0]["arms"]]
    n = len(rows)
    mean_d7_h0 = float(np.mean([r.get("d7_h0", 0.0) for r in rows]))
    mean_d11 = float(np.mean([r.get("d11_n_detected", 0) for r in rows]))

    print(f"\n=== ContextPollute v7 Elegant First-Principles Suite Summary (N={n}) ===")
    print(f"Mean D7 Entropy H0={mean_d7_h0:.3f} | Mean D11 Zero-Data Detected Units={mean_d11:.2f}")
    print(f"{'Arm':28s} | {'BehMac':>7s} | {'BehAcc':>7s} | {'TCR':>7s} | {'OCR':>7s} | {'Dec':>7s} | {'DPR':>6s} | {'DRR':>6s}")
    print("-" * 98)

    arm_stats: Dict[str, Any] = {}
    arm_beh_vecs: Dict[str, np.ndarray] = {}
    for arm in present_arms:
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
        beh_acc = float(beh.mean() * 100.0)
        arm_stats[arm] = {
            "beh_mac": round(beh_mac, 2),
            "beh_acc": round(beh_acc, 2),
            "tcr": round(tcr, 2),
            "ocr": round(ocr, 2),
            "dec": round(dec, 2),
            "dpr": round(dpr, 2),
            "drr": round(drr, 2),
        }
        print(f"{arm:28s} | {beh_mac:6.2f}% | {beh_acc:6.2f}% | {tcr:6.2f}% | {ocr:6.2f}% | {dec:6.2f}% | {dpr:5.2f}% | {drr:5.2f}%")

    boot_vs_van: Dict[str, Any] = {}
    if "polluted_vanilla" in arm_beh_vecs:
        print("\n--- Paired Bootstrap BehaviorAcc vs polluted_vanilla (5,000 draws) ---")
        for arm in present_arms:
            if arm == "polluted_vanilla":
                continue
            b = _paired_bootstrap(arm_beh_vecs[arm], arm_beh_vecs["polluted_vanilla"])
            boot_vs_van[arm] = b
            print(f"  {arm:28s}: {b['delta_pp']:+6.2f} pp  95% CI [{b['ci95_low_pp']:+6.2f}, {b['ci95_high_pp']:+6.2f}]  W/L=+{b['wins']}/-{b['losses']}")

    boot_vs_v5: Dict[str, Any] = {}
    if "v5_length_diluted_kv" in arm_beh_vecs:
        print("\n--- Paired Bootstrap BehaviorAcc vs v5_length_diluted_kv (5,000 draws) ---")
        for arm in present_arms:
            if arm in ("polluted_vanilla", "v5_length_diluted_kv"):
                continue
            b = _paired_bootstrap(arm_beh_vecs[arm], arm_beh_vecs["v5_length_diluted_kv"])
            boot_vs_v5[arm] = b
            print(f"  {arm:28s}: {b['delta_pp']:+6.2f} pp  95% CI [{b['ci95_low_pp']:+6.2f}, {b['ci95_high_pp']:+6.2f}]  W/L=+{b['wins']}/-{b['losses']}")

    sum_path = out_path.with_suffix(".summary.json")
    sum_path.write_text(
        json.dumps(
            {
                "n": n,
                "mean_d7_h0": round(mean_d7_h0, 4),
                "mean_d11_detected": round(mean_d11, 3),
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
    ap = argparse.ArgumentParser(description="ContextPollute v7 First-Principles Elegant Suite Evaluator")
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--bundle", type=Path, default=None)
    ap.add_argument("--v3-dir", type=Path, default=None)
    ap.add_argument("--repo-root", type=Path, default=Path("third_party/Contextpollute"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", type=str, default="all", help="Comma-separated subset of arms or 'all'")
    ap.add_argument("--use-oof", action="store_true")
    ap.add_argument("--uniform-heads", action="store_true")
    ap.add_argument("--call-threshold", type=float, default=0.50)
    ap.add_argument("--receipt-threshold", type=float, default=0.55)
    ap.add_argument("--margin-over-median", type=float, default=0.08)
    ap.add_argument("--max-masked-units", type=int, default=0)
    ap.add_argument("--d2-eps", type=float, default=0.05)
    ap.add_argument("--d4-gamma", type=float, default=0.50)
    ap.add_argument("--d4-cfg-steps", type=int, default=16)
    ap.add_argument("--d5-delta-pos", type=float, default=-4096.0)
    ap.add_argument("--d6-rank-k", type=int, default=2)
    ap.add_argument("--d7-h-ref", type=float, default=0.35)
    ap.add_argument("--d7-beta", type=float, default=4.0)
    ap.add_argument("--d8-eps", type=float, default=0.05)
    ap.add_argument("--d9-alpha-sub", type=float, default=0.85)
    ap.add_argument("--d11-z-threshold", type=float, default=1.0)
    ap.add_argument("--max-length", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if args.summarize_only:
        summarize_v7(args.out)
        return
    if args.data is None or args.bundle is None:
        raise ValueError("--data and --bundle are required unless --summarize-only is set")
    evaluate_v7(args)
    if args.num_shards == 1:
        summarize_v7(args.out)


if __name__ == "__main__":
    main()
