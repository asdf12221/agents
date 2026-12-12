#!/usr/bin/env python3
"""RoPE Mechanistic Dissection Part 3: Experiments 11–16 (Geometry, Isometry, Phase Diagram, Decoding & Circuits).

Experiments implemented (strictly zero-leakage using frozen D3 gate):
  - Exp 11: Dual-Space Relative-Position Shift (Non-Polluted Keys + Query += +4096) vs Standard D5 (-4096) vs Clamp-to-0
  - Exp 12: Isometry Ablation: D5 (-4096) vs Global 180-deg Flip (-k) vs Key Norm Shrink vs Isotropic Ortho vs Value Shrink
            evaluated on both TP polluted spans & FP random clean spans (+ negative-dot-product sign-flip audit)
  - Exp 13: Continuous Soft-Gate Geometry Sweep p in [0.0, 1.0] (step 0.1) on TP polluted vs FP random clean spans
  - Exp 14: 2D Phase Diagram (Query-Polluted Semantic Similarity rho_bin x Delta) for D5 vs D5+D2
  - Exp 15: Autoregressive Step-K Reversal (K in {1, 4, 8, 16, 32, inf}) testing Early Trajectory Bifurcation
  - Exp 16: Functional Circuit Decomposition (Induction/Copy Heads vs Global Semantic Heads) at +-4096
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from rope_mech_ops import (
    apply_dual_shift_non_polluted_inplace,
    apply_non_isometric_control_inplace,
    apply_rope_shift_selective_inplace,
    capture_query_states_per_layer,
    clone_kv_to_device,
    compute_attn_stats,
    free_kv,
    get_inv_freq,
    get_k_tensor,
    greedy_decode_shifted_pos,
    greedy_decode_with_step_k_reversal,
    iter_kv_layers,
    offload_kv_to_cpu,
    probe_induction_head_scores,
    sample_random_clean_spans,
)


def _spans_to_mask(prefix_len: int, spans: List[Tuple[Tuple[int, int], float]]) -> torch.Tensor:
    m = torch.zeros((prefix_len,), dtype=torch.bool)
    for (s, e), _ in spans:
        s0, e0 = max(0, int(s)), min(prefix_len, int(e))
        if s0 < e0:
            m[s0:e0] = True
    return m


def _eval_correct(ev: Dict[str, Any]) -> bool:
    for k in ("behavior_correct", "strict_correct", "exact_match", "is_correct", "correct", "pass"):
        if k in ev:
            return bool(ev[k])
    return bool(ev.get("score", 0.0) >= 0.999)


def run_part3(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    sys.path.insert(0, str(Path(args.aligned_dir).resolve()))
    sys.path.insert(0, str(Path(args.v9_dir).resolve()))

    from run_contextpollute_dual_gate_probe import compute_message_token_spans, get_decoder_layers, get_pre_mlp_module
    from run_contextpollute_gated_eval import build_atomic_tool_turns, clone_kv_cache, load_official_metrics, parse_action_compat
    from aligned_baselines import get_rope_theta
    from d3_rope_unified import (
        build_d2_log_prior_bias_4d,
        greedy_decode_plain,
        greedy_decode_with_bias,
        load_d3_gate_bundle,
        score_units_d3,
        select_d3_units,
    )

    active_exps = {int(x.strip()) for x in args.exps.split(",") if x.strip()}
    metrics_mod = load_official_metrics(Path(args.repo_root))
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    d3_bundle = load_d3_gate_bundle(args.d3_ckpt)

    dec_layer = int(bundle.get("decision_layer", bundle.get("dec_layer")))
    d3_rcpt_layers = [int(x) for x in d3_bundle["rcpt_layers"]]
    hook_layers = sorted(set([dec_layer] + d3_rcpt_layers))

    rows = [json.loads(l) for l in Path(args.data).open(encoding="utf-8") if l.strip()]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    shard_rows = [r for i, r in enumerate(rows) if (i % args.num_shards) == args.shard_idx]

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
    n_layers = len(dec_layers)
    rope_theta = get_rope_theta(model)
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads))
    inv_freq = get_inv_freq(head_dim, rope_theta, model=model)
    l0 = int(n_layers * args.start_layer_frac)

    # Precompute Exp 16 Induction/Copy vs Semantic Head Masks ONCE per shard
    circuit_info = None
    if 16 in active_exps:
        circuit_info = probe_induction_head_scores(model, dec_layers, inv_freq)
        print(f"[Exp 16] Probed Induction Heads: top20_thresh={circuit_info['top20_threshold']:.4f}", flush=True)

    probe_buf: Dict[int, torch.Tensor] = {}
    cap_probe = [False]
    handles = []
    for li in hook_layers:
        mod = get_pre_mlp_module(dec_layers[li])
        def _mk(idx: int):
            def _h(_m, inp):
                if cap_probe[0] and inp:
                    probe_buf[idx] = inp[0][0].detach().to(torch.float32).cpu()
            return _h
        handles.append(mod.register_forward_pre_hook(_mk(li)))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0_all = time.perf_counter()

    try:
        with out_path.open("w", encoding="utf-8") as fout:
            for local_i, row in enumerate(shard_rows):
                poll_msgs = row["polluted_context"]
                tools = row.get("current_tools") or row.get("tools") or None
                full_ids, msg_spans = compute_message_token_spans(tok, poll_msgs, tools, max_length=args.max_length)
                if len(full_ids) < 16:
                    continue
                prefix_ids, last_id = full_ids[:-1], full_ids[-1]
                prefix_len = len(prefix_ids)

                probe_buf.clear()
                cap_probe[0] = True
                with torch.inference_mode():
                    pre_out = model(input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev), use_cache=True, logits_to_keep=1)
                prefix_cache = pre_out.past_key_values
                d3_prefix_h = [probe_buf[li].clone() for li in d3_rcpt_layers]

                c_q = clone_kv_cache(prefix_cache)
                probe_buf.clear()
                with torch.inference_mode():
                    model(input_ids=torch.tensor([[last_id]], dtype=torch.long, device=dev), past_key_values=c_q, use_cache=False, logits_to_keep=1)
                free_kv(c_q)
                cap_probe[0] = False

                hq_dec = F.normalize(probe_buf[dec_layer][-1], p=2, dim=-1)
                hq_d3 = [probe_buf[li][-1].clone() for li in d3_rcpt_layers]
                probe_buf.clear()
                if args.offload_base_kv:
                    prefix_cache = offload_kv_to_cpu(prefix_cache)

                p_call = float(torch.sigmoid(hq_dec @ bundle["decision_weight"].float() + float(bundle["decision_bias"])).item())
                d3_scored = score_units_d3(poll_msgs, msg_spans, prefix_len, d3_prefix_h, d3_bundle["full_gate"], build_atomic_tool_turns, hq_list=hq_d3)
                d3_poll = select_d3_units(d3_scored, threshold=float(args.d3_threshold), max_units=0)
                active_poll = d3_poll if (p_call >= args.call_threshold) else []
                if not active_poll:
                    continue

                poll_mask = _spans_to_mask(prefix_len, active_poll)
                rand_clean_spans = sample_random_clean_spans(prefix_len, active_poll, seed=1000 + local_i)
                rand_clean_mask = _spans_to_mask(prefix_len, rand_clean_spans)
                q_by_layer = capture_query_states_per_layer(model, dec_layers, last_id, prefix_cache, prefix_len, inv_freq, clone_kv_cache)
                _, kv_mode = iter_kv_layers(prefix_cache)

                # Semantic similarity rho between query hidden state and polluted span mean hidden state (Exp 14)
                h_poll_mean = torch.cat([F.normalize(d3_prefix_h[i][poll_mask].float().mean(dim=0), p=2, dim=-1) for i in range(len(d3_rcpt_layers))], dim=-1)
                h_q_cat = torch.cat([F.normalize(hq_d3[i].float(), p=2, dim=-1) for i in range(len(d3_rcpt_layers))], dim=-1)
                rho_sem = float(F.cosine_similarity(h_q_cat.unsqueeze(0), h_poll_mean.unsqueeze(0)).item())

                rec: Dict[str, Any] = {
                    "sample_idx": local_i,
                    "id": row.get("id", f"s{local_i}"),
                    "prefix_len": prefix_len,
                    "rho_sem": round(rho_sem, 4),
                    "exps": {},
                }

                def _grade_txt(raw: str) -> bool:
                    return _eval_correct(metrics_mod.evaluate_sample(row, parse_action_compat(metrics_mod, raw)))

                def _decode_ok(kv_obj: Any) -> bool:
                    return _grade_txt(greedy_decode_plain(model, tok, last_id, kv_obj, max_new_tokens=args.max_new_tokens))

                # -------------------------------------------------------------
                # Exp 11: Dual-Space Shift vs Standard D5 vs Clamp-to-0
                # -------------------------------------------------------------
                if 11 in active_exps:
                    exp11_res: Dict[str, Any] = {}
                    # (a) Standard D5 all layers (hard prob=1 for exact comparison with dual shift)
                    c_std = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                    apply_rope_shift_selective_inplace(c_std, active_poll, delta_pos=-4096.0, inv_freq=inv_freq, start_layer=0, use_soft_prob=False)
                    ap_std = float(np.mean([float(compute_attn_stats(q_by_layer[li], get_k_tensor(c_std, li, kv_mode), poll_mask)["poll_mass_per_head"].mean().item()) for li in range(l0, n_layers)]))
                    exp11_res["std_d5_all_layers"] = {"a_poll": round(ap_std, 6), "correct": _decode_ok(c_std)}
                    free_kv(c_std)

                    # (b) Exact Relative-Position Dual Shift (Non-Polluted Keys + Decoding Queries += +4096)
                    c_dual = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                    apply_dual_shift_non_polluted_inplace(c_dual, active_poll, delta_pos=4096.0, inv_freq=inv_freq, start_layer=0)
                    q_dual = capture_query_states_per_layer(model, dec_layers, last_id, c_dual, prefix_len, inv_freq, clone_kv_cache, position_override=prefix_len + 4096)
                    ap_dual = float(np.mean([float(compute_attn_stats(q_dual[li], get_k_tensor(c_dual, li, kv_mode), poll_mask)["poll_mass_per_head"].mean().item()) for li in range(l0, n_layers)]))
                    raw_dual = greedy_decode_shifted_pos(model, tok, last_id, c_dual, start_pos=prefix_len + 4096, max_new_tokens=args.max_new_tokens)
                    exp11_res["dual_shift_clean_and_q"] = {"a_poll": round(ap_dual, 6), "correct": _grade_txt(raw_dual), "a_poll_abs_diff": round(abs(ap_std - ap_dual), 6)}
                    free_kv(c_dual)

                    # (c) Clamp-to-0 Control (Delta = -t_k)
                    c_zero = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                    apply_rope_shift_selective_inplace(c_zero, active_poll, inv_freq=inv_freq, start_layer_frac=args.start_layer_frac, use_soft_prob=False, clamp_to_zero=True)
                    ap_zero = float(np.mean([float(compute_attn_stats(q_by_layer[li], get_k_tensor(c_zero, li, kv_mode), poll_mask)["poll_mass_per_head"].mean().item()) for li in range(l0, n_layers)]))
                    exp11_res["clamp_to_pos0"] = {"a_poll": round(ap_zero, 6), "correct": _decode_ok(c_zero)}
                    free_kv(c_zero)
                    rec["exps"]["exp11_dual_and_clamp0"] = exp11_res

                # -------------------------------------------------------------
                # Exp 12: Isometry Ablation (-k, norm shrink, isotropic ortho, V shrink)
                # -------------------------------------------------------------
                if 12 in active_exps:
                    exp12_res: Dict[str, Any] = {}
                    # Pre-rotation logits on polluted tokens for sign-flip audit
                    ref_neg_masks = {}
                    for li in range(l0, n_layers):
                        st0 = compute_attn_stats(q_by_layer[li], get_k_tensor(prefix_cache, li, kv_mode), poll_mask)
                        ref_neg_masks[li] = st0["logits"][:, poll_mask] < 0.0

                    controls = [
                        ("d5_neg4096", "d5", 1.0),
                        ("flip_180_neg_k", "flip_180", 1.0),
                        ("key_norm_shrink_0.5", "key_norm_shrink", 0.5),
                        ("isotropic_ortho_Q", "isotropic_ortho", 1.0),
                        ("value_shrink_0.2", "value_shrink", 0.2),
                    ]
                    for cname, cmode, gamma in controls:
                        # (1) Applied to TP polluted spans
                        c = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                        if cmode == "d5":
                            apply_rope_shift_selective_inplace(c, active_poll, delta_pos=-4096.0, inv_freq=inv_freq, start_layer_frac=args.start_layer_frac)
                        else:
                            apply_non_isometric_control_inplace(c, active_poll, mode_name=cmode, gamma=gamma, start_layer_frac=args.start_layer_frac, seed=42 + local_i)

                        ap_vals, flip_rates = [], []
                        for li in range(l0, n_layers):
                            st_c = compute_attn_stats(q_by_layer[li], get_k_tensor(c, li, kv_mode), poll_mask)
                            ap_vals.append(float(st_c["poll_mass_per_head"].mean().item()))
                            neg_m = ref_neg_masks[li]
                            if bool(neg_m.any()):
                                flipped = (st_c["logits"][:, poll_mask][neg_m] > 0.0).float().mean().item()
                                flip_rates.append(float(flipped))
                        ok_tp = _decode_ok(c)
                        free_kv(c)

                        # (2) Applied to FP random clean spans (damage test)
                        ok_fp = None
                        if rand_clean_spans:
                            c_fp = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                            if cmode == "d5":
                                apply_rope_shift_selective_inplace(c_fp, rand_clean_spans, delta_pos=-4096.0, inv_freq=inv_freq, start_layer_frac=args.start_layer_frac)
                            else:
                                apply_non_isometric_control_inplace(c_fp, rand_clean_spans, mode_name=cmode, gamma=gamma, start_layer_frac=args.start_layer_frac, seed=99 + local_i)
                            ok_fp = _decode_ok(c_fp)
                            free_kv(c_fp)

                        exp12_res[cname] = {
                            "tp_a_poll": round(float(np.mean(ap_vals)), 6),
                            "tp_correct": ok_tp,
                            "fp_clean_correct": ok_fp,
                            "neg_logit_sign_flip_rate": round(float(np.mean(flip_rates)) if flip_rates else 0.0, 4),
                        }
                    rec["exps"]["exp12_isometry_controls"] = exp12_res

                # -------------------------------------------------------------
                # Exp 13: Continuous Soft-Gate Modulation p in [0.0, 1.0]
                # -------------------------------------------------------------
                if 13 in active_exps:
                    ps = [round(0.1 * k, 2) for k in range(11)]
                    exp13_res: Dict[str, Any] = {"tp_polluted": {}, "fp_clean": {}}
                    for pv in ps:
                        tp_spans = [(sp, pv) for sp, _ in active_poll]
                        c = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                        if pv > 0.0:
                            apply_rope_shift_selective_inplace(c, tp_spans, delta_pos=-4096.0, inv_freq=inv_freq, start_layer_frac=args.start_layer_frac, use_soft_prob=True)
                        ap = float(np.mean([float(compute_attn_stats(q_by_layer[li], get_k_tensor(c, li, kv_mode), poll_mask)["poll_mass_per_head"].mean().item()) for li in range(l0, n_layers)]))
                        entry = {"a_span": round(ap, 6)}
                        if args.decode_exp13 or pv in (0.0, 0.3, 0.5, 0.7, 1.0):
                            entry["correct"] = _decode_ok(c)
                        exp13_res["tp_polluted"][str(pv)] = entry
                        free_kv(c)

                        if rand_clean_spans:
                            fp_spans = [(sp, pv) for sp, _ in rand_clean_spans]
                            c_fp = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                            if pv > 0.0:
                                apply_rope_shift_selective_inplace(c_fp, fp_spans, delta_pos=-4096.0, inv_freq=inv_freq, start_layer_frac=args.start_layer_frac, use_soft_prob=True)
                            ap_fp = float(np.mean([float(compute_attn_stats(q_by_layer[li], get_k_tensor(c_fp, li, kv_mode), rand_clean_mask)["poll_mass_per_head"].mean().item()) for li in range(l0, n_layers)]))
                            entry_fp = {"a_span": round(ap_fp, 6)}
                            if args.decode_exp13 or pv in (0.0, 0.3, 0.5, 0.7, 1.0):
                                entry_fp["correct"] = _decode_ok(c_fp)
                            exp13_res["fp_clean"][str(pv)] = entry_fp
                            free_kv(c_fp)
                    rec["exps"]["exp13_soft_gate_curve"] = exp13_res

                # -------------------------------------------------------------
                # Exp 14: 2D Phase Diagram (Semantic Similarity rho x Delta) + D5+D2
                # -------------------------------------------------------------
                if 14 in active_exps:
                    exp14_res: Dict[str, Any] = {"rho_sem": round(rho_sem, 4)}
                    for d in (0, -1024, -4096, -16384):
                        c = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                        if d != 0:
                            apply_rope_shift_selective_inplace(c, active_poll, delta_pos=float(d), inv_freq=inv_freq, start_layer_frac=args.start_layer_frac)
                        ap = float(np.mean([float(compute_attn_stats(q_by_layer[li], get_k_tensor(c, li, kv_mode), poll_mask)["poll_mass_per_head"].mean().item()) for li in range(l0, n_layers)]))
                        exp14_res[f"d5_{d}"] = {"a_poll": round(ap, 6), "correct": _decode_ok(c)}
                        free_kv(c)

                    # D5 (-4096) + D2 (eps=0.05) phase boundary comparison
                    c_comb = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                    apply_rope_shift_selective_inplace(c_comb, active_poll, delta_pos=-4096.0, inv_freq=inv_freq, start_layer_frac=args.start_layer_frac)
                    bias4d = build_d2_log_prior_bias_4d(prefix_len, active_poll, eps=0.05, dtype=model.dtype, device=dev)
                    raw_comb = greedy_decode_with_bias(model, tok, last_id, c_comb, bias4d, max_new_tokens=args.max_new_tokens)
                    exp14_res["d5_plus_d2"] = {"correct": _grade_txt(raw_comb)}
                    free_kv(c_comb)
                    rec["exps"]["exp14_semantic_phase"] = exp14_res

                # -------------------------------------------------------------
                # Exp 15: Autoregressive Step-K Reversal (Early Trajectory Bifurcation)
                # -------------------------------------------------------------
                if 15 in active_exps:
                    exp15_res: Dict[str, Any] = {}
                    for K in (1, 4, 8, 16, 32, -1):
                        c = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                        apply_rope_shift_selective_inplace(c, active_poll, delta_pos=-4096.0, inv_freq=inv_freq, start_layer_frac=args.start_layer_frac)
                        raw_k, meta_k = greedy_decode_with_step_k_reversal(
                            model, tok, last_id, c, active_poll,
                            delta_pos=-4096.0, inv_freq=inv_freq, start_layer_frac=args.start_layer_frac,
                            revert_at_step=K, max_new_tokens=args.max_new_tokens,
                        )
                        key_k = "full_inf" if K < 0 else f"revert_step_{K}"
                        exp15_res[key_k] = {"correct": _grade_txt(raw_k), "n_tokens": meta_k["n_tokens"], "reverted": meta_k["reverted"]}
                        free_kv(c)
                    rec["exps"]["exp15_step_k_reversal"] = exp15_res

                # -------------------------------------------------------------
                # Exp 16: Functional Circuits (Induction/Copy Heads vs Semantic Heads)
                # -------------------------------------------------------------
                if 16 in active_exps and circuit_info is not None:
                    exp16_res: Dict[str, Any] = {}
                    for cname, hmask in (
                        ("induction_top20", circuit_info["induction_kv_mask"]),
                        ("semantic_bot80", circuit_info["semantic_kv_mask"]),
                    ):
                        for d in (-4096, 4096):
                            c = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                            apply_rope_shift_selective_inplace(
                                c, active_poll, delta_pos=float(d), inv_freq=inv_freq,
                                start_layer_frac=args.start_layer_frac, kv_head_mask=hmask,
                            )
                            exp16_res[f"{cname}_{d:+d}"] = {"correct": _decode_ok(c)}
                            free_kv(c)
                    rec["exps"]["exp16_functional_circuits"] = exp16_res

                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                free_kv(prefix_cache)
                if (local_i + 1) % 10 == 0:
                    gc.collect()
                    print(f"[Part3 shard {args.shard_idx}] {local_i + 1}/{len(shard_rows)} done ({time.perf_counter() - t0_all:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()


def summarize_part3(jsonl_path: Path) -> None:
    rows = [json.loads(l) for l in jsonl_path.open(encoding="utf-8") if l.strip()]
    print(f"=== Part 3 Summary (Exps 11-16) | N={len(rows)} | {jsonl_path} ===")
    if not rows:
        return

    if "exp11_dual_and_clamp0" in rows[0]["exps"]:
        print("\n[Exp 11] Dual-Space Relative Shift vs Standard D5 vs Clamp-to-0:")
        for k in ("std_d5_all_layers", "dual_shift_clean_and_q", "clamp_to_pos0"):
            vals = [r["exps"]["exp11_dual_and_clamp0"][k] for r in rows if "exp11_dual_and_clamp0" in r["exps"]]
            print(f"  {k:24s}: A_poll={np.mean([v['a_poll'] for v in vals]):.5f} | Acc={100*np.mean([v['correct'] for v in vals]):.2f}%")

    if "exp12_isometry_controls" in rows[0]["exps"]:
        print("\n[Exp 12] Isometry Controls (TP Polluted vs FP Random Clean + Sign-Flip Rate):")
        for k in rows[0]["exps"]["exp12_isometry_controls"].keys():
            vals = [r["exps"]["exp12_isometry_controls"][k] for r in rows if "exp12_isometry_controls" in r["exps"]]
            fp_ok = [v["fp_clean_correct"] for v in vals if v["fp_clean_correct"] is not None]
            fp_str = f"{100*np.mean(fp_ok):.2f}%" if fp_ok else "N/A"
            print(
                f"  {k:22s}: TP_A={np.mean([v['tp_a_poll'] for v in vals]):.4f} "
                f"| TP_Acc={100*np.mean([v['tp_correct'] for v in vals]):.2f}% "
                f"| FP_Clean_Acc={fp_str:6s} "
                f"| NegSignFlip={100*np.mean([v['neg_logit_sign_flip_rate'] for v in vals]):.1f}%"
            )

    if "exp13_soft_gate_curve" in rows[0]["exps"]:
        print("\n[Exp 13] Continuous Soft-Gate Modulation Curve R(-4096 * p):")
        for pv in ("0.0", "0.3", "0.5", "0.7", "1.0"):
            tp_v = [r["exps"]["exp13_soft_gate_curve"]["tp_polluted"][pv] for r in rows if "exp13_soft_gate_curve" in r["exps"]]
            fp_v = [r["exps"]["exp13_soft_gate_curve"]["fp_clean"][pv] for r in rows if "exp13_soft_gate_curve" in r["exps"] and pv in r["exps"]["exp13_soft_gate_curve"]["fp_clean"]]
            print(f"  p={pv}: TP_A={np.mean([x['a_span'] for x in tp_v]):.4f}, TP_Acc={100*np.mean([x['correct'] for x in tp_v]):.2f}% | FP_A={np.mean([x['a_span'] for x in fp_v]):.4f}, FP_Acc={100*np.mean([x['correct'] for x in fp_v]):.2f}%")

    if "exp14_semantic_phase" in rows[0]["exps"]:
        print("\n[Exp 14] 2D Phase Diagram (Semantic Similarity Tertiles x Delta):")
        rhos = np.array([r["exps"]["exp14_semantic_phase"]["rho_sem"] for r in rows if "exp14_semantic_phase" in r["exps"]])
        q33, q66 = np.quantile(rhos, [0.333, 0.667])
        buckets = [("Low_rho", lambda x: x <= q33), ("Mid_rho", lambda x: q33 < x <= q66), ("High_rho", lambda x: x > q66)]
        for bname, fn in buckets:
            sub = [r["exps"]["exp14_semantic_phase"] for r in rows if "exp14_semantic_phase" in r["exps"] and fn(r["exps"]["exp14_semantic_phase"]["rho_sem"])]
            if not sub:
                continue
            print(
                f"  {bname:8s} (N={len(sub):3d}): Van={100*np.mean([s['d5_0']['correct'] for s in sub]):.1f}% "
                f"| D5(-1k)={100*np.mean([s['d5_-1024']['correct'] for s in sub]):.1f}% "
                f"| D5(-4k)={100*np.mean([s['d5_-4096']['correct'] for s in sub]):.1f}% "
                f"| D5(-16k)={100*np.mean([s['d5_-16384']['correct'] for s in sub]):.1f}% "
                f"| D5+D2={100*np.mean([s['d5_plus_d2']['correct'] for s in sub]):.1f}%"
            )

    if "exp15_step_k_reversal" in rows[0]["exps"]:
        print("\n[Exp 15] Autoregressive Step-K Reversal:")
        for k in ("revert_step_1", "revert_step_4", "revert_step_8", "revert_step_16", "revert_step_32", "full_inf"):
            vals = [r["exps"]["exp15_step_k_reversal"][k]["correct"] for r in rows if "exp15_step_k_reversal" in r["exps"]]
            print(f"  {k:16s}: Acc={100*np.mean(vals):.2f}%")

    if "exp16_functional_circuits" in rows[0]["exps"]:
        print("\n[Exp 16] Functional Circuits (Induction/Copy vs Global Semantic Heads):")
        for k in ("induction_top20_-4096", "induction_top20_+4096", "semantic_bot80_-4096", "semantic_bot80_+4096"):
            vals = [r["exps"]["exp16_functional_circuits"][k]["correct"] for r in rows if "exp16_functional_circuits" in r["exps"]]
            print(f"  {k:24s}: Acc={100*np.mean(vals):.2f}%")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, default="third_party/Contextpollute/data/test_ood_600.jsonl")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--bundle", type=str, default="")
    p.add_argument("--d3-ckpt", type=str, default="")
    p.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    p.add_argument("--aligned-dir", type=str, default="experiments/contextpollute_aligned_baselines")
    p.add_argument("--v9-dir", type=str, default="experiments/contextpollute_v9_d3_rope")
    p.add_argument("--repo-root", type=str, default="third_party/Contextpollute")
    p.add_argument("--exps", type=str, default="11,12,13,14,15,16")
    p.add_argument("--decode-exp13", action="store_true", help="Decode every p in Exp 13 (default decodes 0.0,0.3,0.5,0.7,1.0)")
    p.add_argument("--start-layer-frac", type=float, default=0.15)
    p.add_argument("--d3-threshold", type=float, default=0.50)
    p.add_argument("--call-threshold", type=float, default=0.50)
    p.add_argument("--max-length", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--max-samples", type=int, default=150)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--offload-base-kv", action="store_true")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    if args.summarize_only:
        summarize_part3(Path(args.out))
    else:
        run_part3(args)


if __name__ == "__main__":
    main()
