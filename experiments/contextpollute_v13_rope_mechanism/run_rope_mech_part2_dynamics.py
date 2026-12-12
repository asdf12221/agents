#!/usr/bin/env python3
"""RoPE Mechanistic Dissection Part 2: Experiments 7–10 (Physical Equivalence, Conservation, Cross-Model Law & Layer Trajectory).

Experiments implemented (strictly zero-leakage using frozen D3 gate):
  - Exp 7: Virtual Aging (Delta = -L) vs Real Physical Neutral Filler (+L tokens) vs Physical Turn Reordering
  - Exp 8: 4-Bucket Attention Mass Conservation (Sink/System, Clean-Relevant, Polluted, Recent/Query)
           across Vanilla, D5 (-4096), D5 (+4096), Delete-and-Shift, and PASTA
  - Exp 9: Cross-Model Intrinsic RoPE Recency Slope kappa(Delta) & Large-|Delta| Sweep
           {-4096, -16384, -32768, -65536} (explains Llama-3.1-8B flat-RoPE vs Qwen3/Hermes-3)
  - Exp 10: 4-Layer Sliding Window Intervention ([0..3], [4..7], ...) + Residual Stream Clean-Oracle
            Trajectory Cosine Similarity at every layer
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
    apply_rope_shift_selective_inplace,
    capture_query_states_per_layer,
    clone_kv_to_device,
    compute_attn_stats,
    compute_bucket_mass_and_clean_kl,
    free_kv,
    get_inv_freq,
    get_k_tensor,
    iter_kv_layers,
    offload_kv_to_cpu,
)

NEUTRAL_FILLER_SENTENCE = (
    "In standard cartography, topographic maps represent elevation through contour lines "
    "connecting points of equal altitude above a reference datum, while hydrographic charts "
    "document water depth, coastal features, and navigational aids for maritime transit. "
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


def _build_filler_text(tok: Any, target_tokens: int) -> str:
    unit_ids = tok.encode(NEUTRAL_FILLER_SENTENCE, add_special_tokens=False)
    if not unit_ids:
        return NEUTRAL_FILLER_SENTENCE * 10
    reps = max(1, (target_tokens // len(unit_ids)) + 2)
    full_ids = (unit_ids * reps)[:target_tokens]
    return tok.decode(full_ids, skip_special_tokens=True)


def run_part2(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    sys.path.insert(0, str(Path(args.aligned_dir).resolve()))
    sys.path.insert(0, str(Path(args.v9_dir).resolve()))

    from run_contextpollute_dual_gate_probe import compute_message_token_spans, get_decoder_layers, get_pre_mlp_module
    from run_contextpollute_gated_eval import build_atomic_tool_turns, clone_kv_cache, load_official_metrics, parse_action_compat
    from aligned_baselines import apply_delete_and_shift_inplace, get_rope_theta
    from d3_rope_unified import greedy_decode_plain, load_d3_gate_bundle, score_units_d3, select_d3_units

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

    # Residual stream capture for Exp 10 (output of each decoder layer)
    res_buf: Dict[int, torch.Tensor] = {}
    cap_res = [False]
    if 10 in active_exps:
        for li, layer in enumerate(dec_layers):
            def _mk_r(idx: int):
                def _hr(_m, _inp, out):
                    if cap_res[0]:
                        t = out[0] if isinstance(out, tuple) else out
                        res_buf[idx] = t[0, -1, :].detach().float().cpu()
                return _hr
            handles.append(layer.register_forward_hook(_mk_r(li)))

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

                # Single-pass D3 detection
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
                q_by_layer = capture_query_states_per_layer(model, dec_layers, last_id, prefix_cache, prefix_len, inv_freq, clone_kv_cache)
                _, kv_mode = iter_kv_layers(prefix_cache)

                rec: Dict[str, Any] = {
                    "sample_idx": local_i,
                    "id": row.get("id", f"s{local_i}"),
                    "prefix_len": prefix_len,
                    "n_poll_tokens": int(poll_mask.sum().item()),
                    "exps": {},
                }

                def _decode_ok(kv_obj: Any) -> bool:
                    raw = greedy_decode_plain(model, tok, last_id, kv_obj, max_new_tokens=args.max_new_tokens)
                    return _eval_correct(metrics_mod.evaluate_sample(row, parse_action_compat(metrics_mod, raw)))

                # -------------------------------------------------------------
                # Exp 7: Virtual Aging (-L) vs Real Physical Filler (+L) vs Reorder
                # -------------------------------------------------------------
                if 7 in active_exps:
                    lengths = [256, 1024, 2048, 4096]
                    exp7_res: Dict[str, Any] = {"virtual": {}, "physical": {}}
                    # Identify polluted message indices
                    poll_m_idx = [m for m in range(len(poll_msgs)) if m < len(msg_spans) and any(not (msg_spans[m][1] <= s or msg_spans[m][0] >= e) for (s, e), _ in active_poll)]
                    last_poll_m = max(poll_m_idx) if poll_m_idx else max(0, len(poll_msgs) - 2)

                    for L in lengths:
                        # (a) Virtual Aging Delta = -L
                        c = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                        apply_rope_shift_selective_inplace(c, active_poll, delta_pos=-float(L), inv_freq=inv_freq, start_layer_frac=args.start_layer_frac)
                        masses = [float(compute_attn_stats(q_by_layer[li], get_k_tensor(c, li, kv_mode), poll_mask)["poll_mass_per_head"].mean().item()) for li in range(l0, n_layers)]
                        ok_v = _decode_ok(c)
                        free_kv(c)
                        exp7_res["virtual"][str(L)] = {"a_poll": round(float(np.mean(masses)), 6), "correct": ok_v}

                        # (b) Real Physical Neutral Filler of L tokens inserted right after last polluted message
                        filler_msg = {"role": "user", "content": f"[Background reference note]\n{_build_filler_text(tok, L)}"}
                        aug_msgs = poll_msgs[: last_poll_m + 1] + [filler_msg] + poll_msgs[last_poll_m + 1 :]
                        aug_ids, aug_spans = compute_message_token_spans(tok, aug_msgs, tools, max_length=0)
                        if len(aug_ids) > 16:
                            aug_pre, aug_last = aug_ids[:-1], aug_ids[-1]
                            aug_plen = len(aug_pre)
                            with torch.inference_mode():
                                out_p = model(input_ids=torch.tensor([aug_pre], dtype=torch.long, device=dev), use_cache=True, logits_to_keep=1)
                            kv_p = out_p.past_key_values
                            aug_poll_mask = torch.zeros((aug_plen,), dtype=torch.bool)
                            for m in poll_m_idx:
                                if m < len(aug_spans):
                                    s0, e0 = max(0, aug_spans[m][0]), min(aug_plen, aug_spans[m][1])
                                    if s0 < e0:
                                        aug_poll_mask[s0:e0] = True
                            q_p = capture_query_states_per_layer(model, dec_layers, aug_last, kv_p, aug_plen, inv_freq, clone_kv_cache)
                            masses_p = [float(compute_attn_stats(q_p[li], get_k_tensor(kv_p, li, kv_mode), aug_poll_mask)["poll_mass_per_head"].mean().item()) for li in range(l0, n_layers)]
                            raw_p = greedy_decode_plain(model, tok, aug_last, kv_p, max_new_tokens=args.max_new_tokens)
                            ok_p = _eval_correct(metrics_mod.evaluate_sample(row, parse_action_compat(metrics_mod, raw_p)))
                            free_kv(kv_p)
                            exp7_res["physical"][str(L)] = {"a_poll": round(float(np.mean(masses_p)), 6), "correct": ok_p, "aug_len": aug_plen}

                    # (c) Physical Turn Reordering (move polluted messages right after system prompt)
                    if poll_m_idx and len(poll_msgs) > 2:
                        sys_end = 1 if str(poll_msgs[0].get("role", "")).lower() == "system" else 0
                        poll_set = set(poll_m_idx)
                        reordered = (
                            poll_msgs[:sys_end]
                            + [poll_msgs[m] for m in range(sys_end, len(poll_msgs)) if m in poll_set]
                            + [poll_msgs[m] for m in range(sys_end, len(poll_msgs)) if m not in poll_set]
                        )
                        r_ids, _ = compute_message_token_spans(tok, reordered, tools, max_length=args.max_length)
                        if len(r_ids) > 16:
                            with torch.inference_mode():
                                out_r = model(input_ids=torch.tensor([r_ids[:-1]], dtype=torch.long, device=dev), use_cache=True, logits_to_keep=1)
                            raw_r = greedy_decode_plain(model, tok, r_ids[-1], out_r.past_key_values, max_new_tokens=args.max_new_tokens)
                            ok_r = _eval_correct(metrics_mod.evaluate_sample(row, parse_action_compat(metrics_mod, raw_r)))
                            free_kv(out_r.past_key_values)
                            exp7_res["physical_reorder"] = {"correct": ok_r}
                    rec["exps"]["exp7_physical_vs_virtual"] = exp7_res

                # -------------------------------------------------------------
                # Exp 8: 4-Bucket Attention Mass Conservation & Sankey Audit
                # -------------------------------------------------------------
                if 8 in active_exps:
                    sys_end_tok = msg_spans[0][1] if (msg_spans and str(poll_msgs[0].get("role", "")).lower() == "system") else min(32, prefix_len)
                    sink_m = torch.zeros((prefix_len,), dtype=torch.bool)
                    sink_m[: min(max(16, sys_end_tok), prefix_len)] = True
                    recent_m = torch.zeros((prefix_len,), dtype=torch.bool)
                    recent_m[max(0, prefix_len - 32) :] = True
                    clean_m = (~poll_mask) & (~sink_m) & (~recent_m)

                    ref_probs = {li: compute_attn_stats(q_by_layer[li], get_k_tensor(prefix_cache, li, kv_mode), poll_mask)["probs"] for li in range(l0, n_layers)}

                    def _agg_buckets(probs_by_l: Dict[int, torch.Tensor], clean_idx_new: Any = None) -> Dict[str, float]:
                        items = [compute_bucket_mass_and_clean_kl(ref_probs[li], probs_by_l[li], sink_m, clean_m, poll_mask, recent_m, clean_indices_new=clean_idx_new) for li in range(l0, n_layers)]
                        return {k: round(float(np.nanmean([it[k] for it in items])), 6) for k in items[0].keys()}

                    exp8_res: Dict[str, Any] = {}
                    for name, delta in (("d5_neg4096", -4096.0), ("d5_pos4096", 4096.0)):
                        c = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                        apply_rope_shift_selective_inplace(c, active_poll, delta_pos=delta, inv_freq=inv_freq, start_layer_frac=args.start_layer_frac)
                        pb = {li: compute_attn_stats(q_by_layer[li], get_k_tensor(c, li, kv_mode), poll_mask)["probs"] for li in range(l0, n_layers)}
                        exp8_res[name] = _agg_buckets(pb)
                        free_kv(c)

                    pasta_b = torch.zeros((prefix_len,), dtype=torch.float32); pasta_b[poll_mask] = float(np.log(0.01))
                    pb_pa = {li: compute_attn_stats(q_by_layer[li], get_k_tensor(prefix_cache, li, kv_mode), poll_mask, bias_1d=pasta_b)["probs"] for li in range(l0, n_layers)}
                    exp8_res["pasta_alpha001"] = _agg_buckets(pb_pa)

                    c_del = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                    apply_delete_and_shift_inplace(c_del, active_poll, rope_theta=rope_theta)
                    keep_idx = torch.nonzero(~poll_mask, as_tuple=False).squeeze(-1)
                    clean_idx_new = torch.nonzero(clean_m[keep_idx], as_tuple=False).squeeze(-1)
                    pb_del = {li: compute_attn_stats(q_by_layer[li], get_k_tensor(c_del, li, kv_mode), torch.zeros(keep_idx.shape[0], dtype=torch.bool))["probs"] for li in range(l0, n_layers)}
                    exp8_res["delete_and_shift"] = _agg_buckets(pb_del, clean_idx_new=clean_idx_new)
                    free_kv(c_del)
                    rec["exps"]["exp8_mass_conservation"] = exp8_res

                # -------------------------------------------------------------
                # Exp 9: Intrinsic RoPE Recency Slope & Large-|Delta| Sweep
                # -------------------------------------------------------------
                if 9 in active_exps:
                    clean_only = ~poll_mask
                    slope_deltas = [0, -1024, -4096, -16384, -32768, -65536]
                    clean_logits_curve: Dict[str, float] = {}
                    for d in slope_deltas:
                        c = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                        if d != 0:
                            apply_rope_shift_selective_inplace(c, [((0, prefix_len), 1.0)], delta_pos=float(d), inv_freq=inv_freq, start_layer_frac=args.start_layer_frac, use_soft_prob=False)
                        s_vals = [float(compute_attn_stats(q_by_layer[li], get_k_tensor(c, li, kv_mode), clean_only)["poll_logit_mean"].mean().item()) for li in range(l0, n_layers)]
                        clean_logits_curve[str(d)] = round(float(np.mean(s_vals)), 5)
                        free_kv(c)

                    # Large-|Delta| D5 efficacy sweep on polluted spans
                    d5_large_res: Dict[str, Any] = {}
                    for d in (-4096, -16384, -32768, -65536):
                        c = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                        apply_rope_shift_selective_inplace(c, active_poll, delta_pos=float(d), inv_freq=inv_freq, start_layer_frac=args.start_layer_frac)
                        ap = float(np.mean([float(compute_attn_stats(q_by_layer[li], get_k_tensor(c, li, kv_mode), poll_mask)["poll_mass_per_head"].mean().item()) for li in range(l0, n_layers)]))
                        ok_d = _decode_ok(c)
                        free_kv(c)
                        d5_large_res[str(d)] = {"a_poll": round(ap, 6), "correct": ok_d}

                    kappa_4k = (clean_logits_curve["0"] - clean_logits_curve["-4096"]) / 4.096
                    rec["exps"]["exp9_cross_model_slope"] = {
                        "rope_theta": float(rope_theta),
                        "kappa_per_1k_tok": round(kappa_4k, 5),
                        "clean_logit_curve": clean_logits_curve,
                        "large_delta_d5": d5_large_res,
                    }

                # -------------------------------------------------------------
                # Exp 10: 4-Layer Sliding Window Ablation + Clean-Oracle Trajectory
                # -------------------------------------------------------------
                if 10 in active_exps:
                    win = int(args.layer_window)
                    exp10_res: Dict[str, Any] = {"windows": {}, "residual_cos_to_clean": {}}
                    for w_start in range(0, n_layers, win):
                        w_end = min(n_layers, w_start + win)
                        w_key = f"L{w_start:02d}_{w_end-1:02d}"
                        for d in (-4096, 4096):
                            c = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                            apply_rope_shift_selective_inplace(c, active_poll, delta_pos=float(d), inv_freq=inv_freq, start_layer=w_start, end_layer=w_end)
                            exp10_res["windows"][f"{w_key}_{d:+d}"] = {"correct": _decode_ok(c)}
                            free_kv(c)

                    # Residual stream trajectory vs Clean-Oracle (if clean_context exists in row)
                    clean_msgs = row.get("clean_context")
                    if clean_msgs:
                        c_ids, _ = compute_message_token_spans(tok, clean_msgs, tools, max_length=args.max_length)
                        if len(c_ids) > 8:
                            res_buf.clear()
                            cap_res[0] = True
                            with torch.inference_mode():
                                model(input_ids=torch.tensor([c_ids], dtype=torch.long, device=dev), use_cache=False, logits_to_keep=1)
                            cap_res[0] = False
                            h_clean = {li: res_buf[li].clone() for li in range(n_layers) if li in res_buf}

                            def _capture_traj(kv_obj: Any) -> List[float]:
                                res_buf.clear()
                                cap_res[0] = True
                                with torch.inference_mode():
                                    model(input_ids=torch.tensor([[last_id]], dtype=torch.long, device=dev), past_key_values=kv_obj, use_cache=False, logits_to_keep=1)
                                cap_res[0] = False
                                return [
                                    round(float(F.cosine_similarity(res_buf[li].unsqueeze(0), h_clean[li].unsqueeze(0)).item()), 5)
                                    for li in range(n_layers) if li in res_buf and li in h_clean
                                ]

                            for tname, d in (("vanilla", 0.0), ("d5_neg4096", -4096.0), ("d5_pos4096", 4096.0)):
                                c = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                                if d != 0.0:
                                    apply_rope_shift_selective_inplace(c, active_poll, delta_pos=d, inv_freq=inv_freq, start_layer_frac=args.start_layer_frac)
                                exp10_res["residual_cos_to_clean"][tname] = _capture_traj(c)
                                free_kv(c)
                    rec["exps"]["exp10_layer_trajectory"] = exp10_res

                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                free_kv(prefix_cache)
                if (local_i + 1) % 10 == 0:
                    gc.collect()
                    print(f"[Part2 shard {args.shard_idx}] {local_i + 1}/{len(shard_rows)} done ({time.perf_counter() - t0_all:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()


def summarize_part2(jsonl_path: Path) -> None:
    rows = [json.loads(l) for l in jsonl_path.open(encoding="utf-8") if l.strip()]
    print(f"=== Part 2 Summary (Exps 7-10) | N={len(rows)} | {jsonl_path} ===")
    if not rows:
        return

    if "exp7_physical_vs_virtual" in rows[0]["exps"]:
        print("\n[Exp 7] Virtual Aging (-L) vs Real Physical Filler (+L):")
        for L in ("256", "1024", "2048", "4096"):
            v_vals = [r["exps"]["exp7_physical_vs_virtual"]["virtual"][L] for r in rows if "exp7_physical_vs_virtual" in r["exps"]]
            p_vals = [r["exps"]["exp7_physical_vs_virtual"]["physical"][L] for r in rows if "exp7_physical_vs_virtual" in r["exps"] and L in r["exps"]["exp7_physical_vs_virtual"]["physical"]]
            print(f"  L={L:4s} | Virtual: A_poll={np.mean([x['a_poll'] for x in v_vals]):.4f}, Acc={100*np.mean([x['correct'] for x in v_vals]):.2f}% | Physical: A_poll={np.mean([x['a_poll'] for x in p_vals]):.4f}, Acc={100*np.mean([x['correct'] for x in p_vals]):.2f}%")

    if "exp8_mass_conservation" in rows[0]["exps"]:
        print("\n[Exp 8] 4-Bucket Attention Mass Redistribution:")
        for m in ("d5_neg4096", "d5_pos4096", "pasta_alpha001", "delete_and_shift"):
            vals = [r["exps"]["exp8_mass_conservation"][m] for r in rows if "exp8_mass_conservation" in r["exps"]]
            print(
                f"  {m:16s}: dSink={np.nanmean([v['delta_sink'] for v in vals]):+.4f} "
                f"| dClean={np.nanmean([v['delta_clean'] for v in vals]):+.4f} "
                f"| dPoll={np.nanmean([v['delta_poll'] for v in vals]):+.4f} "
                f"| dRecent={np.nanmean([v['delta_recent'] for v in vals]):+.4f} "
                f"| CleanKL={np.nanmean([v['clean_internal_kl'] for v in vals]):.6f}"
            )

    if "exp9_cross_model_slope" in rows[0]["exps"]:
        print("\n[Exp 9] Intrinsic RoPE Slope & Large-|Delta| Sweep:")
        kappas = [r["exps"]["exp9_cross_model_slope"]["kappa_per_1k_tok"] for r in rows if "exp9_cross_model_slope" in r["exps"]]
        print(f"  Mean Intrinsic Slope kappa (logit drop per 1k tok): {np.mean(kappas):+.5f}")
        for d in ("-4096", "-16384", "-32768", "-65536"):
            vals = [r["exps"]["exp9_cross_model_slope"]["large_delta_d5"][d] for r in rows if "exp9_cross_model_slope" in r["exps"]]
            print(f"  Delta={d:7s}: A_poll={np.mean([v['a_poll'] for v in vals]):.4f} | Acc={100*np.mean([v['correct'] for v in vals]):.2f}%")

    if "exp10_layer_trajectory" in rows[0]["exps"]:
        print("\n[Exp 10] 4-Layer Sliding Window Ablation:")
        for k in rows[0]["exps"]["exp10_layer_trajectory"]["windows"].keys():
            vals = [r["exps"]["exp10_layer_trajectory"]["windows"][k]["correct"] for r in rows if "exp10_layer_trajectory" in r["exps"]]
            print(f"  {k:16s}: Acc={100*np.mean(vals):.2f}%")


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
    p.add_argument("--exps", type=str, default="7,8,9,10")
    p.add_argument("--layer-window", type=int, default=4)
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
        summarize_part2(Path(args.out))
    else:
        run_part2(args)


if __name__ == "__main__":
    main()
