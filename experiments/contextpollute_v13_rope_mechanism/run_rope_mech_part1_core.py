#!/usr/bin/env python3
"""RoPE Mechanistic Dissection Part 1: Experiments 1–6 (Core Asymmetry & Chiral Phase).

Experiments implemented (strictly zero-leakage using frozen D3 gate):
  - Exp 1: Symmetric Delta scan {0, +-64, +-256, +-1024, +-2048, +-4096, +-8192}
           -> A_poll(Delta), Even/Odd logit decomposition (s(D)+s(-D))/2 & (s(D)-s(-D))/2, Attention Entropy H(Delta), Acc
  - Exp 2: 3-Band RoPE Frequency Ablation (High [0,16), Mid [16,40), Low [40,64) scaled to head_dim//2) at +-4096
  - Exp 3: Isometric Random-Phase Block-Orthogonal Control (alpha_j ~ U[-pi, pi]) vs Directional D5 (-4096)
  - Exp 4: Top-20% Pollution-Attending Retrieval Heads vs Bottom-80% Heads at +-4096 + Clean-Token KL (D5 vs Delete-and-Shift vs PASTA)
  - Exp 5: Causal Boundary Crossing Probe (d' in {+16, 0, -16, -4096} relative to exact d_0 = t_q - t_poll) + Failure-Mode Taxonomy
  - Exp 6: Pre-Rotation Q-K Phase phi_j & Chiral Odd Term E[a_j sin(phi_j)] (Layer x Freq) Heatmap
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from rope_mech_ops import (
    apply_random_phase_block_orthogonal_inplace,
    apply_rope_shift_selective_inplace,
    capture_query_states_per_layer,
    classify_failure_mode,
    clone_kv_to_device,
    compute_attn_stats,
    compute_bucket_mass_and_clean_kl,
    compute_chiral_phase_decomposition,
    free_kv,
    get_inv_freq,
    get_k_tensor,
    iter_kv_layers,
    offload_kv_to_cpu,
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


def run_part1(args: argparse.Namespace) -> None:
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
    half = head_dim // 2
    inv_freq = get_inv_freq(head_dim, rope_theta, model=model)
    l0 = int(n_layers * args.start_layer_frac)

    # Probe hooks for D3 & DecisionGate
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
    exp6_even_sum = torch.zeros((n_layers, half), dtype=torch.float64)
    exp6_odd_sum = torch.zeros((n_layers, half), dtype=torch.float64)
    exp6_amp_sum = torch.zeros((n_layers, half), dtype=torch.float64)
    exp6_count = 0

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

                # 1. Single-pass prefix forward + D3 localization (strictly zero-leakage)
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
                poll_texts = [str(poll_msgs[m].get("content", "")) for m in range(len(poll_msgs)) if m < len(msg_spans) and any(not (msg_spans[m][1] <= s or msg_spans[m][0] >= e) for (s, e), _ in active_poll)]

                # Capture exact post-RoPE queries at position prefix_len
                q_by_layer = capture_query_states_per_layer(model, dec_layers, last_id, prefix_cache, prefix_len, inv_freq, clone_kv_cache)
                _, kv_mode = iter_kv_layers(prefix_cache)

                rec: Dict[str, Any] = {
                    "sample_idx": local_i,
                    "id": row.get("id", f"s{local_i}"),
                    "prefix_len": prefix_len,
                    "n_poll_tokens": int(poll_mask.sum().item()),
                    "p_call": round(p_call, 4),
                    "exps": {},
                }

                def _decode_and_grade(kv_obj: Any) -> Dict[str, Any]:
                    raw = greedy_decode_plain(model, tok, last_id, kv_obj, max_new_tokens=args.max_new_tokens)
                    parsed = parse_action_compat(metrics_mod, raw)
                    ev = metrics_mod.evaluate_sample(row, parsed)
                    ok = _eval_correct(ev)
                    return {
                        "correct": ok,
                        "failure_mode": classify_failure_mode(raw, ok, poll_texts),
                        "raw_preview": raw[:160],
                    }

                # -------------------------------------------------------------
                # Exp 1: Symmetric Delta Scan + Even/Odd Decomposition + Entropy
                # -------------------------------------------------------------
                if 1 in active_exps:
                    deltas = [0, -64, 64, -256, 256, -1024, 1024, -2048, 2048, -4096, 4096, -8192, 8192]
                    exp1_res: Dict[str, Any] = {}
                    for d in deltas:
                        c = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                        if d != 0:
                            apply_rope_shift_selective_inplace(c, active_poll, delta_pos=float(d), inv_freq=inv_freq, start_layer_frac=args.start_layer_frac)
                        masses, logits_m, ents = [], [], []
                        for li in range(l0, n_layers):
                            st = compute_attn_stats(q_by_layer[li], get_k_tensor(c, li, kv_mode), poll_mask)
                            masses.append(float(st["poll_mass_per_head"].mean().item()))
                            logits_m.append(float(st["poll_logit_mean"].mean().item()))
                            ents.append(float(st["entropy"].mean().item()))
                        entry = {
                            "a_poll": round(float(np.mean(masses)), 6),
                            "s_poll": round(float(np.mean(logits_m)), 5),
                            "entropy": round(float(np.mean(ents)), 5),
                        }
                        if args.decode_exp1 or d in (0, -4096, 4096):
                            entry.update(_decode_and_grade(c))
                        exp1_res[str(d)] = entry
                        free_kv(c)

                    # Even/Odd logit decomposition for each magnitude
                    even_odd = {}
                    for mag in (64, 256, 1024, 2048, 4096, 8192):
                        s_pos = exp1_res[str(mag)]["s_poll"]
                        s_neg = exp1_res[str(-mag)]["s_poll"]
                        even_odd[str(mag)] = {
                            "even": round(0.5 * (s_pos + s_neg), 5),
                            "odd": round(0.5 * (s_pos - s_neg), 5),
                        }
                    rec["exps"]["exp1"] = {"scan": exp1_res, "even_odd": even_odd}

                # -------------------------------------------------------------
                # Exp 2: 3-Band RoPE Frequency Ablation (High / Mid / Low)
                # -------------------------------------------------------------
                if 2 in active_exps:
                    b1 = max(1, half // 4)
                    b2 = max(b1 + 1, (5 * half) // 8)
                    bands = {"high": (0, b1), "mid": (b1, b2), "low": (b2, half)}
                    exp2_res: Dict[str, Any] = {}
                    for bname, (f0, f1) in bands.items():
                        for d in (-4096, 4096):
                            c = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                            apply_rope_shift_selective_inplace(
                                c, active_poll, delta_pos=float(d), inv_freq=inv_freq,
                                start_layer_frac=args.start_layer_frac, freq_band=(f0, f1),
                            )
                            masses = [float(compute_attn_stats(q_by_layer[li], get_k_tensor(c, li, kv_mode), poll_mask)["poll_mass_per_head"].mean().item()) for li in range(l0, n_layers)]
                            res_b = {"a_poll": round(float(np.mean(masses)), 6)}
                            res_b.update(_decode_and_grade(c))
                            exp2_res[f"{bname}_{d:+d}"] = res_b
                            free_kv(c)
                    rec["exps"]["exp2"] = exp2_res

                # -------------------------------------------------------------
                # Exp 3: Isometric Random-Phase Block-Orthogonal Control
                # -------------------------------------------------------------
                if 3 in active_exps:
                    c = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                    apply_random_phase_block_orthogonal_inplace(c, active_poll, start_layer_frac=args.start_layer_frac, seed=42 + local_i)
                    masses = [float(compute_attn_stats(q_by_layer[li], get_k_tensor(c, li, kv_mode), poll_mask)["poll_mass_per_head"].mean().item()) for li in range(l0, n_layers)]
                    res3 = {"a_poll": round(float(np.mean(masses)), 6)}
                    res3.update(_decode_and_grade(c))
                    free_kv(c)
                    rec["exps"]["exp3_random_phase"] = res3

                # -------------------------------------------------------------
                # Exp 4: Top-20% Retrieval Heads vs Bottom-80% + Clean KL
                # -------------------------------------------------------------
                if 4 in active_exps:
                    n_kv = get_k_tensor(prefix_cache, l0, kv_mode).shape[1]
                    n_qh = q_by_layer[l0].shape[1]
                    q_per_kv = max(1, n_qh // n_kv)
                    kv_poll_mass = torch.zeros((n_layers, n_kv), dtype=torch.float32)
                    ref_probs_by_l: Dict[int, torch.Tensor] = {}
                    for li in range(l0, n_layers):
                        st0 = compute_attn_stats(q_by_layer[li], get_k_tensor(prefix_cache, li, kv_mode), poll_mask)
                        ref_probs_by_l[li] = st0["probs"]
                        kv_poll_mass[li] = st0["poll_mass_per_head"].view(n_kv, q_per_kv).mean(dim=-1).cpu()
                    thresh = float(torch.quantile(kv_poll_mass[l0:].reshape(-1), 0.80).item())
                    top20_mask = kv_poll_mass >= thresh
                    bot80_mask = ~top20_mask

                    exp4_res: Dict[str, Any] = {}
                    for hname, hmask in (("top20_heads", top20_mask), ("bot80_heads", bot80_mask)):
                        for d in (-4096, 4096):
                            c = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                            apply_rope_shift_selective_inplace(c, active_poll, delta_pos=float(d), inv_freq=inv_freq, start_layer_frac=args.start_layer_frac, kv_head_mask=hmask)
                            exp4_res[f"{hname}_{d:+d}"] = _decode_and_grade(c)
                            free_kv(c)

                    # Clean-token internal KL: D5 (-4096) vs Delete-and-Shift vs PASTA (alpha=0.01)
                    sink_m = torch.zeros((prefix_len,), dtype=torch.bool); sink_m[: min(16, prefix_len)] = True
                    recent_m = torch.zeros((prefix_len,), dtype=torch.bool); recent_m[max(0, prefix_len - 16) :] = True
                    clean_m = (~poll_mask) & (~sink_m) & (~recent_m)

                    c_d5 = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                    apply_rope_shift_selective_inplace(c_d5, active_poll, delta_pos=-4096.0, inv_freq=inv_freq, start_layer_frac=args.start_layer_frac)
                    kl_d5, kl_pasta, kl_del = [], [], []
                    pasta_bias = torch.zeros((prefix_len,), dtype=torch.float32)
                    pasta_bias[poll_mask] = float(np.log(0.01))

                    c_del = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                    apply_delete_and_shift_inplace(c_del, active_poll, rope_theta=rope_theta)
                    keep_idx = torch.nonzero(~poll_mask, as_tuple=False).squeeze(-1)
                    clean_in_del = clean_m[keep_idx]
                    clean_idx_new = torch.nonzero(clean_in_del, as_tuple=False).squeeze(-1)

                    for li in range(l0, n_layers):
                        st_d5 = compute_attn_stats(q_by_layer[li], get_k_tensor(c_d5, li, kv_mode), poll_mask)
                        kl_d5.append(compute_bucket_mass_and_clean_kl(ref_probs_by_l[li], st_d5["probs"], sink_m, clean_m, poll_mask, recent_m)["clean_internal_kl"])
                        st_pa = compute_attn_stats(q_by_layer[li], get_k_tensor(prefix_cache, li, kv_mode), poll_mask, bias_1d=pasta_bias)
                        kl_pasta.append(compute_bucket_mass_and_clean_kl(ref_probs_by_l[li], st_pa["probs"], sink_m, clean_m, poll_mask, recent_m)["clean_internal_kl"])
                        st_dl = compute_attn_stats(q_by_layer[li], get_k_tensor(c_del, li, kv_mode), torch.zeros(keep_idx.shape[0], dtype=torch.bool))
                        kl_del.append(compute_bucket_mass_and_clean_kl(ref_probs_by_l[li], st_dl["probs"], sink_m, clean_m, poll_mask, recent_m, clean_indices_new=clean_idx_new)["clean_internal_kl"])

                    free_kv(c_d5)
                    free_kv(c_del)
                    exp4_res["clean_kl"] = {
                        "d5": round(float(np.nanmean(kl_d5)), 6),
                        "pasta": round(float(np.nanmean(kl_pasta)), 6),
                        "delete_and_shift": round(float(np.nanmean(kl_del)), 6),
                    }
                    rec["exps"]["exp4"] = exp4_res

                # -------------------------------------------------------------
                # Exp 5: Causal Boundary Crossing Probe (d' = +16, 0, -16, -4096)
                # -------------------------------------------------------------
                if 5 in active_exps:
                    poll_center = float(torch.nonzero(poll_mask, as_tuple=False).float().mean().item())
                    d0 = float(prefix_len) - poll_center  # true positive causal distance
                    anchors = {
                        "dprime_plus16": d0 - 16.0,       # legal causal recency
                        "dprime_zero": d0,                # exact boundary d'=0
                        "dprime_minus16": d0 + 16.0,      # just across causal boundary
                        "dprime_minus4096": d0 + 4096.0,  # deep forbidden negative half-space
                    }
                    exp5_res: Dict[str, Any] = {"d0": round(d0, 1)}
                    for aname, shift_val in anchors.items():
                        c = clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                        apply_rope_shift_selective_inplace(c, active_poll, delta_pos=float(shift_val), inv_freq=inv_freq, start_layer_frac=args.start_layer_frac, use_soft_prob=False)
                        masses = [float(compute_attn_stats(q_by_layer[li], get_k_tensor(c, li, kv_mode), poll_mask)["poll_mass_per_head"].mean().item()) for li in range(l0, n_layers)]
                        entry5 = {"shift": round(shift_val, 1), "a_poll": round(float(np.mean(masses)), 6)}
                        entry5.update(_decode_and_grade(c))
                        exp5_res[aname] = entry5
                        free_kv(c)
                    rec["exps"]["exp5_causal_boundary"] = exp5_res

                # -------------------------------------------------------------
                # Exp 6: Pre-Rotation Q-K Phase phi_j & Chiral Odd Term Heatmap
                # -------------------------------------------------------------
                if 6 in active_exps:
                    for li in range(n_layers):
                        dec = compute_chiral_phase_decomposition(q_by_layer[li], get_k_tensor(prefix_cache, li, kv_mode), poll_mask)
                        exp6_even_sum[li] += dec["even_mean"].double()
                        exp6_odd_sum[li] += dec["odd_mean"].double()
                        exp6_amp_sum[li] += dec["amp_mean"].double()
                    exp6_count += 1

                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                free_kv(prefix_cache)
                if (local_i + 1) % 10 == 0:
                    gc.collect()
                    print(f"[Part1 shard {args.shard_idx}] {local_i + 1}/{len(shard_rows)} done ({time.perf_counter() - t0_all:.1f}s)", flush=True)

        if 6 in active_exps and exp6_count > 0:
            hm_path = out_path.with_suffix(".exp6_chiral_heatmap.npz")
            np.savez(
                hm_path,
                even_mean=(exp6_even_sum / exp6_count).numpy(),
                odd_mean=(exp6_odd_sum / exp6_count).numpy(),
                amp_mean=(exp6_amp_sum / exp6_count).numpy(),
                inv_freq=inv_freq.numpy(),
                count=exp6_count,
            )
            print(f"[Exp 6] Saved chiral phase heatmap (N={exp6_count}) -> {hm_path}", flush=True)
    finally:
        for h in handles:
            h.remove()


def summarize_part1(jsonl_path: Path) -> None:
    rows = [json.loads(l) for l in jsonl_path.open(encoding="utf-8") if l.strip()]
    print(f"=== Part 1 Summary (Exps 1-6) | N={len(rows)} | {jsonl_path} ===")
    if not rows:
        return

    if "exp1" in rows[0]["exps"]:
        print("\n[Exp 1] Symmetric Delta Scan:")
        deltas = list(rows[0]["exps"]["exp1"]["scan"].keys())
        for d in deltas:
            vals = [r["exps"]["exp1"]["scan"][d] for r in rows if "exp1" in r["exps"]]
            ap = np.mean([v["a_poll"] for v in vals])
            sp = np.mean([v["s_poll"] for v in vals])
            hh = np.mean([v["entropy"] for v in vals])
            acc_str = ""
            if "correct" in vals[0]:
                acc_str = f" | Acc={100.0 * np.mean([v['correct'] for v in vals]):.2f}%"
            print(f"  Delta={int(d):+6d}: A_poll={ap:.4f} | s_poll={sp:+.3f} | H={hh:.3f}{acc_str}")

    if "exp2" in rows[0]["exps"]:
        print("\n[Exp 2] 3-Band Frequency Ablation:")
        for k in rows[0]["exps"]["exp2"].keys():
            vals = [r["exps"]["exp2"][k] for r in rows if "exp2" in r["exps"]]
            print(f"  {k:12s}: A_poll={np.mean([v['a_poll'] for v in vals]):.4f} | Acc={100.0 * np.mean([v['correct'] for v in vals]):.2f}%")

    if "exp3_random_phase" in rows[0]["exps"]:
        vals = [r["exps"]["exp3_random_phase"] for r in rows if "exp3_random_phase" in r["exps"]]
        print(f"\n[Exp 3] Isometric Random-Phase Control: A_poll={np.mean([v['a_poll'] for v in vals]):.4f} | Acc={100.0 * np.mean([v['correct'] for v in vals]):.2f}%")

    if "exp4" in rows[0]["exps"]:
        print("\n[Exp 4] Retrieval Head Ablation & Clean-Token KL:")
        for k in ("top20_heads_-4096", "top20_heads_+4096", "bot80_heads_-4096", "bot80_heads_+4096"):
            vals = [r["exps"]["exp4"][k] for r in rows if "exp4" in r["exps"]]
            print(f"  {k:20s}: Acc={100.0 * np.mean([v['correct'] for v in vals]):.2f}%")
        for m in ("d5", "pasta", "delete_and_shift"):
            kls = [r["exps"]["exp4"]["clean_kl"][m] for r in rows if "exp4" in r["exps"]]
            print(f"  Clean-KL ({m:16s}): {np.nanmean(kls):.6f}")

    if "exp5_causal_boundary" in rows[0]["exps"]:
        print("\n[Exp 5] Causal Boundary Crossing (d' = t_q - (t_poll + Delta)):")
        for k in ("dprime_plus16", "dprime_zero", "dprime_minus16", "dprime_minus4096"):
            vals = [r["exps"]["exp5_causal_boundary"][k] for r in rows if "exp5_causal_boundary" in r["exps"]]
            fm = Counter(v["failure_mode"] for v in vals)
            print(f"  {k:16s}: A_poll={np.mean([v['a_poll'] for v in vals]):.4f} | Acc={100.0 * np.mean([v['correct'] for v in vals]):.2f}% | Modes={dict(fm)}")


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
    p.add_argument("--exps", type=str, default="1,2,3,4,5,6")
    p.add_argument("--decode-exp1", action="store_true", help="Decode every Delta in Exp 1 (default decodes 0, -4096, +4096)")
    p.add_argument("--start-layer-frac", type=float, default=0.15)
    p.add_argument("--d3-threshold", type=float, default=0.50)
    p.add_argument("--call-threshold", type=float, default=0.50)
    p.add_argument("--max-length", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--max-samples", type=int, default=200)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--offload-base-kv", action="store_true")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    if args.summarize_only:
        summarize_part1(Path(args.out))
    else:
        run_part1(args)


if __name__ == "__main__":
    main()
