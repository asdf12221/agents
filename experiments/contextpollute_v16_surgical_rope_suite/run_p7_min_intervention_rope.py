#!/usr/bin/env python3
"""Plan 7: Minimum-Intervention RoPE (Constrained Discrete Candidate Search).

Finds the minimum-magnitude RoPE rotation |Delta*| per sample over the discrete candidate grid:
  Delta in {0, -128, -512, -1024, -2048, -4096, -8192}
satisfying BOTH:
  1. Suppression constraint:        A_poll(Delta) <= tau * A_poll(0)
  2. Clean-preservation constraint: D_KL(P_clean^Delta || P_clean^0) <= eps

Respects RoPE periodicity/non-monotonicity via exact discrete candidate search (no monotonicity assumed).
Arms evaluated on BOTH Polluted and Clean views (OOD-600):
  - vanilla
  - d5_fixed_4096
  - p7_min_int_tau50 (tau=0.50, eps=0.05)
  - p7_min_int_tau30 (tau=0.30, eps=0.05)
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from surgical_rope_common import (
    apply_head_weighted_rope_inplace,
    capture_query_states_per_layer,
    clone_kv_to_device,
    compute_poll_mass_and_clean_kl,
    free_kv,
    get_inv_freq,
    iter_kv_layers,
    offload_kv_to_cpu,
    print_dual_view_summary,
)

DEFAULT_CANDIDATE_GRID: Tuple[float, ...] = (0.0, -128.0, -512.0, -1024.0, -2048.0, -4096.0, -8192.0)


def select_min_intervention_delta(
    candidate_stats: Sequence[Tuple[float, float, float]],  # [(delta, a_poll, clean_kl), ...] sorted by |delta|
    *,
    tau: float = 0.50,
    eps_kl: float = 0.05,
) -> Dict[str, Any]:
    """Pick smallest |Delta| with A_poll(Delta) <= tau * A_poll(0) and Clean_KL <= eps_kl."""
    a0 = candidate_stats[0][1]
    target_a = float(tau) * a0

    # Tier 1: Strictly satisfies BOTH constraints (minimum |Delta| first)
    for d, ap, kl in candidate_stats:
        if ap <= target_a and kl <= float(eps_kl):
            return {"delta": float(d), "a_poll": round(ap, 6), "clean_kl": round(kl, 6), "tier": "both_satisfied"}

    # Tier 2: Satisfies suppression constraint with smallest Clean KL
    supp = [x for x in candidate_stats if x[1] <= target_a]
    if supp:
        best = min(supp, key=lambda x: (x[2], abs(x[0])))
        return {"delta": float(best[0]), "a_poll": round(best[1], 6), "clean_kl": round(best[2], 6), "tier": "suppression_only"}

    # Tier 3: Lowest A_poll among candidates with Clean KL <= eps_kl
    safe = [x for x in candidate_stats if x[2] <= float(eps_kl)]
    best = min(safe if safe else candidate_stats, key=lambda x: (x[1], abs(x[0])))
    return {"delta": float(best[0]), "a_poll": round(best[1], 6), "clean_kl": round(best[2], 6), "tier": "best_effort"}


@torch.inference_mode()
def run_p7(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    sys.path.insert(0, str(Path(args.v9_dir).resolve()))
    from run_contextpollute_dual_gate_probe import compute_message_token_spans, get_decoder_layers, get_pre_mlp_module
    from run_contextpollute_gated_eval import build_atomic_tool_turns, clone_kv_cache, load_official_metrics, parse_action_compat
    from d3_rope_unified import greedy_decode_plain, load_d3_gate_bundle, score_units_d3, select_d3_units

    grid = tuple(float(x.strip()) for x in args.grid.split(",") if x.strip())
    grid = tuple(sorted(set(grid), key=abs))
    if not grid or grid[0] != 0 or not all(np.isfinite(grid)):
        raise ValueError("The candidate grid must be finite and include the zero control")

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

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": args.device}, attn_implementation="sdpa",
        trust_remote_code=True, local_files_only=True,
    )
    model.eval()
    dev = model.device
    dec_layers = get_decoder_layers(model)
    n_layers = len(dec_layers)
    l0 = int(n_layers * args.start_layer_frac)
    rope_params = getattr(model.config, "rope_parameters", None)
    rope_theta = float((rope_params.get("rope_theta") if isinstance(rope_params, dict) and "rope_theta" in rope_params else None) or getattr(model.config, "rope_theta", 1000000.0))
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads))
    inv_freq = get_inv_freq(head_dim, rope_theta, model=model)

    probe_buf: Dict[int, torch.Tensor] = {}
    cap_probe = [False]
    handles = []
    for li in hook_layers:
        def _mk(idx: int):
            def _h(_m, inp):
                if cap_probe[0] and inp:
                    probe_buf[idx] = inp[0][0].detach().to(torch.float32).cpu()
            return _h
        handles.append(get_pre_mlp_module(dec_layers[li]).register_forward_pre_hook(_mk(li)))

    active_views = [v.strip() for v in args.views.split(",") if v.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    try:
        with out_path.open("x", encoding="utf-8") as fout:
            for local_i, row in enumerate(shard_rows):
                tools = row.get("current_tools") or row.get("tools") or None
                rec: Dict[str, Any] = {"sample_id": row["id"], "seed_id": row["provenance"]["seed_id"], "views": {}}

                for view_name, ctx_key in (("polluted", "polluted_context"), ("clean", "original_context")):
                    if view_name not in active_views:
                        continue
                    msgs = row[ctx_key]
                    full_ids, msg_spans = compute_message_token_spans(tok, msgs, tools, max_length=args.max_length)
                    if len(full_ids) < 2 or (args.max_length > 0 and len(full_ids) > args.max_length):
                        raise ValueError(f"Unsupported prompt length for {row['id']}")
                    prefix_ids, last_id = full_ids[:-1], full_ids[-1]
                    prefix_len = len(prefix_ids)

                    probe_buf.clear(); cap_probe[0] = True
                    with torch.inference_mode():
                        pre_out = model(input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev), use_cache=True, logits_to_keep=1)
                    kv_base = pre_out.past_key_values
                    d3_h = [probe_buf[li].clone() for li in d3_rcpt_layers]

                    c_q = clone_kv_cache(kv_base); probe_buf.clear()
                    with torch.inference_mode():
                        model(input_ids=torch.tensor([[last_id]], dtype=torch.long, device=dev), past_key_values=c_q, use_cache=False, logits_to_keep=1)
                    free_kv(c_q); cap_probe[0] = False
                    hq_dec = F.normalize(probe_buf[dec_layer][-1], p=2, dim=-1)
                    hq_d3 = [probe_buf[li][-1].clone() for li in d3_rcpt_layers]
                    probe_buf.clear()
                    if args.offload_base_kv:
                        kv_base = offload_kv_to_cpu(kv_base)

                    p_call = float(torch.sigmoid(hq_dec @ bundle["decision_weight"].float() + float(bundle["decision_bias"])).item())
                    scored = score_units_d3(msgs, msg_spans, prefix_len, d3_h, d3_bundle["full_gate"], build_atomic_tool_turns, hq_list=hq_d3)
                    sel = select_d3_units(scored, threshold=float(args.d3_threshold), max_units=0)
                    active_spans = sel if (p_call >= args.call_threshold) else []

                    poll_mask = torch.zeros((prefix_len,), dtype=torch.bool)
                    for (s, e), _ in active_spans:
                        poll_mask[max(0, int(s)) : min(prefix_len, int(e))] = True
                    clean_mask = ~poll_mask
                    clean_mask[: min(16, prefix_len)] = False
                    clean_mask[max(0, prefix_len - 16) :] = False

                    # Discrete candidate search (only if D3 triggered spans)
                    sel_tau50 = {"delta": 0.0, "tier": "no_span"}
                    sel_tau30 = {"delta": 0.0, "tier": "no_span"}
                    unconstrained = {"delta": 0.0, "tier": "no_span"}
                    cand_stats = []
                    search_ms = 0.0
                    if active_spans:
                        ts0 = time.perf_counter()
                        q_by_l = capture_query_states_per_layer(model, dec_layers, last_id, kv_base, prefix_len, inv_freq, clone_kv_cache)
                        cand_stats: List[Tuple[float, float, float]] = []
                        for d_cand in grid:
                            if abs(d_cand) < 1e-6:
                                ap, kl = compute_poll_mass_and_clean_kl(q_by_l, kv_base, kv_base, poll_mask, clean_mask, l0)
                            else:
                                c_tmp = clone_kv_to_device(kv_base, dev, clone_kv_cache)
                                apply_head_weighted_rope_inplace(c_tmp, active_spans, delta_pos=d_cand, inv_freq=inv_freq, rope_theta=rope_theta, start_layer_frac=args.start_layer_frac)
                                q_mod = capture_query_states_per_layer(
                                    model, dec_layers, last_id, c_tmp, prefix_len, inv_freq, clone_kv_cache)
                                ap, kl = compute_poll_mass_and_clean_kl(
                                    q_by_l, kv_base, c_tmp, poll_mask, clean_mask, l0, q_mod=q_mod)
                                free_kv(c_tmp)
                            cand_stats.append((d_cand, ap, kl))
                        sel_tau50 = select_min_intervention_delta(cand_stats, tau=0.50, eps_kl=float(args.eps_kl))
                        sel_tau30 = select_min_intervention_delta(cand_stats, tau=0.30, eps_kl=float(args.eps_kl))
                        unconstrained = select_min_intervention_delta(cand_stats, tau=0.50, eps_kl=float("inf"))
                        search_ms = (time.perf_counter() - ts0) * 1000.0

                    arm_deltas = [
                        ("vanilla", 0.0, {}),
                        ("d5_fixed_4096", -4096.0, {"delta": -4096.0}),
                        ("p7_min_int_tau50", sel_tau50["delta"], sel_tau50),
                        ("p7_min_int_tau30", sel_tau30["delta"], sel_tau30),
                        ("p7_min_delta_unconstrained", unconstrained["delta"], unconstrained),
                    ]
                    arms_out: Dict[str, Any] = {}
                    for aname, d_use, meta in arm_deltas:
                        t0 = time.perf_counter()
                        c = clone_kv_to_device(kv_base, dev, clone_kv_cache)
                        if active_spans and abs(d_use) > 1e-6:
                            apply_head_weighted_rope_inplace(c, active_spans, delta_pos=d_use, inv_freq=inv_freq, rope_theta=rope_theta, start_layer_frac=args.start_layer_frac)
                        raw = greedy_decode_plain(model, tok, last_id, c, max_new_tokens=args.max_new_tokens)
                        dt_ms = (time.perf_counter() - t0) * 1000.0 + (search_ms if aname.startswith("p7_") else 0.0)
                        free_kv(c)
                        ev = metrics_mod.evaluate_sample(row, parse_action_compat(metrics_mod, raw))
                        arms_out[aname] = {"raw": raw, "latency_ms": round(dt_ms, 2), "meta": meta, "eval": ev}

                    free_kv(kv_base)
                    rec["views"][view_name] = {"n_spans": len(active_spans), "search_ms": round(search_ms, 2), "candidate_delta_mass_kl": cand_stats, "arms": arms_out}

                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                if (local_i + 1) % 20 == 0 or (local_i + 1) == len(shard_rows):
                    gc.collect()
                    print(f"[Plan7 shard {args.shard_idx}] {local_i + 1}/{len(shard_rows)} ({time.perf_counter() - t_start:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, default="third_party/Contextpollute/data/test_ood_600.jsonl")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--bundle", type=str, default="")
    p.add_argument("--d3-ckpt", type=str, default="")
    p.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    p.add_argument("--v9-dir", type=str, default="experiments/contextpollute_v9_d3_rope")
    p.add_argument("--repo-root", type=str, default="third_party/Contextpollute")
    p.add_argument("--grid", type=str, default="0,-128,-512,-1024,-2048,-4096,-8192")
    p.add_argument("--eps-kl", type=float, default=0.05)
    p.add_argument("--views", type=str, default="polluted,clean")
    p.add_argument("--start-layer-frac", type=float, default=0.15)
    p.add_argument("--d3-threshold", type=float, default=0.50)
    p.add_argument("--call-threshold", type=float, default=0.50)
    p.add_argument("--max-length", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--offload-base-kv", action="store_true")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    if args.summarize_only:
        rows = [json.loads(l) for l in Path(args.out).open(encoding="utf-8") if l.strip()]
        print_dual_view_summary("p7", rows, args)
        for v in ("polluted", "clean"):
            for arm in ("p7_min_int_tau50", "p7_min_int_tau30"):
                ds = [int(r["views"][v]["arms"][arm]["meta"].get("delta", 0)) for r in rows if v in r.get("views", {})]
                if ds:
                    print(f"  [{v.upper()} {arm}] Selected Delta histogram: {dict(sorted(Counter(ds).items(), key=lambda x: abs(x[0])))}")
    else:
        run_p7(args)


if __name__ == "__main__":
    main()
