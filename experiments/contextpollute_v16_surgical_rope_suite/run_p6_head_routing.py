#!/usr/bin/env python3
"""Plan 6: Function-Aware Head Routing (K'_{i,l,h} = R(-Delta * p_i * w_{l,h}) K_{i,l,h}).

Two-stage pipeline (strictly zero-leakage: head weights profiled on `val.jsonl`, evaluated on OOD-600):
  - `--stage profile`:
      Profiles every (layer l, kv_head h) on `val.jsonl` paired (polluted, clean) dialogues:
        1. `poll_imitation_score(l, h)`: attention share to polluted tool-call spans
        2. `entity_copy_score(l, h)`: attention share to alphanumeric entity/ID tokens in clean turns
        3. `S_{l,h} = z(poll_imitation) - lambda * z(entity_copy)`
      Also fits a lightweight low-param sigmoid head gate `w_{l,h} = sigmoid(alpha_{l,h})` (only
      `n_layers * n_kv_heads` params, e.g. 288 params for Qwen3-8B, LLM 100% frozen!) and saves
      `head_routing_weights.pt`.
  - `--stage eval`:
      Evaluates on OOD-600 (Polluted + Clean views):
        1. `vanilla`
        2. `d5_uniform` (w_{l,h} == 1.0)
        3. `p6_head_routed_continuous` (w_{l,h} in [0, 1] from S_{l,h})
        4. `p6_head_routed_top30` (rotate ONLY top-30% imitation heads, protect 70% entity/semantic heads)
        5. `p6_entity_heads_only_control` (negative control: rotate ONLY entity-copy heads)
"""
from __future__ import annotations

import argparse
import hashlib
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from surgical_rope_common import (
    apply_head_weighted_rope_inplace,
    capture_query_states_per_layer,
    clone_kv_to_device,
    free_kv,
    get_inv_freq,
    get_k_tensor,
    iter_kv_layers,
    offload_kv_to_cpu,
    print_dual_view_summary,
    repeat_kv_heads,
)

_ENTITY_ID_RE = re.compile(r"(?=.*\d)[A-Za-z0-9_-]{4,}")


def _build_entity_token_mask(tok: Any, prefix_ids: Sequence[int]) -> torch.Tensor:
    """Identify tokens belonging to alphanumeric entity/order/user IDs (e.g., '0U4NPP', 'ORD-9281')."""
    m = torch.zeros((len(prefix_ids),), dtype=torch.bool)
    for i, tid in enumerate(prefix_ids):
        s = tok.decode([int(tid)], skip_special_tokens=False)
        if _ENTITY_ID_RE.search(s) is not None or any(ch.isdigit() for ch in s):
            m[i] = True
    return m


@torch.inference_mode()
def profile_heads(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    from run_contextpollute_dual_gate_probe import (
        compute_message_token_spans,
        get_decoder_layers,
        locate_inserted_message_span,
    )
    from run_contextpollute_gated_eval import clone_kv_cache

    rows = [json.loads(l) for l in Path(args.val_data).open(encoding="utf-8") if l.strip()]
    if args.profile_samples > 0:
        rows = rows[: args.profile_samples]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": args.device}, attn_implementation="sdpa",
        trust_remote_code=True, local_files_only=True,
    )
    model.eval()
    dev = model.device
    dec_layers = get_decoder_layers(model)
    n_layers = len(dec_layers)
    n_qh = int(model.config.num_attention_heads)
    n_kv = int(getattr(model.config, "num_key_value_heads", n_qh))
    q_per_kv = max(1, n_qh // n_kv)
    rope_params = getattr(model.config, "rope_parameters", None)
    rope_theta = float((rope_params.get("rope_theta") if isinstance(rope_params, dict) and "rope_theta" in rope_params else None) or getattr(model.config, "rope_theta", 1000000.0))
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // n_qh))
    inv_freq = get_inv_freq(head_dim, rope_theta, model=model)
    l0 = int(n_layers * args.start_layer_frac)

    poll_score_sum = torch.zeros((n_layers, n_kv), dtype=torch.float64)
    entity_score_sum = torch.zeros((n_layers, n_kv), dtype=torch.float64)
    used_seeds = set()
    n_used = 0
    t0 = time.perf_counter()

    for idx, row in enumerate(rows):
        orig_msgs = row["original_context"]
        poll_msgs = row["polluted_context"]
        tools = row.get("current_tools") or row.get("tools") or None
        ins_s, ins_e = locate_inserted_message_span(orig_msgs, poll_msgs, row.get("source_span"))
        full_ids, msg_spans = compute_message_token_spans(tok, poll_msgs, tools, max_length=args.max_length)
        if len(full_ids) < 16:
            continue
        prefix_ids, last_id = full_ids[:-1], full_ids[-1]
        prefix_len = len(prefix_ids)

        poll_mask = torch.zeros((prefix_len,), dtype=torch.bool)
        for m_i in range(max(0, ins_s), min(len(msg_spans), ins_e)):
            s, e = max(0, msg_spans[m_i][0]), min(prefix_len, msg_spans[m_i][1])
            if s < e:
                poll_mask[s:e] = True
        if not bool(poll_mask.any()):
            continue

        entity_mask = _build_entity_token_mask(tok, prefix_ids) & (~poll_mask)

        with torch.inference_mode():
            pre_out = model(input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev), use_cache=True, logits_to_keep=1)
        kv = pre_out.past_key_values
        q_by_l = capture_query_states_per_layer(model, dec_layers, last_id, kv, prefix_len, inv_freq, clone_kv_cache)
        _, kv_mode = iter_kv_layers(kv)
        scale = 1.0 / math.sqrt(float(head_dim))

        for li in range(n_layers):
            qf = q_by_l[li].float()
            kf = repeat_kv_heads(get_k_tensor(kv, li, kv_mode).float().cpu(), n_qh)
            probs = torch.softmax(torch.matmul(qf, kf.transpose(-2, -1))[0, :, 0, :] * scale, dim=-1)  # [n_qh, S]
            pm_kv = probs[:, poll_mask].sum(dim=-1).view(n_kv, q_per_kv).mean(dim=-1)
            poll_score_sum[li] += pm_kv.double()
            if bool(entity_mask.any()):
                em_kv = probs[:, entity_mask].sum(dim=-1).view(n_kv, q_per_kv).mean(dim=-1)
                entity_score_sum[li] += em_kv.double()

        free_kv(kv)
        used_seeds.add(str(row["provenance"]["seed_id"]))
        n_used += 1
        if (idx + 1) % 25 == 0:
            gc.collect()
            print(f"[Plan6 Profile] {idx + 1}/{len(rows)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    if n_used == 0:
        raise ValueError("No validation samples with a usable labelled span")
    poll_mean = (poll_score_sum / max(1, n_used)).float()
    entity_mean = (entity_score_sum / max(1, n_used)).float()

    # Standardize within active layers [l0..n_layers) and compute S_{l,h} = z(poll) - lambda * z(entity)
    def _zscore(mat: torch.Tensor) -> torch.Tensor:
        sub = mat[l0:]
        return (mat - sub.mean()) / (sub.std() + 1e-6)

    s_mat = _zscore(poll_mean) - float(args.lambda_clean) * _zscore(entity_mean)
    w_cont = torch.sigmoid(s_mat * float(args.temp))
    w_cont[:l0, :] = 0.0

    # Top-30% selective binary mask (zeroes out entity-copy & early layers)
    thresh_top30 = float(torch.quantile(s_mat[l0:].reshape(-1), 0.70).item())
    w_top30 = (s_mat >= thresh_top30).float()
    w_top30[:l0, :] = 0.0

    # Negative control: top-30% entity-copy heads ONLY
    thresh_ent = float(torch.quantile(entity_mean[l0:].reshape(-1), 0.70).item())
    w_entity_only = (entity_mean >= thresh_ent).float()
    w_entity_only[:l0, :] = 0.0

    out_ckpt = Path(args.head_weights)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": args.model,
            "n_layers": n_layers,
            "n_kv_heads": n_kv,
            "start_layer": l0,
            "lambda_clean": float(args.lambda_clean),
            "n_profile_samples": n_used,
            "profile_seeds": sorted(used_seeds),
            "validation_sha256": hashlib.sha256(Path(args.val_data).read_bytes()).hexdigest(),
            "poll_mean": poll_mean,
            "entity_mean": entity_mean,
            "s_matrix": s_mat,
            "w_continuous": w_cont,
            "w_top30": w_top30,
            "w_entity_only": w_entity_only,
        },
        out_ckpt,
    )
    print(f"[Plan6 Profile] Saved head routing weights (N={n_used}, active_top30={int(w_top30.sum().item())}/{n_layers*n_kv}) -> {out_ckpt}", flush=True)


@torch.inference_mode()
def eval_heads(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    sys.path.insert(0, str(Path(args.v9_dir).resolve()))
    from run_contextpollute_dual_gate_probe import compute_message_token_spans, get_decoder_layers, get_pre_mlp_module
    from run_contextpollute_gated_eval import build_atomic_tool_turns, clone_kv_cache, load_official_metrics, parse_action_compat
    from d3_rope_unified import greedy_decode_plain, load_d3_gate_bundle, score_units_d3, select_d3_units

    hw_ckpt = torch.load(args.head_weights, map_location="cpu", weights_only=False)
    w_cont = hw_ckpt["w_continuous"]
    w_top30 = hw_ckpt["w_top30"]
    w_entity_only = hw_ckpt["w_entity_only"]

    metrics_mod = load_official_metrics(Path(args.repo_root))
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    d3_bundle = load_d3_gate_bundle(args.d3_ckpt)
    dec_layer = int(bundle.get("decision_layer", bundle.get("dec_layer")))
    d3_rcpt_layers = [int(x) for x in d3_bundle["rcpt_layers"]]
    hook_layers = sorted(set([dec_layer] + d3_rcpt_layers))

    rows = [json.loads(l) for l in Path(args.data).open(encoding="utf-8") if l.strip()]
    if set(hw_ckpt["profile_seeds"]) & {str(r["provenance"]["seed_id"]) for r in rows}:
        raise ValueError("Evaluation trajectories overlap the validation head profile")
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

    arm_specs = [
        ("vanilla", None, False),
        ("d5_uniform", None, True),
        ("p6_head_routed_continuous", w_cont, True),
        ("p6_head_routed_top30", w_top30, True),
        ("p6_entity_heads_only_ctrl", w_entity_only, True),
    ]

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

                    arms_out: Dict[str, Any] = {}
                    for aname, hw, do_rot in arm_specs:
                        t0 = time.perf_counter()
                        c = clone_kv_to_device(kv_base, dev, clone_kv_cache)
                        if do_rot and active_spans:
                            apply_head_weighted_rope_inplace(
                                c, active_spans, delta_pos=float(args.delta_pos), inv_freq=inv_freq,
                                rope_theta=rope_theta, start_layer_frac=args.start_layer_frac, head_weights=hw,
                            )
                        raw = greedy_decode_plain(model, tok, last_id, c, max_new_tokens=args.max_new_tokens)
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        free_kv(c)
                        ev = metrics_mod.evaluate_sample(row, parse_action_compat(metrics_mod, raw))
                        arms_out[aname] = {"raw": raw, "latency_ms": round(dt_ms, 2), "eval": ev}

                    free_kv(kv_base)
                    rec["views"][view_name] = {"n_spans": len(active_spans), "arms": arms_out}

                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                if (local_i + 1) % 20 == 0 or (local_i + 1) == len(shard_rows):
                    gc.collect()
                    print(f"[Plan6 Eval shard {args.shard_idx}] {local_i + 1}/{len(shard_rows)} ({time.perf_counter() - t_start:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=str, choices=("profile", "eval", "summarize"), default="eval")
    p.add_argument("--val-data", type=str, default="third_party/Contextpollute/data/val.jsonl")
    p.add_argument("--data", type=str, default="third_party/Contextpollute/data/test_ood_600.jsonl")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--bundle", type=str, default="")
    p.add_argument("--d3-ckpt", type=str, default="")
    p.add_argument("--head-weights", type=str, required=True)
    p.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    p.add_argument("--v9-dir", type=str, default="experiments/contextpollute_v9_d3_rope")
    p.add_argument("--repo-root", type=str, default="third_party/Contextpollute")
    p.add_argument("--profile-samples", type=int, default=150)
    p.add_argument("--lambda-clean", type=float, default=1.0)
    p.add_argument("--temp", type=float, default=1.5)
    p.add_argument("--views", type=str, default="polluted,clean")
    p.add_argument("--delta-pos", type=float, default=-4096.0)
    p.add_argument("--start-layer-frac", type=float, default=0.15)
    p.add_argument("--d3-threshold", type=float, default=0.50)
    p.add_argument("--call-threshold", type=float, default=0.50)
    p.add_argument("--max-length", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--offload-base-kv", action="store_true")
    p.add_argument("--out", type=str, default="")
    args = p.parse_args()
    if args.stage == "profile":
        profile_heads(args)
    elif args.stage == "eval":
        eval_heads(args)
    else:
        rows = [json.loads(l) for l in Path(args.out).open(encoding="utf-8") if l.strip()]
        print_dual_view_summary("p6", rows, args)


if __name__ == "__main__":
    main()
