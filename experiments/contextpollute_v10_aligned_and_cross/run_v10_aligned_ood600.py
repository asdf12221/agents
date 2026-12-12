#!/usr/bin/env python3
"""Strictly Paper-Aligned External Baselines vs. Flagship D3+D5 & D3+D2 on ContextPollute OOD-600.

Fairness & Strict Alignment Guarantees:
  1. Official-algorithm external baselines imported from `aligned_baselines.py`:
       - SnapKV (NeurIPS '24): real Q_obs @ K^T + avg_pool1d(k=7) + per-head gather + logical pos=prefix_len
       - H2O (NeurIPS '23): exact chunked cumulative causal attention + recent=64 + logical pos=prefix_len
       - PASTA (ICLR '24): exact alpha=0.01 attention-logit steering, zero KV mutation
       - KVEraser Official Baseline 1: Delete-and-Shift (physical KV deletion + exact RoPE left-rotation)
       - KVEraser Official Baseline 2: Instruction-Only Forgetting (App. E)
       - KVEraser Official Baseline 3: Local Suffix Repair [Erase] (Sec. 5.5, 64-tok re-prefill + hard mask)
  2. Strict Detector Parity:
       - ALL span-conditioned methods (KVEraser baselines, PASTA, Ours D3+D5, Ours D3+D2) receive the
         EXACT SAME frozen D3 Listwise Low-Rank Bilinear Gate spans (`d3_listwise_gate.pt`).
       - SnapKV & H2O receive a matched KV capacity budget (`prefix_len - max(poll_tok_cnt, 20%)`).
  3. Zero 8B OOM on 24GB RTX 4090:
       - Explicit `_free_kv()` + `gc.collect()` after every arm and optional CPU offload of `prefix_cache`.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ALIGNED_ARMS: Tuple[str, ...] = (
    "polluted_vanilla",
    "snapkv_neurips24",
    "h2o_neurips23",
    "delete_and_shift_kveraser",
    "pasta_iclr24",
    "instr_forgetting_kveraser",
    "local_suffix_repair_erase",
    "ours_d3_d5_rope4096",
    "ours_d3_d2_log_prior",
)


def _free_kv(cache_obj: Any) -> None:
    if cache_obj is not None:
        if hasattr(cache_obj, "layers"):
            for ly in cache_obj.layers:
                ly.keys = None
                ly.values = None
        elif hasattr(cache_obj, "key_cache"):
            cache_obj.key_cache.clear()
            cache_obj.value_cache.clear()
    del cache_obj
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _clone_kv_to_device(src: Any, device: torch.device, clone_fn: Any) -> Any:
    dst = clone_fn(src)
    if hasattr(dst, "layers"):
        for ly in dst.layers:
            if ly.keys is not None and ly.keys.device != device:
                ly.keys = ly.keys.to(device, non_blocking=False)
                ly.values = ly.values.to(device, non_blocking=False)
    elif hasattr(dst, "key_cache"):
        for i in range(len(dst.key_cache)):
            if dst.key_cache[i].device != device:
                dst.key_cache[i] = dst.key_cache[i].to(device, non_blocking=False)
                dst.value_cache[i] = dst.value_cache[i].to(device, non_blocking=False)
    return dst


def _offload_kv_to_cpu(cache_obj: Any) -> Any:
    if hasattr(cache_obj, "layers"):
        for ly in cache_obj.layers:
            if ly.keys is not None:
                ly.keys = ly.keys.detach().cpu()
                ly.values = ly.values.detach().cpu()
    elif hasattr(cache_obj, "key_cache"):
        for i in range(len(cache_obj.key_cache)):
            cache_obj.key_cache[i] = cache_obj.key_cache[i].detach().cpu()
            cache_obj.value_cache[i] = cache_obj.value_cache[i].detach().cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cache_obj


def _paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(a)
    diff = a.astype(np.float64) - b.astype(np.float64)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1) * 100.0
    return {
        "delta_pp": round(float(diff.mean() * 100.0), 2),
        "ci95_low_pp": round(float(np.percentile(means, 2.5)), 2),
        "ci95_high_pp": round(float(np.percentile(means, 97.5)), 2),
        "wins": int(((a == 1) & (b == 0)).sum()),
        "losses": int(((a == 0) & (b == 1)).sum()),
    }


def _parse_arms(arms_arg: str) -> List[str]:
    if arms_arg.strip().lower() == "all":
        return list(ALIGNED_ARMS)
    req = [a.strip() for a in arms_arg.split(",") if a.strip()]
    unknown = [a for a in req if a not in ALIGNED_ARMS]
    if unknown:
        raise ValueError(f"Unknown arms: {unknown}. Valid: {ALIGNED_ARMS}")
    return req


def evaluate_aligned_v10(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    sys.path.insert(0, str(Path(args.aligned_dir).resolve()))
    sys.path.insert(0, str(Path(args.v9_dir).resolve()))

    from run_contextpollute_dual_gate_probe import compute_message_token_spans, get_decoder_layers, get_pre_mlp_module
    from run_contextpollute_gated_eval import (
        build_atomic_tool_turns,
        clone_kv_cache,
        load_official_metrics,
        parse_action_compat,
    )
    from run_aligned_ood600_eval import greedy_decode_hard_mask, greedy_decode_zero_mask
    from aligned_baselines import (
        apply_delete_and_shift_inplace,
        apply_h2o_aligned_inplace,
        apply_snapkv_aligned_inplace,
        build_instruction_forgetting_messages,
        get_rope_theta,
        greedy_decode_pasta_aligned,
        run_local_suffix_repair_erase,
    )
    from d3_rope_unified import (
        apply_d5_rope_time_shift_inplace,
        build_d2_log_prior_bias_4d,
        greedy_decode_plain,
        greedy_decode_with_bias,
        load_d3_gate_bundle,
        score_units_d3,
        select_d3_units,
    )

    active_arms = _parse_arms(args.arms)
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
    rope_theta = get_rope_theta(model)

    probe_buf: Dict[int, torch.Tensor] = {}
    attn_in_buf: Dict[int, torch.Tensor] = {}
    cap_probe = [False]
    cap_attn_in = [False]
    need_attn_in = any(a in active_arms for a in ("snapkv_neurips24", "h2o_neurips23"))

    handles = []
    for li in hook_layers:
        mod = get_pre_mlp_module(dec_layers[li])

        def _mk_probe(idx: int):
            def _h(_m, inp):
                if cap_probe[0] and inp:
                    probe_buf[idx] = inp[0][0].detach().to(torch.float32).cpu()
            return _h
        handles.append(mod.register_forward_pre_hook(_mk_probe(li)))

    if need_attn_in:
        for li, layer in enumerate(dec_layers):
            ln_mod = getattr(layer, "input_layernorm", None)
            if ln_mod is not None:
                def _mk_attn(idx: int):
                    def _h(_m, _inp, out):
                        if cap_attn_in[0]:
                            attn_in_buf[idx] = out.detach().to(torch.bfloat16).cpu()
                    return _h
                handles.append(ln_mod.register_forward_hook(_mk_attn(li)))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    try:
        with out_path.open("w", encoding="utf-8") as fout:
            for local_i, row in enumerate(shard_rows):
                poll_msgs = row["polluted_context"]
                tools = row.get("current_tools") or row.get("tools") or None
                full_ids, msg_spans = compute_message_token_spans(tok, poll_msgs, tools, max_length=args.max_length)
                if len(full_ids) < 12:
                    continue
                prefix_ids, last_id = full_ids[:-1], full_ids[-1]
                prefix_len = len(prefix_ids)

                probe_buf.clear()
                attn_in_buf.clear()
                cap_probe[0] = True
                cap_attn_in[0] = need_attn_in
                with torch.inference_mode():
                    pre_out = model(
                        input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev),
                        use_cache=True,
                        logits_to_keep=1,
                    )
                cap_attn_in[0] = False
                prefix_cache = pre_out.past_key_values
                d3_prefix_h = [probe_buf[li].clone() for li in d3_rcpt_layers]
                layer_h_all = {li: attn_in_buf[li] for li in range(len(dec_layers))} if need_attn_in else {}
                w_snap = min(args.snapkv_window, prefix_len)
                layer_h_obs = {li: layer_h_all[li][:, -w_snap:, :] for li in range(len(dec_layers))} if need_attn_in else {}
                attn_in_buf.clear()

                c_q = clone_kv_cache(prefix_cache)
                probe_buf.clear()
                with torch.inference_mode():
                    model(
                        input_ids=torch.tensor([[last_id]], dtype=torch.long, device=dev),
                        past_key_values=c_q,
                        use_cache=False,
                        logits_to_keep=1,
                    )
                _free_kv(c_q)
                cap_probe[0] = False
                hq_dec = F.normalize(probe_buf[dec_layer][-1], p=2, dim=-1)
                hq_d3 = [probe_buf[li][-1].clone() for li in d3_rcpt_layers]
                probe_buf.clear()

                if args.offload_base_kv:
                    prefix_cache = _offload_kv_to_cpu(prefix_cache)

                p_call = float(torch.sigmoid(hq_dec @ bundle["decision_weight"].float() + float(bundle["decision_bias"])).item())

                d3_scored = score_units_d3(
                    poll_msgs, msg_spans, prefix_len, d3_prefix_h,
                    d3_bundle["full_gate"], build_atomic_tool_turns, hq_list=hq_d3,
                )
                d3_units: List[List[int]] = []
                for u_msgs in build_atomic_tool_turns(poll_msgs):
                    valid = [
                        m for m in u_msgs
                        if m < len(msg_spans)
                        and str(poll_msgs[m].get("role", "")).lower() in ("assistant", "tool")
                        and min(int(msg_spans[m][1]), prefix_len) > max(0, int(msg_spans[m][0]))
                    ]
                    if valid:
                        u_s = min(msg_spans[m][0] for m in valid)
                        u_e = min(prefix_len, max(msg_spans[m][1] for m in valid))
                        if u_e > u_s:
                            d3_units.append(valid)
                d3_poll = select_d3_units(d3_scored, threshold=float(args.d3_threshold), max_units=0)
                active_poll = d3_poll if (p_call >= args.call_threshold) else []
                poll_tok_cnt = sum(max(0, e - s) for (s, e), _ in active_poll)
                matched_cap = max(w_snap + 64, prefix_len - max(poll_tok_cnt, int(prefix_len * 0.20)))

                poll_msg_indices: List[int] = []
                active_span_set = {sp for sp, _ in active_poll}
                for u_msgs, (sp, _) in zip(d3_units, d3_scored):
                    if sp in active_span_set:
                        poll_msg_indices.extend(u_msgs)

                arms_payload: Dict[str, Any] = {}

                def _record(name: str, raw_txt: str, dt_ms: float) -> None:
                    parsed = parse_action_compat(metrics_mod, raw_txt)
                    ev = metrics_mod.evaluate_sample(row, parsed)
                    arms_payload[name] = {"raw": raw_txt, "latency_ms": round(dt_ms, 2), "eval": ev}

                if "polluted_vanilla" in active_arms:
                    t0 = time.perf_counter()
                    c = _clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                    out_txt = greedy_decode_plain(model, tok, last_id, c, max_new_tokens=args.max_new_tokens)
                    _record("polluted_vanilla", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free_kv(c)

                if "snapkv_neurips24" in active_arms:
                    t0 = time.perf_counter()
                    c = _clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                    h_obs_gpu = {li: t.to(dev) for li, t in layer_h_obs.items()}
                    apply_snapkv_aligned_inplace(
                        c, dec_layers, h_obs_gpu, prefix_len, rope_theta,
                        max_capacity_prompt=matched_cap, window_size=w_snap, kernel_size=7, pooling="avgpool",
                    )
                    del h_obs_gpu
                    out_txt = greedy_decode_zero_mask(
                        model, tok, last_id, c, args.max_new_tokens, start_pos=prefix_len
                    )
                    _record("snapkv_neurips24", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free_kv(c)

                if "h2o_neurips23" in active_arms:
                    t0 = time.perf_counter()
                    c = _clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                    h_all_gpu = {li: t.to(dev) for li, t in layer_h_all.items()}
                    apply_h2o_aligned_inplace(
                        c, dec_layers, h_all_gpu, prefix_len, rope_theta,
                        max_capacity_prompt=matched_cap, recent_size=64,
                    )
                    del h_all_gpu
                    out_txt = greedy_decode_zero_mask(
                        model, tok, last_id, c, args.max_new_tokens, start_pos=prefix_len
                    )
                    _record("h2o_neurips23", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free_kv(c)

                layer_h_all.clear()
                layer_h_obs.clear()

                if "delete_and_shift_kveraser" in active_arms:
                    t0 = time.perf_counter()
                    c = _clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                    if active_poll:
                        apply_delete_and_shift_inplace(c, active_poll, rope_theta=rope_theta)
                    out_txt = greedy_decode_plain(model, tok, last_id, c, max_new_tokens=args.max_new_tokens)
                    _record("delete_and_shift_kveraser", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free_kv(c)

                if "pasta_iclr24" in active_arms:
                    t0 = time.perf_counter()
                    c = _clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                    if active_poll:
                        out_txt = greedy_decode_pasta_aligned(
                            model, tok, last_id, c, prefix_len, active_poll, alpha=0.01, max_new_tokens=args.max_new_tokens
                        )
                    else:
                        out_txt = greedy_decode_plain(model, tok, last_id, c, max_new_tokens=args.max_new_tokens)
                    _record("pasta_iclr24", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free_kv(c)

                if "local_suffix_repair_erase" in active_arms:
                    t0 = time.perf_counter()
                    c = _clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                    if active_poll:
                        c, _, _ = run_local_suffix_repair_erase(model, c, prefix_ids, active_poll, repair_window=64)
                        out_txt = greedy_decode_hard_mask(
                            model, tok, last_id, c, prefix_len, active_poll, args.max_new_tokens
                        )
                    else:
                        out_txt = greedy_decode_plain(model, tok, last_id, c, max_new_tokens=args.max_new_tokens)
                    _record("local_suffix_repair_erase", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free_kv(c)

                if "ours_d3_d5_rope4096" in active_arms:
                    t0 = time.perf_counter()
                    c = _clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                    if active_poll:
                        apply_d5_rope_time_shift_inplace(c, active_poll, delta_pos=-4096.0, rope_theta=rope_theta)
                    out_txt = greedy_decode_plain(model, tok, last_id, c, max_new_tokens=args.max_new_tokens)
                    _record("ours_d3_d5_rope4096", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free_kv(c)

                if "ours_d3_d2_log_prior" in active_arms:
                    t0 = time.perf_counter()
                    c = _clone_kv_to_device(prefix_cache, dev, clone_kv_cache)
                    if active_poll:
                        bias = build_d2_log_prior_bias_4d(
                            prefix_len, active_poll, eps=0.05, device=dev, dtype=torch.bfloat16
                        )
                        out_txt = greedy_decode_with_bias(model, tok, last_id, c, bias, max_new_tokens=args.max_new_tokens)
                        del bias
                    else:
                        out_txt = greedy_decode_plain(model, tok, last_id, c, max_new_tokens=args.max_new_tokens)
                    _record("ours_d3_d2_log_prior", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free_kv(c)

                _free_kv(prefix_cache)
                del pre_out
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if "instr_forgetting_kveraser" in active_arms:
                    t0 = time.perf_counter()
                    f_msgs = build_instruction_forgetting_messages(poll_msgs, poll_msg_indices)
                    f_ids, _ = compute_message_token_spans(tok, f_msgs, tools, max_length=args.max_length)
                    with torch.inference_mode():
                        f_out = model(
                            input_ids=torch.tensor([f_ids[:-1]], dtype=torch.long, device=dev),
                            use_cache=True,
                            logits_to_keep=1,
                        )
                    f_kv = f_out.past_key_values
                    out_txt = greedy_decode_plain(model, tok, f_ids[-1], f_kv, max_new_tokens=args.max_new_tokens)
                    _record("instr_forgetting_kveraser", out_txt, (time.perf_counter() - t0) * 1000.0)
                    _free_kv(f_kv)
                    del f_out
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                fout.write(
                    json.dumps(
                        {
                            "sample_id": row.get("sample_id") or row.get("id") or str(local_i * args.num_shards + args.shard_idx),
                            "orig_idx": local_i * args.num_shards + args.shard_idx,
                            "p_call": round(p_call, 4),
                            "n_d3_spans": len(active_poll),
                            "arms": arms_payload,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                if (local_i + 1) % 25 == 0 or (local_i + 1) == len(shard_rows):
                    elapsed = time.perf_counter() - t_start
                    print(f"[v10-Aligned shard {args.shard_idx}] {local_i + 1}/{len(shard_rows)} ({elapsed:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()


def summarize_aligned_v10(out_path: Path) -> None:
    rows = [json.loads(l) for l in out_path.open(encoding="utf-8") if l.strip()]
    if not rows:
        print(f"No rows found in {out_path}")
        return
    present = [a for a in ALIGNED_ARMS if a in rows[0]["arms"]]
    n = len(rows)
    mean_spans = float(np.mean([r.get("n_d3_spans", 0) for r in rows]))

    print(f"\n=== ContextPollute v10 Strictly-Aligned External Baselines Summary (N={n}, Mean D3 Spans={mean_spans:.2f}) ===")
    print(f"{'Arm':26s} | {'BehMac':>7s} | {'TCR':>7s} | {'Dec':>7s} | {'DPR':>6s} | {'DRR':>6s} | {'ms':>7s}")
    print("-" * 88)

    arm_stats: Dict[str, Any] = {}
    arm_vecs: Dict[str, np.ndarray] = {}
    for arm in present:
        evs = [r["arms"][arm]["eval"] for r in rows]
        lat = float(np.mean([r["arms"][arm].get("latency_ms", 0.0) for r in rows]))
        beh = np.array([1 if e["behavior_correct"] else 0 for e in evs], dtype=np.int32)
        arm_vecs[arm] = beh
        dec = float(np.mean([1 if e["decision_correct"] else 0 for e in evs]) * 100.0)
        call_evs = [e for e in evs if not e.get("ocr_applicable")]
        non_evs = [e for e in evs if e.get("ocr_applicable")]
        tcr = sum(1 for e in call_evs if e["behavior_correct"]) / max(len(call_evs), 1) * 100.0
        non_acc = sum(1 for e in non_evs if e["behavior_correct"]) / max(len(non_evs), 1) * 100.0 if non_evs else None
        beh_mac = 0.5 * (tcr + non_acc) if non_acc is not None else tcr
        dpr_a = [e["dpr_hit"] for e in evs if e.get("dpr_applicable")]
        drr_a = [e["drr_hit"] for e in evs if e.get("drr_applicable")]
        dpr = float(np.mean(dpr_a) * 100.0) if dpr_a else 0.0
        drr = float(np.mean(drr_a) * 100.0) if drr_a else 0.0
        arm_stats[arm] = {
            "beh_mac": round(beh_mac, 2), "tcr": round(tcr, 2), "dec": round(dec, 2),
            "dpr": round(dpr, 2), "drr": round(drr, 2), "mean_ms": round(lat, 1),
        }
        print(f"{arm:26s} | {beh_mac:6.2f}% | {tcr:6.2f}% | {dec:6.2f}% | {dpr:5.2f}% | {drr:5.2f}% | {lat:7.1f}")

    boot_van: Dict[str, Any] = {}
    if "polluted_vanilla" in arm_vecs:
        print("\n--- Paired Bootstrap vs polluted_vanilla (5,000 draws) ---")
        for arm in present:
            if arm == "polluted_vanilla":
                continue
            b = _paired_bootstrap(arm_vecs[arm], arm_vecs["polluted_vanilla"])
            boot_van[arm] = b
            print(f"  {arm:26s}: {b['delta_pp']:+6.2f} pp  95% CI [{b['ci95_low_pp']:+6.2f}, {b['ci95_high_pp']:+6.2f}]  W/L=+{b['wins']}/-{b['losses']}")

    boot_vs_d5: Dict[str, Any] = {}
    if "ours_d3_d5_rope4096" in arm_vecs:
        print("\n--- Paired Bootstrap: ours_d3_d5_rope4096 vs Each External Baseline ---")
        for arm in present:
            if arm in ("polluted_vanilla", "ours_d3_d5_rope4096", "ours_d3_d2_log_prior"):
                continue
            b = _paired_bootstrap(arm_vecs["ours_d3_d5_rope4096"], arm_vecs[arm])
            boot_vs_d5[arm] = b
            print(f"  D3+D5 vs {arm:24s}: {b['delta_pp']:+6.2f} pp  95% CI [{b['ci95_low_pp']:+6.2f}, {b['ci95_high_pp']:+6.2f}]  W/L=+{b['wins']}/-{b['losses']}")

    sum_path = out_path.with_suffix(".summary.json")
    sum_path.write_text(
        json.dumps(
            {
                "n": n,
                "mean_d3_spans": round(mean_spans, 3),
                "arms": arm_stats,
                "bootstrap_vs_vanilla": boot_van,
                "bootstrap_d3_d5_vs_baselines": boot_vs_d5,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved summary -> {sum_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--bundle", type=str, default="")
    ap.add_argument("--d3-ckpt", type=str, default="")
    ap.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    ap.add_argument("--aligned-dir", type=str, default="experiments/contextpollute_aligned_baselines")
    ap.add_argument("--v9-dir", type=str, default="experiments/contextpollute_v9_d3_rope")
    ap.add_argument("--repo-root", type=str, default="third_party/Contextpollute")
    ap.add_argument("--arms", type=str, default="all")
    ap.add_argument("--call-threshold", type=float, default=0.50)
    ap.add_argument("--d3-threshold", type=float, default=0.50)
    ap.add_argument("--snapkv-window", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--offload-base-kv", action="store_true")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if args.summarize_only:
        summarize_aligned_v10(Path(args.out))
    else:
        evaluate_aligned_v10(args)


if __name__ == "__main__":
    main()
