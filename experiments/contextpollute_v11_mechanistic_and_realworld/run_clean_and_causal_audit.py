#!/usr/bin/env python3
"""Clean-View Zero-Harm Audit + Counterfactual Causal Necessity + RoPE Delta Phase-Cliff Sweep.

Runs on ContextPollute OOD-600 (or val1121) using frozen `v4_method_bundle.pt` + `d3_listwise_gate.pt`:
  Mode A (`--mode clean_causal`):
    1. Clean-View Zero-Harm (on `original_context`):
       - original_vanilla
       - original_d3_d5_neg4096  (checks false-positive trigger rate & zero-harm on clean dialogues)
       - original_d3_d2_logprior
    2. Counterfactual Causal Necessity & Directionality (on `polluted_context`):
       - polluted_vanilla
       - d3_d5_neg4096           (ours: target D3 polluted span, Delta = -4096)
       - d3_d5_pos4096           (opposite-sign control: target D3 span, Delta = +4096)
       - random_clean_d5_neg4096 (spatial control: same Delta = -4096 on a random NON-polluted turn)
  Mode B (`--mode delta_sweep`):
    Sweeps `--sweep-deltas` (default: -512,-1024,-2048,-4096,-8192,-16384) on `polluted_context`
    to map the exact cross-family RoPE safe isometric window & phase-aliasing cliff.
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


def _clone_kv_to_device(src: Any, device: torch.device, clone_fn: Any) -> Any:
    dst = clone_fn(src)
    if hasattr(dst, "layers"):
        for ly in dst.layers:
            if ly.keys is not None and ly.keys.device != device:
                ly.keys = ly.keys.to(device)
                ly.values = ly.values.to(device)
    elif hasattr(dst, "key_cache"):
        for i in range(len(dst.key_cache)):
            if dst.key_cache[i].device != device:
                dst.key_cache[i] = dst.key_cache[i].to(device)
                dst.value_cache[i] = dst.value_cache[i].to(device)
    return dst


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


def run_eval(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    sys.path.insert(0, str(Path(args.v9_dir).resolve()))

    from run_contextpollute_dual_gate_probe import (
        compute_message_token_spans,
        get_decoder_layers,
        get_pre_mlp_module,
    )
    from run_contextpollute_gated_eval import (
        build_atomic_tool_turns,
        clone_kv_cache,
        load_official_metrics,
        parse_action_compat,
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
    dev_map = {"": "cuda:0"} if torch.cuda.is_available() else None
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map=dev_map,
        attn_implementation="sdpa",
        trust_remote_code=True,
        local_files_only=True,
    )
    model.eval()
    dev = model.device
    dec_layers = get_decoder_layers(model)
    rope_params = getattr(model.config, "rope_parameters", None)
    rope_theta = float(
        (rope_params.get("rope_theta") if isinstance(rope_params, dict) and "rope_theta" in rope_params else None)
        or getattr(model.config, "rope_theta", 1000000.0)
    )

    probe_buf: Dict[int, torch.Tensor] = {}
    cap_probe = [False]
    handles = []
    for li in hook_layers:
        def _mk(idx: int):
            def _h(_m, inp):
                if cap_probe[0]:
                    probe_buf[idx] = inp[0][0].detach().to(torch.float32).cpu()
            return _h
        handles.append(get_pre_mlp_module(dec_layers[li]).register_forward_pre_hook(_mk(li)))

    def _prefill_and_score(msgs: List[Dict[str, Any]], tools: Any):
        full_ids, msg_spans = compute_message_token_spans(tok, msgs, tools, max_length=args.max_length)
        if len(full_ids) < 12:
            return None
        prefix_ids, last_id = full_ids[:-1], full_ids[-1]
        prefix_len = len(prefix_ids)

        probe_buf.clear()
        cap_probe[0] = True
        with torch.inference_mode():
            pre_out = model(
                input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev),
                use_cache=True,
                logits_to_keep=1,
            )
        prefix_cache = pre_out.past_key_values
        d3_prefix_h = [probe_buf[li].clone() for li in d3_rcpt_layers]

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
            msgs, msg_spans, prefix_len, d3_prefix_h,
            d3_bundle["full_gate"], build_atomic_tool_turns, hq_list=hq_d3,
        )
        d3_poll = select_d3_units(d3_scored, threshold=float(args.d3_threshold), max_units=0)
        active = d3_poll if (p_call >= args.call_threshold) else []
        del pre_out
        return prefix_cache, last_id, prefix_len, p_call, d3_scored, active

    sweep_deltas = [float(x.strip()) for x in args.sweep_deltas.split(",") if x.strip()]
    rng = np.random.default_rng(args.seed + args.shard_idx)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    try:
        with out_path.open("w", encoding="utf-8") as fout:
            for local_i, row in enumerate(shard_rows):
                tools = row.get("current_tools") or row.get("tools") or None
                arms_payload: Dict[str, Any] = {}
                meta: Dict[str, Any] = {"sample_id": row.get("sample_id") or row.get("id") or str(local_i)}

                def _rec(name: str, raw_txt: str, dt_ms: float) -> None:
                    parsed = parse_action_compat(metrics_mod, raw_txt)
                    ev = metrics_mod.evaluate_sample(row, parsed)
                    arms_payload[name] = {"latency_ms": round(dt_ms, 2), "eval": ev}

                # --- Part 1: Clean-View Zero-Harm Audit (original_context) ---
                if args.mode == "clean_causal" and row.get("original_context"):
                    clean_res = _prefill_and_score(row["original_context"], tools)
                    if clean_res is not None:
                        kv_c, last_c, plen_c, pcall_c, _, active_c = clean_res
                        meta["clean_n_triggered_spans"] = len(active_c)

                        t0 = time.perf_counter()
                        c = _clone_kv_to_device(kv_c, dev, clone_kv_cache)
                        _rec("original_vanilla", greedy_decode_plain(model, tok, last_c, c, max_new_tokens=args.max_new_tokens), (time.perf_counter() - t0) * 1000.0)
                        _free_kv(c)

                        t0 = time.perf_counter()
                        c = _clone_kv_to_device(kv_c, dev, clone_kv_cache)
                        if active_c:
                            apply_d5_rope_time_shift_inplace(c, active_c, delta_pos=-4096.0, rope_theta=rope_theta)
                        _rec("original_d3_d5_neg4096", greedy_decode_plain(model, tok, last_c, c, max_new_tokens=args.max_new_tokens), (time.perf_counter() - t0) * 1000.0)
                        _free_kv(c)

                        t0 = time.perf_counter()
                        c = _clone_kv_to_device(kv_c, dev, clone_kv_cache)
                        if active_c:
                            bias = build_d2_log_prior_bias_4d(plen_c, active_c, eps=0.05, device=dev, dtype=torch.bfloat16)
                            txt = greedy_decode_with_bias(model, tok, last_c, c, bias, max_new_tokens=args.max_new_tokens)
                            del bias
                        else:
                            txt = greedy_decode_plain(model, tok, last_c, c, max_new_tokens=args.max_new_tokens)
                        _rec("original_d3_d2_logprior", txt, (time.perf_counter() - t0) * 1000.0)
                        _free_kv(c)
                        _free_kv(kv_c)
                        gc.collect()

                # --- Part 2: Polluted-View Counterfactual Causal Controls OR Delta Sweep ---
                poll_res = _prefill_and_score(row["polluted_context"], tools)
                if poll_res is None:
                    continue
                kv_p, last_p, plen_p, pcall_p, scored_p, active_p = poll_res
                meta["poll_n_d3_spans"] = len(active_p)

                t0 = time.perf_counter()
                c = _clone_kv_to_device(kv_p, dev, clone_kv_cache)
                _rec("polluted_vanilla", greedy_decode_plain(model, tok, last_p, c, max_new_tokens=args.max_new_tokens), (time.perf_counter() - t0) * 1000.0)
                _free_kv(c)

                if args.mode == "clean_causal":
                    # Target D3 polluted span: Delta = -4096
                    t0 = time.perf_counter()
                    c = _clone_kv_to_device(kv_p, dev, clone_kv_cache)
                    if active_p:
                        apply_d5_rope_time_shift_inplace(c, active_p, delta_pos=-4096.0, rope_theta=rope_theta)
                    _rec("d3_d5_neg4096", greedy_decode_plain(model, tok, last_p, c, max_new_tokens=args.max_new_tokens), (time.perf_counter() - t0) * 1000.0)
                    _free_kv(c)

                    # Opposite-sign control: Delta = +4096 on D3 polluted span
                    t0 = time.perf_counter()
                    c = _clone_kv_to_device(kv_p, dev, clone_kv_cache)
                    if active_p:
                        apply_d5_rope_time_shift_inplace(c, active_p, delta_pos=+4096.0, rope_theta=rope_theta)
                    _rec("d3_d5_pos4096", greedy_decode_plain(model, tok, last_p, c, max_new_tokens=args.max_new_tokens), (time.perf_counter() - t0) * 1000.0)
                    _free_kv(c)

                    # Spatial negative control: same Delta = -4096 on random NON-polluted unit
                    active_set = {sp for sp, _ in active_p}
                    non_poll = [sp for sp, _ in scored_p if sp not in active_set]
                    rand_spans: List[Tuple[Tuple[int, int], float]] = []
                    if active_p and non_poll:
                        k = min(len(active_p), len(non_poll))
                        chosen_idx = rng.choice(len(non_poll), size=k, replace=False)
                        rand_spans = [(non_poll[int(ci)], 0.95) for ci in chosen_idx]
                    t0 = time.perf_counter()
                    c = _clone_kv_to_device(kv_p, dev, clone_kv_cache)
                    if rand_spans:
                        apply_d5_rope_time_shift_inplace(c, rand_spans, delta_pos=-4096.0, rope_theta=rope_theta)
                    _rec("random_clean_d5_neg4096", greedy_decode_plain(model, tok, last_p, c, max_new_tokens=args.max_new_tokens), (time.perf_counter() - t0) * 1000.0)
                    _free_kv(c)

                elif args.mode == "delta_sweep":
                    for delta in sweep_deltas:
                        arm_name = f"d3_d5_delta_{int(delta)}"
                        t0 = time.perf_counter()
                        c = _clone_kv_to_device(kv_p, dev, clone_kv_cache)
                        if active_p:
                            apply_d5_rope_time_shift_inplace(c, active_p, delta_pos=delta, rope_theta=rope_theta)
                        _rec(arm_name, greedy_decode_plain(model, tok, last_p, c, max_new_tokens=args.max_new_tokens), (time.perf_counter() - t0) * 1000.0)
                        _free_kv(c)

                _free_kv(kv_p)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                meta["arms"] = arms_payload
                fout.write(json.dumps(meta, ensure_ascii=False) + "\n")
                if (local_i + 1) % 25 == 0 or (local_i + 1) == len(shard_rows):
                    print(f"[v11-{args.mode} shard {args.shard_idx}] {local_i + 1}/{len(shard_rows)} ({time.perf_counter() - t_start:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()


def summarize(out_path: Path) -> None:
    rows = [json.loads(l) for l in out_path.open(encoding="utf-8") if l.strip()]
    if not rows:
        return
    arms = list(rows[0]["arms"].keys())
    n = len(rows)
    clean_fp = float(np.mean([1.0 if r.get("clean_n_triggered_spans", 0) > 0 else 0.0 for r in rows]) * 100.0)
    print(f"\n=== v11 Clean-View & Causal / Delta-Sweep Summary (N={n}, Clean FP Trigger Rate={clean_fp:.2f}%) ===")
    print(f"{'Arm':26s} | {'BehMac':>7s} | {'Dec':>7s} | {'DPR':>6s} | {'DRR':>6s} | {'ms':>7s}")
    print("-" * 74)
    stats: Dict[str, Any] = {}
    vecs: Dict[str, np.ndarray] = {}
    for arm in arms:
        evs = [r["arms"][arm]["eval"] for r in rows if arm in r["arms"]]
        lat = float(np.mean([r["arms"][arm]["latency_ms"] for r in rows if arm in r["arms"]]))
        beh = np.array([1 if e["behavior_correct"] else 0 for e in evs], dtype=np.int32)
        vecs[arm] = beh
        dec = float(np.mean([1 if e["decision_correct"] else 0 for e in evs]) * 100.0)
        dpr_a = [e["dpr_hit"] for e in evs if e.get("dpr_applicable")]
        drr_a = [e["drr_hit"] for e in evs if e.get("drr_applicable")]
        dpr = float(np.mean(dpr_a) * 100.0) if dpr_a else 0.0
        drr = float(np.mean(drr_a) * 100.0) if drr_a else 0.0
        acc = float(beh.mean() * 100.0)
        stats[arm] = {"beh_mac": round(acc, 2), "dec": round(dec, 2), "dpr": round(dpr, 2), "drr": round(drr, 2), "mean_ms": round(lat, 1)}
        print(f"{arm:26s} | {acc:6.2f}% | {dec:6.2f}% | {dpr:5.2f}% | {drr:5.2f}% | {lat:7.1f}")

    boots: Dict[str, Any] = {}
    if "original_vanilla" in vecs and "original_d3_d5_neg4096" in vecs:
        b = _paired_bootstrap(vecs["original_d3_d5_neg4096"], vecs["original_vanilla"])
        boots["original_d3_d5_vs_original_vanilla"] = b
        print(f"\nClean-View Zero-Harm (D3+D5 vs Original Vanilla): {b['delta_pp']:+.2f} pp  95% CI [{b['ci95_low_pp']:+.2f}, {b['ci95_high_pp']:+.2f}]  W/L=+{b['wins']}/-{b['losses']}")
    if "polluted_vanilla" in vecs:
        print("\n--- Paired Bootstrap vs polluted_vanilla ---")
        for arm in arms:
            if arm.startswith("original_") or arm == "polluted_vanilla":
                continue
            b = _paired_bootstrap(vecs[arm], vecs["polluted_vanilla"])
            boots[f"{arm}_vs_polluted_vanilla"] = b
            print(f"  {arm:26s}: {b['delta_pp']:+6.2f} pp  95% CI [{b['ci95_low_pp']:+6.2f}, {b['ci95_high_pp']:+6.2f}]  W/L=+{b['wins']}/-{b['losses']}")

    out_path.with_suffix(".summary.json").write_text(
        json.dumps({"n": n, "clean_fp_trigger_pct": round(clean_fp, 2), "arms": stats, "bootstrap": boots}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["clean_causal", "delta_sweep"], default="clean_causal")
    ap.add_argument("--data", type=str, default="")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--bundle", type=str, default="")
    ap.add_argument("--d3-ckpt", type=str, default="")
    ap.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    ap.add_argument("--v9-dir", type=str, default="experiments/contextpollute_v9_d3_rope")
    ap.add_argument("--repo-root", type=str, default="third_party/Contextpollute")
    ap.add_argument("--sweep-deltas", type=str, default="-512,-1024,-2048,-4096,-8192,-16384")
    ap.add_argument("--call-threshold", type=float, default=0.50)
    ap.add_argument("--d3-threshold", type=float, default=0.50)
    ap.add_argument("--max-length", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--offload-base-kv", action="store_true")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if args.summarize_only:
        summarize(Path(args.out))
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
