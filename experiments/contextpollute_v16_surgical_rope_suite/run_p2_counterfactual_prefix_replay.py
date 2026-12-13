#!/usr/bin/env python3
"""Plan 2: Counterfactual Prefix Replay (Rebuild Short Tool-Name KV on Untouched Original History).

Tests whether D5's intervention propagates through the newly generated tool-name KV into the
argument phase (connecting directly to Causal Suffix Audit):
  1. Generate tool name under D5 (-4096 * p_i) until `"arguments": {` (or `"parameters": {`).
  2. Discard the D5-tainted KV of those newly generated short tool-name tokens (~8-15 tokens).
  3. Teacher-force replay those exact tool-name tokens in a single forward pass onto the
     100% UNTOUCHED Original Prefix KV (zero re-prefill of history!).
  4. Continue greedy decoding the arguments.

Core 2x2+1 comparison (on BOTH Polluted and Clean views):
  - vanilla:                  Baseline
  - d5_full:                  Hist KV Restored = No,  Gen KV Rebuilt = No
  - v15_inplace_restore:      Hist KV Restored = Yes, Gen KV Rebuilt = No
  - p2_prefix_replay:         Hist KV Restored = Yes, Gen KV Rebuilt = Yes (100% clean replay)
  - p2_prefix_replay_half_d5: Hist KV Half-Aged (-2048p), Gen KV Rebuilt = Yes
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

from surgical_rope_common import (
    ArgPhaseDetector,
    apply_head_weighted_rope_inplace,
    clone_kv_to_device,
    collect_eos_ids,
    free_kv,
    get_inv_freq,
    offload_kv_to_cpu,
    print_dual_view_summary,
)


def decode_prefix_replay(
    model: Any,
    tok: Any,
    last_token_id: int,
    kv_orig_cpu_or_gpu: Any,
    active_spans: Sequence[Tuple[Tuple[int, int], float]],
    clone_fn: Any,
    *,
    mode: str,
    delta_pos: float = -4096.0,
    inv_freq: Optional[torch.Tensor] = None,
    rope_theta: float = 1000000.0,
    start_layer_frac: float = 0.15,
    max_new_tokens: int = 192,
) -> Tuple[str, Dict[str, Any]]:
    """Run one arm of Plan 2 (vanilla / d5_full / v15_inplace_restore / p2_prefix_replay / p2_prefix_replay_half_d5)."""
    dev = model.device
    eos_ids = collect_eos_ids(tok)
    c = clone_kv_to_device(kv_orig_cpu_or_gpu, dev, clone_fn)

    if mode != "vanilla" and active_spans:
        apply_head_weighted_rope_inplace(
            c, active_spans, delta_pos=delta_pos, inv_freq=inv_freq,
            rope_theta=rope_theta, start_layer_frac=start_layer_frac,
        )

    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []
    arg_det = ArgPhaseDetector()
    replayed = False
    n_replayed = 0
    replay_ms = 0.0

    try:
        with torch.no_grad():
            for _step in range(max_new_tokens):
                out = model(input_ids=cur_token, past_key_values=c, use_cache=True, logits_to_keep=1)
                c = out.past_key_values
                nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
                if nxt in eos_ids:
                    break
                gen_ids.append(nxt)
                cur_token = torch.tensor([[nxt]], dtype=torch.long, device=dev)

                if mode in ("v15_inplace_restore", "p2_prefix_replay", "p2_prefix_replay_half_d5") and active_spans and not replayed:
                    piece = tok.decode([nxt], skip_special_tokens=False)
                    if arg_det.feed(piece):
                        replayed = True
                        if dev.type == "cuda":
                            torch.cuda.synchronize(dev)
                        t_r0 = time.perf_counter()
                        if mode == "v15_inplace_restore":
                            # Restore historical KV in-place, keep D5-tainted generated KV as-is
                            if active_spans:
                                apply_head_weighted_rope_inplace(
                                    c, active_spans, delta_pos=-float(delta_pos), inv_freq=inv_freq,
                                    rope_theta=rope_theta, start_layer_frac=start_layer_frac,
                                )
                        else:
                            # Plan 2: discard D5-tainted generated KV and replay [last_token_id] + gen_ids[:-1]
                            # on untouched Original Prefix KV (or 50%-aged KV for half_d5)
                            free_kv(c)
                            c = clone_kv_to_device(kv_orig_cpu_or_gpu, dev, clone_fn)
                            if mode == "p2_prefix_replay_half_d5" and active_spans:
                                apply_head_weighted_rope_inplace(
                                    c, active_spans, delta_pos=0.5 * float(delta_pos), inv_freq=inv_freq,
                                    rope_theta=rope_theta, start_layer_frac=start_layer_frac,
                                )
                            replay_seq = [last_token_id] + gen_ids[:-1]
                            n_replayed = len(replay_seq)
                            rep_ids = torch.tensor([replay_seq], dtype=torch.long, device=dev)
                            rep_out = model(input_ids=rep_ids, past_key_values=c, use_cache=True, logits_to_keep=1)
                            c = rep_out.past_key_values
                            # cur_token is already gen_ids[-1], ready to predict the first argument key token!
                        if dev.type == "cuda":
                            torch.cuda.synchronize(dev)
                        replay_ms = (time.perf_counter() - t_r0) * 1000.0
    finally:
        free_kv(c)

    return tok.decode(gen_ids, skip_special_tokens=True), {
        "n_tokens": len(gen_ids),
        "replayed": bool(replayed),
        "n_replayed_tokens": int(n_replayed),
        "replay_ms": round(replay_ms, 2),
    }


@torch.inference_mode()
def run_p2(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    sys.path.insert(0, str(Path(args.v9_dir).resolve()))
    from run_contextpollute_dual_gate_probe import compute_message_token_spans, get_decoder_layers, get_pre_mlp_module
    from run_contextpollute_gated_eval import build_atomic_tool_turns, clone_kv_cache, load_official_metrics, parse_action_compat
    from d3_rope_unified import load_d3_gate_bundle, score_units_d3, select_d3_units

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

                    arms_out: Dict[str, Any] = {}
                    for arm in ("vanilla", "d5_full", "v15_inplace_restore", "p2_prefix_replay", "p2_prefix_replay_half_d5"):
                        t0 = time.perf_counter()
                        raw, meta = decode_prefix_replay(
                            model, tok, last_id, kv_base, active_spans, clone_kv_cache, mode=arm,
                            delta_pos=float(args.delta_pos), inv_freq=inv_freq, rope_theta=rope_theta,
                            start_layer_frac=args.start_layer_frac, max_new_tokens=args.max_new_tokens,
                        )
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        ev = metrics_mod.evaluate_sample(row, parse_action_compat(metrics_mod, raw))
                        arms_out[arm] = {"raw": raw, "latency_ms": round(dt_ms, 2), "meta": meta, "eval": ev}

                    free_kv(kv_base)
                    rec["views"][view_name] = {"n_spans": len(active_spans), "arms": arms_out}

                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                if (local_i + 1) % 20 == 0 or (local_i + 1) == len(shard_rows):
                    gc.collect()
                    print(f"[Plan2 shard {args.shard_idx}] {local_i + 1}/{len(shard_rows)} ({time.perf_counter() - t_start:.1f}s)", flush=True)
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
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    if args.summarize_only:
        rows = [json.loads(l) for l in Path(args.out).open(encoding="utf-8") if l.strip()]
        print_dual_view_summary("p2", rows, args)
        for v in ("polluted", "clean"):
            ms_l = [r["views"][v]["arms"]["p2_prefix_replay"]["meta"]["replay_ms"] for r in rows if v in r.get("views", {}) and r["views"][v]["arms"]["p2_prefix_replay"]["meta"]["replayed"]]
            nt_l = [r["views"][v]["arms"]["p2_prefix_replay"]["meta"]["n_replayed_tokens"] for r in rows if v in r.get("views", {}) and r["views"][v]["arms"]["p2_prefix_replay"]["meta"]["replayed"]]
            if ms_l:
                print(f"  [{v.upper()}] Prefix Replay overhead: {np.mean(ms_l):.2f} ms for {np.mean(nt_l):.1f} replayed tokens")
    else:
        run_p2(args)


if __name__ == "__main__":
    main()
