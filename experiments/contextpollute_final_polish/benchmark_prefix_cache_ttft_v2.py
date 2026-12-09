#!/usr/bin/env python3
"""Prefix-Cache Hit Rate & TTFT System Benchmark v2 (GPU-Resident Gating + Position Sweep).

Fixes two measurement artifacts from v1:
  1. Eliminates the redundant 36-layer forward pass (`c_gate`) and CPU float32 pooling
     inside `gate_ms`. In production multi-turn serving, per-message mean hidden states
     `h_msg_means` ([M, D], ~60 KB) are cached on GPU as each turn is prefilled, and
     the query representation `hq` is read directly from the final prefix token—so
     Dual-Gate scoring is a single vectorized GPU matmul (< 1 ms).
  2. Adds a controlled pollution-position sweep (`25%`, `50%`, `75%` prefix hit)
     alongside the natural `val.jsonl` insertion position (~86% prefix hit), matching
     realistic multi-turn agent histories where pollution enters early or mid-trajectory.

Usage on node01 (single RTX 4090):
    CUDA_VISIBLE_DEVICES=0 python3 benchmark_prefix_cache_ttft_v2.py \
      --data third_party/Contextpollute/data/val.jsonl \
      --model models/Qwen3-4B \
      --bundle results/contextpollute_dual_gate_v3_qwen4b/dual_gate_bundle.pt \
      --v3-dir experiments/contextpollute_dual_gate_v3 \
      --max-samples 100 --decode-tokens 32 \
      --out results/contextpollute_ttft_qwen4b_v2/ttft_summary.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def compute_prefix_cache_hit_rate(
    orig_len: int,
    poll_len: int,
    ins_tok_start: int,
    mode: str,
) -> float:
    """Fraction of prefill tokens served from KV prefix cache on a multi-turn hit."""
    if mode in ("dual_gate_kv_mask_decode_only", "dual_gate_soft_v_decode_only"):
        return 1.0 if poll_len > 1 else 0.0
    if mode == "text_edit_reprefill":
        if orig_len <= 0:
            return 0.0
        return float(min(max(ins_tok_start, 0), orig_len)) / float(orig_len)
    raise ValueError(f"Unknown mode: {mode}")


def length_bucket(n_tokens: int) -> str:
    if n_tokens < 4096:
        return "<4k"
    if n_tokens < 8192:
        return "4k-8k"
    return "8k-16k"


def precompute_unit_summaries_gpu(
    poll_msgs: Sequence[Dict[str, Any]],
    msg_spans: Sequence[Tuple[int, int]],
    prefix_len: int,
    rcpt_prefix_h_gpu: torch.Tensor,
    atomic_closure: bool = True,
) -> Tuple[List[Tuple[int, int]], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute per-unit mean hidden states on GPU (done incrementally during prefill).

    Returns:
      unit_spans   : list of (tok_start, tok_end) for each candidate trajectory unit
      unit_means   : [U, D] float32 tensor on same device as rcpt_prefix_h_gpu
      unit_rel_pos : [U, 1] float32 tensor of normalized end positions
      ctx_mean     : [D] float32 tensor of prefix context mean
    """
    device = rcpt_prefix_h_gpu.device
    ctx_mean = rcpt_prefix_h_gpu.float().mean(dim=0)

    # Group messages into atomic (assistant, tool+) units matching v3 evaluation
    raw_units: List[Tuple[int, int]] = []
    n_msgs = min(len(poll_msgs), len(msg_spans))
    i = 0
    while i < n_msgs:
        role = str(poll_msgs[i].get("role", "")).lower()
        if role in ("system", "user"):
            i += 1
            continue
        s_tok, e_tok = msg_spans[i]
        if atomic_closure and role == "assistant":
            j = i + 1
            while j < n_msgs and str(poll_msgs[j].get("role", "")).lower() == "tool":
                e_tok = msg_spans[j][1]
                j += 1
            i = j
        else:
            i += 1
        s_tok = max(0, min(s_tok, prefix_len))
        e_tok = max(0, min(e_tok, prefix_len))
        if e_tok > s_tok:
            raw_units.append((s_tok, e_tok))

    if not raw_units:
        d = rcpt_prefix_h_gpu.shape[-1]
        return (
            [],
            torch.empty((0, d), dtype=torch.float32, device=device),
            torch.empty((0, 1), dtype=torch.float32, device=device),
            ctx_mean,
        )

    means = [rcpt_prefix_h_gpu[s:e].float().mean(dim=0) for s, e in raw_units]
    rel_pos = [float(e) / max(float(prefix_len), 1.0) for _, e in raw_units]
    unit_means = torch.stack(means, dim=0)
    unit_rel_pos = torch.tensor(rel_pos, dtype=torch.float32, device=device).unsqueeze(-1)
    ctx_mean = unit_means.mean(dim=0)
    return raw_units, unit_means, unit_rel_pos, ctx_mean


def score_units_gpu_fast(
    hq_dec: torch.Tensor,
    hq_rcpt: torch.Tensor,
    unit_spans: Sequence[Tuple[int, int]],
    unit_means: torch.Tensor,
    unit_rel_pos: torch.Tensor,
    ctx_mean: torch.Tensor,
    dec_w: torch.Tensor,
    dec_b: float,
    rcpt_w: torch.Tensor,
    rcpt_b: float,
    feature_mode: str = "domain_invariant",
    call_threshold: float = 0.5,
    receipt_threshold: float = 0.55,
    margin_over_median: float = 0.08,
    max_masked_units: int = 2,
) -> Tuple[float, List[Tuple[Tuple[int, int], float]]]:
    """Vectorized O(U) GPU-resident Dual-Gate scoring (< 1 ms)."""
    hq_dec_n = F.normalize(hq_dec.float(), p=2, dim=-1)
    p_call = float(torch.sigmoid(torch.dot(hq_dec_n, dec_w) + dec_b).item())
    if p_call < call_threshold or len(unit_spans) == 0:
        return p_call, []

    hq = F.normalize(hq_rcpt.float(), p=2, dim=-1).unsqueeze(0)  # [1, D]
    hm = F.normalize(unit_means, p=2, dim=-1)                    # [U, D]
    hc = F.normalize(ctx_mean.float(), p=2, dim=-1).unsqueeze(0) # [1, D]

    if feature_mode == "domain_invariant":
        cos_qm = (hm * hq).sum(dim=-1, keepdim=True)
        cos_mc = (hm * hc).sum(dim=-1, keepdim=True)
        feats = torch.cat(
            [hq.expand_as(hm) - hm, hm * hq, hm - hc.expand_as(hm), cos_qm, cos_mc, unit_rel_pos],
            dim=-1,
        )
    else:
        feats = torch.cat([hq.expand_as(hm), hm, hq.expand_as(hm) - hm, hm * hq], dim=-1)

    probs = torch.sigmoid(feats @ rcpt_w + rcpt_b)
    if len(unit_spans) >= 2 and margin_over_median > 0.0:
        median_p = float(probs.median().item())
        eff_thresh = max(receipt_threshold, median_p + margin_over_median)
    else:
        eff_thresh = receipt_threshold

    probs_list = probs.tolist()
    passing = [(sp, p) for sp, p in zip(unit_spans, probs_list) if p >= eff_thresh]
    passing.sort(key=lambda x: x[1], reverse=True)
    if max_masked_units > 0:
        passing = passing[:max_masked_units]
    passing.sort(key=lambda x: x[0][0])
    return p_call, passing


def aggregate_timing_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize TTFT, gate overhead, cache hit rate, and speedup overall & by length bucket."""
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        buckets["overall"].append(r)
        buckets[length_bucket(int(r["poll_tokens"]))].append(r)

    summary: Dict[str, Any] = {}
    for bname, sub in buckets.items():
        if not sub:
            continue
        arms_out: Dict[str, Any] = {}
        for arm in ("text_edit_reprefill", "dual_gate_kv_mask_decode_only", "dual_gate_soft_v_decode_only"):
            ttfts = [x[arm]["ttft_ms"] for x in sub]
            totals = [x[arm]["total_ms"] for x in sub]
            hits = [x[arm]["prefix_hit_rate"] * 100.0 for x in sub]
            gates = [x[arm].get("gate_ms", 0.0) for x in sub]
            arms_out[arm] = {
                "mean_ttft_ms": round(float(np.mean(ttfts)), 2),
                "median_ttft_ms": round(float(np.median(ttfts)), 2),
                "mean_total_ms": round(float(np.mean(totals)), 2),
                "mean_gate_ms": round(float(np.mean(gates)), 3),
                "mean_prefix_hit_pct": round(float(np.mean(hits)), 2),
            }
        ref_ttft = max(arms_out["text_edit_reprefill"]["mean_ttft_ms"], 1e-6)
        for arm in ("dual_gate_kv_mask_decode_only", "dual_gate_soft_v_decode_only"):
            arms_out[arm]["ttft_speedup_vs_reprefill"] = round(
                ref_ttft / max(arms_out[arm]["mean_ttft_ms"], 1e-6), 2
            )
        summary[bname] = {
            "n": len(sub),
            "mean_poll_tokens": round(float(np.mean([x["poll_tokens"] for x in sub])), 1),
            "arms": arms_out,
        }
    return summary


def aggregate_position_sweep(records: Sequence[Dict[str, Any]], positions: Sequence[float]) -> Dict[str, Any]:
    """Summarize TTFT & speedup when pollution occurs at controlled prefix fractions (e.g. 25%, 50%, 75%)."""
    out: Dict[str, Any] = {}
    soft_ttft = float(np.mean([r["dual_gate_soft_v_decode_only"]["ttft_ms"] for r in records]))
    mask_ttft = float(np.mean([r["dual_gate_kv_mask_decode_only"]["ttft_ms"] for r in records]))
    gate_ms = float(np.mean([r["dual_gate_soft_v_decode_only"]["gate_ms"] for r in records]))

    for frac in positions:
        key = f"pos_{int(round(frac * 100))}pct"
        vals = [r["position_sweep"][key]["reprefill_ttft_ms"] for r in records if key in r.get("position_sweep", {})]
        if not vals:
            continue
        rep_ms = float(np.mean(vals))
        out[key] = {
            "prefix_hit_pct": round(frac * 100.0, 1),
            "reprefill_ttft_ms": round(rep_ms, 2),
            "gate_ms": round(gate_ms, 3),
            "soft_v_ttft_ms": round(soft_ttft, 2),
            "kv_mask_ttft_ms": round(mask_ttft, 2),
            "soft_v_speedup": round(rep_ms / max(soft_ttft, 1e-6), 2),
            "kv_mask_speedup": round(rep_ms / max(mask_ttft, 1e-6), 2),
        }
    return out


def format_markdown_table(summary: Dict[str, Any], pos_sweep: Optional[Dict[str, Any]] = None) -> str:
    lines = [
        "### Natural Dataset Position (`val.jsonl`)",
        "| Bucket | N | Mean Toks | Arm | Prefix Hit (%) | Gate (ms) | TTFT (ms) | Speedup vs Re-Prefill | Total (ms) |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for bname in ("overall", "<4k", "4k-8k", "8k-16k"):
        if bname not in summary:
            continue
        b = summary[bname]
        for arm, m in b["arms"].items():
            sp = f"{m.get('ttft_speedup_vs_reprefill', 1.0):.2f}x"
            lines.append(
                f"| {bname} | {b['n']} | {b['mean_poll_tokens']:.0f} | `{arm}` | "
                f"{m['mean_prefix_hit_pct']:.1f}% | {m['mean_gate_ms']:.3f} | "
                f"{m['mean_ttft_ms']:.2f} | **{sp}** | {m['mean_total_ms']:.2f} |"
            )

    if pos_sweep:
        lines.extend([
            "",
            "### Controlled Pollution Position Sweep (Early / Mid / Late Multi-Turn History)",
            "| Pollution Position | Re-Prefill Prefix Hit | Re-Prefill TTFT (ms) | Gate (ms) | Soft-V TTFT (ms) | Soft-V Speedup | KV-Mask TTFT (ms) | KV-Mask Speedup |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for key, m in pos_sweep.items():
            lines.append(
                f"| `{key}` | {m['prefix_hit_pct']:.1f}% | {m['reprefill_ttft_ms']:.2f} | "
                f"{m['gate_ms']:.3f} | {m['soft_v_ttft_ms']:.2f} | **{m['soft_v_speedup']:.2f}x** | "
                f"{m['kv_mask_ttft_ms']:.2f} | **{m['kv_mask_speedup']:.2f}x** |"
            )
    return "\n".join(lines)


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _measure_reprefill_ttft(
    model: Any,
    orig_ids: List[int],
    keep_prefix_len: int,
    decode_tokens: int = 1,
) -> Tuple[float, float]:
    """Measure TTFT (and optional full decode total) when prefix [0:keep_prefix_len] hits cache
    and suffix [keep_prefix_len:] must be re-prefilled."""
    suffix_ids = orig_ids[keep_prefix_len:]
    if not suffix_ids:
        suffix_ids = orig_ids[-1:]
        keep_prefix_len = max(len(orig_ids) - 1, 0)

    with torch.inference_mode():
        if keep_prefix_len > 0:
            pre_keep = model(
                input_ids=torch.tensor([orig_ids[:keep_prefix_len]], dtype=torch.long, device=model.device),
                use_cache=True,
                logits_to_keep=1,
            ).past_key_values
        else:
            pre_keep = None
        _sync_cuda()
        t0 = time.perf_counter()
        o_re = model(
            input_ids=torch.tensor([suffix_ids], dtype=torch.long, device=model.device),
            past_key_values=pre_keep,
            use_cache=True,
            logits_to_keep=1,
        )
        _sync_cuda()
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        if decode_tokens > 1:
            c_re = o_re.past_key_values
            nxt = o_re.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            for _ in range(decode_tokens - 1):
                o_re = model(input_ids=nxt, past_key_values=c_re, use_cache=True, logits_to_keep=1)
                c_re = o_re.past_key_values
                nxt = o_re.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            _sync_cuda()
        total_ms = (time.perf_counter() - t0) * 1000.0
    return ttft_ms, total_ms


def run_gpu_benchmark(args: argparse.Namespace) -> None:
    if args.v3_dir is not None:
        sys.path.insert(0, str(args.v3_dir))
    from run_contextpollute_dual_gate_probe import (
        compute_message_token_spans,
        get_decoder_layers,
        get_pre_mlp_module,
        locate_inserted_message_span,
        render_chat,
    )
    from run_contextpollute_gated_eval import (
        apply_soft_value_scaling_inplace,
        clone_kv_cache,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    dec_layer = int(bundle["decision_layer"])
    rcpt_layer = int(bundle["receipt_layer"])
    feature_mode = str(bundle.get("receipt_feature_mode", "domain_invariant"))

    rows = [json.loads(l) for l in args.data.open(encoding="utf-8") if l.strip()]
    if args.max_samples > 0 and len(rows) > args.max_samples:
        rng = random.Random(args.seed)
        rows = list(rows)
        rng.shuffle(rows)
        rows = rows[: args.max_samples]

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()

    device = model.device
    dec_w = bundle["decision_weight"].float().to(device)
    dec_b = float(bundle["decision_bias"])
    rcpt_w = bundle["receipt_weight"].float().to(device)
    rcpt_b = float(bundle["receipt_bias"])

    dec_layers = get_decoder_layers(model)
    watch_layers = sorted({dec_layer, rcpt_layer})
    buf: Dict[int, torch.Tensor] = {}
    capture_enabled = [False]
    handles = []
    for li in watch_layers:
        mod = get_pre_mlp_module(dec_layers[li])

        def _make_h(layer_id: int):
            def _h(_m, inp):
                if capture_enabled[0] and inp:
                    # Keep on GPU! No CPU transfer inside timed path.
                    buf[layer_id] = inp[0][0].detach()
            return _h

        handles.append(mod.register_forward_pre_hook(_make_h(li)))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    sweep_fracs = [float(x) for x in args.position_sweep.split(",") if x.strip()] if args.position_sweep else []
    records: List[Dict[str, Any]] = []
    try:
        for idx, row in enumerate(rows):
            orig_msgs = row["original_context"]
            poll_msgs = row["polluted_context"]
            tools = row.get("current_tools") or row.get("tools") or None
            ins_s, _ = locate_inserted_message_span(orig_msgs, poll_msgs, row.get("source_span"))
            full_ids, msg_spans = compute_message_token_spans(tok, poll_msgs, tools, max_length=args.max_length)
            if len(full_ids) < 8 or len(full_ids) > args.max_length:
                continue

            orig_text = render_chat(tok, orig_msgs, tools, add_generation_prompt=True)
            orig_ids = tok.encode(orig_text, add_special_tokens=False)
            ins_tok_start = msg_spans[ins_s][0] if ins_s < len(msg_spans) else 0

            prefix_ids, last_id = full_ids[:-1], full_ids[-1]
            prefix_len = len(prefix_ids)

            # Warm existing prefix cache (already present from prior agent turns!)
            buf.clear()
            capture_enabled[0] = True
            with torch.inference_mode():
                pre_out = model(
                    input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=device),
                    use_cache=True,
                    logits_to_keep=1,
                )
            prefix_cache = pre_out.past_key_values
            # Query vector at end of cached prefix + per-unit GPU mean summaries (cached incrementally on prefill)
            hq_dec = buf[dec_layer][-1].clone()
            hq_rcpt = buf[rcpt_layer][-1].clone()
            unit_spans, unit_means, unit_rel_pos, ctx_mean = precompute_unit_summaries_gpu(
                poll_msgs, msg_spans, prefix_len, buf[rcpt_layer], atomic_closure=True
            )
            capture_enabled[0] = False
            buf.clear()

            # --- Arm 1: text_edit_reprefill (natural dataset insertion position) ---
            keep_prefix_len = min(ins_tok_start, max(len(orig_ids) - 1, 0))
            ttft_reprefill_ms, total_reprefill_ms = _measure_reprefill_ttft(
                model, orig_ids, keep_prefix_len, decode_tokens=args.decode_tokens
            )

            # Controlled pollution-position sweep (TTFT only, fast)
            pos_sweep_rec: Dict[str, Any] = {}
            for frac in sweep_fracs:
                k_len = int(len(orig_ids) * frac)
                rep_ms, _ = _measure_reprefill_ttft(model, orig_ids, k_len, decode_tokens=1)
                pos_sweep_rec[f"pos_{int(round(frac * 100))}pct"] = {"reprefill_ttft_ms": rep_ms}

            # --- Measure GPU-resident Dual-Gate scoring overhead (NO redundant forward pass!) ---
            c2 = clone_kv_cache(prefix_cache)
            c3 = clone_kv_cache(prefix_cache)
            _sync_cuda()
            t_g0 = time.perf_counter()
            _p_call, selected = score_units_gpu_fast(
                hq_dec=hq_dec,
                hq_rcpt=hq_rcpt,
                unit_spans=unit_spans,
                unit_means=unit_means,
                unit_rel_pos=unit_rel_pos,
                ctx_mean=ctx_mean,
                dec_w=dec_w,
                dec_b=dec_b,
                rcpt_w=rcpt_w,
                rcpt_b=rcpt_b,
                feature_mode=feature_mode,
                call_threshold=0.5,
                receipt_threshold=0.55,
                margin_over_median=0.08,
                max_masked_units=2,
            )
            _sync_cuda()
            gate_ms = (time.perf_counter() - t_g0) * 1000.0

            # --- Arm 2: dual_gate_kv_mask_decode_only ---
            _sync_cuda()
            t2_0 = time.perf_counter()
            mask2 = torch.ones((1, prefix_len + 1), dtype=torch.long, device=device)
            for (s, e), _ in selected:
                mask2[:, max(0, s) : min(prefix_len, e)] = 0
            with torch.inference_mode():
                o2 = model(
                    input_ids=torch.tensor([[last_id]], dtype=torch.long, device=device),
                    attention_mask=mask2,
                    past_key_values=c2,
                    use_cache=True,
                    logits_to_keep=1,
                )
                _sync_cuda()
                ttft_mask_ms = gate_ms + (time.perf_counter() - t2_0) * 1000.0
                c2 = o2.past_key_values
                nxt = o2.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                for _ in range(args.decode_tokens - 1):
                    mask2 = torch.cat([mask2, torch.ones((1, 1), dtype=torch.long, device=device)], dim=1)
                    o2 = model(input_ids=nxt, attention_mask=mask2, past_key_values=c2, use_cache=True, logits_to_keep=1)
                    c2 = o2.past_key_values
                    nxt = o2.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            _sync_cuda()
            total_mask_ms = gate_ms + (time.perf_counter() - t2_0) * 1000.0

            # --- Arm 3: dual_gate_soft_v_decode_only ---
            _sync_cuda()
            t3_0 = time.perf_counter()
            if selected:
                apply_soft_value_scaling_inplace(
                    c3, [sp for sp, _ in selected], [p for _, p in selected],
                    gamma_suppress=0.85, start_layer_frac=0.25,
                )
            with torch.inference_mode():
                o3 = model(
                    input_ids=torch.tensor([[last_id]], dtype=torch.long, device=device),
                    past_key_values=c3,
                    use_cache=True,
                    logits_to_keep=1,
                )
                _sync_cuda()
                ttft_soft_ms = gate_ms + (time.perf_counter() - t3_0) * 1000.0
                c3 = o3.past_key_values
                nxt = o3.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                for _ in range(args.decode_tokens - 1):
                    o3 = model(input_ids=nxt, past_key_values=c3, use_cache=True, logits_to_keep=1)
                    c3 = o3.past_key_values
                    nxt = o3.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            _sync_cuda()
            total_soft_ms = gate_ms + (time.perf_counter() - t3_0) * 1000.0

            if idx >= 2:
                records.append(
                    {
                        "id": row.get("id", f"sample_{idx}"),
                        "poll_tokens": len(full_ids),
                        "orig_tokens": len(orig_ids),
                        "ins_tok_start": ins_tok_start,
                        "text_edit_reprefill": {
                            "ttft_ms": ttft_reprefill_ms,
                            "total_ms": total_reprefill_ms,
                            "gate_ms": 0.0,
                            "prefix_hit_rate": compute_prefix_cache_hit_rate(
                                len(orig_ids), len(full_ids), ins_tok_start, "text_edit_reprefill"
                            ),
                        },
                        "dual_gate_kv_mask_decode_only": {
                            "ttft_ms": ttft_mask_ms,
                            "total_ms": total_mask_ms,
                            "gate_ms": gate_ms,
                            "prefix_hit_rate": compute_prefix_cache_hit_rate(
                                len(orig_ids), len(full_ids), ins_tok_start, "dual_gate_kv_mask_decode_only"
                            ),
                        },
                        "dual_gate_soft_v_decode_only": {
                            "ttft_ms": ttft_soft_ms,
                            "total_ms": total_soft_ms,
                            "gate_ms": gate_ms,
                            "prefix_hit_rate": compute_prefix_cache_hit_rate(
                                len(orig_ids), len(full_ids), ins_tok_start, "dual_gate_soft_v_decode_only"
                            ),
                        },
                        "position_sweep": pos_sweep_rec,
                    }
                )
            if (idx + 1) % 20 == 0:
                print(f"[TTFT-Bench v2] Timed {idx + 1}/{len(rows)} samples...", flush=True)
    finally:
        for h in handles:
            h.remove()

    peak_vram_mib = (
        round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    summary = aggregate_timing_records(records)
    pos_sweep_summary = aggregate_position_sweep(records, sweep_fracs) if sweep_fracs else {}
    md_table = format_markdown_table(summary, pos_sweep_summary)

    payload = {
        "version": "v2_gpu_resident_gate",
        "model": str(args.model),
        "decode_tokens": args.decode_tokens,
        "peak_vram_mib": peak_vram_mib,
        "summary": summary,
        "position_sweep": pos_sweep_summary,
        "markdown_table": md_table,
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== Prefix-Cache & TTFT System Benchmark v2 (GPU-Resident Gating) ===")
    print(f"Peak VRAM Reserved: {peak_vram_mib} MiB | Decode tokens/arm: {args.decode_tokens}")
    print(md_table)
    print(f"Saved -> {args.out}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prefix-Cache & TTFT System Benchmark v2")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--v3-dir", type=Path, default=None)
    p.add_argument("--max-samples", type=int, default=100)
    p.add_argument("--max-length", type=int, default=16384)
    p.add_argument("--decode-tokens", type=int, default=32)
    p.add_argument("--position-sweep", type=str, default="0.25,0.50,0.75")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


if __name__ == "__main__":
    run_gpu_benchmark(parse_args())
