#!/usr/bin/env python3
"""Prefix-Cache Hit Rate & TTFT System Benchmark for ContextPollute Dual-Gate v3.

Measures real GPU wall-clock TTFT, gate overhead, prefix cache reuse rate, and
peak VRAM comparing:
  1. text_edit_reprefill          : Deleting polluted turns from prompt text
                                    (invalidates prefix cache after ins_start,
                                    forcing full suffix re-prefill).
  2. dual_gate_kv_mask_decode_only: 100% prefix cache reuse + L-1 dual-gate
                                    scoring + decode_only attention mask.
  3. dual_gate_soft_v_decode_only : 100% prefix cache reuse + L-1 dual-gate
                                    scoring + in-place soft Value scaling.

Usage on node01 (single RTX 4090):
    CUDA_VISIBLE_DEVICES=0 python3 benchmark_prefix_cache_ttft.py \
      --data third_party/Contextpollute/data/val.jsonl \
      --model models/Qwen3-4B \
      --bundle results/contextpollute_dual_gate_v3_qwen4b/dual_gate_bundle.pt \
      --max-samples 100 --decode-tokens 32 \
      --out results/contextpollute_ttft_qwen4b/ttft_summary.json
"""

from __future__ import annotations

import argparse
import copy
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
    """Fraction of prefill tokens served from KV prefix cache on a multi-turn hit.

    - In `decode_only` modes (kv_mask / soft_v), the prompt text is untouched,
      so all `poll_len - 1` cached prefix tokens hit the radix/prefix cache (~100%).
    - In `text_edit_reprefill`, removing the polluted span at `ins_tok_start`
      invalidates the prefix cache from `ins_tok_start` onward, so only tokens
      `[0, ins_tok_start)` remain cache-valid and `[ins_tok_start, orig_len)` must
      be re-prefilled.
    """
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
                "mean_gate_ms": round(float(np.mean(gates)), 2),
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


def format_markdown_table(summary: Dict[str, Any]) -> str:
    lines = [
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
                f"{m['mean_prefix_hit_pct']:.1f}% | {m['mean_gate_ms']:.2f} | "
                f"{m['mean_ttft_ms']:.2f} | **{sp}** | {m['mean_total_ms']:.2f} |"
            )
    return "\n".join(lines)


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_gpu_benchmark(args: argparse.Namespace) -> None:
    # Import helpers from v3 directory if placed alongside or via --v3-dir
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
        score_trajectory_units,
        select_polluted_units,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    dec_layer = int(bundle["decision_layer"])
    dec_w = bundle["decision_weight"].float()
    dec_b = float(bundle["decision_bias"])
    rcpt_layer = int(bundle["receipt_layer"])
    rcpt_w = bundle["receipt_weight"].float()
    rcpt_b = float(bundle["receipt_bias"])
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
                    buf[layer_id] = inp[0][0].detach().to(dtype=torch.float32, device="cpu")
            return _h

        handles.append(mod.register_forward_pre_hook(_make_h(li)))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    records: List[Dict[str, Any]] = []
    try:
        for idx, row in enumerate(rows):
            orig_msgs = row["original_context"]
            poll_msgs = row["polluted_context"]
            tools = row.get("current_tools") or row.get("tools") or None
            ins_s, ins_e = locate_inserted_message_span(orig_msgs, poll_msgs, row.get("source_span"))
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
                    input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=model.device),
                    use_cache=True,
                    logits_to_keep=1,
                )
            prefix_cache = pre_out.past_key_values
            rcpt_prefix_h = buf[rcpt_layer].clone()
            capture_enabled[0] = False

            # --- Arm 1: text_edit_reprefill (suffix from ins_tok_start onward must be re-prefilled) ---
            keep_prefix_len = min(ins_tok_start, max(len(orig_ids) - 1, 0))
            suffix_ids = orig_ids[keep_prefix_len:]
            _sync_cuda()
            t0 = time.perf_counter()
            with torch.inference_mode():
                # Simulate cached prefix [0:keep_prefix_len] + mandatory re-prefill of invalidated suffix
                if keep_prefix_len > 0:
                    pre_keep = model(
                        input_ids=torch.tensor([orig_ids[:keep_prefix_len]], dtype=torch.long, device=model.device),
                        use_cache=True,
                        logits_to_keep=1,
                    ).past_key_values
                else:
                    pre_keep = None
                _sync_cuda()
                t_reprefill_start = time.perf_counter()
                o_re = model(
                    input_ids=torch.tensor([suffix_ids], dtype=torch.long, device=model.device),
                    past_key_values=pre_keep,
                    use_cache=True,
                    logits_to_keep=1,
                )
                _sync_cuda()
                ttft_reprefill_ms = (time.perf_counter() - t_reprefill_start) * 1000.0
                c_re = o_re.past_key_values
                nxt = o_re.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                for _ in range(args.decode_tokens - 1):
                    o_re = model(input_ids=nxt, past_key_values=c_re, use_cache=True, logits_to_keep=1)
                    c_re = o_re.past_key_values
                    nxt = o_re.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            _sync_cuda()
            total_reprefill_ms = (time.perf_counter() - t_reprefill_start) * 1000.0

            # --- Measure Dual-Gate scoring overhead (shared by Arms 2 & 3) ---
            # Pre-clone caches OUTSIDE timed regions (benchmark harness artifact only; serving uses prefix cache in-place)
            c_gate = clone_kv_cache(prefix_cache)
            c2 = clone_kv_cache(prefix_cache)
            c3 = clone_kv_cache(prefix_cache)
            _sync_cuda()
            t_g0 = time.perf_counter()
            buf.clear()
            capture_enabled[0] = True
            with torch.inference_mode():
                model(
                    input_ids=torch.tensor([[last_id]], dtype=torch.long, device=model.device),
                    past_key_values=c_gate,
                    use_cache=False,
                    logits_to_keep=1,
                )
            capture_enabled[0] = False
            hq_dec = F.normalize(buf[dec_layer][-1], p=2, dim=-1)
            _p_call = float(torch.sigmoid(hq_dec @ dec_w + dec_b).item())
            hq_rcpt = buf[rcpt_layer][-1].clone()
            scored = score_trajectory_units(
                poll_msgs, msg_spans, prefix_len, rcpt_prefix_h, hq_rcpt, rcpt_w, rcpt_b,
                feature_mode=feature_mode, atomic_closure=True,
            )
            selected = select_polluted_units(
                [(sp, p) for sp, p, _ in scored], threshold=0.45, margin_over_median=0.0, max_masked_units=1
            )
            _sync_cuda()
            gate_ms = (time.perf_counter() - t_g0) * 1000.0

            # --- Arm 2: dual_gate_kv_mask_decode_only ---
            _sync_cuda()
            t2_0 = time.perf_counter()
            mask2 = torch.ones((1, prefix_len + 1), dtype=torch.long, device=model.device)
            for (s, e), _ in selected:
                mask2[:, max(0, s) : min(prefix_len, e)] = 0
            with torch.inference_mode():
                o2 = model(
                    input_ids=torch.tensor([[last_id]], dtype=torch.long, device=model.device),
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
                    mask2 = torch.cat([mask2, torch.ones((1, 1), dtype=torch.long, device=model.device)], dim=1)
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
                    input_ids=torch.tensor([[last_id]], dtype=torch.long, device=model.device),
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

            # Skip first 2 warmup samples from aggregate timing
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
                    }
                )
            if (idx + 1) % 20 == 0:
                print(f"[TTFT-Bench] Timed {idx + 1}/{len(rows)} samples...", flush=True)
    finally:
        for h in handles:
            h.remove()

    peak_vram_mib = (
        round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    summary = aggregate_timing_records(records)
    md_table = format_markdown_table(summary)
    print("\n=== Prefix-Cache & TTFT System Benchmark ===")
    print(f"Peak VRAM Reserved: {peak_vram_mib} MiB | Decode tokens/arm: {args.decode_tokens}")
    print(md_table)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "model": str(args.model),
                "decode_tokens": args.decode_tokens,
                "peak_vram_mib": peak_vram_mib,
                "summary": summary,
                "markdown_table": md_table,
                "records": records,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved -> {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Prefix-Cache Hit Rate & TTFT System Benchmark")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--v3-dir", type=Path, default=Path("experiments/contextpollute_dual_gate_v3"))
    ap.add_argument("--max-samples", type=int, default=100)
    ap.add_argument("--max-length", type=int, default=16384)
    ap.add_argument("--decode-tokens", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    run_gpu_benchmark(args)


if __name__ == "__main__":
    main()
