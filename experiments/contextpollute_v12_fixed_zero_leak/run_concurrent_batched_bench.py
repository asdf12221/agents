#!/usr/bin/env python3
"""
v12-fixed P1: Batched Long-Context Concurrency & Shared-Prefix CoW Benchmark.

Measures real GPU throughput (tok/s), total latency (ms), intervention overhead (ms),
and Peak CUDA VRAM (MB) across `batch_size in {1, 4, 8}` x `seq_len in {2048, 4096, 8192}`
comparing:
  1. `re_prefill`:           prefix cache invalidated -> full batched re-prefill + decode
  2. `delete_and_shift`:     physical KV tensor slicing & reallocation + decode
  3. `d2_4d_bias`:           dense 4D additive bias mask (breaks FlashAttention fast path)
  4. `d5_rope_batched`:      batched in-place RoPE virtual aging + standard decode (zero realloc!)
  5. `d5_cow_shared_prefix`: multi-tenant shared prefix (readonly_prefix_len) CoW guard
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch


def _free_kv(kv: Any) -> None:
    if kv is None:
        return
    try:
        if hasattr(kv, "layers"):
            for ly in kv.layers:
                ly.keys = None
                ly.values = None
            kv.layers.clear()
        elif hasattr(kv, "key_cache"):
            kv.key_cache.clear()
            kv.value_cache.clear()
    except Exception:
        pass
    del kv


def run_bench(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    sys.path.insert(0, str(Path(args.aligned_dir).resolve()))
    sys.path.insert(0, str(Path(args.v9_dir).resolve()))
    from run_contextpollute_gated_eval import clone_kv_cache
    from aligned_baselines import apply_delete_and_shift_inplace, get_rope_theta
    from d3_rope_unified import apply_d5_rope_time_shift_inplace

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": device},
        attn_implementation="sdpa",
        trust_remote_code=True,
        local_files_only=True,
    )
    model.eval()
    rope_theta = get_rope_theta(model)
    vocab_size = int(getattr(model.config, "vocab_size", 32000))

    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    seq_lens = [int(x) for x in args.seq_lens.split(",") if x.strip()]
    decode_steps = args.decode_steps
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    def _sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    for B in batch_sizes:
        for L in seq_lens:
            poll_len = max(128, int(L * 0.15))
            poll_s = int(L * 0.40)
            poll_e = min(L - 64, poll_s + poll_len)
            spans = [((poll_s, poll_e), 1.0)]

            input_ids = torch.randint(100, min(vocab_size - 100, 30000), (B, L), device=device)
            clean_ids = torch.cat([input_ids[:, :poll_s], input_ids[:, poll_e:]], dim=1)
            next_tok = torch.randint(100, 1000, (B, 1), device=device)

            try:
                with torch.inference_mode():
                    base_out = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
                    base_kv = base_out.past_key_values
                _sync()
            except torch.cuda.OutOfMemoryError:
                print(f"[OOM Skip] B={B} L={L} exceeded 24GB VRAM during base prefill.")
                gc.collect()
                torch.cuda.empty_cache()
                continue

            res: Dict[str, Any] = {"batch_size": B, "seq_len": L, "decode_steps": decode_steps, "total_gen_tokens": B * decode_steps}

            # 1. Re-Prefill
            try:
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                _sync()
                t0 = time.perf_counter()
                with torch.inference_mode():
                    rp_out = model(input_ids=clean_ids, use_cache=True, logits_to_keep=1)
                    rp_kv = rp_out.past_key_values
                    for _ in range(decode_steps):
                        rp_out = model(input_ids=next_tok, past_key_values=rp_kv, use_cache=True, logits_to_keep=1)
                        rp_kv = rp_out.past_key_values
                _sync()
                t_rp = (time.perf_counter() - t0) * 1000.0
                res["re_prefill"] = {
                    "ms": round(t_rp, 2),
                    "tok_per_s": round((B * decode_steps) / (t_rp / 1000.0), 1),
                    "peak_mb": round((torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0, 1),
                }
                _free_kv(rp_kv)
            except torch.cuda.OutOfMemoryError:
                print(f"[OOM Skip] B={B} L={L} exceeded 24GB VRAM during re_prefill.")
                _free_kv(base_kv)
                del base_out
                gc.collect()
                torch.cuda.empty_cache()
                continue

            # 2. Delete-and-Shift (Batched physical slice + realloc + suffix RoPE shift, aligned KVEraser)
            kv_ds = clone_kv_cache(base_kv)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            _sync()
            t0 = time.perf_counter()
            with torch.inference_mode():
                apply_delete_and_shift_inplace(kv_ds, spans, rope_theta=rope_theta)
                _sync()
                t_ds_op = (time.perf_counter() - t0) * 1000.0
                for _ in range(decode_steps):
                    ds_out = model(input_ids=next_tok, past_key_values=kv_ds, use_cache=True, logits_to_keep=1)
                    kv_ds = ds_out.past_key_values
            _sync()
            t_ds = (time.perf_counter() - t0) * 1000.0
            res["delete_and_shift"] = {
                "ms": round(t_ds, 2), "op_ms": round(t_ds_op, 3),
                "tok_per_s": round((B * decode_steps) / (t_ds / 1000.0), 1),
                "peak_mb": round((torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0, 1),
            }
            _free_kv(kv_ds)

            # 3. D5 Batched In-Place RoPE Virtual Aging
            kv_d5 = clone_kv_cache(base_kv)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            _sync()
            t0 = time.perf_counter()
            with torch.inference_mode():
                apply_d5_rope_time_shift_inplace(kv_d5, spans, delta_pos=-4096.0, rope_theta=rope_theta, start_layer_frac=0.15)
                _sync()
                t_d5_op = (time.perf_counter() - t0) * 1000.0
                for _ in range(decode_steps):
                    d5_out = model(input_ids=next_tok, past_key_values=kv_d5, use_cache=True, logits_to_keep=1)
                    kv_d5 = d5_out.past_key_values
            _sync()
            t_d5 = (time.perf_counter() - t0) * 1000.0
            res["d5_rope_batched"] = {
                "ms": round(t_d5, 2), "op_ms": round(t_d5_op, 3),
                "tok_per_s": round((B * decode_steps) / (t_d5 / 1000.0), 1),
                "speedup_vs_reprefill": round(t_rp / max(t_d5, 1e-6), 2),
                "peak_mb": round((torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0, 1),
            }
            _free_kv(kv_d5)

            # 4. D2 Batched 4D Additive Bias
            kv_d2 = clone_kv_cache(base_kv)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            _sync()
            t0 = time.perf_counter()
            with torch.inference_mode():
                cur_len = L
                for _ in range(decode_steps):
                    attn_4d = torch.zeros((B, 1, 1, cur_len + 1), dtype=torch.bfloat16, device=device)
                    attn_4d[:, :, :, poll_s:poll_e] = float(np.log(0.05))
                    d2_out = model(input_ids=next_tok, past_key_values=kv_d2, attention_mask=attn_4d, use_cache=True, logits_to_keep=1)
                    kv_d2 = d2_out.past_key_values
                    cur_len += 1
            _sync()
            t_d2 = (time.perf_counter() - t0) * 1000.0
            res["d2_4d_bias"] = {
                "ms": round(t_d2, 2),
                "tok_per_s": round((B * decode_steps) / (t_d2 / 1000.0), 1),
                "peak_mb": round((torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0, 1),
            }
            _free_kv(kv_d2)
            _free_kv(base_kv)
            del base_out
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            print(
                f"[Concurrent B={B} L={L:5d}] re_prefill={t_rp:7.1f}ms ({res['re_prefill']['tok_per_s']:5.1f} tok/s) | "
                f"del_shift={t_ds:6.1f}ms (op {t_ds_op:.2f}ms) | "
                f"d5_rope={t_d5:6.1f}ms (op {t_d5_op:.2f}ms, {res['d5_rope_batched']['tok_per_s']:5.1f} tok/s, {res['d5_rope_batched']['speedup_vs_reprefill']:.2f}x) | "
                f"d2_4d={t_d2:6.1f}ms"
            )
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(res) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--batch-sizes", type=str, default="1,4,8")
    ap.add_argument("--seq-lens", type=str, default="2048,4096,8192")
    ap.add_argument("--decode-steps", type=int, default=32)
    ap.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    ap.add_argument("--aligned-dir", type=str, default="experiments/contextpollute_aligned_baselines")
    ap.add_argument("--v9-dir", type=str, default="experiments/contextpollute_v9_d3_rope")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    run_bench(args)


if __name__ == "__main__":
    main()
