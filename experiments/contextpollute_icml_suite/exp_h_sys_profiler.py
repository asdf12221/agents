"""Synthetic tensor microbenchmark. For real forward passes use profile_model.py."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

from core_common import build_audit_manifest
from exp_e_closed_loop import apply_kv_operator_inplace
from flow_v4_models import FactorizedHistoFlowV4


def _sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def profile_single_config(
    *,
    ctx_len: int,
    batch_size: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    poll_span_len: int,
    fm_point: FactorizedHistoFlowV4,
    fm_seq: FactorizedHistoFlowV4,
    n_warmup: int = 2,
    n_iters: int = 8,
    device: torch.device,
) -> Dict[str, Any]:
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))

    # Synthetic 36d trajectory (8 events per request)
    n_ev = 8
    X36 = np.random.randn(batch_size * n_ev, 36).astype(np.float32)
    co = np.random.randn(batch_size * n_ev, 16).astype(np.float32)
    cc = np.random.randn(batch_size * n_ev, 16).astype(np.float32)
    tks = [f"b{b}" for b in range(batch_size) for _ in range(n_ev)]

    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        # Allocate realistic KV cache [B, H_kv, L, D] across layers
        kv_k = [torch.randn((batch_size, num_kv_heads, ctx_len, head_dim), device=device, dtype=dtype) for _ in range(num_layers)]
        kv_v = [torch.randn((batch_size, num_kv_heads, ctx_len, head_dim), device=device, dtype=dtype) for _ in range(num_layers)]
        span = (min(ctx_len // 4, max(0, ctx_len - poll_span_len)), min(ctx_len, ctx_len // 4 + poll_span_len))

        score_ms, gate_ms, edit_ms, restore_ms = [], [], [], []

        for it in range(n_warmup + n_iters):
            # 1) HistoFlow 36d Dual scoring
            _sync(device)
            t0 = time.perf_counter()
            sp = fm_point.score_components(X36, co, cc, tks, n_steps=8)
            ss = fm_seq.score_components(X36, co, cc, tks, n_steps=8)
            _sync(device)
            t1 = time.perf_counter()

            # 2) Conformal gating check
            _ = float(np.max(sp[0]) + np.max(ss[0])) > 1.5
            t2 = time.perf_counter()

            # 3) In-place RoPE KV edit across all layers
            for li in range(num_layers):
                apply_kv_operator_inplace(
                    kv_k[li], kv_v[li], span,
                    operator="nyq_adapt", strength=1.0, inv_freq=inv_freq,
                    layer_idx=li, num_layers=num_layers,
                )
            _sync(device)
            t3 = time.perf_counter()

            # 4) In-place Inverse RoPE restore across all layers
            for li in range(num_layers):
                apply_kv_operator_inplace(
                    kv_k[li], kv_v[li], span,
                    operator="nyq_adapt", strength=-1.0, inv_freq=inv_freq,
                    layer_idx=li, num_layers=num_layers,
                )
            _sync(device)
            t4 = time.perf_counter()


            if it >= n_warmup:
                score_ms.append((t1 - t0) * 1000.0)
                gate_ms.append((t2 - t1) * 1000.0)
                edit_ms.append((t3 - t2) * 1000.0)
                restore_ms.append((t4 - t3) * 1000.0)


        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
            if device.type == "cuda"
            else 0.0
        )
        del kv_k, kv_v
        if device.type == "cuda":
            torch.cuda.empty_cache()

        skip_tot = [a + b for a, b in zip(score_ms, gate_ms)]
        trig_tot = [a + b + c for a, b, c in zip(score_ms, gate_ms, edit_ms)]
        return {
            "ctx_len": ctx_len,
            "batch_size": batch_size,
            "oom": False,
            "histoflow_score_p50_ms": float(np.percentile(score_ms, 50)),
            "synthetic_gate_p50_ms": float(np.percentile(gate_ms,50)),
            "kv_rope_edit_p50_ms": float(np.percentile(edit_ms, 50)),
            "kv_rope_restore_p50_ms": float(np.percentile(restore_ms, 50)),
            "skip_path_p50_ms": float(np.percentile(skip_tot, 50)),
            "skip_path_p95_ms": float(np.percentile(skip_tot, 95)),
            "trigger_path_p50_ms": float(np.percentile(trig_tot, 50)),
            "trigger_path_p95_ms": float(np.percentile(trig_tot, 95)),
            "scope":"synthetic microbenchmark only; no model prefill",
            "peak_vram_mb": peak_vram_mb,
        }
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return {"ctx_len": ctx_len, "batch_size": batch_size, "oom": True, "error": "CUDA OOM"}
        raise


def run_module_h_profiler(
    *,
    ctx_lens: Sequence[int] = (2048, 4096, 8192, 16384, 32768),
    batch_sizes: Sequence[int] = (1, 4, 8),
    num_layers: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    poll_span_len: int = 128,
    n_warmup: int = 2,
    n_iters: int = 6,
    device_str: str = "cpu",
) -> Dict[str, Any]:
    device = torch.device(device_str)
    blk36 = [list(range(0, 14)), list(range(14, 31)), list(range(31, 36))]
    # Quick dummy fit so normalizers are initialized
    X_d = np.random.randn(64, 36).astype(np.float32)
    c_d = np.random.randn(64, 16).astype(np.float32)
    tk_d = [f"t{i // 8}" for i in range(64)]

    fm_pt = FactorizedHistoFlowV4(blk36, 36, 16, use_copula=True, use_causal_seq=False, epochs=2, seed=42, device=device_str)
    fm_pt.fit(X_d, c_d, c_d, tk_d)
    fm_sq = FactorizedHistoFlowV4(blk36, 36, 16, use_copula=False, use_causal_seq=True, epochs=2, seed=43, device=device_str)
    fm_sq.fit(X_d, c_d, c_d, tk_d)

    rows: List[Dict[str, Any]] = []
    for L in ctx_lens:
        for B in batch_sizes:
            row = profile_single_config(
                ctx_len=int(L), batch_size=int(B),
                num_layers=num_layers, num_kv_heads=num_kv_heads, head_dim=head_dim,
                poll_span_len=poll_span_len, fm_point=fm_pt, fm_seq=fm_sq,
                n_warmup=n_warmup, n_iters=n_iters, device=device,
            )
            rows.append(row)

    return {
        "manifest": build_audit_manifest(
            exp_name="module_H_system_cost_profiler",
            extra={"num_layers": num_layers, "num_kv_heads": num_kv_heads, "head_dim": head_dim},
        ),
        "profiles": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Module H: System Cost Profiler (2K-32K x Batch 1/4/8)")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--ctx_lens", type=str, default="2048,4096,8192,16384,32768")
    ap.add_argument("--batch_sizes", type=str, default="1,4,8")
    ap.add_argument("--num_layers", type=int, default=32)
    ap.add_argument("--num_kv_heads", type=int, default=8)
    ap.add_argument("--head_dim", type=int, default=128)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ctx_lens = [int(x.strip()) for x in args.ctx_lens.split(",") if x.strip()]
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    res = run_module_h_profiler(
        ctx_lens=ctx_lens, batch_sizes=batch_sizes,
        num_layers=args.num_layers, num_kv_heads=args.num_kv_heads, head_dim=args.head_dim,
        device_str=args.device,
    )
    out_json = args.out_dir / "module_h_profile.json"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved: {out_json}")
    for r in res["profiles"]:
        if r.get("oom"):
            print(f"  L={r['ctx_len']:5d} B={r['batch_size']} -> OOM")
        else:
            print(
                f"  L={r['ctx_len']:5d} B={r['batch_size']} | "
                f"SkipP50={r['skip_path_p50_ms']:6.2f}ms | TrigP50={r['trigger_path_p50_ms']:6.2f}ms | "
                f"RoPE_Edit={r['kv_rope_edit_p50_ms']:5.2f}ms | Restore={r['kv_rope_restore_p50_ms']:5.2f}ms | "
                f"VRAM={r['peak_vram_mb']:7.1f}MB"
            )


if __name__ == "__main__":
    main()

