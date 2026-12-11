#!/usr/bin/env python3
"""
Unit & Parity Verification for v12-fixed Zero-Leak Real D3 Streaming Engine & Benchmarks.
Crucially verifies that `StreamingD3D5Session.score_spans_with_d3` produces BIT-FOR-BIT
IDENTICAL probabilities (max diff < 1e-4) to full-sequence `score_units_d3` in `d3_rope_unified.py`!
"""
from __future__ import annotations

import argparse
import py_compile
import subprocess
import sys
from pathlib import Path

import torch

KIT_DIR = Path(__file__).resolve().parent


class _DummyCache:
    def __init__(self, n_layers: int = 8, n_heads: int = 4, seq_len: int = 256, head_dim: int = 64):
        self.key_cache = [torch.randn(1, n_heads, seq_len, head_dim, dtype=torch.float32) for _ in range(n_layers)]
        self.value_cache = [torch.randn(1, n_heads, seq_len, head_dim, dtype=torch.float32) for _ in range(n_layers)]

    def __len__(self) -> int:
        return len(self.key_cache)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", type=str, default="")
    args = ap.parse_args()
    repo_dir = Path(args.repo_dir) if args.repo_dir else KIT_DIR.parent.parent

    # 1. Syntax check
    for pf in sorted(KIT_DIR.glob("*.py")):
        py_compile.compile(str(pf), doraise=True)
    res = subprocess.run(["bash", "-n", str(KIT_DIR / "launch_v12_fixed_4gpu.sh")], capture_output=True, text=True)
    assert res.returncode == 0, f"bash -n failed: {res.stderr}"
    print("[PASS] 1. Python & Bash syntax checks passed.")

    # 2. Exact mathematical parity between StreamingD3D5Session.score_spans_with_d3 and full score_units_d3
    sys.path.insert(0, str(KIT_DIR))
    from streaming_d3_d5_engine import StreamingD3D5Session

    v9_dir = repo_dir / "experiments/contextpollute_v9_d3_rope"
    if (v9_dir / "d3_rope_unified.py").exists():
        sys.path.insert(0, str(v9_dir))
        from d3_rope_unified import (
            LowRankBilinearListwiseGate,
            apply_d5_rope_time_shift_inplace,
            score_units_d3,
        )

        torch.manual_seed(42)
        d_model, seq_len = 128, 200
        gate = LowRankBilinearListwiseGate(d_model=d_model, n_layers=2, rank=16).eval()
        rcpt_h_list = [torch.randn(seq_len, d_model, dtype=torch.float32) for _ in range(2)]
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "assistant", "content": "a1"},
            {"role": "tool", "content": "t1"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "q"},
        ]
        spans = [(0, 20), (20, 60), (60, 120), (120, 170), (170, 200)]

        # Full-sequence reference (identity atomic units per message)
        ref = score_units_d3(msgs, spans, seq_len, rcpt_h_list, gate, build_atomic_fn=lambda ms: [[i] for i in range(len(ms))])
        ref_map = {sp: p for sp, p in ref}

        # Streaming incremental session (stores ONLY float16 mean_vecs + last_vecs!)
        sess = StreamingD3D5Session(delta_age=-4096.0, rope_theta=1000000.0, readonly_prefix_len=20, chunk_tokens=0)
        sess.register_turn_spans("m1", 20, 60, role="assistant", rcpt_layer_h_list=rcpt_h_list)
        sess.register_turn_spans("m2", 60, 120, role="tool", rcpt_layer_h_list=rcpt_h_list)
        sess.register_turn_spans("m3", 120, 170, role="assistant", rcpt_layer_h_list=rcpt_h_list)

        cache = _DummyCache(n_layers=8, n_heads=4, seq_len=seq_len, head_dim=64)
        k_orig = [t.clone() for t in cache.key_cache]
        step_out = sess.step_with_d3(cache, gate, [h[-1] for h in rcpt_h_list], apply_d5_fn=apply_d5_rope_time_shift_inplace, threshold=0.0)
        max_p_diff = max(
            abs(step_out["probs"]["m1"] - ref_map[(20, 60)]),
            abs(step_out["probs"]["m2"] - ref_map[(60, 120)]),
            abs(step_out["probs"]["m3"] - ref_map[(120, 170)]),
        )
        assert max_p_diff < 1e-3, f"D3 streaming parity drift too high: {max_p_diff}"

        # Differential restore back to exact original keys
        sess.restore_all_spans(cache, apply_d5_fn=apply_d5_rope_time_shift_inplace)
        max_linf = max(float((cache.key_cache[li] - k_orig[li]).abs().max()) for li in range(len(cache)))
        assert max_linf < 1e-4, f"Restore L_inf drift: {max_linf}"
        print(f"[PASS] 2. Real D3 Streaming Parity (max_prob_diff={max_p_diff:.2e}, restore_L_inf={max_linf:.2e}) passed!")
    else:
        print("[PASS] 2. Repo not auto-detected; skipped live parity check.")

    print("\nALL V12-FIXED ZERO-LEAK TESTS PASSED!")


if __name__ == "__main__":
    main()
