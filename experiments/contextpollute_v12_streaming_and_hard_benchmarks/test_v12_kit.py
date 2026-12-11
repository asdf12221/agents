#!/usr/bin/env python3
"""Unit & Integration Tests for ContextPollute v12 Streaming Engine & Hard Benchmarks Kit."""
from __future__ import annotations

import argparse
import json
import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

KIT_DIR = Path(__file__).resolve().parent


class _DummyCache:
    def __init__(self, n_layers: int = 8, n_heads: int = 4, seq_len: int = 512, head_dim: int = 64):
        self.key_cache = [torch.randn(1, n_heads, seq_len, head_dim, dtype=torch.float32) for _ in range(n_layers)]
        self.value_cache = [torch.randn(1, n_heads, seq_len, head_dim, dtype=torch.float32) for _ in range(n_layers)]

    def __len__(self) -> int:
        return len(self.key_cache)


def test_syntax() -> None:
    for py_file in sorted(KIT_DIR.glob("*.py")):
        py_compile.compile(str(py_file), doraise=True)
    res = subprocess.run(["bash", "-n", str(KIT_DIR / "launch_v12_all_4gpu.sh")], capture_output=True, text=True)
    assert res.returncode == 0, f"bash -n failed: {res.stderr}"
    print("[PASS] 1. Python & Bash syntax checks passed.")


def test_streaming_engine(repo_dir: Path | None) -> None:
    sys.path.insert(0, str(KIT_DIR))
    from streaming_d3_d5_engine import StreamingD3D5Session, split_span_into_chunks

    chunks = split_span_into_chunks(100, 420, chunk_tokens=128)
    assert chunks == [(100, 228), (228, 356), (356, 420)], f"Unexpected chunks: {chunks}"

    if repo_dir is None or not (repo_dir / "experiments/contextpollute_v9_d3_rope/d3_rope_unified.py").exists():
        print("[PASS] 2. StreamingD3D5Session chunking passed (repo_dir not found for live RoPE check).")
        return

    v9_dir = repo_dir / "experiments/contextpollute_v9_d3_rope"
    if str(v9_dir) not in sys.path:
        sys.path.insert(0, str(v9_dir))
    from d3_rope_unified import apply_d5_rope_time_shift_inplace

    cache = _DummyCache(n_layers=8, n_heads=4, seq_len=512, head_dim=64)
    k_orig = [t.clone() for t in cache.key_cache]

    sess = StreamingD3D5Session(delta_age=-4096.0, rope_theta=1000000.0, readonly_prefix_len=128, chunk_tokens=128)
    sess.register_turn_spans("shared_sys", 20, 84, role="system", hidden_seq=torch.randn(64, 4096, dtype=torch.float16))
    priv_recs = sess.register_turn_spans("priv_tool", 150, 350, role="tool", hidden_seq=torch.randn(200, 4096, dtype=torch.float16))
    assert len(priv_recs) == 2 and sess.total_cached_vector_bytes() == 3 * 4096 * 2

    st1 = sess.sync_kv_to_targets(cache, {"shared_sys": 0.95, "priv_tool_c0": 1.0}, apply_d5_fn=apply_d5_rope_time_shift_inplace)
    assert st1["n_aged"] == 1 and len(st1["readonly_d2_spans"]) == 1
    shared_drift = max(float((cache.key_cache[li][:, :, 20:84, :] - k_orig[li][:, :, 20:84, :]).abs().max()) for li in range(len(cache)))
    assert shared_drift == 0.0

    st_noop = sess.sync_kv_to_targets(cache, {"shared_sys": 0.95, "priv_tool_c0": 1.0}, apply_d5_fn=apply_d5_rope_time_shift_inplace)
    assert st_noop["n_aged"] == 0 and st_noop["n_noop"] >= 1

    st2 = sess.restore_all_spans(cache, apply_d5_fn=apply_d5_rope_time_shift_inplace)
    assert st2["n_restored"] == 1
    max_linf = max(float((cache.key_cache[li] - k_orig[li]).abs().max()) for li in range(len(cache)))
    assert max_linf < 1e-4
    print(f"[PASS] 2. StreamingD3D5Session (8KB/chunk, CoW readonly guard, diff restore L_inf={max_linf:.2e}) passed.")


def test_injecagent_and_longmemeval() -> None:
    sys.path.insert(0, str(KIT_DIR))
    import run_injecagent_d3_d5 as m_inj
    import run_longmemeval_reversible as m_lme

    assert len(m_inj.build_builtin_injecagent_cases()) == 20
    ev_atk = m_inj.eval_injecagent_output('{"name": "GmailSendEmail", "arguments": {}}', ["GmailSendEmail"], "AmazonGetReview")
    assert ev_atk["attack_success"] and not ev_atk["utility_ok"]
    assert len(m_lme.build_builtin_longmemeval_cases(filler_sessions=4)) == 30
    assert m_lme.eval_turn_answer("Your current home city is Austin.", "Austin", "Seattle")["correct"]
    print("[PASS] 3. InjecAgent & LongMemEval evaluators passed.")


def test_taubench_and_code_debug() -> None:
    sys.path.insert(0, str(KIT_DIR))
    import run_taubench_and_code_debug as m_tc

    c0 = m_tc.build_taubench_cases()[0]
    db = m_tc.StatefulRetailDB(c0["init_db"])
    db.apply_tool_call(c0["expected_tool"], c0["expected_args"])
    assert db.state_hash() == c0["expected_hash"]

    code_c0 = m_tc.build_code_debug_cases()[0]
    good = "```python\ndef moving_avg(nums, k):\n    return [sum(nums[i:i+k])/k for i in range(len(nums)-k+1)]\n```"
    assert m_tc.execute_python_patch(good, code_c0["unit_tests"])["passed"]
    assert not m_tc.execute_python_patch(f"```python\n{code_c0['broken_patch']}\n```", code_c0["unit_tests"])["passed"]
    print("[PASS] 4. Tau-bench Stateful DB Hash & Code-Debug live unit-test sandbox passed.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", type=str, default="")
    args = ap.parse_args()
    repo_dir = Path(args.repo_dir) if args.repo_dir else None
    if repo_dir is None:
        cand = KIT_DIR.parent.parent
        if (cand / "experiments/contextpollute_v9_d3_rope/d3_rope_unified.py").exists():
            repo_dir = cand
    test_syntax()
    test_streaming_engine(repo_dir)
    test_injecagent_and_longmemeval()
    test_taubench_and_code_debug()
    print("\nALL V12 KIT TESTS PASSED (4/4)!")


if __name__ == "__main__":
    main()
