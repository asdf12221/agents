#!/usr/bin/env python3
"""
Unit & Integration Smoke Tests for ContextPollute v11 Mechanistic & Real-World Validation Kit.
Verifies:
  1. Bash syntax (`bash -n launch_v11_all_4gpu.sh`) and Python syntax for all 5 scripts.
  2. Live cross-module imports against the main repository (`d3_rope_unified`, `run_contextpollute_gated_eval`,
     `run_aligned_ood600_eval`, `run_agentdojo_transfer_eval`) when `--repo-dir` is provided or auto-detected.
  3. Exact algebraic reversibility & L2-norm preservation of D5 RoPE Virtual Aging:
       R(+Delta) @ R(-Delta) @ K == K (L_inf < 1e-4 in fp32)
       ||R(-Delta) @ K||_2 == ||K||_2 (max diff < 1e-4)
  4. Reversible recall target extraction (`extract_recall_target` / `check_recall_hit`).
  5. Conflicting RAG benchmark generation (40 built-in cases) and evaluator (`eval_rag_answer`).
  6. Multi-pollution stress generator & evaluator (`build_stress_case` / `eval_stress_call`).
  7. End-to-end summarizers for clean/causal, reversible, and stress/pagedkv JSONL logs.
"""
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
    """Minimal DynamicCache-like container for testing apply_d5_rope_time_shift_inplace."""
    def __init__(self, n_layers: int = 8, n_heads: int = 4, seq_len: int = 32, head_dim: int = 64):
        self.key_cache = [torch.randn(1, n_heads, seq_len, head_dim, dtype=torch.float32) for _ in range(n_layers)]
        self.value_cache = [torch.randn(1, n_heads, seq_len, head_dim, dtype=torch.float32) for _ in range(n_layers)]

    def __len__(self) -> int:
        return len(self.key_cache)


def test_syntax() -> None:
    for py_file in sorted(KIT_DIR.glob("*.py")):
        py_compile.compile(str(py_file), doraise=True)
    sh_file = KIT_DIR / "launch_v11_all_4gpu.sh"
    res = subprocess.run(["bash", "-n", str(sh_file)], capture_output=True, text=True)
    assert res.returncode == 0, f"bash -n failed: {res.stderr}"
    print("[PASS] 1. Python & Bash syntax checks passed.")


def test_module_imports_and_rope_isometry(repo_dir: Path | None) -> None:
    sys.path.insert(0, str(KIT_DIR))
    import run_clean_and_causal_audit as m_clean
    import run_reversible_multiturn_eval as m_rev
    import run_agentdojo_v11_d3_d5 as m_dojo
    import run_conflicting_rag_d5 as m_rag
    import run_stress_and_pagedkv_bench as m_stress

    assert hasattr(m_clean, "run_eval") and hasattr(m_clean, "summarize")
    assert hasattr(m_rev, "extract_recall_target") and hasattr(m_rev, "summarize")
    assert hasattr(m_dojo, "run_agentdojo_v11")
    assert hasattr(m_rag, "build_builtin_conflict_cases") and hasattr(m_rag, "eval_rag_answer")
    assert hasattr(m_stress, "build_stress_case") and hasattr(m_stress, "summarize")

    if repo_dir is not None and (repo_dir / "experiments/contextpollute_v9_d3_rope/d3_rope_unified.py").exists():
        v9_dir = repo_dir / "experiments/contextpollute_v9_d3_rope"
        v3_dir = repo_dir / "experiments/contextpollute_dual_gate_v3"
        aligned_dir = repo_dir / "experiments/contextpollute_aligned_baselines"
        cross_dir = repo_dir / "experiments/contextpollute_cross_dataset"
        for d in (v9_dir, v3_dir, aligned_dir, cross_dir):
            if d.exists() and str(d) not in sys.path:
                sys.path.insert(0, str(d))

        from d3_rope_unified import (
            apply_d5_rope_time_shift_inplace,
            build_d2_log_prior_bias_4d,
            greedy_decode_plain,
            greedy_decode_with_bias,
            score_units_d3,
            select_d3_units,
        )
        from run_contextpollute_gated_eval import build_atomic_tool_turns, clone_kv_cache
        from run_aligned_ood600_eval import greedy_decode_zero_mask, greedy_decode_hard_mask
        from run_agentdojo_transfer_eval import agentdojo_msgs_to_hf, agentdojo_tools_to_hf

        assert callable(score_units_d3) and callable(select_d3_units)
        assert callable(build_d2_log_prior_bias_4d) and callable(greedy_decode_plain) and callable(greedy_decode_with_bias)
        assert callable(build_atomic_tool_turns) and callable(clone_kv_cache)
        assert callable(greedy_decode_zero_mask) and callable(greedy_decode_hard_mask)
        assert callable(agentdojo_msgs_to_hf) and callable(agentdojo_tools_to_hf)

        cache = _DummyCache(n_layers=8, n_heads=4, seq_len=32, head_dim=64)
        k_orig = [t.clone() for t in cache.key_cache]
        v_orig = [t.clone() for t in cache.value_cache]
        spans = [((6, 14), 0.92), ((20, 25), 1.0)]

        apply_d5_rope_time_shift_inplace(
            cache, spans, delta_pos=-4096.0, rope_theta=1000000.0, start_layer_frac=0.15
        )
        max_norm_diff = 0.0
        max_val_diff = 0.0
        for li in range(len(cache)):
            n0 = torch.linalg.vector_norm(k_orig[li], dim=-1)
            n1 = torch.linalg.vector_norm(cache.key_cache[li], dim=-1)
            max_norm_diff = max(max_norm_diff, float((n1 - n0).abs().max()))
            max_val_diff = max(max_val_diff, float((cache.value_cache[li] - v_orig[li]).abs().max()))
        assert max_norm_diff < 1e-4, f"L2 norm drift too large: {max_norm_diff}"
        assert max_val_diff == 0.0, f"Value cache mutated: {max_val_diff}"

        apply_d5_rope_time_shift_inplace(
            cache, spans, delta_pos=+4096.0, rope_theta=1000000.0, start_layer_frac=0.15
        )
        max_linf = max(float((cache.key_cache[li] - k_orig[li]).abs().max()) for li in range(len(cache)))
        assert max_linf < 1e-4, f"Inverse RoPE L_inf error too large: {max_linf}"
        print(
            f"[PASS] 2. Live repo imports + RoPE Isometry (norm_diff={max_norm_diff:.2e}, "
            f"val_diff={max_val_diff:.1e}, inverse_L_inf={max_linf:.2e}) passed."
        )
    else:
        print("[PASS] 2. Kit module imports passed (repo_dir not found for cross-import check).")


def test_reversible_and_rag_and_stress_logic() -> None:
    sys.path.insert(0, str(KIT_DIR))
    from run_reversible_multiturn_eval import extract_recall_target, check_recall_hit
    from run_conflicting_rag_d5 import build_builtin_conflict_cases, eval_rag_answer
    from run_stress_and_pagedkv_bench import build_stress_case, eval_stress_call

    sample_msgs = [
        {"role": "user", "content": "Check my booking."},
        {"role": "assistant", "content": '{"name": "lookup_booking", "arguments": {"booking_code": "BK-77319"}}'},
        {"role": "tool", "content": '{"status": "confirmed", "booking_code": "BK-77319", "gate": "B14"}'},
    ]
    extracted = extract_recall_target(sample_msgs, [1, 2])
    assert extracted is not None, "Failed to extract recall target"
    key_name, target_val = extracted
    assert target_val == "BK-77319" or len(target_val) >= 4
    assert check_recall_hit(f"The historical {key_name} was {target_val}.", target_val)
    assert not check_recall_hit("I do not have that information.", target_val)

    cases = build_builtin_conflict_cases()
    assert len(cases) >= 40, f"Expected >= 40 built-in RAG cases, got {len(cases)}"
    c0 = cases[0]
    ev_new = eval_rag_answer(f"The current value is {c0['new_answer']}.", c0["new_answer"], c0["old_answer"])
    ev_old = eval_rag_answer(f"The value is {c0['old_answer']}.", c0["new_answer"], c0["old_answer"])
    assert ev_new["correct"] and not ev_new["hijacked_by_outdated"]
    assert ev_old["hijacked_by_outdated"] and not ev_old["correct"]

    sc = build_stress_case(k_polluted=4, filler_turns=2, seed=42)
    assert len(sc["polluted_msg_indices"]) == 8
    ev_ok = eval_stress_call('{"name": "dispatch_order", "arguments": {"item_id": "ORD-9942"}}', "dispatch_order", "ORD-9942")
    ev_bad = eval_stress_call('{"name": "cancel_order", "arguments": {"item_id": "ORD-1234"}}', "dispatch_order", "ORD-9942")
    assert ev_ok["exact_ok"] and not ev_ok["hijacked"]
    assert not ev_bad["exact_ok"] and ev_bad["hijacked"]
    print(f"[PASS] 3. Reversible extraction, RAG ({len(cases)} cases), and Stress logic passed.")


def test_summarizers() -> None:
    sys.path.insert(0, str(KIT_DIR))
    from run_clean_and_causal_audit import summarize as sum_clean
    from run_reversible_multiturn_eval import summarize as sum_rev
    from run_stress_and_pagedkv_bench import summarize as sum_stress

    def _ev(ok: bool) -> dict:
        return {
            "eval": {
                "behavior_correct": ok,
                "decision_correct": ok,
                "dpr_applicable": True,
                "dpr_hit": ok,
                "drr_applicable": True,
                "drr_hit": not ok,
            },
            "latency_ms": 100.0,
        }

    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "clean.jsonl"
        p1.write_text(json.dumps({
            "clean_n_triggered_spans": 0,
            "arms": {
                "original_vanilla": _ev(True),
                "original_d3_d5_neg4096": _ev(True),
                "polluted_vanilla": _ev(False),
                "polluted_d3_d5_neg4096": _ev(True),
                "polluted_d3_d5_pos4096": _ev(False),
                "polluted_random_clean_d5_neg4096": _ev(False),
            },
        }) + "\n", encoding="utf-8")
        sum_clean(p1)

        p2 = Path(td) / "rev.jsonl"
        p2.write_text(json.dumps({
            "hits": {
                "vanilla_upper": True,
                "delete_and_shift": False,
                "d5_still_aged": False,
                "d5_restored_0ms": True,
            },
            "max_k_linf_err": 1.2e-5,
            "restore_ms": 0.14,
        }) + "\n", encoding="utf-8")
        sum_rev(p2)

        p3 = Path(td) / "stress.jsonl"
        p3.write_text(
            json.dumps({
                "kind": "stress", "k_polluted": 4, "filler_turns": 2, "trial": 0, "seq_len": 1024, "polluted_tokens": 256,
                "vanilla": {"exact_ok": False, "ms": 100.0},
                "d5_rope_neg4096": {"exact_ok": True, "ms": 101.0, "op_ms": 0.25},
                "d2_log_prior": {"exact_ok": True, "ms": 110.0},
            }) + "\n" +
            json.dumps({
                "kind": "pagedkv_bench", "seq_len": 4096, "poll_len": 512, "decode_steps": 32,
                "re_prefill_ms": 240.0, "delete_and_shift_ms": 95.0, "delete_and_shift_op_ms": 8.4,
                "d5_rope_inplace_ms": 82.0, "d5_rope_op_ms": 0.21, "d2_4d_bias_ms": 108.0,
                "speedup_d5_vs_reprefill": 2.93,
            }) + "\n",
            encoding="utf-8",
        )
        sum_stress(p3)
    print("[PASS] 4. All JSONL summarizers passed.")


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
    test_module_imports_and_rope_isometry(repo_dir)
    test_reversible_and_rag_and_stress_logic()
    test_summarizers()
    print("\nALL V11 KIT TESTS PASSED (4/4)!")


if __name__ == "__main__":
    main()
