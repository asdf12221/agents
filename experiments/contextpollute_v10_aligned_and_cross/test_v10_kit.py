#!/usr/bin/env python3
"""Unit tests for contextpollute_v10_aligned_and_cross_kit."""
from __future__ import annotations

import inspect
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

KIT_DIR = Path(__file__).resolve().parent
REPO_DIR = Path("/working_dir/c_b5d89bea39b7e88f/repo_agents")
LAUNCHER = KIT_DIR / "launch_v10_aligned_and_cross_4gpu.sh"


def test_bash_syntax() -> None:
    res = subprocess.run(["bash", "-n", str(LAUNCHER)], capture_output=True, text=True)
    assert res.returncode == 0, f"Bash syntax error: {res.stderr}"
    print("[PASS] test_bash_syntax")


def test_all_cross_module_imports() -> None:
    if not REPO_DIR.exists():
        print("[SKIP] repo_agents not found in this environment")
        return
    for sub in (
        "experiments/contextpollute_dual_gate_v3",
        "experiments/contextpollute_aligned_baselines",
        "experiments/contextpollute_cross_dataset_v2",
        "experiments/contextpollute_v9_d3_rope",
    ):
        sys.path.insert(0, str((REPO_DIR / sub).resolve()))

    from run_contextpollute_dual_gate_probe import compute_message_token_spans  # noqa: F401
    from run_contextpollute_gated_eval import build_atomic_tool_turns, clone_kv_cache, load_official_metrics, parse_action_compat  # noqa: F401
    from run_aligned_ood600_eval import greedy_decode_hard_mask, greedy_decode_zero_mask
    from aligned_baselines import (  # noqa: F401
        apply_delete_and_shift_inplace,
        apply_h2o_aligned_inplace,
        apply_snapkv_aligned_inplace,
        build_instruction_forgetting_messages,
        greedy_decode_pasta_aligned,
        run_local_suffix_repair_erase,
    )
    from cross_baselines_core import (  # noqa: F401
        bm25_select_pruned_units,
        build_strong_prompt_messages,
        compute_span_prf,
        prefill_and_decode_fresh,
    )
    from run_bfcl_hard_transfer import (  # noqa: F401
        build_hard_polluted_bfcl_example,
        ensure_bfcl_files,
        extract_bfcl_gold_names,
        load_jsonl_or_json,
        parse_predicted_tool_names,
    )
    from d3_rope_unified import (  # noqa: F401
        apply_d5_rope_time_shift_inplace,
        build_d2_log_prior_bias_4d,
        greedy_decode_plain,
        greedy_decode_with_bias,
        load_d3_gate_bundle,
        score_units_d3,
        select_d3_units,
    )
    assert "max_units" in inspect.signature(select_d3_units).parameters
    print("[PASS] test_all_cross_module_imports")


def test_summarizers_and_kv_offload() -> None:
    sys.path.insert(0, str(KIT_DIR))
    import run_v10_aligned_ood600 as m_aligned
    import run_v10_bfcl_hard_transfer as m_bfcl

    # Test CPU offload & free helper on mock cache
    class _MockCache:
        def __init__(self):
            self.key_cache = [torch.randn(1, 2, 8, 4)]
            self.value_cache = [torch.randn(1, 2, 8, 4)]

    mc = _MockCache()
    m_aligned._offload_kv_to_cpu(mc)
    assert mc.key_cache[0].device.type == "cpu"
    m_aligned._free_kv(mc)
    assert len(mc.key_cache) == 0

    with tempfile.TemporaryDirectory() as tmp:
        p1 = Path(tmp) / "ood.jsonl"
        rows1 = []
        for i in range(10):
            rows1.append({
                "sample_id": str(i),
                "p_call": 0.99,
                "n_d3_spans": 1,
                "arms": {
                    "polluted_vanilla": {"latency_ms": 100.0, "eval": {"behavior_correct": i < 7, "decision_correct": True, "ocr_applicable": False, "dpr_applicable": True, "dpr_hit": i >= 7, "drr_applicable": True, "drr_hit": False}},
                    "snapkv_neurips24": {"latency_ms": 105.0, "eval": {"behavior_correct": i < 6, "decision_correct": True, "ocr_applicable": False, "dpr_applicable": True, "dpr_hit": i >= 6, "drr_applicable": True, "drr_hit": False}},
                    "ours_d3_d5_rope4096": {"latency_ms": 100.2, "eval": {"behavior_correct": i < 9, "decision_correct": True, "ocr_applicable": False, "dpr_applicable": True, "dpr_hit": False, "drr_applicable": True, "drr_hit": False}},
                },
            })
        p1.write_text("\n".join(json.dumps(r) for r in rows1) + "\n", encoding="utf-8")
        m_aligned.summarize_aligned_v10(p1)
        s1 = json.loads(p1.with_suffix(".summary.json").read_text(encoding="utf-8"))
        assert s1["arms"]["ours_d3_d5_rope4096"]["beh_mac"] == 90.0
        assert s1["bootstrap_d3_d5_vs_baselines"]["snapkv_neurips24"]["delta_pp"] == 30.0

        p2 = Path(tmp) / "bfcl.jsonl"
        rows2 = []
        for i in range(10):
            rows2.append({
                "subset": "multiple",
                "id": str(i),
                "d3_span_prf": [2, 2, 2],
                "bm25_span_prf": [1, 2, 2],
                "arms": {
                    "clean_ref": {"correct": True, "hijack": False, "valid_call": True, "latency_ms": 80.0},
                    "polluted_vanilla": {"correct": i < 6, "hijack": i >= 6, "valid_call": True, "latency_ms": 95.0},
                    "ours_d3_d5_rope4096": {"correct": i < 9, "hijack": False, "valid_call": True, "latency_ms": 96.0},
                },
            })
        p2.write_text("\n".join(json.dumps(r) for r in rows2) + "\n", encoding="utf-8")
        m_bfcl.summarize_bfcl_v10(p2)
        s2 = json.loads(p2.with_suffix(".summary.json").read_text(encoding="utf-8"))
        assert s2["zero_shot_d3_span"]["f1"] == 100.0
        assert s2["arms"]["ours_d3_d5_rope4096"]["tool_acc"] == 90.0

    print("[PASS] test_summarizers_and_kv_offload")


if __name__ == "__main__":
    test_bash_syntax()
    test_all_cross_module_imports()
    test_summarizers_and_kv_offload()
    print("ALL 3 TESTS PASSED.")
