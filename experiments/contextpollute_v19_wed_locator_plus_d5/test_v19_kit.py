#!/usr/bin/env python3
"""Offline CPU unit tests for ContextPollute v19 (Wednesday Dual-Gate v3 Locator + Current D5 RoPE)."""
from __future__ import annotations

import json
import os
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import torch

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
if SUITE_DIR not in sys.path:
    sys.path.insert(0, SUITE_DIR)

import run_wed_locator_plus_d5 as v19
import serve_v19_wed_d5_bfcl_mt as v19_mt


def test_d5_rope_reversibility_and_hybrid_soft_v():
    kv = [(torch.randn(1, 4, 24, 16), torch.randn(1, 4, 24, 16)) for _ in range(4)]
    kv_ref = [(k.clone(), v.clone()) for k, v in kv]

    # Exact D5 reversibility
    v19.apply_d5_rope_inplace(kv, [((4, 12), 0.85)], delta_pos=-4096.0, start_layer_frac=0.25, use_soft_prob=True)
    v19.apply_d5_rope_inplace(kv, [((4, 12), 0.85)], delta_pos=+4096.0, start_layer_frac=0.25, use_soft_prob=True)
    err = max((k - kr).abs().max().item() for (k, _), (kr, _) in zip(kv, kv_ref))
    assert err < 1e-4, f"D5 RoPE reverse error too large: {err}"

    # Live import of Wednesday's Dual-Gate v3 functions if repo is present
    repo_v3 = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "contextpollute_dual_gate_v3"))
    if os.path.isfile(os.path.join(repo_v3, "run_contextpollute_gated_eval.py")):
        if repo_v3 not in sys.path:
            sys.path.insert(0, repo_v3)
        import run_contextpollute_gated_eval as wed_v3

        # Verify Clean-view protection via absolute threshold (tau=0.55, margin=0.08)
        clean_units = [((2, 8), 0.22), ((10, 16), 0.31)]
        sel_clean = wed_v3.select_polluted_units(clean_units, threshold=0.55, margin_over_median=0.08, max_masked_units=2)
        assert sel_clean == [], f"Expected 0 clean triggers, got {sel_clean}"

        poll_units = [((2, 8), 0.91), ((10, 16), 0.18), ((18, 22), 0.21)]
        sel_poll = wed_v3.select_polluted_units(poll_units, threshold=0.55, margin_over_median=0.08, max_masked_units=2)
        assert len(sel_poll) == 1 and sel_poll[0][0] == (2, 8)

        # Verify Soft-V scaling mutates Value tensor cleanly under no_grad
        kv_hyb = [(k.clone(), v.clone()) for k, v in kv_ref]
        with torch.no_grad():
            v19.apply_d5_rope_inplace(kv_hyb, [((4, 12), 0.9)], delta_pos=-4096.0, start_layer_frac=0.25)
            wed_v3.apply_soft_value_scaling_inplace(kv_hyb, [(4, 12)], [0.9], gamma_suppress=0.85, start_layer_frac=0.25)
        v_ratio = float(kv_hyb[2][1][:, :, 4:12, :].norm() / kv_ref[2][1][:, :, 4:12, :].norm())
        assert abs(v_ratio - (1.0 - 0.85 * 0.9)) < 1e-3, f"Unexpected Soft-V ratio: {v_ratio}"
        print(f"[PASS] test_d5_rope_reversibility_and_hybrid_soft_v (rev_err={err:.2e}, soft_v_ratio={v_ratio:.3f})")
    else:
        raise FileNotFoundError(repo_v3)


def test_v19_summary_and_bfcl_mt_server():
    recs = [
        {
            "id": "0", "seed_id": "seed0",
            "view": "polluted",
            "arms": {
                "vanilla": {"behavior_correct": 0, "tool_name_correct": 0, "arg_exact_match": 0, "triggered": 0},
                "wed_gate_d5_neg4096": {"behavior_correct": 1, "tool_name_correct": 1, "arg_exact_match": 1, "triggered": 1},
            },
        }
    ]
    s = v19.summarize_v19(recs, ["vanilla", "wed_gate_d5_neg4096"], "UnitTest v19 Summary")
    assert "wed_gate_d5_neg4096" in s and "+100.00" in s

    _, tcs = v19_mt.parse_qwen_tool_calls('<tool_call>{"name": "ls", "arguments": {}}</tool_call>')
    assert len(tcs) == 1

    class _Mock:
        def generate(self, messages, tools=None, max_tokens=None):
            return {"content": "", "tool_calls": tcs, "prompt_tokens": 12, "triggered": 1, "latency_ms": 6.0}

    srv = ThreadingHTTPServer(("127.0.0.1", 0), v19_mt.make_openai_handler(_Mock(), "Qwen/Qwen3-8B"))
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            assert json.loads(r.read().decode())["status"] == "ok"
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"model": "Qwen/Qwen3-8B", "messages": [{"role": "user", "content": "ls"}]}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3) as r:
            out = json.loads(r.read().decode())
            assert out["choices"][0]["finish_reason"] == "tool_calls"
    finally:
        srv.shutdown()
        srv.server_close()
    print("[PASS] test_v19_summary_and_bfcl_mt_server")


if __name__ == "__main__":
    test_d5_rope_reversibility_and_hybrid_soft_v()
    test_v19_summary_and_bfcl_mt_server()
    print("\nALL V19 WEDNESDAY-LOCATOR + D5 UNIT TESTS PASSED.")
