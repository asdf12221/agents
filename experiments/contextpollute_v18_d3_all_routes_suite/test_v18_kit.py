#!/usr/bin/env python3
"""Comprehensive offline CPU unit tests for ContextPollute v18 (ALL 13 Routes R1-R13 + Native BFCL Multi-Turn)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import torch
import torch.nn as nn

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
if SUITE_DIR not in sys.path:
    sys.path.insert(0, SUITE_DIR)

import v17_common as c17
import v18_common as c18
import run_r1_lazy_reverse_check as r1
import run_r2_attention_native_detector as r2
import run_r3_voi_counterfactual_gate as r3
import run_r4_r6_r10_counterfactual_probes as r4610
import run_r11_copy_vs_retrieval_heads as r11
import serve_v18_bfcl_multiturn as bfcl_mt


def test_r1_r2_r3_round1():
    # R1
    d_poll = r1.decide_lazy_reverse_check("get_user", "get_order", matched_units_entity_recall=0.0, vanilla_margin=2.0, cf_margin=4.5)
    d_prot = r1.decide_lazy_reverse_check("get_user", "get_order", matched_units_entity_recall=1.0, vanilla_margin=5.0, cf_margin=4.8)
    assert d_poll["accept_verified"] is True and d_prot["accept_verified"] is False

    # R2
    scores, sel = r2.score_units_attention_native([0.6, 0.6], [0.0, 1.0], beta=0.85, tau_abs=0.30)
    assert sel == [0]

    # R3
    torch.manual_seed(7)
    H = 16
    h_cur = torch.cat([torch.randn(30, H) + 1.5, torch.randn(90, H) - 1.5], dim=0)
    h_unit = torch.randn(120, H) + 1.0
    scalars = torch.cat([torch.tensor([[0.2, 0.8, 0.0, 1.0, 1.0]] * 30), torch.tensor([[0.05, 0.1, 0.9, 6.0, 0.1]] * 90)], dim=0)
    labels = torch.cat([torch.ones(30), torch.zeros(90)], dim=0)
    weights = torch.cat([torch.full((30,), 3.0), torch.full((30,), 4.0), torch.ones(60)], dim=0)
    gate, meta = r3.fit_voi_gate_model(h_cur, h_unit, scalars, labels, weights, rank=8, epochs=100, lr=1e-2)
    sc_n = (scalars - meta["sc_mean"].view(1, -1)) / meta["sc_std"].view(1, -1)
    with torch.no_grad():
        probs = torch.sigmoid(gate(h_cur, h_unit, sc_n))
    assert float((probs[:30] >= meta["calibrated_tau"]).float().mean()) >= 0.95
    assert float((probs[30:] >= meta["calibrated_tau"]).float().mean()) <= 0.05
    print("[PASS] test_r1_r2_r3_round1")


def test_r4_r6_r10_counterfactual_probes():
    # R4 zero-history message stripping
    msgs = [
        {"role": "system", "content": "You are an assistant."},
        {"role": "user", "content": "Old turn"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "old_tool", "arguments": {}}}]},
        {"role": "tool", "content": "{}"},
        {"role": "user", "content": "Check flight status for AA100"},
    ]
    zh = r4610.build_zero_history_messages(msgs)
    assert len(zh) == 2 and zh[0]["role"] == "system" and "AA100" in zh[1]["content"]

    # R6 Dual-track arbitration: Track A echoes history, Track B aligns with user -> winner B
    tools = [
        {"function": {"name": "old_tool", "description": "Old stale lookup", "parameters": {"properties": {"x": {}}}}},
        {"function": {"name": "get_flight_status", "description": "Check flight status", "parameters": {"properties": {"flight_id": {}}}}},
    ]
    arb_poll = r4610.arbitrate_dual_track(
        "old_tool", 2.5, "get_flight_status", 3.2,
        user_text="Check flight status for AA100", tools=tools, hist_tool_set={"old_tool"},
    )
    assert arb_poll["winner"] == "B"

    # R6 Clean: Track B collapsed in confidence -> keep A
    arb_clean = r4610.arbitrate_dual_track(
        "get_flight_status", 6.0, "old_tool", 1.2,
        user_text="Cancel it", tools=tools, hist_tool_set={"get_flight_status"},
    )
    assert arb_clean["winner"] == "A" and arb_clean["reason"] == "track_b_uncertain"

    # R10 Symmetric KL fragility
    l0 = torch.tensor([5.0, 1.0, 0.0])
    l_same = torch.tensor([4.95, 1.02, 0.01])
    l_fragile = torch.tensor([0.5, 4.8, 0.1])
    assert c18.symmetric_kl_from_logits(l0, l_same) < 0.01
    assert c18.symmetric_kl_from_logits(l0, l_fragile) > 1.0
    print("[PASS] test_r4_r6_r10_counterfactual_probes")


def test_r5_phase_gradient_exact_finite_diff():
    """Verify exact analytical RoPE derivative d/d(Delta)[<q, R(Delta)k>]|_0 against central finite differences."""
    torch.manual_seed(42)
    q = torch.randn(1, 4, 1, 16)
    k = torch.randn(1, 4, 10, 16)
    theta = 10000.0
    eps = 1e-3

    # Analytical derivative
    dk = c18.rope_derivative_at_zero(k, rope_theta=theta)
    d_ana = torch.matmul(q, dk.transpose(-2, -1))

    # Central finite difference
    inv_f = c17.get_inv_freq(16, theta).view(1, 1, 1, 8)
    w = torch.cat([inv_f, inv_f], dim=-1)
    k_plus = k * torch.cos(eps * w) + c17.rotate_half(k) * torch.sin(eps * w)
    k_minus = k * torch.cos(-eps * w) + c17.rotate_half(k) * torch.sin(-eps * w)
    d_num = (torch.matmul(q, k_plus.transpose(-2, -1)) - torch.matmul(q, k_minus.transpose(-2, -1))) / (2.0 * eps)

    max_err = float((d_ana - d_num).abs().max().item())
    assert max_err < 1e-3, f"Phase-gradient finite-diff mismatch: max_err={max_err}"

    # Full attribution call
    kv = [(k.clone(), torch.randn(1, 4, 10, 16)) for _ in range(4)]
    q_by_layer = {li: q.clone() for li in range(4)}
    pg = c18.compute_phase_gradient_attribution(q_by_layer, kv, [(1, 5), (5, 9)], rope_theta=theta, query_pos=10)
    assert len(pg["phase_sens"]) == 2 and all(x >= 0.0 for x in pg["abs_phase_sens"])
    print(f"[PASS] test_r5_phase_gradient_exact_finite_diff (max_err={max_err:.2e})")


def test_r7_r8_r9_r12_r13_mechanistic_and_schema():
    # R7 Logit-Lens drift
    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = nn.Linear(8, 12, bias=False)
    tm = _ToyModel()
    h_mid = torch.randn(1, 4, 8)
    h_fin = -h_mid  # opposite direction -> guarantees drift
    ll = c18.compute_logit_lens_drift(tm, [h_mid, h_mid, h_mid, h_fin], mid_layer_frac=0.5)
    assert ll["drifted"] is True and ll["js_div"] > 0.0

    # R8 Schema dependency guard + R13 Query-Tool Alignment
    tools = [
        {"function": {"name": "get_weather", "description": "Get city weather forecast", "parameters": {"properties": {"city": {}}}}},
        {"function": {"name": "cancel_order", "description": "Cancel customer order", "parameters": {"properties": {"order_id": {}}}}},
    ]
    prot = c18.compute_schema_dependency_protection(
        "Cancel my order now",
        ['{"name": "get_order", "order_id": "ORD9981"}', '{"name": "get_weather", "city": "Tokyo"}'],
        tools=tools,
        candidate_tool="cancel_order",
    )
    assert prot[0]["protected"] is True and prot[0]["schema_key_overlap"] >= 1
    assert prot[1]["protected"] is False

    ranked = c18.rank_tools_by_query_alignment("Cancel customer order ORD9981", tools)
    assert ranked[0][0] == "cancel_order"

    # R9 Surprisal-vs-Hijack gap: zero/negative drop yields higher score than positive drop
    s_poll, s_clean = c18.compute_surprisal_hijack_scores([0.5, 0.5], [-0.5, +2.0], gamma=1.0)
    assert s_poll > s_clean * 2.0

    # R12 Default Mild Aging (-768) + On-Demand Reversible Recall (+768)
    kv = [(torch.randn(1, 4, 24, 16), torch.randn(1, 4, 24, 16)) for _ in range(4)]
    kv_orig = [(k.clone(), v.clone()) for k, v in kv]
    c17.apply_rope_shift_inplace(kv, [((2, 10), 1.0), ((12, 20), 1.0)], delta_pos=-768.0, start_layer_frac=0.25)
    # Recall unit 0 ONLY
    c17.apply_rope_shift_inplace(kv, [((2, 10), 1.0)], delta_pos=+768.0, start_layer_frac=0.25)
    err_recalled = max((k[:, :, 2:10, :] - kr[:, :, 2:10, :]).abs().max().item() for (k, _), (kr, _) in zip(kv, kv_orig))
    diff_aged = max((k[:, :, 12:20, :] - kr[:, :, 12:20, :]).abs().max().item() for (k, _), (kr, _) in zip(kv, kv_orig))
    assert err_recalled < 1e-4 and diff_aged > 1e-2, f"R12 recall check failed: err={err_recalled}, diff={diff_aged}"
    print(f"[PASS] test_r7_r8_r9_r12_r13_mechanistic_and_schema (r12_recall_err={err_recalled:.2e})")


def test_r11_copy_vs_retrieval_circuit_and_head_rope():
    L, H_q, H_kv, T, D = 4, 8, 4, 20, 16
    poll_m = torch.zeros(L, H_q)
    clean_m = torch.zeros(L, H_q)
    poll_m[2, 3] = 0.90  # Copy head
    clean_m[1, 5] = 0.85  # Retrieval head
    circ = r11.identify_copy_and_retrieval_heads(poll_m, clean_m, top_k_copy=2, top_k_retrieval=2)
    assert (2, 3) in circ["copy_heads"] and (1, 5) in circ["retrieval_heads"]

    # Verify head-selective RoPE touches ONLY specified (layer, kv_head)
    kv = [(torch.randn(1, H_kv, T, D), torch.randn(1, H_kv, T, D)) for _ in range(L)]
    kv_orig = [(k.clone(), v.clone()) for k, v in kv]
    c18.apply_head_selective_rope_shift_inplace(kv, [((4, 12), 1.0)], {2: [1]}, delta_pos=-4096.0)
    # Layer 2 head 1 changed; layer 2 head 0 and layer 1 untouched
    assert (kv[2][0][:, 1, 4:12, :] - kv_orig[2][0][:, 1, 4:12, :]).abs().max().item() > 1e-2
    assert (kv[2][0][:, 0, :, :] - kv_orig[2][0][:, 0, :, :]).abs().max().item() == 0.0
    assert (kv[1][0] - kv_orig[1][0]).abs().max().item() == 0.0
    print("[PASS] test_r11_copy_vs_retrieval_circuit_and_head_rope")


def test_v18_bfcl_multiturn_openai_server():
    raw_fc = '<think>Check.</think><tool_call>{"name": "ls", "arguments": {"a": true}}</tool_call>'
    content, tcs = bfcl_mt.parse_qwen_tool_calls(raw_fc)
    assert content == "" and len(tcs) == 1 and tcs[0]["function"]["name"] == "ls"

    class _MockEngine:
        def generate(self, messages, tools=None, max_tokens=None):
            return {"content": "", "tool_calls": tcs, "prompt_tokens": 30, "triggered": 1, "latency_ms": 9.5}

    server = ThreadingHTTPServer(("127.0.0.1", 0), bfcl_mt.make_openai_handler(_MockEngine(), "Qwen/Qwen3-8B"))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
            assert json.loads(resp.read().decode())["status"] == "ok"
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"model": "Qwen/Qwen3-8B", "messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            out = json.loads(resp.read().decode())
            assert out["choices"][0]["finish_reason"] == "tool_calls"
    finally:
        server.shutdown()
        server.server_close()

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "trace.jsonl"
        tp.write_text(json.dumps({"mode": "r12_default_age_recall", "triggered": 1, "latency_ms": 11.0}) + "\n", encoding="utf-8")
        assert "r12_default_age_recall" in bfcl_mt.summarize_trace(tp)
    print("[PASS] test_v18_bfcl_multiturn_openai_server")


if __name__ == "__main__":
    test_r1_r2_r3_round1()
    test_r4_r6_r10_counterfactual_probes()
    test_r5_phase_gradient_exact_finite_diff()
    test_r7_r8_r9_r12_r13_mechanistic_and_schema()
    test_r11_copy_vs_retrieval_circuit_and_head_rope()
    test_v18_bfcl_multiturn_openai_server()
    print("\nALL V18 (ROUTES 1-13 + NATIVE BFCL MULTI-TURN) UNIT TESTS PASSED.")
