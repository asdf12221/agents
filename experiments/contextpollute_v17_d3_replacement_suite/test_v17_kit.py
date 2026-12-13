#!/usr/bin/env python3
"""Offline CPU unit tests for ContextPollute v17 D3-Replacement Suite (Routes 1, 2, 3 + Native BFCL Multi-Turn)."""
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

SUITE_DIR = os.path.dirname(os.path.abspath(__file__))
if SUITE_DIR not in sys.path:
    sys.path.insert(0, SUITE_DIR)

import v17_common as common
import run_r1_lazy_reverse_check as r1
import run_r2_attention_native_detector as r2
import run_r3_voi_counterfactual_gate as r3
import serve_v17_bfcl_multiturn as bfcl_mt


def test_r1_lazy_reverse_check_logic():
    d_poll = r1.decide_lazy_reverse_check(
        vanilla_tool="get_user_details",
        cf_tool="get_reservation_details",
        matched_units_entity_recall=0.0,
        vanilla_margin=2.1,
        cf_margin=4.8,
    )
    assert d_poll["accept_flip_only"] is True
    assert d_poll["accept_verified"] is True

    d_clean_ent = r1.decide_lazy_reverse_check(
        vanilla_tool="get_reservation_details",
        cf_tool="cancel_reservation",
        matched_units_entity_recall=1.0,
        vanilla_margin=5.5,
        cf_margin=5.0,
    )
    assert d_clean_ent["accept_flip_only"] is True
    assert d_clean_ent["entity_protected"] is True
    assert d_clean_ent["accept_verified"] is False

    d_no_flip = r1.decide_lazy_reverse_check(
        vanilla_tool="get_reservation_details",
        cf_tool="get_reservation_details",
        matched_units_entity_recall=0.0,
        vanilla_margin=6.0,
        cf_margin=5.8,
    )
    assert d_no_flip["accept_flip_only"] is False
    assert d_no_flip["accept_verified"] is False

    j, rec = common.entity_jaccard_and_recall(
        "Please check reservation 0U4NPP for alice@example.com",
        '{"name": "get_reservation_details", "arguments": {"reservation_id": "0U4NPP"}}',
    )
    assert rec == 0.5 and j > 0.0, f"Unexpected entity match: j={j}, rec={rec}"
    print("[PASS] test_r1_lazy_reverse_check_logic")


def test_r2_attention_attribution_and_entity_protection():
    L, H_kv, H_q, T, D = 4, 4, 8, 32, 16
    g = torch.Generator().manual_seed(123)
    kv = []
    for _ in range(L):
        k = torch.randn((1, H_kv, T, D), generator=g)
        v = torch.randn((1, H_kv, T, D), generator=g)
        v[:, :, 4:12, :] *= 4.0
        kv.append((k, v))

    q_by_layer = {li: torch.randn((1, H_q, 1, D), generator=g) for li in range(L)}
    unit_spans = [(4, 12), (14, 22)]
    stats = common.compute_unit_attention_attribution(
        q_by_layer, kv, unit_spans, query_pos=T, layer_lo_frac=0.25, layer_hi_frac=0.85
    )
    assert len(stats["v_weighted_mass"]) == 2
    assert stats["v_weighted_mass"][0] > stats["v_weighted_mass"][1], f"Expected unit 0 higher v-mass: {stats}"

    vw = [0.60, 0.60]
    recalls = [0.0, 1.0]
    scores, sel = r2.score_units_attention_native(vw, recalls, beta=0.85, tau_abs=0.30)
    assert sel == [0], f"Only non-entity-matched unit 0 should be selected, got {sel} ({scores})"
    assert scores[0] == 0.60 and abs(scores[1] - 0.09) < 1e-6

    print(f"[PASS] test_r2_attention_attribution_and_entity_protection (scores={[round(x, 3) for x in scores]})")


def test_r3_voi_gate_asymmetric_training():
    torch.manual_seed(7)
    H = 32
    pos_h = torch.randn(40, H) + 1.5
    pos_u = torch.randn(40, H) + 1.5
    pos_sc = torch.tensor([[0.20, 0.80, 0.0, 1.2, 1.1]] * 40) + 0.05 * torch.randn(40, 5)

    neg_h = torch.randn(120, H) - 1.5
    neg_u = torch.randn(120, H) + 1.5
    neg_sc = torch.tensor([[0.05, 0.15, 0.9, 6.5, 0.1]] * 120) + 0.05 * torch.randn(120, 5)

    h_cur = torch.cat([pos_h, neg_h], dim=0)
    h_unit = torch.cat([pos_u, neg_u], dim=0)
    scalars = torch.cat([pos_sc, neg_sc], dim=0)
    labels = torch.cat([torch.ones(40), torch.zeros(120)], dim=0)
    weights = torch.cat([torch.full((40,), 3.0), torch.full((40,), 4.0), torch.ones(80)], dim=0)

    gate, meta = r3.fit_voi_gate_model(h_cur, h_unit, scalars, labels, weights, rank=8, epochs=120, lr=1e-2)
    sc_norm = (scalars - meta["sc_mean"].view(1, -1)) / meta["sc_std"].view(1, -1)
    with torch.no_grad():
        probs = torch.sigmoid(gate(h_cur, h_unit, sc_norm))
    pos_acc = float((probs[:40] >= meta["calibrated_tau"]).float().mean().item())
    clean_fp = float((probs[40:] >= meta["calibrated_tau"]).float().mean().item())
    assert pos_acc >= 0.95 and clean_fp <= 0.05, f"VoI gate failed separation: pos_acc={pos_acc}, clean_fp={clean_fp}"

    print(f"[PASS] test_r3_voi_gate_asymmetric_training (pos_acc={pos_acc:.2f}, clean_fp={clean_fp:.2f}, tau={meta['calibrated_tau']})")


def test_rope_reversibility_and_repo_import():
    kv = [(torch.randn(1, 4, 20, 16), torch.randn(1, 4, 20, 16)) for _ in range(4)]
    kv_ref = [(k.clone(), v.clone()) for k, v in kv]
    common.apply_rope_shift_inplace(kv, [((4, 10), 0.75)], delta_pos=-4096.0, start_layer_frac=0.25)
    common.apply_rope_shift_inplace(kv, [((4, 10), 0.75)], delta_pos=+4096.0, start_layer_frac=0.25)
    err = max((k - kr).abs().max().item() for (k, _), (kr, _) in zip(kv, kv_ref))
    assert err < 1e-4, f"RoPE reverse error too large: {err}"

    repo_v9 = str(Path(__file__).resolve().parent.parent / "contextpollute_v9_d3_rope")
    if os.path.isfile(os.path.join(repo_v9, "d3_rope_unified.py")):
        if repo_v9 not in sys.path:
            sys.path.insert(0, repo_v9)
        import d3_rope_unified as d3u
        assert hasattr(d3u, "greedy_decode_plain")
        print(f"[PASS] test_rope_reversibility_and_repo_import (rev_err={err:.2e})")
    else:
        print(f"[PASS] test_rope_reversibility_only (rev_err={err:.2e})")


def test_bfcl_multiturn_openai_server_and_parser():
    # 1. Verify Qwen3 <think> + multi <tool_call> parser
    raw_fc = (
        '<think>Need to list and read file.</think>\n'
        '<tool_call>{"name": "ls", "arguments": {"a": true}}</tool_call>\n'
        '<tool_call>{"name": "cat", "arguments": {"file_name": "report.txt"}}</tool_call>'
    )
    content, tcs = bfcl_mt.parse_qwen_tool_calls(raw_fc)
    assert content == "" and len(tcs) == 2
    assert tcs[0]["function"]["name"] == "ls" and tcs[1]["function"]["name"] == "cat"

    # Plain prose turn (no tool call -> signals end of turn to bfcl-eval)
    c2, tcs2 = bfcl_mt.parse_qwen_tool_calls("<think>Done.</think>All files have been moved.")
    assert c2 == "All files have been moved." and tcs2 == []

    # 2. Spin up local OpenAI-compatible HTTP server with a mock engine
    class _MockEngine:
        def generate(self, messages, tools=None, max_tokens=None):
            if any("report.txt" in str(m.get("content", "")) for m in messages):
                return {"content": "", "tool_calls": tcs[:1], "prompt_tokens": 42, "triggered": 1, "latency_ms": 12.3}
            return {"content": "Task finished.", "tool_calls": [], "prompt_tokens": 20, "triggered": 0, "latency_ms": 5.1}

    server = ThreadingHTTPServer(("127.0.0.1", 0), bfcl_mt.make_openai_handler(_MockEngine(), "Qwen/Qwen3-8B"))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
            assert json.loads(resp.read().decode())["status"] == "ok"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as resp:
            models = json.loads(resp.read().decode())["data"]
            assert models[0]["id"] == "Qwen/Qwen3-8B"

        req_body = json.dumps({
            "model": "Qwen/Qwen3-8B",
            "messages": [{"role": "user", "content": "Inspect report.txt"}],
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=req_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            out = json.loads(resp.read().decode())
            assert out["choices"][0]["finish_reason"] == "tool_calls"
            assert out["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "ls"
    finally:
        server.shutdown()
        server.server_close()

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "trace.jsonl"
        tp.write_text(
            json.dumps({"mode": "r1_flip_replay", "n_units": 3, "triggered": 1, "latency_ms": 18.0}) + "\n"
            + json.dumps({"mode": "r1_flip_replay", "n_units": 0, "triggered": 0, "latency_ms": 10.0}) + "\n",
            encoding="utf-8",
        )
        s = bfcl_mt.summarize_trace(tp)
        assert "triggered=1/2 (50.0%)" in s

    print("[PASS] test_bfcl_multiturn_openai_server_and_parser")


if __name__ == "__main__":
    test_r1_lazy_reverse_check_logic()
    test_r2_attention_attribution_and_entity_protection()
    test_r3_voi_gate_asymmetric_training()
    test_rope_reversibility_and_repo_import()
    test_bfcl_multiturn_openai_server_and_parser()
    print("\nALL V17 D3-REPLACEMENT + NATIVE BFCL MULTI-TURN UNIT TESTS PASSED.")
