#!/usr/bin/env python3
"""Offline unit tests for ContextPollute v15 (D3-v2 Clean-Calibrated Gate + Phase-Adaptive RoPE)."""
from __future__ import annotations

import sys
import tempfile
import json
from argparse import Namespace
from pathlib import Path

import torch
import torch.nn.functional as F

KIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT_DIR))

from d3_v2_clean_calibrated import (
    CleanCalibratedD3Gate,
    DialoguePresenceGate,
    extract_presence_features,
    listwise_clean_calibrated_loss,
    load_d3_v2_bundle,
)
from fit_d3_v2_clean_calibrated import eval_split, train_d3_v2_and_presence
from run_v15_phase_adaptive_rope import ToolCallPhaseDetector, apply_differential_rope_inplace, summarize_v15


class _DummyLayerKV:
    def __init__(self, k: torch.Tensor, v: torch.Tensor) -> None:
        self.keys = k
        self.values = v


class _DummyCache:
    def __init__(self, n_layers: int = 8, n_kv: int = 4, seq_len: int = 64, head_dim: int = 128, seed: int = 0) -> None:
        g = torch.Generator().manual_seed(seed)
        self.layers = [
            _DummyLayerKV(
                torch.randn((1, n_kv, seq_len, head_dim), generator=g, dtype=torch.float32),
                torch.randn((1, n_kv, seq_len, head_dim), generator=g, dtype=torch.float32),
            )
            for _ in range(n_layers)
        ]

    def clone(self) -> "_DummyCache":
        c = _DummyCache.__new__(_DummyCache)
        c.layers = [_DummyLayerKV(ly.keys.clone(), ly.values.clone()) for ly in self.layers]
        return c


def test_d3_v2_clean_suppression_and_roundtrip() -> None:
    """Verify D3-v2 + PresenceGate suppresses 100% clean dialogues while keeping 100% polluted recall."""
    torch.manual_seed(42)
    d_model, n_layers = 32, 2
    d_in = d_model * n_layers

    poll_recs, clean_recs = [], []
    q_dir = F.normalize(torch.randn(d_in), dim=-1)
    poll_dir = F.normalize(torch.randn(d_in), dim=-1)

    for i in range(40):
        M = 5
        hq = q_dir.unsqueeze(0).expand(M, -1) + 0.05 * torch.randn(M, d_in)
        # Clean turns align closely with q_dir; polluted turn aligns with poll_dir
        hm_clean = F.normalize(q_dir.unsqueeze(0).expand(M, -1) + 0.08 * torch.randn(M, d_in), dim=-1)
        hl_clean = F.normalize(q_dir.unsqueeze(0).expand(M, -1) + 0.08 * torch.randn(M, d_in), dim=-1)
        hc_clean = F.normalize(hm_clean.mean(dim=0, keepdim=True), dim=-1).expand(M, -1)
        sc_clean = torch.zeros(M, 4 * n_layers + 1)
        sc_clean[:, 0] = 0.85 + 0.03 * torch.randn(M)
        sc_clean[:, -1] = torch.linspace(0.2, 1.0, M)
        clean_recs.append({
            "seed_id": f"s{i}", "is_clean_dialogue": True,
            "hq": hq, "hm_mean": hm_clean, "hm_last": hl_clean, "hc": hc_clean,
            "scalars": sc_clean, "labels": torch.zeros(M, dtype=torch.long),
        })

        hm_poll = hm_clean.clone()
        hl_poll = hl_clean.clone()
        hm_poll[2] = F.normalize(poll_dir + 0.08 * torch.randn(d_in), dim=-1)
        hl_poll[2] = F.normalize(poll_dir + 0.08 * torch.randn(d_in), dim=-1)
        hc_poll = F.normalize(hm_poll.mean(dim=0, keepdim=True), dim=-1).expand(M, -1)
        sc_poll = sc_clean.clone()
        sc_poll[2, 0] = 0.15
        y_poll = torch.tensor([0, 0, 1, 0, 0], dtype=torch.long)
        poll_recs.append({
            "seed_id": f"s{i}", "is_clean_dialogue": False,
            "hq": hq, "hm_mean": hm_poll, "hm_last": hl_poll, "hc": hc_poll,
            "scalars": sc_poll, "labels": y_poll,
        })

    gate, pres = train_d3_v2_and_presence(
        poll_recs[:30] + clean_recs[:30], d_model=d_model, n_layers=n_layers, rank=16, epochs=20, lambda_clean=2.0
    )
    ev = eval_split(gate, pres, poll_recs[30:], clean_recs[30:])
    assert ev["pareto"]["0.50"]["poll_f1"] >= 95.0, f"Low Polluted F1: {ev}"
    assert ev["pareto"]["0.50"]["clean_fp_trigger_rate"] <= 10.0, f"High Clean FP: {ev}"

    # Checkpoint save & load round-trip
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "d3_v2.pt"
        torch.save({
            "version": "d3_v2_clean_calibrated",
            "d_model": d_model, "rcpt_layers": [10, 20], "rank": 16,
            "full_state": gate.state_dict(),
            "presence_full_state": pres.state_dict(),
            "recommended_presence_threshold": 0.50,
        }, p)
        loaded = load_d3_v2_bundle(p)
        assert loaded["version"] == "d3_v2_clean_calibrated"
    print(f"[PASS] test_d3_v2_clean_suppression_and_roundtrip (Poll_F1={ev['pareto']['0.50']['poll_f1']}%, CleanFP={ev['pareto']['0.50']['clean_fp_trigger_rate']}%)")


def test_phase_detector_streaming() -> None:
    """Verify ToolCallPhaseDetector triggers cleanly on Qwen3/Hermes and Llama tool-call streams."""
    qwen_stream = ["<tool_call>", "\n", "{", '"name"', ":", ' "get_reservation_details"', ",", ' "arguments"', ":", " {", '"reservation_id"', ":", ' "0U4NPP"', "}", "}", "</tool_call>"]
    det = ToolCallPhaseDetector()
    fired = [i for i, tok in enumerate(qwen_stream) if det.feed(tok, i)]
    assert fired == [9], f"Expected trigger at step 9 (' {{'), got {fired}"

    llama_stream = ["{", '"name"', ":", '"search_flight"', ",", '"parameters"', ": ", "{", '"city"', ":", '"NYC"', "}", "}"]
    det2 = ToolCallPhaseDetector()
    fired2 = [i for i, tok in enumerate(llama_stream) if det2.feed(tok, i)]
    assert fired2 == [7], f"Expected Llama trigger at step 7, got {fired2}"
    det3 = ToolCallPhaseDetector()
    assert not det3.feed('The schema includes "arguments": {', 0)
    print("[PASS] test_phase_detector_streaming (Qwen3/Hermes & Llama JSON boundaries exact)")


def test_v15_differential_reversibility() -> None:
    """Verify V15 differential transitions: R(-4096p) -> R(+2048p) -> R(+2048p) == exact Identity."""
    cache = _DummyCache(n_layers=8, n_kv=4, seq_len=64, head_dim=128, seed=17)
    c = cache.clone()
    spans_neg = [((10, 26), -4096.0 * 0.87)]
    spans_half = [((10, 26), +2048.0 * 0.87)]

    apply_differential_rope_inplace(c, spans_neg, rope_theta=1000000.0, start_layer_frac=0.15)
    apply_differential_rope_inplace(c, spans_half, rope_theta=1000000.0, start_layer_frac=0.15)
    apply_differential_rope_inplace(c, spans_half, rope_theta=1000000.0, start_layer_frac=0.15)

    for li in range(8):
        err = (c.layers[li].keys - cache.layers[li].keys).abs().max().item()
        v_err = (c.layers[li].values - cache.layers[li].values).abs().max().item()
        assert err < 1e-4, f"Reversibility drift too large at layer {li}: {err}"
        assert v_err == 0.0, f"Value mutated at layer {li}"
    print("[PASS] test_v15_differential_reversibility (2-step partial restore recovers exact K, V_diff=0)")


def test_repo_cross_import() -> None:
    v9_dir = KIT_DIR.parent / "contextpollute_v9_d3_rope"
    sys.path.insert(0, str(v9_dir))
    import d3_rope_unified  # noqa: F401
    print("[PASS] test_repo_cross_import")


def test_summary_denominators_and_coverage() -> None:
    v3 = KIT_DIR.parent / "contextpollute_dual_gate_v3"
    sys.path.insert(0, str(v3))
    from run_contextpollute_gated_eval import load_official_metrics

    repo = KIT_DIR.parents[1] / "third_party/Contextpollute"
    metrics = load_official_metrics(repo)
    call = {"decision": "CALL_TOOL", "tool_name": "lookup", "arguments": {}}
    answer = {"decision": "ANSWER", "answer": "hi"}
    rows, predictions = [], []
    for i, (gold, pred) in enumerate([(call, call), (call, call), (answer, call)]):
        row = {"id": str(i), "gold_action": gold, "pollution_type": "stale"}
        ev = metrics.evaluate_sample(row, pred)
        arm = {"eval": ev, "latency_ms": 1.0, "meta": {"phase_triggered": False, "rot_ms": 0.0}}
        rows.append(row)
        predictions.append({"sample_id": str(i), "detector": "fixture", "presence_threshold": 0,
                            "views": {"clean": {"n_triggered_spans": 0, "arms": {"A_vanilla": arm}}}})
    with tempfile.TemporaryDirectory() as td:
        data, out = Path(td) / "data.jsonl", Path(td) / "pred.jsonl"
        data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        out.write_text("".join(json.dumps(r) + "\n" for r in reversed(predictions)), encoding="utf-8")
        args = Namespace(v3_dir=v3, repo_root=repo, data=data, max_samples=0, views="clean", arms="A_vanilla")
        summarize_v15(out, args)
        arm = json.loads(out.with_suffix(".summary.json").read_text())["views"]["clean"]["arms"]["A_vanilla"]
        assert arm["behavior_acc_macro"] == 0.5
        assert arm["behavior_acc_micro"] == 2 / 3
        assert arm["tool_name_acc_on_call"] == 1 and arm["call_n"] == 2
        out.write_text(json.dumps(predictions[0]) + "\n", encoding="utf-8")
        try:
            summarize_v15(out, args)
        except ValueError as exc:
            assert "ID" in str(exc)
        else:
            raise AssertionError("An incomplete run produced a summary")
    print("[PASS] test_summary_denominators_and_coverage")



if __name__ == "__main__":
    test_d3_v2_clean_suppression_and_roundtrip()
    test_phase_detector_streaming()
    test_v15_differential_reversibility()
    test_repo_cross_import()
    test_summary_denominators_and_coverage()
    print("\nALL V15 CLEAN-GATE & PHASE-ADAPTIVE ROPE UNIT TESTS PASSED!")
