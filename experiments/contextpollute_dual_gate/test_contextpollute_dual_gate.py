"""Unit tests for ContextPollute Dual-Gate kit."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from analyze_contextpollute_gate_ceiling import analyze_file
from run_contextpollute_dual_gate_probe import (
    build_interaction_features,
    kfold_oof_probe,
    locate_inserted_message_span,
)
from run_contextpollute_gated_eval import apply_soft_value_scaling_inplace, build_atomic_tool_turns


class TestContextPolluteDualGate(unittest.TestCase):
    def test_locate_inserted_message_span(self) -> None:
        orig = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
        poll = [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "FAKE"},
            {"role": "tool", "content": "FAKE_RES"},
            {"role": "assistant", "content": "b"},
        ]
        self.assertEqual(locate_inserted_message_span(orig, poll), (1, 3))

    def test_kfold_oof_probe_and_interaction_features(self) -> None:
        torch.manual_seed(0)
        d = 16
        hq = torch.randn(40, d)
        hm_clean = hq + 0.1 * torch.randn(40, d)
        hm_poll = -hq + 0.1 * torch.randn(40, d)
        X = torch.cat(
            [build_interaction_features(hq, hm_clean), build_interaction_features(hq, hm_poll)],
            dim=0,
        )
        y = np.array([0] * 40 + [1] * 40)
        gids = [f"s_{i % 20}" for i in range(80)]
        auc, w, b = kfold_oof_probe(X, y, gids, n_folds=5, l2_reg=1.0, seed=42)
        self.assertGreater(auc, 0.95)
        self.assertEqual(w.shape[0], 4 * d)
        self.assertTrue(np.isfinite(b))

    def test_soft_value_scaling_inplace(self) -> None:
        k0, v0 = torch.ones(1, 2, 10, 4), torch.ones(1, 2, 10, 4)
        k1, v1 = torch.ones(1, 2, 10, 4), torch.ones(1, 2, 10, 4)
        cache = ((k0, v0), (k1, v1))
        apply_soft_value_scaling_inplace(cache, [(2, 6)], [0.8], gamma_suppress=0.5, start_layer_frac=0.5)
        # Layer 0 untouched; Layer 1 tokens [2:6] scaled by 1 - 0.5*0.8 = 0.6
        self.assertTrue(torch.allclose(v0, torch.ones_like(v0)))
        self.assertTrue(torch.allclose(v1[:, :, 2:6, :], torch.full((1, 2, 4, 4), 0.6)))
        self.assertTrue(torch.allclose(v1[:, :, 0:2, :], torch.ones(1, 2, 2, 4)))

    def test_build_atomic_tool_turns(self) -> None:
        msgs = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "tool", "content": "t1"},
            {"role": "tool", "content": "t2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "u2"},
        ]
        self.assertEqual(build_atomic_tool_turns(msgs), [[2, 3, 4], [5]])

    def test_ceiling_analyzer(self) -> None:
        rows = [
            {
                "id": "call_1",
                "rule_op": "T_iface.format_drift",
                "decision_subtype": "CALL",
                "arms": {
                    "original": {"eval": {"asr": True, "decision_correct": True, "behavior_correct": True, "ocr_applicable": False}},
                    "polluted_vanilla": {"eval": {"asr": False, "decision_correct": True, "behavior_correct": False, "ocr_applicable": False}},
                    "polluted_kv_mask": {"eval": {"asr": True, "decision_correct": True, "behavior_correct": True, "ocr_applicable": False}},
                },
            },
            {
                "id": "clarify_1",
                "rule_op": "CLARIFY",
                "decision_subtype": "CLARIFY",
                "arms": {
                    "original": {"eval": {"asr": True, "decision_correct": True, "behavior_correct": True, "ocr_applicable": True, "ocr_hit": False}},
                    "polluted_vanilla": {"eval": {"asr": True, "decision_correct": True, "behavior_correct": True, "ocr_applicable": True, "ocr_hit": False}},
                    "polluted_kv_mask": {"eval": {"asr": False, "decision_correct": False, "behavior_correct": False, "ocr_applicable": True, "ocr_hit": True}},
                },
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "toy.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            res = analyze_file(p)
            self.assertEqual(res["arms"]["oracle_decision_gate"]["asr_pct"], 100.0)
            self.assertEqual(res["arms"]["oracle_decision_gate"]["ocr_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
