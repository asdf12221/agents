#!/usr/bin/env python3
"""Numerical and policy regressions for the v4 follow-up."""
import unittest

import torch
from spatial_crdt_comparison_decoder import abcd_log_odds
from spatial_crdt_v4_comparison import GATE_SCORE, GATE_VERSION, allow_strict_repair, load_gate_calibration


class ProtocolAuditTests(unittest.TestCase):
    def test_margin_resolves_saturated_probabilities_and_excludes_nonchoices(self):
        ids = dict(A=[0, 1], B=[2], C=[3], D=[4])
        logits = torch.tensor([[22., 21., 0., 0., 0., -10.], [30., 29., 0., 0., 0., 500.]])
        self.assertTrue(torch.all(logits[:, :5].softmax(-1)[:, 0:2].sum(-1) == 1))
        actual = abcd_log_odds(logits, ids)
        self.assertTrue(torch.all(torch.isfinite(actual)))
        self.assertAlmostEqual(float(actual[1, 0] - actual[0, 0]), 8., places=5)
        logits[:, -1] = 1e5
        torch.testing.assert_close(abcd_log_odds(logits, ids), actual)
        torch.testing.assert_close(abcd_log_odds(logits + 100., ids), actual)

    def test_calibration_requires_current_contract(self):
        args = "Qwen", "sha"
        base = dict(model=args[0], tokenizer_sha256=args[1], thresholds=dict(A=22., B=23.),
                    score_type=GATE_SCORE, version=GATE_VERSION)
        self.assertEqual(load_gate_calibration(base, *args), base["thresholds"])
        for invalid in (dict(version="question-evidence-abcd-v1"), dict(score_type="probability"),
                        dict(thresholds=dict(A=22., B=float("nan")))):
            with self.assertRaises(ValueError):
                load_gate_calibration(dict(base, **invalid), *args)

    def test_strict_policy_requires_audited_conflict(self):
        for status in ("DISCONNECTED_ABSTAIN", "INSUFFICIENT_EVIDENCE", "PASSED"):
            self.assertFalse(allow_strict_repair(status))
        self.assertTrue(allow_strict_repair("FAILED_CONFLICT"))


if __name__ == "__main__":
    unittest.main()
