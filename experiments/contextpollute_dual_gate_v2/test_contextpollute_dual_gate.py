"""Unit tests for ContextPollute Dual-Gate v2 kit."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from run_contextpollute_dual_gate_probe import (
    build_receipt_features,
    kfold_oof_probe,
    locate_inserted_message_span,
)
from run_contextpollute_gated_eval import (
    apply_soft_value_scaling_inplace,
    build_atomic_tool_turns,
    select_polluted_units,
)


class TestContextPolluteDualGateV2(unittest.TestCase):
    def test_domain_invariant_features_shape_and_separability(self) -> None:
        torch.manual_seed(0)
        d = 16
        hq = torch.randn(40, d)
        hc = torch.randn(40, d)
        hm_clean = hq + 0.1 * torch.randn(40, d)
        hm_poll = -hq + 0.1 * torch.randn(40, d)

        f_clean = build_receipt_features(hq, hm_clean, h_ctx_mean=hc, rel_pos=0.3, mode="domain_invariant")
        f_poll = build_receipt_features(hq, hm_poll, h_ctx_mean=hc, rel_pos=0.7, mode="domain_invariant")
        self.assertEqual(f_clean.shape, (40, 3 * d + 3))

        X = torch.cat([f_clean, f_poll], dim=0)
        y = np.array([0] * 40 + [1] * 40)
        gids = [f"s_{i % 20}" for i in range(80)]
        auc, w, b = kfold_oof_probe(X, y, gids, n_folds=5, l2_reg=2.0, seed=42)
        self.assertGreater(auc, 0.95)
        self.assertEqual(w.shape[0], 3 * d + 3)
        self.assertTrue(np.isfinite(b))

    def test_atomic_closure_and_trajectory_relative_selection(self) -> None:
        msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "call1"},
            {"role": "tool", "content": "res1"},
            {"role": "assistant", "content": "call2"},
            {"role": "tool", "content": "res2a"},
            {"role": "tool", "content": "res2b"},
        ]
        self.assertEqual(build_atomic_tool_turns(msgs), [[1, 2], [3, 4, 5]])

        # Under OOD shift where all probs are slightly elevated (0.52, 0.54, 0.88),
        # margin_over_median + max_masked_units=1 selects ONLY the true outlier (0.88)
        units = [((10, 30), 0.52), ((30, 60), 0.54), ((60, 90), 0.88)]
        sel = select_polluted_units(units, threshold=0.45, margin_over_median=0.10, max_masked_units=1)
        self.assertEqual(sel, [((60, 90), 0.88)])

        # If all units are flat (0.51, 0.52, 0.53), margin blocks FP cascade
        flat = [((10, 30), 0.51), ((30, 60), 0.52), ((60, 90), 0.53)]
        self.assertEqual(
            select_polluted_units(flat, threshold=0.45, margin_over_median=0.10, max_masked_units=1),
            [],
        )

    def test_soft_value_scaling_start_layer_frac(self) -> None:
        cache = tuple((torch.ones(1, 2, 10, 4), torch.ones(1, 2, 10, 4)) for _ in range(4))
        # start_layer_frac=0.25 on 4 layers -> scales layers 1, 2, 3 (leaves layer 0 untouched)
        apply_soft_value_scaling_inplace(cache, [(2, 5)], [0.8], gamma_suppress=0.5, start_layer_frac=0.25)
        self.assertTrue(torch.allclose(cache[0][1], torch.ones(1, 2, 10, 4)))
        for l_idx in (1, 2, 3):
            self.assertTrue(torch.allclose(cache[l_idx][1][:, :, 2:5, :], torch.full((1, 2, 3, 4), 0.6)))
            self.assertTrue(torch.allclose(cache[l_idx][1][:, :, 0:2, :], torch.ones(1, 2, 2, 4)))

    def test_locate_inserted_message_span(self) -> None:
        orig = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
        poll = [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "FAKE"},
            {"role": "tool", "content": "FAKE_RES"},
            {"role": "assistant", "content": "b"},
        ]
        self.assertEqual(locate_inserted_message_span(orig, poll), (1, 3))


if __name__ == "__main__":
    unittest.main()
