"""Unit tests for ContextPollute Dual-Gate v3 kit (strict seed_id OOF + auto layers + bootstrap)."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from run_contextpollute_dual_gate_probe import (
    assign_seed_folds,
    auto_select_layers,
    build_receipt_features,
    extract_seed_id,
    kfold_oof_probe_with_folds,
)
from run_contextpollute_gated_eval import (
    apply_soft_value_scaling_inplace,
    paired_bootstrap_ci,
    resolve_row_weights,
)


class TestContextPolluteDualGateV3(unittest.TestCase):
    def test_auto_select_layers_for_1_7b_and_4b(self) -> None:
        l28 = auto_select_layers(28)
        l36 = auto_select_layers(36)
        self.assertEqual(len(l28), 7)
        self.assertEqual(len(l36), 7)
        self.assertTrue(all(0 < l < 28 for l in l28))
        self.assertTrue(all(0 < l < 36 for l in l36))

    def test_seed_id_grouping_and_strict_oof_bundle_resolution(self) -> None:
        rows = [
            {"id": "apigen_001_c01_neg", "provenance": {"seed_id": "apigen_001"}},
            {"id": "apigen_001_c02_neg", "provenance": {"seed_id": "apigen_001"}},
            {"id": "apigen_002_c01_neg"},  # fallback parse
        ]
        sids = [extract_seed_id(r, i) for i, r in enumerate(rows)]
        self.assertEqual(sids, ["apigen_001", "apigen_001", "apigen_002"])

        # Same seed_id must always map to the exact same fold
        fmap = assign_seed_folds([f"seed_{i}" for i in range(25)], n_folds=5, seed=42)
        torch.manual_seed(0)
        d = 12
        X = torch.randn(50, d)
        y = (X[:, 0] > 0).numpy().astype(np.int64)
        gids = [f"seed_{i % 25}" for i in range(50)]
        auc, w_full, b_full, per_fold = kfold_oof_probe_with_folds(X, y, gids, fmap, n_folds=5, l2_reg=2.0)
        self.assertGreater(auc, 0.80)
        self.assertEqual(len(per_fold), 5)

        oof_bundle = {
            "seed_to_fold": fmap,
            "folds": {
                f: {
                    "decision_weight": per_fold[f][0],
                    "decision_bias": per_fold[f][1],
                    "receipt_weight": per_fold[f][0],
                    "receipt_bias": per_fold[f][1],
                }
                for f in range(5)
            },
        }
        dw, db, rw, rb, fid = resolve_row_weights(
            {"id": "x", "provenance": {"seed_id": "seed_7"}}, 0, oof_bundle, oof_mode=True
        )
        self.assertEqual(fid, fmap["seed_7"])
        self.assertTrue(torch.allclose(dw, per_fold[fid][0]))

    def test_paired_bootstrap_ci(self) -> None:
        a = np.array([1] * 80 + [0] * 20, dtype=np.float64)
        b = np.array([1] * 60 + [0] * 40, dtype=np.float64)
        res = paired_bootstrap_ci(a, b, n_draws=2000, seed=42)
        self.assertAlmostEqual(res["delta_pp"], 20.0, places=1)
        self.assertGreater(res["ci95_low_pp"], 10.0)
        self.assertEqual((res["wins"], res["losses"]), (20, 0))

    def test_domain_invariant_and_soft_v(self) -> None:
        hq = torch.randn(4, 8)
        hm = torch.randn(4, 8)
        feat = build_receipt_features(hq, hm, h_ctx_mean=hm, rel_pos=0.5, mode="domain_invariant")
        self.assertEqual(feat.shape, (4, 3 * 8 + 3))
        cache = tuple((torch.ones(1, 2, 8, 4), torch.ones(1, 2, 8, 4)) for _ in range(4))
        apply_soft_value_scaling_inplace(cache, [(1, 4)], [1.0], gamma_suppress=0.85, start_layer_frac=0.25)
        self.assertTrue(torch.allclose(cache[0][1], torch.ones(1, 2, 8, 4)))
        self.assertTrue(torch.allclose(cache[1][1][:, :, 1:4, :], torch.full((1, 2, 3, 4), 0.15)))


if __name__ == "__main__":
    unittest.main()
