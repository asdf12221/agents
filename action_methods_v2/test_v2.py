"""Unit tests for action_methods_v2 (CPU-safe, no GPU weights required)."""

import unittest
import torch

from action_control.tasks import VIEWS, cells
from action_methods.runner import summarize_methods
from action_methods_v2 import ALL_V2_METHODS, TRAINED_V2, ZERO_TRAIN_V2
from action_methods_v2.learned_v2 import (
    LearnedALiBiInverse,
    NeuralFeedbackController,
    RoPESTN,
    rope_stn_features,
)
from action_methods_v2.runner_v2 import arm_names_v2
from action_methods_v2.zero_train_v2 import cfg_amplify_norm_preserving, secant_root
from run_action_methods_v2 import resolve_methods_v2


class TestActionMethodsV2(unittest.TestCase):
    def test_resolve_methods_v2(self):
        self.assertEqual(resolve_methods_v2(["all"]), list(ALL_V2_METHODS))
        self.assertEqual(resolve_methods_v2(["zero_train"]), list(ZERO_TRAIN_V2))
        self.assertEqual(resolve_methods_v2(["trained"]), list(TRAINED_V2))
        self.assertEqual(
            resolve_methods_v2(["V2_alibi_inv", "V2_eq_rope", "V2_eq_rope"]),
            ["V2_eq_rope", "V2_alibi_inv"],
        )
        with self.assertRaises(ValueError):
            resolve_methods_v2(["V2_nonexistent"])

    def test_arm_names_v2(self):
        arms = arm_names_v2(list(ALL_V2_METHODS), alpha_sweep=False)
        self.assertIn("base", arms)
        self.assertIn("V2_mlp_gain", arms)
        self.assertIn("V2_skip_anchor", arms)
        self.assertIn("V2_m7_fixed", arms)
        self.assertIn("V2_m7_fixed_15", arms)
        self.assertNotIn("V2_alpha_050", arms)

        arms_sw = arm_names_v2(["V2_eq_rope"], alpha_sweep=True)
        self.assertEqual(
            arms_sw,
            ["base", "V2_eq_rope", "V2_alpha_025", "V2_alpha_050", "V2_alpha_075", "V2_alpha_100"],
        )

    def test_secant_root_equilibrium(self):
        # f(a) = 2*(a - 0.65) -> exact root at 0.65
        root, hist = secant_root(lambda a: 2.0 * (a - 0.65), a0=0.0, a1=0.5, steps=2)
        self.assertAlmostEqual(root, 0.65, places=4)
        self.assertGreaterEqual(len(hist), 2)

        # Clamped within [lo, hi]
        root2, _ = secant_root(lambda a: a - 5.0, a0=0.0, a1=0.5, steps=2, lo=-0.25, hi=1.25)
        self.assertLessEqual(root2, 1.25)
        self.assertGreaterEqual(root2, -0.25)

    def test_cfg_amplify_norm_preserving(self):
        torch.manual_seed(0)
        hr = torch.randn(64)
        hn = hr + 0.1 * torch.randn(64)
        out = cfg_amplify_norm_preserving(hr, hn, gamma=2.5)
        self.assertEqual(out.shape, hr.shape)
        self.assertAlmostEqual(float(out.norm()), float(hr.norm()), places=4)
        # Difference direction is amplified
        self.assertGreater(float((out - hn).norm()), float((hr - hn).norm()))

    def test_rope_stn_fit_and_predict(self):
        torch.manual_seed(1)
        rows = []
        for i in range(24):
            early = 10 + (i % 5) * 5
            late = 60 + (i % 4) * 10
            h = torch.randn(32)
            feat = rope_stn_features(early, late, 120, h)
            target = 0.25 if i % 2 == 0 else 0.85
            rows.append(dict(feat=feat, alpha_target=target))
        state, meta = RoPESTN.fit(rows, seed=7, epochs=15, dim=16)
        self.assertIsNotNone(state)
        self.assertEqual(meta["status"], "trained")
        model = RoPESTN(state)
        pred = model.predict_alpha(rows[0]["feat"])
        self.assertGreaterEqual(pred, -0.25)
        self.assertLessEqual(pred, 1.25)

    def test_neural_feedback_controller_fit_and_step(self):
        torch.manual_seed(2)
        trajs = []
        for i in range(16):
            # Late MLP hurts margin (-0.6), Attn helps (+0.5)
            summaries = torch.randn(6, 6)
            a_proj = torch.full((6,), 0.5)
            m_proj = torch.full((6,), -0.6)
            trajs.append(
                dict(
                    summaries=summaries,
                    attn_proj=a_proj,
                    mlp_proj=m_proj,
                    init_margin=0.2,
                )
            )
        state, meta = NeuralFeedbackController.fit(trajs, seed=9, epochs=25)
        self.assertIsNotNone(state)
        self.assertEqual(meta["status"], "trained")
        ctrl = NeuralFeedbackController(state)
        h = None
        for t in range(6):
            ua, um, h = ctrl.step_control(trajs[0]["summaries"][t], h)
            self.assertGreaterEqual(ua, -0.5)
            self.assertLessEqual(ua, 0.5)
            self.assertGreaterEqual(um, 0.0)
            self.assertLessEqual(um, 0.8)

    def test_learned_alibi_inverse_fit_and_predict(self):
        torch.manual_seed(3)
        rows = []
        for i in range(20):
            early = 10 + i
            late = 50 + 2 * i
            geom = LearnedALiBiInverse.pair_features(early, late, 120)
            rows.append(dict(geom=geom, bias_target=1.2))
        state, meta = LearnedALiBiInverse.fit(rows, seed=11, epochs=25)
        self.assertIsNotNone(state)
        self.assertEqual(meta["status"], "trained")
        kernel = LearnedALiBiInverse(state)
        pred = kernel.predict_bias(15, 60, 120)
        self.assertGreater(pred, 0.0)
        self.assertLessEqual(abs(pred), 3.0)

    def test_summarize_methods_v2_compatibility(self):
        arms = arm_names_v2(["V2_eq_rope", "V2_m7_fixed"], alpha_sweep=False)
        rows = []
        for fam in range(2):
            for v, o in cells("pilot"):
                for view in VIEWS:
                    good = dict(choice="correct", flag=True, mark=True)
                    bad = dict(choice="rival", flag=True, mark=True)
                    arm_map = {a: [good, good] for a in arms}
                    if view == "back":
                        arm_map["base"] = [bad, good]
                    rows.append(
                        dict(
                            meta=dict(family=fam, v=v, o=o, view=view, source="A"),
                            eligible=True,
                            boundaries=[5, 5],
                            arms=arm_map,
                        )
                    )
        summary, table = summarize_methods(rows, arms, num_families=2)
        self.assertEqual(summary["views"]["back"]["counts"]["base"]["both_correct"], 0)
        self.assertEqual(summary["views"]["back"]["counts"]["V2_eq_rope"]["both_correct"], 8)
        self.assertEqual(summary["cross_order_back"]["V2_eq_rope"]["all4_correct"], 4)
        self.assertGreater(len(table), 0)


if __name__ == "__main__":
    unittest.main()
