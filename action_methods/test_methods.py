"""Unit tests for all 6 mechanism-driven methods (no LLM weights required)."""

import unittest
import torch

from action_control.tasks import VIEWS
from action_methods import ALL_METHODS, TRAINED_METHODS, ZERO_TRAIN_METHODS
from action_methods.common import (
    antagonism_stats,
    build_block_diagonal_mask,
    build_parallel_position_ids,
    js_divergence,
    make_neutral_tail,
)
from action_methods.flow_models import (
    AntagonisticResidualFlow,
    CounterfactualBridgeFlow,
    FlowGatedSuffixRoPE,
    joint_risk_feature,
)
from action_methods.runner import arm_names, summarize_methods
from action_methods.zero_train import (
    adaptive_lambda,
    damp_mlp_vector,
    debias_logits_vector,
    debias_residual_vector,
)


class _DummyTok:
    vocab_size = 100

    def encode(self, text, add_special_tokens=False):
        return [ord(text[0]) % 97]


class TestActionMethods(unittest.TestCase):
    def test_single_token_trace_shapes(self):
        a = torch.tensor([1., 2., 3.])
        self.assertEqual(antagonism_stats({3: a}, {3: -a}),
                         antagonism_stats({3: a[None, None]}, {3: -a[None, None]}))

    def test_unfitted_method_fails_closed(self):
        from action_methods.runner import evaluate_one
        with self.assertRaisesRegex(ValueError, "Unfitted"):
            evaluate_one(object(), ({}, [], [], []), TRAINED_METHODS, {}, 32, 4)

    def test_registry_and_arm_names(self):
        self.assertEqual(len(ALL_METHODS), 6)
        self.assertEqual(set(ZERO_TRAIN_METHODS) | set(TRAINED_METHODS), set(ALL_METHODS))
        arms = arm_names(list(ALL_METHODS))
        self.assertIn("base", arms)
        self.assertIn("M3_parallel_rope_nomask", arms)
        self.assertIn("M6_mlp_damping_full", arms)
        self.assertIn("M7_neutral_debias_logits", arms)

    def test_m3_parallel_positions_and_mask(self):
        early = [10, 11, 12]
        late = [20, 21, 22]
        pos = build_parallel_position_ids(30, early, late)
        self.assertEqual(pos[10:13], [10, 11, 12])
        # Late block shares exact start coordinate with early block.
        self.assertEqual(pos[20:23], [10, 11, 12])
        # Post-late query tokens stay monotonic without colliding with history.
        self.assertEqual(pos[23:], list(range(23, 30)))

        mask = build_block_diagonal_mask(30, early, late)
        self.assertEqual(tuple(mask.shape), (1, 1, 30, 30))
        # Late block cannot attend to early block.
        for li in late:
            for ei in early:
                self.assertLess(float(mask[0, 0, li, ei]), -1e10)
        # Query token after both blocks can attend to both early and late blocks.
        for ei in early + late:
            self.assertEqual(float(mask[0, 0, 25, ei]), 0.0)

    def test_m6_antagonism_damping_zero_harm_when_aligned(self):
        a = torch.tensor([1.0, 0.0, 0.0, 0.0])
        m_aligned = torch.tensor([2.0, 1.0, 0.0, 0.0])
        out_aligned, info_a = damp_mlp_vector(a, m_aligned, tau=0.15, alpha=0.8, axis_only=True)
        self.assertFalse(info_a["triggered"])
        self.assertTrue(torch.allclose(out_aligned, m_aligned))

        # Strongly opposing MLP should have its opposing component damped while orthogonal stays intact.
        m_opp = torch.tensor([-2.0, 3.0, 0.0, 0.0])
        out_opp, info_o = damp_mlp_vector(a, m_opp, tau=0.15, alpha=0.8, axis_only=True)
        self.assertTrue(info_o["triggered"])
        self.assertGreater(float(out_opp[0]), float(m_opp[0]))  # less negative along -a
        self.assertAlmostEqual(float(out_opp[1]), 3.0, places=5)  # orthogonal preserved

        # Full-vector damping scales both components.
        out_full, _ = damp_mlp_vector(a, m_opp, tau=0.15, alpha=0.8, axis_only=False)
        self.assertLess(float(out_full[1]), 3.0)

    def test_m7_neutral_debiasing_math(self):
        tok = _DummyTok()
        tail = [11, 22, 33]
        n_tail = make_neutral_tail(tok, tail, rival_tail=[12, 22, 33])
        self.assertEqual(len(n_tail), len(tail))
        self.assertNotIn(n_tail[0], (11, 12))
        self.assertEqual(n_tail[1:], tail[1:])

        # Monotonicity of Jq adaptive gate
        self.assertLess(adaptive_lambda(0.01), adaptive_lambda(0.25))

        # Residual orthogonal projection removes positive alignment with h_null only
        h_null = torch.tensor([1.0, 0.0, 0.0])
        h_real = torch.tensor([4.0, 2.0, 0.0])
        delta = debias_residual_vector(h_real, h_null, lam=0.5)
        self.assertTrue(torch.allclose(h_real + delta, torch.tensor([2.0, 2.0, 0.0])))

        # Negative alignment should not be pushed further negative
        h_neg = torch.tensor([-4.0, 2.0, 0.0])
        self.assertTrue(torch.allclose(debias_residual_vector(h_neg, h_null, lam=0.5), torch.zeros(3)))

        # Logits subtraction
        lr = torch.tensor([2.0, 5.0])
        ln = torch.tensor([0.5, 4.0])
        deb = debias_logits_vector(lr, ln, lam=1.0)
        self.assertGreater(float(deb[0]), float(deb[1]))

        # JS divergence sanity
        p = torch.tensor([0.9, 0.1]).log()
        q = torch.tensor([0.1, 0.9]).log()
        self.assertAlmostEqual(float(js_divergence(p, p)), 0.0, places=5)
        self.assertGreater(float(js_divergence(p, q)), 0.3)

    def test_m1_antagonistic_flow_train_and_rectify(self):
        torch.manual_seed(0)
        samples = []
        for i in range(40):
            a = torch.randn(16)
            m = 0.8 * a + 0.1 * torch.randn(16)  # normal aligned co-evolution
            samples.append(dict(attn=a, mlp=m, layer_norm=0.75 + 0.01 * (i % 5)))
        state, info = AntagonisticResidualFlow.fit(samples, seed=11, epochs=6, dim=8)
        self.assertEqual(info["status"], "trained")
        model = AntagonisticResidualFlow(state)

        # Aligned sample should pass untouched
        a_test = torch.ones(16)
        m_aligned = 0.8 * a_test
        out_ok, d_ok = model.rectify_mlp(a_test, m_aligned, 0.8)
        self.assertFalse(d_ok["triggered"])
        self.assertTrue(torch.allclose(out_ok, m_aligned))

        # Extreme opposing MLP spike should trigger rectification
        m_spike = -25.0 * a_test
        out_fix, d_fix = model.rectify_mlp(a_test, m_spike, 0.8, tau=0.05, beta=0.8)
        self.assertTrue(d_fix["triggered"])
        self.assertLess(float(out_fix.norm()), float(m_spike.norm()))

    def test_m2_flow_gated_rope_train_and_gate(self):
        torch.manual_seed(1)
        normal = []
        for _ in range(32):
            antag = dict(cos_mean=0.4, cos_min=0.1, neg_frac=0.0, ratio_mean=1.2)
            normal.append(joint_risk_feature(0.2, 0.02, antag, torch.randn(8), torch.randn(8)))
        state, info = FlowGatedSuffixRoPE.fit(normal, seed=12, epochs=6, dim=8)
        self.assertEqual(info["status"], "trained")
        gate = FlowGatedSuffixRoPE(state)

        # Out-of-distribution strongly antagonistic feature with sufficient Jq should trigger
        bad_antag = dict(cos_mean=-0.9, cos_min=-0.99, neg_frac=1.0, ratio_mean=15.0)
        bad_feat = joint_risk_feature(0.25, 0.9, bad_antag, torch.ones(8) * 10.0, torch.ones(8) * -10.0)
        trig, score = gate.should_trigger(bad_feat, jq=0.25, jq_min=0.02)
        self.assertTrue(trig)
        self.assertGreater(score, state["thresh"])

        # Low Jq should abstain even if anomaly score is high
        trig_low_jq, _ = gate.should_trigger(bad_feat, jq=0.001, jq_min=0.02)
        self.assertFalse(trig_low_jq)

    def test_m3b_bridge_flow_train_and_predict(self):
        torch.manual_seed(2)
        rows = []
        for gid in range(20):
            base_h = torch.randn(16)
            target = base_h + torch.tensor([2.0] + [0.0] * 15)
            cond = torch.randn(16)
            for shift in (-0.5, 0.0, 0.5):
                h_null = base_h + shift * torch.tensor([0.0, 1.0] + [0.0] * 14)
                rows.append(dict(h_null=h_null, h_target=target, cond=cond, group_id=gid))
        state, info = CounterfactualBridgeFlow.fit(rows, seed=13, epochs=6, dim=8)
        self.assertEqual(info["status"], "trained")
        model = CounterfactualBridgeFlow(state)
        delta = model.predict_correction(torch.randn(16), torch.randn(16), torch.randn(16))
        self.assertEqual(tuple(delta.shape), (16,))
        self.assertLessEqual(float(delta.norm()), state["cap"] + 1e-4)

    def test_summarize_methods_and_cross_order(self):
        good = dict(choice="correct", flag=True, mark=True)
        bad = dict(choice="rival", flag=True, mark=True)
        rows = []
        for fam in range(2):
            for o in (1, -1):
                for view in VIEWS:
                    meta = dict(family=fam, v=1, o=o, view=view, source="A" if o == 1 else "B")
                    base = [bad, good] if view == "back" else [good, good]
                    m7 = [good, good]
                    rows.append(dict(meta=meta, arms=dict(base=base, M7_neutral_debias=m7)))
        summary, table = summarize_methods(rows, ["base", "M7_neutral_debias"], num_families=2)
        self.assertEqual(summary["cross_order_back"]["base"]["all4_correct"], 0)
        self.assertEqual(summary["cross_order_back"]["M7_neutral_debias"]["all4_correct"], 2)
        self.assertEqual(summary["matched"]["arms"]["M7_neutral_debias"]["clean_harm"], 0)
        self.assertEqual(summary["matched"]["arms"]["M7_neutral_debias"]["flag_harm"], 0)
        self.assertGreater(summary["matched"]["arms"]["M7_neutral_debias"]["rescued"], 0)
        self.assertEqual(len(table), len(rows) * 2)
        arms = ["base", "M7_neutral_debias"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize_methods(rows + rows[:1], arms, 2)
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            summarize_methods(rows[:-1], arms, 2)
        rows[1]["arms"]["base"] = [good, good]
        rows[6]["arms"]["base"] = [good, good]
        ordered, _ = summarize_methods(rows, arms, 2)
        shuffled, _ = summarize_methods(sorted(rows, key=lambda r: r["meta"]["o"]), arms, 2)
        self.assertEqual(ordered, shuffled)


if __name__ == "__main__":
    unittest.main()
