"""Unit tests for feedback_dynamics (Study 1, Study 2, Study 3) using a 5-layer mock Qwen3 model."""

from __future__ import annotations

import math
import unittest
import sys
import types
try:
    import transformers  # noqa: F401
except ModuleNotFoundError:
    _tf = types.ModuleType("transformers")
    _tf.AutoTokenizer = object
    _tf.AutoConfig = object
    _tf.AutoModelForCausalLM = object
    sys.modules["transformers"] = _tf


import numpy as np
import torch
from torch import nn

from feedback_dynamics.flow_transfer import (
    FeedbackFlowModel,
    run_transfer_a_cross_layout,
    run_transfer_b_causal_sensitivity,
)
from feedback_dynamics.hypotheses import (
    _capture_head_writes,
    rank_suppression_heads,
    run_hypothesis_suite_on_obs,
)
from feedback_dynamics.report import summarize_study1_trajectory, summarize_study2_hypotheses
from feedback_dynamics.trajectory import (
    decompose_pair_trajectory,
    fit_layer_feedback_gains,
    trace_sublayers,
)


class MockNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = (x.float().square().mean(dim=-1, keepdim=True) + self.eps).rsqrt()
        return (x.float() * scale * self.weight.float()).to(x.dtype)


class MockSelfAttn(nn.Module):
    """Anti-leader attention: projects residual onto logit axis and writes -alpha * D."""

    def __init__(self, d: int, n_heads: int, anti_axis: torch.Tensor, alpha: float = 0.25):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.o_proj = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.o_proj.weight.copy_(torch.eye(d))
        self.register_buffer("anti_axis", anti_axis / anti_axis.norm())
        self.alpha = alpha

    def forward(self, x: torch.Tensor, seq_len: int = 8):
        # Compute projection along anti_axis and assign all anti-leader write to head 0
        proj = (x.float() @ self.anti_axis).unsqueeze(-1)
        z = torch.zeros_like(x)
        # Put -alpha * proj * anti_axis into pre-o_proj space
        z = (-self.alpha * proj * self.anti_axis).to(x.dtype)
        out = self.o_proj(z)
        # Dummy attention weights [1, n_heads, 1, seq_len]
        attn_w = torch.full((1, self.n_heads, 1, seq_len), 1.0 / seq_len, dtype=x.dtype)
        return out, attn_w


class MockMLP(nn.Module):
    """Amplifying MLP: writes +beta * D along the logit axis."""

    def __init__(self, d: int, amp_axis: torch.Tensor, beta: float = 0.60):
        super().__init__()
        self.register_buffer("amp_axis", amp_axis / amp_axis.norm())
        self.beta = beta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = (x.float() @ self.amp_axis).unsqueeze(-1)
        return (self.beta * proj * self.amp_axis).to(x.dtype)


class MockBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, axis: torch.Tensor, alpha: float, beta: float):
        super().__init__()
        self.self_attn = MockSelfAttn(d, n_heads, axis, alpha=alpha)
        self.mlp = MockMLP(d, axis, beta=beta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a_out, _ = self.self_attn(x)
        h_a = x + a_out
        m_out = self.mlp(h_a)
        return h_a + m_out


class MockConfig:
    def __init__(self, d: int, n_layers: int, n_heads: int):
        self.hidden_size = d
        self.num_hidden_layers = n_layers
        self.num_attention_heads = n_heads
        self.num_key_value_heads = n_heads
        self.rms_norm_eps = 1e-6


class MockInnerModel(nn.Module):
    def __init__(self, d: int, n_layers: int, n_heads: int, axis: torch.Tensor):
        super().__init__()
        self.norm = MockNorm(d)
        self.layers = nn.ModuleList(
            [MockBlock(d, n_heads, axis, alpha=0.25, beta=0.60) for _ in range(n_layers)]
        )


class MockHFModel(nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int, n_heads: int):
        super().__init__()
        self.config = MockConfig(d, n_layers, n_heads)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            self.lm_head.weight[1, 0] = 1.0   # early token
            self.lm_head.weight[2, 0] = -1.0  # late token -> late - early = [-2, 0, ...]
        axis = torch.zeros(d)
        axis[0] = 1.0
        self.model = MockInnerModel(d, n_layers, n_heads, axis)

    def get_output_embeddings(self):
        return self.lm_head


class MockStepOut:
    def __init__(self, logits: torch.Tensor):
        self.logits = logits


class MockCache:
    def __init__(self, n_layers: int, n_heads: int, seq_len: int, head_dim: int):
        self.key_cache = [torch.zeros(1, n_heads, seq_len, head_dim) for _ in range(n_layers)]
        self.value_cache = [torch.randn(1, n_heads, seq_len, head_dim) * 0.1 for _ in range(n_layers)]

    def __getitem__(self, idx):
        return (self.key_cache[idx], self.value_cache[idx])


class MockTok:
    def decode(self, ids, **kwargs):
        return ",".join(str(int(i)) for i in ids)


class MockCtx:
    def __init__(self, model: MockHFModel, seq_len: int = 8):
        self.model = model
        self.tok = MockTok()
        self.blocks = list(model.model.layers)
        self.cache = MockCache(
            len(self.blocks),
            model.config.num_attention_heads,
            seq_len,
            model.config.hidden_size // model.config.num_attention_heads,
        )


class MockObs:
    def __init__(self, ctx: MockCtx, x0: torch.Tensor, pair: tuple, p: int = 2, semantic: str = "sem0"):
        self.ctx = ctx
        self.x0 = x0
        self.pair = pair
        self.p = p
        self.pre = [0]
        self.task = {}
        self.events = [([1, 2], [4, 5]), ([6], [7])]
        self.attn = {}
        self.mlp = {}
        # Run untreated once under no_grad to cache obs.attn, obs.mlp, obs.r
        from retention.observe import score as _score
        with torch.no_grad():
            x = self.x0.clone()
            for j, blk in enumerate(ctx.blocks):
                a_out, _ = blk.self_attn(x)
                self.attn[j] = a_out.clone()
                h_a = x + a_out
                m_out = blk.mlp(h_a)
                self.mlp[j] = m_out.clone()
                x = h_a + m_out
            logits = ctx.model.lm_head(ctx.model.model.norm(x))[0, -1]
            self.r = _score(ctx, logits, pair)
            self.r["ok"] = True
            self.r["semantic"] = semantic

    def position(self):
        return None

    def step(self, output_attentions: bool = False):
        with torch.no_grad():
            x = self.x0.clone()
            for blk in self.ctx.blocks:
                x = blk(x)
            logits = self.ctx.model.lm_head(self.ctx.model.model.norm(x))
        return MockStepOut(logits)


class TestFeedbackDynamics(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.d = 16
        self.n_layers = 5
        self.n_heads = 4
        self.model = MockHFModel(vocab=10, d=self.d, n_layers=self.n_layers, n_heads=self.n_heads)
        self.ctx = MockCtx(self.model)

        # Initial residual leaning strongly toward LATE token (index 2 -> axis[0] < 0 -> D_late > 0)
        x_early_q = torch.zeros(1, 1, self.d)
        x_early_q[0, 0, 0] = -2.0  # D_late = (emb[2]-emb[1]) @ x = (-2)*(-2) = +4 > 0
        x_early_q[0, 0, 1] = 1.0

        x_late_q = torch.zeros(1, 1, self.d)
        x_late_q[0, 0, 0] = -3.0   # D_late = +6 > 0
        x_late_q[0, 0, 1] = 1.0

        self.obs0 = MockObs(self.ctx, x_early_q, pair=(1, 2), p=2, semantic="s0")
        self.obs1 = MockObs(self.ctx, x_late_q, pair=(2, 1), p=2, semantic="s1")

    def test_study1_trajectory_and_gain_recovery(self):
        t0 = trace_sublayers(self.obs0, side=0)
        t1 = trace_sublayers(self.obs1, side=1)
        self.assertLess(t0["accounting_error"], 1e-4)
        self.assertLess(t1["accounting_error"], 1e-4)
        self.assertEqual(len(t0["D_pre"]), self.n_layers)
        self.assertEqual(len(t0["obs_features"][0]), 10)

        # Verify exact sawtooth: Attn reduces D by 25%, MLP increases D by 60% -> G = 0.75 * 1.60 = 1.20
        for j in range(self.n_layers):
            self.assertAlmostEqual(t0["dD_a"][j] / t0["D_pre"][j], -0.25, places=4)
            self.assertAlmostEqual(t0["dD_m"][j] / t0["D_post_a"][j], +0.60, places=4)
            self.assertAlmostEqual(t0["D_post_m"][j] / t0["D_pre"][j], 1.20, places=4)

        dec = decompose_pair_trajectory(t0, t1)
        self.assertGreater(dec["B_D_pre"][0], 0.0)
        self.assertGreater(dec["S_D_pre"][0], 0.0)

        # Build a tiny batch of synthetic records with varying D to test OLS slope recovery
        recs = []
        for k, scale in enumerate((0.5, 1.0, 1.5, 2.0, -1.0, -2.0)):
            x_a = torch.zeros(1, 1, self.d)
            x_a[0, 0, 0] = -scale
            x_a[0, 0, 1] = 1.0
            x_b = torch.zeros(1, 1, self.d)
            x_b[0, 0, 0] = -scale * 1.2
            x_b[0, 0, 1] = 1.0
            o0 = MockObs(self.ctx, x_a, pair=(1, 2), p=2, semantic=f"a{k}")
            o1 = MockObs(self.ctx, x_b, pair=(2, 1), p=2, semantic=f"b{k}")
            tr0, tr1 = trace_sublayers(o0, 0), trace_sublayers(o1, 1)
            recs.append(
                {
                    "layout": "back",
                    "eligible": True,
                    "outcome": "both_late",
                    "far_layers": [3, 4],
                    "traces": [tr0, tr1],
                    "decomp": decompose_pair_trajectory(tr0, tr1),
                }
            )
        fit = fit_layer_feedback_gains(recs, [3, 4])
        self.assertAlmostEqual(fit["per_layer"]["3"]["D"]["alpha"], 0.25, places=3)
        self.assertAlmostEqual(fit["per_layer"]["3"]["D"]["beta"], 0.60, places=3)
        self.assertAlmostEqual(fit["per_layer"]["3"]["D"]["G"], 1.20, places=3)
        self.assertAlmostEqual(fit["cum_G_D"], 1.44, places=3)

        summ = summarize_study1_trajectory(recs)
        self.assertEqual(summ["n_eligible_pairs"], 6)

    def test_study2_hypotheses_and_head_decomposition(self):
        ha = _capture_head_writes(self.obs0, side=0, far_layers=[3, 4])
        self.assertLess(ha["max_recon_err"], 1e-4)

        res0 = run_hypothesis_suite_on_obs(self.obs0, side=0)
        res1 = run_hypothesis_suite_on_obs(self.obs1, side=1)
        d0 = res0["diagnostics"]
        # Mock model is pure H1 (copy suppression along logit axis):
        # 1) base opposes D_orig, 2) cross-boundary flips sign, 3) zero_D pull ~ 0, 4) orth damp ~ 0
        self.assertTrue(d0["base_attn_opposes_orig"])
        self.assertTrue(d0["cross_attn_flips_sign"])
        self.assertAlmostEqual(d0["zero_D_pull_toward_orig"], 0.0, places=3)
        self.assertAlmostEqual(d0["damp_frac_orth"], 0.0, places=3)
        self.assertGreater(d0["damp_frac_axis"], 0.1)

        rec = {"layout": "back", "eligible": True, "outcome": "both_late", "hypotheses": [res0, res1]}
        ranking = rank_suppression_heads([rec], top_k=2)
        self.assertEqual(ranking["top_heads"][0]["head"], 0)
        self.assertGreater(ranking["top_heads"][0]["anti_leader_score"], 0.0)

        summ2 = summarize_study2_hypotheses([rec], ranking, {"n_pairs": 0})
        stats = summ2["by_layout"]["back"]
        self.assertEqual(stats["counts"]["push_cross_achieved"], 2)
        self.assertAlmostEqual(stats["fixed_dose_response"]["D_mid"], 1., places=4)
        self.assertLess(stats["contrasts"]["push_half_first_A_along_original"]["mean"],0)
        self.assertAlmostEqual(res0["arms"]["toward_gold"]["D_mid"]+
                               res0["arms"]["toward_foil"]["D_mid"],2*res0["D_orig"],places=4)
        neg = MockObs(self.ctx,-self.obs0.x0,pair=(1,2),p=2)
        rev = run_hypothesis_suite_on_obs(neg,0)
        self.assertLess(rev["D_orig"],0)
        self.assertAlmostEqual(rev["diagnostics"]["damp_frac_axis"],d0["damp_frac_axis"],places=4)
        import unittest.mock as mock
        fake = mock.Mock()
        fake.score_vel_mid.side_effect = lambda x,p: x[:,0]
        scored = run_transfer_b_causal_sensitivity([rec],fake)
        self.assertEqual(fake.score_vel_mid.call_count,12)
        self.assertEqual(scored["arms"]["base"]["paired_flow_delta"],0.)
        tb = run_transfer_b_causal_sensitivity([rec], flow=None)
        self.assertEqual(tb["status"], "ok")
        self.assertGreater(
            tb["arms"]["push_same"]["mean_imbalance_energy"],
            tb["arms"]["zero_D"]["mean_imbalance_energy"],
        )

    def test_no_calibration_and_tied_scores(self):
        from .flow_transfer import _auprc, _tpr_at_fpr, run_transfer_c_flow_gated_steering
        scores = np.ones(4)
        labels = np.array([1,1,0,0])
        self.assertEqual(_auprc(labels, scores), .5)
        self.assertEqual(_tpr_at_fpr(labels, scores), 0.)
        result = run_transfer_c_flow_gated_steering(self.ctx, [], 2, object(), tau=None)
        self.assertEqual(result["status"], "insufficient_calibration_or_layers")

    def test_study3_flow_matching_transfer_and_cnf_exactness(self):
        rng = np.random.default_rng(123)
        # Healthy wide manifold: centered near 0, low imbalance
        n_far = 3
        d_feat = 10
        traj_recs = []
        for i in range(24):
            tr0 = {"choice": "correct", "side": 0, "obs_features": [rng.normal(0.0, 0.5, d_feat).tolist() for _ in range(5)]}
            tr1 = {"choice": "correct", "side": 1, "obs_features": [rng.normal(0.0, 0.5, d_feat).tolist() for _ in range(5)]}
            traj_recs.append({"layout": "wide", "eligible": True, "outcome": "both_correct", "far_layers": [2, 3, 4], "traces": [tr0, tr1]})

        # Back test: half healthy, half hijacked (shifted manifold)
        for i in range(12):
            tr0 = {"choice": "correct", "side": 0, "obs_features": [rng.normal(0.0, 0.5, d_feat).tolist() for _ in range(5)]}
            tr1 = {"choice": "correct", "side": 1, "obs_features": [rng.normal(0.0, 0.5, d_feat).tolist() for _ in range(5)]}
            traj_recs.append({"layout": "back", "eligible": True, "outcome": "both_correct", "far_layers": [2, 3, 4], "traces": [tr0, tr1]})
        for i in range(12):
            tr0 = {"choice": "foil", "side": 0, "obs_features": [rng.normal(3.0, 0.5, d_feat).tolist() for _ in range(5)]}
            tr1 = {"choice": "correct", "side": 1, "obs_features": [rng.normal(3.0, 0.5, d_feat).tolist() for _ in range(5)]}
            traj_recs.append({"layout": "back", "eligible": True, "outcome": "both_late", "far_layers": [2, 3, 4], "traces": [tr0, tr1]})

        for i, r in enumerate(traj_recs):
            r["meta"] = {"family": i//3}
        res_a, flow = run_transfer_a_cross_layout(traj_recs, seed=77)
        self.assertEqual(res_a["status"], "ok")
        self.assertIsNotNone(flow)
        self.assertFalse(set(res_a["test_ids"]) & set(res_a["train_ids"] + res_a["calibration_ids"]))
        self.assertEqual(res_a["n_test_pairs_scored"],24)
        self.assertEqual(res_a["n_test_hijack"],12)
        self.assertGreater(res_a["pair_hijack_metrics"]["feedback_flow_vel_mid"]["auroc"], 0.95)
        self.assertGreater(res_a["pair_hijack_metrics"]["feedback_flow_cnf_nll"]["auroc"], 0.95)

        # Exact CNF NLL sanity on 2D Gaussian: points at origin must have lower NLL than far outliers
        fm2 = FeedbackFlowModel(z_dim=2, hidden=32, seed=99)
        x2 = rng.normal(0.0, 1.0, (200, 2)).astype(np.float32)
        lp2 = np.zeros(200, dtype=np.float32)
        fm2.fit(x2, lp2, epochs=60)
        nll_in = fm2.score_cnf_nll(np.array([[0.0, 0.0]], dtype=np.float32), np.array([0.0], dtype=np.float32))[0]
        nll_out = fm2.score_cnf_nll(np.array([[5.0, 5.0]], dtype=np.float32), np.array([0.0], dtype=np.float32))[0]
        self.assertLess(nll_in, nll_out)


    def test_direction3_conditional_transition_flow_and_logit_margin_baseline(self):
        from feedback_dynamics.flow_transfer import ConditionalFeedbackFlowModel
        rng = np.random.default_rng(321)
        # Healthy transition law: dD_a ~ -0.25 * D_pre, dD_m ~ +0.15 * D_pa (damped)
        # Hijacked transition law: same D_pre range, but MLP strongly amplifies dD_m ~ +1.4 * D_pa
        def _make_signed(hijacked: bool, n_layers: int = 5):
            rows = []
            d_cur = float(rng.normal(2.0, 0.5))
            for _ in range(n_layers):
                dm_a = -0.25 * d_cur + float(rng.normal(0.0, 0.08))
                d_pa = d_cur + dm_a
                beta = 1.40 if hijacked else 0.15
                dm_m = beta * d_pa + float(rng.normal(0.0, 0.08))
                d_pm = d_pa + dm_m
                a_norm, m_norm = abs(dm_a) + 0.5, abs(dm_m) + 0.5
                cos_am = -0.7 if hijacked else -0.2
                opp = (-dm_a * dm_m) / (abs(dm_a) * abs(dm_m) + 1e-6)
                net_g = (d_pm - d_cur) / (abs(d_cur) + 1.0)
                rows.append([d_cur, dm_a, d_pa, dm_m, d_pm, a_norm, m_norm, cos_am, opp, net_g, m_norm / a_norm])
                d_cur = d_pm
            obs10 = [[abs(r[0]), r[1], r[3], r[8], r[9], r[5], r[6], r[7], r[10], abs(r[2])] for r in rows]
            return obs10, rows

        traj_recs = []
        for i in range(24):
            o0, s0 = _make_signed(False)
            o1, s1 = _make_signed(False)
            traj_recs.append({
                "layout": "wide", "eligible": True, "outcome": "both_correct",
                "far_layers": [2, 3, 4], "meta": {"family": i // 3},
                "traces": [
                    {"choice": "correct", "side": 0, "obs_features": o0, "obs_signed": s0, "top2_margin": 4.5},
                    {"choice": "correct", "side": 1, "obs_features": o1, "obs_signed": s1, "top2_margin": 4.5},
                ],
            })
        for i in range(12):
            o0, s0 = _make_signed(False)
            o1, s1 = _make_signed(False)
            traj_recs.append({
                "layout": "back", "eligible": True, "outcome": "both_correct",
                "far_layers": [2, 3, 4], "meta": {"family": 8 + i // 3},
                "traces": [
                    {"choice": "correct", "side": 0, "obs_features": o0, "obs_signed": s0, "top2_margin": 4.2},
                    {"choice": "correct", "side": 1, "obs_features": o1, "obs_signed": s1, "top2_margin": 4.2},
                ],
            })
        for i in range(12):
            o0, s0 = _make_signed(True)
            o1, s1 = _make_signed(True)
            traj_recs.append({
                "layout": "back", "eligible": True, "outcome": "both_late",
                "far_layers": [2, 3, 4], "meta": {"family": 12 + i // 3},
                "traces": [
                    {"choice": "foil", "side": 0, "obs_features": o0, "obs_signed": s0, "top2_margin": 1.2},
                    {"choice": "correct", "side": 1, "obs_features": o1, "obs_signed": s1, "top2_margin": 1.2},
                ],
            })

        res_a, flow = run_transfer_a_cross_layout(traj_recs, seed=88)
        self.assertEqual(res_a["status"], "ok")
        self.assertIsInstance(flow.cond_flow, ConditionalFeedbackFlowModel)
        self.assertGreater(res_a["pair_hijack_metrics"]["cond_flow_mlp_vel_mid"]["auroc"], 0.95)
        self.assertGreater(res_a["pair_hijack_metrics"]["cond_flow_mlp_cnf_nll"]["auroc"], 0.95)
        self.assertIn("logit_margin_final", res_a["pair_hijack_metrics"])
        self.assertIn("logit_margin_early_far", res_a["early_warning_pair_hijack_metrics"])
        self.assertGreater(res_a["early_warning_pair_hijack_metrics"]["cond_flow_mlp_vel_mid_early"]["auroc"], 0.90)

if __name__ == "__main__":
    unittest.main()
