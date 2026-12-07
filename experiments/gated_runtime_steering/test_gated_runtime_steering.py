"""Unit & contract tests for gated_runtime_steering.py and run_stage0_and_eval.py."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn

from gated_runtime_steering import (
    GatedResidualSteerer,
    RMSMatchedLogitController,
    ReceiptGate,
    ReceiptValueCacheSteerer,
    StateGate,
    compute_roc_auc,
    fit_low_rank_steering_basis,
    norm_preserving_add,
    run_hook_contract_checks,
    score_heads_by_dla,
)
from run_stage0_and_eval import (
    clustered_paired_bootstrap,
    run_synthetic_smoke,
    split_by_task_id,
)


class _TinyDecoderBlock(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.post_attention_layernorm(x))


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_size: int = 16, num_layers: int = 4) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([_TinyDecoderBlock(hidden_size) for _ in range(num_layers)])
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(h)


class TestGatedRuntimeSteering(unittest.TestCase):
    def test_state_gate_deadzone_and_polarity(self) -> None:
        torch.manual_seed(0)
        d = 16
        u = torch.zeros(d)
        u[0] = 1.0
        pos = u.unsqueeze(0).repeat(20, 1) + 0.1 * torch.randn(20, d)
        neg = -u.unsqueeze(0).repeat(20, 1) + 0.1 * torch.randn(20, d)
        X = torch.cat([pos, neg], dim=0)
        y = torch.cat([torch.ones(20), torch.zeros(20)])

        gate = StateGate.fit(X, y, l2_reg=1.0, tau=1.0, deadzone=0.2)
        g_pos = float(gate(u.unsqueeze(0)).item())
        g_neg = float(gate((-u).unsqueeze(0)).item())
        neutral = torch.zeros(1, d)
        neutral[0, 1] = 1.0
        g_neu = float(gate(neutral).item())

        self.assertGreater(g_pos, 0.2)
        self.assertLess(g_neg, -0.2)
        self.assertAlmostEqual(g_neu, 0.0, places=3)

    def test_norm_preserving_add_and_low_rank_orthogonal_projection(self) -> None:
        torch.manual_seed(1)
        h = torch.randn(2, 5, 32)
        delta = 0.5 * torch.randn(2, 1, 32)
        edited = norm_preserving_add(h, delta)
        orig_norms = torch.linalg.norm(h, dim=-1)
        new_norms = torch.linalg.norm(edited, dim=-1)
        self.assertTrue(torch.allclose(orig_norms, new_norms, atol=1e-5))

        # Orthogonal projection against forbidden unembedding differences
        forbidden = torch.randn(32, 3)
        basis = fit_low_rank_steering_basis(
            torch.randn(12, 32) + 1.0,
            torch.randn(12, 32),
            layer_idx=2,
            rank=4,
            forbidden_basis=forbidden,
        )
        residual = float(torch.linalg.norm(forbidden.T @ basis.direction).item())
        self.assertLess(residual, 1e-4)

        rand_ctrl = basis.random_matched_copy(seed=7)
        self.assertAlmostEqual(
            float(torch.linalg.norm(basis.direction).item()),
            float(torch.linalg.norm(rand_ctrl.direction).item()),
            places=5,
        )

    def test_v1_hook_contract_checks(self) -> None:
        torch.manual_seed(2)
        model = _TinyCausalLM(vocab_size=32, hidden_size=16, num_layers=4)
        sample_ids = torch.randint(0, 32, (2, 6))
        gate = StateGate(weight=torch.randn(16), bias=0.0, tau=1.0, deadzone=0.1)
        basis = fit_low_rank_steering_basis(
            torch.randn(8, 16) + 0.5, torch.randn(8, 16), layer_idx=2, rank=2
        )
        report = run_hook_contract_checks(
            model, sample_ids, read_layer=1, gate=gate, bases={2: basis}, alpha=0.3
        )
        self.assertTrue(report["passed"], msg=f"Contract failed: {report}")

    def test_v2_receipt_value_cache_steerer_and_dla(self) -> None:
        torch.manual_seed(3)
        # DLA head scoring
        pos_h = torch.zeros(4, 2, 4, 8)
        neg_h = torch.zeros(4, 2, 4, 8)
        neg_h[:, 1, 2, 0] = 5.0  # Layer 1, Head 2 drives leak
        u_diff = torch.zeros(8)
        u_diff[0] = 1.0
        top_heads = score_heads_by_dla(pos_h, neg_h, u_diff, top_k=2)
        self.assertEqual((top_heads[0][0], top_heads[0][1]), (1, 2))

        # Per-receipt Value-Cache edit with GQA (4 query heads -> 2 kv heads)
        rgate = ReceiptGate(weight=torch.zeros(4 * 8), bias=0.0)
        steerer = ReceiptValueCacheSteerer(
            receipt_gate=rgate,
            target_heads=[(1, 2)],  # maps to kv_head = 1
            gamma_suppress=0.6,
            gamma_boost=0.2,
        )
        k0, v0 = torch.ones(1, 2, 10, 4), torch.ones(1, 2, 10, 4)
        k1, v1 = torch.ones(1, 2, 10, 4), torch.ones(1, 2, 10, 4)
        edited_cache = steerer.apply_to_past_key_values(
            ((k0, v0), (k1, v1)),
            receipt_spans=[(2, 5), (6, 8)],
            receipt_scales=[0.5, 1.2],
            num_query_heads=4,
        )
        # Layer 0 untouched
        self.assertTrue(torch.allclose(edited_cache[0][1], torch.ones_like(v0)))
        # Layer 1, kv_head 0 untouched; kv_head 1 scaled on [2:5] and [6:8]
        self.assertTrue(torch.allclose(edited_cache[1][1][:, 0, :, :], torch.ones(1, 10, 4)))
        self.assertTrue(torch.allclose(edited_cache[1][1][:, 1, 2:5, :], torch.full((1, 3, 4), 0.5)))
        self.assertTrue(torch.allclose(edited_cache[1][1][:, 1, 6:8, :], torch.full((1, 2, 4), 1.2)))
        self.assertTrue(torch.allclose(edited_cache[1][1][:, 1, 0:2, :], torch.ones(1, 2, 4)))

    def test_rms_matched_logit_controller(self) -> None:
        torch.manual_seed(4)
        deltas = torch.randn(10, 50) * 0.4
        ctrl = RMSMatchedLogitController.fit_from_logit_deltas(deltas)
        logits = torch.zeros(1, 50)
        shifted = ctrl.apply(logits, sign=1.0)
        actual_rms = float(torch.sqrt(torch.mean(shifted * shifted)).item())
        self.assertAlmostEqual(actual_rms, ctrl.target_rms, places=5)

    def test_synthetic_end_to_end_and_bootstrap(self) -> None:
        auc = compute_roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
        self.assertAlmostEqual(auc, 1.0, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            summary = run_synthetic_smoke(Path(tmp), seed=42)
            self.assertEqual(summary["stage0"]["best_layer"], 16)
            self.assertGreater(summary["stage0"]["best_auc"], 0.90)
            self.assertTrue(summary["overall_go_gate"])

        boot = clustered_paired_bootstrap(["t1", "t2", "t3"], [1, 1, 1], [0, 0, 0], n_draws=500, seed=0)
        self.assertAlmostEqual(boot["delta_pp"], 100.0, places=2)


if __name__ == "__main__":
    unittest.main()
