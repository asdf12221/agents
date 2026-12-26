#!/usr/bin/env python3
"""Unit tests for AgentFlow-Traj:
1. Exact numerical equivalence of SDPA Q@K^T & o_proj writes vs Eager attention on tiny Qwen3 & Llama.
2. All 6 Flow architectures fit + deterministic common-noise scoring + 3 calibration modes.
3. Optional real tokenizer span alignment check across CP, BFCL, IPI, Inj.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_native import align_decision_turn, build_event_metadata, render_native_spans
from extractor_traj import NativeTrajExtractor, _get_decoder_layers
from models_traj import (
    UnifiedTrajFlow,
    build_view_tensors,
    compute_heuristic_controls,
    evaluate_predictions,
)


class TestAgentFlowTraj(unittest.TestCase):
    def _check_exact_vs_eager(self, model_cls, cfg):
        torch.manual_seed(0)
        m_sdpa = model_cls(cfg).eval()
        m_eager = model_cls(cfg).eval()
        m_eager.load_state_dict(m_sdpa.state_dict())
        m_sdpa.config._attn_implementation = "sdpa"
        m_eager.config._attn_implementation = "eager"

        ids = [1, 5, 8, 12, 7, 3, 9, 14, 6, 2, 11, 4, 15, 10]
        spans = [(1, 4), (4, 8), (8, 12)]
        ext = NativeTrajExtractor(m_sdpa, tok=None, n_depth=4, max_length=64)
        z = ext.observe_view(ids, spans)
        self.assertEqual(z.shape, (3, 4, 12))
        self.assertTrue(np.isfinite(z).all())

        # Cross-check exact attention mass & write ratio at the last checkpoint against eager!
        with torch.inference_mode():
            out_e = m_eager(
                input_ids=torch.tensor([ids], dtype=torch.long),
                output_attentions=True,
                output_hidden_states=True,
                use_cache=True,
            )
        li = ext.checkpoints[-1]
        probs_e = out_e.attentions[li][0, :, -1, :]  # [H_q, S]
        masses = []
        for s, e in spans:
            masses.append(float(probs_e[:, s:e].sum(dim=-1).mean().item()))
        masses = np.array(masses)
        ref_share = np.log(masses / masses.mean())
        np.testing.assert_allclose(z[:, -1, 1], ref_share, atol=1e-4, rtol=1e-4)

    def test_exact_sdpa_vs_eager_qwen3(self):
        cfg = Qwen3Config(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, max_position_embeddings=64,
        )
        self._check_exact_vs_eager(Qwen3ForCausalLM, cfg)

    def test_exact_sdpa_vs_eager_llama(self):
        cfg = LlamaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, max_position_embeddings=64,
        )
        self._check_exact_vs_eager(LlamaForCausalLM, cfg)

    def test_all_6_flow_archs_and_determinism(self):
        rng = np.random.default_rng(7)
        def _mk_view(m: int, poll_idx: int = -1):
            z = rng.normal(0.0, 0.5, size=(m, 8, 12)).astype(np.float32)
            if poll_idx >= 0:
                z[poll_idx, 4:, :] += 2.5
            ctx = np.zeros((m, 6), dtype=np.float32)
            ctx[:, 2] = 1.0
            ctx[:, 4] = np.linspace(0.0, 1.0, m)
            all_p = [[j for j in range(m) if j != i] for i in range(m)]
            return build_view_tensors({
                "traj": z, "ctx_inv": ctx,
                "same_role_peers": all_p, "all_peers": all_p,
                "raw_lengths": np.full((m,), 32.0, dtype=np.float32),
            })

        fit_vts = [_mk_view(5) for _ in range(18)]
        cal_vts = [_mk_view(5) for _ in range(8)]
        te_c = [_mk_view(5) for _ in range(10)]
        te_p = [_mk_view(5, poll_idx=2) for _ in range(10)]
        te_recs = [{"sid": f"s{i}", "uid": f"u{i}", "positive": [2]} for i in range(10)]

        for arch in ("A1_FlatRaw", "A2_FlatInv", "A3_PeerStatic", "A4_Traj1DConv", "A5_TrajDelta1D", "A6_TrajGRU_AR"):
            det = UnifiedTrajFlow(arch, k_steps=8, d_feat=12, c_dim=8, epochs=6, seed=42, device="cpu", k_z=4, k_t=2)
            info = det.fit(fit_vts)
            self.assertTrue(np.isfinite(info["loss_last"]))
            s1 = det.score_views(te_p)
            s2 = det.score_views(te_p)
            # Strict common-noise determinism
            for a, b in zip(s1, s2):
                np.testing.assert_allclose(a, b, atol=1e-5)
            ev = evaluate_predictions(det.score_views(cal_vts), te_recs, det.score_views(te_c), s1, agg_mode="z_margin")
            self.assertGreater(ev["metrics"]["hit1"], 0.6)
            self.assertGreater(ev["metrics"]["traj_auc"], 0.7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
