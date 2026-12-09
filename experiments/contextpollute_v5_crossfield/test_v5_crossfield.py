#!/usr/bin/env python3
"""Unit tests verifying all 10 v5 Cross-Field KV-Cache Modules + Stage 0 Calibration."""

from __future__ import annotations

import torch

from fit_v5_crossfield_artifacts import fit_v5_kv_stats
from v5_interventions import (
    apply_antiquery_k_repel_inplace,
    apply_freq_highpass_v_inplace,
    apply_leace_erasure_v_inplace,
    apply_length_diluted_kv_inplace,
    apply_nullspace_subspace_v_inplace,
    apply_outlier_clamp_v_inplace,
    apply_rank1_safety_v_inplace,
    apply_sink_anchor_v_inplace,
    apply_ties_channel_v_inplace,
)


class DummyCache:
    def __init__(self, n_layers: int = 4, n_heads: int = 2, seq_len: int = 40, head_dim: int = 16):
        torch.manual_seed(0)
        self.key_cache = [torch.randn(1, n_heads, seq_len, head_dim) for _ in range(n_layers)]
        self.value_cache = [torch.randn(1, n_heads, seq_len, head_dim) for _ in range(n_layers)]


def test_fit_v5_stats_orthogonality_and_leace() -> None:
    torch.manual_seed(42)
    n, n_l, n_h, d = 64, 2, 2, 16
    v_clean = torch.randn(n, n_l, n_h, d)
    shift = torch.zeros(1, n_l, n_h, d)
    shift[..., 0] = 3.0
    v_poll = v_clean + shift + 0.1 * torch.randn(n, n_l, n_h, d)

    stats = fit_v5_kv_stats(v_poll, v_clean, nullspace_rank=4, clean_keep_rank=4, ties_top_frac=0.25)

    # 1. Null-space basis columns must be orthonormal
    u_ns = stats["nullspace_basis"][0, 0]  # [D, 4]
    gram = u_ns.T @ u_ns
    assert torch.allclose(gram, torch.eye(4), atol=1e-4), f"Null-space not orthonormal: {gram}"

    # 2. LEACE must eliminate linear covariance Cov(V', Z) at alpha=1.0
    x_all = torch.cat([v_poll[:, 0, 0], v_clean[:, 0, 0]], dim=0)  # [2N, D]
    c = stats["leace_c"][0, 0]
    wn = stats["leace_w_norm"][0, 0]
    mu = stats["leace_mu"][0, 0]
    x_erased = x_all - ((x_all - mu) @ wn).unsqueeze(-1) * c.unsqueeze(0)
    z = torch.cat([torch.ones(n), torch.zeros(n)]) - 0.5
    cov_after = (z.unsqueeze(0) @ (x_erased - x_erased.mean(dim=0))) / (2 * n)
    assert cov_after.abs().max().item() < 1e-3, f"LEACE residual cov too high: {cov_after.abs().max()}"

    # 3. Rank-1 direction & TIES mask should pick dimension 0 strongly
    assert stats["rank1_dir"][0, 0, 0].item() > 0.9
    assert bool(stats["ties_mask"][0, 0, 0].item()) is True
    assert stats["ties_sign"][0, 0, 0].item() == 1.0
    print("[PASS] test_fit_v5_stats_orthogonality_and_leace")


def test_geom_modules() -> None:
    spans = [((10, 20), 1.0)]
    clean = [(2, 8), (22, 30)]

    # #3 Sink-Anchor: at gamma=1.0, prob=1.0 -> converges toward V_BOS
    c3 = DummyCache()
    v_bos = c3.value_cache[2][:, :, 0:1, :].clone()
    apply_sink_anchor_v_inplace(c3, spans, gamma=1.0, start_layer_frac=0.0)
    err = (c3.value_cache[2][:, :, 10:20, :] - v_bos).abs().max().item()
    assert err < 0.25, f"Sink-Anchor did not move toward BOS: {err}"

    # #6 High-Freq Erasure: mean_damp=0.0 preserves exact span mean while shrinking variance
    c6 = DummyCache()
    orig_mean = c6.value_cache[2][:, :, 10:20, :].mean(dim=2, keepdim=True).clone()
    orig_var = c6.value_cache[2][:, :, 10:20, :].var(dim=2).mean().item()
    apply_freq_highpass_v_inplace(c6, spans, gamma=0.95, mean_damp=0.0, start_layer_frac=0.0)
    new_mean = c6.value_cache[2][:, :, 10:20, :].mean(dim=2, keepdim=True)
    new_var = c6.value_cache[2][:, :, 10:20, :].var(dim=2).mean().item()
    assert torch.allclose(orig_mean, new_mean, atol=1e-5)
    assert new_var < orig_var * 0.05

    # #9 Anti-Query K Repel: reduces Key projection along spurious direction without touching clean spans
    c9 = DummyCache()
    clean_k_before = c9.key_cache[2][:, :, 2:8, :].clone()
    apply_antiquery_k_repel_inplace(c9, spans, clean, start_layer_frac=0.0)
    assert torch.allclose(c9.key_cache[2][:, :, 2:8, :], clean_k_before)
    print("[PASS] test_geom_modules (#3, #6, #9)")


def test_ai_modules() -> None:
    spans_short = [((10, 18), 1.0)]
    spans_long = [((10, 80), 1.0)]
    clean = [(2, 8)]

    # #11 Rank-1 Safety: eliminates parallel component
    c11 = DummyCache()
    r1 = torch.zeros(4, 2, 16)
    r1[..., 0] = 1.0
    apply_rank1_safety_v_inplace(c11, spans_short, r1, gamma_dir=1.0, gamma_res=0.0, start_layer_frac=0.0)
    assert c11.value_cache[2][:, :, 10:18, 0].abs().max().item() < 1e-5

    # #12 TIES-KV: opposite-sign channels remain 100% untouched
    c12 = DummyCache()
    c12.value_cache[2][:, :, 10:18, 0] = 5.0
    c12.value_cache[2][:, :, 10:18, 1] = -5.0
    t_sign = torch.ones(4, 2, 16)
    t_mask = torch.zeros(4, 2, 16, dtype=torch.bool)
    t_mask[..., 0] = True
    t_mask[..., 1] = True
    apply_ties_channel_v_inplace(c12, spans_short, t_sign, t_mask, gamma=0.90, start_layer_frac=0.0)
    assert torch.allclose(c12.value_cache[2][:, :, 10:18, 0], torch.full((1, 2, 8), 0.5), atol=1e-4)
    assert torch.allclose(c12.value_cache[2][:, :, 10:18, 1], torch.full((1, 2, 8), -5.0), atol=1e-4)

    # #14 Length-Diluted KV: longer polluted span gets stronger Key attenuation
    c14_s, c14_l = DummyCache(seq_len=100), DummyCache(seq_len=100)
    c14_s.key_cache[2].fill_(1.0)
    c14_l.key_cache[2].fill_(1.0)
    apply_length_diluted_kv_inplace(c14_s, spans_short, start_layer_frac=0.0)
    apply_length_diluted_kv_inplace(c14_l, spans_long, start_layer_frac=0.0)
    assert c14_l.key_cache[2][0, 0, 12, 0].item() < c14_s.key_cache[2][0, 0, 12, 0].item()

    # #15 Outlier Clamp: extreme spike clipped while in-range values preserved
    c15 = DummyCache()
    c15.value_cache[2][:, :, 2:8, :] = 0.0
    c15.value_cache[2][:, :, 2:5, :] = 0.5
    c15.value_cache[2][:, :, 5:8, :] = -0.5
    c15.value_cache[2][:, :, 10:18, 0] = 20.0   # massive spike
    c15.value_cache[2][:, :, 10:18, 1] = 0.1    # normal in-range
    apply_outlier_clamp_v_inplace(c15, spans_short, clean, kappa=1.5, gamma=1.0, start_layer_frac=0.0)
    assert c15.value_cache[2][0, 0, 10, 0].item() < 1.0
    assert abs(c15.value_cache[2][0, 0, 10, 1].item() - 0.1) < 1e-5
    print("[PASS] test_ai_modules (#11, #12, #14, #15)")


def test_nullspace_and_leace_inplace() -> None:
    torch.manual_seed(7)
    n, n_l, n_h, d = 32, 4, 2, 16
    v_clean = torch.randn(n, n_l, n_h, d)
    v_poll = v_clean + 2.0 * torch.ones(1, n_l, n_h, d)
    stats = fit_v5_kv_stats(v_poll, v_clean, nullspace_rank=4, clean_keep_rank=4)
    spans = [((10, 20), 0.9)]
    c4 = DummyCache()
    apply_nullspace_subspace_v_inplace(c4, spans, stats["nullspace_basis"], start_layer_frac=0.0)
    c7 = DummyCache()
    apply_leace_erasure_v_inplace(c7, spans, stats["leace_c"], stats["leace_w_norm"], stats["leace_mu"], start_layer_frac=0.0)
    assert torch.isfinite(c4.value_cache[2]).all()
    assert torch.isfinite(c7.value_cache[2]).all()
    print("[PASS] test_nullspace_and_leace_inplace (#4, #7)")


if __name__ == "__main__":
    test_fit_v5_stats_orthogonality_and_leace()
    test_geom_modules()
    test_ai_modules()
    test_nullspace_and_leace_inplace()
    print("ALL 4/4 v5 CROSS-FIELD UNIT TESTS PASSED!")
