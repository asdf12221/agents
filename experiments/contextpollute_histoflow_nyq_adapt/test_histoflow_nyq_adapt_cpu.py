#!/usr/bin/env python3
"""Pure CPU unit tests for HistoFlow + Minimal Nyquist-Adaptive RoPE (Modules #2 & #5 ONLY)."""
from __future__ import annotations

import numpy as np
import torch

from run_histoflow_nyq_adapt_eval import (
    apply_nyquist_adaptive_rope_inplace,
    compute_adaptive_delta,
    compute_nyquist_weights,
    select_hard_threshold_spans,
)


def test_adaptive_delta() -> None:
    assert compute_adaptive_delta(500) == -4096.0
    assert compute_adaptive_delta(3000) == -6000.0
    assert compute_adaptive_delta(20000) == -16384.0
    print("[PASS] test_adaptive_delta")


def test_nyquist_monotonic_and_isometry() -> None:
    torch.manual_seed(0)
    n_layers, n_heads, seq_len, head_dim = 8, 4, 32, 64
    kv = [(torch.randn(1, n_heads, seq_len, head_dim), torch.randn(1, n_heads, seq_len, head_dim)) for _ in range(n_layers)]
    orig_k = [k.clone() for k, _ in kv]

    inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
    g = compute_nyquist_weights(inv_freq, delta_magnitude=8192.0, sharpness=3.0)
    assert float(g[-1]) > 0.99, f"Expected low-freq gate ~1.0, got {float(g[-1])}"
    assert float(g[0]) < 0.01, f"Expected high-freq gate ~0.0, got {float(g[0])}"
    assert torch.all(g[1:] >= g[:-1] - 1e-6), "Nyquist weights must be monotonically non-decreasing with wavelength"

    meta = apply_nyquist_adaptive_rope_inplace(
        kv,
        selected_spans=[(4, 10), (16, 20)],
        query_pos=4096,
        rope_theta=1000000.0,
        start_layer_frac=0.25,
    )
    assert meta["delta"] == -8192.0
    assert meta["n_shifted"] == 2
    assert meta["tokens_shifted"] == 10

    # Layers < 2 untouched
    for li in range(2):
        assert torch.allclose(kv[li][0], orig_k[li], atol=1e-6)

    # Layers >= 2: exact L2 norm preservation (SO(2) isometry) on shifted spans, untouched outside
    for li in range(2, n_layers):
        k_new = kv[li][0]
        k_old = orig_k[li]
        assert torch.allclose(k_new[:, :, :4, :], k_old[:, :, :4, :], atol=1e-6)
        assert torch.allclose(k_new[:, :, 10:16, :], k_old[:, :, 10:16, :], atol=1e-6)
        assert torch.allclose(k_new[:, :, 20:, :], k_old[:, :, 20:, :], atol=1e-6)
        n_old = torch.linalg.norm(k_old[:, :, 4:10, :], dim=-1)
        n_new = torch.linalg.norm(k_new[:, :, 4:10, :], dim=-1)
        assert torch.allclose(n_old, n_new, atol=1e-4), "RoPE rotation must preserve L2 norm"
        assert not torch.allclose(k_new[:, :, 4:10, :], k_old[:, :, 4:10, :], atol=1e-3), "Shifted span must rotate"

    print("[PASS] test_nyquist_monotonic_and_isometry")


def test_hard_threshold_selection() -> None:
    spans = [(0, 5), (5, 10), (10, 15)]
    pvals = np.array([0.40, 0.08, 0.03], dtype=np.float32)

    # No Markov lock: last span (0.03) is selected normally!
    sel_all = select_hard_threshold_spans(spans, pvals, alpha_thresh=0.10, top1_only=False)
    assert sel_all == [(5, 10), (10, 15)], f"Unexpected selection: {sel_all}"

    sel_top1 = select_hard_threshold_spans(spans, pvals, alpha_thresh=0.10, top1_only=True)
    assert sel_top1 == [(10, 15)], f"Unexpected top1 selection: {sel_top1}"

    sel_none = select_hard_threshold_spans(spans, pvals, alpha_thresh=0.01, top1_only=False)
    assert sel_none == []
    print("[PASS] test_hard_threshold_selection")


if __name__ == "__main__":
    test_adaptive_delta()
    test_nyquist_monotonic_and_isometry()
    test_hard_threshold_selection()
    print("ALL HISTOFLOW + NYQUIST-ADAPTIVE ROPE (MODULES #2 & #5) CPU TESTS PASSED.")
