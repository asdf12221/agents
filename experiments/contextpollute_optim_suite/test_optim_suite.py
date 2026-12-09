#!/usr/bin/env python3
"""Unit tests for all 4 optimization directions (CPU-only, fast)."""

import torch
import run_optim_directions_eval as opt
import run_probe_pooling_ablation as probe


def test_reversible_soft_kv_roundtrip():
    torch.manual_seed(0)
    # Mock tuple KV cache (4 layers, B=1, H=2, S=20, D=8)
    cache_fp32 = tuple((torch.randn(1, 2, 20, 8), torch.randn(1, 2, 20, 8)) for _ in range(4))
    orig_k = [k.clone() for k, _ in cache_fp32]
    orig_v = [v.clone() for _, v in cache_fp32]

    ledger = opt.apply_soft_kv_scaling_inplace(
        cache_fp32,
        token_spans=[(4, 10), (12, 16)],
        resist_probs=[0.90, 0.60],
        gamma_v=0.95,
        gamma_k=0.50,
        k_conf_threshold=0.75,
        start_layer_frac=0.25,
    )
    assert len(ledger) == 6  # 3 layers * 2 spans
    # Layer 0 untouched
    assert torch.allclose(cache_fp32[0][0], orig_k[0])
    assert torch.allclose(cache_fp32[0][1], orig_v[0])
    # Layer 2 span (4,10) had both K and V scaled; span (12,16) only V scaled (p=0.60 < 0.75)
    assert not torch.allclose(cache_fp32[2][0][:, :, 4:10, :], orig_k[2][:, :, 4:10, :])
    assert torch.allclose(cache_fp32[2][0][:, :, 12:16, :], orig_k[2][:, :, 12:16, :])

    # Exact restoration
    opt.restore_soft_kv_scaling_inplace(cache_fp32, ledger)
    for li in range(4):
        assert torch.allclose(cache_fp32[li][0], orig_k[li], atol=1e-5)
        assert torch.allclose(cache_fp32[li][1], orig_v[li], atol=1e-5)


def test_continuous_soft_weights_monotonic():
    scored = [((0, 5), 0.1), ((5, 10), 0.5), ((10, 15), 0.9)]
    w = opt.compute_continuous_soft_weights(scored, center=0.5, steepness=10.0, min_weight=0.05)
    assert len(w) == 2  # 0.1 suppressed below min_weight (~0.018)
    assert abs(w[0][1] - 0.5) < 1e-6
    assert w[1][1] > 0.98


def test_risk_adaptive_gate_mult():
    # CALL turn always 1.0
    assert opt.compute_risk_adaptive_gate_mult(0.95, vanilla_ocr=0.20) == 1.0
    # NON-CALL turn adapts to model OCR
    assert opt.compute_risk_adaptive_gate_mult(0.10, vanilla_ocr=0.20) == 0.20
    assert opt.compute_risk_adaptive_gate_mult(0.10, vanilla_ocr=0.96) == 0.96


def test_enhanced_receipt_feature_dims():
    d = 16
    hq = [torch.randn(d), torch.randn(d)]
    hm = [torch.randn(d), torch.randn(d)]
    hl = [torch.randn(d), torch.randn(d)]
    hc = [torch.randn(d), torch.randn(d)]
    f_v3 = probe.build_enhanced_receipt_features(hq, hm, hl, hc, 0.5, "v3_mean_single")
    f_ml = probe.build_enhanced_receipt_features(hq, hm, hl, hc, 0.5, "mean_plus_last")
    f_2l = probe.build_enhanced_receipt_features(hq, hm, hl, hc, 0.5, "two_layer_fusion")
    assert f_v3.shape == (3 * d + 3,)
    assert f_ml.shape == (5 * d + 5,)
    assert f_2l.shape == (2 * (5 * d + 5),)


if __name__ == "__main__":
    test_reversible_soft_kv_roundtrip()
    test_continuous_soft_weights_monotonic()
    test_risk_adaptive_gate_mult()
    test_enhanced_receipt_feature_dims()
    print("ALL 4 OPTIMIZATION SUITE UNIT TESTS PASSED!")
