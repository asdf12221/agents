#!/usr/bin/env python3
"""Pure CPU unit tests for Oracle-GT Downstream RoPE 2x2 Ablation."""
from __future__ import annotations

import torch

from run_gt_rope_ablation import (
    ROPE_ARM_SPECS,
    apply_rope_ablation_inplace,
    extract_gt_polluted_spans,
)


def test_gt_span_extraction() -> None:
    orig = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
    ]
    poll = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "POLLUTED_ACTION"},
        {"role": "tool", "content": "POLLUTED_OBS"},
        {"role": "user", "content": "u2"},
    ]
    spans = [(0, 4), (4, 8), (8, 14), (14, 20), (20, 26)]
    gt = extract_gt_polluted_spans(orig, poll, spans, prefix_len=25)
    assert gt == [(8, 14), (14, 20)], f"Unexpected GT spans: {gt}"
    print("[PASS] test_gt_span_extraction")


def test_2x2_rope_variants_and_isometry() -> None:
    torch.manual_seed(0)
    n_layers, n_heads, seq_len, head_dim = 8, 4, 28, 64
    base_kv = [(torch.randn(1, n_heads, seq_len, head_dim), torch.randn(1, n_heads, seq_len, head_dim)) for _ in range(n_layers)]
    gt_spans = [(8, 14), (14, 20)]

    expected_delta = {
        "gt_d5_orig": -4096.0,
        "gt_d5_plus_nyq": -4096.0,
        "gt_d5_plus_adapt": -10000.0,
        "gt_d5_nyq_adapt": -10000.0,
    }
    outputs = {}
    for arm, (use_nyq, use_adapt) in ROPE_ARM_SPECS.items():
        kv = [(k.clone(), v.clone()) for k, v in base_kv]
        meta = apply_rope_ablation_inplace(
            kv,
            gt_spans,
            query_pos=5000,
            use_nyquist=use_nyq,
            use_adaptive_delta=use_adapt,
            start_layer_frac=0.25,
        )
        assert meta["delta"] == expected_delta[arm], f"{arm}: got delta={meta['delta']}"
        assert meta["tokens_shifted"] == 12
        # Check exact SO(2) norm preservation and untouched prefix/suffix
        for li in range(2, n_layers):
            k_new, k_old = kv[li][0], base_kv[li][0]
            assert torch.allclose(k_new[:, :, :8, :], k_old[:, :, :8, :], atol=1e-6)
            assert torch.allclose(k_new[:, :, 20:, :], k_old[:, :, 20:, :], atol=1e-6)
            assert torch.allclose(
                torch.linalg.norm(k_new[:, :, 8:20, :], dim=-1),
                torch.linalg.norm(k_old[:, :, 8:20, :], dim=-1),
                atol=1e-4,
            )
        outputs[arm] = kv[4][0][:, :, 8:20, :]

    # All 4 variants must produce distinct rotated keys
    names = list(outputs.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not torch.allclose(outputs[names[i]], outputs[names[j]], atol=1e-3), (
                f"Expected {names[i]} and {names[j]} to differ"
            )
    print("[PASS] test_2x2_rope_variants_and_isometry")


if __name__ == "__main__":
    test_gt_span_extraction()
    test_2x2_rope_variants_and_isometry()
    print("ALL ORACLE-GT ROPE 2x2 ABLATION CPU TESTS PASSED.")
