#!/usr/bin/env python3
"""Unit tests for Causal Suffix-Propagation Audit & Mitigation."""

from __future__ import annotations

import torch

from run_causal_suffix_audit import (
    apply_causal_echo_suffix_inplace,
    apply_length_diluted_kv_inplace,
    crop_kv_cache,
)


class DummyCache:
    def __init__(self, n_layers: int = 4, n_heads: int = 2, seq_len: int = 50, head_dim: int = 16):
        torch.manual_seed(0)
        self.key_cache = [torch.randn(1, n_heads, seq_len, head_dim) for _ in range(n_layers)]
        self.value_cache = [torch.randn(1, n_heads, seq_len, head_dim) for _ in range(n_layers)]
        self._seen_tokens = seq_len


def test_crop_kv_cache() -> None:
    c = DummyCache(seq_len=50)
    crop_kv_cache(c, 32)
    assert c.key_cache[0].shape[2] == 32
    assert c.value_cache[3].shape[2] == 32
    assert c._seen_tokens == 32
    print("[PASS] test_crop_kv_cache")


def test_causal_echo_suffix_projection() -> None:
    c = DummyCache(seq_len=50)
    # Inject strong positive pollution direction on dim 0 in polluted span [10, 20) and suffix [20, 50)
    c.value_cache[2][:, :, :10, :] = 0.0
    c.value_cache[2][:, :, 10:20, :] = 0.0
    c.value_cache[2][:, :, 10:20, 0] = 4.0
    c.value_cache[2][:, :, 20:50, :] = 0.0
    c.value_cache[2][:, :, 20:50, 0] = 2.0
    c.value_cache[2][:, :, 20:50, 1] = 1.5  # orthogonal semantic content

    prefix_before = c.value_cache[2][:, :, :20, :].clone()
    apply_causal_echo_suffix_inplace(
        c,
        polluted_spans=[((10, 20), 0.95)],
        clean_spans=[(0, 10)],
        alpha_echo=0.5,
        start_layer_frac=0.0,
    )
    # Prefix + polluted span untouched by suffix echo step
    assert torch.allclose(c.value_cache[2][:, :, :20, :], prefix_before)
    # Suffix dim 0 (causal echo) damped by 0.5x -> 1.0, orthogonal dim 1 untouched -> 1.5
    assert torch.allclose(c.value_cache[2][:, :, 20:50, 0], torch.full((1, 2, 30), 1.0), atol=1e-4)
    assert torch.allclose(c.value_cache[2][:, :, 20:50, 1], torch.full((1, 2, 30), 1.5), atol=1e-4)
    print("[PASS] test_causal_echo_suffix_projection")


def test_causal_echo_before_dilution_order() -> None:
    c = DummyCache(seq_len=50)
    c.value_cache[2].zero_()
    c.value_cache[2][:, :, :10, 1] = 2.0      # clean direction on dim 1
    c.value_cache[2][:, :, 10:20, 0] = 4.0    # polluted direction on dim 0
    c.value_cache[2][:, :, 10:20, 1] = 2.0    # shared dim 1 -> raw_dir = (4, 0) along dim 0
    c.value_cache[2][:, :, 20:50, 0] = 2.0    # causal echo on dim 0
    c.value_cache[2][:, :, 20:50, 1] = 2.0    # clean content on dim 1

    apply_causal_echo_suffix_inplace(
        c, polluted_spans=[((10, 20), 0.95)], clean_spans=[(0, 10)], alpha_echo=0.5, start_layer_frac=0.0
    )
    apply_length_diluted_kv_inplace(c, polluted_spans=[((10, 20), 0.95)], head_weights=None, start_layer_frac=0.0)
    # Suffix dim 0 damped to 1.0, suffix clean dim 1 untouched at 2.0
    assert torch.allclose(c.value_cache[2][:, :, 20:50, 0], torch.full((1, 2, 30), 1.0), atol=1e-4)
    assert torch.allclose(c.value_cache[2][:, :, 20:50, 1], torch.full((1, 2, 30), 2.0), atol=1e-4)
    # Polluted span diluted below original 4.0
    assert c.value_cache[2][:, :, 10:20, 0].max().item() < 3.5
    print("[PASS] test_causal_echo_before_dilution_order")


if __name__ == "__main__":
    test_crop_kv_cache()
    test_causal_echo_suffix_projection()
    test_causal_echo_before_dilution_order()
    print("ALL 3/3 CAUSAL SUFFIX UNIT TESTS PASSED!")
