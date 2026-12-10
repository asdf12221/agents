#!/usr/bin/env python3
"""Unit tests for v5 Winners Focused Evaluator."""

from __future__ import annotations

import torch

from run_v5_winners_eval import (
    apply_antiquery_k_repel_inplace,
    apply_length_antiquery_combo_inplace,
    apply_length_diluted_kv_inplace,
)


class DummyCache:
    def __init__(self, n_layers: int = 4, n_heads: int = 2, seq_len: int = 100, head_dim: int = 16):
        torch.manual_seed(0)
        self.key_cache = [torch.randn(1, n_heads, seq_len, head_dim) for _ in range(n_layers)]
        self.value_cache = [torch.randn(1, n_heads, seq_len, head_dim) for _ in range(n_layers)]


def test_winners() -> None:
    short_sp = [((10, 18), 1.0)]
    long_sp = [((10, 80), 1.0)]
    clean_sp = [(2, 8)]

    c_s, c_l = DummyCache(), DummyCache()
    c_s.key_cache[2].fill_(1.0)
    c_l.key_cache[2].fill_(1.0)
    apply_length_diluted_kv_inplace(c_s, short_sp, None, start_layer_frac=0.0)
    apply_length_diluted_kv_inplace(c_l, long_sp, None, start_layer_frac=0.0)
    assert c_l.key_cache[2][0, 0, 12, 0].item() < c_s.key_cache[2][0, 0, 12, 0].item()

    c_aq = DummyCache()
    clean_before = c_aq.key_cache[2][:, :, 2:8, :].clone()
    apply_antiquery_k_repel_inplace(c_aq, long_sp, clean_sp, None, start_layer_frac=0.0)
    assert torch.allclose(c_aq.key_cache[2][:, :, 2:8, :], clean_before)

    c_combo = DummyCache()
    apply_length_antiquery_combo_inplace(c_combo, long_sp, clean_sp, start_layer_frac=0.0)
    assert torch.isfinite(c_combo.key_cache[2]).all() and torch.isfinite(c_combo.value_cache[2]).all()
    print("ALL 3/3 v5 WINNERS UNIT TESTS PASSED!")


if __name__ == "__main__":
    test_winners()
