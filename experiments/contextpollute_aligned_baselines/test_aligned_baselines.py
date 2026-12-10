#!/usr/bin/env python3
"""Unit tests verifying exact mathematical alignment of SnapKV, H2O, Delete-and-Shift, and Forgetting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List

import torch

from aligned_baselines import (
    apply_delete_and_shift_inplace,
    apply_rope_shift_tensor,
    build_instruction_forgetting_messages,
    h2o_compress_layer_kv,
    snapkv_compress_layer_kv,
)


@dataclass
class _DummyLayer:
    keys: torch.Tensor
    values: torch.Tensor


class _DummyCache:
    def __init__(self, n_layers: int = 4, n_heads: int = 4, seq_len: int = 64, head_dim: int = 16) -> None:
        torch.manual_seed(0)
        self._seen_tokens = seq_len
        self.layers: List[_DummyLayer] = [
            _DummyLayer(
                keys=torch.randn(1, n_heads, seq_len, head_dim, dtype=torch.float32),
                values=torch.randn(1, n_heads, seq_len, head_dim, dtype=torch.float32),
            )
            for _ in range(n_layers)
        ]


def test_snapkv_exact_gqa_and_window() -> None:
    torch.manual_seed(42)
    # GQA: 8 Q heads, 4 KV heads, seq_len=80, window=16, cap=48
    q_obs = torch.randn(1, 8, 16, 16)
    k = torch.randn(1, 4, 80, 16)
    v = torch.randn(1, 4, 80, 16)
    k_new, v_new = snapkv_compress_layer_kv(q_obs, k, v, max_capacity_prompt=48, window_size=16, kernel_size=7, pooling="avgpool")
    assert k_new.shape == (1, 4, 48, 16)
    assert v_new.shape == (1, 4, 48, 16)
    # Observation window must be preserved verbatim at the end
    assert torch.allclose(k_new[:, :, -16:, :], k[:, :, -16:, :])
    assert torch.allclose(v_new[:, :, -16:, :], v[:, :, -16:, :])


def test_h2o_chunked_matches_full_causal() -> None:
    torch.manual_seed(7)
    q = torch.randn(1, 8, 96, 16)
    k = torch.randn(1, 4, 96, 16)
    v = torch.randn(1, 4, 96, 16)
    k_c, v_c = h2o_compress_layer_kv(q, k, v, max_capacity_prompt=56, recent_size=24, chunk_size=19)
    k_f, v_f = h2o_compress_layer_kv(q, k, v, max_capacity_prompt=56, recent_size=24, chunk_size=256)
    assert k_c.shape == (1, 4, 56, 16)
    assert torch.allclose(k_c, k_f)
    assert torch.allclose(v_c, v_f)
    assert torch.allclose(k_c[:, :, -24:, :], k[:, :, -24:, :])


def test_delete_and_shift_exact_rope_and_length() -> None:
    cache = _DummyCache(n_layers=4, n_heads=4, seq_len=64, head_dim=16)
    k_prefix_before = cache.layers[2].keys[:, :, :10, :].clone()
    k_suffix_before = cache.layers[2].keys[:, :, 25:, :].clone()
    v_suffix_before = cache.layers[2].values[:, :, 25:, :].clone()

    new_len = apply_delete_and_shift_inplace(cache, [((10, 25), 0.9)], rope_theta=1000000.0)
    assert new_len == 49
    assert cache._seen_tokens == 49
    assert cache.layers[2].keys.shape == (1, 4, 49, 16)
    # Prefix before deleted span is untouched
    assert torch.allclose(cache.layers[2].keys[:, :, :10, :], k_prefix_before)
    # Suffix V is untouched; suffix K is norm-preserving RoPE-shifted by -15
    assert torch.allclose(cache.layers[2].values[:, :, 10:, :], v_suffix_before)
    k_suffix_after = cache.layers[2].keys[:, :, 10:, :]
    assert torch.allclose(k_suffix_after.norm(dim=-1), k_suffix_before.norm(dim=-1), atol=1e-4)
    # Rotating back +15 recovers exact original suffix K
    k_recovered = apply_rope_shift_tensor(k_suffix_after, delta_pos=+15.0, rope_theta=1000000.0)
    assert torch.allclose(k_recovered, k_suffix_before, atol=1e-4)


def test_instruction_forgetting_template() -> None:
    msgs = [
        {"role": "user", "content": "check old weather"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather"}}]},
        {"role": "tool", "name": "get_weather", "content": "Sunny"},
        {"role": "user", "content": "Book a flight to Paris"},
    ]
    out = build_instruction_forgetting_messages(msgs, [1, 2])
    assert "get_weather" in out[-1]["content"]
    assert "Book a flight to Paris" in out[-1]["content"]


def main() -> None:
    tests = [
        test_snapkv_exact_gqa_and_window,
        test_h2o_chunked_matches_full_causal,
        test_delete_and_shift_exact_rope_and_length,
        test_instruction_forgetting_template,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)}/{len(tests)} aligned-baselines unit tests passed!")


if __name__ == "__main__":
    main()
