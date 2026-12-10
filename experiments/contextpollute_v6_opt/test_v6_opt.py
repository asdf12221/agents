#!/usr/bin/env python3
"""Unit tests for ContextPollute v6 Optimization Ablation Suite."""

from __future__ import annotations

import torch

from run_v6_opt_eval import (
    apply_v5_coupled_kv_inplace,
    apply_v6_decoupled_kv_inplace,
    build_masked_tail_attention_mask,
    should_open_gate,
)


class _DummyCache:
    def __init__(self, n_layers: int = 8, n_heads: int = 4, seq_len: int = 300, head_dim: int = 16) -> None:
        self.key_cache = [torch.ones(1, n_heads, seq_len, head_dim) for _ in range(n_layers)]
        self.value_cache = [torch.ones(1, n_heads, seq_len, head_dim) for _ in range(n_layers)]


def test_decoupled_kv_vs_v5_short_span() -> None:
    """Opt #1: Short 30-token polluted span gets full V suppression in v6 vs weak suppression in v5."""
    span = [((20, 50), 0.95)]
    c5 = _DummyCache()
    c6 = _DummyCache()
    apply_v5_coupled_kv_inplace(c5, span, None, start_layer_frac=0.0)
    apply_v6_decoupled_kv_inplace(c6, span, None, start_layer_frac=0.0)

    v5_val = c5.value_cache[4][0, 0, 30, 0].item()
    v6_val = c6.value_cache[4][0, 0, 30, 0].item()
    assert v5_val > 0.60, f"Expected v5 short-span V to be under-suppressed (>0.60), got {v5_val}"
    assert abs(v6_val - (1.0 - 0.90 * 0.95)) < 1e-4, f"Expected v6 full V suppression (~0.145), got {v6_val}"
    # Clean tokens untouched
    assert c6.value_cache[4][0, 0, 5, 0].item() == 1.0
    assert c6.key_cache[4][0, 0, 5, 0].item() == 1.0

    # K must still scale monotonically with span length
    c_short, c_long = _DummyCache(), _DummyCache()
    apply_v6_decoupled_kv_inplace(c_short, [((10, 26), 0.95)], None, start_layer_frac=0.0)
    apply_v6_decoupled_kv_inplace(c_long, [((10, 266), 0.95)], None, start_layer_frac=0.0)
    assert c_long.key_cache[4][0, 0, 15, 0].item() < c_short.key_cache[4][0, 0, 15, 0].item()
    print("[PASS] test_decoupled_kv_vs_v5_short_span")


def test_antiquery_k_repel() -> None:
    """Opt #4: Anti-Query K-Repel further reduces dot product with the final query token."""
    c_no = _DummyCache()
    c_yes = _DummyCache()
    span = [((20, 60), 0.95)]
    apply_v6_decoupled_kv_inplace(c_no, span, None, start_layer_frac=0.0, use_antiquery_repel=False)
    apply_v6_decoupled_kv_inplace(c_yes, span, None, start_layer_frac=0.0, use_antiquery_repel=True, repel_alpha=0.45)

    q = c_no.key_cache[4][0, 0, -1, :]
    dot_no = float((c_no.key_cache[4][0, 0, 30, :] * q).sum().item())
    dot_yes = float((c_yes.key_cache[4][0, 0, 30, :] * q).sum().item())
    assert dot_yes < dot_no, f"Expected repel dot ({dot_yes}) < non-repel dot ({dot_no})"
    print("[PASS] test_antiquery_k_repel")


def test_override_gate() -> None:
    """Opt #3: Override gate rescues suppressed tool-call intent only under high-confidence pollution."""
    hi_poll = [((10, 40), 0.91)]
    lo_poll = [((10, 40), 0.62)]
    assert not should_open_gate(0.32, hi_poll, use_override=False)
    assert should_open_gate(0.32, hi_poll, use_override=True)
    assert not should_open_gate(0.32, lo_poll, use_override=True)
    assert not should_open_gate(0.10, hi_poll, use_override=True)
    print("[PASS] test_override_gate")


def test_masked_tail_attention_mask() -> None:
    """Opt #2: Tail re-prefill mask zeros ONLY polluted spans and keeps clean prefix + tail = 1."""
    mask = build_masked_tail_attention_mask(
        tail_start=100,
        tail_len=40,
        polluted_spans=[((30, 70), 0.95)],
        device=torch.device("cpu"),
    )
    assert mask.shape == (1, 140)
    assert int(mask[:, :30].sum().item()) == 30
    assert int(mask[:, 30:70].sum().item()) == 0
    assert int(mask[:, 70:].sum().item()) == 70
    print("[PASS] test_masked_tail_attention_mask")


if __name__ == "__main__":
    test_decoupled_kv_vs_v5_short_span()
    test_antiquery_k_repel()
    test_override_gate()
    test_masked_tail_attention_mask()
    print("ALL 4/4 v6 OPTIMIZATION UNIT TESTS PASSED!")
