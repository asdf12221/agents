#!/usr/bin/env python3
"""Unit tests for Posterior Reliability KV Scaling."""

from __future__ import annotations

import torch

from run_unified_reliability_eval import (
    apply_reliability_kv_inplace,
    build_masked_tail_attention_mask,
    compute_reliability_scales,
    restore_reliability_kv_inplace,
)


class _DummyCache:
    def __init__(self, n_layers: int = 8, n_heads: int = 4, seq_len: int = 1024, head_dim: int = 16) -> None:
        torch.manual_seed(0)
        self.key_cache = [torch.randn(1, n_heads, seq_len, head_dim) for _ in range(n_layers)]
        self.value_cache = [torch.randn(1, n_heads, seq_len, head_dim) for _ in range(n_layers)]


def test_limiting_behavior() -> None:
    # 1. Clean chat (p_call ~ 0): smooth automatic no-op
    ak, av = compute_reliability_scales(span_len=64, context_len=2048, p_call=0.02, p_poll=0.95)
    assert ak == 1.0 and av == 1.0

    # 2. Short vs long polluted span: V is equally suppressed, K scales monotonically with log(|u|)/log(|X|)
    ak_short, av_short = compute_reliability_scales(span_len=16, context_len=2048, p_call=0.98, p_poll=0.95)
    ak_long, av_long = compute_reliability_scales(span_len=512, context_len=2048, p_call=0.98, p_poll=0.95)
    assert abs(av_short - av_long) < 1e-6 and av_short < 0.10
    assert ak_long < ak_short < 1.0

    # 3. Mildly suppressed tool-call intent (p_call=0.40) + strong pollution (p_poll=0.95): smooth soft suppression
    ak_mid, av_mid = compute_reliability_scales(span_len=64, context_len=2048, p_call=0.40, p_poll=0.95)
    assert 0.55 < av_mid < 0.70 and av_mid < ak_mid < 1.0
    print("[PASS] test_limiting_behavior")


def test_exact_reversibility() -> None:
    c = _DummyCache()
    orig_k = [t.clone() for t in c.key_cache]
    orig_v = [t.clone() for t in c.value_cache]

    undo = apply_reliability_kv_inplace(c, [((100, 180), 0.94)], p_call=0.96)
    assert len(undo) == 1
    assert not torch.allclose(c.value_cache[4][:, :, 100:180, :], orig_v[4][:, :, 100:180, :])
    assert torch.equal(c.value_cache[4][:, :, :100, :], orig_v[4][:, :, :100, :])

    restore_reliability_kv_inplace(c, undo)
    for li in range(len(orig_k)):
        assert (c.key_cache[li] - orig_k[li]).abs().max().item() < 1e-5
        assert (c.value_cache[li] - orig_v[li]).abs().max().item() < 1e-5
    print("[PASS] test_exact_reversibility")


def test_masked_tail_mask() -> None:
    m = build_masked_tail_attention_mask(200, 40, [((50, 90), 0.95)], torch.device("cpu"))
    assert m.shape == (1, 240)
    assert int(m[:, 50:90].sum().item()) == 0
    assert int(m[:, :50].sum().item()) == 50
    assert int(m[:, 90:].sum().item()) == 150
    print("[PASS] test_masked_tail_mask")


if __name__ == "__main__":
    test_limiting_behavior()
    test_exact_reversibility()
    test_masked_tail_mask()
    print("ALL 3/3 UNIFIED RELIABILITY UNIT TESTS PASSED!")
