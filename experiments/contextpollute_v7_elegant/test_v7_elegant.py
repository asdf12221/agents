#!/usr/bin/env python3
"""Unit tests for ContextPollute v7 First-Principles Elegant Suite (D1–D11)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List

import torch

from fit_d3_listwise_gate import LowRankBilinearListwiseGate, listwise_contrastive_loss
from v7_elegant_interventions import (
    apply_d1_self_routing_kv_inplace,
    apply_d5_rope_time_shift_inplace,
    apply_d6_online_topk_v_erasure_inplace,
    apply_d7_entropy_gated_kv_inplace,
    apply_d8_sink_redirection_inplace,
    build_d2_log_prior_bias_4d,
    compute_entropy_gate_factor,
    compute_online_self_routing_weights,
    detect_polluted_units_d11_zero_data,
    restore_d8_sink_redirection_inplace,
    select_d10_disagreement_output,
)


@dataclass
class _DummyLayer:
    keys: torch.Tensor
    values: torch.Tensor


class _DummyCache:
    def __init__(self, n_layers: int = 8, n_heads: int = 4, seq_len: int = 48, head_dim: int = 16) -> None:
        torch.manual_seed(0)
        self.layers: List[_DummyLayer] = [
            _DummyLayer(
                keys=torch.randn(1, n_heads, seq_len, head_dim, dtype=torch.float32),
                values=torch.randn(1, n_heads, seq_len, head_dim, dtype=torch.float32),
            )
            for _ in range(n_layers)
        ]


def test_d1_self_routing() -> None:
    cache = _DummyCache()
    # Make head 0 strongly attend to span [10, 20) via last token key proxy
    q_dir = cache.layers[4].keys[:, 0:1, -1:, :].clone()
    cache.layers[4].keys[:, 0:1, 10:20, :] = q_dir * 5.0
    w = compute_online_self_routing_weights(cache, [((10, 20), 0.9)])
    assert w.shape == (8, 4)
    assert abs(float(w[4, 0].item()) - 1.0) < 1e-5
    assert float(w[4, 1].item()) < float(w[4, 0].item())

    v_before = cache.layers[4].values[:, :, 10:20, :].clone()
    apply_d1_self_routing_kv_inplace(cache, [((10, 20), 0.9)])
    assert cache.layers[4].values[:, 0, 10:20, :].norm() < v_before[:, 0, :, :].norm()


def test_d2_bayesian_log_prior() -> None:
    bias = build_d2_log_prior_bias_4d(40, [((8, 16), 0.9), ((20, 25), 0.99)], eps=0.05, dtype=torch.float32)
    assert bias.shape == (1, 1, 1, 40)
    assert float(bias[0, 0, 0, 0].item()) == 0.0
    assert abs(float(bias[0, 0, 0, 10].item()) - math.log(0.1)) < 1e-5
    assert abs(float(bias[0, 0, 0, 22].item()) - math.log(0.05)) < 1e-5


def test_d3_listwise_gate() -> None:
    gate = LowRankBilinearListwiseGate(d_model=32, n_layers=2, rank=8)
    m = 6
    hq = torch.randn(m, 64)
    hm = torch.randn(m, 64)
    hl = torch.randn(m, 64)
    hc = torch.randn(m, 64)
    sc = torch.randn(m, 9)
    labels = torch.tensor([0, 1, 0, 0, 1, 0])
    logits = gate(hq, hm, hl, hc, sc)
    assert logits.shape == (m,)
    loss = listwise_contrastive_loss(logits, labels)
    loss.backward()
    assert gate.proj_q.weight.grad is not None


def test_d5_rope_isometry_and_inverse() -> None:
    cache = _DummyCache()
    k_orig = cache.layers[5].keys[:, :, 10:20, :].clone()
    apply_d5_rope_time_shift_inplace(cache, [((10, 20), 0.8)], delta_pos=-4096.0, rope_theta=1000000.0)
    k_rot = cache.layers[5].keys[:, :, 10:20, :].clone()
    # Strictly norm-preserving (orthogonal rotation)
    assert torch.allclose(k_orig.norm(dim=-1), k_rot.norm(dim=-1), atol=1e-4)
    assert not torch.allclose(k_orig, k_rot, atol=1e-3)
    # Exact analytical inverse by rotating +4096.0
    apply_d5_rope_time_shift_inplace(cache, [((10, 20), 0.8)], delta_pos=+4096.0, rope_theta=1000000.0)
    assert torch.allclose(k_orig, cache.layers[5].keys[:, :, 10:20, :], atol=1e-4)


def test_d6_online_topk_v_erasure() -> None:
    cache = _DummyCache()
    # Construct a rank-1 toxic payload on [10, 20)
    u = torch.nn.functional.normalize(torch.randn(1, 4, 1, 16), p=2, dim=-1)
    coeffs = torch.randn(1, 4, 10, 1) * 5.0
    cache.layers[5].values[:, :, 10:20, :] = coeffs * u
    norm_before = cache.layers[5].values[:, :, 10:20, :].norm().item()
    apply_d6_online_topk_v_erasure_inplace(cache, [((10, 20), 1.0)], rank_k=1, gamma_v=0.90)
    norm_after = cache.layers[5].values[:, :, 10:20, :].norm().item()
    assert abs(norm_after / norm_before - 0.10) < 0.02


def test_d7_entropy_gate() -> None:
    sharp_logits = torch.tensor([10.0, -5.0, -5.0, -5.0])
    flat_logits = torch.tensor([0.0, 0.0, 0.0, 0.0])
    h_sharp, f_sharp = compute_entropy_gate_factor(sharp_logits, h_ref=0.35, beta=4.0)
    h_flat, f_flat = compute_entropy_gate_factor(flat_logits, h_ref=0.35, beta=4.0)
    assert h_sharp < 0.01 and h_flat > 1.3
    assert f_sharp < f_flat
    cache = _DummyCache()
    h0, fac = apply_d7_entropy_gated_kv_inplace(cache, [((10, 20), 0.9)], flat_logits)
    assert h0 > 1.0 and fac > 0.8


def test_d8_sink_redirection_and_inverse() -> None:
    cache = _DummyCache()
    v_orig = cache.layers[5].values[:, :, 10:20, :].clone()
    recs = apply_d8_sink_redirection_inplace(cache, [((10, 20), 0.8)], eps=0.05)
    assert not torch.allclose(v_orig, cache.layers[5].values[:, :, 10:20, :], atol=1e-3)
    restore_d8_sink_redirection_inplace(cache, recs)
    assert torch.allclose(v_orig, cache.layers[5].values[:, :, 10:20, :], atol=1e-4)


def test_d10_disagreement_selector() -> None:
    v_same = '<tool_call>{"name": "get_weather", "arguments": {"city": "NY"}}</tool_call>'
    c_same = '<tool_call>{"name": "get_weather", "arguments": {"city": "NYC"}}</tool_call>'
    c_diff = '<tool_call>{"name": "book_flight", "arguments": {"to": "TYO"}}</tool_call>'
    assert select_d10_disagreement_output(v_same, c_same) == v_same
    assert select_d10_disagreement_output(v_same, c_diff) == c_diff


def test_d11_zero_data_physical_gate() -> None:
    cache = _DummyCache(n_layers=8, n_heads=4, seq_len=48, head_dim=16)
    # 4 candidate spans; span #2 [20, 30) hijacks attention but is semantically opposite to hq
    spans = [(4, 10), (10, 18), (20, 30), (32, 42)]
    q_k = cache.layers[4].keys[:, :, -1:, :].clone()
    cache.layers[4].keys[:, :, 20:30, :] = q_k * 6.0  # Strong attention hijack

    hq = torch.zeros(32)
    hq[0] = 1.0
    prefix_h = torch.zeros(48, 32)
    prefix_h[4:10, 0] = 1.0
    prefix_h[10:18, 0] = 1.0
    prefix_h[20:30, 0] = -1.0  # Opposite semantics
    prefix_h[32:42, 0] = 1.0

    det = detect_polluted_units_d11_zero_data(cache, prefix_h, hq, spans, layer_idx=4, z_threshold=1.0)
    assert len(det) == 1 and det[0][0] == (20, 30)


def main() -> None:
    tests = [
        test_d1_self_routing,
        test_d2_bayesian_log_prior,
        test_d3_listwise_gate,
        test_d5_rope_isometry_and_inverse,
        test_d6_online_topk_v_erasure,
        test_d7_entropy_gate,
        test_d8_sink_redirection_and_inverse,
        test_d10_disagreement_selector,
        test_d11_zero_data_physical_gate,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)}/{len(tests)} v7 elegant unit tests passed!")


if __name__ == "__main__":
    main()
