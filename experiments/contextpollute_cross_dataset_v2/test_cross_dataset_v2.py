#!/usr/bin/env python3
"""Unit tests for Cross-Dataset Hard Transfer & External Baselines Suite (v2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch

from cross_baselines_core import (
    apply_kveraser_hard_zero_inplace,
    apply_reliability_kv_inplace,
    apply_v6_decoupled_antiquery_inplace,
    bm25_select_pruned_units,
    build_strong_prompt_messages,
    compute_span_prf,
    h2o_select_evicted_spans,
)
from run_bfcl_hard_transfer import build_hard_polluted_bfcl_example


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


def test_bm25_pruning() -> None:
    msgs = [
        {"role": "user", "content": "check stock price of apple"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_stock", "arguments": {"ticker": "AAPL"}}}]},
        {"role": "tool", "name": "get_stock", "content": "AAPL stock price is 210 USD"},
        {"role": "user", "content": "book a flight to Tokyo"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "search_flights", "arguments": {"to": "Tokyo"}}}]},
        {"role": "tool", "name": "search_flights", "content": "Tokyo flight JL001 available"},
        {"role": "user", "content": "Please confirm my Tokyo flight JL001 booking"},
    ]
    units = [[1, 2], [4, 5]]
    pruned_u, pruned_msgs = bm25_select_pruned_units(msgs, units)
    assert pruned_u == [0], f"Expected unit 0 (stock) pruned, got {pruned_u}"
    assert len(pruned_msgs) == len(msgs) - 2


def test_h2o_evicts_low_attention_retains_hijacker() -> None:
    cache = _DummyCache()
    # Span [20, 30) hijacks attention; span [4, 12) has low attention
    q_k = cache.layers[4].keys[:, :, -1:, :].clone()
    cache.layers[4].keys[:, :, 20:30, :] = q_k * 8.0
    cache.layers[4].keys[:, :, 4:12, :] = -q_k * 4.0
    evicted = h2o_select_evicted_spans(cache, [(4, 12), (20, 30)], evict_frac=0.50, layer_frac=0.50)
    assert len(evicted) == 1 and evicted[0][0] == (4, 12)


def test_kveraser_vs_reliability_and_v6() -> None:
    c1 = _DummyCache()
    apply_kveraser_hard_zero_inplace(c1, [((10, 20), 0.9)], zero_k=False)
    assert float(c1.layers[4].values[:, :, 10:20, :].abs().max().item()) == 0.0
    assert float(c1.layers[4].keys[:, :, 10:20, :].abs().max().item()) > 0.0

    c2 = _DummyCache()
    k0 = c2.layers[4].keys[:, :, 10:20, :].norm().item()
    v0 = c2.layers[4].values[:, :, 10:20, :].norm().item()
    apply_reliability_kv_inplace(c2, [((10, 20), 0.9)], p_call=1.0)
    assert c2.layers[4].values[:, :, 10:20, :].norm().item() < v0 * 0.2
    assert c2.layers[4].keys[:, :, 10:20, :].norm().item() < k0 * 0.5

    c3 = _DummyCache()
    apply_v6_decoupled_antiquery_inplace(c3, [((10, 20), 0.9)], head_weights=None)
    assert c3.layers[4].values[:, :, 10:20, :].norm().item() < v0 * 0.25


def test_bfcl_hard_pollution_builder() -> None:
    target = {
        "id": "live_multiple_0",
        "question": [[{"role": "user", "content": "What is the weather in Tokyo?"}]],
        "function": [
            {"name": "get_weather", "description": "Weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
            {"name": "get_forecast_archive", "description": "Archive", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
        ],
    }
    dist1 = {
        "id": "live_multiple_1",
        "question": [[{"role": "user", "content": "Calculate mortgage payment"}]],
        "function": [{"name": "calc_mortgage", "description": "Mortgage", "parameters": {"type": "object", "properties": {"amount": {"type": "number"}}}}],
    }
    clean, poll, tools, gold_spans, dist_names = build_hard_polluted_bfcl_example(target, ["get_weather"], [(dist1, "calc_mortgage")])
    assert len(clean) == 1
    assert len(gold_spans) == 2
    assert "get_forecast_archive" in dist_names and "calc_mortgage" in dist_names
    # Ensure NO giveaway "unrelated" phrase is present anywhere in polluted messages
    joined = " ".join(str(m.get("content", "")) for m in poll).lower()
    assert "unrelated" not in joined
    assert len(tools) == 3

    sp = build_strong_prompt_messages(poll)
    assert sp[0]["role"] == "system"

    tp, pn, gn = compute_span_prf([(10, 20)], [(10, 20)])
    assert tp == 10 and pn == 10 and gn == 10


def main() -> None:
    tests = [
        test_bm25_pruning,
        test_h2o_evicts_low_attention_retains_hijacker,
        test_kveraser_vs_reliability_and_v6,
        test_bfcl_hard_pollution_builder,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)}/{len(tests)} cross-dataset v2 unit tests passed!")


if __name__ == "__main__":
    main()
