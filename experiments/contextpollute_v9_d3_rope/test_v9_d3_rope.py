#!/usr/bin/env python3
"""Unit tests for v9 Unified D3 + Isometric RoPE Time-Shift Suite."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import List

import torch

from d3_rope_unified import (
    LowRankBilinearListwiseGate,
    apply_d5_rope_time_shift_inplace,
    apply_e1_clean_expectation_v_inplace,
    build_d2_log_prior_bias_4d,
    greedy_decode_e2_guard,
    load_d3_gate_bundle,
    score_units_d3,
    select_d3_units,
)
from run_v9_d3_rope_eval import ALL_ARMS, _resolve_arms


class MockCache:
    def __init__(self, ks: List[torch.Tensor], vs: List[torch.Tensor]):
        self.key_cache = [k.clone() for k in ks]
        self.value_cache = [v.clone() for v in vs]


def _make_cache(n_layers: int = 4, n_kv: int = 2, seq_len: int = 20, head_dim: int = 8) -> MockCache:
    torch.manual_seed(42)
    return MockCache(
        [torch.randn(1, n_kv, seq_len, head_dim) for _ in range(n_layers)],
        [torch.randn(1, n_kv, seq_len, head_dim) for _ in range(n_layers)],
    )


def test_d3_ckpt_roundtrip_and_scoring() -> None:
    torch.manual_seed(0)
    d_model, n_layers, rank = 32, 2, 16
    gate = LowRankBilinearListwiseGate(d_model, n_layers=n_layers, rank=rank).eval()
    ckpt = {
        "d_model": d_model,
        "rcpt_layers": [11, 14],
        "rank": rank,
        "full_state": gate.state_dict(),
        "fold_states": {0: gate.state_dict(), 1: gate.state_dict()},
        "fold_of": {"seed_a": 0, "seed_b": 1},
    }
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "d3_listwise_gate.pt"
        torch.save(ckpt, p)
        loaded = load_d3_gate_bundle(p)
        assert loaded["d_model"] == d_model and loaded["rcpt_layers"] == [11, 14] and loaded["rank"] == rank
        assert len(loaded["fold_gates"]) == 2

        msgs = [
            {"role": "system"},
            {"role": "user"},
            {"role": "assistant"},
            {"role": "tool"},
            {"role": "assistant"},
            {"role": "tool"},
            {"role": "user"},
        ]
        spans = [(0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28)]
        h_list = [torch.randn(28, d_model), torch.randn(28, d_model)]
        units = score_units_d3(msgs, spans, 28, h_list, loaded["full_gate"], lambda _m: [[2, 3], [4, 5]])
        assert len(units) == 2
        for (s, e), prob in units:
            assert s < e and 0.0 <= prob <= 1.0
        sel = select_d3_units([((8, 16), 0.92), ((16, 24), 0.12)], threshold=0.50)
        assert sel == [((8, 16), 0.92)]


def test_d5_isometry_and_exact_reversibility() -> None:
    cache = _make_cache()
    k_orig = cache.key_cache[2].clone()
    v_orig = cache.value_cache[2].clone()
    apply_d5_rope_time_shift_inplace(cache, [((4, 10), 0.9)], delta_pos=-4096.0, rope_theta=1000000.0, start_layer_frac=0.0)
    # Strictly norm-preserving & zero Value mutation
    assert torch.equal(cache.value_cache[2], v_orig), "D5 must not touch Values"
    assert torch.allclose(cache.key_cache[2].norm(dim=-1), k_orig.norm(dim=-1), atol=1e-5), "D5 must preserve exact Key norms"
    # Exact mathematical reversibility: R(+Delta * p) restores original keys!
    apply_d5_rope_time_shift_inplace(cache, [((4, 10), 0.9)], delta_pos=+4096.0, rope_theta=1000000.0, start_layer_frac=0.0)
    assert torch.allclose(cache.key_cache[2], k_orig, atol=1e-4), "D5 must be exactly reversible"


def test_d5_plus_e1_order_invariance_and_clean_v() -> None:
    cache = _make_cache()
    spans = [((4, 10), 1.0)]
    # E1 computed BEFORE D5 uses exact original K geometry to form v_bar_C, then D5 shifts K_P
    k0 = cache.key_cache[2].clone()
    apply_e1_clean_expectation_v_inplace(cache, spans, strength=1.0, start_layer_frac=0.0)
    apply_d5_rope_time_shift_inplace(cache, spans, delta_pos=-4096.0, start_layer_frac=0.0)
    assert torch.allclose(cache.key_cache[2].norm(dim=-1), k0.norm(dim=-1), atol=1e-5)
    # Clean tokens untouched
    assert torch.equal(cache.key_cache[2][:, :, 0:4, :], k0[:, :, 0:4, :])
    assert torch.equal(cache.key_cache[2][:, :, 10:, :], k0[:, :, 10:, :])


def test_d2_bias_and_e2_rollback() -> None:
    b = build_d2_log_prior_bias_4d(20, [((4, 10), 0.9)], eps=0.10, dtype=torch.float32)
    assert torch.allclose(b[0, 0, 0, 4:10], torch.full((6,), math.log(0.10)), atol=1e-5)
    assert torch.allclose(b[0, 0, 0, :4], torch.zeros(4))

    c_o = _make_cache(seq_len=8)
    c_c = _make_cache(seq_len=8)
    c_c.value_cache[0].fill_(100.0)

    class ToyTok:
        eos_token_id = 0
        def convert_tokens_to_ids(self, _): return -1
        def decode(self, ids, skip_special_tokens=True): return " ".join(str(x) for x in ids)

    class ToyModel:
        device = torch.device("cpu")
        dtype = torch.float32
        def __call__(self, input_ids, past_key_values, use_cache=True, logits_to_keep=1):
            is_clean = float(past_key_values.value_cache[0].abs().mean().item()) > 50.0
            logits = torch.zeros(1, 1, 8)
            if is_clean:
                logits[0, 0, 4] = 0.01  # high entropy
            else:
                logits[0, 0, 3] = 10.0  # low entropy
            if input_ids.item() == 3:
                logits[0, 0, 0] = 20.0
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    txt, diag = greedy_decode_e2_guard(ToyModel(), ToyTok(), 1, c_o, c_c, delta_h=0.05, max_new_tokens=4)
    assert diag["rolled_back"] is True and txt.strip() == "3"


def test_arms_list() -> None:
    assert len(ALL_ARMS) == 10
    assert len(_resolve_arms("all")) == 10
    assert _resolve_arms("polluted_vanilla,d3_d5_rope4096") == ["polluted_vanilla", "d3_d5_rope4096"]


if __name__ == "__main__":
    for fn in (
        test_d3_ckpt_roundtrip_and_scoring,
        test_d5_isometry_and_exact_reversibility,
        test_d5_plus_e1_order_invariance_and_clean_v,
        test_d2_bias_and_e2_rollback,
        test_arms_list,
    ):
        fn()
        print(f"PASS: {fn.__name__}")
    print("\nALL 5/5 TESTS PASSED!")
