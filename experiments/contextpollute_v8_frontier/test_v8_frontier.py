#!/usr/bin/env python3
"""Unit test suite verifying exact mathematical & architectural invariants for all 15 v8 Frontier methods (E1–E15)."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from run_v8_frontier_eval import ALL_ARMS, ARM_PRESETS, _resolve_arms
from v8_frontier_interventions import (
    apply_e1_clean_expectation_v_inplace,
    apply_e4_echo_top5_repair_inplace,
    apply_e5_subturn_intra_receipt_inplace,
    apply_e10_virtual_reset_barrier_inplace,
    apply_e13_anisotropic_thermal_inplace,
    build_e8_schema_spotlight_bias_4d,
    build_e10_barrier_bias_4d,
    build_e11_history_masked_prior_bias_4d,
    build_e12_role_halflife_bias_4d,
    compute_e3_polluted_key_directions,
    detect_polluted_units_e9_subspace_geometry,
    detect_polluted_units_e14_analytical_logit_attrib,
    greedy_decode_e2_entropy_rollback,
    greedy_decode_e3_query_orthogonal,
    greedy_decode_e6_two_phase_reversible,
    greedy_decode_e7_intra_gqa_query_steer,
    greedy_decode_e11_zero_det_poe,
    greedy_decode_e15_mlp_swiglu_denoise,
    restore_polluted_kv_slices_inplace,
    select_e4_echo_positions,
    snapshot_polluted_kv_slices,
    truncate_kv_cache_inplace,
)


class MockDynamicCache:
    """Mimics HuggingFace DynamicCache with key_cache/value_cache and _seen_tokens."""

    def __init__(self, keys: List[torch.Tensor], values: List[torch.Tensor]):
        self.key_cache = [k.clone() for k in keys]
        self.value_cache = [v.clone() for v in values]
        self._seen_tokens = keys[0].shape[2]

    def clone(self) -> "MockDynamicCache":
        return MockDynamicCache(self.key_cache, self.value_cache)


class MockGQAOnlyAttn(nn.Module):
    def __init__(self, d_model: int, n_q: int, n_kv: int):
        super().__init__()
        self.n_q = n_q
        self.n_kv = n_kv
        self.head_dim = d_model // n_q
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cache: MockDynamicCache,
        layer_idx: int,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq, _ = x.shape
        q = self.q_proj(x).view(bsz, seq, self.n_q, self.head_dim).transpose(1, 2)
        k_new = self.k_proj(x).view(bsz, seq, self.n_kv, self.head_dim).transpose(1, 2)
        v_new = self.v_proj(x).view(bsz, seq, self.n_kv, self.head_dim).transpose(1, 2)
        k = torch.cat([cache.key_cache[layer_idx], k_new], dim=2)
        v = torch.cat([cache.value_cache[layer_idx], v_new], dim=2)
        cache.key_cache[layer_idx] = k
        cache.value_cache[layer_idx] = v
        rep = self.n_q // self.n_kv
        k_rep = k.repeat_interleave(rep, dim=1)
        v_rep = v.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q, k_rep.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
        if attention_mask is not None:
            scores = scores + attention_mask
        attn = torch.softmax(scores.float(), dim=-1).to(x.dtype)
        out = torch.matmul(attn, v_rep).transpose(1, 2).contiguous().view(bsz, seq, -1)
        return self.o_proj(out)


class MockSwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MockDecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_q: int, n_kv: int, d_ff: int):
        super().__init__()
        self.self_attn = MockGQAOnlyAttn(d_model, n_q, n_kv)
        self.mlp = MockSwiGLUMLP(d_model, d_ff)

    def forward(self, x: torch.Tensor, cache: MockDynamicCache, li: int, attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
        x = x + self.self_attn(x, cache, li, attention_mask=attention_mask)
        x = x + self.mlp(x)
        return x


class MockCausalLM(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 32, n_layers: int = 4, n_q: int = 4, n_kv: int = 2, d_ff: int = 48):
        super().__init__()
        torch.manual_seed(0)
        self.embed = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([MockDecoderLayer(d_model, n_q, n_kv, d_ff) for _ in range(n_layers)])
        self.model = SimpleNamespace(layers=self.layers)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        self.device = torch.device("cpu")
        self.dtype = torch.float32

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: MockDynamicCache,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        use_cache: bool = True,
        logits_to_keep: int = 1,
    ) -> Any:
        x = self.embed(input_ids)
        for li, layer in enumerate(self.layers):
            x = layer(x, past_key_values, li, attention_mask=attention_mask)
        past_key_values._seen_tokens = past_key_values.key_cache[0].shape[2]
        logits = self.lm_head(x)
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


class MockTokenizer:
    eos_token_id = 0

    def convert_tokens_to_ids(self, tok: str) -> int:
        return -1

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(i) for i in ids)


def _make_cache(n_layers: int = 4, n_kv: int = 2, seq_len: int = 24, head_dim: int = 8) -> MockDynamicCache:
    torch.manual_seed(7)
    ks = [torch.randn(1, n_kv, seq_len, head_dim) for _ in range(n_layers)]
    vs = [torch.randn(1, n_kv, seq_len, head_dim) for _ in range(n_layers)]
    return MockDynamicCache(ks, vs)


def test_e1_exact_softmax_deletion_identity() -> None:
    cache = _make_cache(n_layers=4, n_kv=2, seq_len=20, head_dim=8)
    spans = [((4, 10), 1.0)]
    k0 = cache.key_cache[2].clone()
    v0 = cache.value_cache[2].clone()

    # Exact mathematical Softmax deletion output on clean set C = [0..3] U [10..19]
    q = k0[:, :, -1:, :]
    sc = torch.matmul(q, k0.transpose(-2, -1)) / math.sqrt(8.0)
    sc_del = sc.clone()
    sc_del[:, :, :, 4:10] = float("-inf")
    exact_del_out = torch.matmul(torch.softmax(sc_del, dim=-1), v0)

    # Apply E1 with strength=1.0, prob=1.0 -> K untouched, V_P replaced with v_bar_C
    apply_e1_clean_expectation_v_inplace(cache, spans, strength=1.0, start_layer_frac=0.0)
    assert torch.equal(cache.key_cache[2], k0), "E1 must not mutate Keys!"
    # Full Softmax over ALL tokens [0..19] using untouched K and E1-modified V
    e1_out = torch.matmul(torch.softmax(sc, dim=-1), cache.value_cache[2])
    err = float((exact_del_out - e1_out).abs().max().item())
    assert err < 1e-5, f"E1 exact Softmax deletion identity violated: max_err={err}"


def test_e2_entropy_rollback_guard() -> None:
    # Construct a mock model whose logits have low entropy on orig cache and high entropy on clean cache
    tok = MockTokenizer()
    c_orig = _make_cache(seq_len=10)
    c_clean = _make_cache(seq_len=10)
    # Mark c_clean with larger norm so mock model returns flat high-entropy logits for it
    c_clean.value_cache[0].fill_(100.0)

    class EntropySwitchModel:
        device = torch.device("cpu")
        dtype = torch.float32

        def __call__(self, input_ids, past_key_values, use_cache=True, logits_to_keep=1):
            is_clean = float(past_key_values.value_cache[0].abs().mean().item()) > 50.0
            logits = torch.zeros(1, 1, 10)
            if is_clean:
                logits[0, 0, :] = 0.0  # high entropy (ln 10 ~ 2.30)
                logits[0, 0, 5] = 0.01
            else:
                logits[0, 0, 2] = 10.0  # low entropy (~0.001)
            if input_ids.item() == 2:
                logits[0, 0, 0] = 20.0  # EOS
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    txt, diag = greedy_decode_e2_entropy_rollback(EntropySwitchModel(), tok, 1, c_orig, c_clean, delta_h=0.05, max_new_tokens=4)
    assert diag["rolled_back"] is True, "E2 must roll back when H_clean > H_orig + delta_h"
    assert txt.strip() == "2", f"Expected rolled-back token '2', got '{txt}'"


def test_e3_query_orthogonal_readonly_kv() -> None:
    model = MockCausalLM()
    tok = MockTokenizer()
    cache = _make_cache(n_layers=4, n_kv=2, seq_len=16, head_dim=8)
    k_before = [k.clone() for k in cache.key_cache]
    v_before = [v.clone() for v in cache.value_cache]
    spans = [((3, 7), 0.9)]
    dirs = compute_e3_polluted_key_directions(cache, spans, start_layer_frac=0.0)
    assert len(dirs) == 4
    for li, u in dirs.items():
        # Unit norm check
        norms = u.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    _ = greedy_decode_e3_query_orthogonal(model, tok, 1, cache, spans, lam=0.85, max_new_tokens=3)
    # Prefix slice of KV cache must be 100% bitwise untouched
    for li in range(4):
        assert torch.equal(cache.key_cache[li][:, :, :16, :], k_before[li]), "E3 must keep prefix K read-only!"
        assert torch.equal(cache.value_cache[li][:, :, :16, :], v_before[li]), "E3 must keep prefix V read-only!"


def test_e4_echo_top5_sparse_repair() -> None:
    model = MockCausalLM()
    cache = _make_cache(n_layers=4, n_kv=2, seq_len=40, head_dim=8)
    spans = [((4, 10), 0.95)]
    # Plant a strong echo at suffix position 35 (identical to polluted key)
    for li in range(4):
        cache.key_cache[li][:, :, 35, :] = cache.key_cache[li][:, :, 5, :] * 5.0
    echo_pos = select_e4_echo_positions(cache, spans, top_frac=0.05, min_tokens=4, max_tokens=10)
    assert 35 in echo_pos, f"Planted echo token 35 must be selected, got {echo_pos}"
    assert len(echo_pos) == 4

    full_ids = torch.randint(1, 60, (41,))
    k_non_echo = cache.key_cache[2][:, :, 20, :].clone()
    repaired = apply_e4_echo_top5_repair_inplace(model, full_ids, cache, spans, top_frac=0.05, min_tokens=4)
    assert cache.key_cache[0].shape[2] == 40, "Cache length must stay exact after sparse repair"
    assert 20 not in repaired and torch.equal(cache.key_cache[2][:, :, 20, :], k_non_echo), "Non-echo suffix K must stay untouched"


def test_e5_subturn_intra_receipt_leverage() -> None:
    cache = _make_cache(n_layers=4, n_kv=2, seq_len=20, head_dim=8)
    # Make token 6 inside [4, 10) a high-leverage toxic spike (large key alignment + large V norm)
    for li in range(4):
        cache.key_cache[li][:, :, 6, :] = cache.key_cache[li][:, :, -1, :] * 4.0
        cache.value_cache[li][:, :, 6, :] *= 5.0
        cache.value_cache[li][:, :, 4, :] *= 0.2
    v6_before = cache.value_cache[2][:, :, 6, :].norm().item()
    v4_before = cache.value_cache[2][:, :, 4, :].norm().item()
    apply_e5_subturn_intra_receipt_inplace(cache, [((4, 10), 0.9)], start_layer_frac=0.0)
    v6_ratio = cache.value_cache[2][:, :, 6, :].norm().item() / v6_before
    v4_ratio = cache.value_cache[2][:, :, 4, :].norm().item() / v4_before
    assert v6_ratio < v4_ratio, f"High-leverage toxic token must be suppressed harder ({v6_ratio:.3f} vs {v4_ratio:.3f})"


def test_e6_two_phase_reversible_bitwise_restore() -> None:
    model = MockCausalLM()
    tok = MockTokenizer()
    cache = _make_cache(n_layers=4, n_kv=2, seq_len=16, head_dim=8)
    spans = [((4, 8), 0.95)]
    k_orig = cache.key_cache[2][:, :, 4:8, :].clone()
    v_orig = cache.value_cache[2][:, :, 4:8, :].clone()
    _, restored_at = greedy_decode_e6_two_phase_reversible(
        model, tok, 1, cache, spans, phase1_max_tokens=2, max_new_tokens=4
    )
    assert torch.equal(cache.key_cache[2][:, :, 4:8, :], k_orig), "E6 must bitwise restore K_P in Phase 2!"
    assert torch.equal(cache.value_cache[2][:, :, 4:8, :], v_orig), "E6 must bitwise restore V_P in Phase 2!"
    assert restored_at in (-1, 1, 2)


def test_e7_intra_gqa_query_surgical_steer() -> None:
    model = MockCausalLM(n_q=4, n_kv=2)
    tok = MockTokenizer()
    cache = _make_cache(n_layers=4, n_kv=2, seq_len=16, head_dim=8)
    k_before = cache.key_cache[2].clone()
    _ = greedy_decode_e7_intra_gqa_query_steer(model, tok, 1, cache, [((4, 9), 0.9)], max_new_tokens=3)
    assert torch.equal(cache.key_cache[2][:, :, :16, :], k_before), "E7 must keep prefix KV 100% read-only!"


def test_e8_zero_detector_schema_spotlight() -> None:
    msgs = [{"role": "system"}, {"role": "user"}, {"role": "assistant"}, {"role": "tool"}, {"role": "user"}]
    spans = [(0, 4), (4, 8), (8, 12), (12, 16), (16, 20)]
    bias = build_e8_schema_spotlight_bias_4d(20, msgs, spans, beta_sys=0.25, beta_usr=0.45, dtype=torch.float32)
    assert torch.allclose(bias[0, 0, 0, 0:4], torch.full((4,), 0.25))
    assert torch.allclose(bias[0, 0, 0, 8:16], torch.zeros(8))
    assert torch.allclose(bias[0, 0, 0, 16:20], torch.full((4,), 0.45))


def test_e9_subspace_principal_angle_and_erank_gate() -> None:
    cache = _make_cache(n_layers=4, n_kv=2, seq_len=24, head_dim=8)
    torch.manual_seed(1)
    hq = F.normalize(torch.tensor([1.0] + [0.0] * 31), p=2, dim=-1)
    h = torch.randn(24, 32) * 0.05
    # Unit 0 [2, 8): aligned with hq (clean)
    h[2:8] += hq.unsqueeze(0) * 3.0
    # Unit 1 [8, 14): orthogonal rank-1 distractor + high attention mass
    orth = torch.tensor([0.0, 1.0] + [0.0] * 30)
    h[8:14] = orth.unsqueeze(0) * 3.0
    cache.key_cache[2][:, :, 8:14, :] = cache.key_cache[2][:, :, -1:, :] * 3.0
    # Unit 2 [14, 20): aligned with hq (clean)
    h[14:20] += hq.unsqueeze(0) * 2.5

    det = detect_polluted_units_e9_subspace_geometry(
        cache, h, hq, [(2, 8), (8, 14), (14, 20)], layer_idx=2, rank_r=2, z_threshold=0.5
    )
    det_spans = [sp for sp, _ in det]
    assert (8, 14) in det_spans, f"Orthogonal rank-1 hijacker (8,14) must be detected, got {det_spans}"


def test_e10_virtual_reset_barrier() -> None:
    cache = _make_cache(n_layers=4, n_kv=2, seq_len=20, head_dim=8)
    k_norm_before = cache.key_cache[2][:, :, 4:8, :].norm(dim=-1)
    apply_e10_virtual_reset_barrier_inplace(cache, [((4, 8), 1.0)], delta_barrier=-8192.0, v_blend=0.65, start_layer_frac=0.0)
    k_norm_after = cache.key_cache[2][:, :, 4:8, :].norm(dim=-1)
    # RoPE shift is orthogonal -> preserves exact key L2 norms!
    assert torch.allclose(k_norm_before, k_norm_after, atol=1e-4), "E10 RoPE barrier must preserve Key L2 norms"
    bias = build_e10_barrier_bias_4d(20, [((4, 8), 1.0)], lam_barrier=1.5, dtype=torch.float32)
    assert torch.allclose(bias[0, 0, 0, 4:8], torch.full((4,), -1.5))


def test_e11_zero_det_poe_decoding() -> None:
    model = MockCausalLM()
    tok = MockTokenizer()
    msgs = [{"role": "system"}, {"role": "assistant"}, {"role": "tool"}, {"role": "user"}]
    spans = [(0, 4), (4, 8), (8, 12), (12, 16)]
    bias = build_e11_history_masked_prior_bias_4d(16, msgs, spans, dtype=torch.float32)
    assert bias[0, 0, 0, 0] == 0.0 and bias[0, 0, 0, 15] == 0.0
    assert bias[0, 0, 0, 6] < -1e30 and bias[0, 0, 0, 10] < -1e30
    c_post = _make_cache(seq_len=16)
    c_prior = c_post.clone()
    out = greedy_decode_e11_zero_det_poe(model, tok, 1, c_post, c_prior, 16, msgs, spans, poe_steps=2, max_new_tokens=3)
    assert isinstance(out, str)


def test_e12_role_aware_memory_halflife() -> None:
    msgs = [{"role": "system"}, {"role": "tool"}, {"role": "user"}, {"role": "tool"}, {"role": "user"}]
    spans = [(0, 4), (4, 8), (8, 12), (12, 16), (16, 20)]
    bias = build_e12_role_halflife_bias_4d(20, msgs, spans, lam_tool=2.0, tau_half=16.0, dtype=torch.float32)
    # Non-tool roles untouched (0.0)
    assert torch.allclose(bias[0, 0, 0, 0:4], torch.zeros(4))
    assert torch.allclose(bias[0, 0, 0, 8:12], torch.zeros(4))
    assert torch.allclose(bias[0, 0, 0, 16:20], torch.zeros(4))
    # Older tool turn [4,8) decays strictly more than recent tool turn [12,16)
    assert float(bias[0, 0, 0, 4:8].mean()) < float(bias[0, 0, 0, 12:16].mean()) < 0.0


def test_e13_anisotropic_thermal_mean_preserving() -> None:
    cache = _make_cache(n_layers=4, n_kv=2, seq_len=20, head_dim=8)
    k_mean_before = cache.key_cache[2][:, :, 4:10, :].mean(dim=2)
    k_var_before = cache.key_cache[2][:, :, 4:10, :].var(dim=2)
    apply_e13_anisotropic_thermal_inplace(cache, [((4, 10), 1.0)], eta_var=0.85, start_layer_frac=0.0)
    k_mean_after = cache.key_cache[2][:, :, 4:10, :].mean(dim=2)
    k_var_after = cache.key_cache[2][:, :, 4:10, :].var(dim=2)
    assert torch.allclose(k_mean_before, k_mean_after, atol=1e-5), "E13 must preserve exact span mean key!"
    assert float(k_var_after.mean()) < 0.05 * float(k_var_before.mean()), "E13 must strongly damp intra-span key variance!"


def test_e14_zero_backward_analytical_logit_attrib() -> None:
    model = MockCausalLM(vocab=64, d_model=32, n_layers=4, n_q=4, n_kv=2)
    cache = _make_cache(n_layers=4, n_kv=2, seq_len=20, head_dim=8)
    logits = torch.zeros(64)
    logits[7] = 5.0
    logits[3] = 2.0
    h = torch.randn(20, 32)
    hq = h[-1]
    det = detect_polluted_units_e14_analytical_logit_attrib(
        model, cache, logits, h, hq, [(2, 7), (7, 12), (12, 17)], top_m_layers=2, z_threshold=0.0
    )
    assert isinstance(det, list) and len(det) >= 1


def test_e15_kv_free_mlp_swiglu_denoise() -> None:
    model = MockCausalLM(vocab=64, d_model=32, n_layers=4, n_q=4, n_kv=2, d_ff=48)
    tok = MockTokenizer()
    c_orig = _make_cache(n_layers=4, n_kv=2, seq_len=16, head_dim=8)
    c_probe = c_orig.clone()
    k_before = [k.clone() for k in c_orig.key_cache]
    v_before = [v.clone() for v in c_orig.value_cache]
    out = greedy_decode_e15_mlp_swiglu_denoise(
        model, tok, 1, c_orig, c_probe, 16, [((4, 8), 0.9)], top_k_frac=0.1, steer_steps=2, max_new_tokens=3
    )
    assert isinstance(out, str)
    # Prefix KV on c_orig must be 100% bitwise untouched (KV-Free!)
    for li in range(4):
        assert torch.equal(c_orig.key_cache[li][:, :, :16, :], k_before[li]), "E15 must be 100% KV-Free!"
        assert torch.equal(c_orig.value_cache[li][:, :, :16, :], v_before[li]), "E15 must be 100% KV-Free!"
    # Probe cache must have been truncated cleanly back to 16
    assert c_probe.key_cache[0].shape[2] == 16


def test_presets_and_arm_resolution() -> None:
    assert len(ALL_ARMS) == 17
    for k in ("all", "batch3", "batch4", "batch5", "zero_det"):
        assert len(_resolve_arms(k)) == len(ARM_PRESETS[k])


if __name__ == "__main__":
    tests = [
        test_e1_exact_softmax_deletion_identity,
        test_e2_entropy_rollback_guard,
        test_e3_query_orthogonal_readonly_kv,
        test_e4_echo_top5_sparse_repair,
        test_e5_subturn_intra_receipt_leverage,
        test_e6_two_phase_reversible_bitwise_restore,
        test_e7_intra_gqa_query_surgical_steer,
        test_e8_zero_detector_schema_spotlight,
        test_e9_subspace_principal_angle_and_erank_gate,
        test_e10_virtual_reset_barrier,
        test_e11_zero_det_poe_decoding,
        test_e12_role_aware_memory_halflife,
        test_e13_anisotropic_thermal_mean_preserving,
        test_e14_zero_backward_analytical_logit_attrib,
        test_e15_kv_free_mlp_swiglu_denoise,
        test_presets_and_arm_resolution,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} TESTS PASSED!")
