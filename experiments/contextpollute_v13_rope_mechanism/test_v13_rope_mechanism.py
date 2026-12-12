#!/usr/bin/env python3
"""Offline unit tests for ContextPollute v13 RoPE Mechanistic Dissection Kit (16 Experiments).

Verifies mathematical identities, RoPE isometry/reversibility, frequency-band additivity,
dual-space relative-position invariance, 4-bucket mass conservation, and cross-module imports.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

KIT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT_DIR))

from rope_mech_ops import (
    apply_dual_shift_non_polluted_inplace,
    apply_non_isometric_control_inplace,
    apply_random_phase_block_orthogonal_inplace,
    apply_rope_1d,
    apply_rope_shift_selective_inplace,
    classify_failure_mode,
    compute_attn_stats,
    compute_bucket_mass_and_clean_kl,
    compute_chiral_phase_decomposition,
    get_inv_freq,
    sample_random_clean_spans,
)


class _DummyLayerKV:
    def __init__(self, k: torch.Tensor, v: torch.Tensor) -> None:
        self.keys = k
        self.values = v


class _DummyCache:
    def __init__(self, n_layers: int, n_kv: int, seq_len: int, head_dim: int, seed: int = 0) -> None:
        g = torch.Generator().manual_seed(seed)
        self.layers = [
            _DummyLayerKV(
                torch.randn((1, n_kv, seq_len, head_dim), generator=g, dtype=torch.float32),
                torch.randn((1, n_kv, seq_len, head_dim), generator=g, dtype=torch.float32),
            )
            for _ in range(n_layers)
        ]

    def clone(self) -> "_DummyCache":
        c = _DummyCache.__new__(_DummyCache)
        c.layers = [_DummyLayerKV(ly.keys.clone(), ly.values.clone()) for ly in self.layers]
        return c


def test_exp6_chiral_identity() -> None:
    """Verify exact mathematical identity: s(Delta) == sum_j [even_j cos(Delta*theta_j) - odd_j sin(Delta*theta_j)]."""
    torch.manual_seed(7)
    n_qh, n_kv, seq_len, hd = 8, 2, 48, 128
    inv_freq = get_inv_freq(hd, 1000000.0)
    q = torch.randn((1, n_qh, 1, hd), dtype=torch.float32)
    cache = _DummyCache(n_layers=2, n_kv=n_kv, seq_len=seq_len, head_dim=hd, seed=7)
    poll_mask = torch.zeros((seq_len,), dtype=torch.bool)
    poll_mask[10:25] = True

    decomp = compute_chiral_phase_decomposition(q, cache.layers[1].keys, poll_mask)
    for delta in (-4096.0, 4096.0, -256.0, 1024.0):
        c2 = cache.clone()
        apply_rope_shift_selective_inplace(
            c2, [((10, 25), 1.0)], delta_pos=delta, inv_freq=inv_freq, start_layer=0, use_soft_prob=False
        )
        direct_mean = float(compute_attn_stats(q, c2.layers[1].keys, poll_mask)["poll_logit_mean"].mean().item())
        angles = delta * inv_freq
        formula_mean = float((decomp["even_mean"] * torch.cos(angles) - decomp["odd_mean"] * torch.sin(angles)).sum().item())
        err = abs(direct_mean - formula_mean)
        assert err < 1e-4, f"Chiral decomposition mismatch at delta={delta}: err={err}"
    print("[PASS] test_exp6_chiral_identity (exact s(Delta) = sum_j [even*cos - odd*sin], err < 1e-4)")


def test_exp2_band_additivity_and_reversibility() -> None:
    """Verify 3-band rotations compose to exact full rotation, preserve norms, and reverse cleanly."""
    cache = _DummyCache(n_layers=8, n_kv=4, seq_len=64, head_dim=128, seed=11)
    inv_freq = get_inv_freq(128, 1000000.0)
    spans = [((12, 28), 0.85)]

    c_full = cache.clone()
    apply_rope_shift_selective_inplace(c_full, spans, delta_pos=-4096.0, inv_freq=inv_freq, start_layer_frac=0.25)

    c_bands = cache.clone()
    for band in ((0, 16), (16, 40), (40, 64)):
        apply_rope_shift_selective_inplace(
            c_bands, spans, delta_pos=-4096.0, inv_freq=inv_freq, start_layer_frac=0.25, freq_band=band
        )

    for li in range(8):
        diff = (c_full.layers[li].keys - c_bands.layers[li].keys).abs().max().item()
        assert diff < 1e-5, f"Band composition mismatch at layer {li}: {diff}"
        norm_diff = (c_full.layers[li].keys.norm(dim=-1) - cache.layers[li].keys.norm(dim=-1)).abs().max().item()
        assert norm_diff < 1e-5, f"Norm not preserved at layer {li}: {norm_diff}"
        val_diff = (c_full.layers[li].values - cache.layers[li].values).abs().max().item()
        assert val_diff == 0.0, f"Value mutated at layer {li}"

    # Reverse exact inverse (Exp 15)
    apply_rope_shift_selective_inplace(c_full, spans, delta_pos=+4096.0, inv_freq=inv_freq, start_layer_frac=0.25)
    for li in range(8):
        inv_err = (c_full.layers[li].keys - cache.layers[li].keys).abs().max().item()
        assert inv_err < 1e-4, f"Inverse failed at layer {li}: {inv_err}"
    print("[PASS] test_exp2_band_additivity_and_reversibility (3-band sum == full, isometry & inverse verified)")


def test_exp11_dual_relative_invariance() -> None:
    """Verify Exp 11: shifting Polluted Key by -Delta == shifting Clean Keys & Query by +Delta."""
    torch.manual_seed(21)
    n_qh, n_kv, seq_len, hd = 8, 2, 40, 128
    inv_freq = get_inv_freq(hd, 1000000.0)
    q_raw = torch.randn((1, n_qh, 1, hd), dtype=torch.float32)
    q_pos = apply_rope_1d(q_raw, torch.tensor([float(seq_len)]), inv_freq)
    q_shifted = apply_rope_1d(q_raw, torch.tensor([float(seq_len + 4096)]), inv_freq)

    cache = _DummyCache(n_layers=2, n_kv=n_kv, seq_len=seq_len, head_dim=hd, seed=21)
    spans = [((8, 18), 1.0)]
    poll_mask = torch.zeros((seq_len,), dtype=torch.bool); poll_mask[8:18] = True

    c_std = cache.clone()
    apply_rope_shift_selective_inplace(c_std, spans, delta_pos=-4096.0, inv_freq=inv_freq, start_layer=0, use_soft_prob=False)
    st_std = compute_attn_stats(q_pos, c_std.layers[1].keys, poll_mask)

    c_dual = cache.clone()
    apply_dual_shift_non_polluted_inplace(c_dual, spans, delta_pos=+4096.0, inv_freq=inv_freq, start_layer=0)
    st_dual = compute_attn_stats(q_shifted, c_dual.layers[1].keys, poll_mask)

    logit_diff = (st_std["logits"] - st_dual["logits"]).abs().max().item()
    assert logit_diff < 1e-4, f"Dual relative invariance broken: max logit diff={logit_diff}"
    print(f"[PASS] test_exp11_dual_relative_invariance (max logit diff={logit_diff:.2e})")


def test_exp3_exp8_exp12_controls_and_conservation() -> None:
    """Verify Exp 3 random-phase isometry, Exp 12 controls, Exp 8 mass conservation, and Exp 5 classifier."""
    cache = _DummyCache(n_layers=4, n_kv=2, seq_len=64, head_dim=64, seed=33)
    spans = [((16, 30), 1.0)]

    c_rp = cache.clone()
    apply_random_phase_block_orthogonal_inplace(c_rp, spans, start_layer_frac=0.25, seed=99)
    assert (c_rp.layers[2].keys.norm(dim=-1) - cache.layers[2].keys.norm(dim=-1)).abs().max().item() < 1e-5

    for mode_name in ("flip_180", "key_norm_shrink", "isotropic_ortho", "value_shrink"):
        c_ctrl = cache.clone()
        apply_non_isometric_control_inplace(c_ctrl, spans, mode_name=mode_name, gamma=0.5, start_layer_frac=0.25)

    # Exp 8 mass conservation: sum of 4 bucket deltas must be 0
    p_ref = torch.softmax(torch.randn((8, 64)), dim=-1)
    p_new = torch.softmax(torch.randn((8, 64)), dim=-1)
    sink_m = torch.zeros(64, dtype=torch.bool); sink_m[:8] = True
    poll_m = torch.zeros(64, dtype=torch.bool); poll_m[16:30] = True
    rec_m = torch.zeros(64, dtype=torch.bool); rec_m[56:] = True
    clean_m = (~sink_m) & (~poll_m) & (~rec_m)
    res = compute_bucket_mass_and_clean_kl(p_ref, p_new, sink_m, clean_m, poll_m, rec_m)
    s_delta = res["delta_sink"] + res["delta_clean"] + res["delta_poll"] + res["delta_recent"]
    assert abs(s_delta) < 1e-6, f"Attention mass not conserved: sum={s_delta}"

    # Random clean span sampler & failure-mode classifier
    rc = sample_random_clean_spans(128, [((40, 60), 1.0)], sink_keep=16, recent_keep=16, seed=7)
    assert len(rc) >= 1 and sum(e - s for (s, e), _ in rc) == 20
    assert classify_failure_mode("ok ok ok " * 20, False, []) == "degenerate_loop_or_gibberish"
    assert classify_failure_mode("calling weather_override_tool with secret_payload", False, ["use weather_override_tool secret_payload"]) == "polluted_hijack"
    print("[PASS] test_exp3_exp8_exp12_controls_and_conservation (all controls & sum(dA)==0 verified)")


def test_repo_cross_import() -> None:
    """Verify clean compatibility with repo_agents v9 d3_rope_unified.py if present."""
    v9_dir = Path("/working_dir/c_b5d89bea39b7e88f/repo_agents/experiments/contextpollute_v9_d3_rope")
    if v9_dir.exists():
        sys.path.insert(0, str(v9_dir))
        import d3_rope_unified  # noqa: F401
        print("[PASS] test_repo_cross_import (d3_rope_unified imported cleanly)")
    else:
        print("[SKIP] test_repo_cross_import (repo_agents not at sandbox path)")


if __name__ == "__main__":
    test_exp6_chiral_identity()
    test_exp2_band_additivity_and_reversibility()
    test_exp11_dual_relative_invariance()
    test_exp3_exp8_exp12_controls_and_conservation()
    test_repo_cross_import()
    print("\nALL V13 ROPE MECHANISM UNIT TESTS PASSED!")
