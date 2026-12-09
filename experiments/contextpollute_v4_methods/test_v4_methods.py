#!/usr/bin/env python3
"""Unit tests for v4 Method Upgrades (Bipolar, Head-Calibrated, Subspace-Projected Soft-V)."""

import torch
import fit_v4_method_artifacts as fitv4
import run_v4_methods_eval as evalv4


def test_head_and_subspace_calibration():
    torch.manual_seed(0)
    # 20 samples, 4 layers, 2 kv_heads, head_dim=16
    v_diffs = torch.randn(20, 4, 2, 16)
    # Make head 1 strongly directional (high SNR) and head 0 zero-mean noise
    v_diffs[:, :, 1, 0] += 5.0
    hw, basis = fitv4.fit_head_and_subspace_calibration(v_diffs, rank=4)
    assert hw.shape == (4, 2)
    assert basis.shape == (4, 2, 16, 4)
    # Head 1 must score higher than Head 0
    assert (hw[:, 1] > hw[:, 0]).all()
    # Basis columns must be orthonormal: U^T U = I_4
    gram = basis[2, 1].T @ basis[2, 1]
    assert torch.allclose(gram, torch.eye(4), atol=1e-5)


def test_bipolar_soft_v():
    cache = tuple((torch.ones(1, 2, 12, 8), torch.ones(1, 2, 12, 8)) for _ in range(4))
    evalv4.apply_bipolar_soft_v_inplace(
        cache,
        polluted_spans=[((2, 5), 0.9)],
        clean_spans=[((6, 9), 0.1)],
        gamma_suppress=0.85,
        gamma_boost=0.20,
        start_layer_frac=0.25,
    )
    # Layer 0 untouched
    assert torch.allclose(cache[0][1], torch.ones_like(cache[0][1]))
    # Layer 2: polluted suppressed (< 1), clean boosted (> 1), neutral unchanged (== 1)
    v2 = cache[2][1]
    assert torch.allclose(v2[:, :, 2:5, :], torch.full_like(v2[:, :, 2:5, :], 1.0 - 0.85 * 0.9))
    assert torch.allclose(v2[:, :, 6:9, :], torch.full_like(v2[:, :, 6:9, :], 1.0 + 0.20 * 0.9))
    assert torch.allclose(v2[:, :, 9:12, :], torch.ones_like(v2[:, :, 9:12, :]))


def test_head_calibrated_soft_v():
    cache = tuple((torch.ones(1, 2, 10, 8), torch.ones(1, 2, 10, 8)) for _ in range(4))
    hw = torch.tensor([[0.0, 1.0]] * 4, dtype=torch.float32)
    evalv4.apply_head_calibrated_soft_v_inplace(
        cache,
        polluted_spans=[((2, 6), 0.8)],
        head_weights=hw,
        gamma_suppress=0.95,
        start_layer_frac=0.25,
    )
    # Head 0 (weight=0.0) completely untouched; Head 1 (weight=1.0) suppressed
    v2 = cache[2][1]
    assert torch.allclose(v2[:, 0, 2:6, :], torch.ones_like(v2[:, 0, 2:6, :]))
    assert torch.allclose(v2[:, 1, 2:6, :], torch.full_like(v2[:, 1, 2:6, :], 1.0 - 0.95 * 0.8))


def test_subspace_soft_v_orthogonality():
    torch.manual_seed(1)
    # Basis U = first 2 standard basis vectors e_0, e_1 in R^8
    u = torch.zeros(4, 2, 8, 2)
    u[:, :, 0, 0] = 1.0
    u[:, :, 1, 1] = 1.0

    v_init = torch.ones(1, 2, 10, 8)
    cache = tuple((torch.ones(1, 2, 10, 8), v_init.clone()) for _ in range(4))
    evalv4.apply_subspace_soft_v_inplace(
        cache,
        polluted_spans=[((3, 7), 1.0)],
        subspace_basis=u,
        gamma_subspace=0.90,
        gamma_residual=0.0,
        start_layer_frac=0.25,
    )
    v2 = cache[2][1]
    # Dims 0..1 (in pollution subspace) reduced to 0.10; dims 2..7 (orthogonal skeleton) 100% preserved!
    assert torch.allclose(v2[:, :, 3:7, :2], torch.full((1, 2, 4, 2), 0.10), atol=1e-5)
    assert torch.allclose(v2[:, :, 3:7, 2:], torch.ones((1, 2, 4, 6)), atol=1e-5)


if __name__ == "__main__":
    test_head_and_subspace_calibration()
    test_bipolar_soft_v()
    test_head_calibrated_soft_v()
    test_subspace_soft_v_orthogonality()
    print("ALL 4 V4 METHOD UPGRADE UNIT TESTS PASSED!")
