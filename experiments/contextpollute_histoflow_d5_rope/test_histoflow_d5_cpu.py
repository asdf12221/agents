#!/usr/bin/env python3
"""CPU verification for HistoFlow + Original D5 RoPE (-4096 isometric shift)."""
from __future__ import annotations

import numpy as np
import torch

from run_histoflow_d5_eval import apply_d5_rope_time_shift_inplace, select_d5_spans_from_pvals


def test_d5_isometry_and_selection() -> None:
    torch.manual_seed(42)
    # 4 layers, 2 KV heads, seq_len=16, head_dim=16
    kv = tuple((torch.randn(1, 2, 16, 16), torch.randn(1, 2, 16, 16)) for _ in range(4))
    k_orig = [k.clone() for k, _ in kv]
    v_orig = [v.clone() for _, v in kv]

    apply_d5_rope_time_shift_inplace(
        kv,
        [((2, 6), 1.0), ((8, 12), 0.5)],
        delta_pos=-4096.0,
        rope_theta=1000000.0,
        start_layer_frac=0.25,
    )

    # Layer 0 untouched (< start_layer=1)
    assert torch.allclose(kv[0][0], k_orig[0], atol=1e-6), "Layer 0 should be untouched"
    # Layers 1..3: norms preserved (strict isometry), shifted spans changed, untouched spans unchanged, V untouched
    for li in range(1, 4):
        assert torch.allclose(kv[li][1], v_orig[li], atol=1e-6), "V must be untouched"
        assert torch.allclose(kv[li][0][:, :, :2, :], k_orig[li][:, :, :2, :], atol=1e-6), "Prefix untouched"
        assert torch.allclose(kv[li][0][:, :, 6:8, :], k_orig[li][:, :, 6:8, :], atol=1e-6), "Gap untouched"
        assert not torch.allclose(kv[li][0][:, :, 2:6, :], k_orig[li][:, :, 2:6, :], atol=1e-4), "Shifted span must rotate"
        norm_before = k_orig[li][:, :, 2:6, :].norm(dim=-1)
        norm_after = kv[li][0][:, :, 2:6, :].norm(dim=-1)
        assert torch.allclose(norm_before, norm_after, atol=1e-5), "D5 RoPE must be strictly norm-preserving"

    # Test span selection arms
    spans = [(0, 4), (4, 8), (8, 12)]
    pvals = np.array([0.50, 0.03, 0.08], dtype=np.float32)
    assert select_d5_spans_from_pvals(spans, pvals, "hf_d5_p05") == [((4, 8), 1.0)]
    assert select_d5_spans_from_pvals(spans, pvals, "hf_d5_p10") == [((4, 8), 1.0), ((8, 12), 1.0)]
    assert select_d5_spans_from_pvals(spans, pvals, "hf_d5_top1_p10") == [((4, 8), 1.0)]
    soft = select_d5_spans_from_pvals(spans, pvals, "hf_d5_p35_soft")
    assert len(soft) == 3 and soft[1][1] > soft[2][1] > soft[0][1]

    print("[PASS] test_d5_isometry_and_selection")


if __name__ == "__main__":
    test_d5_isometry_and_selection()
    print("ALL HISTOFLOW + ORIGINAL D5 ROPE CPU TESTS PASSED.")
