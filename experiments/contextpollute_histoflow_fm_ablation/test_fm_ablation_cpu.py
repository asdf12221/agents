#!/usr/bin/env python3
"""Pure CPU unit tests for Flow Matching Math Upgrades (Near-Data A, Factorized B1, Exact CNF B2)."""
from __future__ import annotations

import numpy as np
import torch

from flow_fm_ablation_models import (
    DualTemporalGeneralFlow,
    GeneralFlowCAD,
    conformal_pvalues,
    fisher_conformal_fusion,
)
from run_fm_ablation import print_ablation_table, run_ablation_suite


def test_exact_divergence_matches_finite_diff() -> None:
    torch.manual_seed(0)
    det = GeneralFlowCAD(behavior_dim=4, context_dim=3, activation="silu", device="cpu")
    det.model.eval()
    y = torch.randn(5, 4)
    c = torch.randn(5, 3)
    with torch.no_grad():
        c_emb = det.model.encode_ctx(c)
    v, div = det._vel_and_exact_div(y, c_emb, t_val=0.6)

    # Central finite difference check
    eps = 1e-4
    fd_div = torch.zeros(5)
    t_tensor = torch.full((5, 1), 0.6)
    with torch.no_grad():
        for j in range(4):
            yp = y.clone()
            ym = y.clone()
            yp[:, j] += eps
            ym[:, j] -= eps
            vp = det.model.forward_with_ctx_emb(yp, c_emb, t_tensor)
            vm = det.model.forward_with_ctx_emb(ym, c_emb, t_tensor)
            fd_div += (vp[:, j] - vm[:, j]) / (2.0 * eps)

    assert torch.allclose(div, fd_div, atol=1e-3), f"Divergence mismatch: max err={(div - fd_div).abs().max().item()}"
    print("[PASS] test_exact_divergence_matches_finite_diff")


def test_exact_cnf_nll_and_near_data_detect_outliers() -> None:
    rng = np.random.default_rng(7)
    n_fit, n_test = 300, 60
    c_fit = rng.normal(size=(n_fit, 4)).astype(np.float32)
    b_fit = (c_fit[:, :3] * 1.5 + rng.normal(scale=0.15, size=(n_fit, 3))).astype(np.float32)

    c_tst = rng.normal(size=(n_test, 4)).astype(np.float32)
    b_in = (c_tst[:30, :3] * 1.5 + rng.normal(scale=0.15, size=(30, 3))).astype(np.float32)
    b_out = (c_tst[30:, :3] * 1.5 + 3.0).astype(np.float32)
    b_tst = np.concatenate([b_in, b_out], axis=0)

    det = GeneralFlowCAD(behavior_dim=3, context_dim=4, activation="silu", epochs=60, seed=7, device="cpu")
    det.fit(b_fit, c_fit)

    res_near = det.score_residual(b_tst, c_tst, t_min=0.50, t_max=0.95)
    nll_exact = det.score_exact_nll(b_tst, c_tst, n_steps=6)

    assert res_near[30:].mean() > res_near[:30].mean() * 2.0, "Near-data residual failed to separate outliers"
    assert nll_exact[30:].mean() > nll_exact[:30].mean() + 2.0, "Exact CNF NLL failed to separate outliers"
    print(f"[PASS] test_exact_cnf_nll_and_near_data_detect_outliers (in_nll={nll_exact[:30].mean():.2f}, out_nll={nll_exact[30:].mean():.2f})")


def test_end_to_end_ablation_suite_synthetic() -> None:
    rng = np.random.default_rng(12)
    b_dim, dyn_end, c_dim = 10, 6, 5
    n_fit, n_cal, n_tst = 120, 40, 80

    def _gen(n: int, polluted: bool):
        co = rng.normal(size=(n, c_dim)).astype(np.float32)
        cc = co + rng.normal(scale=0.1, size=(n, c_dim)).astype(np.float32)
        b_dyn = np.concatenate([cc[:, :4], rng.normal(scale=0.2, size=(n, 2))], axis=1).astype(np.float32)
        b_sem = rng.normal(scale=1.0, size=(n, b_dim - dyn_end)).astype(np.float32)
        b = np.concatenate([b_dyn, b_sem], axis=1)
        y = np.zeros(n, dtype=np.int32)
        if polluted:
            # Inject anomaly only in dynamics block on 1 of every 4 events
            for i in range(0, n, 4):
                b[i, :4] += 3.5
                y[i] = 1
        return b, co, cc, y

    bf, cof, ccf, _ = _gen(n_fit, False)
    bc, coc, ccc, _ = _gen(n_cal, False)
    bp, cop, ccp, yp = _gen(n_tst // 2, True)
    bn, con, ccn, yn = _gen(n_tst // 2, False)

    sids = [f"s{i // 4}" for i in range(n_tst // 2)] + [f"s{i // 4}" for i in range(n_tst // 2)]
    vws = ["polluted"] * (n_tst // 2) + ["clean"] * (n_tst // 2)
    pts = ["wrong" if (i // 4) % 2 == 0 else "insufficient" for i in range(n_tst // 2)] + ["clean"] * (n_tst // 2)

    data = {
        "fit_behavior": bf, "fit_ctx_origin": cof, "fit_ctx_current": ccf,
        "cal_behavior": bc, "cal_ctx_origin": coc, "cal_ctx_current": ccc,
        "test_behavior": np.concatenate([bp, bn], axis=0),
        "test_ctx_origin": np.concatenate([cop, con], axis=0),
        "test_ctx_current": np.concatenate([ccp, ccn], axis=0),
        "test_labels": np.concatenate([yp, yn], axis=0),
        "test_sample_ids": np.array(sids, dtype=object),
        "test_views": np.array(vws, dtype=object),
        "test_pollution_types": np.array(pts, dtype=object),
    }

    res = run_ablation_suite(data, dyn_end=dyn_end, epochs=30, ode_steps=4, device="cpu", seed=12)
    print_ablation_table(res, "Synthetic CPU Verification")
    assert res["overall"]["5_AB1_fact_near_t50"]["event_auroc"] > 0.90
    assert res["overall"]["6_B1B2_fact_exact_cnf"]["event_auroc"] > 0.90
    print("[PASS] test_end_to_end_ablation_suite_synthetic")


if __name__ == "__main__":
    test_exact_divergence_matches_finite_diff()
    test_exact_cnf_nll_and_near_data_detect_outliers()
    test_end_to_end_ablation_suite_synthetic()
    print("ALL FLOW MATCHING ABLATION CPU TESTS PASSED.")
