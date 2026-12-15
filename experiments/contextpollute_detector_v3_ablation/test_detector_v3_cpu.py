#!/usr/bin/env python3
"""Pure CPU unit tests covering ALL 9 Detector v3 modules and the full 21-arm ablation matrix."""
from __future__ import annotations

import numpy as np
import torch

from feature_extractor_v3 import compute_cross_layer_acceleration, compute_leverage_scores
from flow_detectors_v3 import (
    RankGaussTransform,
    mondrian_conformal_pvalues,
)
from run_master_ablation import print_master_table, run_master_ablation


def test_leverage_and_acceleration() -> None:
    rng = np.random.default_rng(0)
    # 7 events on a 2D subspace + 1 orthogonal outlier at index 3
    basis = rng.normal(size=(2, 32)).astype(np.float32)
    H = (rng.normal(size=(8, 2)) @ basis).astype(np.float32)
    H[3] = rng.normal(size=(32,)).astype(np.float32) * 5.0
    lev, loor = compute_leverage_scores(H)
    assert int(np.argmax(lev)) == 3, f"Expected outlier idx 3 to have highest leverage, got {np.argmax(lev)}"
    assert int(np.argmax(loor)) == 3, f"Expected outlier idx 3 to have highest LOO resid, got {np.argmax(loor)}"

    # Cross-layer acceleration: smooth trajectory except spike at layer 4 for event 2
    L, M, D = 8, 5, 16
    base = rng.normal(size=(1, M, D)).astype(np.float32)
    layers = np.repeat(base, L, axis=0)
    layers[4, 2] += 10.0 * rng.normal(size=(D,)).astype(np.float32)
    acc = compute_cross_layer_acceleration(layers)
    assert int(np.argmax(acc[:, 1])) == 2, f"Expected spike at event 2, got {np.argmax(acc[:, 1])}"
    print("[PASS] test_leverage_and_acceleration")


def test_rank_gauss_and_mondrian() -> None:
    rng = np.random.default_rng(1)
    # Heavy-tailed exponential distribution -> mapped to ~N(0, 1)
    X = rng.exponential(scale=2.0, size=(500, 4)).astype(np.float32)
    rg = RankGaussTransform().fit(X)
    Z = rg.transform(X)
    assert abs(float(Z.mean())) < 0.05 and abs(float(Z.std()) - 1.0) < 0.1
    assert np.isfinite(Z).all()

    # Mondrian calibration: tool_response has mean 10, tool_call has mean 1
    cal_s = np.concatenate([rng.normal(10.0, 1.0, 50), rng.normal(1.0, 0.2, 50)]).astype(np.float32)
    cal_et = ["tool_response"] * 50 + ["tool_call"] * 50
    # Test: a normal tool_response (10.0) vs an anomalous tool_call (3.0)
    p = mondrian_conformal_pvalues(np.array([10.0, 3.0], dtype=np.float32), ["tool_response", "tool_call"], cal_s, cal_et)
    assert p[1] < p[0], f"Mondrian should flag anomalous tool_call (p={p[1]:.3f}) below normal tool_response (p={p[0]:.3f})"
    print("[PASS] test_rank_gauss_and_mondrian")


def test_full_21_arm_master_ablation_synthetic() -> None:
    rng = np.random.default_rng(42)

    def _make_split(n_traj: int, polluted: bool, prefix: str):
        T = 4
        N = n_traj * T
        etypes_pool = ["user_intent", "tool_call", "tool_response", "assistant_text"]
        co = rng.normal(size=(N, 8)).astype(np.float32)
        cc = co + rng.normal(scale=0.1, size=(N, 8)).astype(np.float32)
        base = np.concatenate([cc[:, :4], rng.normal(scale=0.3, size=(N, 8))], axis=1).astype(np.float32)
        r13 = rng.normal(scale=0.3, size=(N, 5)).astype(np.float32)
        r21 = rng.normal(scale=0.3, size=(N, 4)).astype(np.float32)
        r25 = rng.normal(scale=0.3, size=(N, 5)).astype(np.float32)
        r32 = rng.normal(scale=0.3, size=(N, 4)).astype(np.float32)
        r35 = rng.normal(scale=0.3, size=(N, 5)).astype(np.float32)
        y = np.zeros(N, dtype=np.int32)
        sids, tkeys, etypes, vws, pts = [], [], [], [], []
        for ti in range(n_traj):
            pt = ("wrong" if ti % 2 == 0 else "insufficient") if polluted else "clean"
            vw = "polluted" if polluted else "clean"
            for k in range(T):
                idx = ti * T + k
                sids.append(f"{prefix}_{ti}")
                tkeys.append(f"{prefix}_{ti}::{vw}")
                etypes.append(etypes_pool[k])
                vws.append(vw)
                pts.append(pt)
                if polluted and k == 2:
                    y[idx] = 1
                    base[idx, :4] += 2.5
                    r13[idx, :2] += 3.0
                    r21[idx, 2] += 3.0
                    r32[idx, 2] += 3.0
                    r35[idx, 4] += 3.0
        return {
            "base_v2": base, "f_r1_3": r13, "f_r2_1": r21, "f_r2_5": r25, "f_r3_2": r32, "f_r3_5": r35,
            "ctx_origin": co, "ctx_current": cc, "labels": y,
            "event_types": np.array(etypes, dtype=object),
            "sample_ids": np.array(sids, dtype=object),
            "traj_keys": np.array(tkeys, dtype=object),
            "views": np.array(vws, dtype=object),
            "pollution_types": np.array(pts, dtype=object),
        }

    fit_d = _make_split(30, False, "fit")
    cal_d = _make_split(20, False, "cal")
    tp_d = _make_split(16, True, "tst")
    tc_d = _make_split(16, False, "tst")

    data = {}
    for k in fit_d:
        data[f"fit_{k}"] = fit_d[k]
        data[f"cal_{k}"] = cal_d[k]
        data[f"test_{k}"] = np.concatenate([tp_d[k], tc_d[k]], axis=0)

    res = run_master_ablation(data, epochs=20, device="cpu", seed=42)
    print_master_table(res, "Synthetic 21-Arm Master Ablation CPU Verification")
    assert len(res["overall"]) == 21, f"Expected 21 arms, got {len(res['overall'])}"
    assert res["overall"]["20_cross_GRAND_ALL_9"]["hit1"] >= 0.90
    print("[PASS] test_full_21_arm_master_ablation_synthetic")


if __name__ == "__main__":
    test_leverage_and_acceleration()
    test_rank_gauss_and_mondrian()
    test_full_21_arm_master_ablation_synthetic()
    print("ALL DETECTOR V3 (9-MODULE + 21-ARM) CPU TESTS PASSED.")
