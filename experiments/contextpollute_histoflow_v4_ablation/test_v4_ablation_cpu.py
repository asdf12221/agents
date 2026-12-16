#!/usr/bin/env python3
"""CPU verification tests for HistoFlow v4 (12-Arm Grand Synthesis Ablation)."""
from __future__ import annotations

import numpy as np
import torch

from flow_v4_models import FlowBlockV4, _CausalSeqContextNet
from run_v4_ablation import print_table, run_12_arm_v4_ablation


def test_strict_causality() -> None:
    torch.manual_seed(0)
    net = _CausalSeqContextNet(in_dim=10, d_model=16, n_heads=4)
    net.eval()
    x1 = torch.randn(2, 6, 10)
    x2 = x1.clone()
    x2[:, 4:, :] += 50.0  # mutate future positions t=4, 5
    m = torch.ones(2, 6, dtype=torch.bool)
    with torch.no_grad():
        h1 = net.forward_trajectories(x1, m)
        h2 = net.forward_trajectories(x2, m)
    diff_past = float((h1[:, :5, :] - h2[:, :5, :]).abs().max().item())
    assert diff_past < 1e-5, f"Causal leakage detected! max diff={diff_past}"
    diff_future = float((h1[:, 5, :] - h2[:, 5, :]).abs().max().item())
    assert diff_future > 1e-3, "Expected position 5 to react to change at position 4"
    print("[PASS] test_strict_causality")


def test_copula_cnf_ood_separation() -> None:
    rng = np.random.default_rng(7)
    n_tr, d, c_d = 160, 8, 6
    b_tr = rng.standard_t(df=3, size=(n_tr, d)).astype(np.float32)  # heavy-tailed clean
    co_tr = rng.normal(0, 1, size=(n_tr, c_d)).astype(np.float32)
    cc_tr = co_tr + rng.normal(0, 0.1, size=(n_tr, c_d)).astype(np.float32)
    tk_tr = [f"tr_{i // 5}" for i in range(n_tr)]

    blk = FlowBlockV4(d, c_d, use_copula=True, use_causal_seq=False, epochs=25, seed=7, device="cpu")
    blk.fit(b_tr, co_tr, cc_tr, tk_tr)

    b_in = rng.standard_t(df=3, size=(20, d)).astype(np.float32)
    b_ood = (rng.normal(0, 1, size=(20, d)) + 4.0).astype(np.float32)
    co_t = rng.normal(0, 1, size=(20, c_d)).astype(np.float32)
    tk_t = [f"te_{i // 5}" for i in range(20)]

    nll_in = blk.score_dual_exact_nll(b_in, co_t, co_t, tk_t, n_steps=4)
    nll_ood = blk.score_dual_exact_nll(b_ood, co_t, co_t, tk_t, n_steps=4)
    assert np.all(np.isfinite(nll_in)) and np.all(np.isfinite(nll_ood))
    assert float(nll_ood.mean()) > float(nll_in.mean()), f"Expected OOD NLL > ID NLL ({nll_ood.mean()} vs {nll_in.mean()})"
    print(f"[PASS] test_copula_cnf_ood_separation (ID={nll_in.mean():.2f}, OOD={nll_ood.mean():.2f})")


def _make_synthetic_v3_cache(seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)

    def _gen(n_traj: int, polluted: bool, prefix: str) -> dict:
        rows_base, rows_r13, rows_r21, rows_r25, rows_r32, rows_r35 = [], [], [], [], [], []
        rows_co, rows_cc, labels, sids, tks, views, ptypes = [], [], [], [], [], [], []
        for ti in range(n_traj):
            n_ev = 5
            pol_idx = int(rng.integers(1, n_ev)) if polluted else -1
            pt = "wrong" if (ti % 2 == 0) else "insufficient"
            for ei in range(n_ev):
                is_pol = int(ei == pol_idx)
                shift = 3.2 if is_pol else 0.0
                rows_base.append(rng.normal(shift * 0.6, 1.0, size=(42,)).astype(np.float32))
                rows_r13.append(rng.normal(shift, 1.0, size=(11,)).astype(np.float32))
                rows_r21.append(rng.normal(shift * 0.4, 1.0, size=(4,)).astype(np.float32))
                rows_r25.append(rng.normal(shift * 0.4, 1.0, size=(5,)).astype(np.float32))
                rows_r32.append(rng.normal(shift * 0.4, 1.0, size=(4,)).astype(np.float32))
                rows_r35.append(rng.normal(shift, 1.0, size=(5,)).astype(np.float32))
                rows_co.append(rng.normal(0.0, 1.0, size=(12,)).astype(np.float32))
                rows_cc.append(rng.normal(0.0, 1.0, size=(12,)).astype(np.float32))
                labels.append(is_pol)
                sids.append(f"{prefix}_s{ti}")
                tks.append(f"{prefix}_s{ti}::{'polluted' if polluted else 'clean'}")
                views.append("polluted" if polluted else "clean")
                ptypes.append(pt)
        return {
            f"{prefix}_base_v2": np.stack(rows_base),
            f"{prefix}_f_r1_3": np.stack(rows_r13),
            f"{prefix}_f_r2_1": np.stack(rows_r21),
            f"{prefix}_f_r2_5": np.stack(rows_r25),
            f"{prefix}_f_r3_2": np.stack(rows_r32),
            f"{prefix}_f_r3_5": np.stack(rows_r35),
            f"{prefix}_ctx_origin": np.stack(rows_co),
            f"{prefix}_ctx_current": np.stack(rows_cc),
            f"{prefix}_labels": np.array(labels, dtype=np.int32),
            f"{prefix}_sample_ids": np.array(sids, dtype=object),
            f"{prefix}_traj_keys": np.array(tks, dtype=object),
            f"{prefix}_views": np.array(views, dtype=object),
            f"{prefix}_pollution_types": np.array(ptypes, dtype=object),
        }

    cache = {}
    cache.update(_gen(24, False, "tr"))
    cache.update(_gen(10, False, "cal"))
    te_c = _gen(12, False, "te_c")
    te_p = _gen(12, True, "te_p")
    for suf in [
        "base_v2", "f_r1_3", "f_r2_1", "f_r2_5", "f_r3_2", "f_r3_5",
        "ctx_origin", "ctx_current", "labels", "sample_ids", "traj_keys", "views", "pollution_types",
    ]:
        cache[f"te_{suf}"] = np.concatenate([te_c[f"te_c_{suf}"], te_p[f"te_p_{suf}"]], axis=0)
    return cache


def test_full_12_arm_synthetic() -> None:
    cache = _make_synthetic_v3_cache()
    res = run_12_arm_v4_ablation(cache, epochs=12, n_steps=4, seed=42, device="cpu")
    assert len(res["overall"]) == 12, f"Expected 12 arms, got {len(res['overall'])}"
    print_table(res, "Synthetic 12-Arm HistoFlow v4 CPU Verification")
    for arm, m in res["overall"].items():
        for k, v in m.items():
            assert np.isfinite(v), f"Non-finite metric {k} in {arm}: {v}"
    print("[PASS] test_full_12_arm_synthetic")


if __name__ == "__main__":
    test_strict_causality()
    test_copula_cnf_ood_separation()
    test_full_12_arm_synthetic()
    print("ALL HISTOFLOW V4 (12-ARM) CPU TESTS PASSED.")
