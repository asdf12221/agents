#!/usr/bin/env python3
"""CPU Unit Tests for HistoFlow v4-Slim."""
from __future__ import annotations

import ast
from pathlib import Path
import numpy as np

from flow_v4_slim import HistoFlowV4Slim, leave_one_out_median
from run_v4_slim import run_v4_slim


def test_loo_median_no_self_leakage() -> None:
    # Event 0 has a massive outlier (100.0); events 1..4 are clean (~0.0).
    # Leave-one-out median for events 1..4 must remain 0.0 (uncontaminated by event 0)!
    b = np.array([[100.0, 100.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    tk = ["t0"] * 5
    med = leave_one_out_median(b, tk)
    assert np.allclose(med[0], [0.0, 0.0]), f"Outlier's peer median wrong: {med[0]}"
    assert np.allclose(med[1:], 0.0), f"Clean peers contaminated by outlier: {med[1:]}"
    print("[PASS] Leave-one-out peer median verified (bidirectional & outlier-robust).")


def test_end_to_end_v3_cache_and_detection() -> None:
    rng = np.random.default_rng(7)
    d_base, d_r13, d_r35, d_c = 42, 11, 5, 8
    n_tr_t, n_cal_t, n_te_t, ev_per_t = 30, 15, 25, 6

    def _gen_clean(n_t: int, prefix: str):
        n = n_t * ev_per_t
        base = rng.normal(0.0, 1.0, size=(n, d_base)).astype(np.float32)
        r13 = rng.normal(0.0, 1.0, size=(n, d_r13)).astype(np.float32)
        r35 = rng.normal(0.0, 1.0, size=(n, d_r35)).astype(np.float32)
        cc = rng.normal(0.0, 1.0, size=(n, d_c)).astype(np.float32)
        tk = [f"{prefix}_{i // ev_per_t}" for i in range(n)]
        return base, r13, r35, cc, tk

    tr_b, tr_13, tr_35, tr_c, tr_tk = _gen_clean(n_tr_t, "tr")
    cal_b, cal_13, cal_35, cal_c, cal_tk = _gen_clean(n_cal_t, "cal")
    te_bc, te_13c, te_35c, te_cc, te_tkc = _gen_clean(n_te_t, "tec")

    # Polluted test trajectories: inject shift on 1 event per trajectory in dyn_v2 (cols 14:26)
    te_bp, te_13p, te_35p, te_cp = te_bc.copy(), te_13c.copy(), te_35c.copy(), te_cc.copy()
    te_tkp = [f"tep_{i // ev_per_t}" for i in range(len(te_bp))]
    y_poll = np.zeros(len(te_bp), dtype=np.int32)
    for t in range(n_te_t):
        bad = t * ev_per_t + (t % ev_per_t)
        te_bp[bad, 14:26] += 3.5
        te_35p[bad] += 3.0
        y_poll[bad] = 1

    cache = {
        "tr_base_v2": tr_b, "tr_f_r1_3": tr_13, "tr_f_r3_5": tr_35, "tr_ctx_current": tr_c,
        "tr_traj_keys": np.array(tr_tk),
        "cal_base_v2": cal_b, "cal_f_r1_3": cal_13, "cal_f_r3_5": cal_35, "cal_ctx_current": cal_c,
        "cal_traj_keys": np.array(cal_tk),
        "te_base_v2": np.concatenate([te_bc, te_bp], axis=0),
        "te_f_r1_3": np.concatenate([te_13c, te_13p], axis=0),
        "te_f_r3_5": np.concatenate([te_35c, te_35p], axis=0),
        "te_ctx_current": np.concatenate([te_cc, te_cp], axis=0),
        "te_traj_keys": np.array(te_tkc + te_tkp),
        "te_labels": np.concatenate([np.zeros(len(te_bc), dtype=np.int32), y_poll]),
        "te_sample_ids": np.array([f"s_{i // ev_per_t}" for i in range(len(te_bc))] * 2),
        "te_views": np.array(["clean"] * len(te_bc) + ["polluted"] * len(te_bp)),
        "te_pollution_types": np.array(["clean"] * len(te_bc) + ["wrong"] * len(te_bp)),
    }

    res = run_v4_slim(cache, include_d5=False, epochs=30, seed=42, device="cpu")
    ov = res["overall"]["D4_28d_whitebox_phys__single_peer_t70"]
    assert ov["event_auroc"] > 0.95 and ov["hit1"] > 0.90, f"Unexpectedly low score: {ov}"
    print(f"[PASS] End-to-end v3 cache verified (D4 EvAUC={ov['event_auroc']:.3f}, Hit@1={ov['hit1']:.3f}).")


def test_ast() -> None:
    for p in Path(__file__).parent.glob("*.py"):
        ast.parse(p.read_text(encoding="utf-8"))
    print("[PASS] AST syntax check verified.")


if __name__ == "__main__":
    test_ast()
    test_loo_median_no_self_leakage()
    test_end_to_end_v3_cache_and_detection()
    print("ALL TESTS PASSED.")
