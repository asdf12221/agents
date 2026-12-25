#!/usr/bin/env python3
"""CPU verification + domain-shift stress test for HistoFlow v4-Slim v2."""
from __future__ import annotations

import numpy as np

from flow_v4_slim import HistoFlowV4SlimV2
from run_v4_slim import evaluate_scores, run_v4_slim_v2
from run_v4_slim_transfer import run_transfer_v2


def _make_synthetic_cache(
    n_fit: int = 80,
    n_cal: int = 40,
    n_test: int = 60,
    events_per_traj: int = 6,
    domain_shift: float = 0.0,
    seed: int = 7,
):
    rng = np.random.default_rng(seed)

    def _gen_split(n_trajs: int, paired: bool, pfx: str):
        base_v2, r13, r35, ctx = [], [], [], []
        labels, tks, sids, views, ptypes = [], [], [], [], []
        for t in range(n_trajs):
            sid = f"{pfx}_s{t}"
            traj_offset = rng.normal(domain_shift, 0.4, size=(1, 31)).astype(np.float32)
            for view in (("clean", "polluted") if paired else ("clean",)):
                tk = f"{sid}__{view}"
                b = rng.normal(0.0, 0.45, size=(events_per_traj, 31)).astype(np.float32) + traj_offset
                f1 = rng.normal(domain_shift * 0.5, 0.45, size=(events_per_traj, 8)).astype(np.float32)
                f2 = rng.normal(domain_shift * 0.5, 0.45, size=(events_per_traj, 8)).astype(np.float32)
                c = rng.normal(domain_shift, 0.5, size=(events_per_traj, 6)).astype(np.float32)
                y = np.zeros(events_per_traj, dtype=np.int32)
                if view == "polluted":
                    p_idx = int(rng.integers(0, events_per_traj))
                    b[p_idx, 14:20] += 3.5
                    y[p_idx] = 1
                base_v2.append(b)
                r13.append(f1)
                r35.append(f2)
                ctx.append(c)
                labels.append(y)
                tks.extend([tk] * events_per_traj)
                sids.extend([sid] * events_per_traj)
                views.extend([view] * events_per_traj)
                ptypes.extend(["wrong" if (t % 2 == 0) else "insufficient"] * events_per_traj)
        return {
            f"{pfx}_base_v2": np.concatenate(base_v2, axis=0),
            f"{pfx}_f_r1_3": np.concatenate(r13, axis=0),
            f"{pfx}_f_r3_5": np.concatenate(r35, axis=0),
            f"{pfx}_ctx_current": np.concatenate(ctx, axis=0),
            f"{pfx}_labels": np.concatenate(labels, axis=0),
            f"{pfx}_traj_keys": np.array(tks),
            f"{pfx}_sample_ids": np.array(sids),
            f"{pfx}_views": np.array(views),
            f"{pfx}_pollution_types": np.array(ptypes),
        }

    cache = {}
    cache.update(_gen_split(n_fit, False, "fit"))
    cache.update(_gen_split(n_cal, False, "cal"))
    cache.update(_gen_split(n_test, True, "test"))
    return cache


def main() -> None:
    src_cache = _make_synthetic_cache(domain_shift=0.0, seed=11)
    tgt_cache = _make_synthetic_cache(domain_shift=4.0, seed=29)  # Strong cross-domain additive shift

    print("=== 1. In-domain smoke test ===")
    res_id = run_v4_slim_v2(src_cache, include_d5=False, epochs=20, seed=42, device="cpu")
    ov = res_id["overall"]["D1_12d_dyn_only__delta_noc__peak_margin"]
    assert ov["hit1"] > 0.90, f"Expected Hit@1 > 0.90, got {ov['hit1']}"
    assert ov["traj_auroc"] > 0.90, f"Expected TrAUC > 0.90, got {ov['traj_auroc']}"

    print("\n=== 2. Severe Domain-Shift (+4.0 sigma) Zero-Shot & Recalibration test ===")
    res_xf = run_transfer_v2(src_cache, tgt_cache, include_d5=False, n_recal_trajs=30, epochs=20, seed=42, device="cpu")

    # Under +4.0 shift, point_robust + raw_max suffers clean FPR explosion, while delta_noc + peak_margin stays invariant!
    raw_fpr = res_xf["zero_shot"]["D1_12d_dyn_only__point_robust__raw_max"]["conformal_clean_fpr"]
    inv_ov = res_xf["zero_shot"]["D1_12d_dyn_only__delta_noc__peak_margin"]
    print(
        f"\n[Shift Stress Check] point+raw_max CleanFPR={raw_fpr*100:.1f}% vs "
        f"delta_noc+peak_margin CleanFPR={inv_ov['conformal_clean_fpr']*100:.1f}%, "
        f"TrAUC={inv_ov['traj_auroc']*100:.1f}%, Hit@1={inv_ov['hit1']*100:.1f}%"
    )
    assert inv_ov["conformal_clean_fpr"] < 0.25, f"Shift-invariant CleanFPR too high: {inv_ov['conformal_clean_fpr']}"
    assert inv_ov["traj_auroc"] > 0.90, f"Shift-invariant TrAUC too low: {inv_ov['traj_auroc']}"
    print("ALL CPU & SHIFT-INVARIANCE TESTS PASSED.")


if __name__ == "__main__":
    main()
