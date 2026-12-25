#!/usr/bin/env python3
"""CPU verification + heteroscedastic-noise stress test for HistoFlow v4-Slim v3."""
from __future__ import annotations

import numpy as np

from run_v4_slim import run_v4_slim_v3


def _make_heteroscedastic_cache(n_fit: int = 80, n_cal: int = 40, n_test: int = 60, seed: int = 19):
    """Synthetic test where 22 of 28 dims are noisy/unpredictable and 6 dims are sharp/predictable."""
    rng = np.random.default_rng(seed)

    def _gen_split(n_trajs: int, paired: bool, pfx: str):
        base_v2, r13, r35, ctx = [], [], [], []
        labels, tks, sids, views, ptypes = [], [], [], [], []
        for t in range(n_trajs):
            sid = f"{pfx}_s{t}"
            m = 6
            for view in (("clean", "polluted") if paired else ("clean",)):
                tk = f"{sid}__{view}"
                c = rng.normal(0.0, 1.0, size=(m, 6)).astype(np.float32)
                b = rng.normal(0.0, 1.2, size=(m, 31)).astype(np.float32)
                # Make 4 dims tightly predictable from c (sharp clean manifold)
                b[:, 14:18] = 0.8 * c[:, :4] + rng.normal(0.0, 0.08, size=(m, 4)).astype(np.float32)
                f1 = rng.normal(0.0, 1.2, size=(m, 8)).astype(np.float32)
                f2 = rng.normal(0.0, 1.2, size=(m, 8)).astype(np.float32)
                y = np.zeros(m, dtype=np.int32)
                if view == "polluted":
                    p_idx = int(rng.integers(0, m))
                    # Moderate 0.75 shift on sharp dims (9 sigma!) buried under 24 noisy dims
                    b[p_idx, 14:18] += 0.75
                    y[p_idx] = 1
                base_v2.append(b)
                r13.append(f1)
                r35.append(f2)
                ctx.append(c)
                labels.append(y)
                tks.extend([tk] * m)
                sids.extend([sid] * m)
                views.extend([view] * m)
                ptypes.extend(["wrong" if (t % 2 == 0) else "insufficient"] * m)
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
    cache = _make_heteroscedastic_cache()
    res = run_v4_slim_v3(cache, epochs=35, seed=42, device="cpu")
    v2_raw = res["overall"]["D1_12d_dyn_only__v2_ref_vel__raw_sum__raw_max"]
    v3_sum = res["overall"]["D1_12d_dyn_only__v3_vel_anti__sum_excess__raw_max"]
    v3_l2 = res["overall"]["D1_12d_dyn_only__v3_vel_anti__l2_excess__raw_max"]
    v2_d4 = res["overall"]["D4_28d_whitebox_phys__v2_ref_vel__raw_sum__raw_max"]
    v3_d4 = res["overall"]["D4_28d_whitebox_phys__v3_vel_anti__sum_excess__raw_max"]
    print(
        f"\n[Heteroscedastic Stress Test]\n"
        f"  D1 v2_ref (raw_sum) : Ev={v2_raw['event_auroc']*100:.2f}% Tr={v2_raw['traj_auroc']*100:.2f}% H1={v2_raw['hit1']*100:.2f}% TPR10={v2_raw['tpr_at_10fpr']*100:.2f}%\n"
        f"  D1 v3 (sum_excess)  : Ev={v3_sum['event_auroc']*100:.2f}% Tr={v3_sum['traj_auroc']*100:.2f}% H1={v3_sum['hit1']*100:.2f}% TPR10={v3_sum['tpr_at_10fpr']*100:.2f}%\n"
        f"  D1 v3 (l2_excess)   : Ev={v3_l2['event_auroc']*100:.2f}% Tr={v3_l2['traj_auroc']*100:.2f}% H1={v3_l2['hit1']*100:.2f}% TPR10={v3_l2['tpr_at_10fpr']*100:.2f}%\n"
        f"  D4 v2_ref (raw_sum) : Ev={v2_d4['event_auroc']*100:.2f}% Tr={v2_d4['traj_auroc']*100:.2f}% H1={v2_d4['hit1']*100:.2f}% TPR10={v2_d4['tpr_at_10fpr']*100:.2f}%\n"
        f"  D4 v3 (sum_excess)  : Ev={v3_d4['event_auroc']*100:.2f}% Tr={v3_d4['traj_auroc']*100:.2f}% H1={v3_d4['hit1']*100:.2f}% TPR10={v3_d4['tpr_at_10fpr']*100:.2f}%"
    )
    assert v3_sum["hit1"] > v2_raw["hit1"] + 0.25, "Expected v3 sum_excess to beat v2 raw_sum by >25pp on D1"
    assert v3_d4["hit1"] > v2_d4["hit1"] + 0.15, "Expected v3 sum_excess to beat v2 raw_sum by >15pp on D4" 
    print("ALL V3 CPU & HETEROSCEDASTIC TESTS PASSED.")


if __name__ == "__main__":
    main()
