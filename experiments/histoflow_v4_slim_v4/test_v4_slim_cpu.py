#!/usr/bin/env python3
"""CPU verification + correlated-manifold stress test for HistoFlow v4-Slim v4."""
from __future__ import annotations

import numpy as np

from run_v4_slim import run_v4_slim_v4


def _make_correlated_manifold_cache(n_fit: int = 90, n_cal: int = 45, n_test: int = 60, seed: int = 31):
    """Clean events lie on a strongly correlated nonlinear manifold; pollution breaks correlation."""
    rng = np.random.default_rng(seed)
    # Fixed low-rank mixing matrix creating strong cross-feature correlations
    W_c = rng.normal(0.0, 0.7, size=(6, 28)).astype(np.float32)
    W_lat = rng.normal(0.0, 0.8, size=(4, 28)).astype(np.float32)

    def _gen_split(n_trajs: int, paired: bool, pfx: str):
        base_v2, r13, r35, ctx = [], [], [], []
        labels, tks, sids, views, ptypes = [], [], [], [], []
        for t in range(n_trajs):
            sid = f"{pfx}_s{t}"
            m = 6
            for view in (("clean", "polluted") if paired else ("clean",)):
                tk = f"{sid}__{view}"
                c = rng.normal(0.0, 1.0, size=(m, 6)).astype(np.float32)
                lat = rng.normal(0.0, 1.0, size=(m, 4)).astype(np.float32)
                # Nonlinear conditional + correlated latent subspace + small isotropic noise
                x28 = np.tanh(c @ W_c) + (lat @ W_lat) + rng.normal(0.0, 0.12, size=(m, 28)).astype(np.float32)
                y = np.zeros(m, dtype=np.int32)
                if view == "polluted":
                    p_idx = int(rng.integers(0, m))
                    # Subtle off-manifold perturbation (small marginally, breaks cross-dim correlation!)
                    delta = rng.choice([-1.0, 1.0], size=(28,)).astype(np.float32) * 0.45
                    x28[p_idx] += delta
                    y[p_idx] = 1
                b = np.zeros((m, 31), dtype=np.float32)
                b[:, 14:26] = x28[:, :12]
                f1 = x28[:, 12:20]
                f2 = x28[:, 20:28]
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
    cache = _make_correlated_manifold_cache()
    res = run_v4_slim_v4(cache, epochs=40, seed=42, device="cpu")
    v3_l2 = res["overall"]["D4_28d_whitebox_phys__v3_beta25_noema__l2_excess__raw_max"]
    v4_maha = res["overall"]["D4_28d_whitebox_phys__v4_beta25_ema__pull_maha__raw_max"]
    v4_hyb = res["overall"]["D4_28d_whitebox_phys__v4_beta25_ema__hybrid_maha_l2__raw_max"]
    print(
        f"\n[Correlated Manifold Stress Test (D4_28d)]\n"
        f"  v3 (l2_excess)      : Ev={v3_l2['event_auroc']*100:.2f}% Tr={v3_l2['traj_auroc']*100:.2f}% H1={v3_l2['hit1']*100:.2f}% TPR10={v3_l2['tpr_at_10fpr']*100:.2f}%\n"
        f"  v4 (pull_maha)      : Ev={v4_maha['event_auroc']*100:.2f}% Tr={v4_maha['traj_auroc']*100:.2f}% H1={v4_maha['hit1']*100:.2f}% TPR10={v4_maha['tpr_at_10fpr']*100:.2f}%\n"
        f"  v4 (hybrid_maha_l2) : Ev={v4_hyb['event_auroc']*100:.2f}% Tr={v4_hyb['traj_auroc']*100:.2f}% H1={v4_hyb['hit1']*100:.2f}% TPR10={v4_hyb['tpr_at_10fpr']*100:.2f}%"
    )
    assert v4_maha["event_auroc"] > v3_l2["event_auroc"] + 0.05, "Expected pull_maha to beat diagonal l2_excess on correlated manifold"
    assert v4_maha["hit1"] > 0.90, f"Expected pull_maha Hit@1 > 0.90, got {v4_maha['hit1']}"
    print("ALL V4 CPU & CORRELATED-MANIFOLD TESTS PASSED.")


if __name__ == "__main__":
    main()
