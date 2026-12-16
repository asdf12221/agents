#!/usr/bin/env python3
"""CPU verification test for HistoFlow v4 (V10) 8-Tier Dimensionality Ablation."""
from __future__ import annotations

import numpy as np

from run_dim_ablation import print_table, run_dim_ablation


def _make_synthetic_cache(seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)

    def _gen(n_traj: int, polluted: bool, prefix: str) -> dict:
        rb, r13, r21, r25, r32, r35 = [], [], [], [], [], []
        co, cc, labels, sids, tks, views, ptypes = [], [], [], [], [], [], []
        for ti in range(n_traj):
            n_ev = 5
            pol_idx = int(rng.integers(1, n_ev)) if polluted else -1
            pt = "wrong" if (ti % 2 == 0) else "insufficient"
            for ei in range(n_ev):
                is_pol = int(ei == pol_idx)
                sh = 3.0 if is_pol else 0.0
                rb.append(rng.normal(sh * 0.6, 1.0, size=(42,)).astype(np.float32))
                r13.append(rng.normal(sh, 1.0, size=(11,)).astype(np.float32))
                r21.append(rng.normal(sh * 0.3, 1.0, size=(4,)).astype(np.float32))
                r25.append(rng.normal(sh * 0.3, 1.0, size=(5,)).astype(np.float32))
                r32.append(rng.normal(sh * 0.3, 1.0, size=(4,)).astype(np.float32))
                r35.append(rng.normal(sh, 1.0, size=(5,)).astype(np.float32))
                co.append(rng.normal(0.0, 1.0, size=(12,)).astype(np.float32))
                cc.append(rng.normal(0.0, 1.0, size=(12,)).astype(np.float32))
                labels.append(is_pol)
                sids.append(f"{prefix}_s{ti}")
                tks.append(f"{prefix}_s{ti}::{'polluted' if polluted else 'clean'}")
                views.append("polluted" if polluted else "clean")
                ptypes.append(pt)
        return {
            f"{prefix}_base_v2": np.stack(rb),
            f"{prefix}_f_r1_3": np.stack(r13),
            f"{prefix}_f_r2_1": np.stack(r21),
            f"{prefix}_f_r2_5": np.stack(r25),
            f"{prefix}_f_r3_2": np.stack(r32),
            f"{prefix}_f_r3_5": np.stack(r35),
            f"{prefix}_ctx_origin": np.stack(co),
            f"{prefix}_ctx_current": np.stack(cc),
            f"{prefix}_labels": np.array(labels, dtype=np.int32),
            f"{prefix}_sample_ids": np.array(sids, dtype=object),
            f"{prefix}_traj_keys": np.array(tks, dtype=object),
            f"{prefix}_views": np.array(views, dtype=object),
            f"{prefix}_pollution_types": np.array(ptypes, dtype=object),
        }

    cache = {}
    cache.update(_gen(20, False, "tr"))
    cache.update(_gen(8, False, "cal"))
    tc = _gen(10, False, "tc")
    tp = _gen(10, True, "tp")
    for suf in [
        "base_v2", "f_r1_3", "f_r2_1", "f_r2_5", "f_r3_2", "f_r3_5",
        "ctx_origin", "ctx_current", "labels", "sample_ids", "traj_keys", "views", "pollution_types",
    ]:
        cache[f"te_{suf}"] = np.concatenate([tc[f"tc_{suf}"], tp[f"tp_{suf}"]], axis=0)
    return cache


def main() -> None:
    cache = _make_synthetic_cache()
    res = run_dim_ablation(cache, epochs=10, n_steps=4, seed=42, device="cpu")
    assert len(res["overall"]) == 8, f"Expected 8 tiers, got {len(res['overall'])}"
    dims = [res["meta"][a]["dim"] for a in res["overall"]]
    assert dims == [12, 24, 26, 28, 36, 42, 58, 71], f"Unexpected dims: {dims}"
    print_table(res, "Synthetic 8-Tier Dimensionality Ablation CPU Verification")
    for arm, m in res["overall"].items():
        for k, v in m.items():
            assert np.isfinite(v), f"Non-finite {k} in {arm}: {v}"
    print("ALL V4 DIMENSIONALITY ABLATION CPU TESTS PASSED.")


if __name__ == "__main__":
    main()
