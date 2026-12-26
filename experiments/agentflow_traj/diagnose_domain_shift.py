#!/usr/bin/env python3
"""Diagnose exact per-feature domain shift & clean-vs-polluted separation across CP, BFCL, IPI, Inj."""
from pathlib import Path
import numpy as np
import torch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extractor_traj import TRAJ_FEAT_NAMES
from models_traj import build_view_tensors, _auroc

cache_dir = Path("results/agentflow_traj/caches/qwen3_1.7b")
ds_names = ("cp", "bfcl", "ipi", "inj")

print("=== 1. CLEAN FEATURE DISTRIBUTIONS ACROSS 4 DATASETS (Qwen3-1.7B, z_raw vs z_inv) ===")
data = {}
for dn in ds_names:
    raw = torch.load(cache_dir / f"{dn}.pt", map_location="cpu", weights_only=False)["records"]
    fit = [r for r in raw if r["split"] == "fit"]
    test = [r for r in raw if r["split"] == "test"]
    data[dn] = (fit, test)

print(f"{'Feat':20s} | {'CP raw(m/s)':>13s} | {'BFCL raw':>13s} | {'IPI raw':>13s} | {'Inj raw':>13s} || {'CP inv(m/s)':>13s} | {'Inj inv':>13s}")
for fi, fn in enumerate(TRAJ_FEAT_NAMES):
    r_cells, i_cells = [], []
    for dn in ds_names:
        fit = data[dn][0]
        zr = np.concatenate([r["clean"]["traj"][:, :, fi].reshape(-1) for r in fit])
        r_cells.append(f"{zr.mean():+5.2f}/{zr.std():4.2f}")
        if dn in ("cp", "inj"):
            vts = [build_view_tensors(r["clean"]) for r in fit]
            zi = np.concatenate([vt["z_inv"][:, :, fi].reshape(-1) for vt in vts])
            i_cells.append(f"{zi.mean():+5.2f}/{zi.std():4.2f}")
    print(f"{fn:20s} | " + " | ".join(f"{c:>13s}" for c in r_cells) + " || " + " | ".join(f"{c:>13s}" for c in i_cells))

print("\n=== 2. CLEAN vs POLLUTED SEPARABILITY PER FEATURE (TEST, Event AUROC of |z_inv| and raw signed z_inv) ===")
for dn in ds_names:
    test = data[dn][1]
    print(f"\n  [{dn.upper()}] N_test={len(test)}, roles_of_pos:")
    role_cnt = {}
    for r in test:
        for pi in r["positive"]:
            rl = r["polluted"]["roles"][pi]
            role_cnt[rl] = role_cnt.get(rl, 0) + 1
    print("   positive roles:", role_cnt)
    # Compute simple per-feature mean across depth of z_inv and z_raw for positive vs negative events!
    for fi, fn in enumerate(TRAJ_FEAT_NAMES):
        ys, s_raw, s_inv, s_abs = [], [], [], []
        for r in test:
            vt = build_view_tensors(r["polluted"])
            pos = set(r["positive"])
            for i in range(vt["z_raw"].shape[0]):
                ys.append(1 if i in pos else 0)
                s_raw.append(float(vt["z_raw"][i, :, fi].mean()))
                s_inv.append(float(vt["z_inv"][i, :, fi].mean()))
                s_abs.append(float(np.abs(vt["z_inv"][i, :, fi]).mean()))
        print(f"    {fn:20s} | rawAUC={_auroc(ys, s_raw):.3f} | invAUC={_auroc(ys, s_inv):.3f} | absInvAUC={_auroc(ys, s_abs):.3f}")
