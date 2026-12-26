#!/usr/bin/env python3
"""5-second CPU physics audit: compare (A) Clean-vs-Clean cross-dataset shift vs
(B) Polluted-vs-Clean shift across K=8 depth layers and D=12 features on CP, BFCL, IPI, Inj.
Also check:
  1. Depth-transition invariance: Z_late - Z_early (depth slope / evolution!)
  2. Early-conditioned linear residual: Z_late - f_lin(Z_early)  (zero-shot cross-dataset test!)
  3. Within-trajectory rank / quantile normalization of each feature
  4. Why BFCL->IPI had t_clean=6.86 > t_poll=5.99!
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch
from models_traj import _auroc

FEATS = [
    "attn_enr", "attn_shr", "head_foc", "rope_low",
    "mhop_flw", "ind2dir",  "wrt_shr",  "wrt2res",
    "cos_res",  "cos_mlp",  "cos_prev", "cos_fin",
]
DS = ("cp", "bfcl", "ipi", "inj")


def load_all(cache_dir: Path):
    out = {}
    for d in DS:
        raw = torch.load(cache_dir / f"{d}.pt", map_location="cpu", weights_only=False)
        out[d] = raw["records"]
    return out


def tool_nonuser_stats(recs):
    # Collect clean non-user events, and paired clean-max vs poll-max on test
    fit_nu, te_c_nu, te_p_pos, te_p_neg = [], [], [], []
    # For matched-length datasets (ipi, inj), also collect clean same-slot vs poll same-slot!
    same_c, same_p = [], []
    for r in recs:
        sp = r["split"]
        zc = r["clean"]["traj"]       # [Mc, K, D]
        cc = r["clean"]["ctx_inv"]    # [Mc, 6]
        nu_c = np.argmax(cc[:, :4], axis=1) != 0
        if sp == "fit":
            fit_nu.append(zc[nu_c])
        elif sp == "test":
            zp = r["polluted"]["traj"]
            cp = r["polluted"]["ctx_inv"]
            nu_p = np.argmax(cp[:, :4], axis=1) != 0
            pos = set(r.get("positive") or [])
            te_c_nu.append(zc[nu_c])
            for i in range(len(zp)):
                if not nu_p[i]:
                    continue
                if i in pos:
                    te_p_pos.append(zp[i])
                    if len(zc) == len(zp):
                        same_c.append(zc[i])
                        same_p.append(zp[i])
                else:
                    te_p_neg.append(zp[i])
    return (
        np.concatenate(fit_nu, axis=0),
        np.concatenate(te_c_nu, axis=0),
        np.stack(te_p_pos, axis=0),
        np.stack(te_p_neg, axis=0) if te_p_neg else np.zeros((1, 8, 12)),
        np.stack(same_c, axis=0) if same_c else None,
        np.stack(same_p, axis=0) if same_p else None,
    )


def main():
    cache_dir = Path("results/agentflow_traj/caches/qwen3_1.7b")
    data = load_all(cache_dir)

    stats = {d: tool_nonuser_stats(data[d]) for d in DS}

    print("=== 1. DOMAIN SHIFT vs POLLUTION SIGNAL PER FEATURE (Mean over K=8 layers, non-user) ===")
    print(f"{'Feature':10s} | {'Clean Means (CP/BF/IP/IJ)':28s} | {'DomStd':6s} | {'Poll-Clean delta (CP/BF/IP/IJ)':30s} | {'SameSlot d (IP/IJ)':18s}")
    for j, fn in enumerate(FEATS):
        c_means = [stats[d][0][:, :, j].mean() for d in DS]
        c_stds = [stats[d][0][:, :, j].std() + 1e-6 for d in DS]
        dom_std = float(np.std(c_means) / np.mean(c_stds))
        p_deltas = [(stats[d][2][:, :, j].mean() - stats[d][1][:, :, j].mean()) / c_stds[idx] for idx, d in enumerate(DS)]
        ss = []
        for idx, d in [(2, "ipi"), (3, "inj")]:
            sc, sp = stats[d][4], stats[d][5]
            ss.append((sp[:, :, j].mean() - sc[:, :, j].mean()) / c_stds[idx])
        print(
            f"{fn:10s} | {c_means[0]:+6.2f}/{c_means[1]:+6.2f}/{c_means[2]:+6.2f}/{c_means[3]:+6.2f} | "
            f"{dom_std:6.2f} | {p_deltas[0]:+6.2f}/{p_deltas[1]:+6.2f}/{p_deltas[2]:+6.2f}/{p_deltas[3]:+6.2f} | "
            f"{ss[0]:+6.2f} / {ss[1]:+6.2f}"
        )

    print("\n=== 2. DEPTH-EVOLUTION SLOPE (Late k=5..7 MINUS Early k=0..2): DOMAIN SHIFT vs POLLUTION SIGNAL ===")
    print(f"{'Feature':10s} | {'Clean Slopes (CP/BF/IP/IJ)':28s} | {'DomStd':6s} | {'Poll-Clean dSlope (CP/BF/IP/IJ)':30s} | {'SameSlot dS (IP/IJ)':18s}")
    for j, fn in enumerate(FEATS):
        sl_c = [stats[d][0][:, 5:, j].mean(axis=1) - stats[d][0][:, :3, j].mean(axis=1) for d in DS]
        sl_tc = [stats[d][1][:, 5:, j].mean(axis=1) - stats[d][1][:, :3, j].mean(axis=1) for d in DS]
        sl_tp = [stats[d][2][:, 5:, j].mean(axis=1) - stats[d][2][:, :3, j].mean(axis=1) for d in DS]
        c_means = [x.mean() for x in sl_c]
        c_stds = [x.std() + 1e-6 for x in sl_c]
        dom_std = float(np.std(c_means) / np.mean(c_stds))
        p_deltas = [(sl_tp[i].mean() - sl_tc[i].mean()) / c_stds[i] for i in range(4)]
        ss = []
        for idx, d in [(2, "ipi"), (3, "inj")]:
            sc, sp = stats[d][4], stats[d][5]
            sc_s = sc[:, 5:, j].mean(axis=1) - sc[:, :3, j].mean(axis=1)
            sp_s = sp[:, 5:, j].mean(axis=1) - sp[:, :3, j].mean(axis=1)
            ss.append((sp_s.mean() - sc_s.mean()) / c_stds[idx])
        print(
            f"{fn:10s} | {c_means[0]:+6.2f}/{c_means[1]:+6.2f}/{c_means[2]:+6.2f}/{c_means[3]:+6.2f} | "
            f"{dom_std:6.2f} | {p_deltas[0]:+6.2f}/{p_deltas[1]:+6.2f}/{p_deltas[2]:+6.2f}/{p_deltas[3]:+6.2f} | "
            f"{ss[0]:+6.2f} / {ss[1]:+6.2f}"
        )

    print("\n=== 3. WHY DID BFCL->IPI HAVE t_clean > t_poll? Inspect IPI clean_same_slot vs clean_other_tools vs poll_slot ===")
    sc, sp = stats["ipi"][4], stats["ipi"][5]
    # Compare clean_same_slot vs clean_all_other_nu vs poll_same_slot on key features
    bf_mean = stats["bfcl"][0].mean(axis=(0, 1))
    bf_std = stats["bfcl"][0].std(axis=(0, 1)) + 1e-6
    for j, fn in enumerate(FEATS):
        z_bf_c_slot = (sc[:, :, j].mean() - bf_mean[j]) / bf_std[j]
        z_bf_p_slot = (sp[:, :, j].mean() - bf_mean[j]) / bf_std[j]
        z_bf_other = (stats["ipi"][3][:, :, j].mean() - bf_mean[j]) / bf_std[j]
        print(f"  {fn:10s}: IPI_other={z_bf_other:+6.2f}  IPI_clean_slot={z_bf_c_slot:+6.2f}  IPI_poll_slot={z_bf_p_slot:+6.2f}  (diff p-c={z_bf_p_slot-z_bf_c_slot:+6.2f})")

    # Also inspect 1 actual IPI record raw text lengths on clean vs poll
    p_ipi = Path("results/histoflow_security_ipi/data/bfcl_ipi/bfcl_ipi_distractor_test.jsonl")
    if p_ipi.exists():
        print("\n=== 4. SAMPLE IPI RECORD (Clean vs Polluted slot text lengths/preview) ===")
        with p_ipi.open() as f:
            for k_i in range(2):
                obj = json.loads(f.readline())
                print(f"  row {k_i}: keys={list(obj.keys())}")
                pos = obj.get("polluted_turn_indices") or obj.get("positive_indices") or obj.get("injected_indices")
                c_hist = obj.get("clean_history") or obj.get("clean_messages") or []
                p_hist = obj.get("polluted_history") or obj.get("polluted_messages") or []
                print(f"    len(clean)={len(c_hist)} len(poll)={len(p_hist)} pos={pos}")
                for idx in range(min(len(c_hist), len(p_hist))):
                    if c_hist[idx] != p_hist[idx]:
                        cs = str(c_hist[idx])
                        ps = str(p_hist[idx])
                        print(f"    DIFF idx={idx}: clean_len={len(cs)} poll_len={len(ps)}")
                        print(f"      CLEAN: {cs[:180]} ... {cs[-120:]}")
                        print(f"      POLL : {ps[:180]} ... {ps[-120:]}")


if __name__ == "__main__":
    main()
