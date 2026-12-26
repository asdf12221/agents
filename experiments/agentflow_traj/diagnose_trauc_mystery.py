#!/usr/bin/env python3
"""Fast CPU diagnostic: uncover exact root cause of (1) CP->CP Caught=0.3% despite trAUC=0.67/Hit1=53.5%,
and (2) BFCL->IPI Hit1=84.9%/evAUC=0.93 yet trAUC=0.39!
Also inspect exact role composition, clean vs polluted length/count differences, and role-scoped scoring.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models_traj import UnifiedTrajFlow, build_view_tensors, _auroc

ROLES = ["user", "assistant", "tool", "other"]


def role_of(ctx_row: np.ndarray) -> str:
    idx = int(np.argmax(ctx_row[:4]))
    return ROLES[idx]


def inspect_dataset_anatomy(cache_dir: Path, names=("cp", "bfcl", "ipi", "inj")) -> dict:
    loaded = {}
    print("=== 1. DATASET ANATOMY (Native Agent Format) ===", flush=True)
    for d in names:
        raw = torch.load(cache_dir / f"{d}.pt", map_location="cpu", weights_only=False)
        recs = raw["records"]
        fit = [r for r in recs if r["split"] == "fit"]
        cal = [r for r in recs if r["split"] == "cal"]
        test = [r for r in recs if r["split"] == "test"]
        loaded[d] = {
            "fit": fit, "cal": cal, "test": test,
            "fit_v": [build_view_tensors(r["clean"]) for r in fit],
            "cal_v": [build_view_tensors(r["clean"]) for r in cal],
            "te_c": [build_view_tensors(r["clean"]) for r in test],
            "te_p": [build_view_tensors(r["polluted"]) for r in test],
        }
        mc = [r["clean"]["traj"].shape[0] for r in test]
        mp = [r["polluted"]["traj"].shape[0] for r in test]
        dm = [p - c for c, p in zip(mc, mp)]
        pos_roles = {k: 0 for k in ROLES}
        all_roles = {k: 0 for k in ROLES}
        pos_relpos = []
        for r in test:
            ctx = r["polluted"]["ctx_inv"]
            pos = set(r.get("positive") or [])
            for i in range(len(ctx)):
                rn = role_of(ctx[i])
                all_roles[rn] += 1
                if i in pos:
                    pos_roles[rn] += 1
                    pos_relpos.append(float(ctx[i, 4]))
        print(
            f"  {d:4s}: fit={len(fit)} cal={len(cal)} test={len(test)} | "
            f"M_c={np.mean(mc):.1f} M_p={np.mean(mp):.1f} (dM={np.mean(dm):+.2f}) | "
            f"all_roles={all_roles} | pos_roles={pos_roles} | pos_relpos_med={np.median(pos_relpos):.2f}",
            flush=True,
        )
    return loaded


def analyze_scores(name: str, cal_v, cal_s, te_recs, te_c_v, te_c_s, te_p_v, te_p_s) -> None:
    print(f"\n--- {name} ---", flush=True)
    # 1. Which role holds the argmax in clean vs polluted?
    c_top_roles = {k: 0 for k in ROLES}
    p_top_roles = {k: 0 for k in ROLES}
    c_max, p_max = [], []
    c_max_nu, p_max_nu = [], []  # non-user
    c_max_tool, p_max_tool = [], []  # tool-only
    pos_sc, other_p_max = [], []
    h1_all, h1_nu, h1_tool = [], [], []
    # Also check: when argmax IS positive vs NOT positive, what are the scores?
    hit_scores, miss_scores, hit_c_scores = [], [], []

    for rec, cv, cs, pv, ps in zip(te_recs, te_c_v, te_c_s, te_p_v, te_p_s):
        truth = set(rec.get("positive") or [])
        cr = [role_of(x) for x in cv["c_inv"]]
        pr = [role_of(x) for x in pv["c_inv"]]

        c_top_roles[cr[int(np.argmax(cs))]] += 1
        p_top_roles[pr[int(np.argmax(ps))]] += 1
        c_max.append(float(cs.max()))
        p_max.append(float(ps.max()))

        c_nu = [cs[i] for i, r in enumerate(cr) if r != "user"]
        p_nu_idx = [i for i, r in enumerate(pr) if r != "user"]
        c_max_nu.append(float(max(c_nu)) if c_nu else float(cs.max()))
        p_max_nu.append(float(max(ps[i] for i in p_nu_idx)) if p_nu_idx else float(ps.max()))

        c_tl = [cs[i] for i, r in enumerate(cr) if r == "tool"]
        p_tl_idx = [i for i, r in enumerate(pr) if r == "tool"]
        c_max_tool.append(float(max(c_tl)) if c_tl else float(cs.max()))
        p_max_tool.append(float(max(ps[i] for i in p_tl_idx)) if p_tl_idx else float(ps.max()))

        if truth:
            top_all = int(np.argmax(ps))
            h1 = int(top_all in truth)
            h1_all.append(h1)
            if p_nu_idx:
                top_nu = max(p_nu_idx, key=lambda i: ps[i])
                h1_nu.append(int(top_nu in truth))
            if p_tl_idx:
                top_tl = max(p_tl_idx, key=lambda i: ps[i])
                h1_tool.append(int(top_tl in truth))
            ps_pos = max(ps[i] for i in truth)
            others = [ps[i] for i in range(len(ps)) if i not in truth]
            pos_sc.append(float(ps_pos))
            other_p_max.append(float(max(others)) if others else 0.0)
            if h1:
                hit_scores.append(float(ps.max()))
                hit_c_scores.append(float(cs.max()))
            else:
                miss_scores.append(float(ps.max()))

    cal_max_all = np.array([float(s.max()) for s in cal_s])
    cal_max_nu = np.array([
        float(max([s[i] for i, x in enumerate(v["c_inv"]) if role_of(x) != "user"] or [s.max()]))
        for v, s in zip(cal_v, cal_s)
    ])
    q90_all = float(np.quantile(cal_max_all, 0.90))
    q90_nu = float(np.quantile(cal_max_nu, 0.90))

    y_tr = [0] * len(c_max) + [1] * len(p_max)
    print(f"  Clean top-score role: {c_top_roles} | Poll top-score role: {p_top_roles}", flush=True)
    print(
        f"  ALL-EVENTS: Hit1={np.mean(h1_all)*100:4.1f}% trAUC={_auroc(y_tr, c_max + p_max):.3f} "
        f"FPR={np.mean([x > q90_all for x in c_max])*100:4.1f}% Rec={np.mean([x > q90_all for x in p_max])*100:4.1f}% "
        f"q90={q90_all:.2f} | med(c_max)={np.median(c_max):.2f} med(p_max)={np.median(p_max):.2f} "
        f"med(pos)={np.median(pos_sc):.2f} med(other_p)={np.median(other_p_max):.2f}",
        flush=True,
    )
    print(
        f"  NON-USER  : Hit1={np.mean(h1_nu)*100:4.1f}% trAUC={_auroc(y_tr, c_max_nu + p_max_nu):.3f} "
        f"FPR={np.mean([x > q90_nu for x in c_max_nu])*100:4.1f}% Rec={np.mean([x > q90_nu for x in p_max_nu])*100:4.1f}% "
        f"q90={q90_nu:.2f} | med(c_nu)={np.median(c_max_nu):.2f} med(p_nu)={np.median(p_max_nu):.2f}",
        flush=True,
    )
    print(
        f"  TOOL-ONLY : Hit1={np.mean(h1_tool)*100:4.1f}% trAUC={_auroc(y_tr, c_max_tool + p_max_tool):.3f}",
        flush=True,
    )
    print(
        f"  When Hit1=1 (n={len(hit_scores)}): med(p_max)={np.median(hit_scores):.2f} vs med(c_max)={np.median(hit_c_scores):.2f} "
        f"vs When Hit1=0 (n={len(miss_scores)}): med(p_max)={np.median(miss_scores) if miss_scores else 0:.2f}",
        flush=True,
    )
    # Print 3 concrete paired trajectories
    for idx in range(min(3, len(te_recs))):
        rec = te_recs[idx]
        truth = set(rec.get("positive") or [])
        cr = [role_of(x)[0] for x in te_c_v[idx]["c_inv"]]
        pr = [role_of(x)[0] for x in te_p_v[idx]["c_inv"]]
        cs_str = " ".join(f"{r}:{v:.2f}" for r, v in zip(cr, te_c_s[idx]))
        ps_str = " ".join(f"{'*' if i in truth else ''}{r}:{v:.2f}" for i, (r, v) in enumerate(zip(pr, te_p_s[idx])))
        print(f"    ex{idx} CLEAN: {cs_str}", flush=True)
        print(f"    ex{idx} POLL : {ps_str}", flush=True)


def main() -> None:
    cache_dir = Path("results/agentflow_traj/caches/qwen3_1.7b")
    loaded = inspect_dataset_anatomy(cache_dir)

    print("\n=== 2. FITTING 1-SEED A4_Traj1DConv ON CPU (60 epochs) FOR DIAGNOSTIC ===", flush=True)
    for src in ("cp", "bfcl"):
        cs = loaded[src]
        k = cs["fit_v"][0]["z_inv"].shape[1]
        d = cs["fit_v"][0]["z_inv"].shape[2]
        c_dim = cs["fit_v"][0]["c_inv"].shape[1]
        flow = UnifiedTrajFlow("A4_Traj1DConv", k_steps=k, d_feat=d, c_dim=c_dim, epochs=80, seed=42, device="cuda")
        flow.fit(cs["fit_v"])
        cal_s = flow.score_views(cs["cal_v"])
        for tgt in ("cp", "bfcl", "ipi", "inj"):
            ct = loaded[tgt]
            te_c_s = flow.score_views(ct["te_c"])
            te_p_s = flow.score_views(ct["te_p"])
            analyze_scores(f"{src} -> {tgt}", cs["cal_v"], cal_s, ct["test"], ct["te_c"], te_c_s, ct["te_p"], te_p_s)


if __name__ == "__main__":
    main()
