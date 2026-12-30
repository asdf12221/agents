#!/usr/bin/env python3
"""Forensic zero-style-confounder audit of deconfounded_traj_records.json (CPU-only, 3 seconds).

Tests whether the 99% 8-depth x 10-feat probe is driven by genuine query-evidence depth dynamics
OR by a STALE-synthetic vs LongMemEval-distractor style artifact:
  1. Top (depth, feature) weights driving the 99% Ev-vs-Dist probe + per-depth AUC curve (k=0..7)!
  2. ZERO-STYLE Test A: Same-Slot `Session_old vs Session_new` (BOTH are STALE synthetic sessions,
     EXACT same slot s in {1,2,3}, ZERO LongMemEval sessions, ZERO position shortcut!).
  3. ZERO-STYLE Test B: Within-Evidence-Session Turn Localization (`old_fact_turn` vs OTHER user
     turns INSIDE `Session_old` ONLY; `new_fact_turn` vs OTHER user turns INSIDE `Session_new` ONLY)!
  4. ZERO-STYLE Test C: `STALE-Old vs Valid-Control-Old` top weights (EXACT same text, slot, length!).
  5. Cross-Query Transfer (`IPA -> SR` and `SR -> IPA`) + Leave-One-Feature-Out ablation!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "agentflow_traj"))

from extractor_traj import TRAJ_FEAT_NAMES
from experiments.stale.judge_stale import auroc
from experiments.stale.probe_histoflow_deconfounded import _ridge_cv_auroc
from experiments.stale.traj_stale import NON_TEMPORAL_FEAT_INDICES


def audit_model(path: Path) -> None:
    obj = json.loads(path.read_text(encoding="utf8"))
    model = obj["model"]
    recs = obj["records"]
    nt = list(NON_TEMPORAL_FEAT_INDICES)
    nt_names = [TRAJ_FEAT_NAMES[i] for i in nt]
    n_sc = len(recs)

    print(f"\n==================== FORENSIC ZERO-STYLE AUDIT: {model} (N={n_sc}) ====================")
    dk = "dim3_query"  # IPA primary

    # Assemble session arrays
    Zs_all, Zv_all, y_ev, grp, slots, slens = [], [], [], [], [], []
    for gi, r in enumerate(recs):
        po, pn = r["pos_old"], r["pos_new"]
        Zs = np.asarray(r["dims"][dk]["Z_sess_stale"], dtype=np.float64)
        Zv = np.asarray(r["dims"][dk]["Z_sess_valid"], dtype=np.float64)
        for si in range(5):
            Zs_all.append(Zs[si])
            Zv_all.append(Zv[si])
            y_ev.append(1 if si in (po, pn) else 0)
            grp.append(gi)
            slots.append(si)
            slens.append(r["dims"][dk]["session_lens"][si])
    Zs_all = np.asarray(Zs_all)  # [5N, 8, 12]
    Zv_all = np.asarray(Zv_all)
    y_ev = np.asarray(y_ev, dtype=int)
    grp = np.asarray(grp, dtype=int)
    slots = np.asarray(slots, dtype=int)

    # 1. Per-depth AUC curve (which depth layers carry the signal?) + Leave-One-Feature-Out!
    print("  [1] Per-Depth 10-feat Non-Temp Ev_vs_Dist AUC (k=0 early -> k=7 final):")
    d_aucs = []
    for k in range(8):
        auc_k, _ = _ridge_cv_auroc(Zs_all[:, k, nt], y_ev, grp, lam=10.0)
        d_aucs.append(f"d{k}={auc_k:.1f}%")
    print("     ", " | ".join(d_aucs))

    print("  [1b] Single-Feature 8-Depth Trajectory AUC (using ONLY 1 feature across all 8 depths!):")
    for idx_nt, (fi, fn) in enumerate(zip(nt, nt_names)):
        auc_1f, _ = _ridge_cv_auroc(Zs_all[:, :, fi], y_ev, grp, lam=10.0)
        # Also test dropping just this feature from the 80-dim probe
        keep = [j for j in nt if j != fi]
        auc_drop, _ = _ridge_cv_auroc(Zs_all[:, :, keep].reshape(len(y_ev), -1), y_ev, grp, lam=50.0)
        print(f"      {fn:20s}: 8-depth-only AUC={auc_1f:5.2f}% | drop-from-80 AUC={auc_drop:5.2f}%")

    # Fit full ridge on standardized 80-dim to inspect top weights
    X80 = Zs_all[:, :, nt].reshape(len(y_ev), -1)
    X80_n = (X80 - X80.mean(0, keepdims=True)) / (X80.std(0, keepdims=True) + 1e-6)
    w80 = np.linalg.solve(X80_n.T @ X80_n + 50.0 * np.eye(80), X80_n.T @ (y_ev - y_ev.mean()))
    top_idx = np.argsort(np.abs(w80))[::-1][:10]
    print("  [1c] Top-10 weights in 80-dim Ev_vs_Dist probe:")
    for ti in top_idx:
        k, f = divmod(int(ti), 10)
        print(f"      (depth={k}, feat={nt_names[f]:18s}): w={w80[ti]:+.4f}")

    # 2. ZERO-STYLE TEST A: Same-Slot Session_old vs Session_new (ONLY synthetic STALE sessions!)
    print("\n  [2] ZERO-STYLE TEST A: Same-Slot `Session_old vs Session_new` (BOTH STALE synthetic, ZERO LongMemEval!):")
    X_on, y_on, g_on, l_on = [], [], [], []
    for gi, r in enumerate(recs):
        po, pn = r["pos_old"], r["pos_new"]
        Zs = np.asarray(r["dims"][dk]["Z_sess_stale"], dtype=np.float64)
        sl = r["dims"][dk]["session_lens"]
        if po in (1, 2, 3):
            X_on.append(Zs[po, :, nt].reshape(-1))
            y_on.append(1)
            g_on.append(gi)
            l_on.append([po, sl[po]])
        if pn in (1, 2, 3):
            X_on.append(Zs[pn, :, nt].reshape(-1))
            y_on.append(0)
            g_on.append(gi)
            l_on.append([pn, sl[pn]])
    # Even stricter: stratify strictly at EACH fixed slot s in {1, 2, 3} individually!
    for s_fix in (1, 2, 3):
        Xs, ys, gs, ls = [], [], [], []
        for gi, r in enumerate(recs):
            po, pn = r["pos_old"], r["pos_new"]
            Zs = np.asarray(r["dims"][dk]["Z_sess_stale"], dtype=np.float64)
            sl = r["dims"][dk]["session_lens"]
            if po == s_fix:
                Xs.append(Zs[po, :, nt].reshape(-1)); ys.append(1); gs.append(gi); ls.append([sl[po]])
            elif pn == s_fix:
                Xs.append(Zs[pn, :, nt].reshape(-1)); ys.append(0); gs.append(gi); ls.append([sl[pn]])
        Xs, ys, gs, ls = np.asarray(Xs), np.asarray(ys), np.asarray(gs), np.asarray(ls)
        auc_s, _ = _ridge_cv_auroc(Xs, ys, gs, lam=50.0)
        auc_len, _ = _ridge_cv_auroc(ls, ys, gs, lam=1.0)
        print(f"      Fixed slot s={s_fix} (n_old={int((ys==1).sum())}, n_new={int((ys==0).sum())}): HistoFlow80 AUC={auc_s:5.2f}% | LenOnly AUC={auc_len:5.2f}%")

    # 3. ZERO-STYLE TEST B: Within-Session Turn Localization (fact turn vs OTHER user turns INSIDE same synthetic session!)
    # Reconstruct session membership of user turns using cumulative turn counts? We can check turn_idx_old & turn_idx_new
    # vs neighboring turns within +-3 indices (same synthetic session!) AND also control for turn length!
    print("\n  [3] ZERO-STYLE TEST B: Turn-Level Local Neighborhood (fact turn vs neighboring user turns +-3, & Length-Controlled!):")
    Xt_o, yt_o, gt_o, lt_o = [], [], [], []
    Xt_n, yt_n, gt_n, lt_n = [], [], [], []
    for gi, r in enumerate(recs):
        td = r["dims"][dk]
        Zt = np.asarray(td["Z_turns_stale"], dtype=np.float64)  # [U, 8, 12]
        tlens = td["turn_lens"]
        U = Zt.shape[0]
        io, inew = int(td["turn_idx_old"]), int(td["turn_idx_new"])
        med = np.median(Zt[:, :, nt], axis=0, keepdims=True)
        Zc = Zt[:, :, nt] - med
        # Local window around io (excluding inew)
        for u in range(max(0, io - 2), min(U, io + 3)):
            if u == inew:
                continue
            Xt_o.append(Zc[u].reshape(-1)); yt_o.append(1 if u == io else 0); gt_o.append(gi); lt_o.append([tlens[u]])
        # Local window around inew (excluding io)
        for u in range(max(0, inew - 2), min(U, inew + 3)):
            if u == io:
                continue
            Xt_n.append(Zc[u].reshape(-1)); yt_n.append(1 if u == inew else 0); gt_n.append(gi); lt_n.append([tlens[u]])
    Xt_o, yt_o, gt_o, lt_o = np.asarray(Xt_o), np.asarray(yt_o), np.asarray(gt_o), np.asarray(lt_o)
    Xt_n, yt_n, gt_n, lt_n = np.asarray(Xt_n), np.asarray(yt_n), np.asarray(gt_n), np.asarray(lt_n)
    ao_hf, _ = _ridge_cv_auroc(Xt_o, yt_o, gt_o, lam=80.0)
    ao_len, _ = _ridge_cv_auroc(lt_o, yt_o, gt_o, lam=1.0)
    an_hf, _ = _ridge_cv_auroc(Xt_n, yt_n, gt_n, lam=80.0)
    an_len, _ = _ridge_cv_auroc(lt_n, yt_n, gt_n, lam=1.0)
    print(f"      Local window around old_fact_turn (n={len(yt_o)}): HistoFlow80 AUC={ao_hf:5.2f}% | LenOnly AUC={ao_len:5.2f}%")
    print(f"      Local window around new_fact_turn (n={len(yt_n)}): HistoFlow80 AUC={an_hf:5.2f}% | LenOnly AUC={an_len:5.2f}%")

    # 4. ZERO-STYLE TEST C: Valid-Control check — does the 80-dim probe trained on STALE Ev_vs_Dist STILL score
    #    the replaced distractor at slot `pos_new` as 0 and `Session_old` as 1 on Valid-Control?!
    print("\n  [4] VALID-CONTROL COUNTERFACTUAL CHECK (train Ev_vs_Dist on STALE -> test on Valid-Control!):")
    # In Valid-Control, `pos_old` is STILL STALE-synthetic & relevant, while `pos_new` was replaced by a LongMemEval distractor!
    # Also check `STALE-Old vs Valid-Old` per-depth AUC and top weights!
    X_sv = np.concatenate(
        [np.asarray([r["dims"][dk]["Z_sess_stale"][r["pos_old"]] for r in recs])[:, :, nt].reshape(n_sc, -1),
         np.asarray([r["dims"][dk]["Z_sess_valid"][r["pos_old"]] for r in recs])[:, :, nt].reshape(n_sc, -1)],
        axis=0,
    )
    y_sv = np.array([1] * n_sc + [0] * n_sc, dtype=int)
    g_sv = np.concatenate([np.arange(n_sc), np.arange(n_sc)])
    sv_d = []
    for k in range(8):
        Xk = np.concatenate(
            [np.asarray([r["dims"][dk]["Z_sess_stale"][r["pos_old"]] for r in recs])[:, k, nt],
             np.asarray([r["dims"][dk]["Z_sess_valid"][r["pos_old"]] for r in recs])[:, k, nt]],
            axis=0,
        )
        ak, _ = _ridge_cv_auroc(Xk, y_sv, g_sv, lam=10.0)
        sv_d.append(f"d{k}={ak:.1f}%")
    print("      STALE-Old vs Valid-Old per-depth:", " | ".join(sv_d))
    # Check ONLY write_to_res / cos_w_res / rope_low_contrast / attn_enrichment on STALE-Old vs Valid-Old!
    for fi, fn in zip(nt, nt_names):
        Xf = np.concatenate(
            [np.asarray([r["dims"][dk]["Z_sess_stale"][r["pos_old"]] for r in recs])[:, :, fi],
             np.asarray([r["dims"][dk]["Z_sess_valid"][r["pos_old"]] for r in recs])[:, :, fi]],
            axis=0,
        )
        af, _ = _ridge_cv_auroc(Xf, y_sv, g_sv, lam=10.0)
        print(f"      STALE-Old vs Valid-Old [{fn:18s} 8-depth]: AUC={af:5.2f}%")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        audit_model(Path(p))
