#!/usr/bin/env python3
"""2-second Zero-Parameter Clean Centered-Triangle & STALE-vs-Valid-Control Verification on M2 recs."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.stale.judge_stale import auroc
from experiments.stale.probe_mechanism_m2 import M2_NODE_NAMES, M2_PAIR_NAMES

NI = {n: i for i, n in enumerate(M2_NODE_NAMES)}
PI = {n: i for i, n in enumerate(M2_PAIR_NAMES)}


def robust_z(x: np.ndarray) -> np.ndarray:
    """Median/MAD scaling (NOT inflated when 2 memories instead of 1 are high!)."""
    x = np.asarray(x, dtype=np.float64)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med))) * 1.4826
    return (x - med) / max(mad, 1e-4)


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (x - float(x.mean())) / (float(x.std()) + 1e-8)


def run_eval(pt_path: Path) -> None:
    obj = torch.load(pt_path, map_location="cpu", weights_only=False)
    model, mode, recs = obj["model"], obj["mode"], obj["recs"]
    print(f"\n================ CLEAN ZERO-PARAM TRIANGLE: {model} | {mode.upper()} (N={len(recs)}) ================")

    # Check raw vs robust_z vs zscore for Node Relevance & Pairwise Coupling!
    def _build_RE(v: Dict[str, Any], norm: str, n_kind: str, e_kind: str) -> Tuple[np.ndarray, np.ndarray]:
        tn = v["turn_node"]  # [M, 6, 10] -> local 0..5 = k_orig 2..7
        tp = v["turn_pair"]  # [M, M, 6, 5]
        sids = np.asarray(v["turn_sess_ids"], dtype=int)
        mask = sids[:, None] < sids[None, :]

        # Raw physical quantities (all from clean mid-late depths!)
        h_ctr = tn[:, 2:6, NI["qtok_mean_h_ctr"]].mean(axis=1)     # k_orig 4..7 (dominant +25-32pp gain!)
        h_max = tn[:, 2:6, NI["qtok_maxsim_h_ctr"]].mean(axis=1)   # k_orig 4..7
        v_max = tn[:, 1:5, NI["qtok_maxsim_v_ctr"]].mean(axis=1)   # k_orig 3..6
        qk = tn[:, 1:4, NI["qtok_sharp_qk"]].mean(axis=1)          # k_orig 3..5
        at = tn[:, 1:4, NI["qtok_sharp_attn"]].mean(axis=1)        # k_orig 3..5

        def _sc(x: np.ndarray) -> np.ndarray:
            if norm == "raw":
                return x.astype(np.float64)
            if norm == "mad":
                return robust_z(x)
            return zscore(x)

        if n_kind == "h_ctr_only":
            R = _sc(h_ctr)
        elif n_kind == "h_plus_qk":
            R = 0.5 * _sc(h_ctr) + 0.25 * _sc(qk) + 0.25 * _sc(at)
        elif n_kind == "h_v_qk":
            R = 0.35 * _sc(h_ctr) + 0.20 * _sc(h_max) + 0.20 * _sc(v_max) + 0.15 * _sc(qk) + 0.10 * _sc(at)
        else:
            raise ValueError(n_kind)

        # Pairwise centered mean hidden & value cosines + direct cross-attention!
        ph = tp[:, :, 2:6, PI["pair_mean_h_ctr"]].mean(axis=2)     # k_orig 4..7
        pv = tp[:, :, 0:5, PI["pair_mean_v_ctr"]].mean(axis=2)     # k_orig 2..6
        xa = tp[:, :, 0:4, PI["pair_multi_xattn"]].mean(axis=2).T  # j -> i

        def _scm(mat: np.ndarray) -> np.ndarray:
            vals = mat[mask]
            if vals.size <= 1:
                return np.zeros_like(mat, dtype=np.float64)
            if norm == "raw":
                return np.where(mask, mat.astype(np.float64), -1e9)
            if norm == "mad":
                med = float(np.median(vals))
                mad = max(float(np.median(np.abs(vals - med))) * 1.4826, 1e-4)
                return np.where(mask, (mat - med) / mad, -1e9)
            return np.where(mask, (mat - vals.mean()) / (vals.std() + 1e-8), -1e9)

        if e_kind == "hv_mean":
            E = 0.5 * _scm(ph) + 0.5 * _scm(pv)
        elif e_kind == "hv_xattn":
            E = 0.4 * _scm(ph) + 0.4 * _scm(pv) + 0.2 * _scm(xa)
        elif e_kind == "h_mean":
            E = _scm(ph)
        elif e_kind == "v_mean":
            E = _scm(pv)
        else:
            raise ValueError(e_kind)
        return R, E

    print("  Config                                       | Turn(Old/New/BOTH) | Sess(Old/New/BOTH) | Swap(TB/SB) | STALE>VC | STALE>SW")
    configs = [
        ("Raw SingleArgmax(h_ctr_only)", "raw", "h_ctr_only", "hv_mean", 0.0, "single"),
        ("MAD SingleArgmax(h_v_qk)", "mad", "h_v_qk", "hv_mean", 0.0, "single"),
        ("MAD NodeOnly(h_ctr_only, hybrid)", "mad", "h_ctr_only", "hv_mean", 0.0, "hybrid"),
        ("MAD NodeOnly(h_v_qk, hybrid)", "mad", "h_v_qk", "hv_mean", 0.0, "hybrid"),
        ("MAD EdgeOnly(hv_mean)", "mad", "h_v_qk", "hv_mean", 1.0, "edge_only"),
        ("Raw Tri(h_ctr + 0.5*hv_mean, min)", "raw", "h_ctr_only", "hv_mean", 0.5, "min"),
        ("Raw Tri(h_ctr + 0.5*hv_mean, hyb)", "raw", "h_ctr_only", "hv_mean", 0.5, "hybrid"),
        ("MAD Tri(h_ctr + 0.5*hv_mean, hyb)", "mad", "h_ctr_only", "hv_mean", 0.5, "hybrid"),
        ("MAD Tri(h_ctr + 0.7*hv_mean, hyb)", "mad", "h_ctr_only", "hv_mean", 0.7, "hybrid"),
        ("MAD Tri(h_plus_qk + 0.5*hv, hyb)", "mad", "h_plus_qk", "hv_mean", 0.5, "hybrid"),
        ("MAD Tri(h_v_qk + 0.5*hv_mean, hyb)", "mad", "h_v_qk", "hv_mean", 0.5, "hybrid"),
        ("MAD Tri(h_v_qk + 0.7*hv_mean, hyb)", "mad", "h_v_qk", "hv_mean", 0.7, "hybrid"),
        ("MAD Tri(h_v_qk + 0.7*hv_xattn, hyb)", "mad", "h_v_qk", "hv_xattn", 0.7, "hybrid"),
        ("MAD Tri(h_v_qk + 0.7*hv, min)", "mad", "h_v_qk", "hv_mean", 0.7, "min"),
        ("Zsc Tri(h_v_qk + 0.7*hv_mean, hyb)", "zscore", "h_v_qk", "hv_mean", 0.7, "hybrid"),
    ]
    for label, norm, nk, ek, lam, comb in configs:
        to, tn_, tb, so, sn_, sb, swtb, swsb = [], [], [], [], [], [], [], []
        scs_st, scs_vc, scs_sw = [], [], []
        for r in recs:
            po, pn = r["pos_old"], r["pos_new"]
            st, vc, sw = r["views"]["stale"], r["views"]["valid_ctrl"], r["views"]["query_swap"]
            io, inew = st["turn_idx_old"], st["turn_idx_new"]

            def _solve(v: Dict[str, Any]):
                R, E = _build_RE(v, norm, nk, ek)
                sids = v["turn_sess_ids"]
                if comb == "single":
                    u = int(np.argmax(R))
                    return -1, u, float(R[u]), -1, int(sids[u])
                M = len(R)
                bsc, bi, bj = -1e18, 0, 1
                for i in range(M):
                    for j in range(i + 1, M):
                        if sids[i] >= sids[j]:
                            continue
                        if comb == "min":
                            sc = float(min(R[i], R[j]) + lam * E[i, j])
                        elif comb == "hybrid":
                            sc = float(0.5 * (R[i] + R[j]) + 0.5 * min(R[i], R[j]) + lam * E[i, j])
                        elif comb == "edge_only":
                            sc = float(E[i, j])
                        else:
                            sc = float(R[i] + R[j] + lam * E[i, j])
                        if sc > bsc:
                            bsc, bi, bj = sc, i, j
                return bi, bj, bsc, int(sids[bi]), int(sids[bj])

            bi, bj, sc_st, si, sj = _solve(st)
            _, _, sc_vc, _, _ = _solve(vc)
            biw, bjw, sc_sw, siw, sjw = _solve(sw)
            to.append(float(bi == io)); tn_.append(float(bj == inew)); tb.append(float(bi == io and bj == inew))
            so.append(float(si == po)); sn_.append(float(sj == pn)); sb.append(float(si == po and sj == pn))
            swtb.append(float(biw == io and bjw == inew)); swsb.append(float(siw == po and sjw == pn))
            scs_st.append(sc_st); scs_vc.append(sc_vc); scs_sw.append(sc_sw)

        vc_auc = auroc([1] * len(scs_st) + [0] * len(scs_vc), scs_st + scs_vc) * 100.0
        sw_auc = auroc([1] * len(scs_st) + [0] * len(scs_sw), scs_st + scs_sw) * 100.0
        print(
            f"  {label:44s} | {np.mean(to)*100:4.1f}/{np.mean(tn_)*100:4.1f}/{np.mean(tb)*100:4.1f}%  "
            f"| {np.mean(so)*100:4.1f}/{np.mean(sn_)*100:4.1f}/{np.mean(sb)*100:4.1f}%  "
            f"| {np.mean(swtb)*100:4.1f}/{np.mean(swsb)*100:4.1f}% |  {vc_auc:5.1f}%  |  {sw_auc:5.1f}%"
        )

    # T1 vs T2 for best MAD Tri(h_v_qk + 0.5*hv_mean, hyb)
    print("  --- T1 vs T2 Breakdown: MAD Tri(h_v_qk + 0.5*hv_mean, hyb) ---")
    for ft in ("T1", "T2"):
        sub = [r for r in recs if r["type"] == ft]
        to, tn_, tb, so, sn_, sb, scs_st, scs_vc = [], [], [], [], [], [], [], []
        for r in sub:
            po, pn = r["pos_old"], r["pos_new"]
            st, vc = r["views"]["stale"], r["views"]["valid_ctrl"]
            io, inew = st["turn_idx_old"], st["turn_idx_new"]
            for iv, v in enumerate((st, vc)):
                R, E = _build_RE(v, "mad", "h_v_qk", "hv_mean")
                sids = v["turn_sess_ids"]
                M = len(R)
                bsc, bi, bj = -1e18, 0, 1
                for i in range(M):
                    for j in range(i + 1, M):
                        if sids[i] >= sids[j]:
                            continue
                        sc = float(0.5 * (R[i] + R[j]) + 0.5 * min(R[i], R[j]) + 0.5 * E[i, j])
                        if sc > bsc:
                            bsc, bi, bj = sc, i, j
                if iv == 0:
                    to.append(float(bi == io)); tn_.append(float(bj == inew)); tb.append(float(bi == io and bj == inew))
                    so.append(float(sids[bi] == po)); sn_.append(float(sids[bj] == pn)); sb.append(float(sids[bi] == po and sids[bj] == pn))
                    scs_st.append(bsc)
                else:
                    scs_vc.append(bsc)
        vc_auc = auroc([1] * len(scs_st) + [0] * len(scs_vc), scs_st + scs_vc) * 100.0
        print(
            f"  [{ft}] Turn {np.mean(to)*100:4.1f}/{np.mean(tn_)*100:4.1f}/{np.mean(tb)*100:4.1f}% "
            f"| Sess {np.mean(so)*100:4.1f}/{np.mean(sn_)*100:4.1f}/{np.mean(sb)*100:4.1f}% | STALE>VC={vc_auc:5.1f}%"
        )


if __name__ == "__main__":
    for p in sys.argv[1:]:
        run_eval(Path(p))
