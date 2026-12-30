#!/usr/bin/env python3
"""2-second Zero-Parameter Test of:
  1. Bimodality Conservation Law (`R_(2) - R_(3)` and `R_(2)/R_(1)`) for 100% ZERO-STYLE STALE vs Valid-Control!
  2. Hierarchical Session-Triangle -> Within-Session Turn Pinpointing (Zero Trained Params!)
"""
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


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (x - float(x.mean())) / (float(x.std()) + 1e-8) if x.size > 1 else np.zeros_like(x)


def sess_agg_features(v: Dict[str, Any], k_sess: int = 5) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate turn-level clean physics to Session-level (top-1 / top-2 turn max per session) + Turn salience."""
    tn = v["turn_node"]  # [M, 6, 10] (k_orig 2..7)
    tp = v["turn_pair"]  # [M, M, 6, 5]
    sids = np.asarray(v["turn_sess_ids"], dtype=int)

    # Turn-level raw relevance (scale-preserving centered cosines!)
    h_ctr = tn[:, 2:6, NI["qtok_mean_h_ctr"]].mean(axis=1)
    h_max = tn[:, 2:6, NI["qtok_maxsim_h_ctr"]].mean(axis=1)
    v_max = tn[:, 1:5, NI["qtok_maxsim_v_ctr"]].mean(axis=1)
    qk = tn[:, 1:4, NI["qtok_sharp_qk"]].mean(axis=1)
    at = tn[:, 1:4, NI["qtok_sharp_attn"]].mean(axis=1)

    # Turn salience for pinpointing inside a chosen session (z-scored across all turns)
    t_sal = 0.40 * zscore(h_ctr) + 0.20 * zscore(h_max) + 0.15 * zscore(v_max) + 0.15 * zscore(qk) + 0.10 * zscore(at)
    # Scale-preserving raw turn relevance (ONLY centered cosines + sharp_qk!)
    t_raw = h_ctr  # pure [-1, +1] centered cosine!

    # Session-level relevance: MAX turn relevance inside each session (fact sits in ONE key turn!)
    s_raw_h = np.full(k_sess, -1e9, dtype=np.float64)
    s_sal = np.full(k_sess, -1e9, dtype=np.float64)
    for s in range(k_sess):
        idx = np.where(sids == s)[0]
        if idx.size > 0:
            s_raw_h[s] = float(np.max(t_raw[idx]))
            s_sal[s] = float(np.max(t_sal[idx]))

    # Session-level pairwise coupling: MAX cross-turn centered cosine between session a and session b!
    ph = tp[:, :, 2:6, PI["pair_mean_h_ctr"]].mean(axis=2)
    pv = tp[:, :, 0:5, PI["pair_mean_v_ctr"]].mean(axis=2)
    p_comb = 0.5 * ph + 0.5 * pv
    E_sess = np.full((k_sess, k_sess), -1e9, dtype=np.float64)
    for a in range(k_sess):
        ia = np.where(sids == a)[0]
        for b in range(a + 1, k_sess):
            ib = np.where(sids == b)[0]
            if ia.size > 0 and ib.size > 0:
                sub = p_comb[np.ix_(ia, ib)]
                # Top-2 mean cross-turn coupling between session a and session b
                flat = np.sort(sub.ravel())[::-1]
                E_sess[a, b] = float(flat[: min(2, flat.size)].mean())
    return s_raw_h, s_sal, E_sess, t_sal


def test_file(pt_path: Path) -> None:
    obj = torch.load(pt_path, map_location="cpu", weights_only=False)
    model, mode, recs = obj["model"], obj["mode"], obj["recs"]
    print(f"\n================ BIMODALITY LAW & HIERARCHICAL PHYSICS: {model} | {mode.upper()} (N={len(recs)}) ================")

    # 1. Bimodality Conservation Law for STALE vs Valid-Control (100% Zero-Param!)
    laws = {
        "R_(2) raw_h (2nd-best session cos)": [],
        "R_(2) - R_(3) raw_h (Bimodality Gap)": [],
        "R_(2) - med(R) raw_h": [],
        "(R_(2)-med)/(R_(1)-med) raw_h (Ratio)": [],
        "R_(2) - R_(3) multi_sal": [],
        "(R_(2)-R_(3)) + 0.5*E(top2) [Tri-Bimodal]": [],
        "R_(2)_raw + 0.5*E_raw(top2)": [],
    }
    vc_laws = {k: [] for k in laws}
    sw_laws = {k: [] for k in laws}

    def _compute_laws(v: Dict[str, Any]) -> Dict[str, float]:
        s_raw, s_sal, E_s, _ = sess_agg_features(v)
        ord_r = np.argsort(s_raw)[::-1]
        sr = s_raw[ord_r]
        ord_s = np.argsort(s_sal)[::-1]
        ss = s_sal[ord_s]
        a, b = min(int(ord_r[0]), int(ord_r[1])), max(int(ord_r[0]), int(ord_r[1]))
        e12 = float(E_s[a, b])
        med_r = float(np.median(sr))
        # Also edge excess over median off-diag edge
        off = E_s[np.triu_indices(5, 1)]
        e_exc = e12 - float(np.median(off))
        return {
            "R_(2) raw_h (2nd-best session cos)": float(sr[1]),
            "R_(2) - R_(3) raw_h (Bimodality Gap)": float(sr[1] - sr[2]),
            "R_(2) - med(R) raw_h": float(sr[1] - med_r),
            "(R_(2)-med)/(R_(1)-med) raw_h (Ratio)": float((sr[1] - med_r) / max(sr[0] - med_r, 1e-4)),
            "R_(2) - R_(3) multi_sal": float(ss[1] - ss[2]),
            "(R_(2)-R_(3)) + 0.5*E(top2) [Tri-Bimodal]": float((sr[1] - sr[2]) + 0.5 * e_exc),
            "R_(2)_raw + 0.5*E_raw(top2)": float(sr[1] + 0.5 * e12),
        }

    for r in recs:
        for dst, vk in ((laws, "stale"), (vc_laws, "valid_ctrl"), (sw_laws, "query_swap")):
            vals = _compute_laws(r["views"][vk])
            for k, val in vals.items():
                dst[k].append(val)

    print("  [1] STALE vs VALID-CONTROL & QUERY-SWAP (ZERO TRAINED PARAMS!):")
    print("  Bimodality Law                                | STALE>ValidCtrl AUC | STALE>Swap AUC | T1 STALE>VC | T2 STALE>VC")
    t1_idx = [i for i, r in enumerate(recs) if r["type"] == "T1"]
    t2_idx = [i for i, r in enumerate(recs) if r["type"] == "T2"]
    for k in laws:
        st_v, vc_v, sw_v = laws[k], vc_laws[k], sw_laws[k]
        a_vc = auroc([1] * len(st_v) + [0] * len(vc_v), st_v + vc_v) * 100.0
        a_sw = auroc([1] * len(st_v) + [0] * len(sw_v), st_v + sw_v) * 100.0
        a_t1 = auroc([1] * len(t1_idx) + [0] * len(t1_idx), [st_v[i] for i in t1_idx] + [vc_v[i] for i in t1_idx]) * 100.0
        a_t2 = auroc([1] * len(t2_idx) + [0] * len(t2_idx), [st_v[i] for i in t2_idx] + [vc_v[i] for i in t2_idx]) * 100.0
        print(f"  {k:45s} |        {a_vc:5.1f}%       |     {a_sw:5.1f}%     |    {a_t1:5.1f}%   |    {a_t2:5.1f}%")

    # 2. Hierarchical Session-Triangle -> Within-Session Turn Pinpointing (Zero Params!)
    print("\n  [2] HIERARCHICAL SESSION -> WITHIN-SESSION TURN PINPOINTING (Zero Params!):")
    print("  Config                         | Sess(Old/New/BOTH) | Turn(Old/New/BOTH) | Swap(SB/TB) | T1 Turn(O/N/B) | T2 Turn(O/N/B)")
    for label, lam in (("Hier NodeOnly (lam=0.0)", 0.0), ("Hier Tri (lam=0.5)", 0.5), ("Hier Tri (lam=1.0)", 1.0), ("Hier Tri (lam=1.5)", 1.5)):
        so, sn, sb, to, tn_, tb, sws, swt = [], [], [], [], [], [], [], []
        t1_o, t1_n, t1_b, t2_o, t2_n, t2_b = [], [], [], [], [], []
        for r in recs:
            po, pn = r["pos_old"], r["pos_new"]
            st, sw = r["views"]["stale"], r["views"]["query_swap"]
            io, inew = st["turn_idx_old"], st["turn_idx_new"]

            def _hier(v: Dict[str, Any]):
                s_raw, s_sal, E_s, t_sal = sess_agg_features(v)
                s_z = zscore(s_sal)
                off = E_s[np.triu_indices(5, 1)]
                Ez = (E_s - off.mean()) / (off.std() + 1e-8)
                bsc, sa, sb_ = -1e18, 0, 1
                for a in range(5):
                    for b in range(a + 1, 5):
                        sc = float(0.5 * (s_z[a] + s_z[b]) + 0.5 * min(s_z[a], s_z[b]) + lam * Ez[a, b])
                        if sc > bsc:
                            bsc, sa, sb_ = sc, a, b
                sids = np.asarray(v["turn_sess_ids"], dtype=int)
                ia = np.where(sids == sa)[0]
                ib = np.where(sids == sb_)[0]
                ti = int(ia[int(np.argmax(t_sal[ia]))])
                tj = int(ib[int(np.argmax(t_sal[ib]))])
                return sa, sb_, ti, tj

            sa, sb_, ti, tj = _hier(st)
            saw, sbw, tiw, tjw = _hier(sw)
            so.append(float(sa == po)); sn.append(float(sb_ == pn)); sb.append(float(sa == po and sb_ == pn))
            to.append(float(ti == io)); tn_.append(float(tj == inew)); tb.append(float(ti == io and tj == inew))
            sws.append(float(saw == po and sbw == pn)); swt.append(float(tiw == io and tjw == inew))
            if r["type"] == "T1":
                t1_o.append(float(ti == io)); t1_n.append(float(tj == inew)); t1_b.append(float(ti == io and tj == inew))
            else:
                t2_o.append(float(ti == io)); t2_n.append(float(tj == inew)); t2_b.append(float(ti == io and tj == inew))
        print(
            f"  {label:30s} | {np.mean(so)*100:4.1f}/{np.mean(sn)*100:4.1f}/{np.mean(sb)*100:4.1f}%  "
            f"| {np.mean(to)*100:4.1f}/{np.mean(tn_)*100:4.1f}/{np.mean(tb)*100:4.1f}%  "
            f"| {np.mean(sws)*100:4.1f}/{np.mean(swt)*100:4.1f}% "
            f"| {np.mean(t1_o)*100:4.1f}/{np.mean(t1_n)*100:4.1f}/{np.mean(t1_b)*100:4.1f}% "
            f"| {np.mean(t2_o)*100:4.1f}/{np.mean(t2_n)*100:4.1f}/{np.mean(t2_b)*100:4.1f}%"
        )


if __name__ == "__main__":
    for p in sys.argv[1:]:
        test_file(Path(p))
