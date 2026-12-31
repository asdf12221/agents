#!/usr/bin/env python3
"""Unified 0-Parameter Ultrametric Re-Entry + Local Fact-Peak Refinement (Lab v4 — CPU ~20s!).

Fixes BOTH exact bottlenecks found in Lab v3:
  1. Never divide dimensionless `Delta_reentry(j,i) = HV(j,i) - min_{t in (i,j]} HV(t,t-1)`
     by small-M MAD (which broke its 88.9%/98.3% AUROC down to 64.2%!). Instead use raw dimensionless
     `Delta_reentry` + `HV_raw` physical coupling floor alongside `M3_spec` (global + row specificity)!
  2. Ultrametric Local Fact-Peak Refinement (0 session IDs, 0 trained params!):
     Once a non-local re-entry pair `(u_a, u_b)` is located, refine each endpoint to the peak of
     `fact_sal` inside its own unbroken continuous topic neighborhood (walking left/right ONLY while
     `HV[t, t-1]` stays strictly above the cross-pair path bottleneck `C_path[u_b, u_a]` + margin,
     i.e., NEVER crossing a topic trough!).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.stale.biflow_v3_fast import compute_phys_priors
from experiments.stale.causal_chain_locator import smooth_robust_z, trace_causal_chain
from experiments.stale.lab_ultrametric_v3 import compute_ultrametric_features
from experiments.stale.probe_unified_lag_flat import load_cache


def ultrametric_local_refine(
    u: int,
    partner: int,
    HV: np.ndarray,
    C_path: np.ndarray,
    sal: np.ndarray,
    M: int,
    max_radius: int = 5,
) -> int:
    """100% session-free local mode-seeking inside `u`'s unbroken continuous dialogue neighborhood.

    A neighbor `t` belongs to `u`'s continuous local run iff every adjacent step between `u` and `t`
    has higher continuity `HV[k, k-1]` than the global/local trough threshold AND does not cross `partner`.
    Specifically, let `cut = max(C_path[max(u,partner), min(u,partner)] + 0.08, median_adj - 0.5*std_adj)`?
    Even cleaner (0 dataset constants!): `cut = 0.5 * (C_path_pair + HV_local_step)`, or simply walk left/right
    while `HV[k, k-1] > max(C_path_pair + 0.05, 0.05)` AND `HV[t, u] > C_path_pair + 0.05`!
    """
    i0, j0 = (u, partner) if u < partner else (partner, u)
    c_bot = float(C_path[j0, i0]) if j0 > i0 else 0.0
    # Continuous neighborhood boundary: strictly above the bottleneck separating u and partner,
    # AND bounded by median(adj_HV) - 0.35*std(adj_HV) so two merged blocks don't leak into each other!
    adj = np.array([HV[t, t - 1] for t in range(1, M)], dtype=np.float64) if M > 1 else np.zeros(1)
    cut = max(c_bot + 0.06, float(np.median(adj)) - 0.45 * float(np.std(adj)), 0.08)

    lo = u
    while lo > 0 and (u - lo) < max_radius and (lo - 1) != partner and float(HV[lo, lo - 1]) >= cut and float(HV[u, lo - 1]) >= cut - 0.08:
        lo -= 1
    hi = u
    while hi + 1 < M and (hi - u) < max_radius and (hi + 1) != partner and float(HV[hi + 1, hi]) >= cut and float(HV[hi + 1, u]) >= cut - 0.08:
        hi += 1

    # Pick highest fact_sal inside [lo, hi]
    best_t = u
    best_s = float(sal[u])
    for t in range(lo, hi + 1):
        if t == partner:
            continue
        if float(sal[t]) > best_s:
            best_s = float(sal[t])
            best_t = t
    return best_t


def eval_v4_on_row(r: Dict[str, Any]) -> Dict[str, Tuple[int, int, int, int, int]]:
    """Returns dict[method] -> (blk_a, blk_b, u_a, u_b, u_b2) where u_b2 is optional 2nd best turn near u_b for Rec@2."""
    M = r["Z_turn"].shape[0]
    sids = r["turn_sess_ids"]
    blks = r["orig_block_ids"]
    S = int(r["Z_sess"].shape[0])
    g = compute_ultrametric_features(r)
    M3, HV, D_re, C_path = g["M3"], g["HV"], g["D_re"], g["C_path"]
    M3_gz, HV_gz, M3_lag, HV_lag, M3_rowz = g["M3_gz"], g["HV_gz"], g["M3_lag"], g["HV_lag"], g["M3_rowz"]
    q_sal, fact_sal = g["q_sal"], g["fact_sal"]

    # Clean dimensionless Ultrametric Edge (NO small-M MAD blowup!):
    # `D_re` is in [-0.5, +1.0]: scale by universal cosine unit `0.20` (so D_re=+0.40 -> +2.0, D_re<=0 -> <=0)!
    # Combine with global + row-specific causal back-attention `M3_spec` and zero-floor `HV_gz`!
    M3_spec_gz = 0.60 * M3_gz + 0.40 * M3_rowz
    M3_spec_lag = 0.60 * M3_lag + 0.40 * M3_rowz
    D_re_unit = D_re / 0.20  # universal dimensionless cosine scale (invariant to M=20 vs M=163!)

    # Symmetric & causal edge matrices for flat search:
    # `E_flat`: strictly penalizes unbroken local chitchat (`D_re <= 0`), rewards non-local re-entry + causal back-attn!
    E_flat_lag = 0.45 * M3_spec_lag + 0.55 * D_re_unit
    E_flat_hyb = 0.40 * M3_spec_lag + 0.35 * D_re_unit + 0.25 * HV_gz
    # Strictly gated by D_re > 0 for unbroken-dialogue suppression (unless M3_lag >= 2.5 immediate sharp revision!)
    unbroken = (D_re <= 0.02) & (M3_lag < 2.5)
    E_flat_clean = np.where(unbroken, -2.5, E_flat_hyb)
    E_flat_clean2 = np.where(unbroken, -2.5, 0.45 * M3_spec_gz + 0.35 * D_re_unit + 0.20 * HV_gz)

    out: Dict[str, Tuple[int, int, int, int, int]] = {}

    def _second_turn_near(ub: int, ua: int) -> int:
        # Pick 2nd highest fact_sal within +-2 turns of ub (0 session IDs!)
        cands = [t for t in range(max(0, ub - 2), min(M, ub + 3)) if t != ub and t != ua]
        return max(cands, key=lambda t: float(fact_sal[t])) if cands else ub

    def _pack_flat(ua: int, ub: int, refine: bool = True) -> Tuple[int, int, int, int, int]:
        if ua > ub:
            ua, ub = ub, ua
        if refine:
            ua = ultrametric_local_refine(ua, ub, HV, C_path, fact_sal, M)
            ub = ultrametric_local_refine(ub, ua, HV, C_path, fact_sal, M)
            if ua > ub:
                ua, ub = ub, ua
        return (int(blks[ua]), int(blks[ub]), int(ua), int(ub), _second_turn_near(ub, ua))

    # =========================================================================
    # A. SESSION-AWARE 0-PARAM (Testing ZERO STALE loss + >=55% StateMem!)
    # =========================================================================
    if S >= 2:
        feats = dict(Z_turn=r["Z_turn"], R_turn=r["R_turn"], Z_sess=r["Z_sess"], R_sess=r["R_sess"],
                     Z_sess_maxturn=r["Z_sess_maxturn"], R_sess_maxturn=r["R_sess_maxturn"],
                     xa_turn_enr=r["xa_turn_enr"], turn_sess_ids=sids)
        phi0, _, _ = compute_phys_priors(feats, gran="sess")
        best_sc, sa, sb = -1e9, 0, 1
        for i in range(S):
            for j in range(i + 1, S):
                if float(phi0[i, j]) > best_sc:
                    best_sc, sa, sb = float(phi0[i, j]), i, j
        u_q = [int(np.where(sids == s)[0][int(np.argmax(q_sal[sids == s]))]) for s in range(S)]
        u_f = [int(np.where(sids == s)[0][int(np.argmax(fact_sal[sids == s]))]) for s in range(S)]

        def _s2_in(s_idx: int, u_best: int) -> int:
            ju = [int(x) for x in np.where(sids == s_idx)[0] if int(x) != u_best]
            return max(ju, key=lambda t: float(fact_sal[t])) if ju else u_best

        out["S0_old_D0_raw"] = (sa, sb, u_q[sa], u_q[sb], _s2_in(sb, u_q[sb]))
        m3_old = trace_causal_chain(feats, sa, sb, u_q[sa], u_q[sb], z_thr=1.35, max_hops=1, use_row_z=False, pure_turn_anchor=True)
        out["S1_old_D1_localZ"] = (int(m3_old["pair"][0]), int(m3_old["pair"][1]), int(m3_old["pair_turns"][0]), int(m3_old["pair_turns"][1]), _s2_in(int(m3_old["pair"][1]), int(m3_old["pair_turns"][1])))

        # NEW S2-S7: Keep original sharp column-standardized session ranking WHEN S>=2,
        # OR use Global+Row M3 + Dimensionless Physical Gate (HV_raw >= hv_min AND D_re >= dre_min)!
        # Compare BOTH: (a) Global+Row score + Dimensionless Gate, (b) Old local-z + Dimensionless Physical Gate!
        for name, hv_min, dre_min, m3_z_min, use_local_rank in [
            ("S2_globGate_hv22_d35", 0.22, 0.35, 1.25, False),
            ("S3_globGate_hv24_d40", 0.24, 0.40, 1.25, False),
            ("S4_globGate_hv20_d42", 0.20, 0.42, 1.20, False),
            ("S5_locZ_physGate_hv22_d35", 0.22, 0.35, 1.35, True),
            ("S6_locZ_physGate_hv24_d40", 0.24, 0.40, 1.35, True),
            ("S7_locZ_physGate_hv25_d42", 0.25, 0.42, 1.35, True),
        ]:
            ua0, ub0 = u_f[sa], u_f[sb]
            if use_local_rank:
                # Run exact same clean local z-score ranking, then verify candidate clears physical HV & D_re gate!
                m3_c = trace_causal_chain(feats, sa, sb, ua0, ub0, z_thr=m3_z_min, max_hops=1, use_row_z=False, pure_turn_anchor=True)
                s_lat, u_lat = int(m3_c["pair"][1]), int(m3_c["pair_turns"][1])
                if s_lat > sb:
                    ju = np.where(sids == s_lat)[0]
                    best_hv = float(HV[np.ix_(ju, [ua0, ub0])].max())
                    best_dr = float(D_re[np.ix_(ju, [ua0, ub0])].max())
                    best_m3 = float(M3[np.ix_(ju, [ua0, ub0])].max())
                    if best_hv >= hv_min and best_dr >= dre_min and best_m3 > 0.0:
                        # Refine turn inside s_lat using edge + fact_sal
                        sc_v = (0.55 * M3_gz + 0.45 * HV_gz)[np.ix_(ju, [ua0, ub0])].max(axis=1)
                        t_sc = 0.50 * smooth_robust_z(sc_v, range(ju.size)) + 0.50 * smooth_robust_z(fact_sal[ju], range(ju.size)) if ju.size > 1 else sc_v
                        u_lat = int(ju[int(np.argmax(t_sc))])
                        out[name] = (sb, s_lat, ub0, u_lat, _s2_in(s_lat, u_lat))
                    else:
                        out[name] = (sa, sb, ua0, ub0, _s2_in(sb, ub0))
                else:
                    out[name] = (sa, sb, ua0, ub0, _s2_in(sb, ub0))
            else:
                cands = []
                best_u = {}
                for s in range(sb + 1, S):
                    ju = np.where(sids == s)[0]
                    if ju.size == 0:
                        continue
                    e_v = (0.55 * M3_spec_gz + 0.45 * HV_gz)[np.ix_(ju, [ua0, ub0])].max(axis=1)
                    hv_v = HV[np.ix_(ju, [ua0, ub0])].max(axis=1)
                    dr_v = D_re[np.ix_(ju, [ua0, ub0])].max(axis=1)
                    m3_v = M3[np.ix_(ju, [ua0, ub0])].max(axis=1)
                    bi = int(np.argmax(e_v))
                    if float(e_v[bi]) >= m3_z_min and float(hv_v[bi]) >= hv_min and float(dr_v[bi]) >= dre_min and float(m3_v[bi]) > 0.0:
                        cands.append((s, float(e_v[bi])))
                        t_sc = 0.50 * smooth_robust_z(e_v, range(ju.size)) + 0.50 * smooth_robust_z(fact_sal[ju], range(ju.size)) if ju.size > 1 else e_v
                        best_u[s] = int(ju[int(np.argmax(t_sc))])
                if cands:
                    top_c = sorted(cands, key=lambda x: x[1], reverse=True)[:3]
                    s_lat = max(x[0] for x in top_c)
                    out[name] = (sb, s_lat, ub0, best_u[s_lat], _s2_in(s_lat, best_u[s_lat]))
                else:
                    out[name] = (sa, sb, ua0, ub0, _s2_in(sb, ub0))
    else:
        for k in ("S0_old_D0_raw", "S1_old_D1_localZ", "S2_globGate_hv22_d35", "S3_globGate_hv24_d40",
                  "S4_globGate_hv20_d42", "S5_locZ_physGate_hv22_d35", "S6_locZ_physGate_hv24_d40", "S7_locZ_physGate_hv25_d42"):
            out[k] = (-1, -1, 0, 0, 0)

    # =========================================================================
    # B. 100% FLAT 0-SESSION 0-PARAM ULTRAMETRIC RE-ENTRY + LOCAL FACT-PEAK!
    #    ZERO session IDs! Works IDENTICALLY on S=18, S=5, AND Same-Session S=1!
    # =========================================================================
    def _flat_ultra_v4(
        E_fwd: np.ndarray,
        E_pair: np.ndarray,
        sal: np.ndarray,
        thr_fwd: float,
        hv_min: float,
        dre_min: float,
        w_e_pair: float = 0.70,
        refine: bool = True,
        fallback_mode: str = "global_pair",
    ) -> Tuple[int, int, int, int, int]:
        u1 = int(np.argmax(sal))
        # Step 1: Forward Causal State-Update Tracing from `u1` with Dimensionless Ultrametric Physical Gate!
        later = []
        for v in range(u1 + 1, M):
            ev = float(E_fwd[v, u1])
            if ev >= thr_fwd and float(HV[v, u1]) >= hv_min and float(D_re[v, u1]) >= dre_min and float(M3[v, u1]) > 0.0:
                later.append((v, ev))
        if later:
            top_l = sorted(later, key=lambda x: x[1], reverse=True)[:4]
            v_lat = max(x[0] for x in top_l)
            return _pack_flat(u1, v_lat, refine=refine)

        # Step 2: No hidden low-query update after `u1` -> Recover the query-relevant conflict pair `(ua < ub)`!
        if fallback_mode == "1anc_partner":
            best_sc, ua, ub = -1e9, 0, min(1, M - 1)
            for v in range(M):
                if v == u1:
                    continue
                i, j = (v, u1) if v < u1 else (u1, v)
                sc_v = w_e_pair * float(E_pair[j, i]) + (1.0 - w_e_pair) * float(sal[v])
                if sc_v > best_sc:
                    best_sc, ua, ub = sc_v, i, j
            return _pack_flat(ua, ub, refine=refine)
        else:
            # Global Ultrametric Re-Entry Pair Triangle over ALL `(i < j)` (0 session IDs!)
            jj, ii = np.tril_indices(M, k=-1)
            qi, qj = sal[ii], sal[jj]
            # Smoothly cap extreme negative E_pair at -2.5 (unbroken dialogue turns get -2.5 penalty!)
            ep = np.clip(E_pair[jj, ii], -2.5, 4.0)
            sc = 0.45 * (qi + qj) + 0.45 * np.minimum(qi, qj) + w_e_pair * ep
            kb = int(np.argmax(sc))
            return _pack_flat(int(ii[kb]), int(jj[kb]), refine=refine)

    # Pure Dimensionless Ultrametric Edge for Forward Tracing: `0.55*M3_spec_gz + 0.45*HV_gz` gated by `D_re >= dre_min`!
    E_fwd_gz = 0.55 * M3_spec_gz + 0.45 * HV_gz
    E_fwd_lag = 0.55 * M3_spec_lag + 0.45 * HV_lag

    out["F1_v4_1anc_noref"] = _flat_ultra_v4(E_fwd_gz, E_flat_clean, fact_sal, thr_fwd=1.55, hv_min=0.20, dre_min=0.35, w_e_pair=0.50, refine=False, fallback_mode="1anc_partner")
    out["F2_v4_1anc_ref"] = _flat_ultra_v4(E_fwd_gz, E_flat_clean, fact_sal, thr_fwd=1.55, hv_min=0.20, dre_min=0.35, w_e_pair=0.50, refine=True, fallback_mode="1anc_partner")
    out["F3_v4_pair_noref"] = _flat_ultra_v4(E_fwd_gz, E_flat_clean, fact_sal, thr_fwd=1.55, hv_min=0.20, dre_min=0.35, w_e_pair=0.75, refine=False, fallback_mode="global_pair")
    out["F4_v4_pair_ref"] = _flat_ultra_v4(E_fwd_gz, E_flat_clean, fact_sal, thr_fwd=1.55, hv_min=0.20, dre_min=0.35, w_e_pair=0.75, refine=True, fallback_mode="global_pair")
    out["F5_v4_pair_ref_t14"] = _flat_ultra_v4(E_fwd_gz, E_flat_clean, fact_sal, thr_fwd=1.40, hv_min=0.20, dre_min=0.35, w_e_pair=0.80, refine=True, fallback_mode="global_pair")
    out["F6_v4_pair_ref_t16_d40"] = _flat_ultra_v4(E_fwd_gz, E_flat_clean, fact_sal, thr_fwd=1.60, hv_min=0.22, dre_min=0.40, w_e_pair=0.80, refine=True, fallback_mode="global_pair")
    out["F7_v4_pair_ref_we10"] = _flat_ultra_v4(E_fwd_gz, E_flat_clean, fact_sal, thr_fwd=1.50, hv_min=0.22, dre_min=0.38, w_e_pair=1.00, refine=True, fallback_mode="global_pair")
    out["F8_v4_pair_gz_ref"] = _flat_ultra_v4(E_fwd_gz, E_flat_clean2, fact_sal, thr_fwd=1.50, hv_min=0.22, dre_min=0.38, w_e_pair=0.90, refine=True, fallback_mode="global_pair")
    out["F9_v4_pair_lag_ref"] = _flat_ultra_v4(E_fwd_lag, E_flat_clean, fact_sal, thr_fwd=1.55, hv_min=0.22, dre_min=0.38, w_e_pair=0.90, refine=True, fallback_mode="global_pair")

    # Also test Ultra-Pure 2-Step Self-Induced Episode Partitioning from `D_re` (ZERO session IDs!):
    # Partition flat turns into continuous episodes strictly wherever adjacent `HV[t, t-1]` drops below
    # `med(adj) - 0.55*std(adj)` (a real topic boundary!), pick top `fact_sal` turn per auto-episode,
    # run the EXACT SAME 0-param `E_fwd_gz` + dimensionless gate over auto-episodes!
    adj = np.array([HV[t, t - 1] for t in range(1, M)], dtype=np.float64) if M > 1 else np.zeros(1)
    cut_ep = min(0.18, float(np.median(adj)) - 0.45 * float(np.std(adj)))
    ep_id = np.zeros(M, dtype=int)
    for t in range(1, M):
        ep_id[t] = ep_id[t - 1] + (1 if float(HV[t, t - 1]) < cut_ep else 0)
    n_ep = int(ep_id.max()) + 1
    if n_ep >= 2:
        ep_u = [int(np.where(ep_id == e)[0][int(np.argmax(fact_sal[ep_id == e]))]) for e in range(n_ep)]
        # Step 1: Forward from top-1 query anchor `u1` across auto-episodes!
        u1 = int(np.argmax(fact_sal))
        e1 = int(ep_id[u1])
        later_ep = []
        for e in range(e1 + 1, n_ep):
            ju = np.where(ep_id == e)[0]
            ev = E_fwd_gz[ju, u1]
            bi = int(np.argmax(ev))
            v = int(ju[bi])
            if float(ev[bi]) >= 1.50 and float(HV[v, u1]) >= 0.22 and float(D_re[v, u1]) >= 0.38 and float(M3[v, u1]) > 0.0:
                later_ep.append((e, float(ev[bi]), ep_u[e]))
        if later_ep:
            top_l = sorted(later_ep, key=lambda x: x[1], reverse=True)[:4]
            _, _, v_lat = max(top_l, key=lambda x: x[0])
            out["F10_autoEp_ultra"] = _pack_flat(u1, v_lat, refine=False)
        else:
            # Global pair over auto-episodes using pure `fact_sal` + `E_flat_clean`!
            best_s, ea, eb = -1e9, 0, 1
            for i in range(n_ep):
                for j in range(i + 1, n_ep):
                    ui, uj = ep_u[i], ep_u[j]
                    sc = 0.45 * (fact_sal[ui] + fact_sal[uj]) + 0.45 * min(fact_sal[ui], fact_sal[uj]) + 0.85 * float(np.clip(E_flat_clean[uj, ui], -2.0, 4.0))
                    if sc > best_s:
                        best_s, ea, eb = sc, i, j
            out["F10_autoEp_ultra"] = _pack_flat(ep_u[ea], ep_u[eb], refine=False)
    else:
        out["F10_autoEp_ultra"] = out["F7_v4_pair_ref_we10"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", type=Path, required=True)
    ap.add_argument("--models", type=str, default="llama32_3b,qwen3_4b")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    benches = ["statemem_a", "stale_syn", "stale_off", "stale_samesess_s1"]
    all_res: Dict[str, Any] = {}

    for m in models:
        caches = {}
        for b in benches:
            cdir = args.cache_root / f"cache4r_{b}_{m}"
            if (cdir / "manifest.json").exists():
                caches[b] = load_cache(cdir)
        res_m: Dict[str, Dict[str, Any]] = {}
        mnames: List[str] = []
        for b, rows in caches.items():
            preds = [eval_v4_on_row(r) for r in rows]
            if not mnames:
                mnames = list(preds[0].keys())
            res_m[b] = {}
            is_sm = (b == "statemem_a")
            for mn in mnames:
                if is_sm:
                    bl = np.mean([p[mn][0] != p[mn][1] and p[mn][0] in r["event_sessions"] and p[mn][1] == r["target_latest"] for p, r in zip(preds, rows)]) * 100
                    lb = np.mean([p[mn][1] == r["target_latest"] for p, r in zip(preds, rows)]) * 100
                    cb = np.mean([p[mn][0] != p[mn][1] and p[mn][0] in r["event_sessions"] and p[mn][1] in r["event_sessions"] for p, r in zip(preds, rows)]) * 100
                    res_m[b][mn] = dict(BL=round(float(bl), 1), LB=round(float(lb), 1), CB=round(float(cb), 1))
                else:
                    tn = np.mean([p[mn][3] == r["gt_turns"][1] for p, r in zip(preds, rows)]) * 100
                    tn2 = np.mean([r["gt_turns"][1] in (p[mn][3], p[mn][4]) for p, r in zip(preds, rows)]) * 100
                    bn = np.mean([p[mn][1] == r["target_latest"] for p, r in zip(preds, rows)]) * 100
                    bb = np.mean([p[mn][0] == r["event_sessions"][0] and p[mn][1] == r["event_sessions"][1] for p, r in zip(preds, rows)]) * 100
                    res_m[b][mn] = dict(TN=round(float(tn), 1), TN2=round(float(tn2), 1), BN=round(float(bn), 1), BB=round(float(bb), 1))
        all_res[m] = res_m
        print(f"\n================ [ULTRAMETRIC V4 SCORECARD] {m} ================")
        hdr = f"{'Method':26s} | {'StateMem(BL/LB/CB)':18s} | {'STALE_Syn(TN/T2/BN/BB)':23s} | {'STALE_Off(TN/T2/BN/BB)':23s} | {'SameSess_S1(TN/T2/BN/BB)':24s}"
        print(hdr)
        print("-" * len(hdr))
        for mn in mnames:
            sm = res_m.get("statemem_a", {}).get(mn, {})
            sy = res_m.get("stale_syn", {}).get(mn, {})
            of = res_m.get("stale_off", {}).get(mn, {})
            s1 = res_m.get("stale_samesess_s1", {}).get(mn, {})
            c_sm = f"{sm.get('BL',0):5.1f}/{sm.get('LB',0):5.1f}/{sm.get('CB',0):4.1f}" if sm else "-"
            c_sy = f"{sy.get('TN',0):4.1f}/{sy.get('TN2',0):4.1f}/{sy.get('BN',0):4.1f}/{sy.get('BB',0):4.1f}" if sy else "-"
            c_of = f"{of.get('TN',0):4.1f}/{of.get('TN2',0):4.1f}/{of.get('BN',0):4.1f}/{of.get('BB',0):4.1f}" if of else "-"
            c_s1 = f"{s1.get('TN',0):4.1f}/{s1.get('TN2',0):4.1f}/{s1.get('BN',0):4.1f}/{s1.get('BB',0):4.1f}" if s1 else "-"
            print(f"{mn:26s} | {c_sm:18s} | {c_sy:23s} | {c_of:23s} | {c_s1:24s}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(all_res, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
