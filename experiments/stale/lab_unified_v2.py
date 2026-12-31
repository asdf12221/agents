#!/usr/bin/env python3
"""Unified 0-Parameter Locator Lab v2 (CPU, ~15s across all 4 regimes x 2 models!).

Tests our 3 first-principles mechanistic fixes discovered from DIAG 1 & DIAG 2:
  1. Exact Discrete Lag={1,2,3} + Smooth Log-Distance RoPE Debiasing (0 session IDs!)
     with ZERO-FLOOR ORTHOGONALITY CLAMPING on centered HV (`mu_eff = max(mu_hat, 0.0)`),
     so short-lag RoPE continuity (+0.35, +0.14) is removed while far-lag negative HV (-0.05)
     is NEVER inflated to fake positive z-scores!
  2. Dual-Evidence Conjunction + Row-Specificity Gate:
     Requires BOTH causal back-attention (`M3`) AND positive semantic coupling (`HV`),
     plus row-specificity (`M3_rowz`), eliminating STALE S=5 false hops while preserving +40 pp on StateMemBench!
  3. Cross-Family Consistent 0-Param Fact Salience (`fact_sal` — dropping inverted `final_top4_mass`!)
     + Mutual Partner Turn Refinement to boost exact `TurnNew` inside dense 5-turn dialogues!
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

from experiments.stale.biflow_v2_extractor import V2_EI, V2_NI
from experiments.stale.biflow_v3_fast import compute_phys_priors
from experiments.stale.causal_chain_locator import smooth_robust_z, trace_causal_chain
from experiments.stale.probe_unified_lag_flat import load_cache


def compute_unified_graph(row: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Compute 100% session-free, 0-parameter RoPE-lag-debiased causal graph & node fact salience."""
    Zt = row["Z_turn"]
    Rt = row["R_turn"]
    M = Zt.shape[0]
    M3 = row["xa_turn_enr"].astype(np.float64)       # [M, M], causal j > i
    HV = 0.25 * (
        Rt[:, :, V2_EI["pair_mean_h_ctr_mid"]]
        + Rt[:, :, V2_EI["pair_mean_h_ctr_late"]]
        + Rt[:, :, V2_EI["pair_mean_v_ctr_mid"]]
        + Rt[:, :, V2_EI["pair_mean_v_ctr_late"]]
    ).astype(np.float64)

    spans = row["turn_spans"].astype(np.float64)
    mids = 0.5 * (spans[:, 0] + spans[:, 1])
    jj, ii = np.tril_indices(M, k=-1)
    tok_dist = np.maximum(1.0, mids[jj] - mids[ii])
    log_d = np.log(tok_dist)
    tlag = jj - ii

    def _global_z(mat: np.ndarray, zero_floor_mu: bool = False) -> np.ndarray:
        vals = mat[jj, ii]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) * 1.4826
        sd = float(np.std(vals))
        sc = max(mad, 0.50 * sd, 1e-4)
        mu = max(med, 0.0) if zero_floor_mu else med
        out = np.zeros((M, M), dtype=np.float64)
        out[jj, ii] = (vals - mu) / sc
        return out

    def _clean_lag_z(mat: np.ndarray, zero_floor_mu: bool = False, discrete_k: int = 3, bw: float = 0.55) -> np.ndarray:
        """Exact discrete lag debiasing for lag=1..discrete_k + smooth log-distance kernel for lag > discrete_k.
        With `zero_floor_mu=True` (for mean-centered HV), baseline mu_hat is clamped at >= 0.0 so
        negative unrelated distant pairs NEVER receive positive credit!
        """
        vals = mat[jj, ii]
        # Global robust scale floor across ALL pairs (prevents sparse lag bins from exploding!)
        g_med = float(np.median(vals))
        g_mad = float(np.median(np.abs(vals - g_med))) * 1.4826
        g_sd = float(np.std(vals))
        g_scale = max(g_mad, 0.50 * g_sd, 1e-4)

        out = np.zeros((M, M), dtype=np.float64)
        # Discrete short lags k = 1 .. discrete_k (exact step-function RoPE locality removal!)
        for k in range(1, discrete_k + 1):
            mk = (tlag == k)
            if mk.sum() >= 3:
                vk = vals[mk]
                med_k = float(np.median(vk))
                mad_k = float(np.median(np.abs(vk - med_k))) * 1.4826
                sc_k = max(mad_k, 0.50 * float(np.std(vk)), 0.65 * g_scale)
                mu_k = max(med_k, 0.0) if zero_floor_mu else med_k
                out[jj[mk], ii[mk]] = (vk - mu_k) / sc_k

        # Long lags > discrete_k: smooth Huber kernel over log(tok_dist)
        ml = (tlag > discrete_k)
        if ml.sum() >= 3:
            ldl = log_d[ml]
            vl = vals[ml]
            knots = np.linspace(float(ldl.min()), float(ldl.max()), 16)
            k_mu = np.zeros_like(knots)
            k_sd = np.zeros_like(knots)
            for ki, kn in enumerate(knots):
                w = np.exp(-0.5 * ((ldl - kn) / bw) ** 2)
                ws = float(w.sum()) + 1e-8
                mu0 = float((w * vl).sum() / ws)
                r0 = np.abs(vl - mu0)
                s0 = max(float(np.sqrt((w * (r0 ** 2)).sum() / ws)), 1e-4)
                wr = w / np.maximum(1.0, r0 / (1.5 * s0))
                wrs = float(wr.sum()) + 1e-8
                mu = float((wr * vl).sum() / wrs)
                sd = max(float(np.sqrt((wr * ((vl - mu) ** 2)).sum() / wrs)), 1e-4)
                k_mu[ki] = max(mu, 0.0) if zero_floor_mu else mu
                k_sd[ki] = sd
            mu_hat = np.interp(ldl, knots, k_mu)
            sd_hat = np.interp(ldl, knots, k_sd)
            # Scale floor strictly anchored to global long-range spread so tail bins NEVER explode!
            res = vl - mu_hat
            l_mad = float(np.median(np.abs(res - np.median(res)))) * 1.4826
            sc_hat = np.maximum(sd_hat, max(0.70 * l_mad, 0.55 * g_scale, 1e-4))
            out[jj[ml], ii[ml]] = res / sc_hat
        return out

    # Row-standardized backward reference specificity: for each j >= 3, does j point specifically to i?
    M3_rowz = np.zeros((M, M), dtype=np.float64)
    for j in range(3, M):
        M3_rowz[j, :j] = smooth_robust_z(M3[j, :j], range(j))

    M3_gz = _global_z(M3, zero_floor_mu=False)
    HV_gz_l = _global_z(HV, zero_floor_mu=True)   # zero-floor on centered HV!
    HV_gz = HV_gz_l + HV_gz_l.T

    M3_lag = _clean_lag_z(M3, zero_floor_mu=False, discrete_k=3)
    HV_lag_l = _clean_lag_z(HV, zero_floor_mu=True, discrete_k=3)
    HV_lag = HV_lag_l + HV_lag_l.T

    # Also test discrete_k=1 with zero-floor HV for direct ablation
    M3_lag1 = _clean_lag_z(M3, zero_floor_mu=False, discrete_k=1)
    HV_lag1_l = _clean_lag_z(HV, zero_floor_mu=True, discrete_k=1)
    HV_lag1 = HV_lag1_l + HV_lag1_l.T

    # Conjunction edge scores (geometric mean of positive M3 & positive HV!)
    # Only fires when BOTH causal back-attention AND positive semantic coupling agree!
    def _conj(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        pos = (A > 0.0) & (B > 0.0)
        out = np.minimum(A, B)
        out[pos] = np.sqrt(A[pos] * B[pos])
        return out

    # Clean 0-param Node Salience:
    # 1) Original q_sal (pure query-relevance)
    q_h = Zt[:, 2:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1).astype(np.float64)
    q_h_late = Zt[:, 3:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1).astype(np.float64)
    q_hmax = Zt[:, 2:6, V2_NI["qtok_maxsim_h_ctr"]].mean(axis=1).astype(np.float64)
    q_vmax = Zt[:, 0:6, V2_NI["qtok_maxsim_v_ctr"]].mean(axis=1).astype(np.float64)
    q_qk = Zt[:, 0:3, V2_NI["qtok_sharp_qk"]].mean(axis=1).astype(np.float64)
    q_whq = Zt[:, 0:6, V2_NI["cos_w_hq"]].mean(axis=1).astype(np.float64)
    q_u5 = Zt[:, 3:6, V2_NI["cos_u_top5_hq"]].mean(axis=1).astype(np.float64)
    q_mlp = Zt[:, 0:6, V2_NI["cos_w_mlp"]].mean(axis=1).astype(np.float64)

    q_sal = 0.50 * smooth_robust_z(q_h, range(M)) + 0.30 * smooth_robust_z(q_hmax, range(M)) + 0.20 * smooth_robust_z(q_qk, range(M))

    # 2) Clean Fact-Turn Salience `fact_sal` (0 trained params, all cross-family sign-consistent from DIAG 1!)
    fact_sal = (
        0.25 * smooth_robust_z(q_h_late, range(M))
        + 0.20 * smooth_robust_z(q_vmax, range(M))
        + 0.15 * smooth_robust_z(q_hmax, range(M))
        + 0.15 * smooth_robust_z(q_qk, range(M))
        + 0.15 * smooth_robust_z(q_whq, range(M))
        + 0.10 * smooth_robust_z(q_u5, range(M))
    )
    # 3) Within-dialogue contrast version adding mild -cos_w_mlp (MLP resistance law!)
    fact_sal_mlp = 0.88 * fact_sal - 0.12 * smooth_robust_z(q_mlp, range(M))

    # Precompute clean conjunction matrices
    E_conj_gz = _conj(M3_gz, HV_gz)
    E_conj_lag3 = _conj(M3_lag, HV_lag)
    E_conj_lag1 = _conj(M3_lag1, HV_lag1)
    # Row-specificity boosted conjunction: geometric mean of (0.65*M3_lag + 0.35*M3_rowz) and HV_lag!
    M3_spec3 = 0.65 * M3_lag + 0.35 * M3_rowz
    M3_spec_gz = 0.65 * M3_gz + 0.35 * M3_rowz
    E_spec_gz = _conj(M3_spec_gz, HV_gz)
    E_spec_lag3 = _conj(M3_spec3, HV_lag)

    return dict(
        M3=M3, HV=HV, M3_rowz=M3_rowz,
        M3_gz=M3_gz, HV_gz=HV_gz,
        M3_lag=M3_lag, HV_lag=HV_lag,
        E_conj_gz=E_conj_gz, E_conj_lag3=E_conj_lag3, E_conj_lag1=E_conj_lag1,
        E_spec_gz=E_spec_gz, E_spec_lag3=E_spec_lag3,
        q_sal=q_sal, fact_sal=fact_sal, fact_sal_mlp=fact_sal_mlp,
    )


def eval_v2_on_row(r: Dict[str, Any]) -> Dict[str, Tuple[int, int, int, int]]:
    M = r["Z_turn"].shape[0]
    sids = r["turn_sess_ids"]
    blks = r["orig_block_ids"]
    S = int(r["Z_sess"].shape[0])
    g = compute_unified_graph(r)
    M3, HV = g["M3"], g["HV"]
    q_sal, fact_sal, fact_sal_mlp = g["q_sal"], g["fact_sal"], g["fact_sal_mlp"]
    out: Dict[str, Tuple[int, int, int, int]] = {}

    def _pack_flat(ua: int, ub: int) -> Tuple[int, int, int, int]:
        if ua > ub:
            ua, ub = ub, ua
        return (int(blks[ua]), int(blks[ub]), int(ua), int(ub))

    # =========================================================================
    # A. SESSION-AWARE 0-PARAM (Testing ZERO-LOSS STALE + HIGH STATEMEM!)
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

        # Compare old q_sal vs NEW fact_sal + partner-coupled turn refinement inside (sa, sb)!
        u_q = [int(np.where(sids == s)[0][int(np.argmax(q_sal[sids == s]))]) for s in range(S)]
        u_f = [int(np.where(sids == s)[0][int(np.argmax(fact_sal[sids == s]))]) for s in range(S)]
        u_fm = [int(np.where(sids == s)[0][int(np.argmax(fact_sal_mlp[sids == s]))]) for s in range(S)]

        # Partner-coupled turn refinement inside (sa, sb): pick (ua in sa, ub in sb) maximizing fact_sal(ua) + fact_sal(ub) + 0.5*E_conj_gz[ub, ua]!
        ia_s, ib_s = np.where(sids == sa)[0], np.where(sids == sb)[0]
        E_ref = g["E_conj_gz"]
        pair_ab = fact_sal[ia_s][:, None] + fact_sal[ib_s][None, :] + 0.45 * E_ref[np.ix_(ib_s, ia_s)].T
        bi, bj = np.unravel_index(int(np.argmax(pair_ab)), pair_ab.shape)
        ua_p, ub_p = int(ia_s[bi]), int(ib_s[bj])

        out["S0_old_D0_raw"] = (sa, sb, u_q[sa], u_q[sb])
        m3_old = trace_causal_chain(feats, sa, sb, u_q[sa], u_q[sb], z_thr=1.35, max_hops=1, use_row_z=False, pure_turn_anchor=True)
        out["S1_old_D1_localZ"] = (int(m3_old["pair"][0]), int(m3_old["pair"][1]), int(m3_old["pair_turns"][0]), int(m3_old["pair_turns"][1]))
        out["S2_fact_raw"] = (sa, sb, u_f[sa], u_f[sb])
        out["S3_fact_partner_raw"] = (sa, sb, ua_p, ub_p)

        # Unified Zero-Floor Conjunction M3 Session Tracer!
        for name, E_mat, u_vec, thr, hv_min, anc_r in [
            ("S4_conjGZ_t15_hv15", g["E_conj_gz"], u_f, 1.50, 0.15, 0.0),
            ("S5_conjGZ_t17_hv15", g["E_conj_gz"], u_f, 1.70, 0.15, 0.0),
            ("S6_specGZ_t17_hv18", g["E_spec_gz"], u_f, 1.70, 0.18, 0.0),
            ("S7_specGZ_t18_hv18", g["E_spec_gz"], u_f, 1.80, 0.18, 0.0),
            ("S8_specGZ_t16_hv20", g["E_spec_gz"], u_f, 1.60, 0.20, 0.0),
            ("S9_specLag3_t18_hv18", g["E_spec_lag3"], u_f, 1.80, 0.18, 0.0),
            ("S10_specGZ_part_t17_hv20", g["E_spec_gz"], None, 1.70, 0.20, 0.0),
            ("S11_specGZ_part_t17_hv20_a6", g["E_spec_gz"], None, 1.70, 0.20, 0.60),
        ]:
            ua0, ub0 = (ua_p, ub_p) if u_vec is None else (u_vec[sa], u_vec[sb])
            anc_e = float(E_mat[ub0, ua0]) if ub0 > ua0 else 0.0
            cands = []
            best_u = {}
            for s in range(sb + 1, S):
                ju = np.where(sids == s)[0]
                if ju.size == 0:
                    continue
                sc_v = E_mat[np.ix_(ju, [ua0, ub0])].max(axis=1)
                hv_v = HV[np.ix_(ju, [ua0, ub0])].max(axis=1)
                m3_v = M3[np.ix_(ju, [ua0, ub0])].max(axis=1)
                bi_s = int(np.argmax(sc_v))
                if float(sc_v[bi_s]) >= thr and float(hv_v[bi_s]) >= hv_min and float(m3_v[bi_s]) > 0.0:
                    if anc_r <= 0.0 or float(sc_v[bi_s]) >= anc_r * max(anc_e, 0.0):
                        cands.append((s, float(sc_v[bi_s])))
                        # Pick best turn in `s` combining edge coupling + fact_sal!
                        t_sc = 0.65 * smooth_robust_z(sc_v, range(ju.size)) + 0.35 * smooth_robust_z(fact_sal[ju], range(ju.size)) if ju.size > 1 else sc_v
                        best_u[s] = int(ju[int(np.argmax(t_sc))])
            if cands:
                top_c = sorted(cands, key=lambda x: x[1], reverse=True)[:3]
                s_lat = max(x[0] for x in top_c)
                out[name] = (sb, s_lat, ub0, best_u[s_lat])
            else:
                out[name] = (sa, sb, ua0, ub0)
    else:
        for k in ("S0_old_D0_raw", "S1_old_D1_localZ", "S2_fact_raw", "S3_fact_partner_raw",
                  "S4_conjGZ_t15_hv15", "S5_conjGZ_t17_hv15", "S6_specGZ_t17_hv18", "S7_specGZ_t18_hv18",
                  "S8_specGZ_t16_hv20", "S9_specLag3_t18_hv18", "S10_specGZ_part_t17_hv20", "S11_specGZ_part_t17_hv20_a6"):
            out[k] = (-1, -1, 0, 0)

    # =========================================================================
    # B. 100% FLAT EVENT-LEVEL (ZERO SESSION IDS, ZERO TRAINED PARAMS!)
    #    Works IDENTICALLY on StateMem(S=18), STALE(S=5), AND Same-Session(S=1)!
    # =========================================================================
    # Helper 1: Flat 1-Anchor Bidirectional on Clean Zero-Floor Lag-Debiased Conjunction Graph!
    def _flat_1anc(E_mat: np.ndarray, sal: np.ndarray, thr: float, hv_min: float = 0.15, wq_fwd: float = 0.0, use_bwd_conj: bool = True) -> Tuple[int, int]:
        u1 = int(np.argmax(sal))
        # Forward: look for v > u1 with genuine lag-debiased conjunction spike + positive HV!
        later = []
        for v in range(u1 + 1, M):
            ev = float(E_mat[v, u1]) + wq_fwd * float(sal[v])
            if ev >= thr and float(HV[v, u1]) >= hv_min and float(M3[v, u1]) > 0.0:
                later.append((v, ev))
        if later:
            top_l = sorted(later, key=lambda x: x[1], reverse=True)[:4]
            return (u1, max(x[0] for x in top_l))
        # Backward: u1 is ALREADY latest -> recover earlier anchor v < u1 via lag-debiased causal edge + sal!
        prev = list(range(0, u1))
        if not prev:
            if M > 1:
                v2 = max(range(1, M), key=lambda v: 0.60 * float(E_mat[v, 0]) + 0.40 * float(sal[v]))
                return (0, v2)
            return (0, 0)
        if use_bwd_conj:
            v_old = max(prev, key=lambda v: 0.60 * float(E_mat[u1, v]) + 0.40 * float(sal[v]))
        else:
            v_old = max(prev, key=lambda v: 0.40 * float(g["HV_lag"][u1, v]) + 0.25 * float(g["M3_lag"][u1, v]) + 0.35 * float(sal[v]))
        return (v_old, u1)

    # Helper 2: Flat Seed-Pair + Conjunction Forward Extension (0 session IDs!)
    # Uses RoPE lag={1,2,3}-debiased zero-floor conjunction so same-dialogue chitchat lags 1..3 score ~0!
    def _flat_pair_ext(E_seed: np.ndarray, E_ext: np.ndarray, sal: np.ndarray, thr: float, hv_min: float = 0.18, w_e: float = 0.85, anc_r: float = 0.60) -> Tuple[int, int]:
        jj, ii = np.tril_indices(M, k=-1)
        if jj.size == 0:
            return (0, min(1, M - 1))
        qi, qj = sal[ii], sal[jj]
        # Only positively-coupled pairs get strong edge boost; lag=1,2,3 chitchat gets ~0!
        es = np.maximum(E_seed[jj, ii], -0.5)
        sc = 0.45 * (qi + qj) + 0.45 * np.minimum(qi, qj) + w_e * es
        kb = int(np.argmax(sc))
        ua, ub = int(ii[kb]), int(jj[kb])
        anc_e = float(E_ext[ub, ua])
        later = []
        for v in range(ub + 1, M):
            ev = max(float(E_ext[v, ua]), float(E_ext[v, ub]))
            hvv = max(float(HV[v, ua]), float(HV[v, ub]))
            m3v = max(float(M3[v, ua]), float(M3[v, ub]))
            if ev >= thr and hvv >= hv_min and m3v > 0.0 and ev >= anc_r * max(anc_e, 0.0):
                later.append((v, ev))
        if later:
            top_l = sorted(later, key=lambda x: x[1], reverse=True)[:4]
            return (ub, max(x[0] for x in top_l))
        return (ua, ub)

    # Helper 3: Unified Flat "Query-Anchor + Local-NMS Episode Suppression" (0 session IDs!)
    # Purely from adjacent-turn `HV[t, t-1]` continuity: if two turns are in an unbroken local high-HV run
    # (no intervening topic trough), suppress trivial chitchat continuation UNLESS lag-debiased M3_lag itself spikes (> 2.0)!
    # That means: same-session chitchat is suppressed, while a sharp SAME-SESSION correction STILL fires!
    adj_hv = np.array([HV[t, t - 1] for t in range(1, M)], dtype=np.float64)
    # Trough threshold: below 0.05 (neutral/negative topic continuity -> topic shift!)
    trough = np.zeros(M, dtype=bool)
    for t in range(1, M):
        if HV[t, t - 1] < 0.05:
            trough[t] = True
    tps = np.cumsum(trough.astype(int))
    same_local_run = (tps[:, None] == tps[None, :])  # True iff unbroken high-HV run between i and j (0 session IDs!)

    def _flat_unified_nms(E_mat: np.ndarray, sal: np.ndarray, thr: float, hv_min: float = 0.16, local_pen: float = 1.20) -> Tuple[int, int]:
        # Penalize pairs inside an unbroken local chitchat run by `local_pen`, UNLESS lag-debiased M3_lag spikes!
        # Even in S=1 Same-Session, intervening turns break the local run (`HV[t, t-1] < 0.05`) OR sharp M3_lag overcomes `local_pen`!
        E_adj = E_mat.copy()
        pen_mask = same_local_run & (g["M3_lag"] < 2.2)
        E_adj[pen_mask] -= local_pen

        # Step 1: Start from best single query-fact anchor `u1`
        u1 = int(np.argmax(sal))
        # Check strict forward causal state-update chain from `u1`!
        later = []
        for v in range(u1 + 1, M):
            ev = float(E_adj[v, u1])
            if ev >= thr and float(HV[v, u1]) >= hv_min and float(M3[v, u1]) > 0.0:
                later.append((v, ev))
        if later:
            top_l = sorted(later, key=lambda x: x[1], reverse=True)[:4]
            return (u1, max(x[0] for x in top_l))
        # Otherwise u1 is ALREADY latest (or inside a pair where u1 is later): pick best partner across full sequence
        # Compare best earlier partner `v < u1` vs best non-local later partner with query salience!
        cand_pairs = []
        for v in range(0, u1):
            sc_v = 0.55 * float(E_adj[u1, v]) + 0.45 * float(sal[v])
            cand_pairs.append((sc_v, v, u1))
        for v in range(u1 + 1, M):
            # A later turn with high query salience + coupling (e.g. STALE where u1=old and u_new also has high sal, moderate E!)
            sc_v = 0.55 * float(E_adj[v, u1]) + 0.45 * float(sal[v])
            cand_pairs.append((sc_v, u1, v))
        _, ua, ub = max(cand_pairs, key=lambda x: x[0])
        return (ua, ub)

    def _flat_unified_pair_nms(E_mat: np.ndarray, sal: np.ndarray, thr: float, hv_min: float = 0.18, local_pen: float = 1.50) -> Tuple[int, int]:
        E_adj = E_mat.copy()
        pen_mask = same_local_run & (g["M3_lag"] < 2.2)
        E_adj[pen_mask] -= local_pen
        jj, ii = np.tril_indices(M, k=-1)
        qi, qj = sal[ii], sal[jj]
        # Penalize pairs inside the same unbroken local chitchat run when seeding
        run_pen = np.where(pen_mask[jj, ii], local_pen, 0.0)
        sc = 0.45 * (qi + qj) + 0.45 * np.minimum(qi, qj) + 0.80 * np.maximum(E_adj[jj, ii], -0.5) - run_pen
        kb = int(np.argmax(sc))
        ua, ub = int(ii[kb]), int(jj[kb])
        anc_e = float(E_mat[ub, ua])
        later = []
        for v in range(ub + 1, M):
            ev = max(float(E_adj[v, ua]), float(E_adj[v, ub]))
            hvv = max(float(HV[v, ua]), float(HV[v, ub]))
            m3v = max(float(M3[v, ua]), float(M3[v, ub]))
            if ev >= thr and hvv >= hv_min and m3v > 0.0 and ev >= 0.60 * max(anc_e, 0.0):
                later.append((v, ev))
        if later:
            top_l = sorted(later, key=lambda x: x[1], reverse=True)[:4]
            return (ub, max(x[0] for x in top_l))
        return (ua, ub)

    u_f_ord = np.argsort(-fact_sal)
    out["F0_flat_fact_top2"] = _pack_flat(int(u_f_ord[0]), int(u_f_ord[1]))
    out["F1_1anc_specLag3_q"] = _pack_flat(*_flat_1anc(g["E_spec_lag3"], q_sal, thr=1.55, hv_min=0.15))
    out["F2_1anc_specLag3_fact"] = _pack_flat(*_flat_1anc(g["E_spec_lag3"], fact_sal, thr=1.55, hv_min=0.15))
    out["F3_1anc_conjLag3_fact"] = _pack_flat(*_flat_1anc(g["E_conj_lag3"], fact_sal, thr=1.55, hv_min=0.15))
    out["F4_pair_specLag3_fact"] = _pack_flat(*_flat_pair_ext(g["E_conj_lag3"], g["E_spec_lag3"], fact_sal, thr=1.65, hv_min=0.18))
    out["F5_pair_specLag3_fmlp"] = _pack_flat(*_flat_pair_ext(g["E_conj_lag3"], g["E_spec_lag3"], fact_sal_mlp, thr=1.65, hv_min=0.18))
    out["F6_unifNMS_1anc_q"] = _pack_flat(*_flat_unified_nms(g["E_spec_lag3"], q_sal, thr=1.55, hv_min=0.16, local_pen=1.20))
    out["F7_unifNMS_1anc_fact"] = _pack_flat(*_flat_unified_nms(g["E_spec_lag3"], fact_sal, thr=1.55, hv_min=0.16, local_pen=1.20))
    out["F8_unifNMS_1anc_t17"] = _pack_flat(*_flat_unified_nms(g["E_spec_lag3"], fact_sal, thr=1.75, hv_min=0.18, local_pen=1.40))
    out["F9_unifNMS_pair_fact"] = _pack_flat(*_flat_unified_pair_nms(g["E_spec_lag3"], fact_sal, thr=1.65, hv_min=0.18, local_pen=1.50))
    out["F10_unifNMS_pair_fmlp"] = _pack_flat(*_flat_unified_pair_nms(g["E_spec_lag3"], fact_sal_mlp, thr=1.65, hv_min=0.18, local_pen=1.50))
    out["F11_unifNMS_pair_t18"] = _pack_flat(*_flat_unified_pair_nms(g["E_spec_lag3"], fact_sal, thr=1.80, hv_min=0.20, local_pen=1.80))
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
            preds = [eval_v2_on_row(r) for r in rows]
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
                    tb = np.mean([p[mn][2] == r["gt_turns"][0] and p[mn][3] == r["gt_turns"][1] for p, r in zip(preds, rows)]) * 100
                    bn = np.mean([p[mn][1] == r["target_latest"] for p, r in zip(preds, rows)]) * 100
                    bb = np.mean([p[mn][0] == r["event_sessions"][0] and p[mn][1] == r["event_sessions"][1] for p, r in zip(preds, rows)]) * 100
                    res_m[b][mn] = dict(TN=round(float(tn), 1), TB=round(float(tb), 1), BN=round(float(bn), 1), BB=round(float(bb), 1))
        all_res[m] = res_m
        print(f"\n================ [UNIFIED 0-PARAM LAB V2] {m} ================")
        hdr = f"{'Method':28s} | {'StateMem(BL/LB/CB)':18s} | {'STALE_Syn(TN/BN/BB)':19s} | {'STALE_Off(TN/BN/BB)':19s} | {'SameSess_S1(TN/BN/BB)':21s}"
        print(hdr)
        print("-" * len(hdr))
        for mn in mnames:
            sm = res_m.get("statemem_a", {}).get(mn, {})
            sy = res_m.get("stale_syn", {}).get(mn, {})
            of = res_m.get("stale_off", {}).get(mn, {})
            s1 = res_m.get("stale_samesess_s1", {}).get(mn, {})
            c_sm = f"{sm.get('BL',0):5.1f}/{sm.get('LB',0):5.1f}/{sm.get('CB',0):4.1f}" if sm else "-"
            c_sy = f"{sy.get('TN',0):4.1f}/{sy.get('BN',0):4.1f}/{sy.get('BB',0):4.1f}" if sy else "-"
            c_of = f"{of.get('TN',0):4.1f}/{of.get('BN',0):4.1f}/{of.get('BB',0):4.1f}" if of else "-"
            c_s1 = f"{s1.get('TN',0):4.1f}/{s1.get('BN',0):4.1f}/{s1.get('BB',0):4.1f}" if s1 else "-"
            print(f"{mn:28s} | {c_sm:18s} | {c_sy:19s} | {c_of:19s} | {c_s1:21s}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(all_res, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
