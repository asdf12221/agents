#!/usr/bin/env python3
"""CPU Mechanism Probe & Unified 0-Param Locator Lab across 4 Regimes:
  1. StateMemBench set_a (S=18, avgM=163.2)
  2. STALE ALL_SYNTHETIC (S=5, avgM=22.6)
  3. STALE Official      (S=5, avgM=18.4)
  4. STALE Same-Session  (S=1, avgM=22.6 — old & new inside ONE continuous session!)

Part A: First-principles physics probing (RoPE lag decay, same-session chitchat vs true update AUROC,
        S=5 false-hop vs S=18 true-update margin separation).
Part B: Unified 0-param formulas evaluated IDENTICALLY across all 4 regimes with ZERO dataset switches!
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.stale.biflow_v2_extractor import V2_EI, V2_NI
from experiments.stale.biflow_v3_fast import _z1d, compute_phys_priors
from experiments.stale.causal_chain_locator import smooth_robust_z, trace_causal_chain


def load_cache(cache_dir: Path) -> List[Dict[str, Any]]:
    man = json.loads((cache_dir / "manifest.json").read_text(encoding="utf8"))
    rows = []
    for iid in man["ids"]:
        d = np.load(cache_dir / "items" / f"{iid}.npz", allow_pickle=False)
        rows.append(
            dict(
                id=iid,
                Z_turn=d["Z_turn"].astype(np.float32),
                R_turn=d["R_turn"].astype(np.float32),
                xa_turn_enr=d["xa_turn_enr"].astype(np.float32),
                xa_turn_enr_all=d["xa_turn_enr_all"].astype(np.float32),
                Z_sess=d["Z_sess"].astype(np.float32),
                R_sess=d["R_sess"].astype(np.float32),
                Z_sess_maxturn=d["Z_sess_maxturn"].astype(np.float32),
                R_sess_maxturn=d["R_sess_maxturn"].astype(np.float32),
                turn_spans=d["turn_spans"].astype(np.int32),
                query_span=d["query_span"].astype(np.int32),
                turn_sess_ids=d["turn_sess_ids"].astype(np.int32),
                orig_block_ids=d["orig_block_ids"].astype(np.int32),
                event_sessions=[int(x) for x in d["event_sessions"]],
                target_latest=int(d["target_latest"]),
                gt_turns=[int(x) for x in d["gt_turns"]],
                mode=str(d["mode"]),
                n_tokens=int(d["n_tokens"]),
            )
        )
    return rows


def auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    p = np.asarray(pos, dtype=np.float64)
    n = np.asarray(neg, dtype=np.float64)
    if p.size == 0 or n.size == 0:
        return float("nan")
    # Exact Mann-Whitney U
    wins = (p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()
    return float(wins / (p.size * n.size))


def compute_lag_debiased_matrices(row: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """100% session-free, 0-parameter RoPE distance-lag debiasing & global M x M graph standardization.

    Estimates the smooth expected decay curve mu(log_dist), sigma(log_dist) strictly from
    the single item's own M*(M-1)/2 off-diagonal causal pairs `(j > i)`!
    """
    Zt = row["Z_turn"]
    Rt = row["R_turn"]
    M = Zt.shape[0]
    M3 = row["xa_turn_enr"].astype(np.float64)       # [M, M], causal j > i
    M3_all = row["xa_turn_enr_all"].astype(np.float64)
    HV = 0.25 * (
        Rt[:, :, V2_EI["pair_mean_h_ctr_mid"]]
        + Rt[:, :, V2_EI["pair_mean_h_ctr_late"]]
        + Rt[:, :, V2_EI["pair_mean_v_ctr_mid"]]
        + Rt[:, :, V2_EI["pair_mean_v_ctr_late"]]
    ).astype(np.float64)
    CW = Rt[:, :, V2_EI["pair_cos_w_midlate"]].astype(np.float64)

    # Token midpoints for exact RoPE token distance (0 session IDs!)
    spans = row["turn_spans"].astype(np.float64)
    mids = 0.5 * (spans[:, 0] + spans[:, 1])

    jj, ii = np.tril_indices(M, k=-1)  # all causal pairs j > i
    tok_dist = np.maximum(1.0, mids[jj] - mids[ii])
    log_d = np.log(tok_dist)
    turn_lag = (jj - ii).astype(np.float64)

    def _global_z(mat: np.ndarray) -> np.ndarray:
        vals = mat[jj, ii]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) * 1.4826
        sd = float(np.std(vals))
        sc = max(mad, 0.50 * sd, 1e-4)
        out = np.zeros((M, M), dtype=np.float64)
        out[jj, ii] = (vals - med) / sc
        return out

    def _lag_debiased_z(mat: np.ndarray, bw: float = 0.65) -> np.ndarray:
        """Gaussian kernel local-median/MAD (or Huber-trimmed mean/std) along log(token_dist) + exact lag=1 guard."""
        vals = mat[jj, ii]
        # Exact lag=1 has a sharp step jump in autoregressive Transformers (adjacent-turn RoPE continuity)!
        # Fit smooth log-distance kernel separately for lag>=2, and debias lag==1 strictly against lag==1!
        out = np.zeros((M, M), dtype=np.float64)
        is_adj = (turn_lag <= 1.5)
        # Lag == 1
        if is_adj.sum() >= 3:
            v1 = vals[is_adj]
            med1 = float(np.median(v1))
            mad1 = float(np.median(np.abs(v1 - med1))) * 1.4826
            sc1 = max(mad1, 0.50 * float(np.std(v1)), 1e-4)
            out[jj[is_adj], ii[is_adj]] = (v1 - med1) / sc1
        # Lag >= 2: smooth Gaussian kernel regression over log_d with global robust residual scale!
        m2 = ~is_adj
        if m2.sum() >= 3:
            ld2 = log_d[m2]
            v2 = vals[m2]
            # Evaluate kernel on 24 grid knots and linearly interpolate (O(N_pairs * 24) -> <0.3ms even for M=163!)
            knots = np.linspace(float(ld2.min()), float(ld2.max()), 24)
            k_mu = np.zeros_like(knots)
            k_sd = np.zeros_like(knots)
            for ki, kn in enumerate(knots):
                w = np.exp(-0.5 * ((ld2 - kn) / bw) ** 2)
                w_sum = float(w.sum()) + 1e-8
                # Weighted median / trimmed mean via 2-pass robust Huber weighting
                mu0 = float((w * v2).sum() / w_sum)
                r0 = np.abs(v2 - mu0)
                s0 = max(float(np.sqrt((w * (r0 ** 2)).sum() / w_sum)), 1e-4)
                w_rob = w / np.maximum(1.0, r0 / (1.5 * s0))
                mu = float((w_rob * v2).sum() / (float(w_rob.sum()) + 1e-8))
                sd = max(float(np.sqrt((w_rob * ((v2 - mu) ** 2)).sum() / (float(w_rob.sum()) + 1e-8))), 1e-4)
                k_mu[ki] = mu
                k_sd[ki] = sd
            mu_hat = np.interp(ld2, knots, k_mu)
            sd_hat = np.interp(ld2, knots, k_sd)
            # Floor local scale with 0.5 * global robust scale so sparse far-end bins never explode!
            res = v2 - mu_hat
            g_mad = float(np.median(np.abs(res - np.median(res)))) * 1.4826
            g_sd = float(np.std(res))
            sc_hat = np.maximum(sd_hat, max(0.50 * g_mad, 0.35 * g_sd, 1e-4))
            out[jj[m2], ii[m2]] = res / sc_hat
        return out

    # Symmetrize HV matrices for bidirectional lookup
    M3_gz = _global_z(M3)
    HV_gz_l = _global_z(HV)
    HV_gz = HV_gz_l + HV_gz_l.T
    M3_lag = _lag_debiased_z(M3)
    M3_all_lag = _lag_debiased_z(M3_all)
    HV_lag_l = _lag_debiased_z(HV)
    HV_lag = HV_lag_l + HV_lag_l.T

    # Node salience scores (0-param)
    q_h = Zt[:, 2:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1).astype(np.float64)
    q_hmax = Zt[:, 2:6, V2_NI["qtok_maxsim_h_ctr"]].mean(axis=1).astype(np.float64)
    q_qk = Zt[:, 1:4, V2_NI["qtok_sharp_qk"]].mean(axis=1).astype(np.float64)
    q_sal = 0.50 * smooth_robust_z(q_h, range(M)) + 0.30 * smooth_robust_z(q_hmax, range(M)) + 0.20 * smooth_robust_z(q_qk, range(M))

    w_res = Zt[:, 2:6, V2_NI["write_to_res"]].mean(axis=1).astype(np.float64)
    w_u5 = Zt[:, 2:6, V2_NI["cos_u_top5_hq"]].mean(axis=1).astype(np.float64)
    w_f4 = Zt[:, 2:6, V2_NI["final_top4_mass"]].mean(axis=1).astype(np.float64)
    w_sal = 0.35 * smooth_robust_z(w_res, range(M)) + 0.40 * smooth_robust_z(w_u5, range(M)) + 0.25 * smooth_robust_z(w_f4, range(M))
    qw_sal = 0.65 * q_sal + 0.35 * w_sal

    return dict(
        M3=M3, M3_all=M3_all, HV=HV, CW=CW,
        M3_gz=M3_gz, HV_gz=HV_gz,
        M3_lag=M3_lag, M3_all_lag=M3_all_lag, HV_lag=HV_lag,
        q_sal=q_sal, w_sal=w_sal, qw_sal=qw_sal,
    )


def run_physics_probe(caches: Dict[str, List[Dict[str, Any]]], model_name: str) -> None:
    print(f"\n================ [PART A: PHYSICS PROBE] {model_name} ================")
    # 1. RoPE lag decay curve across benchmarks
    for bname in ("statemem_a", "stale_syn", "stale_samesess_s1"):
        if bname not in caches:
            continue
        bins = [(1, 1, "lag=1"), (2, 2, "lag=2"), (3, 4, "lag=3-4"), (5, 8, "lag=5-8"), (9, 20, "lag=9-20"), (21, 999, "lag=21+")]
        m3_b = {lbl: [] for _, _, lbl in bins}
        hv_b = {lbl: [] for _, _, lbl in bins}
        for r in caches[bname]:
            M = r["Z_turn"].shape[0]
            M3 = r["xa_turn_enr"]
            Rt = r["R_turn"]
            HV = 0.25 * (Rt[:, :, 0] + Rt[:, :, 1] + Rt[:, :, 2] + Rt[:, :, 3])
            jj, ii = np.tril_indices(M, k=-1)
            dl = jj - ii
            for lo, hi, lbl in bins:
                msk = (dl >= lo) & (dl <= hi)
                if msk.any():
                    m3_b[lbl].append(float(np.median(M3[jj[msk], ii[msk]])))
                    hv_b[lbl].append(float(np.median(HV[jj[msk], ii[msk]])))
        s_m3 = "  ".join(f"{lbl}:{np.median(m3_b[lbl]):+.2f}" for _, _, lbl in bins if m3_b[lbl])
        s_hv = "  ".join(f"{lbl}:{np.median(hv_b[lbl]):+.3f}" for _, _, lbl in bins if hv_b[lbl])
        print(f"  [RoPE Decay {bname:17s}] M3_enr: {s_m3}")
        print(f"  [RoPE Decay {bname:17s}] HV_ctr: {s_hv}")

    # 2. Same-Session Adjacent Chitchat (gt_old -> gt_old+1) vs True Update (gt_old -> gt_new) vs Distractors!
    for bname in ("stale_syn", "stale_samesess_s1"):
        if bname not in caches:
            continue
        pos_f = {k: [] for k in ("M3_raw", "HV_raw", "M3_gz", "HV_gz", "M3_lag", "HV_lag", "Comb_lag", "Comb_gz", "CW_raw")}
        adj_f = {k: [] for k in pos_f}
        dst_f = {k: [] for k in pos_f}
        for r in caches[bname]:
            uo, un = r["gt_turns"]
            M = r["Z_turn"].shape[0]
            if uo < 0 or un <= uo or un >= M:
                continue
            d = compute_lag_debiased_matrices(r)
            def _grab(j, i):
                return dict(
                    M3_raw=d["M3"][j, i], HV_raw=d["HV"][j, i],
                    M3_gz=d["M3_gz"][j, i], HV_gz=d["HV_gz"][j, i],
                    M3_lag=d["M3_lag"][j, i], HV_lag=d["HV_lag"][j, i],
                    Comb_lag=0.55 * d["M3_lag"][j, i] + 0.45 * d["HV_lag"][j, i],
                    Comb_gz=0.55 * d["M3_gz"][j, i] + 0.45 * d["HV_gz"][j, i],
                    CW_raw=d["CW"][j, i],
                )
            vp = _grab(un, uo)
            for k in pos_f:
                pos_f[k].append(vp[k])
            if uo + 1 < M and uo + 1 != un and r["orig_block_ids"][uo + 1] == r["orig_block_ids"][uo]:
                va = _grab(uo + 1, uo)
                for k in adj_f:
                    adj_f[k].append(va[k])
            for v in range(uo + 1, M):
                if r["orig_block_ids"][v] not in r["event_sessions"]:
                    vd = _grab(v, uo)
                    for k in dst_f:
                        dst_f[k].append(vd[k])
        print(f"  [TrueUpdate vs AdjChitchat vs Distractor | {bname}]")
        for k in ("M3_raw", "HV_raw", "M3_gz", "HV_gz", "M3_lag", "HV_lag", "Comb_gz", "Comb_lag", "CW_raw"):
            a_adj = auroc(pos_f[k], adj_f[k]) * 100
            a_dst = auroc(pos_f[k], dst_f[k]) * 100
            print(f"    {k:10s} | TrueMed={np.median(pos_f[k]):+.2f} AdjChatMed={np.median(adj_f[k]):+.2f} DistMed={np.median(dst_f[k]):+.2f} | AUC(vsAdj)={a_adj:5.1f}% AUC(vsDist)={a_dst:5.1f}%")

    # 3. STALE False-Hop Distractors (d > s_new) vs StateMemBench True Late Update (e_L > s_b)!
    # Measure exact distributions of global-graph Z & anchor-margin!
    sm_true, st_false = {k: [] for k in ("m3_raw", "m3_gz", "comb_gz", "comb_lag", "margin_gz", "margin_lag")}, {k: [] for k in ("m3_raw", "m3_gz", "comb_gz", "comb_lag", "margin_gz", "margin_lag")}
    if "statemem_a" in caches:
        for r in caches["statemem_a"]:
            d = compute_lag_debiased_matrices(r)
            sids = r["turn_sess_ids"]
            ev = sorted(r["event_sessions"])
            if len(ev) < 3:
                continue
            s_lat = r["target_latest"]
            early_u = [u for u in range(len(sids)) if sids[u] in ev[:-1]]
            lat_u = [u for u in range(len(sids)) if sids[u] == s_lat]
            if not early_u or not lat_u:
                continue
            # Top query anchor among early events
            u_anc = max(early_u, key=lambda u: d["q_sal"][u])
            sub_m3 = d["M3"][np.ix_(lat_u, [u_anc])].max()
            sub_gz = d["M3_gz"][np.ix_(lat_u, [u_anc])].max()
            sub_cgz = (0.55 * d["M3_gz"] + 0.45 * d["HV_gz"])[np.ix_(lat_u, [u_anc])].max()
            sub_clag = (0.55 * d["M3_lag"] + 0.45 * d["HV_lag"])[np.ix_(lat_u, [u_anc])].max()
            sm_true["m3_raw"].append(float(sub_m3))
            sm_true["m3_gz"].append(float(sub_gz))
            sm_true["comb_gz"].append(float(sub_cgz))
            sm_true["comb_lag"].append(float(sub_clag))
    if "stale_off" in caches:
        for r in caches["stale_off"]:
            d = compute_lag_debiased_matrices(r)
            uo, un = r["gt_turns"]
            sids = r["turn_sess_ids"]
            s_new = r["target_latest"]
            later_dist = [u for u in range(len(sids)) if sids[u] > s_new]
            if not later_dist or uo < 0 or un < 0:
                continue
            anc_cgz = float(0.55 * d["M3_gz"][un, uo] + 0.45 * d["HV_gz"][un, uo])
            anc_clag = float(0.55 * d["M3_lag"][un, uo] + 0.45 * d["HV_lag"][un, uo])
            sub_m3 = d["M3"][np.ix_(later_dist, [uo, un])].max()
            sub_gz = d["M3_gz"][np.ix_(later_dist, [uo, un])].max()
            sub_cgz = (0.55 * d["M3_gz"] + 0.45 * d["HV_gz"])[np.ix_(later_dist, [uo, un])].max()
            sub_clag = (0.55 * d["M3_lag"] + 0.45 * d["HV_lag"])[np.ix_(later_dist, [uo, un])].max()
            st_false["m3_raw"].append(float(sub_m3))
            st_false["m3_gz"].append(float(sub_gz))
            st_false["comb_gz"].append(float(sub_cgz))
            st_false["comb_lag"].append(float(sub_clag))
            st_false["margin_gz"].append(float(sub_cgz - anc_cgz))
            st_false["margin_lag"].append(float(sub_clag - anc_clag))
    print(f"  [StateMem TrueLate (n={len(sm_true['m3_raw'])}) vs STALE_Off Post-New Distractor Max (n={len(st_false['m3_raw'])})]")
    for k in ("m3_raw", "m3_gz", "comb_gz", "comb_lag"):
        if sm_true[k] and st_false[k]:
            print(f"    {k:10s} | StateMemTrueMed={np.median(sm_true[k]):+.2f} (q25={np.percentile(sm_true[k],25):+.2f}) | STALE_FalseMaxMed={np.median(st_false[k]):+.2f} (q75={np.percentile(st_false[k],75):+.2f}) | AUC={auroc(sm_true[k], st_false[k])*100:5.1f}%")


# =============================================================================
# PART B: UNIFIED 0-PARAMETER LOCATORS (TESTED IDENTICALLY ACROSS ALL 4 REGIMES!)
# =============================================================================
def eval_locators_on_row(r: Dict[str, Any]) -> Dict[str, Tuple[int, int, int, int]]:
    """Returns dict[method] -> (blk_a, blk_b, u_a, u_b).

    - Session methods (`S_*`) use `turn_sess_ids` (`S=1` -> `blk_a == blk_b == 0` -> mathematically 0% cross-session).
    - Flat methods (`F_*`) NEVER touch `turn_sess_ids`, `orig_block_ids`, `Z_sess`, or `R_sess`!
      They output pure flat turn pairs `(u_a, u_b)` and map to `orig_block_ids` ONLY at return for scoring!
    """
    M = r["Z_turn"].shape[0]
    sids = r["turn_sess_ids"]
    blks = r["orig_block_ids"]
    S = int(r["Z_sess"].shape[0])
    d = compute_lag_debiased_matrices(r)
    M3, HV, M3_gz, HV_gz, M3_lag, HV_lag = d["M3"], d["HV"], d["M3_gz"], d["HV_gz"], d["M3_lag"], d["HV_lag"]
    q_sal, qw_sal = d["q_sal"], d["qw_sal"]
    out: Dict[str, Tuple[int, int, int, int]] = {}

    def _pack_flat(ua: int, ub: int) -> Tuple[int, int, int, int]:
        if ua > ub:
            ua, ub = ub, ua
        return (int(blks[ua]), int(blks[ub]), int(ua), int(ub))

    # --- 1. PRIOR SESSION-AWARE BASELINES (for exact apple-to-apple comparison; 0% on S=1!) ---
    if S >= 2:
        feats = dict(Z_turn=r["Z_turn"], R_turn=r["R_turn"], Z_sess=r["Z_sess"], R_sess=r["R_sess"],
                     Z_sess_maxturn=r["Z_sess_maxturn"], R_sess_maxturn=r["R_sess_maxturn"],
                     xa_turn_enr=r["xa_turn_enr"], turn_sess_ids=sids)
        phi0, _, _ = compute_phys_priors(feats, gran="sess")
        u_top = [int(np.where(sids == s)[0][int(np.argmax(q_sal[sids == s]))]) for s in range(S)]
        best_sc, sa, sb = -1e9, 0, 1
        for i in range(S):
            for j in range(i + 1, S):
                if float(phi0[i, j]) > best_sc:
                    best_sc, sa, sb = float(phi0[i, j]), i, j
        ua, ub = u_top[sa], u_top[sb]
        out["S0_old_D0_raw"] = (sa, sb, ua, ub)
        m3_old = trace_causal_chain(feats, sa, sb, ua, ub, z_thr=1.35, max_hops=1, use_row_z=False, pure_turn_anchor=True)
        out["S1_old_D1_localZ"] = (int(m3_old["pair"][0]), int(m3_old["pair"][1]), int(m3_old["pair_turns"][0]), int(m3_old["pair_turns"][1]))

        # NEW S2 & S3: Global M x M Graph Standardized + Anchor-Edge Self-Calibrated M3! (Fixes S=5 3-point collapse!)
        for name, E_edge, thr, use_anc_calib in [
            ("S2_sess_globZ_t20", 0.55 * M3_gz + 0.45 * HV_gz, 2.00, False),
            ("S3_sess_globZ_t22", 0.55 * M3_gz + 0.45 * HV_gz, 2.20, False),
            ("S4_sess_lagZ_t20", 0.55 * M3_lag + 0.45 * HV_lag, 2.00, False),
            ("S5_sess_globZ_ancCalib", 0.55 * M3_gz + 0.45 * HV_gz, 2.00, True),
            ("S6_sess_lagZ_ancCalib", 0.55 * M3_lag + 0.45 * HV_lag, 2.00, True),
        ]:
            anc_e = float(E_edge[ub, ua]) if ub > ua else 0.0
            cand_s = []
            best_u_of = {}
            for s in range(sb + 1, S):
                ju = np.where(sids == s)[0]
                if ju.size == 0:
                    continue
                # Score each turn v in s against anchor turns (ua, ub) on GLOBAL M x M graph!
                sc_v = E_edge[np.ix_(ju, [ua, ub])].max(axis=1)
                m3_v = M3[np.ix_(ju, [ua, ub])].max(axis=1)
                bi = int(np.argmax(sc_v))
                best_sc_s = float(sc_v[bi])
                best_m3_s = float(m3_v[bi])
                # Physical enrichment floor (`best_m3_s > 0` => attention > uniform prefix!) + Global Z threshold
                ok = (best_sc_s >= thr) and (best_m3_s > 0.0)
                if use_anc_calib:
                    # Also require comparable strength to existing anchor causal edge `(ub -> ua)`!
                    ok = ok and (best_sc_s >= 0.70 * anc_e)
                if ok:
                    cand_s.append((s, best_sc_s))
                    best_u_of[s] = int(ju[bi])
            if cand_s:
                top_c = sorted(cand_s, key=lambda x: x[1], reverse=True)[:3]
                s_lat = max(x[0] for x in top_c)
                out[name] = (sb, s_lat, ub, best_u_of[s_lat])
            else:
                out[name] = (sa, sb, ua, ub)
    else:
        for k in ("S0_old_D0_raw", "S1_old_D1_localZ", "S2_sess_globZ_t20", "S3_sess_globZ_t22", "S4_sess_lagZ_t20", "S5_sess_globZ_ancCalib", "S6_sess_lagZ_ancCalib"):
            out[k] = (-1, -1, 0, 0)  # Session-based methods CANNOT run cross-session on S=1!

    # --- 2. 100% FLAT EVENT-LEVEL (ZERO SESSION IDS, ZERO TRAINED PARAMS!) ---
    # Works IDENTICALLY on S=18, S=5, AND S=1 Same-Session!
    E_gz = 0.55 * M3_gz + 0.45 * HV_gz
    E_lag = 0.55 * M3_lag + 0.45 * HV_lag
    E_lag_m3 = 0.65 * M3_lag + 0.35 * HV_lag

    # Helper: single-anchor bidirectional causal tracer on a given global/lag edge matrix `E`!
    def _flat_1anc_bidir(E_mat: np.ndarray, sal: np.ndarray, thr: float, wq_fwd: float = 0.0, min_lag: int = 1, use_enr_floor: bool = True) -> Tuple[int, int]:
        u1 = int(np.argmax(sal))
        # Forward: look for v > u1 with globally strong lag-debiased edge `E_mat[v, u1]`
        later = []
        for v in range(u1 + min_lag, M):
            sc = float(E_mat[v, u1]) + wq_fwd * float(sal[v])
            if sc >= thr and ((not use_enr_floor) or float(M3[v, u1]) > 0.0):
                later.append((v, sc))
        if later:
            top_l = sorted(later, key=lambda x: x[1], reverse=True)[:4]
            return (u1, max(x[0] for x in top_l))
        # Backward: u1 is ALREADY latest -> find earlier event v < u1 that u1 causally depends on!
        prev = [v for v in range(0, max(0, u1 - min_lag + 1))]
        if not prev:
            # u1 == 0: fallback to strongest forward
            if M > 1:
                v2 = max(range(1, M), key=lambda v: float(E_mat[v, 0]) + 0.35 * float(sal[v]))
                return (0, v2)
            return (0, 0)
        v_old = max(prev, key=lambda v: 0.70 * float(E_mat[u1, v]) + 0.30 * float(sal[v]))
        return (v_old, u1)

    # Helper: Unified Global Lag-Debiased Pair-Seed + Self-Calibrated Forward Extension (0 session IDs!)
    def _flat_pair_and_extend(E_mat: np.ndarray, sal: np.ndarray, thr: float, min_lag: int = 1, anc_ratio: float = 0.70) -> Tuple[int, int]:
        jj, ii = np.tril_indices(M, k=-min_lag)
        if jj.size == 0:
            return (0, min(1, M - 1))
        # Seed pair: both query-relevant AND strongly coupled on RoPE-lag-debiased causal graph!
        qi, qj = sal[ii], sal[jj]
        pair_sc = 0.45 * (qi + qj) + 0.45 * np.minimum(qi, qj) + 0.70 * E_mat[jj, ii]
        kb = int(np.argmax(pair_sc))
        ua, ub = int(ii[kb]), int(jj[kb])
        anc_e = float(E_mat[ub, ua])
        # Strict forward extension ONLY if globally significant AND comparable to anchor edge `(ub -> ua)`!
        later = []
        for v in range(ub + min_lag, M):
            ev = max(float(E_mat[v, ua]), float(E_mat[v, ub]))
            em3 = max(float(M3[v, ua]), float(M3[v, ub]))
            if ev >= thr and em3 > 0.0 and ev >= anc_ratio * max(anc_e, 0.0):
                later.append((v, ev))
        if later:
            top_l = sorted(later, key=lambda x: x[1], reverse=True)[:4]
            return (ub, max(x[0] for x in top_l))
        return (ua, ub)

    # Baseline flat (no lag debias) vs NEW RoPE Lag-Debiased Global Flat!
    u_q = np.argsort(-q_sal)
    out["F0_flat_qsal_top2"] = _pack_flat(int(u_q[0]), int(u_q[1]))
    out["F1_flat_gz_1anc_t20"] = _pack_flat(*_flat_1anc_bidir(E_gz, q_sal, thr=2.00, wq_fwd=0.0, min_lag=1))
    out["F2_flat_lag_1anc_t18"] = _pack_flat(*_flat_1anc_bidir(E_lag, q_sal, thr=1.80, wq_fwd=0.0, min_lag=1))
    out["F3_flat_lag_1anc_t21"] = _pack_flat(*_flat_1anc_bidir(E_lag, q_sal, thr=2.10, wq_fwd=0.0, min_lag=1))
    out["F4_flat_lag_1anc_qw_t20"] = _pack_flat(*_flat_1anc_bidir(E_lag, qw_sal, thr=2.00, wq_fwd=0.10, min_lag=1))
    out["F5_flat_lag_1anc_m3_t21"] = _pack_flat(*_flat_1anc_bidir(E_lag_m3, q_sal, thr=2.10, wq_fwd=0.0, min_lag=1))
    out["F6_flat_lag_pair_t20"] = _pack_flat(*_flat_pair_and_extend(E_lag, q_sal, thr=2.00, min_lag=1, anc_ratio=0.70))
    out["F7_flat_lag_pair_t22"] = _pack_flat(*_flat_pair_and_extend(E_lag, q_sal, thr=2.20, min_lag=1, anc_ratio=0.75))
    out["F8_flat_lag_pair_qw_t20"] = _pack_flat(*_flat_pair_and_extend(E_lag, qw_sal, thr=2.00, min_lag=1, anc_ratio=0.70))
    # Also test min_lag=2 (skipping only immediate adjacent reply u+1, STILL works inside same session S=1!)
    out["F9_flat_lag2_1anc_t20"] = _pack_flat(*_flat_1anc_bidir(E_lag, q_sal, thr=2.00, wq_fwd=0.0, min_lag=2))
    out["F10_flat_lag2_pair_t20"] = _pack_flat(*_flat_pair_and_extend(E_lag, q_sal, thr=2.00, min_lag=2, anc_ratio=0.70))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", type=Path, required=True)
    ap.add_argument("--models", type=str, default="llama32_3b,qwen3_4b")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    benches = ["statemem_a", "stale_syn", "stale_off", "stale_samesess_s1"]
    all_summary: Dict[str, Any] = {}

    for m in models:
        caches = {}
        for b in benches:
            cdir = args.cache_root / f"cache4r_{b}_{m}"
            if (cdir / "manifest.json").exists():
                caches[b] = load_cache(cdir)
        run_physics_probe(caches, m)

        # Evaluate Part B across all 4 regimes
        res_m: Dict[str, Dict[str, Any]] = {}
        method_names: List[str] = []
        for b, rows in caches.items():
            preds_all = [eval_locators_on_row(r) for r in rows]
            if not method_names:
                method_names = list(preds_all[0].keys())
            res_m[b] = {}
            is_sm = (b == "statemem_a")
            for mn in method_names:
                if is_sm:
                    bl = np.mean([p[mn][0] != p[mn][1] and p[mn][0] in r["event_sessions"] and p[mn][1] == r["target_latest"] for p, r in zip(preds_all, rows)]) * 100
                    lb = np.mean([p[mn][1] == r["target_latest"] for p, r in zip(preds_all, rows)]) * 100
                    cb = np.mean([p[mn][0] != p[mn][1] and p[mn][0] in r["event_sessions"] and p[mn][1] in r["event_sessions"] for p, r in zip(preds_all, rows)]) * 100
                    res_m[b][mn] = dict(BothLat=round(float(bl), 1), LatB=round(float(lb), 1), CB=round(float(cb), 1))
                else:
                    tn = np.mean([p[mn][3] == r["gt_turns"][1] for p, r in zip(preds_all, rows)]) * 100
                    tb = np.mean([p[mn][2] == r["gt_turns"][0] and p[mn][3] == r["gt_turns"][1] for p, r in zip(preds_all, rows)]) * 100
                    # Proximity within +-1 user turn of gt_new (diagnostic for dense dialogue)
                    tn1 = np.mean([abs(p[mn][3] - r["gt_turns"][1]) <= 1 for p, r in zip(preds_all, rows)]) * 100
                    bn = np.mean([p[mn][1] == r["target_latest"] for p, r in zip(preds_all, rows)]) * 100
                    bb = np.mean([p[mn][0] == r["event_sessions"][0] and p[mn][1] == r["event_sessions"][1] for p, r in zip(preds_all, rows)]) * 100
                    res_m[b][mn] = dict(TN=round(float(tn), 1), TN1=round(float(tn1), 1), TB=round(float(tb), 1), BN=round(float(bn), 1), BB=round(float(bb), 1))

        all_summary[m] = res_m
        print(f"\n================ [PART B: 4-REGIME UNIFIED 0-PARAM SCORECARD] {m} ================")
        hdr = f"{'Method':24s} | {'StateMem(BL/LB)':15s} | {'STALE_Syn(TN/BN/BB)':19s} | {'STALE_Off(TN/BN/BB)':19s} | {'SameSess_S1(TN/BN/BB)':21s}"
        print(hdr)
        print("-" * len(hdr))
        for mn in method_names:
            sm = res_m.get("statemem_a", {}).get(mn, {})
            sy = res_m.get("stale_syn", {}).get(mn, {})
            of = res_m.get("stale_off", {}).get(mn, {})
            s1 = res_m.get("stale_samesess_s1", {}).get(mn, {})
            c_sm = f"{sm.get('BothLat',0):5.1f}/{sm.get('LatB',0):5.1f}" if sm else "-"
            c_sy = f"{sy.get('TN',0):4.1f}/{sy.get('BN',0):4.1f}/{sy.get('BB',0):4.1f}" if sy else "-"
            c_of = f"{of.get('TN',0):4.1f}/{of.get('BN',0):4.1f}/{of.get('BB',0):4.1f}" if of else "-"
            c_s1 = f"{s1.get('TN',0):4.1f}/{s1.get('BN',0):4.1f}/{s1.get('BB',0):4.1f}" if s1 else "-"
            print(f"{mn:24s} | {c_sm:15s} | {c_sy:19s} | {c_of:19s} | {c_s1:21s}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(all_summary, indent=2), encoding="utf8")
        print(f"\nSaved summary -> {args.out}")


if __name__ == "__main__":
    main()
