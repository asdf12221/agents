#!/usr/bin/env python3
"""2x2 Controlled Factorial Ablation: Flat Event-Level vs Session-Top1 x Training-Free vs Cross-Model/Single-Model/Cross-Family!

Directly answers two sharp methodological critiques with zero handwaving:
  1. Does `Session-Top1 -> Cross-Session` hack the benchmark's session container?
     -> Compare against **100% Flat Event-Level (`flat_*`)**, which NEVER receives `session_ids`
        and operates purely on a flat chronological event sequence `e_0, ..., e_{M-1}`!
  2. Does cross-model pooling (`UnivSmall 350p`) hurt or fake generalization?
     -> Compare `Cross-Model (350p)` vs `Single-Model (218p)` vs `Strict Leave-One-Family-Out (Llama <-> Qwen)`
        vs **`100% Training-Free (0 trained parameters!)`** across 4 models (`3B, 4B, 8B-Llama, 8B-Qwen`)!

Evaluates all routes from ONE single prefill (`return_kv=False`) on:
  - `--bench statemem_a` (ALL 190 probes, ~110 flat turns/item -> `Both+Lat`, `Latest`, `ChainBoth`, per-mode)
  - `--bench stale_syn`  (100% ALL_SYNTHETIC test60 -> exact flat `TurnNew`, `TurnBoth`, plus `SessNew`, `SessBoth`, `T1/T2`)
  - `--bench stale_off`  (Official test60 -> exact flat `TurnNew`, `TurnBoth`, plus `SessNew`, `SessBoth`, `T1/T2`)
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import transformers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.c8_d5.run_d3d5_aligned import load_model_with_caps
from experiments.c8_d5.run_thermoloop_v6_pure import MODEL_PATHS
from experiments.d5_replay.protocol import save
from experiments.stale.biflow_v2_extractor import BiFlowV2Extractor, V2_EI, V2_NI
from experiments.stale.biflow_v3_fast import _z1d, compute_phys_priors
from experiments.stale.causal_chain_locator import smooth_robust_z, trace_causal_chain
from experiments.stale.eval_cross_bench_ext import render_multi_session_spans, statemem_row_to_sessions
from experiments.stale.eval_loc_only_crossbench import load_statemem_all
from experiments.stale.eval_memory_plugins import infer_syncross_anyS_safe, load_any_stage1_ckpt
from experiments.stale.extract_v2_dataset import get_split_cohort
from experiments.stale.probe_mechanism_m2 import build_all_synthetic_windows
from experiments.stale.stale_data import build_deconfounded_windows, load_stale_items, render_stale_granular_spans


# =============================================================================
# ROUTE C: 100% FLAT EVENT-LEVEL, 100% TRAINING-FREE (0 SESSION IDS, 0 WEIGHTS!)
# =============================================================================
def flat_event_locate(
    Z_turn: np.ndarray,      # [M, 6, 12]
    R_turn: np.ndarray,      # [M, M, 8]
    xa_enr: np.ndarray,      # [M, M] prefix-length & sink-invariant M3_enr[j, i] for j > i
    z_thr: float = 1.60,
    min_gap: int = 1,
    w_q_hop2: float = 0.0,
) -> Dict[str, Tuple[int, int]]:
    """Pure flat event-level zero-parameter locators. NEVER receives session boundaries!

    Input is ONLY the flat chronological sequence of `M` events `0 .. M-1`.
    Returns a dict of `(u_old, u_new)` chronological flat event index pairs (`0 <= u_old < u_new < M`):
      - `C0_flat_qsal_top2`       : Pure query-relevance top-2 flat events
      - `C1_flat_1anc_bidir_m3`   : Single top query anchor `u1` -> symmetric forward/backward `CausalEnr M3 + HV`
      - `C2_flat_1anc_m3_q`       : Same with mild query salience (+0.15 q_sal) to reject empty chitchat replies
      - `C3_flat_pairtri_raw`     : Pure flat 0-param pair triangle `Phi_flat(i, j)` (query-rel flat pair)
      - `C4_flat_pairtri_m3`      : Flat pair triangle `(u_a, u_b)` -> strict-forward `CausalEnr M3 + HV`
    """
    M = int(Z_turn.shape[0])
    if M < 2:
        return {k: (0, 0) for k in ("C0_flat_qsal_top2", "C1_flat_1anc_bidir_m3", "C2_flat_1anc_m3_q", "C3_flat_pairtri_raw", "C4_flat_pairtri_m3")}

    # 1. Pure 0-param Query-Activation Score per flat event u (style-blind & cross-family sign-consistent!)
    q_h = Z_turn[:, 2:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1).astype(np.float64)
    q_hmax = Z_turn[:, 2:6, V2_NI["qtok_maxsim_h_ctr"]].mean(axis=1).astype(np.float64)
    q_qk = Z_turn[:, 1:4, V2_NI["qtok_sharp_qk"]].mean(axis=1).astype(np.float64)
    q_sal = 0.50 * smooth_robust_z(q_h, range(M)) + 0.30 * smooth_robust_z(q_hmax, range(M)) + 0.20 * smooth_robust_z(q_qk, range(M))

    # 1b. Pure 0-param Residual-Write Fact Salience (separates substantive state turns from empty chitchat!)
    w_res = Z_turn[:, 2:6, V2_NI["write_to_res"]].mean(axis=1).astype(np.float64)
    w_u5 = Z_turn[:, 2:6, V2_NI["cos_u_top5_hq"]].mean(axis=1).astype(np.float64)
    w_f4 = Z_turn[:, 2:6, V2_NI["final_top4_mass"]].mean(axis=1).astype(np.float64)
    w_sal = 0.35 * smooth_robust_z(w_res, range(M)) + 0.40 * smooth_robust_z(w_u5, range(M)) + 0.25 * smooth_robust_z(w_f4, range(M))
    qw_sal = 0.65 * q_sal + 0.35 * w_sal

    # 2. Pure flat event-to-event HV subspace coupling & CausalEnr M3[j, i] (j > i)
    HV = 0.25 * (
        R_turn[:, :, V2_EI["pair_mean_h_ctr_mid"]]
        + R_turn[:, :, V2_EI["pair_mean_h_ctr_late"]]
        + R_turn[:, :, V2_EI["pair_mean_v_ctr_mid"]]
        + R_turn[:, :, V2_EI["pair_mean_v_ctr_late"]]
    ).astype(np.float64)
    M3 = np.asarray(xa_enr, dtype=np.float64)  # M3[j, i] = causal back-attn from later j -> earlier i

    # 2b. 100% Session-Free Non-Local Re-Entry Mask:
    # Two flat events i < j are non-locally separated iff at least one intervening event k in (i, j)
    # departs from the local topic (`HV[k, i] < hv_med` OR adjacent-turn continuity `HV[k, k-1]` hits a trough!)
    off_hv = HV[np.triu_indices(M, 1)]
    hv_med = float(np.median(off_hv)) if off_hv.size > 0 else 0.0
    adj_hv = np.array([HV[t, t - 1] for t in range(1, M)], dtype=np.float64)
    trough_thr = float(np.median(adj_hv) - 0.35 * np.std(adj_hv)) if adj_hv.size > 2 else hv_med
    is_trough = np.zeros(M, dtype=bool)
    for t in range(1, M):
        if HV[t, t - 1] < trough_thr:
            is_trough[t] = True
    # Prefix sum of self-induced topic troughs (0 session labels!)
    trough_ps = np.cumsum(is_trough.astype(int))
    nonlocal_reentry = np.zeros((M, M), dtype=bool)
    for i in range(M):
        departed = False
        for j in range(i + 1, M):
            if j > i + 1 and HV[j - 1, i] < hv_med:
                departed = True
            if departed or (trough_ps[j] - trough_ps[i] >= 1):
                nonlocal_reentry[i, j] = True
    # Also build self-induced contiguous episode IDs purely from `is_trough` (0 benchmark session labels!)
    auto_ep = trough_ps.copy()

    # C0: Top-2 flat query-activated events (respecting optional min_gap >= 1)
    order_q = list(np.argsort(-q_sal))
    u1 = int(order_q[0])
    u2 = next((int(u) for u in order_q[1:] if abs(int(u) - u1) >= min_gap), int(order_q[1]))
    c0_pair = (min(u1, u2), max(u1, u2))

    # Helper: given anchor event set `anc`, score strictly later flat events `v > max(anc)` via M3_enr + HV
    def _trace_forward(anc: List[int], thr: float, wq: float) -> Optional[int]:
        a_min, a_max = min(anc), max(anc)
        act = set(anc)
        non_a = [u for u in range(M) if u not in act]
        ref_m3 = [u for u in non_a if u > a_min]
        if len(ref_m3) < 2 or len(non_a) < 2:
            return None
        raw_m3 = np.full(M, -10.0, dtype=np.float64)
        raw_hv = np.full(M, -10.0, dtype=np.float64)
        for u in non_a:
            raw_hv[u] = float(HV[u, anc].max())
            ea = [a for a in anc if a < u]
            if ea:
                raw_m3[u] = float(M3[u, ea].max())
        zm3 = smooth_robust_z(raw_m3, ref_m3)
        zhv = smooth_robust_z(raw_hv, non_a)
        zq = smooth_robust_z(q_sal, non_a) if wq > 0.0 else np.zeros(M, dtype=np.float64)
        sc = (0.55 - 0.5 * wq) * zm3 + (0.45 - 0.5 * wq) * zhv + wq * zq
        later = [v for v in range(a_max + min_gap, M) if sc[v] >= thr]
        if not later:
            return None
        # Cap to top-4 strongest spikes so a weak late tail never dominates, then pick chronologically LATEST!
        top_l = sorted(later, key=lambda v: float(sc[v]), reverse=True)[:4]
        return int(max(top_l))

    # Helper: when no later event updates `u1`, find the earlier event `v < u1` that `u1` causally depends on!
    def _trace_backward_partner(u_lat: int, wq: float) -> int:
        prev = [v for v in range(0, max(0, u_lat - min_gap + 1))]
        if not prev:
            return max(0, u_lat - 1)
        if len(prev) == 1:
            return prev[0]
        zm3 = smooth_robust_z(M3[u_lat, :], prev)
        zhv = smooth_robust_z(HV[u_lat, :], prev)
        zq = smooth_robust_z(q_sal, prev)
        # Partner should couple with u_lat AND be query-relevant (e.g., stale decision or rule!)
        sc = 0.40 * zm3 + 0.35 * zhv + (0.25 + wq) * zq
        return int(max(prev, key=lambda v: float(sc[v])))

    # C1: Single-Anchor Symmetric Bi-Directional CausalEnr M3 (purest 0-param flat event algorithm!)
    fwd1 = _trace_forward([u1], z_thr, 0.0)
    if fwd1 is not None:
        c1_pair = (u1, fwd1)
    else:
        c1_pair = (_trace_backward_partner(u1, 0.0), u1) if u1 > 0 else c0_pair

    # C2: Single-Anchor Symmetric Bi-Directional CausalEnr M3 + mild query salience (+0.15 q_sal)
    fwd2 = _trace_forward([u1], z_thr, 0.15)
    if fwd2 is not None:
        c2_pair = (u1, fwd2)
    else:
        c2_pair = (_trace_backward_partner(u1, 0.10), u1) if u1 > 0 else c0_pair

    # C3 & C4: Flat Event-Pair Triangle `Phi_flat(i, j)` (exact session-free equivalent of HierTri!) + Strict-Forward M3
    tril_j, tril_i = np.tril_indices(M, k=-min_gap)
    if tril_j.size > 0:
        hv_tri = HV[tril_j, tril_i]
        m3_tri = M3[tril_j, tril_i]
        hv_z = (hv_tri - float(np.median(hv_tri))) / max(float(np.median(np.abs(hv_tri - np.median(hv_tri)))) * 1.4826, 0.5 * float(np.std(hv_tri)), 1e-4)
        m3_z = (m3_tri - float(np.median(m3_tri))) / max(float(np.median(np.abs(m3_tri - np.median(m3_tri)))) * 1.4826, 0.5 * float(np.std(m3_tri)), 1e-4)
        qi, qj = q_sal[tril_i], q_sal[tril_j]
        # Pair triangle: both query-active + strong HV/M3 causal link!
        phi_flat = 0.50 * (qi + qj) + 0.50 * np.minimum(qi, qj) + 0.45 * hv_z + 0.30 * m3_z
        k_best = int(np.argmax(phi_flat))
        fa, fb = int(tril_i[k_best]), int(tril_j[k_best])
        c3_pair = (fa, fb)
        fwd4 = _trace_forward([fa, fb], z_thr, w_q_hop2)
        c4_pair = (fb, fwd4) if fwd4 is not None else (fa, fb)
    else:
        c3_pair = c0_pair
        c4_pair = c1_pair

    # C5 & C6 & C7: 100% SESSION-FREE NON-LOCAL RE-ENTRY FLAT LOCATORS (ZERO benchmark session labels!)
    def _flat_reentry_locate(sal_vec: np.ndarray, require_nonlocal: bool = True) -> Tuple[int, int]:
        # Step 1: Hop-1 Non-Local Pair Triangle over flat events (only pairs separated by an internal topic departure/trough!)
        pairs_i, pairs_j = np.where(nonlocal_reentry) if require_nonlocal else np.triu_indices(M, 1)
        if pairs_i.size == 0:
            pairs_i, pairs_j = np.triu_indices(M, 1)
        hv_p = HV[pairs_j, pairs_i]
        m3_p = M3[pairs_j, pairs_i]
        hv_pz = (hv_p - float(np.median(hv_p))) / max(float(np.median(np.abs(hv_p - np.median(hv_p)))) * 1.4826, 0.5 * float(np.std(hv_p)), 1e-4)
        m3_pz = (m3_p - float(np.median(m3_p))) / max(float(np.median(np.abs(m3_p - np.median(m3_p)))) * 1.4826, 0.5 * float(np.std(m3_p)), 1e-4)
        qi, qj = sal_vec[pairs_i], sal_vec[pairs_j]
        sc_p = 0.50 * (qi + qj) + 0.50 * np.minimum(qi, qj) + 0.45 * hv_pz + 0.30 * m3_pz
        kb = int(np.argmax(sc_p))
        fa, fb = int(pairs_i[kb]), int(pairs_j[kb])

        # Step 2: Strict-Forward Non-Local Re-Entry CausalEnr M3 tracing from `[fa, fb]`!
        # Only advance to a later flat event `v > fb` that is NON-LOCALLY separated from `fb` (re-enters after departure!)
        non_a = [u for u in range(M) if u not in (fa, fb)]
        ref_m3 = [u for u in non_a if u > fa]
        if len(ref_m3) < 2 or len(non_a) < 2:
            return (fa, fb)
        raw_m3 = np.full(M, -10.0, dtype=np.float64)
        raw_hv = np.full(M, -10.0, dtype=np.float64)
        for u in non_a:
            raw_hv[u] = float(max(HV[u, fa], HV[u, fb]))
            ea = [a for a in (fa, fb) if a < u]
            if ea:
                raw_m3[u] = float(M3[u, ea].max())
        zm3 = smooth_robust_z(raw_m3, ref_m3)
        zhv = smooth_robust_z(raw_hv, non_a)
        sc_f = 0.55 * zm3 + 0.45 * zhv
        later = [v for v in range(fb + 1, M) if nonlocal_reentry[fb, v] and sc_f[v] >= z_thr]
        if not later:
            return (fa, fb)
        top_l = sorted(later, key=lambda v: float(sc_f[v]), reverse=True)[:4]
        v_best = int(max(top_l))
        return (fb, v_best)

    # C6: Pure Self-Induced Episode Re-Entry (groups consecutive high-HV turns into auto-episodes via `is_trough`, 0 session labels!)
    def _flat_auto_ep_locate(sal_vec: np.ndarray) -> Tuple[int, int]:
        n_ep = int(auto_ep.max()) + 1
        if n_ep < 2:
            return _flat_reentry_locate(sal_vec, True)
        # Pick representative turn per self-induced episode + score cross-episode pairs + forward M3!
        ep_u = [int(np.where(auto_ep == e)[0][int(np.argmax(sal_vec[auto_ep == e]))]) for e in range(n_ep)]
        # Score pairs of self-induced episodes
        best_s, ea, eb = -1e9, 0, 1
        ep_hv = np.array([[HV[ep_u[i], ep_u[j]] for j in range(n_ep)] for i in range(n_ep)])
        ep_m3 = np.array([[M3[ep_u[j], ep_u[i]] if j > i else -10.0 for j in range(n_ep)] for i in range(n_ep)])
        ti, tj = np.triu_indices(n_ep, 1)
        hv_z = (ep_hv[ti, tj] - float(np.median(ep_hv[ti, tj]))) / max(float(np.std(ep_hv[ti, tj])), 1e-4)
        m3_z = (ep_m3[ti, tj] - float(np.median(ep_m3[ti, tj]))) / max(float(np.std(ep_m3[ti, tj])), 1e-4)
        for idx_p, (i, j) in enumerate(zip(ti, tj)):
            qi, qj = sal_vec[ep_u[i]], sal_vec[ep_u[j]]
            sc = 0.50 * (qi + qj) + 0.50 * min(qi, qj) + 0.45 * hv_z[idx_p] + 0.30 * m3_z[idx_p]
            if sc > best_s:
                best_s, ea, eb = sc, int(i), int(j)
        ua, ub = ep_u[ea], ep_u[eb]
        # Strict forward CausalEnr M3 across later auto-episodes `e > eb`
        non_e = [e for e in range(n_ep) if e not in (ea, eb)]
        ref_e = [e for e in non_e if e > ea]
        if len(ref_e) < 2 or len(non_e) < 2:
            return (ua, ub)
        rm3 = np.full(n_ep, -10.0)
        rhv = np.full(n_ep, -10.0)
        ep_best_u = np.array(ep_u, dtype=int)
        for e in non_e:
            ju = np.where(auto_ep == e)[0]
            rhv[e] = float(HV[np.ix_(ju, [ua, ub])].max())
            earl = [u for u in (ua, ub) if u < ju.min()]
            if earl:
                m3_sub = M3[np.ix_(ju, earl)].max(axis=1)
                rm3[e] = float(m3_sub.max())
                ep_best_u[e] = int(ju[int(np.argmax(0.55 * smooth_robust_z(m3_sub, range(ju.size)) + 0.45 * smooth_robust_z(sal_vec[ju], range(ju.size))))]) if ju.size > 1 else int(ju[0])
        sc_e = 0.55 * smooth_robust_z(rm3, ref_e) + 0.45 * smooth_robust_z(rhv, non_e)
        later_e = [e for e in range(eb + 1, n_ep) if sc_e[e] >= (z_thr - 0.25)]
        if later_e:
            top_e = sorted(later_e, key=lambda e: float(sc_e[e]), reverse=True)[:4]
            e_lat = int(max(top_e))
            return (ub, int(ep_best_u[e_lat]))
        return (ua, ub)

    c5_reentry_q = _flat_reentry_locate(q_sal, True)
    c6_autoep_q = _flat_auto_ep_locate(q_sal)
    c7_reentry_qw = _flat_reentry_locate(qw_sal, True)
    c8_autoep_qw = _flat_auto_ep_locate(qw_sal)

    return dict(
        C0_flat_qsal_top2=c0_pair,
        C1_flat_1anc_bidir_m3=c1_pair,
        C2_flat_1anc_m3_q=c2_pair,
        C3_flat_pairtri_raw=c3_pair,
        C4_flat_pairtri_m3=c4_pair,
        C5_flat_reentry_q=c5_reentry_q,
        C6_flat_autoep_q=c6_autoep_q,
        C7_flat_reentry_qw=c7_reentry_qw,
        C8_flat_autoep_qw=c8_autoep_qw,
    )


# =============================================================================
# CELL (1,2): SESSION-TOP1 + 0 TRAINED PARAMS (DISENTANGLES SESSION VS TRAINING!)
# =============================================================================
def session_top1_zeroparam_locate(feats: Dict[str, Any], z_thr: float = 1.35) -> Dict[str, Tuple[int, int, int, int]]:
    """Session-Top1 with ZERO trained parameters (`HierTri` + optional `CausalEnr M3`)."""
    Zt = np.asarray(feats["Z_turn"], dtype=np.float32)
    sids = np.asarray(feats["turn_sess_ids"], dtype=int)
    S = int(feats["Z_sess"].shape[0])
    phi0, _, _ = compute_phys_priors(feats, gran="sess")

    # Best turn per session via (a) pure q_sal AND (b) q_sal + write_sal (0-param fact salience!)
    q_h = Zt[:, 2:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1)
    q_hmax = Zt[:, 2:6, V2_NI["qtok_maxsim_h_ctr"]].mean(axis=1)
    q_qk = Zt[:, 1:4, V2_NI["qtok_sharp_qk"]].mean(axis=1)
    q_sal = 0.50 * _z1d(q_h) + 0.30 * _z1d(q_hmax) + 0.20 * _z1d(q_qk)
    w_res = Zt[:, 2:6, V2_NI["write_to_res"]].mean(axis=1)
    w_u5 = Zt[:, 2:6, V2_NI["cos_u_top5_hq"]].mean(axis=1)
    w_f4 = Zt[:, 2:6, V2_NI["final_top4_mass"]].mean(axis=1)
    qw_sal = 0.65 * q_sal + 0.35 * (0.35 * _z1d(w_res) + 0.40 * _z1d(w_u5) + 0.25 * _z1d(w_f4))
    u_top = np.zeros(S, dtype=int)
    u_top_qw = np.zeros(S, dtype=int)
    for si in range(S):
        iu = np.where(sids == si)[0]
        u_top[si] = int(iu[int(np.argmax(q_sal[iu]))]) if iu.size > 0 else 0
        u_top_qw[si] = int(iu[int(np.argmax(qw_sal[iu]))]) if iu.size > 0 else 0

    # Top session pair from 0-param `phi0`
    best_sc, sa, sb = -1e9, 0, min(1, S - 1)
    for i in range(S):
        for j in range(i + 1, S):
            if float(phi0[i, j]) > best_sc:
                best_sc, sa, sb = float(phi0[i, j]), i, j
    ua, ub = int(u_top[sa]), int(u_top[sb])
    ua_qw, ub_qw = int(u_top_qw[sa]), int(u_top_qw[sb])
    m3 = trace_causal_chain(feats, sa, sb, ua, ub, z_thr=z_thr, max_hops=1, use_row_z=False, pure_turn_anchor=True)
    m3_qw = trace_causal_chain(feats, sa, sb, ua_qw, ub_qw, z_thr=z_thr, max_hops=1, use_row_z=False, pure_turn_anchor=True)
    return dict(
        D0_sess_0p_q_raw=(sa, sb, ua, ub),
        D1_sess_0p_q_m3=(int(m3["pair"][0]), int(m3["pair"][1]), int(m3["pair_turns"][0]), int(m3["pair_turns"][1])),
        D2_sess_0p_qw_raw=(sa, sb, ua_qw, ub_qw),
        D3_sess_0p_qw_m3=(int(m3_qw["pair"][0]), int(m3_qw["pair"][1]), int(m3_qw["pair_turns"][0]), int(m3_qw["pair_turns"][1])),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--bench", choices=("statemem_a", "stale_syn", "stale_off"), required=True)
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--ckpt-univ", type=Path, default=Path("outputs/stale/stage1_n200_push/stage1_univ_small_dv_syncross.pt"))
    ap.add_argument("--ckpt-same", type=Path, default=None, help="Single-model same-family ckpt")
    ap.add_argument("--ckpt-crossfam", type=Path, default=None, help="Strict leave-one-family-out single-model ckpt")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prefill-chunk", type=int, default=256)
    ap.add_argument("--gpu-mib", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    weights = MODEL_PATHS[args.model]
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)

    if args.bench == "statemem_a":
        items = load_statemem_all(root / "third_party/ext_benches/StateMemBench/set_a.jsonl", limit=args.limit)
        ids = [it["id"] for it in items]
    else:
        all_st = load_stale_items(root / "third_party/STALE/T1_T2_400_FULL.json")
        cohort = get_split_cohort(all_st, "test60", seed=2026)
        if args.limit > 0:
            cohort = cohort[: args.limit]
        if args.bench == "stale_syn":
            wins, _ = build_all_synthetic_windows(cohort, all_st, k_sessions=5, seed=2026)
        else:
            wins, _ = build_deconfounded_windows(cohort, k_sessions=5, match_length=True, seed=2026)
        items = list(zip(cohort, wins))
        ids = [it["uid"] for it in cohort]

    missing = [(i, it, iid) for i, (it, iid) in enumerate(zip(items, ids)) if not (args.resume and (rows_dir / f"{iid}.json").exists())]
    print(f"[2x2 Flat-vs-Session {args.bench}/{args.model}] remaining={len(missing)}/{len(items)}", flush=True)

    if missing:
        tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
        torch.manual_seed(2026)
        torch.set_float32_matmul_precision("highest")
        model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
        ext = BiFlowV2Extractor(model, n_depth=8)

        loaded_ckpts: Dict[str, Any] = {}
        for cname, cpath in [("A_univ350", args.ckpt_univ), ("B1_same218", args.ckpt_same), ("B2_xfam218", args.ckpt_crossfam)]:
            if cpath is not None and cpath.exists():
                loaded_ckpts[cname] = load_any_stage1_ckpt(cpath)

        t0 = time.time()
        with torch.inference_mode():
            for num, (_, it, iid) in enumerate(missing, 1):
                gt_to, gt_tn = -1, -1
                if args.bench == "statemem_a":
                    sessions, dates, ev_sess = statemem_row_to_sessions(it)
                    q_txt = it["question"]
                    sys_p = "You are a helpful AI assistant tracking evolving facts and rules across multi-session conversations."
                    gp = render_multi_session_spans(tok, sessions, dates, q_txt, sys_p)
                    tokens, sess_spans, u_spans, t_sids, q_span = gp["tokens"], gp["session_spans"], gp["u_spans"], gp["t_sids"], gp["query_span"]
                    mode = str(it["mode"])
                    ev_set = sorted(set(int(x) for x in ev_sess))
                    target_latest = int(max(ev_sess))
                else:
                    raw_it, ws = it
                    q_txt = raw_it["probing_queries"]["dim3_query"]
                    gp = render_stale_granular_spans(tok, ws, q_txt, "dim3_query", raw_it)
                    u_spans, t_sids = [], []
                    for si, sess in enumerate(ws.sessions):
                        for ti, turn in enumerate(sess):
                            is_o = (si == ws.pos_old and ti == gp.old_fact_turn_idx)
                            is_n = (si == ws.pos_new and ti == gp.new_fact_turn_idx)
                            if turn.get("role") == "user" or is_o or is_n:
                                uid_u = len(u_spans)
                                u_spans.append(gp.turn_spans[si][ti])
                                t_sids.append(si)
                                if is_o:
                                    gt_to = uid_u
                                if is_n:
                                    gt_tn = uid_u
                    tokens, sess_spans, q_span = gp.tokens, gp.session_spans, gp.query_span
                    mode = str(raw_it.get("type", "unknown"))
                    ev_set = [int(ws.pos_old), int(ws.pos_new)]
                    target_latest = int(ws.pos_new)

                feats, _ = ext.extract(tokens, sess_spans, u_spans, t_sids, q_span, prefill_chunk=args.prefill_chunk, return_kv=False)
                sids_arr = np.asarray(t_sids, dtype=int)
                preds: Dict[str, List[int]] = {}  # each -> [s_a, s_b, u_a, u_b]

                # 1. Session-Top1 Trained routes (A: Cross-Model 350p, B1: Same-Model 218p, B2: Leave-One-Family-Out 218p)
                for cname, (ws_m, cr_m, f_idx, _) in loaded_ckpts.items():
                    s1 = infer_syncross_anyS_safe(feats, ws_m, cr_m, f_idx, top_k=1)
                    _, sa, sb, ua, ub = s1["cands"][0]
                    sa, sb, ua, ub = int(sa), int(sb), int(ua), int(ub)
                    preds[f"{cname}_raw"] = [sa, sb, ua, ub]
                    m3 = trace_causal_chain(feats, sa, sb, ua, ub, z_thr=1.35, max_hops=1, use_row_z=False, pure_turn_anchor=True)
                    preds[f"{cname}_m3_z135"] = [int(m3["pair"][0]), int(m3["pair"][1]), int(m3["pair_turns"][0]), int(m3["pair_turns"][1])]
                    m3_16 = trace_causal_chain(feats, sa, sb, ua, ub, z_thr=1.60, max_hops=1, use_row_z=False, pure_turn_anchor=True)
                    preds[f"{cname}_m3_z160"] = [int(m3_16["pair"][0]), int(m3_16["pair"][1]), int(m3_16["pair_turns"][0]), int(m3_16["pair_turns"][1])]

                # 2. Cell (1,2): Session-Top1 + 0 Trained Parameters!
                d_res = session_top1_zeroparam_locate(feats, z_thr=1.35)
                for k, (sa, sb, ua, ub) in d_res.items():
                    preds[k] = [sa, sb, ua, ub]
                d_res16 = session_top1_zeroparam_locate(feats, z_thr=1.60)
                preds["D1_sess_0p_q_m3_z160"] = list(d_res16["D1_sess_0p_q_m3"])
                preds["D3_sess_0p_qw_m3_z160"] = list(d_res16["D3_sess_0p_qw_m3"])

                # 3. Cell (2,2): 100% FLAT EVENT-LEVEL (ZERO session boundaries!) + 100% TRAINING-FREE (0 weights!)
                Zt = np.asarray(feats["Z_turn"], dtype=np.float32)
                Rt = np.asarray(feats["R_turn"], dtype=np.float32)
                xa_enr = np.asarray(feats["xa_turn_enr"], dtype=np.float32)
                for zt, tag in [(1.50, "z15"), (1.80, "z18")]:
                    f_res = flat_event_locate(Zt, Rt, xa_enr, z_thr=zt, min_gap=1)
                    for k, (ua, ub) in f_res.items():
                        # Map flat turn indices back to session ONLY for evaluation comparison!
                        preds[f"{k}_{tag}"] = [int(sids_arr[ua]), int(sids_arr[ub]), int(ua), int(ub)]

                rec = dict(
                    id=iid, mode=mode, S=len(sess_spans), M=len(u_spans),
                    event_sessions=ev_set, target_latest=target_latest,
                    gt_turns=[gt_to, gt_tn], preds=preds,
                )
                save(rows_dir / f"{iid}.json", rec)
                if num == 1 or num % 20 == 0 or num == len(missing):
                    dt = time.time() - t0
                    print(f"  [2x2 {args.bench}/{args.model} {num:3d}/{len(missing)}] elapsed={dt:.0f}s ({dt/num:.1f}s/item)", flush=True)
                if num % 25 == 0:
                    gc.collect()
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # PRINT 2x2 FACTORIAL SCORECARD!
    # =========================================================================
    rows = [json.loads((rows_dir / f"{iid}.json").read_text(encoding="utf8")) for iid in ids]
    modes = sorted({r["mode"] for r in rows})
    m_names = list(rows[0]["preds"].keys())
    is_stale = args.bench.startswith("stale")

    print(f"\n================ [2x2 FACTORIAL: FLAT vs SESSION x 0-PARAM vs TRAINED] {args.bench.upper()} / {args.model} (N={len(rows)}, avgM={np.mean([r['M'] for r in rows]):.1f}) ================")
    summary: Dict[str, Any] = dict(bench=args.bench, model=args.model, n=len(rows), avg_M=round(float(np.mean([r["M"] for r in rows])), 1), methods={})
    for mn in m_names:
        if is_stale:
            tn = np.mean([r["preds"][mn][3] == r["gt_turns"][1] for r in rows]) * 100
            tb = np.mean([r["preds"][mn][2] == r["gt_turns"][0] and r["preds"][mn][3] == r["gt_turns"][1] for r in rows]) * 100
            sn = np.mean([r["preds"][mn][1] == r["target_latest"] for r in rows]) * 100
            sb = np.mean([r["preds"][mn][0] == r["event_sessions"][0] and r["preds"][mn][1] == r["event_sessions"][1] for r in rows]) * 100
            t1_n = np.mean([r["preds"][mn][3] == r["gt_turns"][1] for r in rows if r["mode"] == "T1"]) * 100
            t2_n = np.mean([r["preds"][mn][3] == r["gt_turns"][1] for r in rows if r["mode"] == "T2"]) * 100
            summary["methods"][mn] = dict(TurnNew=round(tn, 1), TurnBoth=round(tb, 1), SessNew=round(sn, 1), SessBoth=round(sb, 1), T1_TurnNew=round(t1_n, 1), T2_TurnNew=round(t2_n, 1))
            print(f"  {mn:30s} | TurnNew={tn:5.1f}% (T1={t1_n:4.1f} T2={t2_n:4.1f}) TurnBoth={tb:5.1f}% | SessNew={sn:5.1f}% SessBoth={sb:5.1f}%")
        else:
            # Strictly require DISTINCT sessions `s_a != s_b` for Both+Lat & ChainBoth (so flat turns inside 1 session never get inflated credit!)
            cb = np.mean([r["preds"][mn][0] != r["preds"][mn][1] and r["preds"][mn][0] in r["event_sessions"] and r["preds"][mn][1] in r["event_sessions"] for r in rows]) * 100
            lat = np.mean([r["target_latest"] in (r["preds"][mn][0], r["preds"][mn][1]) for r in rows]) * 100
            bl = np.mean([r["preds"][mn][0] != r["preds"][mn][1] and r["preds"][mn][0] in r["event_sessions"] and r["preds"][mn][1] == r["target_latest"] for r in rows]) * 100
            lat_b = np.mean([r["preds"][mn][1] == r["target_latest"] for r in rows]) * 100
            by_m = {}
            mp = []
            for md in modes:
                sub = [r for r in rows if r["mode"] == md]
                v = np.mean([r["preds"][mn][0] != r["preds"][mn][1] and r["preds"][mn][0] in r["event_sessions"] and r["preds"][mn][1] == r["target_latest"] for r in sub]) * 100
                by_m[md] = round(float(v), 1)
                mp.append(f"{md[:4]}={v:4.1f}")
            summary["methods"][mn] = dict(BothLat=round(bl, 2), LatExact=round(lat_b, 2), LatAny=round(lat, 2), ChainBoth=round(cb, 2), by_mode=by_m)
            print(f"  {mn:30s} | Both+Lat={bl:5.1f}% (LatB={lat_b:4.1f}% CB={cb:4.1f}%) | " + " ".join(mp))
    save(args.out / "factorial_2x2_summary.json", summary)


if __name__ == "__main__":
    main()
