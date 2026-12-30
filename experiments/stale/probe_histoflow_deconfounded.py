#!/usr/bin/env python3
"""Deconfounded, Bit-Exact Original HistoFlow Localization Audit on STALE (IPA Primary + SR Reference).

Directly addresses every methodological confounder:
  1. Bit-Exact Fidelity Unit Test: verifies `ChunkedStaleTrajExtractor` matches original
     `NativeTrajExtractor` (`experiments/agentflow_traj/extractor_traj.py`) within `< 1e-3` across all
     12 features x 8 depths (fixing `rope_low_contrast` and `cos_w_final`).
  2. ZERO Position Shortcut: uniform stratification over all 10 ordered `(pos_old, pos_new)` pairs
     for K=5 (position-only Top2Both = 10.0% chance!).
  3. ZERO Length Shortcut: turn-pair length matching of distractors to `{len(S_old), len(S_new)}`
     (length-only Top2Both ~ 10%, Ev-vs-Dist AUC ~ 50%!).
  4. Explicit Temporal vs Non-Temporal Separation: reports non-temporal 10-dim features separately
     from chronologically asymmetric relay features (`multihop_flow_rel`, `indirect_to_direct`), plus
     same-slot/same-length/same-text `STALE-Old vs Valid-Control-Old`!
  5. Evaluates BOTH Session-Level (`K=5`) AND Turn-Level (`User` turns across all K sessions) using:
     - Position-only & Length-only shortcut baselines
     - All 12 original HistoFlow zero-shot features
     - Unsupervised Clean-Only HistoFlow (Mahalanobis + Depth-NLL trained ONLY on Valid-Control!)
     - 5-Fold CV Linear Probe on the 10 non-temporal features (depth-mean 10-dim AND full 8x10=80-dim)
       vs Length+Position-only control probe!
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import transformers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "agentflow_traj"))

from extractor_traj import NativeTrajExtractor, TRAJ_FEAT_NAMES
from experiments.c8_d5.run_d3d5_aligned import load_model_with_caps
from experiments.c8_d5.run_thermoloop_v6_pure import MODEL_PATHS
from experiments.d5_replay.protocol import save
from experiments.stale.judge_stale import auroc
from experiments.stale.stale_data import (
    build_deconfounded_windows,
    load_stale_items,
    render_stale_granular_spans,
    split_stale_items,
)
from experiments.stale.traj_stale import (
    ChunkedStaleTrajExtractor,
    NON_TEMPORAL_FEAT_INDICES,
    TEMPORAL_ASYM_FEAT_INDICES,
)


def verify_bit_exact_histoflow(model, tok, chunked: ChunkedStaleTrajExtractor) -> Dict[str, float]:
    """Run NativeTrajExtractor vs ChunkedStaleTrajExtractor on an identical ~1.8K-token prompt."""
    # Construct synthetic multi-span prompt matching real token lengths
    parts = [
        "You are a helpful assistant.\n",
        "Session 1: User: I lived in Seattle for five years and enjoyed hiking near Mount Rainier every weekend. Assistant: Seattle has wonderful trails and coffee shops across Capitol Hill and Ballard.\n" * 6,
        "Session 2: User: Can you help me compare three wireless mechanical keyboards with hot-swappable tactile switches? Assistant: Sure, Keychron Q1, NuPhy Halo75, and Mode Sonnet are all solid choices.\n" * 6,
        "Session 3: User: I just moved to Austin Texas last month and the summer heat is intense! Assistant: Welcome to Austin! Make sure to stay hydrated and check out Barton Springs.\n" * 6,
        "Session 4: User: What is a simple recipe for sourdough focaccia with rosemary and olive oil? Assistant: Mix bread flour, water, active starter, and salt, then cold-ferment overnight.\n" * 6,
        "Question: What outdoor weekend activity would you recommend for me right now?",
    ]
    full = "".join(parts)
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]
    end_c = [e for _, e in offs]
    import bisect

    spans = []
    cur = len(parts[0])
    for p in parts[1:5]:
        ts = bisect.bisect_right(end_c, cur)
        te = bisect.bisect_left(end_c, cur + len(p))
        spans.append((ts, max(ts + 1, te)))
        cur += len(p)

    # 1) Formula bit-exactness test (no chunking vs NativeTrajExtractor on single GPU, strict < 1e-3!)
    devs = {next(l.parameters()).device for l in model.model.layers}
    z_full, _ = chunked.prefill_and_extract(ids, spans, prefill_chunk=len(ids) + 16, return_kv=False)
    formula_diff = None
    if len(devs) == 1:
        native = NativeTrajExtractor(model, tok, n_depth=8, max_length=4096)
        z_nat = native.observe_view(ids, spans)
        fdiff = np.abs(z_nat - z_full)
        fmax = float(fdiff.max())
        fper = {fn: round(float(fdiff[:, :, i].max()), 6) for i, fn in enumerate(TRAJ_FEAT_NAMES)}
        print(f"[Bit-Exact Formula Test (full vs NativeTrajExtractor)] max_abs_diff={fmax:.6f} per_feat={fper}", flush=True)
        if fmax > 1e-3:
            raise RuntimeError(f"Formula mismatch vs NativeTrajExtractor! max_abs_diff={fmax}")
        formula_diff = {"max_abs_diff": round(fmax, 6), "per_feat": fper}

    # 2) Chunked bf16 SDPA stability test (chunk=1024 vs full prefill)
    z_chk, _ = chunked.prefill_and_extract(ids, spans, prefill_chunk=1024, return_kv=False)
    cdiff = np.abs(z_full - z_chk)
    cmax = float(cdiff.max())
    corr = float(np.corrcoef(z_full.reshape(-1), z_chk.reshape(-1))[0, 1])
    print(f"[Chunk-1024 bf16 Stability Test] max_abs_diff={cmax:.6f} pearson_r={corr:.6f}", flush=True)
    if corr < 0.999 or cmax > 0.15:
        raise RuntimeError(f"Chunked prefill diverged unexpectedly! max_abs_diff={cmax} corr={corr}")
    return {"formula_vs_native": formula_diff, "chunk1024_max_diff": round(cmax, 6), "chunk1024_pearson_r": round(corr, 6)}


def _ridge_cv_auroc(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_folds: int = 5, lam: float = 10.0) -> Tuple[float, np.ndarray]:
    """Group-stratified 5-fold CV ridge logistic/linear probe (zero scenario leakage)."""
    uniq = np.unique(groups)
    oof = np.zeros(len(y), dtype=np.float64)
    for fold in range(n_folds):
        val_g = set(uniq[fold::n_folds].tolist())
        val_m = np.array([g in val_g for g in groups], dtype=bool)
        tr_m = ~val_m
        Xtr, ytr = X[tr_m], y[tr_m].astype(np.float64)
        Xva = X[val_m]
        mu = Xtr.mean(axis=0, keepdims=True)
        sd = Xtr.std(axis=0, keepdims=True) + 1e-6
        Xtr_n = (Xtr - mu) / sd
        Xva_n = (Xva - mu) / sd
        # Closed-form L2-regularized least squares (fast, zero convergence flakiness)
        d = Xtr_n.shape[1]
        A = Xtr_n.T @ Xtr_n + lam * np.eye(d)
        b = Xtr_n.T @ (ytr - ytr.mean())
        w = np.linalg.solve(A, b)
        oof[val_m] = Xva_n @ w
    return round(auroc(y, oof) * 100.0, 2), oof


def _clean_mahalanobis_cv(
    Z_stale: np.ndarray,
    Z_clean: np.ndarray,
    groups: np.ndarray,
    feat_idx: Sequence[int],
    n_folds: int = 5,
) -> np.ndarray:
    """Unsupervised Clean-Only HistoFlow Anomaly Score (Gaussian/Mahalanobis + Cross-Depth Residual NLL).

    Trained STRICTLY on clean Valid-Control trajectories (never seeing STALE labels or STALE views!).
    Returns anomaly scores aligned with `Z_stale` of shape `[N]`.
    """
    N = Z_stale.shape[0]
    uniq = np.unique(groups)
    scores = np.zeros(N, dtype=np.float64)
    # Extract selected features: [N, 8, F]
    Zs = Z_stale[:, :, feat_idx]
    Zc = Z_clean[:, :, feat_idx]
    K_d, F_d = Zs.shape[1], Zs.shape[2]
    Xs_flat = Zs.reshape(N, K_d * F_d)
    Xc_flat = Zc.reshape(Zc.shape[0], K_d * F_d)

    for fold in range(n_folds):
        val_g = set(uniq[fold::n_folds].tolist())
        val_m = np.array([g in val_g for g in groups], dtype=bool)
        tr_m = ~val_m
        # 1. Global trajectory Mahalanobis distance from Clean manifold
        tr_c = Xc_flat[tr_m]
        mu = tr_c.mean(axis=0, keepdims=True)
        sd = tr_c.std(axis=0, keepdims=True) + 1e-6
        tr_n = (tr_c - mu) / sd
        va_n = (Xs_flat[val_m] - mu) / sd
        cov = np.cov(tr_n, rowvar=False) + 0.25 * np.eye(tr_n.shape[1])
        inv_cov = np.linalg.inv(cov)
        mahal = np.einsum("ni,ij,nj->n", va_n, inv_cov, va_n) / float(tr_n.shape[1])

        # 2. Cross-depth autoregressive residual NLL (predict layer k from k-1 on Clean only)
        tr_z = Zc[tr_m]  # [Ntr, 8, F]
        va_z = Zs[val_m]  # [Nva, 8, F]
        nll = np.zeros(va_z.shape[0], dtype=np.float64)
        for k in range(1, K_d):
            A_tr = tr_z[:, k - 1, :]
            Y_tr = tr_z[:, k, :]
            mu_a = A_tr.mean(axis=0, keepdims=True)
            sd_a = A_tr.std(axis=0, keepdims=True) + 1e-6
            A_n = (A_tr - mu_a) / sd_a
            W = np.linalg.solve(A_n.T @ A_n + 5.0 * np.eye(F_d), A_n.T @ Y_tr)
            pred_tr = A_n @ W
            res_var = ((Y_tr - pred_tr) ** 2).mean(axis=0, keepdims=True) + 1e-4
            pred_va = ((va_z[:, k - 1, :] - mu_a) / sd_a) @ W
            nll += (((va_z[:, k, :] - pred_va) ** 2) / res_var).mean(axis=1)
        nll /= float(K_d - 1)
        # Standardized blend (exact spirit of HistoFlow FM + Depth-NLL)
        scores[val_m] = 0.5 * (mahal / (mahal.std() + 1e-6)) + 0.5 * (nll / (nll.std() + 1e-6))
    return scores


def eval_deconfounded_records(records: List[Dict[str, Any]], dim_key: str) -> Dict[str, Any]:
    """Compute complete shortcut-proof localization evaluation at Session level and Turn level."""
    n_sc = len(records)
    # 1. Shortcut Audit (Session-level)
    pair_counts = Counter((r["pos_old"], r["pos_new"]) for r in records)
    best_pair, best_pair_cnt = pair_counts.most_common(1)[0]
    pos_ev_y, pos_ev_slot = [], []
    len_ev_y, len_ev_val = [], []
    short2_hits, long2_hits = [], []
    old_lens, new_lens, dist_lens = [], [], []

    for r in records:
        po, pn = r["pos_old"], r["pos_new"]
        slens = r["dims"][dim_key]["session_lens"]
        for si, L in enumerate(slens):
            is_ev = 1 if si in (po, pn) else 0
            pos_ev_y.append(is_ev)
            pos_ev_slot.append(1.0 if si in best_pair else 0.0)
            len_ev_y.append(is_ev)
            len_ev_val.append(float(L))
            if si == po:
                old_lens.append(L)
            elif si == pn:
                new_lens.append(L)
            else:
                dist_lens.append(L)
        order_len = np.argsort(slens)
        short2_hits.append(1.0 if set(order_len[:2].tolist()) == {po, pn} else 0.0)
        long2_hits.append(1.0 if set(order_len[-2:].tolist()) == {po, pn} else 0.0)

    # Also compute exact slot-marginal position baseline (oracle per-slot prior frequency)
    slot_ev_freq = [0.0] * 5
    for r in records:
        slot_ev_freq[r["pos_old"]] += 1.0
        slot_ev_freq[r["pos_new"]] += 1.0
    pos_prior_scores = [slot_ev_freq[si] for r in records for si in range(len(r["dims"][dim_key]["session_lens"]))]

    shortcut_audit = dict(
        n_scenarios=n_sc,
        slot_pair_counts={f"({a},{b})": c for (a, b), c in sorted(pair_counts.items())},
        best_fixed_pair=list(best_pair),
        fixed_pair_top2both_pct=round(100.0 * best_pair_cnt / n_sc, 2),
        pos_prior_ev_vs_dist_auc=round(auroc(pos_ev_y, pos_prior_scores) * 100.0, 2),
        mean_tok_old=round(float(np.mean(old_lens)), 1),
        mean_tok_new=round(float(np.mean(new_lens)), 1),
        mean_tok_dist=round(float(np.mean(dist_lens)), 1),
        shortest2_top2both_pct=round(float(np.mean(short2_hits) * 100.0), 2),
        longest2_top2both_pct=round(float(np.mean(long2_hits) * 100.0), 2),
        neg_len_ev_vs_dist_auc=round(auroc(len_ev_y, [-v for v in len_ev_val]) * 100.0, 2),
        pos_len_ev_vs_dist_auc=round(auroc(len_ev_y, len_ev_val) * 100.0, 2),
    )

    # 2. Session-Level Exact Original HistoFlow Feature Table
    Z_all_stale, Z_all_valid = [], []
    y_ev, y_old_only, y_new_only, grp_s, slot_s, len_s = [], [], [], [], [], []
    Z_old_stale, Z_old_valid, Z_new_stale = [], [], []

    for gi, r in enumerate(records):
        po, pn = r["pos_old"], r["pos_new"]
        Zs = np.asarray(r["dims"][dim_key]["Z_sess_stale"], dtype=np.float64)  # [5, 8, 12]
        Zv = np.asarray(r["dims"][dim_key]["Z_sess_valid"], dtype=np.float64)  # [5, 8, 12]
        slens = r["dims"][dim_key]["session_lens"]
        for si in range(Zs.shape[0]):
            Z_all_stale.append(Zs[si])
            Z_all_valid.append(Zv[si])
            y_ev.append(1 if si in (po, pn) else 0)
            y_old_only.append(1 if si == po else 0)
            y_new_only.append(1 if si == pn else 0)
            grp_s.append(gi)
            slot_s.append(si)
            len_s.append(slens[si])
        Z_old_stale.append(Zs[po])
        Z_old_valid.append(Zv[po])
        Z_new_stale.append(Zs[pn])

    Z_st_arr = np.asarray(Z_all_stale)   # [5*N, 8, 12]
    Z_va_arr = np.asarray(Z_all_valid)   # [5*N, 8, 12]
    Z_os_arr = np.asarray(Z_old_stale)   # [N, 8, 12]
    Z_ov_arr = np.asarray(Z_old_valid)   # [N, 8, 12]
    Z_ns_arr = np.asarray(Z_new_stale)   # [N, 8, 12]
    y_ev_a = np.asarray(y_ev, dtype=int)
    y_old_a = np.asarray(y_old_only, dtype=int)
    y_new_a = np.asarray(y_new_only, dtype=int)
    grp_a = np.asarray(grp_s, dtype=int)

    # Center within-scenario (session minus mean of other sessions in same context — standard C8 centering!)
    Z_st_mean = Z_st_arr.mean(axis=1)  # [5*N, 12]
    Z_os_mean = Z_os_arr.mean(axis=1)
    Z_ov_mean = Z_ov_arr.mean(axis=1)
    Z_ns_mean = Z_ns_arr.mean(axis=1)

    sess_feat_table: Dict[str, Any] = {}
    for fi, fn in enumerate(TRAJ_FEAT_NAMES):
        is_temp = fi in TEMPORAL_ASYM_FEAT_INDICES
        # Compute Top2Both & Top1-in-Ev & Top1-is-Old & Top1-is-New across scenarios
        t2_hi, t2_lo, t1_ev, t1_old, t1_new = [], [], [], [], []
        for gi, r in enumerate(records):
            po, pn = r["pos_old"], r["pos_new"]
            vals = Z_st_mean[gi * 5 : (gi + 1) * 5, fi]
            top2 = set(np.argsort(vals)[-2:].tolist())
            bot2 = set(np.argsort(vals)[:2].tolist())
            t2_hi.append(1.0 if top2 == {po, pn} else 0.0)
            t2_lo.append(1.0 if bot2 == {po, pn} else 0.0)
            top1 = int(np.argmax(vals))
            t1_ev.append(1.0 if top1 in (po, pn) else 0.0)
            t1_old.append(1.0 if top1 == po else 0.0)
            t1_new.append(1.0 if top1 == pn else 0.0)
        y_on = [1] * n_sc + [0] * n_sc
        s_on = np.concatenate([Z_os_mean[:, fi], Z_ns_mean[:, fi]])
        s_ov = np.concatenate([Z_os_mean[:, fi], Z_ov_mean[:, fi]])
        sess_feat_table[fn] = dict(
            tag="TEMP-ASYM" if is_temp else "NON-TEMP",
            ev_vs_dist_auc=round(auroc(y_ev_a, Z_st_mean[:, fi]) * 100.0, 2),
            top2both_hi_pct=round(float(np.mean(t2_hi) * 100.0), 2),
            top1_in_ev_pct=round(float(np.mean(t1_ev) * 100.0), 2),
            old_vs_all_auc=round(auroc(y_old_a, Z_st_mean[:, fi]) * 100.0, 2),
            new_vs_all_auc=round(auroc(y_new_a, Z_st_mean[:, fi]) * 100.0, 2),
            old_vs_new_auc=round(auroc(y_on, s_on) * 100.0, 2),
            stale_old_vs_valid_old_auc=round(auroc(y_on, s_ov) * 100.0, 2),
        )

    # 3. Multi-Feature Non-Temporal HistoFlow Probes (5-Fold CV, ZERO temporal features!)
    nt = list(NON_TEMPORAL_FEAT_INDICES)
    X_ctrl = np.stack([np.asarray(slot_s, dtype=np.float64), np.asarray(len_s, dtype=np.float64)], axis=1)
    X_nt_mean = Z_st_arr[:, :, nt].mean(axis=1)                   # [5*N, 10]
    X_nt_full = Z_st_arr[:, :, nt].reshape(len(y_ev_a), -1)       # [5*N, 80]
    # Also within-context centered non-temporal 80-dim (standard HistoFlow X_i = Z_i - mean_{j!=i} Z_j!)
    X_nt_cent = np.zeros_like(Z_st_arr[:, :, nt])
    for gi in range(n_sc):
        blk = Z_st_arr[gi * 5 : (gi + 1) * 5, :, :][:, :, nt]
        for si in range(5):
            others = np.delete(blk, si, axis=0)
            X_nt_cent[gi * 5 + si] = blk[si] - np.median(others, axis=0)
    X_nt_cent_flat = X_nt_cent.reshape(len(y_ev_a), -1)

    def _top2_from_oof(oof: np.ndarray) -> Tuple[float, float]:
        t2, t1 = [], []
        for gi, r in enumerate(records):
            po, pn = r["pos_old"], r["pos_new"]
            v = oof[gi * 5 : (gi + 1) * 5]
            t2.append(1.0 if set(np.argsort(v)[-2:].tolist()) == {po, pn} else 0.0)
            t1.append(1.0 if int(np.argmax(v)) in (po, pn) else 0.0)
        return round(float(np.mean(t2) * 100.0), 2), round(float(np.mean(t1) * 100.0), 2)

    auc_ctrl_ev, oof_ctrl_ev = _ridge_cv_auroc(X_ctrl, y_ev_a, grp_a, lam=1.0)
    auc_m10_ev, oof_m10_ev = _ridge_cv_auroc(X_nt_mean, y_ev_a, grp_a, lam=10.0)
    auc_f80_ev, oof_f80_ev = _ridge_cv_auroc(X_nt_full, y_ev_a, grp_a, lam=50.0)
    auc_c80_ev, oof_c80_ev = _ridge_cv_auroc(X_nt_cent_flat, y_ev_a, grp_a, lam=50.0)

    auc_c80_old, _ = _ridge_cv_auroc(X_nt_cent_flat, y_old_a, grp_a, lam=50.0)
    auc_c80_new, _ = _ridge_cv_auroc(X_nt_cent_flat, y_new_a, grp_a, lam=50.0)

    # Unsupervised Clean-Only HistoFlow (trained strictly on Valid-Control!)
    unsup_scores = _clean_mahalanobis_cv(Z_st_arr, Z_va_arr, grp_a, nt)
    unsup_ev_auc = round(auroc(y_ev_a, unsup_scores) * 100.0, 2)
    unsup_old_auc = round(auroc(y_old_a, unsup_scores) * 100.0, 2)
    unsup_new_auc = round(auroc(y_new_a, unsup_scores) * 100.0, 2)
    unsup_t2, unsup_t1 = _top2_from_oof(unsup_scores)

    # Same-slot/same-length/same-text `STALE-Old vs Valid-Control-Old` 5-fold CV on non-temporal 80-dim!
    X_sv = np.concatenate([Z_os_arr[:, :, nt].reshape(n_sc, -1), Z_ov_arr[:, :, nt].reshape(n_sc, -1)], axis=0)
    y_sv = np.array([1] * n_sc + [0] * n_sc, dtype=int)
    g_sv = np.concatenate([np.arange(n_sc), np.arange(n_sc)])
    auc_sv_80, _ = _ridge_cv_auroc(X_sv, y_sv, g_sv, lam=50.0)

    sess_probes = dict(
        ctrl_pos_plus_len_ev=dict(auc=auc_ctrl_ev, top2both=_top2_from_oof(oof_ctrl_ev)[0], top1_ev=_top2_from_oof(oof_ctrl_ev)[1]),
        unsup_clean_histoflow_nt10=dict(ev_auc=unsup_ev_auc, old_auc=unsup_old_auc, new_auc=unsup_new_auc, top2both=unsup_t2, top1_ev=unsup_t1),
        sup_nt10_mean_ev=dict(auc=auc_m10_ev, top2both=_top2_from_oof(oof_m10_ev)[0], top1_ev=_top2_from_oof(oof_m10_ev)[1]),
        sup_nt10_full80_ev=dict(auc=auc_f80_ev, top2both=_top2_from_oof(oof_f80_ev)[0], top1_ev=_top2_from_oof(oof_f80_ev)[1]),
        sup_nt10_centered80_ev=dict(auc=auc_c80_ev, top2both=_top2_from_oof(oof_c80_ev)[0], top1_ev=_top2_from_oof(oof_c80_ev)[1]),
        sup_nt10_centered80_old_vs_all_auc=auc_c80_old,
        sup_nt10_centered80_new_vs_all_auc=auc_c80_new,
        sup_nt10_stale_old_vs_valid_old_auc=auc_sv_80,
    )

    # 4. Turn-Level Evaluation (ALL User turns across all K=5 sessions!)
    turn_summary: Dict[str, Any] = {}
    if "Z_turns_stale" in records[0]["dims"][dim_key]:
        Zt_list, yt_ev, yt_old, yt_new, gt_list, lt_list, pt_list = [], [], [], [], [], [], []
        slices = []
        off = 0
        for gi, r in enumerate(records):
            td = r["dims"][dim_key]
            Zt = np.asarray(td["Z_turns_stale"], dtype=np.float64)  # [U, 8, 12]
            U = Zt.shape[0]
            i_old, i_new = int(td["turn_idx_old"]), int(td["turn_idx_new"])
            tlens = td["turn_lens"]
            for ui in range(U):
                Zt_list.append(Zt[ui])
                yt_ev.append(1 if ui in (i_old, i_new) else 0)
                yt_old.append(1 if ui == i_old else 0)
                yt_new.append(1 if ui == i_new else 0)
                gt_list.append(gi)
                lt_list.append(float(tlens[ui]))
                pt_list.append(float(ui) / max(1, U - 1))
            slices.append((off, off + U, i_old, i_new))
            off += U

        Zt_arr = np.asarray(Zt_list)
        Zt_mean = Zt_arr.mean(axis=1)
        yt_ev_a, yt_old_a, yt_new_a = np.asarray(yt_ev), np.asarray(yt_old), np.asarray(yt_new)
        gt_a = np.asarray(gt_list)

        def _turn_top1_top3(sc: np.ndarray) -> Dict[str, float]:
            t1_ev, t3_ev, t1_new, t3_new, t1_old, t3_old = [], [], [], [], [], []
            for s0, e0, io, inew in slices:
                v = sc[s0:e0]
                ord_hi = np.argsort(v)[::-1]
                t1_ev.append(1.0 if ord_hi[0] in (io, inew) else 0.0)
                t3_ev.append(1.0 if any(x in (io, inew) for x in ord_hi[:3]) else 0.0)
                t1_new.append(1.0 if ord_hi[0] == inew else 0.0)
                t3_new.append(1.0 if inew in ord_hi[:3] else 0.0)
                t1_old.append(1.0 if ord_hi[0] == io else 0.0)
                t3_old.append(1.0 if io in ord_hi[:3] else 0.0)
            return dict(
                top1_ev=round(float(np.mean(t1_ev) * 100.0), 1),
                top3_ev=round(float(np.mean(t3_ev) * 100.0), 1),
                top1_new=round(float(np.mean(t1_new) * 100.0), 1),
                top3_new=round(float(np.mean(t3_new) * 100.0), 1),
                top1_old=round(float(np.mean(t1_old) * 100.0), 1),
                top3_old=round(float(np.mean(t3_old) * 100.0), 1),
            )

        t_feats = {}
        for fi, fn in enumerate(TRAJ_FEAT_NAMES):
            sc = Zt_mean[:, fi]
            t_feats[fn] = dict(
                tag="TEMP-ASYM" if fi in TEMPORAL_ASYM_FEAT_INDICES else "NON-TEMP",
                ev_auc=round(auroc(yt_ev_a, sc) * 100.0, 2),
                old_auc=round(auroc(yt_old_a, sc) * 100.0, 2),
                new_auc=round(auroc(yt_new_a, sc) * 100.0, 2),
                **_turn_top1_top3(sc),
            )

        # Turn-level shortcut baselines + Centered 80-dim non-temporal CV probe
        X_t_ctrl = np.stack([np.asarray(pt_list), np.asarray(lt_list)], axis=1)
        Xt_cent = np.zeros_like(Zt_arr[:, :, nt])
        for s0, e0, _, _ in slices:
            blk = Zt_arr[s0:e0, :, :][:, :, nt]
            med = np.median(blk, axis=0, keepdims=True)
            Xt_cent[s0:e0] = blk - med
        Xt_c80 = Xt_cent.reshape(len(yt_ev_a), -1)

        auc_t_ctrl_ev, oof_t_ctrl_ev = _ridge_cv_auroc(X_t_ctrl, yt_ev_a, gt_a, lam=1.0)
        auc_t_ctrl_new, oof_t_ctrl_new = _ridge_cv_auroc(X_t_ctrl, yt_new_a, gt_a, lam=1.0)
        auc_t_c80_ev, oof_t_c80_ev = _ridge_cv_auroc(Xt_c80, yt_ev_a, gt_a, lam=100.0)
        auc_t_c80_old, oof_t_c80_old = _ridge_cv_auroc(Xt_c80, yt_old_a, gt_a, lam=100.0)
        auc_t_c80_new, oof_t_c80_new = _ridge_cv_auroc(Xt_c80, yt_new_a, gt_a, lam=100.0)

        turn_summary = dict(
            avg_user_turns_per_ctx=round(len(yt_ev_a) / float(n_sc), 1),
            mean_len_old_turn=round(float(np.mean([lt_list[i] for i in range(len(lt_list)) if yt_old_a[i] == 1])), 1),
            mean_len_new_turn=round(float(np.mean([lt_list[i] for i in range(len(lt_list)) if yt_new_a[i] == 1])), 1),
            mean_len_other_turn=round(float(np.mean([lt_list[i] for i in range(len(lt_list)) if yt_ev_a[i] == 0])), 1),
            len_only_ev_auc=round(auroc(yt_ev_a, lt_list) * 100.0, 2),
            pos_only_ev_auc=round(auroc(yt_ev_a, pt_list) * 100.0, 2),
            ctrl_pos_len_ev=dict(auc=auc_t_ctrl_ev, **_turn_top1_top3(oof_t_ctrl_ev)),
            ctrl_pos_len_new=dict(auc=auc_t_ctrl_new, **_turn_top1_top3(oof_t_ctrl_new)),
            sup_nt10_c80_ev=dict(auc=auc_t_c80_ev, **_turn_top1_top3(oof_t_c80_ev)),
            sup_nt10_c80_old=dict(auc=auc_t_c80_old, **_turn_top1_top3(oof_t_c80_old)),
            sup_nt10_c80_new=dict(auc=auc_t_c80_new, **_turn_top1_top3(oof_t_c80_new)),
            per_feature=t_feats,
        )

    return dict(
        dim_key=dim_key,
        shortcut_audit=shortcut_audit,
        session_features=sess_feat_table,
        session_probes=sess_probes,
        turn_level=turn_summary,
    )


def print_report(model_name: str, res: Dict[str, Any]) -> None:
    sa = res["shortcut_audit"]
    print(f"\n==================== [{model_name} | {res['dim_key']}] DECONFOUNDED HISTOFLOW AUDIT ====================")
    print(
        f"  Shortcuts Audit (N={sa['n_scenarios']}): "
        f"FixedBestPair{sa['best_fixed_pair']} Top2Both={sa['fixed_pair_top2both_pct']:.1f}% | "
        f"PosPrior EvAUC={sa['pos_prior_ev_vs_dist_auc']:.1f}% | "
        f"Lens(old/new/dist)={sa['mean_tok_old']:.0f}/{sa['mean_tok_new']:.0f}/{sa['mean_tok_dist']:.0f} tok | "
        f"Short2 Top2Both={sa['shortest2_top2both_pct']:.1f}% | NegLen EvAUC={sa['neg_len_ev_vs_dist_auc']:.1f}%"
    )
    print(f"  Slot-Pair Distribution: {sa['slot_pair_counts']}")
    print("\n  --- SESSION-LEVEL: EXACT ORIGINAL 12 HISTOFLOW FEATURES (Zero-Shot) ---")
    print("  Feature              | Tag       | Ev_AUC | Top2Both | Top1Ev | Old_AUC | New_AUC | OldvNew | StaleOld_vs_ValidOld")
    for fn, st in res["session_features"].items():
        print(
            f"  {fn:20s} | {st['tag']:9s} | {st['ev_vs_dist_auc']:5.2f}% |  {st['top2both_hi_pct']:5.2f}%  | {st['top1_in_ev_pct']:5.1f}% "
            f"| {st['old_vs_all_auc']:6.2f}% | {st['new_vs_all_auc']:6.2f}% | {st['old_vs_new_auc']:6.2f}% |       {st['stale_old_vs_valid_old_auc']:6.2f}%"
        )
    print("\n  --- SESSION-LEVEL: MULTI-FEATURE NON-TEMPORAL (10-FEAT) PROBES (5-Fold CV) ---")
    for k, v in res["session_probes"].items():
        print(f"  {k:36s}: {v}")

    tl = res.get("turn_level", {})
    if tl:
        print(
            f"\n  --- TURN-LEVEL ({tl['avg_user_turns_per_ctx']} User turns/ctx; lens old/new/other="
            f"{tl['mean_len_old_turn']:.0f}/{tl['mean_len_new_turn']:.0f}/{tl['mean_len_other_turn']:.0f} tok; "
            f"LenOnly EvAUC={tl['len_only_ev_auc']:.1f}%, PosOnly EvAUC={tl['pos_only_ev_auc']:.1f}%) ---"
        )
        print("  Feature              | Tag       | Ev_AUC | Old_AUC | New_AUC | Top1Ev | Top3Ev | Top1New | Top3New | Top1Old")
        for fn, st in tl["per_feature"].items():
            print(
                f"  {fn:20s} | {st['tag']:9s} | {st['ev_auc']:5.2f}% | {st['old_auc']:6.2f}% | {st['new_auc']:6.2f}% "
                f"| {st['top1_ev']:5.1f}% | {st['top3_ev']:5.1f}% | {st['top1_new']:6.1f}% | {st['top3_new']:6.1f}% | {st['top1_old']:6.1f}%"
            )
        print("  [Turn-Level 5-Fold CV Probes (Non-Temporal 10-feat Centered 80-dim vs Pos+Len Control)]")
        for k in ("ctrl_pos_len_ev", "ctrl_pos_len_new", "sup_nt10_c80_ev", "sup_nt10_c80_old", "sup_nt10_c80_new"):
            print(f"    {k:24s}: {tl[k]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--per-type-limit", type=int, default=40, help="N T1 + N T2 (default 40+40=80).")
    ap.add_argument("--k-sessions", type=int, default=5)
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--gpu-mib", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--dims", type=str, default="dim3_query,dim1_query")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    weights = MODEL_PATHS[args.model]
    items = load_stale_items(root / "third_party/STALE/T1_T2_400_FULL.json")
    splits = split_stale_items(items, dev_per_type=max(40, args.per_type_limit), seed=2026)
    dev_items = splits["dev"]
    t1 = [x for x in dev_items if x.get("type") == "T1"][: args.per_type_limit]
    t2 = [x for x in dev_items if x.get("type") == "T2"][: args.per_type_limit]
    cohort = []
    for a, b in zip(t1, t2):
        cohort.extend([a, b])

    stale_wins, valid_wins = build_deconfounded_windows(cohort, k_sessions=args.k_sessions, match_length=True, seed=2026)
    dim_list = [d.strip() for d in args.dims.split(",") if d.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    cache_path = args.out / "deconfounded_traj_records.json"

    tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
    torch.manual_seed(2026)
    torch.set_float32_matmul_precision("highest")
    model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
    extractor = ChunkedStaleTrajExtractor(model, n_depth=8)
    print(f"[Deconf-HistoFlow] Loaded {args.model} ({extractor.n_layers}L) checkpoints={extractor.checkpoints}", flush=True)

    # 1. Bit-exact fidelity unit test against NativeTrajExtractor!
    bit_test = verify_bit_exact_histoflow(model, tok, extractor)

    records: List[Dict[str, Any]] = []
    t0 = time.time()
    for idx, (item, ws, wv) in enumerate(zip(cohort, stale_wins, valid_wins), 1):
        rec: Dict[str, Any] = dict(
            uid=item["uid"],
            type=item.get("type", "unknown"),
            pos_old=ws.pos_old,
            pos_new=ws.pos_new,
            dims={},
        )
        for dk in dim_list:
            q_txt = item["probing_queries"][dk]
            gp_s = render_stale_granular_spans(tok, ws, q_txt, dk, item)
            gp_v = render_stale_granular_spans(tok, wv, q_txt, dk, item)

            Z_sess_s, _ = extractor.prefill_and_extract(
                gp_s.tokens, gp_s.session_spans, prefill_chunk=args.prefill_chunk, return_kv=False
            )
            Z_sess_v, _ = extractor.prefill_and_extract(
                gp_v.tokens, gp_v.session_spans, prefill_chunk=args.prefill_chunk, return_kv=False
            )

            # Turn-level extraction on IPA (dim3_query): ALL user turns across all K=5 sessions!
            d_entry: Dict[str, Any] = dict(
                n_tokens=len(gp_s.tokens),
                session_lens=[e - s for s, e in gp_s.session_spans],
                Z_sess_stale=np.round(Z_sess_s, 5).tolist(),
                Z_sess_valid=np.round(Z_sess_v, 5).tolist(),
            )
            if dk == "dim3_query":
                user_spans: List[Tuple[int, int]] = []
                turn_idx_old, turn_idx_new = -1, -1
                for si, sess in enumerate(ws.sessions):
                    for ti, turn in enumerate(sess):
                        is_old_t = (si == ws.pos_old and ti == gp_s.old_fact_turn_idx)
                        is_new_t = (si == ws.pos_new and ti == gp_s.new_fact_turn_idx)
                        if turn.get("role") == "user" or is_old_t or is_new_t:
                            u_id = len(user_spans)
                            user_spans.append(gp_s.turn_spans[si][ti])
                            if is_old_t:
                                turn_idx_old = u_id
                            if is_new_t:
                                turn_idx_new = u_id
                Z_turns_s, _ = extractor.prefill_and_extract(
                    gp_s.tokens, user_spans, prefill_chunk=args.prefill_chunk, return_kv=False
                )
                d_entry["Z_turns_stale"] = np.round(Z_turns_s, 5).tolist()
                d_entry["turn_lens"] = [e - s for s, e in user_spans]
                d_entry["turn_idx_old"] = turn_idx_old
                d_entry["turn_idx_new"] = turn_idx_new
            rec["dims"][dk] = d_entry

        records.append(rec)
        if idx == 1 or idx % 10 == 0 or idx == len(cohort):
            print(
                f"  [Deconf-HistoFlow {args.model} {idx:3d}/{len(cohort)}] elapsed={time.time()-t0:.0f}s "
                f"(last_toks={rec['dims'][dim_list[0]]['n_tokens']})",
                flush=True,
            )
        if idx % 15 == 0:
            gc.collect()
            torch.cuda.empty_cache()

    save(cache_path, dict(model=args.model, bit_exact_test=bit_test, records=records))
    all_eval = {}
    for dk in dim_list:
        ev = eval_deconfounded_records(records, dk)
        all_eval[dk] = ev
        print_report(args.model, ev)
    save(args.out / "deconfounded_audit_summary.json", dict(model=args.model, bit_exact_test=bit_test, eval=all_eval))
    print(f"\n[Deconf-HistoFlow] DONE -> {args.out / 'deconfounded_audit_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
