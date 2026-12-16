"""Module B (B1-B10 Mechanism & Decomposition) & Module C (Compute, Scoring, Latency).

Covers all items in docs/EXPERIMENT_PLAN.md Sections B & C:
  B1-B4 : Full 2x2 Copula(off/on) x CausalSeq(off/on) on 36d + interaction term
          I = (H_{Seq,Ins} - H_{Point,Ins}) - (H_{Seq,Wrong} - H_{Point,Wrong})
          with paired bootstrap CI + stratification by trajectory length & pollution position.
  B5-B9 : Capacity & Ensemble Controls:
          Point+Point (2 seeds), Seq+Seq (2 seeds), Point+Seq (Dual), 2x-Point, 2x-Seq
          + 4-way Venn hit analysis (both / only_Point / only_Seq / neither) on wrong & insuff.
  B10   : CausalSeq history intervention (orig / shuffled / reversed / prev_only / no_history)
          + train_test_shuffled control, broken down by wrong vs insufficient.
  C     : Same-checkpoint scoring ablation (Residual / CNF-NLL / Fused), RK4 steps (2/4/8/16),
          feature sets (28d/36d/71d), factorization (1-block Joint vs 3-block Factorized),
          and Batched amortized vs Single-request online latency (P50/P95 ms).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from core_common import (
    assemble_canonical_features,
    build_audit_manifest,
    evaluate_detector_full,
    load_v3_cache,
    paired_bootstrap_ci,
    split_by_seed_id,
)
from flow_v4_models import FactorizedHistoFlowV4, fisher_conformal_fusion, zscore_fuse


def _stratify_by_traj_and_pos(
    scores: np.ndarray,
    labels: np.ndarray,
    sample_ids: Sequence[str],
    views: Sequence[str],
    ptypes: Sequence[str],
) -> Dict[str, Dict[str, float]]:
    """Stratify Hit@1 by trajectory length (short<=4, med 5-7, long>=8) and pollution pos (early/mid/late)."""
    trajs: Dict[str, List[Tuple[float, int, str]]] = defaultdict(list)
    for sc, lb, sid, vw, pt in zip(scores, labels, sample_ids, views, ptypes):
        if str(vw) == "polluted":
            trajs[str(sid)].append((float(sc), int(lb), str(pt)))

    len_buckets: Dict[str, List[float]] = defaultdict(list)
    pos_buckets: Dict[str, List[float]] = defaultdict(list)

    for sid, evs in trajs.items():
        pos_idxs = [i for i, (_, y, _) in enumerate(evs) if y == 1]
        if not pos_idxs:
            continue
        L = len(evs)
        top_i = int(np.argmax([x[0] for x in evs]))
        hit = 1.0 if evs[top_i][1] == 1 else 0.0

        lb = "short(<=4)" if L <= 4 else ("med(5-7)" if L <= 7 else "long(>=8)")
        len_buckets[lb].append(hit)

        rel_pos = pos_idxs[0] / max(L - 1, 1)
        pb = "early(<0.33)" if rel_pos < 0.33 else ("mid(0.33-0.67)" if rel_pos <= 0.67 else "late(>0.67)")
        pos_buckets[pb].append(hit)

    return {
        "by_length": {k: {"hit1": float(np.mean(v)), "n": len(v)} for k, v in sorted(len_buckets.items())},
        "by_position": {k: {"hit1": float(np.mean(v)), "n": len(v)} for k, v in sorted(pos_buckets.items())},
    }


def _venn_4way(
    hit_a: Dict[str, int],
    hit_b: Dict[str, int],
    sid_to_ptype: Dict[str, str],
) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    common = sorted(set(hit_a.keys()) & set(hit_b.keys()))
    for subset in ("all", "wrong", "insufficient"):
        sids = [s for s in common if subset == "all" or sid_to_ptype.get(s) == subset]
        both = sum(1 for s in sids if hit_a[s] == 1 and hit_b[s] == 1)
        only_a = sum(1 for s in sids if hit_a[s] == 1 and hit_b[s] == 0)
        only_b = sum(1 for s in sids if hit_a[s] == 0 and hit_b[s] == 1)
        neither = sum(1 for s in sids if hit_a[s] == 0 and hit_b[s] == 0)
        out[subset] = {"both": both, "only_A": only_a, "only_B": only_b, "neither": neither, "total": len(sids)}
    return out


def _fit_and_eval_flow(
    X_tr: np.ndarray, X_cal: np.ndarray, X_te: np.ndarray,
    co_tr: np.ndarray, cc_tr: np.ndarray, tk_tr: Sequence[str],
    co_cal: np.ndarray, cc_cal: np.ndarray, tk_cal: Sequence[str],
    co_te: np.ndarray, cc_te: np.ndarray, tk_te: Sequence[str],
    blocks: Sequence[Sequence[int]],
    m_norm: np.ndarray,
    *,
    use_copula: bool,
    use_causal_seq: bool,
    ctx_h: int = 48,
    vel_h: int = 96,
    epochs: int = 120,
    n_steps: int = 8,
    seed: int = 42,
    device: str = "cpu",
    train_history_mode: str = "orig",
) -> Tuple[FactorizedHistoFlowV4, np.ndarray, np.ndarray, float, float]:
    t0 = time.perf_counter()
    fm = FactorizedHistoFlowV4(
        blocks, full_b_dim=X_tr.shape[1], c_dim=co_tr.shape[1],
        use_copula=use_copula, use_causal_seq=use_causal_seq,
        ctx_h=ctx_h, vel_h=vel_h, epochs=epochs, seed=seed, device=device,
    )
    fm.fit(X_tr, co_tr, cc_tr, tk_tr, train_history_mode=train_history_mode)
    fit_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    c_cal = fm.score_components(X_cal, co_cal, cc_cal, tk_cal, n_steps=n_steps)
    c_te = fm.score_components(X_te, co_te, cc_te, tk_te, n_steps=n_steps)
    c_norm = [c[m_norm] for c in c_cal]
    sc_te, _ = fisher_conformal_fusion(c_te, c_norm)
    sc_cal, _ = fisher_conformal_fusion(c_cal, c_norm)
    inf_s = time.perf_counter() - t1
    return fm, sc_te, sc_cal, fit_s, inf_s


def run_module_bc_suite(
    cache: Dict[str, Any],
    *,
    seeds: Sequence[int] = (42, 43, 44),
    epochs: int = 120,
    device: str = "cpu",
    cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    tr_pfx = "tr" if "tr_ctx_origin" in cache else "train"
    te_pfx = "te" if "te_ctx_origin" in cache else "test"

    X36_tr, blk36, _ = assemble_canonical_features(cache, tr_pfx, "36d")
    X36_cal, _, _ = assemble_canonical_features(cache, "cal", "36d")
    X36_te, _, _ = assemble_canonical_features(cache, te_pfx, "36d")

    co_tr, cc_tr = cache[f"{tr_pfx}_ctx_origin"].astype(np.float32), cache[f"{tr_pfx}_ctx_current"].astype(np.float32)
    co_cal, cc_cal = cache["cal_ctx_origin"].astype(np.float32), cache["cal_ctx_current"].astype(np.float32)
    co_te, cc_te = cache[f"{te_pfx}_ctx_origin"].astype(np.float32), cache[f"{te_pfx}_ctx_current"].astype(np.float32)

    tk_tr = [str(x) for x in cache[f"{tr_pfx}_traj_keys"].tolist()]
    tk_cal = [str(x) for x in cache["cal_traj_keys"].tolist()]
    tk_te = [str(x) for x in cache[f"{te_pfx}_traj_keys"].tolist()]
    sids_cal = cache["cal_seed_ids"].astype(str).tolist()

    y_te = cache[f"{te_pfx}_labels"].astype(np.int32)
    sids_te = [str(x) for x in cache[f"{te_pfx}_sample_ids"].tolist()]
    views_te = [str(x) for x in cache[f"{te_pfx}_views"].tolist()]
    ptypes_te = [str(x) for x in cache[f"{te_pfx}_pollution_types"].tolist()]
    n_test_trajs = max(1, len(set(zip(sids_te, views_te))))
    sid_to_ptype = {s: pt for s, vw, pt in zip(sids_te, views_te, ptypes_te) if vw == "polluted"}
    seed_of = dict(zip(sids_te,cache["te_seed_ids"].astype(str)))
    effects = {}
    def interaction_ci(seq,pt):
        # Resample whole seeds once per replicate, preserving both pollution types.
        units=defaultdict(lambda:np.zeros(4))
        for sid,h in seq["per_sid_hit1"].items():
            typ=sid_to_ptype[sid]
            if typ not in ("insufficient","wrong"): continue
            j=0 if typ=="insufficient" else 2
            row=units[seed_of[sid]]
            row[j]+=h-pt["per_sid_hit1"][sid]
            row[j+1]+=1
        if not units: return None
        u=np.array(list(units.values()))
        rng=np.random.default_rng(42)
        stats=[]
        for _ in range(100):
            b=u[rng.integers(len(u),size=(100,len(u)))].sum(axis=1)
            b=b[(b[:,1]>0)&(b[:,3]>0)]
            stats.extend(b[:,0]/b[:,1]-b[:,2]/b[:,3])
        return np.quantile(stats,[.025,.975]).tolist() if stats else None

    def _eval_pack(sc_te: np.ndarray) -> Dict[str, Any]:
        e_all = evaluate_detector_full(sc_te, y_te, sids_te, views_te, ptypes_te)
        e_w = evaluate_detector_full(sc_te, y_te, sids_te, views_te, ptypes_te, ptype_filter="wrong")
        e_i = evaluate_detector_full(sc_te, y_te, sids_te, views_te, ptypes_te, ptype_filter="insufficient")
        return {
            "event_auroc": e_all["event_auroc"],
            "traj_auroc": e_all["traj_auroc"],
            "tpr_at_10fpr": e_all["tpr_at_10fpr"],
            "hit1": e_all["hit1"],
            "hit3": e_all["hit3"],
            "wrong_hit1": e_w["hit1"],
            "insuff_hit1": e_i["hit1"],
            "per_sid_hit1": e_all["per_sid_hit1"],
            "stratified": _stratify_by_traj_and_pos(sc_te, y_te, sids_te, views_te, ptypes_te),
        }

    # ------------------------------------------------------------------
    # B1-B4: 2x2 Copula x CausalSeq + Interaction I
    # ------------------------------------------------------------------
    b14_seeds: Dict[int, Dict[str, Any]] = {}
    interaction_vals: List[float] = []
    sd0 = seeds[0]
    m_norm_0, _ = split_by_seed_id(sids_cal, frac_a=0.5, seed=42)

    cached_models_sd0: Dict[str, Any] = {}
    for sd in seeds:
        m_norm, _ = split_by_seed_id(sids_cal, frac_a=0.5, seed=42)
        b14_seeds[sd] = {}
        for tag, u_cop, u_seq in [
            ("B1_NoCop_NoSeq", False, False),
            ("B2_Cop_NoSeq_Point", True, False),
            ("B3_NoCop_Seq", False, True),
            ("B4_Cop_Seq", True, True),
        ]:
            fm, sc_te, sc_cal, fit_s, inf_s = _fit_and_eval_flow(
                X36_tr, X36_cal, X36_te, co_tr, cc_tr, tk_tr, co_cal, cc_cal, tk_cal, co_te, cc_te, tk_te,
                blk36, m_norm, use_copula=u_cop, use_causal_seq=u_seq, epochs=epochs, seed=sd, device=device,
            )
            ev = _eval_pack(sc_te)
            b14_seeds[sd][tag] = {
                **ev,
                "params": fm.count_parameters(),
                "fit_sec": fit_s,
                "infer_ms_per_traj": inf_s * 1000.0 / (n_test_trajs + max(1, len(set(tk_cal)))),
            }
            if sd == sd0:
                cached_models_sd0[tag] = (fm, sc_te, sc_cal, ev["per_sid_hit1"])

        b1,b2,b3,b4 = b14_seeds[sd].values()
        def interaction(seq,pt):
            return (seq["insuff_hit1"]-pt["insuff_hit1"])-(seq["wrong_hit1"]-pt["wrong_hit1"])
        i0,i1 = interaction(b3,b1),interaction(b4,b2)
        effects[str(sd)] = {"no_copula":i0,"copula":i1,
            "no_copula_ci95":interaction_ci(b3,b1),"copula_ci95":interaction_ci(b4,b2)}
        interaction_vals.append((i0+i1)/2)

    # ------------------------------------------------------------------
    # B5-B9: Capacity & Homogeneous vs Heterogeneous Ensembles + 4-way Venn
    # ------------------------------------------------------------------
    fm_pt1, sc_pt1_te, sc_pt1_cal, hit_pt1 = cached_models_sd0["B2_Cop_NoSeq_Point"]
    fm_sq1, sc_sq1_te, sc_sq1_cal, hit_sq1 = cached_models_sd0["B3_NoCop_Seq"]

    fm_pt2, sc_pt2_te, sc_pt2_cal, _, _ = _fit_and_eval_flow(
        X36_tr, X36_cal, X36_te, co_tr, cc_tr, tk_tr, co_cal, cc_cal, tk_cal, co_te, cc_te, tk_te,
        blk36, m_norm_0, use_copula=True, use_causal_seq=False, epochs=epochs, seed=sd0 + 777, device=device,
    )
    fm_sq2, sc_sq2_te, sc_sq2_cal, _, _ = _fit_and_eval_flow(
        X36_tr, X36_cal, X36_te, co_tr, cc_tr, tk_tr, co_cal, cc_cal, tk_cal, co_te, cc_te, tk_te,
        blk36, m_norm_0, use_copula=False, use_causal_seq=True, epochs=epochs, seed=sd0 + 888, device=device,
    )
    fm_pt2x, sc_pt2x_te, _, fit_pt2x, inf_pt2x = _fit_and_eval_flow(
        X36_tr, X36_cal, X36_te, co_tr, cc_tr, tk_tr, co_cal, cc_cal, tk_cal, co_te, cc_te, tk_te,
        blk36, m_norm_0, use_copula=True, use_causal_seq=False, ctx_h=72, vel_h=144, epochs=epochs, seed=sd0, device=device,
    )
    fm_sq2x, sc_sq2x_te, _, fit_sq2x, inf_sq2x = _fit_and_eval_flow(
        X36_tr, X36_cal, X36_te, co_tr, cc_tr, tk_tr, co_cal, cc_cal, tk_cal, co_te, cc_te, tk_te,
        blk36, m_norm_0, use_copula=False, use_causal_seq=True, ctx_h=72, vel_h=144, epochs=epochs, seed=sd0, device=device,
    )

    sc_b5_pp = zscore_fuse(sc_pt1_te, sc_pt1_cal[m_norm_0], sc_pt2_te, sc_pt2_cal[m_norm_0], 0.5)
    sc_b6_ss = zscore_fuse(sc_sq1_te, sc_sq1_cal[m_norm_0], sc_sq2_te, sc_sq2_cal[m_norm_0], 0.5)
    sc_b7_ps = zscore_fuse(sc_pt1_te, sc_pt1_cal[m_norm_0], sc_sq1_te, sc_sq1_cal[m_norm_0], 0.5)

    b59_res = {}
    for tag, sc_te, params in [
        ("B5_Point_plus_Point", sc_b5_pp, fm_pt1.count_parameters() + fm_pt2.count_parameters()),
        ("B6_Seq_plus_Seq", sc_b6_ss, fm_sq1.count_parameters() + fm_sq2.count_parameters()),
        ("B7_Dual_Point_plus_Seq", sc_b7_ps, fm_pt1.count_parameters() + fm_sq1.count_parameters()),
        ("B8_2xWidth_Point", sc_pt2x_te, fm_pt2x.count_parameters()),
        ("B9_2xWidth_Seq", sc_sq2x_te, fm_sq2x.count_parameters()),
    ]:
        ev = _eval_pack(sc_te)
        b59_res[tag] = {**ev, "params": int(params)}

    venn_pt_vs_sq = _venn_4way(hit_pt1, hit_sq1, sid_to_ptype)
    common_sids = sorted(set(hit_pt1.keys()) & set(hit_sq1.keys()))
    hit_b7 = _eval_pack(sc_b7_ps)["per_sid_hit1"]
    hit_b5 = _eval_pack(sc_b5_pp)["per_sid_hit1"]
    boot_b7_vs_b5 = paired_bootstrap_ci(
        [hit_b7[s] for s in common_sids], [hit_b5[s] for s in common_sids], [seed_of[s] for s in common_sids],
    )

    # ------------------------------------------------------------------
    # B10: History Intervention on CausalSeq
    # ------------------------------------------------------------------
    b10_res: Dict[str, Any] = {}
    for hmode in ("orig", "shuffled", "reversed", "prev_only", "no_history"):
        c_cal = fm_sq1.score_components(X36_cal, co_cal, cc_cal, tk_cal, n_steps=8, history_mode=hmode)
        c_te = fm_sq1.score_components(X36_te, co_te, cc_te, tk_te, n_steps=8, history_mode=hmode)
        sc_te, _ = fisher_conformal_fusion(c_te, [c[m_norm_0] for c in c_cal])
        ev = _eval_pack(sc_te)
        b10_res[f"test_{hmode}"] = {k: v for k, v in ev.items() if k not in ("per_sid_hit1", "stratified")}

    # B10 train_test_shuffled control
    fm_shuf, _, _, _, _ = _fit_and_eval_flow(
        X36_tr, X36_cal, X36_te, co_tr, cc_tr, tk_tr, co_cal, cc_cal, tk_cal, co_te, cc_te, tk_te,
        blk36, m_norm_0, use_copula=False, use_causal_seq=True, epochs=epochs, seed=sd0, device=device,
        train_history_mode="shuffled",
    )
    c_cal_sh = fm_shuf.score_components(X36_cal, co_cal, cc_cal, tk_cal, n_steps=8, history_mode="shuffled")
    c_te_sh = fm_shuf.score_components(X36_te, co_te, cc_te, tk_te, n_steps=8, history_mode="shuffled")
    sc_te_sh, _ = fisher_conformal_fusion(c_te_sh, [c[m_norm_0] for c in c_cal_sh])
    ev_sh = _eval_pack(sc_te_sh)
    b10_res["train_and_test_shuffled"] = {k: v for k, v in ev_sh.items() if k not in ("per_sid_hit1", "stratified")}

    # ------------------------------------------------------------------
    # Module C: Scoring, RK4 Steps, Feature Dims, Factorization, Online Latency
    # ------------------------------------------------------------------
    c_scoring: Dict[str, Any] = {}
    for label, inc_r, inc_n in [("Residual_only", True, False), ("CNF_NLL_only", False, True), ("Fused_Res_NLL", True, True)]:
        t0 = time.perf_counter()
        cp_cal = fm_pt1.score_components(X36_cal, co_cal, cc_cal, tk_cal, include_residual=inc_r, include_nll=inc_n, n_steps=8)
        cp_te = fm_pt1.score_components(X36_te, co_te, cc_te, tk_te, include_residual=inc_r, include_nll=inc_n, n_steps=8)
        sp_te, _ = fisher_conformal_fusion(cp_te, [c[m_norm_0] for c in cp_cal])
        sp_cal, _ = fisher_conformal_fusion(cp_cal, [c[m_norm_0] for c in cp_cal])
        cs_cal = fm_sq1.score_components(X36_cal, co_cal, cc_cal, tk_cal, include_residual=inc_r, include_nll=inc_n, n_steps=8)
        cs_te = fm_sq1.score_components(X36_te, co_te, cc_te, tk_te, include_residual=inc_r, include_nll=inc_n, n_steps=8)
        ss_te, _ = fisher_conformal_fusion(cs_te, [c[m_norm_0] for c in cs_cal])
        ss_cal, _ = fisher_conformal_fusion(cs_cal, [c[m_norm_0] for c in cs_cal])
        sd_te = zscore_fuse(sp_te, sp_cal[m_norm_0], ss_te, ss_cal[m_norm_0], 0.5)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / (n_test_trajs + max(1, len(set(tk_cal))))
        ev = _eval_pack(sd_te)
        c_scoring[label] = {
            **{k: v for k, v in ev.items() if k not in ("per_sid_hit1", "stratified")},
            "batched_ms_per_traj": float(elapsed_ms),
        }

    c_rk4: Dict[str, Any] = {}
    for steps in (2, 4, 8, 16):
        t0 = time.perf_counter()
        cp_cal = fm_pt1.score_components(X36_cal, co_cal, cc_cal, tk_cal, n_steps=steps)
        cp_te = fm_pt1.score_components(X36_te, co_te, cc_te, tk_te, n_steps=steps)
        sp_te, _ = fisher_conformal_fusion(cp_te, [c[m_norm_0] for c in cp_cal])
        sp_cal, _ = fisher_conformal_fusion(cp_cal, [c[m_norm_0] for c in cp_cal])
        cs_cal = fm_sq1.score_components(X36_cal, co_cal, cc_cal, tk_cal, n_steps=steps)
        cs_te = fm_sq1.score_components(X36_te, co_te, cc_te, tk_te, n_steps=steps)
        ss_te, _ = fisher_conformal_fusion(cs_te, [c[m_norm_0] for c in cs_cal])
        ss_cal, _ = fisher_conformal_fusion(cs_cal, [c[m_norm_0] for c in cs_cal])
        sd_te = zscore_fuse(sp_te, sp_cal[m_norm_0], ss_te, ss_cal[m_norm_0], 0.5)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / (n_test_trajs + max(1, len(set(tk_cal))))
        ev = _eval_pack(sd_te)
        c_rk4[f"rk4_{steps}"] = {
            **{k: v for k, v in ev.items() if k not in ("per_sid_hit1", "stratified")},
            "batched_ms_per_traj": float(elapsed_ms),
        }

    # Feature sets (28d / 36d / 71d) & Factorization (Joint 1-block vs Factorized 3-block)
    c_dims_and_fact: Dict[str, Any] = {}
    for fmode, joint_flag in [("28d", False), ("36d", False), ("36d", True), ("71d", False)]:
        X_tr_m, blks_m, _ = assemble_canonical_features(cache, tr_pfx, fmode)
        X_cal_m, _, _ = assemble_canonical_features(cache, "cal", fmode)
        X_te_m, _, _ = assemble_canonical_features(cache, te_pfx, fmode)
        use_blks = [list(range(X_tr_m.shape[1]))] if joint_flag else blks_m
        tag = f"{fmode}_{'joint1blk' if joint_flag else f'fact{len(use_blks)}blk'}"

        f_p, sp_te, sp_cal, fit_p, inf_p = _fit_and_eval_flow(
            X_tr_m, X_cal_m, X_te_m, co_tr, cc_tr, tk_tr, co_cal, cc_cal, tk_cal, co_te, cc_te, tk_te,
            use_blks, m_norm_0, use_copula=True, use_causal_seq=False, epochs=epochs, seed=sd0, device=device,
        )
        f_s, ss_te, ss_cal, fit_s, inf_s = _fit_and_eval_flow(
            X_tr_m, X_cal_m, X_te_m, co_tr, cc_tr, tk_tr, co_cal, cc_cal, tk_cal, co_te, cc_te, tk_te,
            use_blks, m_norm_0, use_copula=False, use_causal_seq=True, epochs=epochs, seed=sd0 + 101, device=device,
        )
        sd_te = zscore_fuse(sp_te, sp_cal[m_norm_0], ss_te, ss_cal[m_norm_0], 0.5)
        ev = _eval_pack(sd_te)
        c_dims_and_fact[tag] = {
            **{k: v for k, v in ev.items() if k not in ("per_sid_hit1", "stratified")},
            "params": int(f_p.count_parameters() + f_s.count_parameters()),
            "fit_sec": float(fit_p + fit_s),
            "batched_ms_per_traj": float((inf_p + inf_s) * 1000.0 / (n_test_trajs + max(1, len(set(tk_cal))))),
        }

    # Single-request online latency (1 trajectory at a time, up to 40 trajectories)
    by_tk: Dict[str, List[int]] = defaultdict(list)
    for idx, k in enumerate(tk_te):
        by_tk[k].append(idx)
    sample_trajs = list(by_tk.values())[:40]
    online_ms: List[float] = []
    for g in sample_trajs:
        xb, co_b, cc_b = X36_te[g], co_te[g], cc_te[g]
        tk_b = [tk_te[i] for i in g]
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = fm_pt1.score_components(xb, co_b, cc_b, tk_b, n_steps=8)
        _ = fm_sq1.score_components(xb, co_b, cc_b, tk_b, n_steps=8)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        online_ms.append((time.perf_counter() - t0) * 1000.0)

    c_online_latency = {
        "n_trajs_measured": len(online_ms),
        "p50_ms": float(np.percentile(online_ms, 50)) if online_ms else 0.0,
        "p95_ms": float(np.percentile(online_ms, 95)) if online_ms else 0.0,
        "mean_ms": float(np.mean(online_ms)) if online_ms else 0.0,
    }

    return {
        "manifest": build_audit_manifest(
            exp_name="module_BC_mechanisms_and_compute",
            cache_path=cache_path,
            seeds=seeds,
            extra={"epochs": epochs},
        ),
        "B1_B4_2x2_per_seed": {str(k): v for k, v in b14_seeds.items()},
        "B1_B4_interaction_I": {
            "by_copula": effects, "per_seed": interaction_vals,
            "mean": float(np.mean(interaction_vals)),
            "std": float(np.std(interaction_vals)),
        },
        "B5_B9_capacity_and_ensemble": b59_res,
        "B5_B9_venn_Point_vs_Seq": venn_pt_vs_sq,
        "B7_vs_B5_paired_bootstrap_hit1": boot_b7_vs_b5,
        "B10_history_intervention": b10_res,
        "C_scoring_same_ckpt": c_scoring,
        "C_rk4_steps": c_rk4,
        "C_dims_and_factorization": c_dims_and_fact,
        "C_online_single_request_latency_36d_dual": c_online_latency,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    cache = load_v3_cache(args.cache)
    runs = {str(sd):run_module_bc_suite(cache,seeds=[sd],epochs=args.epochs,device=args.device,cache_path=args.cache) for sd in seeds}
    res = runs[str(seeds[0])]
    print("Console preview for first training seed",seeds[0])

    print("\n=== Module B1-B4 Interaction I ===")
    print(f"I = {res['B1_B4_interaction_I']['mean']*100:+.2f}% ± {res['B1_B4_interaction_I']['std']*100:.2f}%")
    print("\n=== Module B5-B9 Venn (Point vs Seq) ===")
    print(json.dumps(res["B5_B9_venn_Point_vs_Seq"], indent=2))
    print("\n=== Module B10 History Intervention ===")
    for k, v in res["B10_history_intervention"].items():
        print(f"  {k:<25} Hit@1={v['hit1']*100:5.2f}%  W-H1={v['wrong_hit1']*100:5.2f}%  I-H1={v['insuff_hit1']*100:5.2f}%")
    print("\n=== Module C Online Single-Request Latency (36d Dual) ===")
    print(res["C_online_single_request_latency_36d_dual"])

    out_json = args.out_dir / "module_bc_summary.json"
    out_json.write_text(json.dumps({"per_seed":runs},indent=2),encoding="utf-8")
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()

