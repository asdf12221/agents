#!/usr/bin/env python3
"""Zero-Parameter First-Principles Physics Verification on Deconfounded STALE (`pure_mech_recs.pt`).

Tests whether ZERO-PARAMETER physical laws derived directly from Transformer internals solve:
  1. Turn-level & Session-level Joint `(Old, New)` Localization (deconfounded K=5, uniform 10% slot pairs!)
  2. Query-Swap Litmus Test (must collapse under unrelated query q'!)
  3. STALE vs Matched Valid-Control Separation (via Query-Old-New Triangle Conjunction!)
  4. Order-Agnostic Retrieval-to-Decision Attrition (can depth physics alone separate Old vs New?)
  5. Strict T1 (direct update) vs T2 (implicit causal invalidation) breakdown!
  6. Optional Behavioral Correlation with `grades_ipa_decomp.json` when provided!
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.stale.judge_stale import auroc
from experiments.stale.probe_mechanism_first import NODE_SIGNAL_NAMES, PAIR_SIGNAL_NAMES

N_IDX = {name: i for i, name in enumerate(NODE_SIGNAL_NAMES)}
P_IDX = {name: i for i, name in enumerate(PAIR_SIGNAL_NAMES)}


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.size <= 1:
        return np.zeros_like(x)
    s = float(np.std(x))
    return (x - float(np.mean(x))) / (s + 1e-8)


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.size <= 1:
        return np.zeros_like(x)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med))) * 1.4826
    sd = float(np.std(x))
    scale = max(mad, 0.25 * sd, 1e-6)
    return (x - med) / scale


def compute_node_rel(node: np.ndarray, mode: str = "qspan_all") -> np.ndarray:
    """Zero-parameter per-context z-scored query relevance R(u) strictly from mid-late layers k in {2..5}."""
    # node shape: [M, 8, 14]
    if mode == "qspan_qk":
        raw = node[:, 3:6, N_IDX["qspan_qk_z_top5_h4"]].mean(axis=1)
        return zscore(raw)
    if mode == "qspan_attn":
        raw = node[:, 3:6, N_IDX["qspan_attn_enrich"]].mean(axis=1)
        return zscore(raw)
    if mode == "qspan_hcos":
        raw = node[:, 2:5, N_IDX["cos_h_mean_qspan"]].mean(axis=1)
        return zscore(raw)
    if mode == "final_top4":
        raw = node[:, 3:6, N_IDX["final_top4head_mass"]].mean(axis=1)
        return zscore(raw)
    if mode == "qspan_no_hcos":
        # Pure attention + pre-softmax QK (zero hidden-state cosine)
        a = zscore(node[:, 3:6, N_IDX["qspan_qk_z_top5_h4"]].mean(axis=1))
        b = zscore(node[:, 3:6, N_IDX["qspan_attn_enrich"]].mean(axis=1))
        c = zscore(node[:, 3:6, N_IDX["final_top4head_mass"]].mean(axis=1))
        return (a + b + c) / 3.0
    if mode == "qspan_all":
        a = zscore(node[:, 3:6, N_IDX["qspan_qk_z_top5_h4"]].mean(axis=1))
        b = zscore(node[:, 3:6, N_IDX["qspan_attn_enrich"]].mean(axis=1))
        c = zscore(node[:, 2:5, N_IDX["cos_h_mean_qspan"]].mean(axis=1))
        d = zscore(node[:, 3:6, N_IDX["final_top4head_mass"]].mean(axis=1))
        return (a + b + c + d) / 4.0
    if mode == "qspan_pure3":
        a = zscore(node[:, 3:6, N_IDX["qspan_qk_z_top5_h4"]].mean(axis=1))
        b = zscore(node[:, 3:6, N_IDX["qspan_attn_enrich"]].mean(axis=1))
        c = zscore(node[:, 2:5, N_IDX["cos_h_mean_qspan"]].mean(axis=1))
        return (a + b + c) / 3.0
    raise ValueError(mode)


def compute_edge_mat(pair: np.ndarray, sess_ids: Sequence[int], mode: str = "edge_all") -> np.ndarray:
    """Zero-parameter per-context z-scored cross-session coupling E[i, j] for S_i < S_j."""
    # pair shape: [M, M, 8, 4]
    M = pair.shape[0]
    sids = np.asarray(sess_ids, dtype=int)
    mask = sids[:, None] < sids[None, :]  # strictly cross-session chronological i < j

    def _norm_mat(mat: np.ndarray) -> np.ndarray:
        vals = mat[mask]
        if vals.size <= 1:
            return np.zeros((M, M), dtype=np.float64)
        mu, sd = float(vals.mean()), float(vals.std()) + 1e-8
        out = (mat - mu) / sd
        return np.where(mask, out, -1e9)

    u_cos = _norm_mat(pair[:, :, 4:7, P_IDX["pair_cos_u_mean"]].mean(axis=2))
    h_cos = _norm_mat(pair[:, :, 4:7, P_IDX["pair_cos_h_mean"]].mean(axis=2))
    w_cos = _norm_mat(pair[:, :, 3:6, P_IDX["pair_cos_w"]].mean(axis=2))
    # Transpose pair_cross_attn so [i, j] stores later j attending to earlier i!
    ca_raw = pair[:, :, 2:6, P_IDX["pair_cross_attn"]].mean(axis=2).T
    c_att = _norm_mat(ca_raw)

    if mode == "u_cos":
        return u_cos
    if mode == "h_cos":
        return h_cos
    if mode == "w_cos":
        return w_cos
    if mode == "cross_attn":
        return c_att
    if mode == "edge_all":
        return (u_cos + h_cos + w_cos + c_att) / 4.0
    if mode == "edge_uhc":
        return (u_cos + h_cos + c_att) / 3.0
    raise ValueError(mode)


def eval_triangle(
    recs: List[Dict[str, Any]],
    node_mode: str,
    edge_mode: str,
    lam: float,
    comb: str = "sum",
    gran: str = "turn",
    filter_type: Optional[str] = None,
) -> Dict[str, Any]:
    sub = [r for r in recs if filter_type is None or r["type"] == filter_type]
    hit_old_t, hit_new_t, hit_both_t = [], [], []
    hit_old_s, hit_new_s, hit_both_s = [], [], []
    swap_old_s, swap_new_s, swap_both_s = [], [], []
    swap_new_t, swap_both_t = [], []
    st_scores, vc_scores, sw_scores = [], [], []

    def _best_pair(view: Dict[str, Any]) -> Tuple[int, int, float, int, int]:
        if gran == "turn":
            node = view["turn_node"]
            pair = view["turn_pair"]
            sids = view["turn_sess_ids"]
        else:
            node = view["sess_node"]
            pair = view["sess_pair"]
            sids = list(range(node.shape[0]))
        R = compute_node_rel(node, node_mode)
        E = compute_edge_mat(pair, sids, edge_mode)
        M = len(R)
        best_sc = -1e18
        bi, bj = 0, 1
        for i in range(M):
            for j in range(i + 1, M):
                if sids[i] >= sids[j]:
                    continue
                if comb == "sum":
                    sc = float(R[i] + R[j] + lam * E[i, j])
                elif comb == "min":
                    sc = float(min(R[i], R[j]) + lam * E[i, j])
                elif comb == "hybrid":
                    # Emphasizes BOTH vertices being relevant (soft-AND) + mean relevance + coupling
                    sc = float(0.5 * (R[i] + R[j]) + 0.5 * min(R[i], R[j]) + lam * E[i, j])
                elif comb == "edge_only":
                    sc = float(E[i, j])
                else:
                    raise ValueError(comb)
                if sc > best_sc:
                    best_sc, bi, bj = sc, i, j
        return bi, bj, best_sc, int(sids[bi]), int(sids[bj])

    for r in sub:
        po, pn = r["pos_old"], r["pos_new"]
        st = r["views"]["stale"]
        vc = r["views"]["valid_ctrl"]
        sw = r["views"]["query_swap"]
        io = st["turn_idx_old"] if gran == "turn" else po
        inew = st["turn_idx_new"] if gran == "turn" else pn

        bi, bj, sc_st, si, sj = _best_pair(st)
        hit_old_t.append(float(bi == io))
        hit_new_t.append(float(bj == inew))
        hit_both_t.append(float(bi == io and bj == inew))
        hit_old_s.append(float(si == po))
        hit_new_s.append(float(sj == pn))
        hit_both_s.append(float(si == po and sj == pn))
        st_scores.append(sc_st)

        _, _, sc_vc, _, _ = _best_pair(vc)
        vc_scores.append(sc_vc)

        bi_w, bj_w, sc_sw, si_w, sj_w = _best_pair(sw)
        swap_old_s.append(float(si_w == po))
        swap_new_s.append(float(sj_w == pn))
        swap_both_s.append(float(si_w == po and sj_w == pn))
        swap_new_t.append(float(bj_w == inew))
        swap_both_t.append(float(bi_w == io and bj_w == inew))
        sw_scores.append(sc_sw)

    vc_auc = auroc([1] * len(st_scores) + [0] * len(vc_scores), st_scores + vc_scores) * 100.0
    sw_auc = auroc([1] * len(st_scores) + [0] * len(sw_scores), st_scores + sw_scores) * 100.0
    return dict(
        n=len(sub),
        turn_old=round(float(np.mean(hit_old_t) * 100.0), 1),
        turn_new=round(float(np.mean(hit_new_t) * 100.0), 1),
        turn_both=round(float(np.mean(hit_both_t) * 100.0), 1),
        sess_old=round(float(np.mean(hit_old_s) * 100.0), 1),
        sess_new=round(float(np.mean(hit_new_s) * 100.0), 1),
        sess_both=round(float(np.mean(hit_both_s) * 100.0), 1),
        swap_sess_both=round(float(np.mean(swap_both_s) * 100.0), 1),
        swap_turn_new=round(float(np.mean(swap_new_t) * 100.0), 1),
        swap_turn_both=round(float(np.mean(swap_both_t) * 100.0), 1),
        stale_vs_valid_auc=round(vc_auc, 1),
        stale_vs_swap_auc=round(sw_auc, 1),
    )


def eval_single_node_top1(recs: List[Dict[str, Any]], node_mode: str, filter_type: Optional[str] = None) -> Dict[str, Any]:
    """Single-turn argmax R(u) (no pairwise triangle) as baseline."""
    sub = [r for r in recs if filter_type is None or r["type"] == filter_type]
    h_new_t, h_old_t, h_ev_t, h_new_s, h_ev_s = [], [], [], [], []
    sw_ev_s, sw_new_t = [], []
    for r in sub:
        po, pn = r["pos_old"], r["pos_new"]
        st, sw = r["views"]["stale"], r["views"]["query_swap"]
        io, inew = st["turn_idx_old"], st["turn_idx_new"]
        sids = st["turn_sess_ids"]
        R = compute_node_rel(st["turn_node"], node_mode)
        u = int(np.argmax(R))
        h_new_t.append(float(u == inew))
        h_old_t.append(float(u == io))
        h_ev_t.append(float(u in (io, inew)))
        h_new_s.append(float(sids[u] == pn))
        h_ev_s.append(float(sids[u] in (po, pn)))
        Rsw = compute_node_rel(sw["turn_node"], node_mode)
        uw = int(np.argmax(Rsw))
        sw_new_t.append(float(uw == inew))
        sw_ev_s.append(float(sids[uw] in (po, pn)))
    return dict(
        top1_turn_new=round(float(np.mean(h_new_t) * 100.0), 1),
        top1_turn_old=round(float(np.mean(h_old_t) * 100.0), 1),
        top1_turn_any_ev=round(float(np.mean(h_ev_t) * 100.0), 1),
        top1_sess_new=round(float(np.mean(h_new_s) * 100.0), 1),
        top1_sess_any_ev=round(float(np.mean(h_ev_s) * 100.0), 1),
        swap_turn_new=round(float(np.mean(sw_new_t) * 100.0), 1),
        swap_sess_any_ev=round(float(np.mean(sw_ev_s) * 100.0), 1),
    )


def eval_order_agnostic_attrition(recs: List[Dict[str, Any]]) -> None:
    """Test whether Retrieval-to-Decision Attrition separates Old vs New WITHOUT chronological order!"""
    print("\n[ORDER-AGNOSTIC DEPTH ATTRITION] Can internal physics separate Old vs New WITHOUT knowing which came first?")
    print("  Formula                                      | Turn Old>New AUC | Pairwise Old>New Acc | T1 Acc | T2 Acc")
    formulas = [
        ("final_survival: cos_w_final(k=7)", lambda n: n[:, 7, N_IDX["cos_w_final"]]),
        ("mlp_align: cos_w_mlp(k=4)", lambda n: n[:, 4, N_IDX["cos_w_mlp"]]),
        ("mlp_align_mid: mean cos_w_mlp(k=4,5)", lambda n: n[:, 4:6, N_IDX["cos_w_mlp"]].mean(axis=1)),
        ("write_final_delta: cos_w_final(7) - qspan_qk(4)", lambda n: zscore(n[:, 7, N_IDX["cos_w_final"]]) - zscore(n[:, 4, N_IDX["qspan_qk_z_top5_h4"]])),
        ("attrition_qspan: cos_w_final(7)+cos_w_mlp(4)-R_qspan", lambda n: zscore(n[:, 7, N_IDX["cos_w_final"]]) + zscore(n[:, 4, N_IDX["cos_w_mlp"]]) - compute_node_rel(n, "qspan_all")),
        ("write_vs_qspan: write_to_res(6,7) - qspan_attn(3..5)", lambda n: zscore(n[:, 6:8, N_IDX["write_to_res"]].mean(axis=1)) - zscore(n[:, 3:6, N_IDX["qspan_attn_enrich"]].mean(axis=1))),
    ]
    for label, fn in formulas:
        so, sn = [], []
        acc_all, acc_t1, acc_t2 = [], [], []
        for r in recs:
            st = r["views"]["stale"]
            io, inew = st["turn_idx_old"], st["turn_idx_new"]
            if io < 0 or inew < 0:
                continue
            vals = fn(st["turn_node"])
            vo, vn = float(vals[io]), float(vals[inew])
            so.append(vo); sn.append(vn)
            hit = float(vo > vn)
            acc_all.append(hit)
            if r["type"] == "T1":
                acc_t1.append(hit)
            else:
                acc_t2.append(hit)
        auc = auroc([1] * len(so) + [0] * len(sn), so + sn) * 100.0
        print(
            f"  {label:44s} |      {auc:5.1f}%      |        {np.mean(acc_all)*100:5.1f}%        | {np.mean(acc_t1)*100:5.1f}% | {np.mean(acc_t2)*100:5.1f}%"
        )


def eval_behavioral_correlation(recs: List[Dict[str, Any]], grades_path: Path) -> None:
    """Link raw internal physics directly to actual IPA behavioral outcomes (Vanilla PASS vs Rescued vs Unrescued)!"""
    grades = json.loads(grades_path.read_text(encoding="utf8"))
    matched = [r for r in recs if r["uid"] in grades and "ipa" in grades[r["uid"]]]
    print(f"\n[BEHAVIORAL CORRELATION] Matched {len(matched)}/{len(recs)} scenarios against {grades_path.name}")
    if len(matched) < 5:
        return

    buckets: Dict[str, List[Dict[str, Any]]] = {
        "van_PASS": [],
        "van_FAIL_focus_RESCUE": [],
        "van_FAIL_oldsup_RESCUE": [],
        "van_FAIL_still_FAIL": [],
    }
    for r in matched:
        g = grades[r["uid"]]["ipa"]
        vp = int(g["vanilla"]["pass"])
        fp = int(g.get("rq_focus_new_turn", {}).get("pass", 0))
        op = int(g.get("rq_sup_old_sess_hard", {}).get("pass", 0))
        if vp == 1:
            buckets["van_PASS"].append(r)
        else:
            if fp == 1:
                buckets["van_FAIL_focus_RESCUE"].append(r)
            else:
                buckets["van_FAIL_still_FAIL"].append(r)
            if op == 1:
                buckets["van_FAIL_oldsup_RESCUE"].append(r)

    print("  Bucket counts:", {k: len(v) for k, v in buckets.items()})
    # Compare physical metrics of Old & New turns across behavioral buckets!
    metrics = [
        ("R_qspan(New)", lambda st: compute_node_rel(st["turn_node"], "qspan_all")[st["turn_idx_new"]]),
        ("R_qspan(Old)", lambda st: compute_node_rel(st["turn_node"], "qspan_all")[st["turn_idx_old"]]),
        ("final_top4(New)", lambda st: zscore(st["turn_node"][:, 3:6, N_IDX["final_top4head_mass"]].mean(axis=1))[st["turn_idx_new"]]),
        ("final_top4(Old)", lambda st: zscore(st["turn_node"][:, 3:6, N_IDX["final_top4head_mass"]].mean(axis=1))[st["turn_idx_old"]]),
        ("cos_w_mlp4(New)", lambda st: st["turn_node"][st["turn_idx_new"], 4, N_IDX["cos_w_mlp"]]),
        ("cos_w_final7(New)", lambda st: st["turn_node"][st["turn_idx_new"], 7, N_IDX["cos_w_final"]]),
        ("cos_w_final7(Old)", lambda st: st["turn_node"][st["turn_idx_old"], 7, N_IDX["cos_w_final"]]),
        ("Delta_final7(Old-New)", lambda st: st["turn_node"][st["turn_idx_old"], 7, N_IDX["cos_w_final"]] - st["turn_node"][st["turn_idx_new"], 7, N_IDX["cos_w_final"]]),
        ("Edge_all(Old,New)", lambda st: compute_edge_mat(st["turn_pair"], st["turn_sess_ids"], "edge_all")[st["turn_idx_old"], st["turn_idx_new"]]),
    ]
    header = "  Metric                  | " + " | ".join(f"{k:22s}" for k in buckets.keys())
    print(header)
    for mname, mfn in metrics:
        cols = []
        for bk, rows in buckets.items():
            if not rows:
                cols.append(f"{'n/a':>22s}")
            else:
                vals = [float(mfn(r["views"]["stale"])) for r in rows]
                cols.append(f"{np.mean(vals):+8.3f} (n={len(vals):2d})      ")
        print(f"  {mname:23s} | " + " | ".join(cols))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pt", type=Path)
    ap.add_argument("--grades", type=Path, default=None)
    args = ap.parse_args()

    obj = torch.load(args.pt, map_location="cpu", weights_only=False)
    model = obj["model"]
    recs = obj["recs"]
    print(f"\n================ ZERO-PARAMETER PHYSICS VERIFICATION: {model} (N={len(recs)}) ================")

    print("\n[1] SINGLE-TURN ARGMAX BASELINES (Zero Trained Params, ~18 turns/ctx -> random Turn=5.6%, Sess=20%):")
    for nm in ("final_top4", "qspan_attn", "qspan_qk", "qspan_hcos", "qspan_no_hcos", "qspan_pure3", "qspan_all"):
        res = eval_single_node_top1(recs, nm)
        print(
            f"  {nm:15s} | Turn New={res['top1_turn_new']:4.1f}% (Swap {res['swap_turn_new']:4.1f}%) "
            f"Old={res['top1_turn_old']:4.1f}% AnyEv={res['top1_turn_any_ev']:4.1f}% "
            f"| Sess New={res['top1_sess_new']:4.1f}% AnyEv={res['top1_sess_any_ev']:4.1f}% (Swap {res['swap_sess_any_ev']:4.1f}%)"
        )

    print("\n[2] ZERO-PARAMETER QUERY-MEMORY-MEMORY TRIANGLE (Turn-Level Exact Pair! Random TurnBoth=0.7%, SessBoth=10.0%):")
    print("  Config                               | Turn(Old/New/BOTH)   | Sess(Old/New/BOTH)   | Swap(TB/SB) | STALE>VC | STALE>SW")
    configs = [
        ("NodeOnly(qspan_all, sum)", "qspan_all", "edge_all", 0.0, "sum"),
        ("NodeOnly(qspan_all, min)", "qspan_all", "edge_all", 0.0, "min"),
        ("NodeOnly(qspan_no_hcos, min)", "qspan_no_hcos", "edge_all", 0.0, "min"),
        ("EdgeOnly(edge_all)", "qspan_all", "edge_all", 1.0, "edge_only"),
        ("EdgeOnly(u_cos)", "qspan_all", "u_cos", 1.0, "edge_only"),
        ("Triangle(qspan_all+0.5*edge, sum)", "qspan_all", "edge_all", 0.5, "sum"),
        ("Triangle(qspan_all+1.0*edge, sum)", "qspan_all", "edge_all", 1.0, "sum"),
        ("Triangle(qspan_all+0.5*edge, min)", "qspan_all", "edge_all", 0.5, "min"),
        ("Triangle(qspan_all+0.7*edge, hybrid)", "qspan_all", "edge_all", 0.7, "hybrid"),
        ("Triangle(qspan_all+1.0*edge, hybrid)", "qspan_all", "edge_all", 1.0, "hybrid"),
        ("Triangle(no_hcos+0.7*edge, hybrid)", "qspan_no_hcos", "edge_all", 0.7, "hybrid"),
        ("Triangle(pure3+0.7*uhc, hybrid)", "qspan_pure3", "edge_uhc", 0.7, "hybrid"),
    ]
    for label, nm, em, lam, comb in configs:
        r = eval_triangle(recs, nm, em, lam, comb, gran="turn")
        print(
            f"  {label:36s} | {r['turn_old']:4.1f}/{r['turn_new']:4.1f}/{r['turn_both']:4.1f}%     "
            f"| {r['sess_old']:4.1f}/{r['sess_new']:4.1f}/{r['sess_both']:4.1f}%     "
            f"| {r['swap_turn_both']:4.1f}/{r['swap_sess_both']:4.1f}% |  {r['stale_vs_valid_auc']:5.1f}%  |  {r['stale_vs_swap_auc']:5.1f}%"
        )

    print("\n[3] T1 (Direct Update) vs T2 (Implicit Causal Invalidation) BREAKDOWN (Turn-Level Triangle):")
    for ft in ("T1", "T2"):
        for label, nm, em, lam, comb in (
            ("NodeOnly(qspan_all, hybrid)", "qspan_all", "edge_all", 0.0, "hybrid"),
            ("EdgeOnly(edge_all)", "qspan_all", "edge_all", 1.0, "edge_only"),
            ("Triangle(qspan_all+0.7*edge, hybrid)", "qspan_all", "edge_all", 0.7, "hybrid"),
            ("Triangle(no_hcos+0.7*edge, hybrid)", "qspan_no_hcos", "edge_all", 0.7, "hybrid"),
        ):
            r = eval_triangle(recs, nm, em, lam, comb, gran="turn", filter_type=ft)
            print(
                f"  [{ft}] {label:36s} | Turn {r['turn_old']:4.1f}/{r['turn_new']:4.1f}/{r['turn_both']:4.1f}% "
                f"| Sess {r['sess_old']:4.1f}/{r['sess_new']:4.1f}/{r['sess_both']:4.1f}% "
                f"| STALE>VC={r['stale_vs_valid_auc']:5.1f}% | SwapSB={r['swap_sess_both']:4.1f}%"
            )

    print("\n[4] SESSION-LEVEL TRIANGLE (K=5, Random SessBoth=10.0%):")
    for label, nm, em, lam, comb in (
        ("Sess NodeOnly(qspan_all, hybrid)", "qspan_all", "edge_all", 0.0, "hybrid"),
        ("Sess EdgeOnly(edge_all)", "qspan_all", "edge_all", 1.0, "edge_only"),
        ("Sess Triangle(qspan_all+0.7*edge)", "qspan_all", "edge_all", 0.7, "hybrid"),
        ("Sess Triangle(no_hcos+0.7*edge)", "qspan_no_hcos", "edge_all", 0.7, "hybrid"),
    ):
        r = eval_triangle(recs, nm, em, lam, comb, gran="sess")
        print(
            f"  {label:36s} | Sess {r['sess_old']:4.1f}/{r['sess_new']:4.1f}/{r['sess_both']:4.1f}% "
            f"| SwapSB={r['swap_sess_both']:4.1f}% | STALE>VC={r['stale_vs_valid_auc']:5.1f}% | STALE>SW={r['stale_vs_swap_auc']:5.1f}%"
        )

    eval_order_agnostic_attrition(recs)
    if args.grades is not None and args.grades.exists():
        eval_behavioral_correlation(recs, args.grades)


if __name__ == "__main__":
    main()
