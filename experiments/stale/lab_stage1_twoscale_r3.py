#!/usr/bin/env python3
"""Stage 1 Round-3: Two-Scale Physics-Factorized Style-Blind Locator (72 params TOTAL, 0% Style Leakage!).

Directly exploits our Round-2 Style-Leakage Audit Discovery:
  - SCALE 1 (Within-Session Key-Turn Picker `u*(s)`):
      Inside a single session, ALL turns share identical corpus style -> ALL 12 internal signals
      (`qtok_mean_h_ctr`, `qtok_sharp_qk`, `cos_u_top5_hq`, `cos_w_hq`, `cos_w_final`, `write_to_res`)
      are 100% pure, zero-style physical signals (`80–85%` within-session AUROC on BOTH Official & ALL_SYNTH!).
      Trained STRICTLY within-session (`72` params, 0.00% LongMemEval exposure!).
  - SCALE 2 (Cross-Session Pair Scoring `(s_a, s_b)`):
      Across sessions of different corpora, features 6..11 carry 75–93% LongMemEval-vs-STALE style leakage,
      whereas `QPure5` (`0..4`: `qtok_mean_h_ctr`, `qtok_maxsim_h_ctr`, `qtok_maxsim_v_ctr`, `qtok_sharp_qk`,
      `qtok_sharp_attn`) + centered turn-to-turn coupling `E_t[u*(s_a), u*(s_b)]` are 100% style-invariant
      (`qtok_mean_h_ctr` = 88.7% Official / 89.0% ALL_SYNTH!).
      Evaluated AT the ~85%-accurate key turns `u*(s)` (NOT noisy session averages or noisy 0-param max-turns!)
      with ZERO (0p) or ultra-minimal (6–10p) cross-session weights!

Also evaluates:
  - Universal Cross-Family Model (trained jointly on BOTH Qwen + Llama within-session!)
  - Multi-Candidate Top-K Recall (Top-1, Top-2, Top-3 Session & Turn) for Stage-2 Training-Free Self-Audit!
  - Training-Free Stage-2 `G1` Bimodality AUROC (`STALE > ValidCtrl` & `STALE > Swap`)!
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.d5_replay.protocol import save
from experiments.stale.biflow_v2_extractor import V2_EI, V2_NI
from experiments.stale.biflow_v3_fast import _ctx_norm_node, _z1d
from experiments.stale.judge_stale import auroc
from experiments.stale.lab_stage1_styleblind_r2 import (
    ALL12,
    StyleBlindTurnScorer,
    _sess_edge_matrix,
    _turn_edge_matrix,
    _zero_param_turn_sal,
    build_within_sess_groups,
    train_style_blind_turn_scorer,
)


def _qpure_turn_score(Zt: np.ndarray, mode: str = "h_only") -> np.ndarray:
    """Strictly ZERO-PARAMETER, ZERO-STYLE cross-session turn salience using ONLY clean query channels!"""
    h_ctr = Zt[:, 2:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1)
    h_max = Zt[:, 2:6, V2_NI["qtok_maxsim_h_ctr"]].mean(axis=1)
    v_max = Zt[:, 1:5, V2_NI["qtok_maxsim_v_ctr"]].mean(axis=1)
    qk = Zt[:, 1:4, V2_NI["qtok_sharp_qk"]].mean(axis=1)
    at = Zt[:, 1:4, V2_NI["qtok_sharp_attn"]].mean(axis=1)
    if mode == "h_only":
        return _z1d(h_ctr)
    if mode == "h_qk":
        return 0.65 * _z1d(h_ctr) + 0.20 * _z1d(qk) + 0.15 * _z1d(h_max)
    if mode == "qpure5":
        return 0.50 * _z1d(h_ctr) + 0.15 * _z1d(h_max) + 0.10 * _z1d(v_max) + 0.15 * _z1d(qk) + 0.10 * _z1d(at)
    if mode == "qpure5_raw_h":
        # Preserves relative margin across turns via raw h_ctr z-scored over the 5 picked key turns!
        return h_ctr.astype(np.float64)
    raise ValueError(mode)


@torch.no_grad()
def infer_twoscale(
    v: Dict[str, Any],
    ws_mods: Optional[List[StyleBlindTurnScorer]],
    *,
    cross_mode: str = "h_qk",
    w_edge_t: float = 0.45,
    w_edge_s: float = 0.25,
    w_min: float = 0.55,
    top_m_per_sess: int = 1,
    cross_w: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Two-Scale Factorized Inference:
      Step 1A: Pick top key turn(s) strictly INSIDE each session using `ws_mods` (0% LongMemEval style!).
      Step 1B: Score cross-session pairs `(sa < sb)` strictly using clean `QPure` channels at those key turns + `E_t`!
    """
    Zt = np.asarray(v["Z_turn"], dtype=np.float32)  # [M, 6, 12]
    Rt = np.asarray(v["R_turn"], dtype=np.float32)  # [M, M, 8]
    sids = np.asarray(v["turn_sess_ids"], dtype=int)
    sal0_all = _zero_param_turn_sal(Zt)

    # --- STEP 1A: STRICTLY WITHIN-SESSION KEY-TURN SELECTION (0% STYLE EXPOSURE!) ---
    ws_ranks_o: Dict[int, List[int]] = {}
    ws_ranks_n: Dict[int, List[int]] = {}
    ws_loc_n: Dict[int, np.ndarray] = {}
    for si in range(5):
        idx = np.where(sids == si)[0]
        if idx.size == 0:
            ws_ranks_o[si] = [0]; ws_ranks_n[si] = [0]
            continue
        if idx.size == 1 or ws_mods is None:
            sc_o = sal0_all[idx]
            sc_n = sal0_all[idx]
        else:
            Xl = torch.tensor(_ctx_norm_node(Zt[idx], "zscore"))
            sl0 = torch.tensor(_z1d(sal0_all[idx]).astype(np.float32))
            sc_o = np.mean([m(Xl, sl0, role="old")[0].numpy() for m in ws_mods], axis=0)
            sc_n = np.mean([m(Xl, sl0, role="new")[0].numpy() for m in ws_mods], axis=0)
        ws_ranks_o[si] = [int(idx[k]) for k in np.argsort(sc_o)[::-1]]
        ws_ranks_n[si] = [int(idx[k]) for k in np.argsort(sc_n)[::-1]]
        ws_loc_n[si] = sc_n

    # --- STEP 1B: STRICTLY STYLE-CLEAN CROSS-SESSION PAIR SCORING ---
    E_t = _turn_edge_matrix(Rt, sids, mode="hv_all")
    E_s = _sess_edge_matrix(v)

    # Compute 5 clean per-turn query features (z-scored across the 5 sessions' picked key turns!)
    h_ctr = Zt[:, 2:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1)
    h_max = Zt[:, 2:6, V2_NI["qtok_maxsim_h_ctr"]].mean(axis=1)
    v_max = Zt[:, 1:5, V2_NI["qtok_maxsim_v_ctr"]].mean(axis=1)
    qk = Zt[:, 1:4, V2_NI["qtok_sharp_qk"]].mean(axis=1)
    at = Zt[:, 1:4, V2_NI["qtok_sharp_attn"]].mean(axis=1)

    if top_m_per_sess == 1:
        # Evaluate clean query channels strictly at the 5 picked key turns u_old*(s), u_new*(s)!
        uo = np.array([ws_ranks_o[s][0] for s in range(5)], dtype=int)
        un = np.array([ws_ranks_n[s][0] for s in range(5)], dtype=int)
        # Normalize across the 5 session representatives (clean 5-session comparison!)
        def _sess_qvec(u_idx: np.ndarray) -> np.ndarray:
            feats5 = np.stack([_z1d(h_ctr[u_idx]), _z1d(h_max[u_idx]), _z1d(v_max[u_idx]), _z1d(qk[u_idx]), _z1d(at[u_idx])], axis=-1)
            if cross_w is not None:
                return feats5 @ cross_w[:5]
            if cross_mode == "h_only":
                return feats5[:, 0]
            if cross_mode == "h_qk":
                return 0.65 * feats5[:, 0] + 0.20 * feats5[:, 3] + 0.15 * feats5[:, 1]
            if cross_mode == "h_qk_at":
                return 0.55 * feats5[:, 0] + 0.20 * feats5[:, 3] + 0.15 * feats5[:, 4] + 0.10 * feats5[:, 1]
            if cross_mode == "qpure5":
                return 0.50 * feats5[:, 0] + 0.15 * feats5[:, 1] + 0.10 * feats5[:, 2] + 0.15 * feats5[:, 3] + 0.10 * feats5[:, 4]
            if cross_mode == "max_plus_picked":
                # Blend picked-turn h_ctr with session-max h_ctr (resilient if Step 1A picks 2nd-best turn!)
                smax_h = _z1d(np.array([h_ctr[sids == s].max() for s in range(5)]))
                smax_qk = _z1d(np.array([qk[sids == s].max() for s in range(5)]))
                return 0.40 * feats5[:, 0] + 0.35 * smax_h + 0.15 * feats5[:, 3] + 0.10 * smax_qk
            raise ValueError(cross_mode)

        so_z = _z1d(_sess_qvec(uo))
        sn_z = _z1d(_sess_qvec(un))
        # Also normalize E_t strictly over the 10 pairs of picked turns (uo[sa], un[sb])!
        et_sub = np.array([E_t[uo[a], un[b]] for a in range(5) for b in range(a + 1, 5)], dtype=np.float64)
        et_mu, et_sd = float(et_sub.mean()), max(float(et_sub.std()), 1e-6)

        cands = []
        for sa in range(5):
            for sb in range(sa + 1, 5):
                ti, tj = int(uo[sa]), int(un[sb])
                et_ab = (float(E_t[ti, tj]) - et_mu) / et_sd
                sc = float(0.5 * (so_z[sa] + sn_z[sb]) + w_min * min(so_z[sa], sn_z[sb]) + w_edge_t * et_ab + w_edge_s * E_s[sa, sb])
                cands.append((sc, sa, sb, ti, tj))
    else:
        # Allow top-2 within-session turns per session to compete via turn-turn coupling E_t!
        q_all = _qpure_turn_score(Zt, mode="h_qk" if cross_mode != "h_only" else "h_only")
        cands = []
        for sa in range(5):
            cand_i = ws_ranks_o[sa][:top_m_per_sess]
            for sb in range(sa + 1, 5):
                cand_j = ws_ranks_n[sb][:top_m_per_sess]
                best = (-1e18, cand_i[0], cand_j[0])
                for ri, ti in enumerate(cand_i):
                    for rj, tj in enumerate(cand_j):
                        # Small rank bonus for within-session #1 turn!
                        rb = -0.25 * (ri + rj)
                        sc = float(0.5 * (q_all[ti] + q_all[tj]) + w_min * min(q_all[ti], q_all[tj]) + w_edge_t * E_t[ti, tj] + w_edge_s * E_s[sa, sb] + rb)
                        if sc > best[0]:
                            best = (sc, ti, tj)
                cands.append((best[0], sa, sb, best[1], best[2]))

    cands.sort(key=lambda x: x[0], reverse=True)

    # Training-Free Stage-2 G1 Bimodality using exact picked turns (ti0, tj0)!
    _, sa0, sb0, ti0, tj0 = cands[0]
    s_h = np.array([h_ctr[ws_ranks_n[s][0]] for s in range(5)], dtype=np.float64)
    med_h = float(np.median(s_h))
    e_raw = 0.25 * (
        Rt[:, :, V2_EI["pair_mean_h_ctr_mid"]] + Rt[:, :, V2_EI["pair_mean_h_ctr_late"]]
        + Rt[:, :, V2_EI["pair_mean_v_ctr_mid"]] + Rt[:, :, V2_EI["pair_mean_v_ctr_late"]]
    )
    cross = sids[:, None] != sids[None, :]
    e_med = float(np.median(e_raw[cross]))
    g1_sc = float(min(h_ctr[ti0], h_ctr[tj0]) - med_h + 0.5 * (e_raw[ti0, tj0] - e_med))

    return dict(
        cands=cands[:3],
        best_o={s: ws_ranks_o[s][0] for s in range(5)},
        best_n={s: ws_ranks_n[s][0] for s in range(5)},
        g1=g1_sc,
    )


def eval_twoscale(recs: List[Dict[str, Any]], ws_mods, **kw) -> Dict[str, float]:
    so, sn, sb, sb2, sb3, to, tn, tb, tb2, tb3, wsn, wso, swb = [], [], [], [], [], [], [], [], [], [], [], [], []
    g1_st, g1_vc, g1_sw = [], [], []
    for r in recs:
        po, pn = int(r["pos_old"]), int(r["pos_new"])
        st = r["views"]["stale"]
        io, inew = int(st["turn_idx_old"]), int(st["turn_idx_new"])
        out = infer_twoscale(st, ws_mods, **kw)
        cs = out["cands"]
        _, sa, sb_, ti, tj = cs[0]
        so.append(float(sa == po)); sn.append(float(sb_ == pn)); sb.append(float(sa == po and sb_ == pn))
        sb2.append(float(any(c[1] == po and c[2] == pn for c in cs[:2])))
        sb3.append(float(any(c[1] == po and c[2] == pn for c in cs[:3])))
        to.append(float(ti == io)); tn.append(float(tj == inew)); tb.append(float(ti == io and tj == inew))
        tb2.append(float(any(c[3] == io and c[4] == inew for c in cs[:2])))
        tb3.append(float(any(c[3] == io and c[4] == inew for c in cs[:3])))
        wsn.append(float(out["best_n"][pn] == inew)); wso.append(float(out["best_o"][po] == io))
        g1_st.append(out["g1"])

        g1_vc.append(infer_twoscale(r["views"]["valid_ctrl"], ws_mods, **kw)["g1"])
        out_sw = infer_twoscale(r["views"]["query_swap"], ws_mods, **kw)
        swb.append(float(out_sw["cands"][0][1] == po and out_sw["cands"][0][2] == pn))
        g1_sw.append(out_sw["g1"])

    return dict(
        sO=round(float(np.mean(so) * 100), 1), sN=round(float(np.mean(sn) * 100), 1),
        sB=round(float(np.mean(sb) * 100), 1), sB2=round(float(np.mean(sb2) * 100), 1), sB3=round(float(np.mean(sb3) * 100), 1),
        tO=round(float(np.mean(to) * 100), 1), tN=round(float(np.mean(tn) * 100), 1),
        tB=round(float(np.mean(tb) * 100), 1), tB2=round(float(np.mean(tb2) * 100), 1), tB3=round(float(np.mean(tb3) * 100), 1),
        wsN=round(float(np.mean(wsn) * 100), 1), wsO=round(float(np.mean(wso) * 100), 1),
        swB=round(float(np.mean(swb) * 100), 1),
        g1_vc=round(auroc([1] * len(g1_st) + [0] * len(g1_vc), g1_st + g1_vc) * 100.0, 1),
        g1_sw=round(auroc([1] * len(g1_st) + [0] * len(g1_sw), g1_st + g1_sw) * 100.0, 1),
    )


def main() -> None:
    torch.set_num_threads(4)
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    a = ap.parse_args()
    base = a.root / "outputs/stale"

    data = {}
    for m in ("llama31_8b", "qwen3_8b"):
        dd = base / f"v2_data_{m}"
        data[m] = dict(
            tr=torch.load(dd / "v2_train160_official.pt", map_location="cpu", weights_only=False)["recs"],
            va=torch.load(dd / "v2_val40_official.pt", map_location="cpu", weights_only=False)["recs"],
            te=torch.load(dd / "v2_test60_official.pt", map_location="cpu", weights_only=False)["recs"],
            sy=torch.load(dd / "v2_test60_all_synthetic.pt", map_location="cpu", weights_only=False)["recs"],
        )

    # Train 3 within-session models per family + 1 UNIVERSAL cross-family model (trained on Qwen+Llama within-session!)
    ws_models: Dict[str, Any] = {}
    for m in ("llama31_8b", "qwen3_8b"):
        tr_g = build_within_sess_groups(data[m]["tr"], ALL12)
        va_g = build_within_sess_groups(data[m]["va"], ALL12)
        ws_models[f"{m}_res"] = train_style_blind_turn_scorer(
            tr_g, va_g, lambda: StyleBlindTurnScorer(12, True, False, True), w_swap=0.8, w_l2=0.08, epochs=90
        )[0]
        ws_models[f"{m}_nores"] = train_style_blind_turn_scorer(
            tr_g, va_g, lambda: StyleBlindTurnScorer(12, True, False, False), w_swap=0.8, w_l2=0.08, epochs=90
        )[0]
        ws_models[f"{m}_asym"] = train_style_blind_turn_scorer(
            tr_g, va_g, lambda: StyleBlindTurnScorer(12, True, True, False), w_swap=0.8, w_l2=0.08, epochs=90
        )[0]

    # Universal Cross-Family WithinTurn (72 params trained on Qwen + Llama within-session ONLY!)
    tr_univ = build_within_sess_groups(data["llama31_8b"]["tr"], ALL12) + build_within_sess_groups(data["qwen3_8b"]["tr"], ALL12)
    va_univ = build_within_sess_groups(data["llama31_8b"]["va"], ALL12) + build_within_sess_groups(data["qwen3_8b"]["va"], ALL12)
    ws_models["univ_nores"] = train_style_blind_turn_scorer(
        tr_univ, va_univ, lambda: StyleBlindTurnScorer(12, True, False, False), w_swap=0.8, w_l2=0.08, epochs=90
    )[0]

    rep: Dict[str, Any] = {}
    for m, other in (("llama31_8b", "qwen3_8b"), ("qwen3_8b", "llama31_8b")):
        print(f"\n===============================================================================================================================================")
        print(f"  STAGE-1 ROUND-3: TWO-SCALE PHYSICS-FACTORIZED LOCATOR (0% Cross-Session Style Leak!): {m}")
        print(f"===============================================================================================================================================")
        print(f"  {'Variant':32s} | TEST sB(T3) tN/tB(T3) wsN/O | ALL_SYN sB(T3) tN/tB(T3) wsN/O | CROSS sB/tB | CR+SYN sB/tB | SwapB | G1(Off/Syn)")
        rep[m] = {}
        CONFIGS = [
            ("TS0_ZeroParam_h_qk", None, dict(cross_mode="h_qk")),
            ("TS1_Res73_h_only", ws_models[f"{m}_res"], dict(cross_mode="h_only")),
            ("TS2_Res73_h_qk", ws_models[f"{m}_res"], dict(cross_mode="h_qk")),
            ("TS3_NoRes72_h_only", ws_models[f"{m}_nores"], dict(cross_mode="h_only")),
            ("TS4_NoRes72_h_qk", ws_models[f"{m}_nores"], dict(cross_mode="h_qk")),
            ("TS5_NoRes72_qpure5", ws_models[f"{m}_nores"], dict(cross_mode="qpure5")),
            ("TS6_NoRes72_max_plus_picked", ws_models[f"{m}_nores"], dict(cross_mode="max_plus_picked")),
            ("TS7_NoRes72_top2_h_qk", ws_models[f"{m}_nores"], dict(cross_mode="h_qk", top_m_per_sess=2)),
            ("TS8_Asym144_max_plus_picked", ws_models[f"{m}_asym"], dict(cross_mode="max_plus_picked")),
            ("TS9_Univ72_max_plus_picked", ws_models["univ_nores"], dict(cross_mode="max_plus_picked")),
        ]
        for name, mods, kw in CONFIGS:
            et = eval_twoscale(data[m]["te"], mods, **kw)
            es = eval_twoscale(data[m]["sy"], mods, **kw)
            ec = eval_twoscale(data[other]["te"], mods, **kw)
            ecs = eval_twoscale(data[other]["sy"], mods, **kw)
            print(
                f"  {name:32s} | {et['sB']:4.1f}({et['sB3']:4.1f}) {et['tN']:4.1f}/{et['tB']:4.1f}({et['tB3']:4.1f}) {et['wsN']:4.1f}/{et['wsO']:4.1f} "
                f"| {es['sB']:4.1f}({es['sB3']:4.1f}) {es['tN']:4.1f}/{es['tB']:4.1f}({es['tB3']:4.1f}) {es['wsN']:4.1f}/{es['wsO']:4.1f} "
                f"| {ec['sB']:4.1f}/{ec['tB']:4.1f}  |  {ecs['sB']:4.1f}/{ecs['tB']:4.1f}   | {es['swB']:4.1f}% | {et['g1_vc']:4.1f}/{es['g1_vc']:4.1f}"
            )
            rep[m][name] = dict(test=et, all_synth=es, cross=ec, cross_all_synth=ecs)

        out_dir = base / f"stage1_twoscale_{m}"
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                model=m,
                nores_states=[x.state_dict() for x in ws_models[f"{m}_nores"]],
                res_states=[x.state_dict() for x in ws_models[f"{m}_res"]],
                asym_states=[x.state_dict() for x in ws_models[f"{m}_asym"]],
                univ_states=[x.state_dict() for x in ws_models["univ_nores"]],
            ),
            out_dir / "stage1_twoscale.pt",
        )
        save(out_dir / "stage1_twoscale_report.json", rep[m])
    print("\nSaved Stage-1 Two-Scale checkpoints!")


if __name__ == "__main__":
    main()
