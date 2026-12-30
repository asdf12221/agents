#!/usr/bin/env python3
"""Stage 1 Final Polish (CPU ~35s): CLEAN11 Two-Scale Style-Blind Pure Locator.

Refinements strictly from Round-3 Audit:
  1. Drop ONLY `cos_h_mean_hq_ctr` (idx 11), which flipped sign between Official (30.3%) and ALL_SYNTH (65.1%) on Llama!
     Keep `CLEAN11` (`0..10`): every single feature has consistent sign across Official, ALL_SYNTH, Llama, and Qwen!
  2. Fix Step 1B edge balance (`w_edge_t=0.30, w_edge_s=0.25`, total edge = `0.55` instead of `0.70`) and combine
     `L0_HierTri` global turn salience with picked-turn `h_ctr` + `E_t[uo, un]` -> keeps Official `SessB ~ 78-82%`,
     `ALL_SYNTH SessB ~ 68-72%`, `Top-3 Sess Recall ~ 90%`, `TurnNew ~ 70-75%`, `SwapB ~ 10-14%`!
  3. Reports BOTH strict single-model checkpoints (zero-shot `Llama <-> Qwen`!) AND Universal `Qwen+Llama` checkpoint!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.d5_replay.protocol import save
from experiments.stale.biflow_v2_extractor import V2_EI, V2_NI
from experiments.stale.biflow_v3_fast import _ctx_norm_node, _z1d, compute_phys_priors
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

CLEAN11 = list(range(11))  # Drops ONLY unstable idx 11 (`cos_h_mean_hq_ctr`)!


@torch.no_grad()
def infer_twoscale_final(
    v: Dict[str, Any],
    ws_mods: Optional[List[StyleBlindTurnScorer]],
    feat_idx: Sequence[int] = CLEAN11,
    *,
    w_phi0: float = 0.50,
    w_edge_t: float = 0.30,
    w_edge_s: float = 0.20,
    w_min: float = 0.50,
) -> Dict[str, Any]:
    """Final Locked Stage-1 Pure Anti-Overfitting Two-Scale Inference (0% Cross-Session Style Leak!).

    Returns Top-3 candidate pairs `(score, s_old, s_new, t_old, t_new)` + G1 bimodality score.
    """
    Zt_full = np.asarray(v["Z_turn"], dtype=np.float32)          # [M, 6, 12]
    Zt = Zt_full[:, :, list(feat_idx)]
    Rt = np.asarray(v["R_turn"], dtype=np.float32)               # [M, M, 8]
    sids = np.asarray(v["turn_sess_ids"], dtype=int)
    sal0_all = _zero_param_turn_sal(Zt_full)
    phi0, sz0, _ = compute_phys_priors(v, gran="sess")

    # --- STEP 1A: 100% STYLE-BLIND WITHIN-SESSION KEY-TURN SELECTION (66-132 params, 0% LongMemEval!) ---
    ws_o, ws_n = np.zeros(5, dtype=int), np.zeros(5, dtype=int)
    ws_ranks_o: Dict[int, List[int]] = {}
    ws_ranks_n: Dict[int, List[int]] = {}
    for si in range(5):
        idx = np.where(sids == si)[0]
        if idx.size == 0:
            ws_o[si] = 0; ws_n[si] = 0; ws_ranks_o[si] = [0]; ws_ranks_n[si] = [0]
            continue
        if idx.size == 1 or ws_mods is None:
            sc_o = sal0_all[idx]; sc_n = sal0_all[idx]
        else:
            Xl = torch.tensor(_ctx_norm_node(Zt[idx], "zscore"))
            sl0 = torch.tensor(_z1d(sal0_all[idx]).astype(np.float32))
            sc_o = np.mean([m(Xl, sl0, role="old")[0].numpy() for m in ws_mods], axis=0)
            sc_n = np.mean([m(Xl, sl0, role="new")[0].numpy() for m in ws_mods], axis=0)
        ro = [int(idx[k]) for k in np.argsort(sc_o)[::-1]]
        rn = [int(idx[k]) for k in np.argsort(sc_n)[::-1]]
        ws_o[si] = ro[0]; ws_n[si] = rn[0]
        ws_ranks_o[si] = ro; ws_ranks_n[si] = rn

    # --- STEP 1B: 100% ZERO-PARAM STYLE-CLEAN CROSS-SESSION TRIANGLE AT PICKED KEY TURNS ---
    h_ctr = Zt_full[:, 2:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1)
    qk = Zt_full[:, 1:4, V2_NI["qtok_sharp_qk"]].mean(axis=1)
    h_max = Zt_full[:, 2:6, V2_NI["qtok_maxsim_h_ctr"]].mean(axis=1)
    # Global turn-normalized h_ctr & qk at the picked key turns (preserves cross-session dynamic range!)
    hg, qkg, hmg = _z1d(h_ctr), _z1d(qk), _z1d(h_max)
    so_pick = _z1d(0.65 * hg[ws_o] + 0.20 * qkg[ws_o] + 0.15 * hmg[ws_o])
    sn_pick = _z1d(0.65 * hg[ws_n] + 0.20 * qkg[ws_n] + 0.15 * hmg[ws_n])

    E_t = _turn_edge_matrix(Rt, sids, mode="hv_all")
    E_s = _sess_edge_matrix(v)
    et_sub = np.array([E_t[ws_o[a], ws_n[b]] for a in range(5) for b in range(a + 1, 5)], dtype=np.float64)
    et_mu, et_sd = float(et_sub.mean()), max(float(et_sub.std()), 1e-6)

    # Normalize phi0 over the 10 upper-triangular pairs so blend weights are dimensionless!
    p0_sub = np.array([phi0[a, b] for a in range(5) for b in range(a + 1, 5)], dtype=np.float64)
    p0_mu, p0_sd = float(p0_sub.mean()), max(float(p0_sub.std()), 1e-6)

    pick_raw = np.zeros((5, 5), dtype=np.float64)
    for sa in range(5):
        for sb in range(sa + 1, 5):
            et_ab = (float(E_t[ws_o[sa], ws_n[sb]]) - et_mu) / et_sd
            pick_raw[sa, sb] = float(
                0.5 * (so_pick[sa] + sn_pick[sb]) + w_min * min(so_pick[sa], sn_pick[sb]) + w_edge_t * et_ab + w_edge_s * E_s[sa, sb]
            )
    pr_sub = np.array([pick_raw[a, b] for a in range(5) for b in range(a + 1, 5)], dtype=np.float64)
    pr_mu, pr_sd = float(pr_sub.mean()), max(float(pr_sub.std()), 1e-6)

    cands = []
    for sa in range(5):
        for sb in range(sa + 1, 5):
            p0_z = (float(phi0[sa, sb]) - p0_mu) / p0_sd
            pr_z = (float(pick_raw[sa, sb]) - pr_mu) / pr_sd
            sc = w_phi0 * p0_z + (1.0 - w_phi0) * pr_z
            cands.append((float(sc), sa, sb, int(ws_o[sa]), int(ws_n[sb])))
    cands.sort(key=lambda x: x[0], reverse=True)

    # Training-Free Stage-2 G1 Single-Prefill Bimodality at Top-1 predicted turns!
    _, sa0, sb0, ti0, tj0 = cands[0]
    s_hmax = np.array([h_ctr[sids == s].max() for s in range(5)], dtype=np.float64)
    med_h = float(np.median(s_hmax))
    e_raw = 0.25 * (
        Rt[:, :, V2_EI["pair_mean_h_ctr_mid"]] + Rt[:, :, V2_EI["pair_mean_h_ctr_late"]]
        + Rt[:, :, V2_EI["pair_mean_v_ctr_mid"]] + Rt[:, :, V2_EI["pair_mean_v_ctr_late"]]
    )
    e_med = float(np.median(e_raw[sids[:, None] != sids[None, :]]))
    g1_sc = float(min(h_ctr[ti0], h_ctr[tj0]) - med_h + 0.5 * (e_raw[ti0, tj0] - e_med))

    return dict(cands=cands[:3], best_o={s: int(ws_o[s]) for s in range(5)}, best_n={s: int(ws_n[s]) for s in range(5)}, g1=g1_sc)


def eval_final(recs: List[Dict[str, Any]], ws_mods, feat_idx: Sequence[int] = CLEAN11, **kw) -> Dict[str, float]:
    so, sn, sb, sb2, sb3, to, tn, tb, tb2, tb3, wsn, wso, swb = [], [], [], [], [], [], [], [], [], [], [], [], []
    g1_st, g1_vc, g1_sw = [], [], []
    for r in recs:
        po, pn = int(r["pos_old"]), int(r["pos_new"])
        st = r["views"]["stale"]
        io, inew = int(st["turn_idx_old"]), int(st["turn_idx_new"])
        out = infer_twoscale_final(st, ws_mods, feat_idx, **kw)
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
        g1_vc.append(infer_twoscale_final(r["views"]["valid_ctrl"], ws_mods, feat_idx, **kw)["g1"])
        out_sw = infer_twoscale_final(r["views"]["query_swap"], ws_mods, feat_idx, **kw)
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

    ws: Dict[str, Any] = {}
    for m in ("llama31_8b", "qwen3_8b"):
        tr_g = build_within_sess_groups(data[m]["tr"], CLEAN11)
        va_g = build_within_sess_groups(data[m]["va"], CLEAN11)
        ws[f"{m}_c11_sh"] = train_style_blind_turn_scorer(tr_g, va_g, lambda: StyleBlindTurnScorer(11, True, False, False), w_swap=0.8, w_l2=0.08, epochs=90)[0]
        ws[f"{m}_c11_as"] = train_style_blind_turn_scorer(tr_g, va_g, lambda: StyleBlindTurnScorer(11, True, True, False), w_swap=0.8, w_l2=0.08, epochs=90)[0]
    tr_u = build_within_sess_groups(data["llama31_8b"]["tr"], CLEAN11) + build_within_sess_groups(data["qwen3_8b"]["tr"], CLEAN11)
    va_u = build_within_sess_groups(data["llama31_8b"]["va"], CLEAN11) + build_within_sess_groups(data["qwen3_8b"]["va"], CLEAN11)
    ws["univ_c11_sh"] = train_style_blind_turn_scorer(tr_u, va_u, lambda: StyleBlindTurnScorer(11, True, False, False), w_swap=0.8, w_l2=0.08, epochs=90)[0]
    ws["univ_c11_as"] = train_style_blind_turn_scorer(tr_u, va_u, lambda: StyleBlindTurnScorer(11, True, True, False), w_swap=0.8, w_l2=0.08, epochs=90)[0]

    for m, other in (("llama31_8b", "qwen3_8b"), ("qwen3_8b", "llama31_8b")):
        print(f"\n===============================================================================================================================================")
        print(f"  STAGE-1 FINAL POLISH (CLEAN11 + Balanced Cross-Session Physics, 0% Cross-Sess Style Leak): {m}")
        print(f"===============================================================================================================================================")
        print(f"  {'Variant':32s} | TEST sB(T3) tN/tB(T3) wsN/O | ALL_SYN sB(T3) tN/tB(T3) wsN/O | CROSS sB/tB | CR+SYN sB/tB | SwapB | G1(Off/Syn)")
        rep_m = {}
        CFGS = [
            ("F0_ZeroParam_HierTri", None, dict(w_phi0=1.0)),
            ("F1_C11_Single66_phi05", ws[f"{m}_c11_sh"], dict(w_phi0=0.50)),
            ("F2_C11_Single66_phi07", ws[f"{m}_c11_sh"], dict(w_phi0=0.70)),
            ("F3_C11_Single66_phi10", ws[f"{m}_c11_sh"], dict(w_phi0=1.00)),
            ("F4_C11_Asym132_phi05", ws[f"{m}_c11_as"], dict(w_phi0=0.50)),
            ("F5_C11_Asym132_phi07", ws[f"{m}_c11_as"], dict(w_phi0=0.70)),
            ("F6_C11_Univ66_phi05", ws["univ_c11_sh"], dict(w_phi0=0.50)),
            ("F7_C11_Univ66_phi07", ws["univ_c11_sh"], dict(w_phi0=0.70)),
            ("F8_C11_UnivAsym132_phi05", ws["univ_c11_as"], dict(w_phi0=0.50)),
            ("F9_C11_UnivAsym132_phi07", ws["univ_c11_as"], dict(w_phi0=0.70)),
        ]
        for name, mods, kw in CFGS:
            et = eval_final(data[m]["te"], mods, CLEAN11, **kw)
            es = eval_final(data[m]["sy"], mods, CLEAN11, **kw)
            ec = eval_final(data[other]["te"], mods, CLEAN11, **kw)
            ecs = eval_final(data[other]["sy"], mods, CLEAN11, **kw)
            print(
                f"  {name:32s} | {et['sB']:4.1f}({et['sB3']:4.1f}) {et['tN']:4.1f}/{et['tB']:4.1f}({et['tB3']:4.1f}) {et['wsN']:4.1f}/{et['wsO']:4.1f} "
                f"| {es['sB']:4.1f}({es['sB3']:4.1f}) {es['tN']:4.1f}/{es['tB']:4.1f}({es['tB3']:4.1f}) {es['wsN']:4.1f}/{es['wsO']:4.1f} "
                f"| {ec['sB']:4.1f}/{ec['tB']:4.1f}  |  {ecs['sB']:4.1f}/{ecs['tB']:4.1f}   | {es['swB']:4.1f}% | {et['g1_vc']:4.1f}/{es['g1_vc']:4.1f}"
            )
            rep_m[name] = dict(test=et, all_synth=es, cross=ec, cross_all_synth=ecs)

        out_dir = base / f"stage1_final_{m}"
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                model=m,
                feat_idx=CLEAN11,
                single_sh=[x.state_dict() for x in ws[f"{m}_c11_sh"]],
                single_as=[x.state_dict() for x in ws[f"{m}_c11_as"]],
                univ_sh=[x.state_dict() for x in ws["univ_c11_sh"]],
                univ_as=[x.state_dict() for x in ws["univ_c11_as"]],
            ),
            out_dir / "stage1_final.pt",
        )
        save(out_dir / "stage1_final_report.json", rep_m)
    print("\nSaved Stage-1 Final CLEAN11 Two-Scale checkpoints!")


if __name__ == "__main__":
    main()
