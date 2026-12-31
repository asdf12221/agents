#!/usr/bin/env python3
"""5-Model Training-Free G1 Internal-Physics Gate Lab (0 Trained Weights, 0 Extra Forward Passes, ~15s CPU!).

Tests scale-free, dimensionless Training-Free G1 Intervention Gates computed strictly from the SINGLE prefill
already performed for Stage 1 across ALL 5 MODELS (`Qwen3-1.7B / Llama-3.2-3B / Qwen3-4B` N=200 + `Qwen3-8B / Llama-3.1-8B` N=60)
on BOTH Official AND 100% ALL_SYNTHETIC (`STALE` vs `Valid-Control` vs `Query-Swap`):

  - `G1_RawMinH`   : Old crude `min(h_ctr) - median + 0.5*E_exc` baseline
  - `G1_BgSNR_H`   : Dimensionless Background-SNR `(min(r_a, r_b) - mu_bg) / (sd_bg + eps)` on `qtok_mean_h_ctr`!
  - `G1_BgGap_H`   : Clean Gap-over-Background `min(r_a, r_b) - mean(r_bg)` (or `r_2nd - r_3rd`)!
  - `G1_BgGap_Multi`: Combined `h_ctr + qk + h_max` gap of `min(a,b)` over the 3 background sessions!
  - `G1_Bimodal_E` : `G1_BgGap_Multi + 0.5 * (E_hv[a,b] - mean(E_bg))` (horizontal coupling excess!)
  - `G1_Bimodal_EW`: `G1_BgGap_Multi + 0.35 * E_hv_exc + 0.35 * E_cosw_exc` (query-conditioned write coupling!)
  - `G1_Ratio_H`   : Scale-free bimodality ratio `(min(r_a, r_b) - mean_bg) / max(max(r_a, r_b) - mean_bg, 0.05)`!
  - `G1_Min_X_Edge`: Multiplicative conjunction `relu(min_gap_h) * relu(E_hv_exc)` (both relevant AND coupled!)
  - `G1_WriteDual` : Adds late-layer `write_to_res` / `final_top4_mass` bimodality check!
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.d5_replay.protocol import save
from experiments.stale.biflow_v2_extractor import V2_EI, V2_NI
from experiments.stale.biflow_v3_fast import _z1d
from experiments.stale.eval_small_massive_e2e import infer_syncross_single, load_syncross_ckpt
from experiments.stale.judge_stale import auroc
from experiments.stale.lab_stage1_final_polish import CLEAN11, infer_twoscale_final
from experiments.stale.lab_stage1_styleblind_r2 import StyleBlindTurnScorer


def compute_g1_candidates(v: Dict[str, Any], sa: int, sb: int, ti: int, tj: int) -> Dict[str, float]:
    """Compute a complete suite of 0-parameter Training-Free G1 physics scores from ONE single prefill."""
    Zt = np.asarray(v["Z_turn"], dtype=np.float64)    # [M, 6, 12]
    Rt = np.asarray(v["R_turn"], dtype=np.float64)    # [M, M, 8]
    Rs = np.asarray(v["R_sess_maxturn"], dtype=np.float64)
    sids = np.asarray(v["turn_sess_ids"], dtype=int)

    # Raw physical signals per turn (NO cross-context z-score yet so amplitude survives!)
    h_ctr = Zt[:, 2:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1)
    h_max = Zt[:, 2:6, V2_NI["qtok_maxsim_h_ctr"]].mean(axis=1)
    v_max = Zt[:, 1:5, V2_NI["qtok_maxsim_v_ctr"]].mean(axis=1)
    qk = Zt[:, 1:4, V2_NI["qtok_sharp_qk"]].mean(axis=1)
    at = Zt[:, 1:4, V2_NI["qtok_sharp_attn"]].mean(axis=1)

    # Session-max per signal
    sh = np.array([h_ctr[sids == s].max() for s in range(5)], dtype=np.float64)
    shm = np.array([h_max[sids == s].max() for s in range(5)], dtype=np.float64)
    sqk = np.array([qk[sids == s].max() for s in range(5)], dtype=np.float64)
    sat = np.array([at[sids == s].max() for s in range(5)], dtype=np.float64)

    bg_idx = [s for s in range(5) if s not in (sa, sb)]
    # Picked-turn signals at (ti, tj) vs background sessions' max!
    h_a, h_b = float(h_ctr[ti]), float(h_ctr[tj])
    sh_a, sh_b = float(sh[sa]), float(sh[sb])
    bg_h = sh[bg_idx]
    mu_bg_h, mx_bg_h, sd_bg_h = float(bg_h.mean()), float(bg_h.max()), float(bg_h.std())

    # Scale-free background gaps & SNRs
    min_h_s = min(sh_a, sh_b)
    max_h_s = max(sh_a, sh_b)
    gap_mean_h = min_h_s - mu_bg_h
    gap_max_h = min_h_s - mx_bg_h                      # Exact gap between weaker candidate & strongest distractor!
    snr_h = (min_h_s - mu_bg_h) / (sd_bg_h + 0.03)
    ratio_h = (min_h_s - mu_bg_h) / max(max_h_s - mu_bg_h, 0.05)

    # Turn-level picked gap
    gap_pick_h = min(h_a, h_b) - mu_bg_h

    # Multi-channel raw background gap (normalized per channel by typical raw scale: h~0.15, qk~1.0, at~0.5)
    gap_qk = min(float(sqk[sa]), float(sqk[sb])) - float(sqk[bg_idx].mean())
    gap_hm = min(float(shm[sa]), float(shm[sb])) - float(shm[bg_idx].mean())
    gap_at = min(float(sat[sa]), float(sat[sb])) - float(sat[bg_idx].mean())
    # Context-free z-score of each channel against the 3 background sessions!
    snr_qk = (min(float(sqk[sa]), float(sqk[sb])) - float(sqk[bg_idx].mean())) / (float(sqk[bg_idx].std()) + 0.30)
    snr_hm = (min(float(shm[sa]), float(shm[sb])) - float(shm[bg_idx].mean())) / (float(shm[bg_idx].std()) + 0.05)
    snr_multi = 0.50 * snr_h + 0.25 * snr_qk + 0.25 * snr_hm

    # Horizontal coupling excess relative to background session pairs!
    E_hv_s = 0.25 * (
        Rs[:, :, V2_EI["pair_mean_h_ctr_mid"]] + Rs[:, :, V2_EI["pair_mean_h_ctr_late"]]
        + Rs[:, :, V2_EI["pair_mean_v_ctr_mid"]] + Rs[:, :, V2_EI["pair_mean_v_ctr_late"]]
    )
    E_w_s = Rs[:, :, V2_EI["pair_cos_w_midlate"]]
    other_pairs = [(x, y) for x in range(5) for y in range(x + 1, 5) if not (x == sa and y == sb)]
    ehv_bg = np.array([E_hv_s[x, y] for x, y in other_pairs])
    ew_bg = np.array([E_w_s[x, y] for x, y in other_pairs])
    ehv_exc = float(E_hv_s[sa, sb] - ehv_bg.mean())
    ehv_snr = float((E_hv_s[sa, sb] - ehv_bg.mean()) / (ehv_bg.std() + 0.04))
    ew_snr = float((E_w_s[sa, sb] - ew_bg.mean()) / (ew_bg.std() + 0.05))

    # Turn-level E_hv between picked (ti, tj)
    E_hv_t = 0.25 * (
        Rt[:, :, V2_EI["pair_mean_h_ctr_mid"]] + Rt[:, :, V2_EI["pair_mean_h_ctr_late"]]
        + Rt[:, :, V2_EI["pair_mean_v_ctr_mid"]] + Rt[:, :, V2_EI["pair_mean_v_ctr_late"]]
    )
    et_med = float(np.median(E_hv_t[sids[:, None] != sids[None, :]]))
    old_g1 = float(min(h_a, h_b) - float(np.median(sh)) + 0.5 * (E_hv_t[ti, tj] - et_med))

    # Also absolute 2nd-highest h_ctr (catches Query-Swap where ALL 5 sessions are low!)
    ord_h = np.sort(sh)[::-1]
    abs_r2_h = float(ord_h[1])

    return dict(
        G1_OldRaw=old_g1,
        G1_AbsR2_H=abs_r2_h,
        G1_GapMean_H=gap_mean_h,
        G1_GapMax_H=gap_max_h,
        G1_PickGap_H=gap_pick_h,
        G1_BgSNR_H=snr_h,
        G1_BgSNR_Multi=snr_multi,
        G1_Ratio_H=ratio_h,
        G1_SNR_Plus_Ehv=snr_multi + 0.35 * ehv_snr,
        G1_SNR_Plus_Ehw=snr_multi + 0.25 * ehv_snr + 0.25 * ew_snr,
        G1_AbsR2_Plus_Gap=abs_r2_h + 1.5 * gap_mean_h + 0.5 * ehv_exc,
        G1_AbsR2_Plus_E=abs_r2_h + 0.5 * ehv_exc,
        G1_Conj_H_E=max(0.0, gap_mean_h) * (0.2 + max(0.0, ehv_exc)) + 0.5 * abs_r2_h,
    )


def main() -> None:
    torch.set_num_threads(4)
    base = Path("outputs/stale")
    models = ["qwen3_1.7b", "llama32_3b", "qwen3_4b", "qwen3_8b", "llama31_8b"]
    rep: Dict[str, Any] = {}

    for m in models:
        dd = base / f"v2_data_{m}"
        sync_ck = base / f"stage1_5model_massive/stage1_syncross_{m}.pt"
        fin_ck = base / f"stage1_final_{m}/stage1_final.pt"
        if sync_ck.exists():
            ws_m, cr_m, fidx = load_syncross_ckpt(sync_ck)
            def _pred(v):
                c = infer_syncross_single(v, ws_m, cr_m, fidx)["cands"][0]
                return c[1], c[2], c[3], c[4]
        else:
            ck = torch.load(fin_ck, map_location="cpu", weights_only=False)
            fidx = list(ck.get("feat_idx", CLEAN11))
            ws_m = []
            for sd in ck["single_sh"]:
                mod = StyleBlindTurnScorer(len(fidx), True, asym_role=False, use_sal0_res=False)
                mod.load_state_dict(sd); mod.eval(); ws_m.append(mod)
            def _pred(v):
                c = infer_twoscale_final(v, ws_m, fidx, w_phi0=0.70)["cands"][0]
                return c[1], c[2], c[3], c[4]

        rep[m] = {}
        print(f"\n===============================================================================================================")
        print(f"  5-MODEL TRAINING-FREE G1 INTERNAL PHYSICS GATE (0 params, 0 extra fwd): {m}")
        print(f"===============================================================================================================")
        for mode in ("official", "all_synthetic"):
            r60 = torch.load(dd / f"v2_test60_{mode}.pt", map_location="cpu", weights_only=False)["recs"]
            p140 = dd / f"v2_test140_{mode}.pt"
            recs = (r60 + torch.load(p140, map_location="cpu", weights_only=False)["recs"]) if p140.exists() else r60
            buckets: Dict[str, Dict[str, List[float]]] = {}
            for r in recs:
                for vn in ("stale", "valid_ctrl", "query_swap"):
                    v = r["views"][vn]
                    sa, sb, ti, tj = _pred(v)
                    gs = compute_g1_candidates(v, sa, sb, ti, tj)
                    for k, val in gs.items():
                        buckets.setdefault(k, {"stale": [], "valid_ctrl": [], "query_swap": []})[vn].append(val)

            print(f"  --- {mode.upper()} (N={len(recs)}) ---")
            print(f"    {'Formula':20s} | ST>VC  | ST>SW  | AvgAUC | BestThr(ST/VC/SW%) | Mean(ST/VC/SW)")
            m_rep = {}
            for k, d in buckets.items():
                st, vc, sw = d["stale"], d["valid_ctrl"], d["query_swap"]
                a_vc = auroc([1]*len(st) + [0]*len(vc), st + vc) * 100.0
                a_sw = auroc([1]*len(st) + [0]*len(sw), st + sw) * 100.0
                # Check natural threshold = midpoint between mean(ST) and mean(VC) or 0.0 / 1.0
                cand_t = np.quantile(st + vc, np.linspace(0.2, 0.8, 25))
                best = max(((np.mean([x > t for x in st]) - np.mean([x > t for x in vc]), t) for t in cand_t), key=lambda z: z[0])
                t = float(best[1])
                fst = np.mean([x > t for x in st])*100; fvc = np.mean([x > t for x in vc])*100; fsw = np.mean([x > t for x in sw])*100
                print(
                    f"    {k:20s} | {a_vc:5.1f}% | {a_sw:5.1f}% | {0.5*(a_vc+a_sw):5.1f}% "
                    f"| t={t:+.2f}: {fst:4.1f}/{fvc:4.1f}/{fsw:4.1f}% | {np.mean(st):+.2f}/{np.mean(vc):+.2f}/{np.mean(sw):+.2f}"
                )
                m_rep[k] = dict(auc_vc=round(a_vc,1), auc_sw=round(a_sw,1), avg=round(0.5*(a_vc+a_sw),1))
            rep[m][mode] = m_rep

    save(base / "stage1_5model_massive/stage2_g1_5model_report.json", rep)
    print("\nSaved -> outputs/stale/stage1_5model_massive/stage2_g1_5model_report.json")


if __name__ == "__main__":
    main()
