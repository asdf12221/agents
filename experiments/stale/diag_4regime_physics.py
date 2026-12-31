#!/usr/bin/env python3
"""Deep 8-second CPU Diagnostic Lab on the 4-Regime Caches (Llama-3.2-3B & Qwen3-4B):
  1. Within-Block Exact Fact Turn Identification: test EVERY single one of the 12 Z_turn features
     (no training!) on picking `gt_old` and `gt_new` inside their 4-5 turn dialogue block!
  2. Flat Pair Failure Anatomy on STALE_Syn & SameSess_S1: how often are predicted `(u_a, u_b)`
     in the SAME block (lag=2,3,4 chitchat!) vs hitting a distractor block?
  3. STALE_Syn vs StateMemBench M3 Edge Separation: why did S2/S4 false-hop on STALE_Syn?
     Compare raw M3, HV, lag-debiased M3/HV, positive-HV gate, and per-row/global z-scores!
  4. Unified 0-Param Formula Lab v2: test clean, principled, ZERO-switch formulas across ALL 4 regimes!
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.stale.biflow_v2_extractor import V2_EI, V2_NI, V2_NODE_FEATS
from experiments.stale.causal_chain_locator import smooth_robust_z
from experiments.stale.probe_unified_lag_flat import auroc, compute_lag_debiased_matrices, load_cache


def probe_within_block_fact_turn(caches: Dict[str, List[Dict[str, Any]]], model: str) -> None:
    print(f"\n================ [DIAG 1: WITHIN-BLOCK EXACT FACT TURN (0-PARAM)] {model} ================")
    for bname in ("stale_syn", "stale_off", "stale_samesess_s1"):
        if bname not in caches:
            continue
        rows = caches[bname]
        print(f"  -- {bname} (N={len(rows)}) --")
        # For each of the 12 Z_turn features across mid (0:3), late (3:6), all (0:6), midlate (2:6):
        # Measure Top-1 exact accuracy inside gt_old's block AND inside gt_new's block!
        for fi, fname in enumerate(V2_NODE_FEATS):
            for tag, sl in [("all", slice(0, 6)), ("mid", slice(0, 3)), ("late", slice(3, 6))]:
                if tag != "all" and fname not in ("qtok_mean_h_ctr", "qtok_maxsim_h_ctr", "qtok_sharp_qk", "qtok_attn_enr", "final_top4_mass", "write_to_res", "cos_u_top5_hq"):
                    continue
                h_old, h_new, n_tot = 0, 0, 0
                for r in rows:
                    uo, un = r["gt_turns"]
                    blks = r["orig_block_ids"]
                    Zt = r["Z_turn"][:, sl, fi].mean(axis=1)
                    if uo < 0 or un < 0:
                        continue
                    bo, bn = blks[uo], blks[un]
                    io = np.where(blks == bo)[0]
                    in_ = np.where(blks == bn)[0]
                    if io.size > 1 and in_.size > 1:
                        n_tot += 1
                        if int(io[int(np.argmax(Zt[io]))]) == uo:
                            h_old += 1
                        if int(in_[int(np.argmax(Zt[in_]))]) == un:
                            h_new += 1
                if (h_old + h_new) / max(1, 2 * n_tot) >= 0.42 or tag == "all":
                    print(f"    {fname:18s} [{tag:4s}] | WithinBlk Old={100*h_old/n_tot:5.1f}%  New={100*h_new/n_tot:5.1f}%  Mean={50*(h_old+h_new)/n_tot:5.1f}%")


def probe_false_hop_and_sameblock(caches: Dict[str, List[Dict[str, Any]]], model: str) -> None:
    print(f"\n================ [DIAG 2: STALE_SYN FALSE-HOP & SAME-BLOCK ANATOMY] {model} ================")
    # A. Compare StateMem TrueLate vs STALE_Syn Post-New Distractor Max vs STALE_Off Post-New Distractor Max
    def _collect_edges(rows: List[Dict[str, Any]], is_sm: bool) -> Dict[str, List[float]]:
        out = {k: [] for k in ("m3_raw", "hv_raw", "m3_gz", "hv_gz", "m3_lag", "hv_lag", "comb_gz", "comb_lag", "min_gz", "min_lag", "prod_pos_gz", "prod_pos_lag", "m3_rowz")}
        for r in rows:
            d = compute_lag_debiased_matrices(r)
            M = r["Z_turn"].shape[0]
            sids = r["turn_sess_ids"]
            # Also compute per-source-turn column-z (over ALL turns u != anc) and per-target-turn row-z (over all i < v)!
            M3 = d["M3"]
            M3_rowz = np.zeros_like(M3)
            for j in range(3, M):
                M3_rowz[j, :j] = smooth_robust_z(M3[j, :j], range(j))

            if is_sm:
                ev = sorted(r["event_sessions"])
                if len(ev) < 3:
                    continue
                s_lat = r["target_latest"]
                early_u = [u for u in range(M) if sids[u] in ev[:-1]]
                lat_u = [u for u in range(M) if sids[u] == s_lat]
                if not early_u or not lat_u:
                    continue
                ancs = [max(early_u, key=lambda u: d["q_sal"][u])]
                cands = lat_u
            else:
                uo, un = r["gt_turns"]
                s_new = r["target_latest"]
                cands = [u for u in range(M) if sids[u] > s_new]
                if not cands or uo < 0 or un < 0:
                    continue
                ancs = [uo, un]

            # Best candidate edge (v in cands, a in ancs with v > a)
            best = {k: -1e9 for k in out}
            for v in cands:
                for a in ancs:
                    if v <= a:
                        continue
                    m3r, hvr = float(d["M3"][v, a]), float(d["HV"][v, a])
                    m3g, hvg = float(d["M3_gz"][v, a]), float(d["HV_gz"][v, a])
                    m3l, hvl = float(d["M3_lag"][v, a]), float(d["HV_lag"][v, a])
                    vals = dict(
                        m3_raw=m3r, hv_raw=hvr, m3_gz=m3g, hv_gz=hvg, m3_lag=m3l, hv_lag=hvl,
                        comb_gz=0.55 * m3g + 0.45 * hvg,
                        comb_lag=0.55 * m3l + 0.45 * hvl,
                        min_gz=min(m3g, hvg),
                        min_lag=min(m3l, hvl),
                        prod_pos_gz=max(0.0, m3g) * max(0.0, hvg),
                        prod_pos_lag=max(0.0, m3l) * max(0.0, hvl),
                        m3_rowz=float(M3_rowz[v, a]),
                    )
                    for k, val in vals.items():
                        if val > best[k]:
                            best[k] = val
            if best["m3_raw"] > -1e8:
                for k in out:
                    out[k].append(best[k])
        return out

    if "statemem_a" in caches and "stale_syn" in caches:
        sm = _collect_edges(caches["statemem_a"], True)
        sy = _collect_edges(caches["stale_syn"], False)
        of = _collect_edges(caches["stale_off"], False) if "stale_off" in caches else None
        print(f"  [StateMem TrueLate (n={len(sm['m3_raw'])}) vs STALE_Syn FalseMax (n={len(sy['m3_raw'])}) vs STALE_Off FalseMax]")
        for k in ("m3_raw", "hv_raw", "m3_gz", "hv_gz", "m3_lag", "hv_lag", "comb_gz", "comb_lag", "min_gz", "min_lag", "prod_pos_gz", "prod_pos_lag", "m3_rowz"):
            a_sy = auroc(sm[k], sy[k]) * 100
            a_of = auroc(sm[k], of[k]) * 100 if of else 0.0
            print(f"    {k:12s} | SM_med={np.median(sm[k]):+5.2f} (q25={np.percentile(sm[k],25):+5.2f}) | SynF_med={np.median(sy[k]):+5.2f} (q75={np.percentile(sy[k],75):+5.2f}) | AUC_Syn={a_sy:5.1f}% AUC_Off={a_of:5.1f}%")

    # B. Same-block lag=2,3,4 vs TrueUpdate in stale_samesess_s1!
    if "stale_samesess_s1" in caches:
        rows = caches["stale_samesess_s1"]
        print(f"  [Same-Block Lag 1..4 Chitchat vs TrueUpdate in stale_samesess_s1]")
        for lag_target in (1, 2, 3, 4):
            pos_c, same_c, pos_h, same_h = [], [], [], []
            for r in rows:
                uo, un = r["gt_turns"]
                blks = r["orig_block_ids"]
                M = len(blks)
                d = compute_lag_debiased_matrices(r)
                comb = 0.55 * d["M3_lag"] + 0.45 * d["HV_lag"]
                pos_c.append(float(comb[un, uo]))
                pos_h.append(float(d["HV_lag"][un, uo]))
                v = uo + lag_target
                if v < M and v != un and blks[v] == blks[uo]:
                    same_c.append(float(comb[v, uo]))
                    same_h.append(float(d["HV_lag"][v, uo]))
            print(f"    Same-Blk lag={lag_target} (n={len(same_c):2d}) | Comb_lag: True={np.median(pos_c):+.2f} vs SameBlk={np.median(same_c):+.2f} (AUC={auroc(pos_c,same_c)*100:5.1f}%) | HV_lag: True={np.median(pos_h):+.2f} vs SameBlk={np.median(same_h):+.2f} (AUC={auroc(pos_h,same_h)*100:5.1f}%)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", type=Path, required=True)
    ap.add_argument("--models", type=str, default="llama32_3b,qwen3_4b")
    args = ap.parse_args()
    for m in [x.strip() for x in args.models.split(",") if x.strip()]:
        caches = {}
        for b in ("statemem_a", "stale_syn", "stale_off", "stale_samesess_s1"):
            cdir = args.cache_root / f"cache4r_{b}_{m}"
            if (cdir / "manifest.json").exists():
                caches[b] = load_cache(cdir)
        probe_within_block_fact_turn(caches, m)
        probe_false_hop_and_sameblock(caches, m)


if __name__ == "__main__":
    main()
