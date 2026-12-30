#!/usr/bin/env python3
"""3-second ZERO-STYLE forensic test on `pure_mech_recs.pt` (STALE-synthetic-only controls!).

Eliminates ALL LongMemEval vs STALE style differences:
  1. Pairwise Test (STALE synthetic ONLY!): `(old_fact_turn, new_fact_turn)` vs all other cross-session
     turn pairs `(u in Session_old, v in Session_new)` — ZERO LongMemEval turns involved!
  2. Within-Session Turn Test (STALE synthetic ONLY!): `new_fact_turn` vs other user turns INSIDE
     `Session_new` ONLY, and `old_fact_turn` vs other user turns INSIDE `Session_old` ONLY (Real vs Swap)!
  3. Exact 8-depth Retrieval-to-Decision Attrition curves (`k=0..7`) for key verified physical signals!
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.stale.judge_stale import auroc
from experiments.stale.probe_mechanism_first import NODE_SIGNAL_NAMES, PAIR_SIGNAL_NAMES


def run_check(pt_path: Path) -> None:
    obj = torch.load(pt_path, map_location="cpu", weights_only=False)
    model = obj["model"]
    recs = obj["recs"]
    print(f"\n================ ZERO-STYLE SYNTHETIC-ONLY FORENSICS: {model} (N={len(recs)}) ================")

    # 1. Pairwise coupling STRICTLY between Session_old turns and Session_new turns (ZERO LongMemEval!)
    print("\n[1] ZERO-STYLE PAIRWISE TEST: (old_fact_turn, new_fact_turn) vs other (turn_in_old, turn_in_new) pairs:")
    print("    (100% STALE synthetic turns! Random Top1 ~ 1/16 = 6.2%!)")
    for fi, fn in enumerate(PAIR_SIGNAL_NAMES):
        aucs, t1s = [], []
        for k in range(8):
            ys, vs, hit1 = [], [], []
            for r in recs:
                po, pn = r["pos_old"], r["pos_new"]
                st = r["views"]["stale"]
                io, inew = st["turn_idx_old"], st["turn_idx_new"]
                tsids = st["turn_sess_ids"]
                M = st["turn_pair"][:, :, k, fi]
                o_turns = [i for i, s in enumerate(tsids) if s == po]
                n_turns = [j for j, s in enumerate(tsids) if s == pn]
                if io not in o_turns or inew not in n_turns or len(o_turns) < 2 or len(n_turns) < 2:
                    continue
                cands = []
                for i in o_turns:
                    for j in n_turns:
                        val = float(M[j, i]) if fn == "pair_cross_attn" else float(M[i, j])
                        is_gt = 1 if (i == io and j == inew) else 0
                        ys.append(is_gt); vs.append(val); cands.append((val, is_gt))
                hit1.append(float(max(cands, key=lambda x: x[0])[1]))
            aucs.append(round(auroc(ys, vs) * 100.0, 1))
            t1s.append(round(float(np.mean(hit1) * 100.0), 1))
        bk = int(np.argmax(aucs))
        print(f"    {fn:18s} | Best k={bk}: AUC={aucs[bk]:5.1f}% (Top1={t1s[bk]:4.1f}%) | curve={[a for a in aucs]}")

    # 2. Within-Session Turn Test (ZERO LongMemEval! Rank fact turn vs other ~3 user turns in SAME session!)
    print("\n[2] ZERO-STYLE WITHIN-SESSION TURN TEST (fact turn vs other user turns inside SAME synthetic session):")
    print("    Signal               | NEW-inside-S_new: Real vs Swap (Gain) | OLD-inside-S_old: Real vs Swap (Gain) | BestK")
    for fi, fn in enumerate(NODE_SIGNAL_NAMES):
        best_n, best_o = None, None
        for k in range(8):
            yn_r, sn_r, yn_s, sn_s = [], [], [], []
            yo_r, so_r, yo_s, so_s = [], [], [], []
            for r in recs:
                po, pn = r["pos_old"], r["pos_new"]
                st = r["views"]["stale"]
                sw = r["views"]["query_swap"]
                io, inew = st["turn_idx_old"], st["turn_idx_new"]
                tsids = st["turn_sess_ids"]
                for s_tgt, t_gt, yr, sr, ys_, ss_ in (
                    (pn, inew, yn_r, sn_r, yn_s, sn_s),
                    (po, io, yo_r, so_r, yo_s, so_s),
                ):
                    idxs = [u for u, s in enumerate(tsids) if s == s_tgt]
                    if t_gt not in idxs or len(idxs) < 2:
                        continue
                    vr = st["turn_node"][idxs, k, fi]
                    vs = sw["turn_node"][idxs, k, fi]
                    vr = vr - np.mean(vr)
                    vs = vs - np.mean(vs)
                    for pos_local, u in enumerate(idxs):
                        yr.append(1 if u == t_gt else 0); sr.append(float(vr[pos_local]))
                        ys_.append(1 if u == t_gt else 0); ss_.append(float(vs[pos_local]))
            an_r, an_s = auroc(yn_r, sn_r) * 100.0, auroc(yn_s, sn_s) * 100.0
            ao_r, ao_s = auroc(yo_r, so_r) * 100.0, auroc(yo_s, so_s) * 100.0
            row = (k, an_r, an_s, an_r - an_s, ao_r, ao_s, ao_r - ao_s)
            if best_n is None or max(abs(row[3]), abs(row[6])) > max(abs(best_n[3]), abs(best_n[6])):
                best_n = row
        k, anr, ans, ang, aor, aos, aog = best_n
        print(f"    {fn:20s} | {anr:5.1f}% vs {ans:5.1f}% ({ang:+5.1f})       | {aor:5.1f}% vs {aos:5.1f}% ({aog:+5.1f})       |  k={k}")

    # 3. Retrieval-to-Decision Attrition Curves across k=0..7 (Turn-Level New vs Old AUC!)
    print("\n[3] DEPTH EVOLUTION CURVE (k=0..7): Turn-Level `New > Old` AUC (Real Query) & `New_Real vs New_Swap`:")
    for fn in ("qspan_qk_z_top5_h4", "qspan_attn_enrich", "cos_h_mean_qspan", "final_top4head_mass", "write_to_res", "cos_w_mlp", "cos_w_final"):
        fi = NODE_SIGNAL_NAMES.index(fn)
        c_nvo, c_ngain = [], []
        for k in range(8):
            so, sn = [], []
            yn_r, sr, yn_s, ss = [], [], [], []
            for r in recs:
                st, sw = r["views"]["stale"], r["views"]["query_swap"]
                io, inew = st["turn_idx_old"], st["turn_idx_new"]
                ar = st["turn_node"][:, k, fi] - np.median(st["turn_node"][:, k, fi])
                asw = sw["turn_node"][:, k, fi] - np.median(sw["turn_node"][:, k, fi])
                if io >= 0 and inew >= 0:
                    so.append(float(ar[io])); sn.append(float(ar[inew]))
                for u in range(len(ar)):
                    yn_r.append(1 if u == inew else 0); sr.append(float(ar[u]))
                    yn_s.append(1 if u == inew else 0); ss.append(float(asw[u]))
            c_nvo.append(round(auroc([1] * len(sn) + [0] * len(so), sn + so) * 100.0, 1))
            c_ngain.append(round((auroc(yn_r, sr) - auroc(yn_s, ss)) * 100.0, 1))
        print(f"    {fn:20s} | New>Old: {c_nvo}")
        print(f"    {'':20s} | NewGain: {c_ngain}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        run_check(Path(p))
