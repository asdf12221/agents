#!/usr/bin/env python3
"""BiFlow-v2 Single-Prefill Dataset Extractor + Instant Zero-Param Physics & Behavioral Correlation Audit.

Supports strictly leak-free splits from `T1_T2_400_FULL.json` (200 T1 + 200 T2 = 400):
  - `dev30`  : First 15 T1 + 15 T2 from `splits["dev"]` (BIT-IDENTICAL windows to `dev30` `probe_ipa_decomp.py`!)
  - `train160`: All 40 T1 + 40 T2 from `splits["dev"]` + first 40 T1 + 40 T2 from `splits["test"]` (160 scenarios)
  - `val40`  : Next 20 T1 + 20 T2 from `splits["test"]` (40 scenarios — hyperparameter / architecture selection)
  - `test60` : Last 30 T1 + 30 T2 from `splits["test"]` (60 scenarios — 100% STRICTLY BLIND HELD-OUT!)

Supports BOTH:
  - `--mode official`      : Deconfounded STALE + length-matched LongMemEval distractors (uniform 10% slot pairs)
  - `--mode all_synthetic` : 100% ZERO-STYLE All-STALE-Synthetic (ALL 5 sessions from STALE synthetic generator!)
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
from experiments.stale.biflow_v2_extractor import BiFlowV2Extractor, V2_EI, V2_NI, V2_NODE_FEATS
from experiments.stale.judge_stale import auroc
from experiments.stale.probe_mechanism_m2 import build_all_synthetic_windows
from experiments.stale.stale_data import (
    build_deconfounded_windows,
    load_stale_items,
    render_stale_granular_spans,
    split_stale_items,
)


def get_split_cohort(all_items: List[Dict[str, Any]], split_name: str, seed: int = 2026) -> List[Dict[str, Any]]:
    sp = split_stale_items(all_items, dev_per_type=40, seed=seed)
    dev_t1 = [x for x in sp["dev"] if x.get("type") == "T1"]
    dev_t2 = [x for x in sp["dev"] if x.get("type") == "T2"]
    tst_t1 = [x for x in sp["test"] if x.get("type") == "T1"]
    tst_t2 = [x for x in sp["test"] if x.get("type") == "T2"]

    def _interleave(a: Sequence[Dict[str, Any]], b: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for x, y in zip(a, b):
            out.extend([x, y])
        return out

    if split_name == "dev30":
        return _interleave(dev_t1[:15], dev_t2[:15])
    if split_name == "train160":
        return _interleave(dev_t1 + tst_t1[:40], dev_t2 + tst_t2[:40])
    if split_name == "val40":
        return _interleave(tst_t1[40:60], tst_t2[40:60])
    if split_name == "test140":
        return _interleave(tst_t1[60:130], tst_t2[60:130])
    if split_name == "test60":
        return _interleave(tst_t1[-30:], tst_t2[-30:])
    raise ValueError(f"Unknown split: {split_name}")


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (x - float(x.mean())) / (float(x.std()) + 1e-8) if x.size > 1 else np.zeros_like(x)


def quick_zero_param_audit(model: str, split_name: str, mode: str, recs: List[Dict[str, Any]], grades_path: Optional[Path] = None) -> Dict[str, Any]:
    print(f"\n================ V2 ZERO-PARAM PHYSICS AUDIT: {model} | {split_name} | {mode.upper()} (N={len(recs)}) ================")
    # 1. Per-feature Turn Real vs Swap & Within-Session AUC
    print("  Signal               | BestK | NewAUC Real/Swap(Gain) | OldAUC Real/Swap(Gain) | WithinSess(New/Old)")
    for fi, fn in enumerate(V2_NODE_FEATS):
        best = None
        for k in range(6):
            ynr, snr, yns, sns = [], [], [], []
            yor, sor, yos, sos = [], [], [], []
            wn_y, wn_s, wo_y, wo_s = [], [], [], []
            for r in recs:
                po, pn = r["pos_old"], r["pos_new"]
                st, sw = r["views"]["stale"], r["views"]["query_swap"]
                io, inew = st["turn_idx_old"], st["turn_idx_new"]
                sids = st["turn_sess_ids"]
                vr = zscore(st["Z_turn"][:, k, fi])
                vs = zscore(sw["Z_turn"][:, k, fi])
                for u in range(len(vr)):
                    ynr.append(1 if u == inew else 0); snr.append(float(vr[u]))
                    yns.append(1 if u == inew else 0); sns.append(float(vs[u]))
                    yor.append(1 if u == io else 0); sor.append(float(vr[u]))
                    yos.append(1 if u == io else 0); sos.append(float(vs[u]))
                for stgt, tgt, yy, ss_ in ((pn, inew, wn_y, wn_s), (po, io, wo_y, wo_s)):
                    idxs = [u for u, s in enumerate(sids) if s == stgt]
                    if tgt in idxs and len(idxs) >= 2:
                        loc = vr[idxs] - np.mean(vr[idxs])
                        for jl, u in enumerate(idxs):
                            yy.append(1 if u == tgt else 0); ss_.append(float(loc[jl]))
            anr, ans = auroc(ynr, snr) * 100.0, auroc(yns, sns) * 100.0
            aor, aos = auroc(yor, sor) * 100.0, auroc(yos, sos) * 100.0
            row = (k, anr, ans, aor, aos, auroc(wn_y, wn_s) * 100.0, auroc(wo_y, wo_s) * 100.0)
            if best is None or (row[1] - row[2]) + (row[3] - row[4]) > (best[1] - best[2]) + (best[3] - best[4]):
                best = row
        k, anr, ans, aor, aos, wsn, wso = best
        print(
            f"  {fn:20s} | k={k+2:1d}   | {anr:5.1f}/{ans:5.1f} ({anr-ans:+5.1f})   "
            f"| {aor:5.1f}/{aos:5.1f} ({aor-aos:+5.1f})   |  {wsn:5.1f}% / {wso:5.1f}%"
        )

    # 2. Hierarchical Session -> Turn Zero-Param Triangle + Bimodality STALE > ValidCtrl
    so, sn, sb, to, tn_, tb, sws, swt = [], [], [], [], [], [], [], []
    scs_st, scs_vc, scs_sw = [], [], []
    for r in recs:
        po, pn = r["pos_old"], r["pos_new"]
        st, vc, sw = r["views"]["stale"], r["views"]["valid_ctrl"], r["views"]["query_swap"]
        io, inew = st["turn_idx_old"], st["turn_idx_new"]

        def _hier(v: Dict[str, Any]):
            zt = v["Z_turn"]  # [M, 6, 12]
            rt = v["R_turn"]  # [M, M, 8]
            sids = np.asarray(v["turn_sess_ids"], dtype=int)
            h_ctr = zt[:, 2:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1)
            h_max = zt[:, 2:6, V2_NI["qtok_maxsim_h_ctr"]].mean(axis=1)
            v_max = zt[:, 1:5, V2_NI["qtok_maxsim_v_ctr"]].mean(axis=1)
            qk = zt[:, 1:4, V2_NI["qtok_sharp_qk"]].mean(axis=1)
            at = zt[:, 1:4, V2_NI["qtok_sharp_attn"]].mean(axis=1)
            t_sal = 0.40 * zscore(h_ctr) + 0.20 * zscore(h_max) + 0.15 * zscore(v_max) + 0.15 * zscore(qk) + 0.10 * zscore(at)

            # Session max-turn salience & raw h_ctr
            s_sal = np.array([t_sal[sids == s].max() for s in range(5)], dtype=np.float64)
            s_raw = np.array([h_ctr[sids == s].max() for s in range(5)], dtype=np.float64)
            rs = v["R_sess_maxturn"]
            E_raw = 0.25 * (
                rs[:, :, V2_EI["pair_mean_h_ctr_mid"]]
                + rs[:, :, V2_EI["pair_mean_h_ctr_late"]]
                + rs[:, :, V2_EI["pair_mean_v_ctr_mid"]]
                + rs[:, :, V2_EI["pair_mean_v_ctr_late"]]
            )
            off = E_raw[np.triu_indices(5, 1)]
            Ez = (E_raw - off.mean()) / (off.std() + 1e-8)
            sz = zscore(s_sal)
            bsc, sa, sb_ = -1e18, 0, 1
            for a in range(5):
                for b in range(a + 1, 5):
                    sc = float(0.5 * (sz[a] + sz[b]) + 0.5 * min(sz[a], sz[b]) + 0.5 * Ez[a, b])
                    if sc > bsc:
                        bsc, sa, sb_ = sc, a, b
            ia = np.where(sids == sa)[0]
            ib = np.where(sids == sb_)[0]
            ti = int(ia[int(np.argmax(t_sal[ia]))])
            tj = int(ib[int(np.argmax(t_sal[ib]))])
            # Bimodality STALE score (raw scale-preserving!)
            ord_r = np.argsort(s_raw)[::-1]
            a0, b0 = min(int(ord_r[0]), int(ord_r[1])), max(int(ord_r[0]), int(ord_r[1]))
            bi_sc = float(s_raw[ord_r[1]] + 0.5 * E_raw[a0, b0])
            return sa, sb_, ti, tj, bi_sc

        sa, sb_, ti, tj, sc_st = _hier(st)
        _, _, _, _, sc_vc = _hier(vc)
        saw, sbw, tiw, tjw, sc_sw = _hier(sw)
        so.append(float(sa == po)); sn.append(float(sb_ == pn)); sb.append(float(sa == po and sb_ == pn))
        to.append(float(ti == io)); tn_.append(float(tj == inew)); tb.append(float(ti == io and tj == inew))
        sws.append(float(saw == po and sbw == pn)); swt.append(float(tiw == io and tjw == inew))
        scs_st.append(sc_st); scs_vc.append(sc_vc); scs_sw.append(sc_sw)

    vc_auc = auroc([1] * len(scs_st) + [0] * len(scs_vc), scs_st + scs_vc) * 100.0
    sw_auc = auroc([1] * len(scs_st) + [0] * len(scs_sw), scs_st + scs_sw) * 100.0
    print(
        f"\n  [Hier Zero-Param Triangle] Sess(O/N/B)={np.mean(so)*100:.1f}/{np.mean(sn)*100:.1f}/{np.mean(sb)*100:.1f}% "
        f"| Turn(O/N/B)={np.mean(to)*100:.1f}/{np.mean(tn_)*100:.1f}/{np.mean(tb)*100:.1f}% "
        f"| Swap(SB/TB)={np.mean(sws)*100:.1f}/{np.mean(swt)*100:.1f}% "
        f"| STALE>VC={vc_auc:.1f}% | STALE>SW={sw_auc:.1f}%"
    )

    # 3. Optional Behavioral Correlation with dev30 grades_ipa_decomp.json!
    if grades_path is not None and grades_path.exists():
        grades = json.loads(grades_path.read_text(encoding="utf8"))
        matched = [r for r in recs if r["uid"] in grades and "ipa" in grades[r["uid"]]]
        if len(matched) >= 5:
            print(f"\n  [BEHAVIORAL CORRELATION vs {grades_path.name}] (N={len(matched)} exact bit-matched dev30 IPA items!)")
            bks: Dict[str, List[Dict[str, Any]]] = {"van_PASS": [], "focus_RESCUE": [], "oldsup_RESCUE": [], "still_FAIL": []}
            for r in matched:
                g = grades[r["uid"]]["ipa"]
                vp = int(g["vanilla"]["pass"])
                fp = int(g.get("rq_focus_new_turn", {}).get("pass", 0))
                op = int(g.get("rq_sup_old_sess_hard", {}).get("pass", 0))
                if vp == 1:
                    bks["van_PASS"].append(r)
                else:
                    if fp == 1:
                        bks["focus_RESCUE"].append(r)
                    else:
                        bks["still_FAIL"].append(r)
                    if op == 1:
                        bks["oldsup_RESCUE"].append(r)
            print("  Buckets:", {k: len(v) for k, v in bks.items()})
            # Compare internal physics of Session_new / Session_old between van_PASS vs focus_RESCUE vs still_FAIL!
            for label, fn in (
                ("Sess New qtok_mean_h_ctr (k=5..7)", lambda r: r["views"]["stale"]["Z_sess_maxturn"][r["pos_new"], 3:6, V2_NI["qtok_mean_h_ctr"]].mean()),
                ("Sess New final_top4_mass (k=4..6)", lambda r: r["views"]["stale"]["Z_sess"][r["pos_new"], 2:5, V2_NI["final_top4_mass"]].mean()),
                ("Sess New write_to_res    (k=4..6)", lambda r: r["views"]["stale"]["Z_sess"][r["pos_new"], 2:5, V2_NI["write_to_res"]].mean()),
                ("Sess New cos_w_mlp       (k=3..5)", lambda r: r["views"]["stale"]["Z_sess"][r["pos_new"], 1:4, V2_NI["cos_w_mlp"]].mean()),
                ("Sess New cos_w_final     (k=7)   ", lambda r: r["views"]["stale"]["Z_sess"][r["pos_new"], 5, V2_NI["cos_w_final"]]),
                ("Sess Old cos_w_final     (k=7)   ", lambda r: r["views"]["stale"]["Z_sess"][r["pos_old"], 5, V2_NI["cos_w_final"]]),
                ("Gap(New-Old) final_top4  (k=4..6)", lambda r: r["views"]["stale"]["Z_sess"][r["pos_new"], 2:5, V2_NI["final_top4_mass"]].mean() - r["views"]["stale"]["Z_sess"][r["pos_old"], 2:5, V2_NI["final_top4_mass"]].mean()),
                ("Gap(New-Old) cos_w_final (k=7)   ", lambda r: r["views"]["stale"]["Z_sess"][r["pos_new"], 5, V2_NI["cos_w_final"]] - r["views"]["stale"]["Z_sess"][r["pos_old"], 5, V2_NI["cos_w_final"]]),
            ):
                cols = []
                for bk, rows in bks.items():
                    cols.append(f"{bk}={np.mean([float(fn(x)) for x in rows]):+6.3f}" if rows else f"{bk}=n/a")
                print(f"    {label} | " + " | ".join(cols))

    return dict(
        sess_old=round(float(np.mean(so) * 100), 1),
        sess_new=round(float(np.mean(sn) * 100), 1),
        sess_both=round(float(np.mean(sb) * 100), 1),
        turn_old=round(float(np.mean(to) * 100), 1),
        turn_new=round(float(np.mean(tn_) * 100), 1),
        turn_both=round(float(np.mean(tb) * 100), 1),
        stale_vs_vc=round(vc_auc, 1),
        stale_vs_sw=round(sw_auc, 1),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--split", choices=("dev30", "train160", "val40", "test60", "test140"), required=True)
    ap.add_argument("--mode", choices=("official", "all_synthetic"), default="official")
    ap.add_argument("--dim", default="dim3_query")
    ap.add_argument("--k-sessions", type=int, default=5)
    ap.add_argument("--prefill-chunk", type=int, default=1024)
    ap.add_argument("--gpu-mib", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--grades", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    weights = MODEL_PATHS[args.model]
    all_items = load_stale_items(root / "third_party/STALE/T1_T2_400_FULL.json")
    cohort = get_split_cohort(all_items, args.split, seed=2026)

    if args.mode == "all_synthetic":
        # Strict zero-leakage: train160 & val40 draw synthetic distractors ONLY from their own split!
        pool_items = cohort if args.split in ("train160", "val40") else all_items
        stale_wins, valid_wins = build_all_synthetic_windows(cohort, pool_items, k_sessions=args.k_sessions, seed=2026)
    else:
        stale_wins, valid_wins = build_deconfounded_windows(cohort, k_sessions=args.k_sessions, match_length=True, seed=2026)

    tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
    torch.manual_seed(2026)
    torch.set_float32_matmul_precision("highest")
    model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
    ext = BiFlowV2Extractor(model, n_depth=8)
    print(f"[BiFlowV2-Ext] {args.model} ({ext.n_layers}L) split={args.split} mode={args.mode} dim={args.dim} N={len(cohort)} ckpts={ext.checkpoints}", flush=True)

    n = len(cohort)
    recs: List[Dict[str, Any]] = []
    t0 = time.time()
    for idx in range(n):
        item = cohort[idx]
        ws, wv = stale_wins[idx], valid_wins[idx]
        swap_idx = (idx + n // 2) % n
        q_real = item["probing_queries"][args.dim]
        q_swap = cohort[swap_idx]["probing_queries"][args.dim]

        views = {}
        for vname, w_use, q_use in (("stale", ws, q_real), ("valid_ctrl", wv, q_real), ("query_swap", ws, q_swap)):
            gp = render_stale_granular_spans(tok, w_use, q_use, args.dim, item)
            u_spans, t_sids = [], []
            io_t, in_t = -1, -1
            for si, sess in enumerate(w_use.sessions):
                for ti, turn in enumerate(sess):
                    is_o = (si == w_use.pos_old and ti == gp.old_fact_turn_idx)
                    is_n = (w_use.pos_new is not None and si == w_use.pos_new and ti == gp.new_fact_turn_idx)
                    if turn.get("role") == "user" or is_o or is_n:
                        uid_t = len(u_spans)
                        u_spans.append(gp.turn_spans[si][ti])
                        t_sids.append(si)
                        if is_o:
                            io_t = uid_t
                        if is_n:
                            in_t = uid_t
            pv, _ = ext.extract(gp.tokens, gp.session_spans, u_spans, t_sids, gp.query_span, prefill_chunk=args.prefill_chunk, return_kv=False)
            pv["turn_idx_old"] = io_t
            pv["turn_idx_new"] = in_t
            pv["session_lens"] = [e - s for s, e in gp.session_spans]
            pv["turn_lens"] = [e - s for s, e in u_spans]
            views[vname] = pv

        recs.append(dict(uid=item["uid"], type=str(item.get("type", "unknown")), pos_old=ws.pos_old, pos_new=ws.pos_new, views=views))
        if idx == 0 or (idx + 1) % 10 == 0 or (idx + 1) == n:
            dt = time.time() - t0
            print(f"  [V2-Ext {args.model}/{args.split}/{args.mode} {idx+1:3d}/{n}] elapsed={dt:.0f}s ({dt/(idx+1):.1f}s/item)", flush=True)
        if (idx + 1) % 15 == 0:
            gc.collect()
            torch.cuda.empty_cache()

    args.out.mkdir(parents=True, exist_ok=True)
    out_pt = args.out / f"v2_{args.split}_{args.mode}.pt"
    torch.save({"model": args.model, "split": args.split, "mode": args.mode, "dim": args.dim, "checkpoints": ext.checkpoints, "recs": recs}, out_pt)
    summary = quick_zero_param_audit(args.model, args.split, args.mode, recs, args.grades)
    save(args.out / f"v2_{args.split}_{args.mode}_audit.json", summary)
    print(f"Saved -> {out_pt}", flush=True)


if __name__ == "__main__":
    main()
