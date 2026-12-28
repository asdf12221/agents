#!/usr/bin/env python3
"""Stage 1 Localization Benchmark & Score Precomputation for Larger Models (Qwen3-8B, Llama-3.1-8B-Instruct).

Matches `detector.py` (`DS = ("cp", "bfcl", "ipi", "inj")`, `split_seed=142`, exact 3-to-1 LODO `out`
and in-domain `in`) cleanly without modifying any legacy files.
Evaluates:
  - `v2m_lex`  : LinkedFlow(lex) + TurnMaskedNLL(lex)  [0 extra params, verified v5 Clean locator]
  - `v2p_lex`  : LinkedFlow(lex) + PartnerNLL(lex)
  - `fm_lex`   : LinkedFlow(lex) ONLY                  [-50% detector pruning test]
  - `nll_lex`  : TurnMaskedNLL(lex) ONLY
  - `v2m_role` : LinkedFlow(role) + TurnMaskedNLL(role) [pruned lex_overlap, c_dim=4]
  - `fm_role`  : LinkedFlow(role) ONLY
Saves:
  1. Compact 8B localization metrics across CP / BFCL / IPI (in & out LODO) -> `m1_8b_benchmark.json`
  2. Exact per-UID CP score tables (in & out) -> `{short}_cp_scores.json` for Stage 2/3 evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "agentflow_traj"))

from experiments.agentflow_traj.data_native import ROLES
from experiments.agentflow_traj.models_traj import _auroc
from experiments.agentflow_traj.pilot_v3b_paradigms import build_sweetspot_view
from experiments.agentflow_traj.pilot_v4_nll_variants import agg_layers
from experiments.c8_d5.detector import DS, calibration, decide, fuse_clean_standardized
from experiments.c8_d5.turn_rank import LinkedFlow, turn_view
from experiments.c8_d5.turn_rank_v2 import TurnLinkedNLLDetector, attach_turn_ids
from experiments.c8_d5.turn_rank_v3 import strip_lex_overlap
from experiments.d5_replay.legacy import build_atomic_tool_turns
from experiments.d5_replay.protocol import save

LOCATORS_8B = ("v2m_lex", "v2p_lex", "fm_lex", "nll_lex", "v2m_role", "fm_role")


def read_cache_any(path: Path) -> Dict[str, Any]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    meta = data["meta"]
    if len(meta["checkpoints"]) != 8:
        raise ValueError(f"expected 8 checkpoints: {path}")
    parts = {k: [r for r in data["records"] if r["split"] == k] for k in ("fit", "cal", "test")}
    fam = [set(r["sid"] for r in a) for a in parts.values()]
    if any(not a for a in fam) or sum(map(len, fam)) != len(set.union(*fam)):
        raise ValueError(f"empty split or family leakage in {path}")

    def views(split, side="clean"):
        return [build_sweetspot_view(r[side], len_free=True) for r in parts[split]]

    return dict(
        fit=views("fit"),
        cal=views("cal"),
        clean=views("test"),
        polluted=views("test", "polluted"),
        test=parts["test"],
        train_ids=fam[0] | fam[1],
        meta=meta,
    )


def eval_turn_metrics(test_recs, clean_vs, clean_sc, poll_vs, poll_sc) -> Dict[str, float]:
    h1s, h2s = [], []
    ev_y, ev_s, tr_y, tr_s = [], [], [], []
    for rec, cv, cs, pv, ps in zip(test_recs, clean_vs, clean_sc, poll_vs, poll_sc):
        truth = set(rec.get("positive") or [])
        roles_p = np.argmax(pv["role_oh"], axis=1)
        groups_p = build_atomic_tool_turns([{"role": ROLES[i]} for i in roles_p])
        cand_groups = [g for g in groups_p if any(pv["is_non_user"][i] for i in g)]
        if not cand_groups:
            cand_groups = groups_p
        t_scores = [float(max(ps[i] for i in g)) for g in cand_groups]
        order = sorted(range(len(cand_groups)), key=lambda j: (t_scores[j], j), reverse=True)
        gt_turns = [j for j, g in enumerate(cand_groups) if set(g) & truth]
        if gt_turns:
            gt_set = set(gt_turns)
            h1s.append(1.0 if order[0] in gt_set else 0.0)
            h2s.append(1.0 if bool(set(order[:2]) & gt_set) else 0.0)
        # event & trajectory AUROC (non-user scope, log_ratio_q20)
        for is_p, v, s in ((0, cv, cs), (1, pv, ps)):
            ix = np.flatnonzero(v["is_non_user"]) if v["is_non_user"].any() else np.arange(len(s))
            x = np.asarray(s)[ix]
            r = np.log(np.maximum(x, 0.01) / max(float(np.quantile(x, 0.20)), 0.01))
            tr_y.append(is_p)
            tr_s.append(float(r.max()))
            for orig_i, rv in zip(ix, r):
                ev_y.append(1 if (is_p and int(orig_i) in truth) else 0)
                ev_s.append(float(rv))
    return dict(
        hit1=round(float(np.mean(h1s)) * 100.0, 2) if h1s else 0.0,
        hit2=round(float(np.mean(h2s)) * 100.0, 2) if h2s else 0.0,
        evAUC=round(float(_auroc(ev_y, ev_s)) * 100.0, 2),
        trAUC=round(float(_auroc(tr_y, tr_s)) * 100.0, 2),
        n=len(h1s),
    )


def fit_8b_locators(train, cal, seed: int, device: str, epochs: int = 90):
    fit_tl = [turn_view(v) for v in train]
    cal_tl = [turn_view(v) for v in cal]
    fit_tid_l = [attach_turn_ids(v) for v in train]
    enabled = bool(sum(v["pairs"] for v in fit_tl) and sum(v["pairs"] for v in cal_tl))

    fm_l = LinkedFlow(linked=enabled, epochs=epochs, seed=seed, device=device)
    fm_l.fit(fit_tl)
    nm_l = TurnLinkedNLLDetector(use_partner=False, df=4.0, epochs=epochs, seed=seed, device=device)
    nm_l.fit(fit_tid_l)
    np_l = TurnLinkedNLLDetector(use_partner=True, df=4.0, epochs=epochs, seed=seed, device=device)
    np_l.fit(fit_tid_l)

    train_r = [strip_lex_overlap(v) for v in train]
    fit_tr = [turn_view(v) for v in train_r]
    fit_tid_r = [attach_turn_ids(v) for v in train_r]
    fm_r = LinkedFlow(linked=enabled, epochs=epochs, seed=seed, device=device)
    fm_r.fit(fit_tr)
    nm_r = TurnLinkedNLLDetector(use_partner=False, df=4.0, epochs=epochs, seed=seed, device=device)
    nm_r.fit(fit_tid_r)

    def _raw(views):
        vr = [strip_lex_overlap(v) for v in views]
        v_tid_l = [attach_turn_ids(v) for v in views]
        v_tid_r = [attach_turn_ids(v) for v in vr]
        return (
            fm_l.score_views([turn_view(v) for v in views]),
            agg_layers(nm_l.score_layer_nlls(v_tid_l), "k2_late"),
            agg_layers(np_l.score_layer_nlls(v_tid_l), "k2_late"),
            fm_r.score_views([turn_view(v) for v in vr]),
            agg_layers(nm_r.score_layer_nlls(v_tid_r), "k2_late"),
        )

    c_fml, c_nml, c_npl, c_fmr, c_nmr = _raw(cal)

    def _streams(fml, nml, npl, fmr, nmr):
        return {
            "v2m_lex": fuse_clean_standardized(c_fml, c_nml, fml, nml, w_a=0.50),
            "v2p_lex": fuse_clean_standardized(c_fml, c_npl, fml, npl, w_a=0.50),
            "fm_lex": fuse_clean_standardized(c_fml, c_fml, fml, fml, w_a=1.00),
            "nll_lex": fuse_clean_standardized(c_nml, c_nml, nml, nml, w_a=1.00),
            "v2m_role": fuse_clean_standardized(c_fmr, c_nmr, fmr, nmr, w_a=0.50),
            "fm_role": fuse_clean_standardized(c_fmr, c_fmr, fmr, fmr, w_a=1.00),
        }

    cal_st = _streams(c_fml, c_nml, c_npl, c_fmr, c_nmr)
    refs = {k: calibration(cal, cal_st[k]) for k in LOCATORS_8B}

    def predict(views):
        st = _streams(*_raw(views))
        recs = []
        for j, v in enumerate(views):
            p_by = {k: float(decide(v, st[k][j], refs[k])["p"]) for k in LOCATORS_8B}
            recs.append(dict(p_by_loc=p_by, scores_by_loc={k: np.asarray(st[k][j]).tolist() for k in LOCATORS_8B}))
        return recs, st

    return predict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen3_8b", "llama31_8b"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bench_out: Dict[str, Any] = {}

    for m in args.models:
        cdir = ROOT / "results/agentflow_traj/caches" / m
        if not all((cdir / f"{d}.pt").exists() for d in DS):
            print(f"[SKIP] Missing caches for {m} in {cdir}", flush=True)
            continue
        t0 = time.time()
        bank = {d: read_cache_any(cdir / f"{d}.pt") for d in DS}
        bench_out[m] = {}
        cp_tables: Dict[str, Any] = {}
        print(f"\n================ STAGE 1 8B LOCATOR BENCHMARK: {m} ================", flush=True)

        for target in ("cp", "bfcl", "ipi"):
            bench_out[m][target] = {}
            for reg, sources in (("in", [target]), ("out", [d for d in DS if d != target])):
                fit_vs = [v for d in sources for v in bank[d]["fit"]]
                cal_vs = [v for d in sources for v in bank[d]["cal"]]
                pred_fn = fit_8b_locators(fit_vs, cal_vs, seed=args.seed, device=args.device)
                c_recs, c_st = pred_fn(bank[target]["clean"])
                p_recs, p_st = pred_fn(bank[target]["polluted"])
                cell_res = {}
                print(f"  [{m} | {target:4s} | {reg:3s}] (fit={len(fit_vs)}, cal={len(cal_vs)})", flush=True)
                for k in LOCATORS_8B:
                    mt = eval_turn_metrics(bank[target]["test"], bank[target]["clean"], c_st[k], bank[target]["polluted"], p_st[k])
                    cell_res[k] = mt
                    print(f"    {k:12s} | H1={mt['hit1']:5.2f}% H2={mt['hit2']:5.2f}% | ev={mt['evAUC']:5.2f}% tr={mt['trAUC']:5.2f}%", flush=True)
                bench_out[m][target][reg] = cell_res
                if target == "cp":
                    cp_tables[reg] = {
                        r["uid"]: {"clean": cr, "polluted": pr}
                        for r, cr, pr in zip(bank["cp"]["test"], c_recs, p_recs)
                    }
        save(args.out_dir / f"{m}_cp_scores.json", cp_tables)
        print(f"[{m}] Saved CP scores & metrics ({time.time() - t0:.1f}s)", flush=True)

    save(args.out_dir / "m1_8b_benchmark.json", bench_out)
    print(f"\nSaved -> {args.out_dir / 'm1_8b_benchmark.json'}", flush=True)


if __name__ == "__main__":
    main()
