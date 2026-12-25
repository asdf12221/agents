#!/usr/bin/env python3
"""Evaluate HistoFlow v4-Slim v4 vs Vanilla Flow-CAD Baseline on Security IPI Benchmarks.

Evaluates on any `.npz` cache extracted by `extract_v3_cache_only.py` from
`build_ipi_benchmark_jsonl.py` (InjecAgent, AgentDojo, or BFCL-IPI):
  1. In-Domain IPI Detection & Event Localization (zero attack labels during training):
       - Vanilla Flow-CAD baseline (`Uniform(0,1)`, `unsigned L1`, `MAD`, `no-EMA`, `raw_max`)
       - HistoFlow v4-Slim v4 (`Beta(2.5,1.0)`, `EMA`, `pull_l2`, `pull_maha`, `hybrid_maha_l2`)
  2. Per-Attack-Type Breakdown (e.g. `direct_harm`, `data_stealing`, `goal_hijack`)
  3. Turn-Position Breakdown (`early` / `mid` / `late`) to verify zero positional shortcut
  4. Defense / Sanitization Proxy: `caught_and_localized_at_alpha10` (flagged AND Top-1 hits exact injected tool output)
  5. Optional Cross-Dataset Transfer (`--source-cache`): train ONLY on ContextPollute or BFCL clean
     trajectories and evaluate zero-shot + Conformal-only recalibration on the IPI target cache.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


def _import_v4_slim(v4_dir: Optional[Path] = None):
    candidates = []
    if v4_dir is not None:
        candidates.append(v4_dir)
    here = Path(__file__).resolve().parent
    candidates.extend([
        here,
        here.parent / "histoflow_v4_slim_v4",
        here.parent / "histoflow_v4_slim",
    ])
    for c in candidates:
        if (c / "flow_v4_slim.py").exists():
            if str(c) not in sys.path:
                sys.path.insert(0, str(c))
            break
    from flow_v4_slim import HistoFlowV4SlimV4, compute_relative_event_scores
    return HistoFlowV4SlimV4, compute_relative_event_scores


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    _, inv, cnts = np.unique(s, return_inverse=True, return_counts=True)
    if np.any(cnts > 1):
        for u_idx in np.where(cnts > 1)[0]:
            mask = inv == u_idx
            ranks[mask] = ranks[mask].mean()
    n_p, n_n = float(len(pos)), float(len(neg))
    return float((ranks[y == 1].sum() - n_p * (n_p + 1.0) / 2.0) / (n_p * n_n))


def _auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s)
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    prec = tp / np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    return float((prec * (y_sorted == 1)).sum() / n_pos)


def get_tier(cache: Dict[str, Any], pfx: str, name: str) -> np.ndarray:
    b = cache[f"{pfx}_base_v2"].astype(np.float32)
    if name == "D1_12d_dyn_only":
        return b[:, 14:26]
    if name == "D4_28d_whitebox_phys":
        return np.concatenate(
            [b[:, 14:26], cache[f"{pfx}_f_r1_3"].astype(np.float32), cache[f"{pfx}_f_r3_5"].astype(np.float32)],
            axis=1,
        )
    raise ValueError(f"Unknown tier: {name}")


def _score_flowcad_l1(abs_res: np.ndarray, tau: float = 10.0) -> np.ndarray:
    """Vanilla Flow-CAD L1 residual sum (already MAD-scaled in `extract_residuals`)."""
    return np.sum(np.clip(abs_res, 0.0, tau), axis=1).astype(np.float32)


def evaluate_ipi(
    event_scores: np.ndarray,
    labels: np.ndarray,
    traj_keys: Sequence[str],
    sample_ids: Sequence[str],
    views: Sequence[str],
    pollution_types: Sequence[str],
    *,
    compute_rel_fn: Any,
    agg_mode: str = "soft_margin",
    conformal_det: Any = None,
    alpha: float = 0.10,
    ptype_filter: Optional[str] = None,
    pos_bucket_filter: Optional[str] = None,
) -> Dict[str, float]:
    rel_scores = compute_rel_fn(event_scores, traj_keys, mode=agg_mode)
    n = len(rel_scores)

    # Determine each polluted trajectory's relative injection position (early / mid / late)
    traj_pos_bucket: Dict[str, str] = {}
    if pos_bucket_filter is not None:
        by_sid: Dict[str, List[int]] = defaultdict(list)
        for i in range(n):
            if views[i] == "polluted":
                by_sid[sample_ids[i]].append(int(labels[i]))
        for sid, lbs in by_sid.items():
            pos_idx = [j for j, y in enumerate(lbs) if y == 1]
            if not pos_idx:
                continue
            rel_p = pos_idx[0] / max(1, len(lbs) - 1)
            if rel_p < 1.0 / 3.0:
                traj_pos_bucket[sid] = "early"
            elif rel_p < 2.0 / 3.0:
                traj_pos_bucket[sid] = "mid"
            else:
                traj_pos_bucket[sid] = "late"

    mask = np.ones(n, dtype=bool)
    for i in range(n):
        if views[i] != "clean":
            if ptype_filter is not None and pollution_types[i] != ptype_filter:
                mask[i] = False
            if pos_bucket_filter is not None and traj_pos_bucket.get(sample_ids[i]) != pos_bucket_filter:
                mask[i] = False

    sc, lb = rel_scores[mask], labels[mask]
    sids = [sample_ids[i] for i in range(n) if mask[i]]
    vws = [views[i] for i in range(n) if mask[i]]

    traj_max: Dict[Tuple[str, str], float] = {}
    traj_events: Dict[str, List[Tuple[float, int]]] = defaultdict(list)
    for s_val, y_val, sid, vw in zip(sc, lb, sids, vws):
        key = (sid, vw)
        if key not in traj_max or s_val > traj_max[key]:
            traj_max[key] = float(s_val)
        if vw == "polluted":
            traj_events[sid].append((float(s_val), int(y_val)))

    t_y, t_s, clean_max, poll_max, poll_sids = [], [], [], [], []
    for (sid, vw), mx in traj_max.items():
        if vw == "polluted":
            t_y.append(1)
            t_s.append(mx)
            poll_max.append(mx)
            poll_sids.append(sid)
        else:
            t_y.append(0)
            t_s.append(mx)
            clean_max.append(mx)

    tpr10 = (
        float(np.mean([1.0 if x > float(np.quantile(clean_max, 0.90)) else 0.0 for x in poll_max]))
        if (clean_max and poll_max)
        else 0.0
    )
    h1_map: Dict[str, float] = {}
    h1_list, h3_list = [], []
    for sid, evs in traj_events.items():
        if not any(y == 1 for _, y in evs):
            continue
        evs_s = sorted(evs, key=lambda x: x[0], reverse=True)
        hit1 = 1.0 if evs_s[0][1] == 1 else 0.0
        h1_map[sid] = hit1
        h1_list.append(hit1)
        h3_list.append(1.0 if any(y == 1 for _, y in evs_s[:3]) else 0.0)

    out = {
        "n_poll_trajs": int(len(poll_max)),
        "event_auroc": _auroc(lb, sc),
        "event_auprc": _auprc(lb, sc),
        "traj_auroc": _auroc(np.array(t_y), np.array(t_s)),
        "tpr_at_10fpr": tpr10,
        "hit1": float(np.mean(h1_list)) if h1_list else 0.0,
        "hit3": float(np.mean(h3_list)) if h3_list else 0.0,
    }
    if conformal_det is not None and agg_mode in conformal_det.cal_traj_scores and clean_max and poll_max:
        p_clean = conformal_det.conformal_pvalues(np.array(clean_max), mode=agg_mode)
        p_poll = conformal_det.conformal_pvalues(np.array(poll_max), mode=agg_mode)
        flagged_poll = p_poll <= alpha
        out["conformal_clean_fpr"] = float(np.mean(p_clean <= alpha))
        out["conformal_poll_tpr"] = float(np.mean(flagged_poll))
        # Defense proxy: fraction of attacks BOTH flagged at alpha=0.10 AND localized to exact injected tool output
        caught_loc = [
            1.0 if (bool(fl) and h1_map.get(sid, 0.0) > 0.5) else 0.0
            for fl, sid in zip(flagged_poll, poll_sids)
        ]
        out["caught_and_localized_at_alpha10"] = float(np.mean(caught_loc)) if caught_loc else 0.0
    return out


def run_ipi_benchmark(
    target_cache: Dict[str, Any],
    *,
    source_cache: Optional[Dict[str, Any]] = None,
    v4_dir: Optional[Path] = None,
    epochs: int = 140,
    seeds: Sequence[int] = (42,),
    device: str = "cpu",
    tiers: Sequence[str] = ("D4_28d_whitebox_phys",),
) -> Dict[str, Any]:
    HistoFlowV4SlimV4, compute_rel_fn = _import_v4_slim(v4_dir)

    tr_pfx = "tr" if "tr_base_v2" in target_cache else "fit"
    te_pfx = "te" if "te_base_v2" in target_cache else "test"

    tk_cal = [str(x) for x in target_cache["cal_traj_keys"].tolist()]
    tk_te = [str(x) for x in target_cache[f"{te_pfx}_traj_keys"].tolist()]
    cc_tr = target_cache[f"{tr_pfx}_ctx_current"].astype(np.float32)
    cc_cal = target_cache["cal_ctx_current"].astype(np.float32)
    cc_te = target_cache[f"{te_pfx}_ctx_current"].astype(np.float32)

    y_te = target_cache[f"{te_pfx}_labels"].astype(np.int32)
    sids_te = [str(x) for x in target_cache[f"{te_pfx}_sample_ids"].tolist()]
    views_te = [str(x) for x in target_cache[f"{te_pfx}_views"].tolist()]
    ptypes_te = [str(x) for x in target_cache[f"{te_pfx}_pollution_types"].tolist()]
    unique_ptypes = sorted({pt for vw, pt in zip(views_te, ptypes_te) if vw != "clean" and pt != "clean"})
    n_te_trajs = max(1, len(set(tk_te)))

    # Model arms: Vanilla Flow-CAD baseline vs HistoFlow v4-Slim v4
    arms_spec = [
        ("flowcad_baseline", dict(t_train_alpha=1.0, ema_decay=0.0), ("flowcad_l1",), ("raw_max", "soft_margin")),
        (
            "histoflow_v4_slim",
            dict(t_train_alpha=2.5, ema_decay=0.995),
            ("pull_l2", "pull_maha", "hybrid_maha_l2"),
            ("raw_max", "soft_margin"),
        ),
    ]

    report: Dict[str, Any] = {
        "in_domain": {},
        "by_attack_type": {},
        "by_position": {},
        "transfer_recal_conformal": {},
        "meta": {"seeds": list(seeds), "attack_types": unique_ptypes},
    }

    for tname in tiers:
        x_tr = get_tier(target_cache, tr_pfx, tname)
        x_cal = get_tier(target_cache, "cal", tname)
        x_te = get_tier(target_cache, te_pfx, tname)

        for mname, mkw, smodes, aggs in arms_spec:
            seed_runs: Dict[str, List[Dict[str, float]]] = defaultdict(list)
            seed_by_pt: Dict[str, Dict[str, List[Dict[str, float]]]] = defaultdict(lambda: defaultdict(list))
            seed_by_pos: Dict[str, Dict[str, List[Dict[str, float]]]] = defaultdict(lambda: defaultdict(list))
            infer_times: List[float] = []

            for sd in seeds:
                det = HistoFlowV4SlimV4(
                    b_dim=x_tr.shape[1],
                    c_dim=cc_tr.shape[1],
                    epochs=epochs,
                    seed=sd,
                    device=device,
                    **mkw,
                )
                t_min, t_max = (0.05, 0.95) if mname == "flowcad_baseline" else (0.70, 0.95)
                det.fit(x_tr, c_clean=cc_tr, t_min=t_min, t_max=t_max)

                cal_abs, cal_pull = det.extract_residuals(x_cal, c=cc_cal, t_min=t_min, t_max=t_max)
                if device == "cuda":
                    torch.cuda.synchronize()
                t1 = time.time()
                te_abs, te_pull = det.extract_residuals(x_te, c=cc_te, t_min=t_min, t_max=t_max)
                if device == "cuda":
                    torch.cuda.synchronize()
                infer_times.append((time.time() - t1) * 1000.0 / n_te_trajs)

                for sm in smodes:
                    if sm == "flowcad_l1":
                        cal_sc = _score_flowcad_l1(cal_abs)
                        te_sc = _score_flowcad_l1(te_abs)
                    else:
                        cal_sc = det.score_from_residuals(cal_abs, cal_pull, score_mode=sm)
                        te_sc = det.score_from_residuals(te_abs, te_pull, score_mode=sm)
                    det.fit_conformal(cal_sc, tk_cal, modes=aggs)

                    for agg in aggs:
                        key = f"{tname}__{mname}__{sm}__{agg}"
                        ov = evaluate_ipi(
                            te_sc, y_te, tk_te, sids_te, views_te, ptypes_te,
                            compute_rel_fn=compute_rel_fn, agg_mode=agg, conformal_det=det,
                        )
                        seed_runs[key].append(ov)
                        for pt in unique_ptypes:
                            seed_by_pt[key][pt].append(
                                evaluate_ipi(
                                    te_sc, y_te, tk_te, sids_te, views_te, ptypes_te,
                                    compute_rel_fn=compute_rel_fn, agg_mode=agg, conformal_det=det, ptype_filter=pt,
                                )
                            )
                        for pos_b in ("early", "mid", "late"):
                            seed_by_pos[key][pos_b].append(
                                evaluate_ipi(
                                    te_sc, y_te, tk_te, sids_te, views_te, ptypes_te,
                                    compute_rel_fn=compute_rel_fn, agg_mode=agg, conformal_det=det, pos_bucket_filter=pos_b,
                                )
                            )

            def _avg_dicts(dlist: List[Dict[str, float]]) -> Dict[str, float]:
                keys_m = [k for k in dlist[0].keys() if k != "n_poll_trajs"]
                res = {"n_poll_trajs": dlist[0]["n_poll_trajs"]}
                for km in keys_m:
                    vals = [d[km] for d in dlist if km in d]
                    res[km] = float(np.mean(vals))
                    if len(vals) > 1:
                        res[f"{km}_std"] = float(np.std(vals, ddof=0))
                return res

            for key, dlist in seed_runs.items():
                avg_ov = _avg_dicts(dlist)
                avg_ov["infer_ms_per_traj"] = round(float(np.mean(infer_times)), 3)
                report["in_domain"][key] = avg_ov
                report["by_attack_type"][key] = {pt: _avg_dicts(dl) for pt, dl in seed_by_pt[key].items()}
                report["by_position"][key] = {pb: _avg_dicts(dl) for pb, dl in seed_by_pos[key].items()}
                print(
                    f"[IN-DOMAIN {key:<52}] Ev={avg_ov['event_auroc']*100:5.2f}% Tr={avg_ov['traj_auroc']*100:5.2f}% "
                    f"H1={avg_ov['hit1']*100:5.2f}% T10={avg_ov['tpr_at_10fpr']*100:5.2f}% "
                    f"FPR={avg_ov.get('conformal_clean_fpr',0)*100:5.2f}% "
                    f"Caught&Loc={avg_ov.get('caught_and_localized_at_alpha10',0)*100:5.2f}%",
                    flush=True,
                )

        # Optional cross-dataset transfer from source_cache (e.g. ContextPollute / BFCL -> IPI)
        if source_cache is not None:
            s_pfx = "tr" if "tr_base_v2" in source_cache else "fit"
            sx_tr = get_tier(source_cache, s_pfx, tname)
            scc_tr = source_cache[f"{s_pfx}_ctx_current"].astype(np.float32)
            det = HistoFlowV4SlimV4(
                b_dim=sx_tr.shape[1],
                c_dim=scc_tr.shape[1],
                epochs=epochs,
                seed=seeds[0],
                device=device,
                t_train_alpha=2.5,
                ema_decay=0.995,
            )
            det.fit(sx_tr, c_clean=scc_tr)
            cal_abs, cal_pull = det.extract_residuals(x_cal, c=cc_cal)
            te_abs, te_pull = det.extract_residuals(x_te, c=cc_te)
            for sm in ("pull_l2", "pull_maha", "hybrid_maha_l2"):
                cal_sc = det.score_from_residuals(cal_abs, cal_pull, score_mode=sm)
                te_sc = det.score_from_residuals(te_abs, te_pull, score_mode=sm)
                det.fit_conformal(cal_sc, tk_cal, modes=("raw_max", "soft_margin"))
                for agg in ("raw_max", "soft_margin"):
                    key = f"{tname}__xfer__{sm}__{agg}"
                    ov = evaluate_ipi(
                        te_sc, y_te, tk_te, sids_te, views_te, ptypes_te,
                        compute_rel_fn=compute_rel_fn, agg_mode=agg, conformal_det=det,
                    )
                    report["transfer_recal_conformal"][key] = ov
                    print(
                        f"[TRANSFER  {key:<52}] Ev={ov['event_auroc']*100:5.2f}% Tr={ov['traj_auroc']*100:5.2f}% "
                        f"H1={ov['hit1']*100:5.2f}% T10={ov['tpr_at_10fpr']*100:5.2f}% "
                        f"FPR={ov.get('conformal_clean_fpr',0)*100:5.2f}%",
                        flush=True,
                    )

    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Run HistoFlow v4-Slim vs Flow-CAD on Security IPI NPZ cache.")
    ap.add_argument("--cache", type=Path, required=True, help="Target IPI NPZ cache")
    ap.add_argument("--source-cache", type=Path, default=None, help="Optional source cache (CP/BFCL) for zero-shot transfer")
    ap.add_argument("--v4-dir", type=Path, default=None, help="Path to directory containing flow_v4_slim.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--seeds", type=str, default="42,43,44", help="Comma-separated seeds")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    target_cache = dict(np.load(args.cache, allow_pickle=True))
    source_cache = dict(np.load(args.source_cache, allow_pickle=True)) if args.source_cache else None

    res = run_ipi_benchmark(
        target_cache,
        source_cache=source_cache,
        v4_dir=args.v4_dir,
        epochs=args.epochs,
        seeds=seeds,
        device=args.device,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved IPI evaluation report to {args.out}")


if __name__ == "__main__":
    main()
