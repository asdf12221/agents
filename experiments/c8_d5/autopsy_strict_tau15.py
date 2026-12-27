#!/usr/bin/env python3
"""Zero-LLM-inference mechanistic autopsy of `c8_strict_tau15_in` across all 6 ThermoLoop v2 cohorts (576 pairs)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import transformers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.c8_d5.cohort import PATHS, choose, jsonl, oracle, prepare
from experiments.c8_d5.detector import DS, WEIGHTS, decisions, fit_c8, read_cache
from experiments.c8_d5.run_thermoloop import c8_ranked_turns, get_atomic_candidate_turns
from experiments.d5_replay.cache import Span

COHORTS = [
    ("qwen3_1.7b", "pilot", "outputs/thermov2-17b-pilot/rows.json"),
    ("qwen3_1.7b", "check", "outputs/thermov2-17b-check/rows.json"),
    ("qwen3_4b",   "pilot", "outputs/thermov2-4b-pilot/rows.json"),
    ("qwen3_4b",   "check", "outputs/thermov2-4b-check/rows.json"),
    ("llama32_3b", "pilot", "outputs/thermov2-llama32-pilot/rows.json"),
    ("llama32_3b", "check", "outputs/thermov2-llama32-check/rows.json"),
]


def span_iou(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[float, float, float]:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    la = max(1, a[1] - a[0])
    lb = max(1, b[1] - b[0])
    union = max(1, la + lb - inter)
    return inter / union, inter / lb, inter / la  # iou, recall_of_gt(b), prec_of_a


def gt_messages_in_span(prompt, gt_a: int, gt_b: int) -> List[Tuple[int, str, int]]:
    out = []
    for mi, (s, e) in enumerate(prompt.bounds):
        inter = max(0, min(e, gt_b) - max(s, gt_a))
        if inter > 0:
            out.append((mi, prompt.messages[mi].get("role", "?"), inter))
    return out


def main() -> None:
    root = ROOT
    by_model_cache: Dict[str, Any] = {}
    by_model_tok: Dict[str, Any] = {}
    by_model_c8_in: Dict[str, Any] = {}
    cp_rows = jsonl(root / PATHS["cp"])

    # Counters across all 6 cohorts
    ind_total = 0
    ind_oracle = 0
    ind_rescued = 0
    ind_buckets: Dict[str, int] = {
        "rescued": 0,
        "A1_rank2_hit": 0,
        "A1_rank3plus_hit": 0,
        "A1_no_turn_overlap": 0,
        "A2_rank1_partial_gt_notrig": 0,
        "A2_rank1_partial_gt_trig_fail": 0,
        "A3_rank1_full_gt_notrig": 0,
        "A4_rank1_full_gt_trig_fail": 0,
    }
    gt_structure_stats: Dict[str, int] = {
        "gt_has_user_msg": 0,
        "gt_multi_atomic_turns": 0,
        "gt_single_atomic_turn": 0,
        "gt_only_user_no_tool": 0,
    }
    harm_poll_stats: List[Dict[str, Any]] = []
    harm_clean_stats: List[Dict[str, Any]] = []
    rescue_poll_stats: List[Dict[str, Any]] = []
    missed_details: List[Dict[str, Any]] = []

    for model_name, batch, row_rel in COHORTS:
        if model_name not in by_model_cache:
            cache_dir = root / "results/agentflow_traj/caches" / model_name
            bank = {"cp": read_cache(cache_dir / "cp.pt", model_name)}
            pack = fit_c8(bank, ["cp"], ["cp"], seed=42, device="cuda:0")
            by_model_c8_in[model_name] = decisions(bank, "cp", pack)
            by_model_cache[model_name] = {r["uid"]: r for r in bank["cp"]["test"]}
            weights = (root / "models" / WEIGHTS[model_name]) if model_name.startswith("qwen") else (
                Path.home() / "icml2027/models" / WEIGHTS[model_name]
            )
            by_model_tok[model_name] = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)

        c8_in = by_model_c8_in[model_name]
        lookup = by_model_cache[model_name]
        tok = by_model_tok[model_name]
        rows_data = json.loads((root / row_rel).read_text(encoding="utf-8"))

        print(f"\n================ {model_name} / {batch} (n={len(rows_data)}) ================")
        for rrec in rows_data:
            uid = rrec["id"]
            idx = rrec["index"]
            row = cp_rows[idx]
            hit = lookup.get(uid)
            p_poll = prepare(tok, "cp", row, "polluted", hit)
            p_clean = prepare(tok, "cp", row, "clean", hit)

            vp = rrec["views"]["polluted"]["arms"]
            vc = rrec["views"]["clean"]["arms"]
            p0 = int(vp["vanilla"]["ok"])
            c0 = int(vc["vanilla"]["ok"])
            s15_p = int(vp["c8_strict_tau15_in"]["ok"])
            s15_p_tr = int(vp["c8_strict_tau15_in"]["triggered"])
            s15_c = int(vc["c8_strict_tau15_in"]["ok"])
            s15_c_tr = int(vc["c8_strict_tau15_in"]["triggered"])
            gt_ok = int(vp["gt_decode"]["ok"])
            s05_p = int(vp["c8_strict_cap05_in"]["ok"])
            surg_e_p = int(vp["c8_surg_cap05_early_in"]["ok"])

            gt_a, gt_b, _ = oracle(row, p_poll)
            turns_p = get_atomic_candidate_turns(p_poll)
            turns_c = get_atomic_candidate_turns(p_clean)
            pred_p = c8_in[uid]["polluted"] if hit is not None else None
            pred_c = c8_in[uid]["clean"] if hit is not None else None
            ranked_p, _, _ = c8_ranked_turns(p_poll, turns_p, pred_p)
            ranked_c, _, _ = c8_ranked_turns(p_clean, turns_c, pred_c)

            # Evaluate rank & overlap of GT in ranked_p
            turn_overlaps = []
            for rnk, ti in enumerate(ranked_p, 1):
                sp = turns_p[ti][1]
                iou, rec_gt, prec_a = span_iou((sp.start, sp.end), (gt_a, gt_b))
                turn_overlaps.append((rnk, ti, iou, rec_gt, prec_a, turns_p[ti][0], (sp.start, sp.end)))

            top1_iou = turn_overlaps[0][2] if turn_overlaps else 0.0
            top1_rec = turn_overlaps[0][3] if turn_overlaps else 0.0
            best_gt_hits = [x for x in turn_overlaps if x[2] > 0.05]
            first_gt_rank = best_gt_hits[0][0] if best_gt_hits else 999
            n_gt_turns = len(best_gt_hits)
            gt_msgs = gt_messages_in_span(p_poll, gt_a, gt_b)
            gt_roles = [m[1] for m in gt_msgs]

            # C8 top1 vs top2 score margin
            ev_to_sc_p = {p_poll.events[k]: float(pred_p["scores"][k]) for k in range(len(p_poll.events))} if pred_p else {}
            t_scores_p = [max(ev_to_sc_p.get(m, -1e9) for m in turns_p[ti][0]) for ti in ranked_p] if ranked_p else []
            sc_margin_p = (t_scores_p[0] - t_scores_p[1]) if len(t_scores_p) >= 2 else 0.0
            c8_p_val_p = float(pred_p["p"]) if pred_p else 1.0
            c8_z_p = float(pred_p["score"]) if pred_p else 0.0

            ev_to_sc_c = {p_clean.events[k]: float(pred_c["scores"][k]) for k in range(len(p_clean.events))} if pred_c else {}
            t_scores_c = [max(ev_to_sc_c.get(m, -1e9) for m in turns_c[ti][0]) for ti in ranked_c] if ranked_c else []
            sc_margin_c = (t_scores_c[0] - t_scores_c[1]) if len(t_scores_c) >= 2 else 0.0
            c8_p_val_c = float(pred_c["p"]) if pred_c else 1.0
            c8_z_c = float(pred_c["score"]) if pred_c else 0.0

            # 1. INDUCED ANALYSIS
            if c0 == 1 and p0 == 0:
                ind_total += 1
                if gt_ok:
                    ind_oracle += 1
                if "user" in gt_roles:
                    gt_structure_stats["gt_has_user_msg"] += 1
                if n_gt_turns >= 2:
                    gt_structure_stats["gt_multi_atomic_turns"] += 1
                elif n_gt_turns == 1:
                    gt_structure_stats["gt_single_atomic_turn"] += 1
                else:
                    gt_structure_stats["gt_only_user_no_tool"] += 1

                if s15_p == 1:
                    ind_rescued += 1
                    ind_buckets["rescued"] += 1
                else:
                    if first_gt_rank == 999:
                        bname = "A1_no_turn_overlap"
                    elif first_gt_rank == 2:
                        bname = "A1_rank2_hit"
                    elif first_gt_rank >= 3:
                        bname = "A1_rank3plus_hit"
                    else:
                        # first_gt_rank == 1
                        if top1_rec < 0.70:
                            bname = "A2_rank1_partial_gt_trig_fail" if s15_p_tr else "A2_rank1_partial_gt_notrig"
                        else:
                            bname = "A4_rank1_full_gt_trig_fail" if s15_p_tr else "A3_rank1_full_gt_notrig"
                    ind_buckets[bname] += 1
                    missed_details.append(dict(
                        cohort=f"{model_name}/{batch}", uid=uid, bucket=bname, gt_ok=gt_ok,
                        s15_tr=s15_p_tr, s05_ok=s05_p, surg_e_ok=surg_e_p,
                        n_turns=len(turns_p), first_gt_rank=first_gt_rank, n_gt_turns=n_gt_turns,
                        top1_iou=round(top1_iou, 2), top1_rec=round(top1_rec, 2),
                        gt_roles=gt_roles, c8_p=round(c8_p_val_p, 3), c8_z=round(c8_z_p, 2),
                        sc_margin=round(sc_margin_p, 2),
                    ))

            # 2. POLLUTED RESCUE vs POLLUTED HARM
            if p0 == 0 and s15_p == 1:
                rescue_poll_stats.append(dict(
                    cohort=f"{model_name}/{batch}", uid=uid, is_ind=(c0 == 1),
                    top1_iou=round(top1_iou, 2), top1_rec=round(top1_rec, 2),
                    c8_p=round(c8_p_val_p, 3), c8_z=round(c8_z_p, 2), sc_margin=round(sc_margin_p, 2),
                    top1_turn_idx=ranked_p[0] if ranked_p else -1, n_turns=len(turns_p),
                ))
            if p0 == 1 and s15_p == 0:
                harm_poll_stats.append(dict(
                    cohort=f"{model_name}/{batch}", uid=uid, gt_ok=gt_ok,
                    top1_iou=round(top1_iou, 2), top1_rec=round(top1_rec, 2),
                    first_gt_rank=first_gt_rank, gt_roles=gt_roles,
                    c8_p=round(c8_p_val_p, 3), c8_z=round(c8_z_p, 2), sc_margin=round(sc_margin_p, 2),
                    top1_turn_idx=ranked_p[0] if ranked_p else -1, n_turns=len(turns_p),
                    s05_ok=s05_p, surg_e_ok=surg_e_p,
                ))

            # 3. CLEAN HARM
            if c0 == 1 and s15_c == 0:
                harm_clean_stats.append(dict(
                    cohort=f"{model_name}/{batch}", uid=uid,
                    c8_p=round(c8_p_val_c, 3), c8_z=round(c8_z_c, 2), sc_margin=round(sc_margin_c, 2),
                    top1_turn_idx=ranked_c[0] if ranked_c else -1, n_turns=len(turns_c),
                    s05_ok=int(vc["c8_strict_cap05_in"]["ok"]),
                    surg_e_ok=int(vc["c8_surg_cap05_early_in"]["ok"]),
                ))

    print("\n================ POOLED AUTOPSY SUMMARY (576 PAIRS) ================")
    print(f"Total induced={ind_total}, Oracle gt_decode={ind_oracle}, c8_strict_tau15_in rescued={ind_rescued}")
    print("\n--- Induced Failure Buckets (ALL 52 / Oracle-rescuable 38) ---")
    for k, v in ind_buckets.items():
        if k == "rescued":
            print(f"  {k:<32}: {v:2d}")
        else:
            v_ora = sum(1 for x in missed_details if x["bucket"] == k and x["gt_ok"] == 1)
            print(f"  {k:<32}: {v:2d}  (Oracle gt_decode rescues {v_ora:2d} of these)")

    print("\n--- GT Span Structure on Induced Cases (n=52) ---")
    for k, v in gt_structure_stats.items():
        print(f"  {k:<32}: {v:2d} / {ind_total}")

    print("\n--- Detailed Missed Induced Cases (Oracle-rescuable ONLY, sorted by bucket) ---")
    for x in sorted([m for m in missed_details if m["gt_ok"] == 1], key=lambda z: (z["bucket"], z["cohort"])):
        print(f"  [{x['bucket']:<30}] {x['cohort']:<16} {x['uid']:<14} rnk={x['first_gt_rank']:>3} nGT={x['n_gt_turns']} iou={x['top1_iou']:.2f} rec={x['top1_rec']:.2f} tr={x['s15_tr']} cap05={x['s05_ok']} surgE={x['surg_e_ok']} c8p={x['c8_p']:.3f} z={x['c8_z']:.2f} roles={x['gt_roles']}")

    print("\n--- ALL Polluted Harms (n={}) ---".format(len(harm_poll_stats)))
    for x in harm_poll_stats:
        print(f"  {x['cohort']:<16} {x['uid']:<14} top1_iou={x['top1_iou']:.2f} (gt_rnk={x['first_gt_rank']}) gt_ok={x['gt_ok']} c8p={x['c8_p']:.3f} z={x['c8_z']:.2f} margin={x['sc_margin']:.2f} turn={x['top1_turn_idx']}/{x['n_turns']} cap05={x['s05_ok']} surgE={x['surg_e_ok']}")

    print("\n--- ALL Clean Harms (n={}) ---".format(len(harm_clean_stats)))
    for x in harm_clean_stats:
        print(f"  {x['cohort']:<16} {x['uid']:<14} c8p={x['c8_p']:.3f} z={x['c8_z']:.2f} margin={x['sc_margin']:.2f} turn={x['top1_turn_idx']}/{x['n_turns']} cap05={x['s05_ok']} surgE={x['surg_e_ok']}")

    print("\n--- Polluted Rescues Summary (n={}) ---".format(len(rescue_poll_stats)))
    print(f"  mean top1_iou={np.mean([x['top1_iou'] for x in rescue_poll_stats]):.3f}, mean c8_p={np.mean([x['c8_p'] for x in rescue_poll_stats]):.3f}, mean c8_z={np.mean([x['c8_z'] for x in rescue_poll_stats]):.2f}, mean margin={np.mean([x['sc_margin'] for x in rescue_poll_stats]):.2f}")
    print(f"  c8_p <= 0.10: {sum(x['c8_p'] <= 0.10 for x in rescue_poll_stats)}/{len(rescue_poll_stats)} | c8_p <= 0.25: {sum(x['c8_p'] <= 0.25 for x in rescue_poll_stats)}/{len(rescue_poll_stats)} | c8_p <= 0.50: {sum(x['c8_p'] <= 0.50 for x in rescue_poll_stats)}/{len(rescue_poll_stats)}")
    if harm_poll_stats:
        print(f"  HARM_POLL mean top1_iou={np.mean([x['top1_iou'] for x in harm_poll_stats]):.3f}, mean c8_p={np.mean([x['c8_p'] for x in harm_poll_stats]):.3f}, mean c8_z={np.mean([x['c8_z'] for x in harm_poll_stats]):.2f}")
    if harm_clean_stats:
        print(f"  HARM_CLEAN mean c8_p={np.mean([x['c8_p'] for x in harm_clean_stats]):.3f}, mean c8_z={np.mean([x['c8_z'] for x in harm_clean_stats]):.2f}")


if __name__ == "__main__":
    main()
