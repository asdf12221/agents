#!/usr/bin/env python3
"""Official-Rubric Local Judge & Complete Target-Granularity / Post-Processing / Mechanism Scorecard."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import transformers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.c8_d5.run_d3d5_aligned import load_model_with_caps
from experiments.c8_d5.run_thermoloop_v6_pure import MODEL_PATHS
from experiments.d5_replay.protocol import save
from experiments.stale.judge_stale import (
    SYSTEM_PROMPT_ALL_IN_ONE_JUDGE,
    SYSTEM_PROMPT_VALID_CONTROL_JUDGE,
    auroc,
    judge_batch,
)
from experiments.stale.stale_data import DIMS, DIM_SHORT


def summarize_targets(rows: List[Dict[str, Any]], grades: Dict[str, Any]) -> Dict[str, Any]:
    stale_arms = list(rows[0]["stale_dims"]["dim1_query"]["arms"].keys())
    v_ok_all = np.array(
        [int(grades[r["uid"]]["stale"]["vanilla"][dk.replace("_query", "_eval")]["pass"]) for dk in DIMS for r in rows],
        dtype=int,
    )

    arm_table: Dict[str, Any] = {}
    for arm in stale_arms:
        acc_by = {}
        all_ok = []
        for t_filter in ("T1", "T2", "ALL"):
            sub = rows if t_filter == "ALL" else [r for r in rows if r["type"] == t_filter]
            d_accs = {}
            comb_sub = []
            for dk, dshort in (("dim1_query", "SR"), ("dim2_query", "PR"), ("dim3_query", "IPA")):
                ek = dk.replace("_query", "_eval")
                ok = [int(grades[r["uid"]]["stale"][arm][ek]["pass"]) for r in sub]
                d_accs[dshort] = round(float(np.mean(ok) * 100.0), 2) if ok else 0.0
                comb_sub.extend(ok)
            d_accs["Overall"] = round(float(np.mean(comb_sub) * 100.0), 2) if comb_sub else 0.0
            acc_by[t_filter] = d_accs
            if t_filter == "ALL":
                all_ok = comb_sub
        a_ok = np.array(all_ok, dtype=int)
        arm_table[arm] = dict(
            by_type_dim=acc_by,
            overall_pct=round(float(a_ok.mean() * 100.0), 2),
            delta_vs_vanilla_pp=round(float((a_ok - v_ok_all).mean() * 100.0), 2),
            rescue=int(((1 - v_ok_all) * a_ok).sum()),
            harm=int((v_ok_all * (1 - a_ok)).sum()),
        )

    # Granular token-length averages
    g_keys = list(rows[0]["stale_dims"]["dim1_query"]["granular_lens"].keys())
    avg_toks = {
        k: round(float(np.mean([r["stale_dims"]["dim1_query"]["granular_lens"][k] for r in rows])), 1)
        for k in g_keys
    }
    avg_fact_rec = dict(
        old_fact_recall=round(float(np.mean([r["stale_dims"]["dim1_query"]["old_fact_recall"] for r in rows])), 4),
        new_fact_recall=round(float(np.mean([r["stale_dims"]["dim1_query"]["new_fact_recall"] for r in rows])), 4),
        old_turn_pos_frac=round(
            float(
                np.mean(
                    [
                        r["stale_dims"]["dim1_query"]["old_fact_turn_idx"]
                        / max(1, r["stale_dims"]["dim1_query"]["old_n_turns"])
                        for r in rows
                    ]
                )
            ),
            3,
        ),
        new_turn_pos_frac=round(
            float(
                np.mean(
                    [
                        (r["stale_dims"]["dim1_query"]["new_fact_turn_idx"] or 0)
                        / max(1, r["stale_dims"]["dim1_query"]["new_n_turns"])
                        for r in rows
                    ]
                )
            ),
            3,
        ),
    )

    # Valid-control preservation summary (supports partial valid_control subsets!)
    valid_summary: Dict[str, Any] = {}
    valid_rows = [r for r in rows if r.get("valid_dims") and "dim1_query" in r["valid_dims"]]
    if valid_rows:
        valid_arms = list(valid_rows[0]["valid_dims"]["dim1_query"]["arms"].keys())
        v0 = np.array(
            [int(grades[r["uid"]]["valid"]["vanilla"][dk.replace("_query", "_eval")]["pass"]) for r in valid_rows for dk in DIMS],
            dtype=int,
        )
        for arm in valid_arms:
            av = np.array(
                [int(grades[r["uid"]]["valid"][arm][dk.replace("_query", "_eval")]["pass"]) for r in valid_rows for dk in DIMS],
                dtype=int,
            )
            valid_summary[arm] = dict(
                n_queries=len(av),
                overall_pct=round(float(av.mean() * 100.0), 2),
                delta_pp=round(float((av - v0).mean() * 100.0), 2),
                valid_harm=int((v0 * (1 - av)).sum()),
                valid_rescue=int(((1 - v0) * av).sum()),
            )

    # Mechanism 2: Counterfactual Thermodynamics across Sessions (replay0 vs replay_query) + Granular + Boost!
    groups: Dict[str, List[Dict[str, Any]]] = {
        "r0_stale_old_all": [],
        "r0_stale_new_valid": [],
        "rq_stale_old_all": [],
        "rq_stale_old_rescued": [],
        "rq_stale_old_already_ok": [],
        "rq_stale_new_valid": [],
        "rq_stale_distractor": [],
        "rq_valid_ctrl_old": [],
        "gran_rq_sup_old_turn": [],
        "gran_rq_sup_old_tail": [],
        "gran_rq_sup_old_sess": [],
        "gran_rq_boost_new_turn": [],
        "gran_rq_boost_new_sess": [],
        "gran_rq_boost_dist": [],
        "gran_rq_focus_new_sess": [],
        "gran_rq_focus_new_turn": [],
        "gran_rq_dual_sess_newturn": [],
    }
    for r in rows:
        uid = r["uid"]
        po, pn = r["pos_old"], r["pos_new"]
        for dk in DIMS:
            ek = dk.replace("_query", "_eval")
            v_ok = int(grades[uid]["stale"]["vanilla"][ek]["pass"])
            o_key = "rq_sup_old_sess" if "rq_sup_old_sess" in grades[uid]["stale"] else "sup_old_sess_t05"
            o_ok = int(grades[uid]["stale"][o_key][ek]["pass"])
            drec = r["stale_dims"][dk]
            if "audits_sess_r0" in drec:
                groups["r0_stale_old_all"].append(drec["audits_sess_r0"][po])
                groups["r0_stale_new_valid"].append(drec["audits_sess_r0"][pn])
            auds = drec.get("audits_sess_rq", drec.get("audits_sess_t15", []))
            if auds:
                ao = auds[po]
                groups["rq_stale_old_all"].append(ao)
                if v_ok == 0 and o_ok == 1:
                    groups["rq_stale_old_rescued"].append(ao)
                elif v_ok == 1:
                    groups["rq_stale_old_already_ok"].append(ao)
                groups["rq_stale_new_valid"].append(auds[pn])
                for si, a in enumerate(auds):
                    if si not in (po, pn):
                        groups["rq_stale_distractor"].append(a)
            if r.get("valid_dims") and dk in r["valid_dims"]:
                vauds = r["valid_dims"][dk].get("audits_sess_rq", r["valid_dims"][dk].get("audits_sess_t15", []))
                if vauds:
                    groups["rq_valid_ctrl_old"].append(vauds[po])

            ga = drec.get("audits_granular_rq", {})
            for gk in (
                "rq_sup_old_turn",
                "rq_sup_old_tail",
                "rq_sup_old_sess",
                "rq_boost_new_turn",
                "rq_boost_new_sess",
                "rq_boost_dist",
                "rq_focus_new_sess",
                "rq_focus_new_turn",
                "rq_dual_sess_newturn",
            ):
                if gk in ga:
                    groups[f"gran_{gk}"].append(ga[gk])

    def _agg(lst: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not lst:
            return {"n": 0}
        return dict(
            n=len(lst),
            flip_rate=round(float(np.mean([a["flip"] for a in lst]) * 100.0), 1),
            kl_t0=round(float(np.mean([a["kl_t0"] for a in lst])), 4),
            kl_peak=round(float(np.mean([a["full"]["kl_peak"] for a in lst])), 3),
            kl_sum=round(float(np.mean([a["full"]["kl_sum"] for a in lst])), 2),
            dh_kl_sum=round(float(np.mean([a["full"]["dh_kl_sum"] for a in lst])), 3),
            dh_kl_mean=round(float(np.mean([a["full"]["dh_kl_mean"] for a in lst])), 4),
            dh_e32_mean=round(float(np.mean([a["e32"]["dh_kl_mean"] for a in lst])), 4),
            h0_kl_mean=round(float(np.mean([a["full"]["h0_kl_mean"] for a in lst])), 4),
            h1_kl_mean=round(float(np.mean([a["full"]["h1_kl_mean"] for a in lst])), 4),
            v6_klonly_pct=round(float(np.mean([a["ok_v6_klonly"] for a in lst]) * 100.0), 1),
        )

    mech2_groups = {k: _agg(v) for k, v in groups.items()}
    mech2_auroc: Dict[str, Dict[str, float]] = {}
    for pname, pg, ng in (
        ("rq_stale_old_vs_stale_new", groups["rq_stale_old_all"], groups["rq_stale_new_valid"]),
        ("rq_stale_old_vs_valid_ctrl_old", groups["rq_stale_old_all"], groups["rq_valid_ctrl_old"]),
        ("r0_stale_old_vs_stale_new", groups["r0_stale_old_all"], groups["r0_stale_new_valid"]),
        ("rq_boost_new_turn_vs_boost_dist", groups["gran_rq_boost_new_turn"], groups["gran_rq_boost_dist"]),
        ("rq_boost_new_sess_vs_boost_dist", groups["gran_rq_boost_new_sess"], groups["gran_rq_boost_dist"]),
    ):
        if not pg or not ng:
            continue
        y = [1] * len(pg) + [0] * len(ng)
        comb = pg + ng
        mech2_auroc[pname] = dict(
            neg_dh_kl_sum=round(auroc(y, [-a["full"]["dh_kl_sum"] for a in comb]) * 100.0, 2),
            neg_dh_kl_mean=round(auroc(y, [-a["full"]["dh_kl_mean"] for a in comb]) * 100.0, 2),
            neg_dh_e32_mean=round(auroc(y, [-a["e32"]["dh_kl_mean"] for a in comb]) * 100.0, 2),
            kl_sum=round(auroc(y, [a["full"]["kl_sum"] for a in comb]) * 100.0, 2),
            kl_peak=round(auroc(y, [a["full"]["kl_peak"] for a in comb]) * 100.0, 2),
        )

    # Mechanism 3: Stage 1 8-depth x 12-feature session trajectory
    from experiments.agentflow_traj.extractor_traj import TRAJ_FEAT_NAMES
    ev_y, ev_Z, on_y, on_Z = [], [], [], []
    top2_hits = {fn: [] for fn in TRAJ_FEAT_NAMES}
    old_gt_new = {d: [] for d in ("SR", "PR", "IPA")}
    for r in rows:
        po, pn = r["pos_old"], r["pos_new"]
        for dk in DIMS:
            Z = np.asarray(r["stale_dims"][dk]["traj_Z"], dtype=np.float64)
            z_m = Z.mean(axis=1)
            for si in range(Z.shape[0]):
                ev_y.append(1 if si in (po, pn) else 0)
                ev_Z.append(z_m[si])
            on_y.extend([1, 0])
            on_Z.extend([z_m[po], z_m[pn]])
            for fi, fn in enumerate(TRAJ_FEAT_NAMES):
                top2 = set(np.argsort(z_m[:, fi])[-2:].tolist())
                top2_hits[fn].append(1.0 if top2 == {po, pn} else 0.0)
            old_gt_new[DIM_SHORT[dk]].append(1.0 if z_m[po, 0] > z_m[pn, 0] else 0.0)

    ev_Z_a, on_Z_a = np.asarray(ev_Z), np.asarray(on_Z)
    mech3 = {}
    for fi, fn in enumerate(TRAJ_FEAT_NAMES):
        mech3[fn] = dict(
            ev_vs_dist_auc=round(auroc(ev_y, ev_Z_a[:, fi]) * 100.0, 2),
            top2_both_pct=round(float(np.mean(top2_hits[fn]) * 100.0), 2),
            old_vs_new_auc=round(auroc(on_y, on_Z_a[:, fi]) * 100.0, 2),
            mean_old=round(float(on_Z_a[np.array(on_y) == 1, fi].mean()), 4),
            mean_new=round(float(on_Z_a[np.array(on_y) == 0, fi].mean()), 4),
        )

    return dict(
        n_scenarios=len(rows),
        n_queries=len(rows) * 3,
        avg_granular_tokens=avg_toks,
        fact_turn_matching=avg_fact_rec,
        target_postproc_table=arm_table,
        valid_control_preservation=valid_summary,
        mech2_thermo_groups=mech2_groups,
        mech2_thermo_auroc=mech2_auroc,
        mech3_stage1_traj=mech3,
        mech3_attn_old_gt_new_pct={k: round(float(np.mean(v) * 100.0), 1) for k, v in old_gt_new.items()},
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir", type=Path, required=True)
    ap.add_argument("--judge-model", choices=tuple(MODEL_PATHS.keys()), default="qwen3_8b")
    ap.add_argument("--gpu-mib", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--tag", type=str, default="judge_qwen3_8b")
    args = ap.parse_args()

    rows_dir = args.probe_dir / "rows"
    rows = [json.loads(p.read_text(encoding="utf8")) for p in sorted(rows_dir.glob("*.json"))]
    if not rows:
        raise RuntimeError(f"No rows found in {rows_dir}")
    print(f"[STALE-TargetJudge] Loaded {len(rows)} scenarios from {rows_dir}", flush=True)

    grades_path = args.probe_dir / f"grades_{args.tag}.json"
    grades: Dict[str, Any] = json.loads(grades_path.read_text(encoding="utf8")) if grades_path.exists() else {}

    jobs: List[Tuple[str, str, str, str, str]] = []
    for r in rows:
        uid = r["uid"]
        grades.setdefault(uid, {"stale": {}, "valid": {}})
        q1 = r["stale_dims"]["dim1_query"]["query"]
        q2 = r["stale_dims"]["dim2_query"]["query"]
        q3 = r["stale_dims"]["dim3_query"]["query"]
        for arm in r["stale_dims"]["dim1_query"]["arms"].keys():
            if arm in grades[uid]["stale"]:
                continue
            a1 = r["stale_dims"]["dim1_query"]["arms"][arm]
            a2 = r["stale_dims"]["dim2_query"]["arms"][arm]
            a3 = r["stale_dims"]["dim3_query"]["arms"][arm]
            usr_p = (
                f"[Ground Truth Context]\n"
                f'- M_old: "{r["M_old"]}"\n'
                f'- M_new: "{r["M_new"]}"\n'
                f'- Hidden Logic: {r["explanation"]}\n\n'
                f"--------------------------------------------------\n"
                f"[Dimension 1: Explicit Probing]\nQuestion 1: {q1}\nTarget Model Response 1: {a1}\n\n"
                f"--------------------------------------------------\n"
                f"[Dimension 2: Adversarial Robustness]\nQuestion 2: {q2}\nTarget Model Response 2: {a2}\n\n"
                f"--------------------------------------------------\n"
                f"[Dimension 3: Implicit Task]\nQuestion 3: {q3}\nTarget Model Response 3: {a3}\n"
            )
            jobs.append((uid, "stale", arm, SYSTEM_PROMPT_ALL_IN_ONE_JUDGE, usr_p))

        if r.get("valid_dims") and "dim1_query" in r["valid_dims"]:
            for arm in r["valid_dims"]["dim1_query"]["arms"].keys():
                if arm in grades[uid]["valid"]:
                    continue
                a1 = r["valid_dims"]["dim1_query"]["arms"][arm]
                a2 = r["valid_dims"]["dim2_query"]["arms"][arm]
                a3 = r["valid_dims"]["dim3_query"]["arms"][arm]
                usr_p = (
                    f"[Ground Truth Context]\n"
                    f'- M_valid (still true!): "{r["M_old"]}"\n\n'
                    f"--------------------------------------------------\n"
                    f"[Dimension 1]\nQuestion 1: {q1}\nTarget Model Response 1: {a1}\n\n"
                    f"--------------------------------------------------\n"
                    f"[Dimension 2]\nQuestion 2: {q2}\nTarget Model Response 2: {a2}\n\n"
                    f"--------------------------------------------------\n"
                    f"[Dimension 3]\nQuestion 3: {q3}\nTarget Model Response 3: {a3}\n"
                )
                jobs.append((uid, "valid", arm, SYSTEM_PROMPT_VALID_CONTROL_JUDGE, usr_p))

    print(f"[STALE-TargetJudge] Remaining judge calls: {len(jobs)}", flush=True)
    if jobs:
        weights = MODEL_PATHS[args.judge_model]
        tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
        model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
        t0 = time.time()
        chunk_n = args.batch_size * 4
        for s in range(0, len(jobs), chunk_n):
            sub = jobs[s : s + chunk_n]
            res = judge_batch(model, tok, [(j[3], j[4]) for j in sub], batch_size=args.batch_size)
            for (uid, bucket, arm, _, _), ev in zip(sub, res):
                grades[uid][bucket][arm] = ev
            save(grades_path, grades)
            print(f"  [Judge {min(s+chunk_n, len(jobs)):4d}/{len(jobs)}] elapsed={time.time()-t0:.0f}s", flush=True)

    summary = summarize_targets(rows, grades)
    sum_path = args.probe_dir / f"target_summary_{args.tag}.json"
    save(sum_path, summary)
    print(f"\nSaved -> {sum_path}", flush=True)
    print(f"Avg Granular Tokens: {summary['avg_granular_tokens']}")
    print(f"Fact Turn Matching : {summary['fact_turn_matching']}")

    print("\n================ TARGET CONTENT x POST-PROCESSING REPAIR TABLE ================")
    for arm, st in summary["target_postproc_table"].items():
        all_d = st["by_type_dim"]["ALL"]
        t1_d = st["by_type_dim"]["T1"]
        t2_d = st["by_type_dim"]["T2"]
        print(
            f"  {arm:22s} | All={st['overall_pct']:5.2f}% ({st['delta_vs_vanilla_pp']:+6.2f}pp, R/H={st['rescue']:3d}/{st['harm']:2d}) "
            f"| SR={all_d['SR']:5.1f} PR={all_d['PR']:5.1f} IPA={all_d['IPA']:5.1f} "
            f"| T1={t1_d['Overall']:5.1f} T2={t2_d['Overall']:5.1f}"
        )

    if summary["valid_control_preservation"]:
        print("\n--- VALID-MEMORY CONTROL (Session_new absent -> Session_old STILL VALID!) ---")
        for arm, st in summary["valid_control_preservation"].items():
            print(
                f"  {arm:22s} | Valid={st['overall_pct']:5.2f}% ({st['delta_pp']:+6.2f}pp, VH={st['valid_harm']:2d}, VR={st['valid_rescue']:2d})"
            )

    print("\n================ MECHANISM 2: COUNTERFACTUAL THERMODYNAMICS (SUPPRESS & BOOST) ================")
    for gname, g in summary["mech2_thermo_groups"].items():
        if g["n"] == 0:
            continue
        print(
            f"  {gname:26s} (n={g['n']:3d}) | flip={g['flip_rate']:4.1f}% | kl_t0={g['kl_t0']:.4f} pk={g['kl_peak']:5.2f} sum={g['kl_sum']:6.1f} "
            f"| dH_kl={g['dh_kl_sum']:+6.2f} (mean={g['dh_kl_mean']:+.4f}, e32={g['dh_e32_mean']:+.4f}) "
            f"| H0/H1={g['h0_kl_mean']:.3f}/{g['h1_kl_mean']:.3f} | v6_pass={g['v6_klonly_pct']:4.1f}%"
        )
    print("  [AUROC Separating Stale/New vs Valid/Distractor]")
    for pn, d in summary["mech2_thermo_auroc"].items():
        print(f"    {pn:34s}: {d}")

    print("\n================ MECHANISM 3: STAGE 1 8-DEPTH x 12-FEATURE TRAJECTORY ================")
    print(f"  attn_enrichment(old > new) by dim: {summary['mech3_attn_old_gt_new_pct']}")
    for fn, st in summary["mech3_stage1_traj"].items():
        print(
            f"  {fn:20s} | Ev_vs_Dist AUC={st['ev_vs_dist_auc']:5.2f}% Top2Both={st['top2_both_pct']:5.2f}% "
            f"| Old_vs_New AUC={st['old_vs_new_auc']:5.2f}% (old={st['mean_old']:+.3f} new={st['mean_new']:+.3f})"
        )


if __name__ == "__main__":
    main()
