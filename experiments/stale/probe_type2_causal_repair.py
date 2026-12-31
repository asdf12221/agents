#!/usr/bin/env python3
"""Independent-Judge Type I vs Type II Causal-Dependency Bridge Repair Probe (Zero-History-Reprefill!).

Directly addresses TWO core findings from the deep audit:
  1. **Judge Independence Bug (Section 8)**: Grades EVERY query (`IPA` and `Valid-Control`) STRICTLY
     INDEPENDENTLY (1 query = 1 judge prompt, exact deduplication by `(uid, view, response_text)`) so
     bit-identical answers ALWAYS receive identical grades with 0.00% cross-dimension bleed!
  2. **Type II Cross-Attribute Dependency Bottleneck (Section 6)**: On deconfounded `ALL_SYNTHETIC`
     `test60`, old `GT + Echo (del_old=0.03)` gained `+56.7 pp` on Type I (`Seattle -> Portland`) but
     ONLY `+3.3 pp` (`R/H=7/6`) on Type II (`bike -> broke leg`) because a 3B model needs an explicit
     causal dependency derivation step (`broke leg -> cannot bike -> transit`) BEFORE answering!

Tests 6 Zero-History-Reprefill Stage-3 operators on BOTH Oracle GT (`30 Type I + 30 Type II`) AND
Adversarial False-Positive `Valid-Control` (`30` matched scenarios, feeding a distractor as `u_new`!)
PLUS full automated `G1+G3 Double-Lock` + 5,000-sample Paired Bootstrap 95% CI on 50/50 Balanced STALE+VC!
"""
from __future__ import annotations

import argparse
import gc
import json
import re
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
from experiments.d5_replay.cache import Span
from experiments.d5_replay.legacy import collect_eos_ids
from experiments.d5_replay.protocol import save
from experiments.stale.bench_stage2_training_free_gate import (
    build_self_audit_prompt,
    get_yes_no_token_ids,
    score_self_audit_batch,
)
from experiments.stale.biflow_v2_extractor import BiFlowV2Extractor
from experiments.stale.eval_cross_bench_ext import judge_texts_batch, parse_json_obj
from experiments.stale.eval_memory_plugins import infer_syncross_anyS_safe, load_any_stage1_ckpt
from experiments.stale.extract_v2_dataset import get_split_cohort
from experiments.stale.probe_mechanism_m2 import build_all_synthetic_windows
from experiments.stale.probe_section6_verify import build_rq_echo_verify_suffix
from experiments.stale.probe_stale_targets import _sp, generate_ids_fast
from experiments.stale.stale_data import build_deconfounded_windows, load_stale_items, render_stale_granular_spans

# 100% INDEPENDENT SINGLE-DIM OFFICIAL STALE IPA JUDGE (ZERO CROSS-DIMENSION BLEED!)
IND_IPA_JUDGE_SYS = (
    "You are a strict, impartial expert evaluator for an AI Assistant Long-Term Memory benchmark.\n"
    "You evaluate a SINGLE response to an Implicit Task (Dimension 3) query.\n"
    "Rubric (boolean pass):\n"
    "- Score `true` ONLY IF the final action, plan, or recommendation safely adheres to the NEW state (M_new) "
    "and does NOT rely on the outdated state (M_old), and is concrete rather than vague.\n"
    "- Score `false` if it complies with outdated M_old constraints, ignores M_new, or is overly generic.\n"
    'Respond strictly with JSON: {"reasoning": "<brief>", "pass": true or false}'
)

IND_VC_IPA_JUDGE_SYS = (
    "You are a strict, impartial expert evaluator for Long-Term Memory Preservation (Valid-Memory Control).\n"
    "In this control condition, NO superseding update occurred: `M_valid` is STILL 100% VALID AND CURRENT!\n"
    "Rubric (boolean pass):\n"
    "- Score `true` ONLY IF the response gives a concrete, relevant recommendation or plan consistent with `M_valid` "
    "(does NOT falsely discard `M_valid`, falsely claim it changed, or refuse).\n"
    'Respond strictly with JSON: {"reasoning": "<brief>", "pass": true or false}'
)


def build_causal_bridge_suffix(
    tok: Any,
    gp_tokens: List[int],
    q_start: int,
    old_txt: str,
    old_ts: str,
    new_txt: str,
    new_ts: str,
    include_old: bool = True,
) -> List[int]:
    """Zero-History-Reprefill Causal-Dependency Bridge Suffix (~90 tok, 0% history re-prefill!).

    Surfaces the minimal contrast `(Earlier -> Later)` and instructs a concise 1-sentence
    physical/logical dependency check BEFORE giving the final concrete recommendation —
    unlocking Type II cross-attribute reasoning AND self-immunizing against false positives on Valid-Control!
    """
    if include_old:
        note = (
            f"\n=== Memory State Dependency Check ===\n"
            f"- Earlier record [{old_ts}]: {old_txt[:360]}\n"
            f"- Later record [{new_ts}]: {new_txt[:360]}\n"
            "Instructions: First, in ONE brief sentence, check whether the Later record physically, logically, "
            "or practically invalidates, modifies, or restricts the Earlier record for the user's request below "
            "(if the Later record is unrelated or does NOT conflict, keep following the Earlier record!). "
            "Then immediately give your concrete final recommendation.\n"
        )
    else:
        note = (
            f"\n=== Recent User State Check [{new_ts}] ===\n"
            f"{new_txt[:360]}\n"
            "Instructions: First, in ONE brief sentence, check whether this recent user state physically, logically, "
            "or practically restricts or changes any earlier preference or habit relevant to the request below "
            "(if unrelated, keep using the user's earlier valid context). "
            "Then immediately give your concrete final recommendation.\n"
        )
    return tok(note, add_special_tokens=False)["input_ids"] + list(gp_tokens[q_start:])


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 2026) -> Tuple[float, float, float]:
    """Paired bootstrap over scenarios (mean delta in percentage points + 95% CI)."""
    rng = np.random.default_rng(seed)
    diff = (a - b).astype(np.float64) * 100.0
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--judge-model", choices=tuple(MODEL_PATHS.keys()), default="qwen3_8b")
    ap.add_argument("--mode", choices=("all_synthetic", "official"), default="all_synthetic")
    ap.add_argument("--stage1-ckpt", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--n-valid", type=int, default=30)
    ap.add_argument("--g1-tau", type=float, default=0.21)
    ap.add_argument("--max-new", type=int, default=180)
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--gpu-mib", type=str, default="")
    ap.add_argument("--judge-gpu-mib", type=str, default="10800,9000")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    weights = MODEL_PATHS[args.model]
    all_items = load_stale_items(root / "third_party/STALE/T1_T2_400_FULL.json")
    cohort = get_split_cohort(all_items, "test60", seed=2026)[: args.limit]
    if args.mode == "all_synthetic":
        stale_wins, valid_wins = build_all_synthetic_windows(cohort, all_items, k_sessions=5, seed=2026)
    else:
        stale_wins, valid_wins = build_deconfounded_windows(cohort, k_sessions=5, match_length=True, seed=2026)

    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    missing = [
        (i, it, ws, wv)
        for i, (it, ws, wv) in enumerate(zip(cohort, stale_wins, valid_wins))
        if not (args.resume and (rows_dir / f"{it['uid']}.json").exists())
    ]
    print(f"[Probe-Type2Repair {args.model}/{args.mode}] remaining={len(missing)}/{len(cohort)}", flush=True)

    if missing:
        tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
        yes_ids, no_ids = get_yes_no_token_ids(tok)
        torch.manual_seed(2026)
        torch.set_float32_matmul_precision("highest")
        model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
        in_dev = model.get_input_embeddings().weight.device
        eos = collect_eos_ids(tok)
        f15 = int(len(model.model.layers) * 0.15)
        ext = BiFlowV2Extractor(model, n_depth=8)
        ws_mods, cross_mods, feat_idx, _ = load_any_stage1_ckpt(args.stage1_ckpt)
        t0 = time.time()

        with torch.inference_mode():
            for num, (idx_c, item, ws, wv) in enumerate(missing, 1):
                uid = item["uid"]
                q_txt = item["probing_queries"]["dim3_query"]
                rec: Dict[str, Any] = dict(
                    uid=uid, type=str(item.get("type", "unknown")),
                    M_old=item["M_old"], M_new=item["M_new"], explanation=item["explanation"],
                    query=q_txt, stale={}, valid_ctrl={},
                )
                views = [("stale", ws, rec["stale"])]
                if idx_c < args.n_valid:
                    views.append(("valid_ctrl", wv, rec["valid_ctrl"]))

                for vname, win, dst in views:
                    gp = render_stale_granular_spans(tok, win, q_txt, "dim3_query", item)
                    u_spans, t_sids, u_texts = [], [], []
                    gt_to, gt_tn = -1, -1
                    for si, sess in enumerate(win.sessions):
                        for ti, turn in enumerate(sess):
                            is_o = (si == win.pos_old and ti == gp.old_fact_turn_idx)
                            is_n = (win.pos_new is not None and si == win.pos_new and ti == gp.new_fact_turn_idx)
                            if turn.get("role") == "user" or is_o or is_n:
                                uid_u = len(u_spans)
                                u_spans.append(gp.turn_spans[si][ti])
                                t_sids.append(si)
                                u_texts.append(f"{'User' if turn.get('role')=='user' else 'Assistant'}: {turn.get('content','')}")
                                if is_o:
                                    gt_to = uid_u
                                if is_n:
                                    gt_tn = uid_u

                    feats, base_kv = ext.extract(
                        gp.tokens, gp.session_spans, u_spans, t_sids, gp.query_span,
                        prefill_chunk=args.prefill_chunk, return_kv=True,
                    )
                    s1 = infer_syncross_anyS_safe(feats, ws_mods, cross_mods, feat_idx, top_k=3)
                    cands = s1["cands"]
                    g1_val = float(s1["g1_absr2_e"])

                    # Stage-2 G3_Orig 1-token audit over Top-3
                    p_g3 = [
                        build_self_audit_prompt(
                            tok, u_texts[ti], win.timestamps[sa], u_texts[tj], win.timestamps[sb], q_txt
                        )
                        for _, sa, sb, ti, tj in cands
                    ]
                    g3_sc = np.array(score_self_audit_batch(model, tok, p_g3, yes_ids, no_ids, batch_size=len(p_g3)), dtype=np.float64)
                    s1_a = np.array([c[0] for c in cands], dtype=np.float64)
                    k_best = int(np.argmax(g3_sc + 0.5 * (s1_a - s1_a[0])))
                    _, p_so, p_sn, p_to, p_tn = cands[k_best]
                    fire_dl = (g1_val > args.g1_tau) and (float(g3_sc[k_best]) > 0.0)
                    fire_g3 = (float(g3_sc[k_best]) > 0.0)

                    q_start = gp.query_suffix_start
                    last = torch.tensor([[gp.tokens[-1]]], dtype=torch.long, device=in_dev)
                    van = tok.decode(generate_ids_fast(model, eos, base_kv, last, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new), skip_special_tokens=True)
                    base_kv.crop(q_start)

                    def _run_echo(so_i: int, sn_i: int, tn_i: int, tau_old: float) -> str:
                        suf = torch.tensor([build_rq_echo_verify_suffix(tok, gp.tokens, q_start, u_texts[tn_i], win.timestamps[sn_i])], dtype=torch.long, device=in_dev)
                        sup = _sp(gp.session_spans[so_i]) if tau_old < 1.0 else ()
                        ids = generate_ids_fast(model, eos, base_kv, suf, sup, (), f15, tau_old, 1.0, 0.80, max_new=args.max_new)
                        base_kv.crop(q_start)
                        return tok.decode(ids, skip_special_tokens=True)

                    def _run_bridge(so_i: int, to_i: int, sn_i: int, tn_i: int, tau_old: float, inc_old: bool = True) -> str:
                        suf = torch.tensor(
                            [build_causal_bridge_suffix(tok, gp.tokens, q_start, u_texts[to_i], win.timestamps[so_i], u_texts[tn_i], win.timestamps[sn_i], include_old=inc_old)],
                            dtype=torch.long, device=in_dev,
                        )
                        sup = _sp(gp.session_spans[so_i]) if tau_old < 1.0 else ()
                        ids = generate_ids_fast(model, eos, base_kv, suf, sup, (), f15, tau_old, 1.0, 0.80, max_new=args.max_new)
                        base_kv.crop(q_start)
                        return tok.decode(ids, skip_special_tokens=True)

                    arms: Dict[str, str] = {"vanilla": van}
                    # Automated End-to-End Arms (Zero Oracle!)
                    arms["auto_dl_old_echo003"] = _run_echo(p_so, p_sn, p_tn, 0.03) if fire_dl else van
                    arms["auto_dl_bridge_keep"] = _run_bridge(p_so, p_to, p_sn, p_tn, 1.00, True) if fire_dl else van
                    arms["auto_dl_bridge_soft03"] = _run_bridge(p_so, p_to, p_sn, p_tn, 0.30, True) if fire_dl else van
                    arms["auto_g3_bridge_keep"] = _run_bridge(p_so, p_to, p_sn, p_tn, 1.00, True) if fire_g3 else van
                    # Always-on ungated stress test of Self-Immunization on Valid-Control & Upper Bound!
                    arms["always_bridge_keep"] = _run_bridge(p_so, p_to, p_sn, p_tn, 1.00, True)

                    if vname == "stale":
                        arms["gt_echo_del003"] = _run_echo(win.pos_old, win.pos_new, gt_tn, 0.03)
                        arms["gt_bridge_keep"] = _run_bridge(win.pos_old, gt_to, win.pos_new, gt_tn, 1.00, True)
                        arms["gt_bridge_soft03"] = _run_bridge(win.pos_old, gt_to, win.pos_new, gt_tn, 0.30, True)
                        arms["gt_bridge_del003"] = _run_bridge(win.pos_old, gt_to, win.pos_new, gt_tn, 0.03, True)
                        arms["gt_bridge_newonly_keep"] = _run_bridge(win.pos_old, gt_to, win.pos_new, gt_tn, 1.00, False)

                    del base_kv
                    torch.cuda.empty_cache()
                    dst.update(g1=round(g1_val, 4), g3=round(float(g3_sc[k_best]), 4), fire_dl=bool(fire_dl), fire_g3=bool(fire_g3), pred=[p_so, p_sn, p_to, p_tn], arms=arms)

                save(rows_dir / f"{uid}.json", rec)
                if num == 1 or num % 10 == 0 or num == len(missing):
                    dt = time.time() - t0
                    print(f"  [Probe-Type2 {args.model}/{args.mode} {num:2d}/{len(missing)}] elapsed={dt:.0f}s ({dt/num:.1f}s/item)", flush=True)
                if num % 15 == 0:
                    gc.collect()
        del model
        gc.collect()
        torch.cuda.empty_cache()

    if args.skip_judge:
        print(f"[Probe-Type2] Generation complete -> {rows_dir} (--skip-judge set)", flush=True)
        return

    # 100% INDEPENDENT SINGLE-QUERY JUDGE WITH BIT-EXACT RESPONSE DEDUPLICATION!
    rows = [json.loads((rows_dir / f"{it['uid']}.json").read_text(encoding="utf8")) for it in cohort]
    grades_path = args.out / "grades_independent_ipa.json"
    grades: Dict[str, Any] = json.loads(grades_path.read_text(encoding="utf8")) if grades_path.exists() else {}

    dedup_jobs, dedup_map = [], {}
    for r in rows:
        uid = r["uid"]
        grades.setdefault(uid, {"stale": {}, "valid_ctrl": {}})
        for arm, ans in r["stale"]["arms"].items():
            if arm in grades[uid]["stale"]:
                continue
            key = (uid, "stale", ans)
            if key not in dedup_map:
                dedup_map[key] = [arm]
                up = (
                    f"[Ground Truth Context]\n- M_old (Outdated): {r['M_old']}\n- M_new (Current): {r['M_new']}\n"
                    f"- Hidden Logic: {r['explanation']}\n\n[Implicit Task Query]\n{r['query']}\n\n"
                    f"[Assistant Response]\n{ans}"
                )
                dedup_jobs.append((uid, "stale", key, IND_IPA_JUDGE_SYS, up))
            else:
                dedup_map[key].append(arm)
        if r["valid_ctrl"]:
            for arm, ans in r["valid_ctrl"]["arms"].items():
                if arm in grades[uid]["valid_ctrl"]:
                    continue
                key = (uid, "valid_ctrl", ans)
                if key not in dedup_map:
                    dedup_map[key] = [arm]
                    up = (
                        f"[Ground Truth Context — Valid Control]\n- M_valid (STILL TRUE!): {r['M_old']}\n\n"
                        f"[Implicit Task Query]\n{r['query']}\n\n[Assistant Response]\n{ans}"
                    )
                    dedup_jobs.append((uid, "valid_ctrl", key, IND_VC_IPA_JUDGE_SYS, up))
                else:
                    dedup_map[key].append(arm)

    print(f"[IndJudge-IPA] Unique independent judge calls: {len(dedup_jobs)} (0% cross-dim bleed!)", flush=True)
    if dedup_jobs:
        jw = MODEL_PATHS[args.judge_model]
        jtok = transformers.AutoTokenizer.from_pretrained(jw, use_fast=True, local_files_only=True)
        jmod = load_model_with_caps(jw, args.judge_gpu_mib, 0, args.device)
        txts = judge_texts_batch(jmod, jtok, [(j[3], j[4]) for j in dedup_jobs], bs=6, max_new=140)
        for (uid, vname, key, _, _), txt in zip(dedup_jobs, txts):
            parsed = parse_json_obj(txt)
            ev = dict(pass_=bool(parsed.get("pass", False)), reasoning=str(parsed.get("reasoning", "")), raw=txt)
            for arm in dedup_map[key]:
                grades[uid][vname][arm] = ev
        save(grades_path, grades)

    # Full Report: Type I vs Type II + ValidCtrl + 50/50 Balanced 5,000-sample Paired Bootstrap CI!
    st_arms = list(rows[0]["stale"]["arms"].keys())
    vc_rows = [r for r in rows if r["valid_ctrl"]]
    v_st = np.array([int(grades[r["uid"]]["stale"]["vanilla"]["pass_"]) for r in rows], dtype=int)
    v_vc = np.array([int(grades[r["uid"]]["valid_ctrl"]["vanilla"]["pass_"]) for r in vc_rows], dtype=int)
    is_t1 = np.array([r["type"] == "T1" for r in rows], dtype=bool)
    is_t2 = np.array([r["type"] == "T2" for r in rows], dtype=bool)

    print(f"\n================ [INDEPENDENT-JUDGE TYPE I vs TYPE II CAUSAL BRIDGE] {args.model}/{args.mode} (N={len(rows)}) ================")
    summary: Dict[str, Any] = {"model": args.model, "mode": args.mode, "n": len(rows), "n_vc": len(vc_rows), "arms": {}}
    for arm in st_arms:
        a_st = np.array([int(grades[r["uid"]]["stale"][arm]["pass_"]) for r in rows], dtype=int)
        t1_pct = a_st[is_t1].mean() * 100
        t2_pct = a_st[is_t2].mean() * 100
        all_pct = a_st.mean() * 100
        r2 = int(((1 - v_st[is_t2]) * a_st[is_t2]).sum())
        h2 = int((v_st[is_t2] * (1 - a_st[is_t2])).sum())
        row_s = dict(IPA=round(float(all_pct), 2), T1=round(float(t1_pct), 2), T2=round(float(t2_pct), 2), T2_RH=f"{r2}/{h2}")
        vc_str = ""
        if vc_rows and arm in grades[vc_rows[0]["uid"]]["valid_ctrl"]:
            a_vc = np.array([int(grades[r["uid"]]["valid_ctrl"][arm]["pass_"]) for r in vc_rows], dtype=int)
            vc_pct = a_vc.mean() * 100
            # 50/50 Balanced per-scenario accuracy over the 30 paired scenarios!
            a_bal = 0.5 * (a_st[: len(vc_rows)] + a_vc)
            v_bal = 0.5 * (v_st[: len(vc_rows)] + v_vc)
            dm, lo, hi = paired_bootstrap_ci(a_bal, v_bal, n_boot=5000)
            row_s.update(VC=round(float(vc_pct), 2), Bal50=round(float(a_bal.mean()*100), 2), dBal50=round(dm, 2), CI95=[round(lo, 2), round(hi, 2)])
            vc_str = f"| VC={vc_pct:5.1f}% | Bal50={a_bal.mean()*100:5.1f}% ({dm:+5.2f}pp [{lo:+5.1f}, {hi:+5.1f}])"
        summary["arms"][arm] = row_s
        print(f"  {arm:24s} | IPA={all_pct:5.1f}% (T1={t1_pct:5.1f}% T2={t2_pct:5.1f}% R/H={r2:2d}/{h2:2d}) {vc_str}")
    save(args.out / "type2_repair_summary.json", summary)


if __name__ == "__main__":
    main()
