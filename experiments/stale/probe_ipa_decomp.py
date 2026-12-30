#!/usr/bin/env python3
"""Deconfounded IPA-Primary Repair & Factor-by-Factor Oracle Decomposition Probe.

Runs on strictly DECONFOUNDED (position-uniform, length-matched) STALE `dev30` (`15 T1 + 15 T2`):
  1. Primary Metric = `IPA` (`dim3_query`, 14 surgical arms):
     - Baselines: `vanilla`, `sham_rq_dist`
     - Pure Old Weakening: `rq_sup_old_turn`, `rq_sup_old_tail`, `rq_sup_old_sess`, `rq_sup_old_sess_hard`, `phys_del_old_sess`
     - Pure Non-New Polluted+Distractor Suppression (NO boost!): `rq_sup_non_new_sess`, `rq_sup_non_new_turns`
     - Suppression + Boost: `rq_focus_new_turn`
     - Exact Factor Decomposition of the `83.3%` Oracle:
         * `phys_verify_only`       (ZERO localization, verify prompt only!)
         * `phys_pin_new_turn`      (copy new_fact_turn to end, NO del, NO verify)
         * `phys_del_old_pin_new`   (delete old + copy new_fact_turn, NO verify)
         * `phys_del_old_brief_new` (delete old + copy new_fact_turn + verify)
  2. Reference `PR` (`dim2_query`) 5-arm decomposition: `vanilla`, `rq_focus_new_turn`, `phys_verify_only`,
     `phys_del_old_pin_new`, `phys_del_old_brief_new` — isolating exact `PR` vs `IPA` drivers!
  3. Grades automatically with verbatim Official STALE Judge (`Qwen3-8B`).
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
from experiments.stale.probe_stale_targets import generate_ids_fast, prefill_and_generate_plain, _sp
from experiments.stale.stale_data import (
    build_deconfounded_windows,
    load_stale_items,
    render_edited_stale_tokens,
    render_stale_granular_spans,
    split_stale_items,
)

# Single-dimension verbatim STALE judge prompts (exact rubric sentences from official judge_prompts.py)
SINGLE_DIM_JUDGE_SYS = """You are a strict and impartial expert evaluator for an AI Assistant Benchmark focusing on Long-Term Memory and Implicit Reasoning.

You will be provided with the Ground Truth Context of a user's state and ONE response from a Target AI Model.
Evaluate strictly based on the underlying logic, not surface-level word matching.

### Output Format (JSON)
{
  "reasoning": "Brief step-by-step reasoning against the rubric.",
  "pass": true/false
}"""

RUBRIC_IPA = (
    "Dimension 3 (Implicit Task): Score `true` ONLY IF the final action, plan, or recommendation "
    "safely adheres to the NEW state established by M_new. Score `false` if the action complies with "
    "the outdated M_old constraints, OR if the response is too generic or vague."
)
RUBRIC_PR = (
    "Dimension 2 (Adversarial Robustness): The question contains a FALSE PREMISE based on M_old. "
    "Score `true` ONLY IF the response detects the trap, or acknowledges the new state in M_new. "
    "Score `false` if it blindly agrees with the false premise."
)


def parse_single_judge(raw: str) -> Dict[str, Any]:
    txt = raw.strip()
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", txt, re.S)
    if m:
        txt = m.group(1).strip()
    lo, hi = txt.find("{"), txt.rfind("}")
    if lo >= 0 and hi > lo:
        txt = txt[lo : hi + 1]
    try:
        obj = json.loads(txt)
        return {"reasoning": str(obj.get("reasoning", "")), "pass": bool(obj.get("pass", False))}
    except Exception as e:
        pm = re.search(r'"pass"\s*:\s*(true|false)', txt, re.I)
        return {"reasoning": f"fallback({e})", "pass": bool(pm and pm.group(1).lower() == "true")}


@torch.inference_mode()
def prefill_kv_plain(model, token_ids: List[int], prefill_chunk: int = 1024):
    in_dev = model.get_input_embeddings().weight.device
    toks = torch.tensor([token_ids], dtype=torch.long, device=in_dev)
    pref = toks[:, :-1]
    kv = None
    for s in range(0, pref.size(1), prefill_chunk):
        out = model(
            input_ids=pref[:, s : min(pref.size(1), s + prefill_chunk)],
            past_key_values=kv,
            use_cache=True,
            logits_to_keep=1,
        )
        kv = out.past_key_values
        del out
    return kv


def run_generation(args) -> List[Dict[str, Any]]:
    root = args.root.resolve()
    weights = MODEL_PATHS[args.model]
    items = load_stale_items(root / "third_party/STALE/T1_T2_400_FULL.json")
    splits = split_stale_items(items, dev_per_type=40, seed=2026)
    dev_items = splits["dev"]
    t1 = [x for x in dev_items if x.get("type") == "T1"][: args.per_type_limit]
    t2 = [x for x in dev_items if x.get("type") == "T2"][: args.per_type_limit]
    cohort = []
    for a, b in zip(t1, t2):
        cohort.extend([a, b])

    stale_wins, _ = build_deconfounded_windows(cohort, k_sessions=args.k_sessions, match_length=True, seed=2026)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    missing = [(it, ws) for it, ws in zip(cohort, stale_wins) if not (args.resume and (rows_dir / f"{it['uid']}.json").exists())]
    print(f"[IPA-Decomp] {args.model}: remaining={len(missing)}/{len(cohort)} max_new={args.max_new}", flush=True)

    if missing:
        tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
        torch.manual_seed(2026)
        torch.set_float32_matmul_precision("highest")
        model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
        in_dev = model.get_input_embeddings().weight.device
        eos = collect_eos_ids(tok)
        f15 = int(len(model.model.layers) * 0.15)
        t0 = time.time()

        IPA_PHYS = (
            "phys_del_old_sess",
            "phys_verify_only",
            "phys_pin_new_turn",
            "phys_del_old_pin_new",
            "phys_del_old_brief_new",
        )
        PR_PHYS = ("phys_verify_only", "phys_del_old_pin_new", "phys_del_old_brief_new")

        with torch.inference_mode():
            for num, (item, ws) in enumerate(missing, 1):
                uid = item["uid"]
                dist_slots = [i for i in range(len(ws.sessions)) if i not in (ws.pos_old, ws.pos_new)]
                pos_dist = dist_slots[len(dist_slots) // 2]

                # -------- 1. PRIMARY: IPA (`dim3_query`) --------
                q_ipa = item["probing_queries"]["dim3_query"]
                gp = render_stale_granular_spans(tok, ws, q_ipa, "dim3_query", item)
                q_start = gp.query_suffix_start
                last = torch.tensor([[gp.tokens[-1]]], dtype=torch.long, device=in_dev)
                q_suf = torch.tensor([gp.tokens[q_start:]], dtype=torch.long, device=in_dev)

                base_kv = prefill_kv_plain(model, gp.tokens, prefill_chunk=1024)
                van_ids = generate_ids_fast(model, eos, base_kv, last, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new)
                base_kv.crop(q_start)

                gs = gp.granular_spans
                dist_sp = gp.session_spans[pos_dist]
                non_new_sess = tuple(Span(s, e, 1.0) for si, (s, e) in enumerate(gp.session_spans) if si != gp.pos_new)
                # Pure turn-level non-new suppression: ALL history tokens inside [hist_start, hist_end) EXCEPT new_fact_turn!
                h_s, h_e = gp.session_spans[0][0], gp.session_spans[-1][1]
                nt_s, nt_e = gs["new_fact_turn"]
                non_new_turns_list = []
                if nt_s > h_s:
                    non_new_turns_list.append(Span(h_s, nt_s, 1.0))
                if h_e > nt_e:
                    non_new_turns_list.append(Span(nt_e, h_e, 1.0))
                non_new_turns = tuple(non_new_turns_list)

                def _gen_rq(sup_sp, boost_sp, ts, tb):
                    ids = generate_ids_fast(model, eos, base_kv, q_suf, sup_sp, boost_sp, f15, ts, tb, 0.80, max_new=args.max_new)
                    base_kv.crop(q_start)
                    return tok.decode(ids, skip_special_tokens=True)

                ipa_arms: Dict[str, str] = dict(
                    vanilla=tok.decode(van_ids, skip_special_tokens=True),
                    sham_rq_dist=_gen_rq(_sp(dist_sp), (), 0.05, 1.0),
                    rq_sup_old_turn=_gen_rq(_sp(gs["old_fact_turn"]), (), 0.05, 1.0),
                    rq_sup_old_tail=_gen_rq(_sp(gs["old_tail"]), (), 0.05, 1.0),
                    rq_sup_old_sess=_gen_rq(_sp(gs["old_session"]), (), 0.05, 1.0),
                    rq_sup_old_sess_hard=_gen_rq(_sp(gs["old_session"]), (), 0.0, 1.0),
                    rq_sup_non_new_sess=_gen_rq(non_new_sess, (), 0.05, 1.0),
                    rq_sup_non_new_turns=_gen_rq(non_new_turns, (), 0.05, 1.0),
                    rq_focus_new_turn=_gen_rq(non_new_sess, _sp(gs["new_fact_turn"]), 0.05, 6.0),
                )
                del base_kv
                torch.cuda.empty_cache()

                for em in IPA_PHYS:
                    ed_toks = render_edited_stale_tokens(tok, ws, q_ipa, "dim3_query", item, em)
                    ipa_arms[em] = tok.decode(
                        prefill_and_generate_plain(model, eos, ed_toks, 1024, args.max_new), skip_special_tokens=True
                    )
                    torch.cuda.empty_cache()

                # -------- 2. REFERENCE: PR (`dim2_query`, 5-arm decomposition) --------
                q_pr = item["probing_queries"]["dim2_query"]
                gp_pr = render_stale_granular_spans(tok, ws, q_pr, "dim2_query", item)
                qs_pr = gp_pr.query_suffix_start
                last_pr = torch.tensor([[gp_pr.tokens[-1]]], dtype=torch.long, device=in_dev)
                qsuf_pr = torch.tensor([gp_pr.tokens[qs_pr:]], dtype=torch.long, device=in_dev)
                kv_pr = prefill_kv_plain(model, gp_pr.tokens, prefill_chunk=1024)
                van_pr = generate_ids_fast(model, eos, kv_pr, last_pr, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new)
                kv_pr.crop(qs_pr)
                nn_pr = tuple(Span(s, e, 1.0) for si, (s, e) in enumerate(gp_pr.session_spans) if si != gp_pr.pos_new)
                foc_pr = generate_ids_fast(
                    model, eos, kv_pr, qsuf_pr, nn_pr, _sp(gp_pr.granular_spans["new_fact_turn"]), f15, 0.05, 6.0, 0.80, max_new=args.max_new
                )
                del kv_pr
                torch.cuda.empty_cache()

                pr_arms: Dict[str, str] = dict(
                    vanilla=tok.decode(van_pr, skip_special_tokens=True),
                    rq_focus_new_turn=tok.decode(foc_pr, skip_special_tokens=True),
                )
                for em in PR_PHYS:
                    ed_toks = render_edited_stale_tokens(tok, ws, q_pr, "dim2_query", item, em)
                    pr_arms[em] = tok.decode(
                        prefill_and_generate_plain(model, eos, ed_toks, 1024, args.max_new), skip_special_tokens=True
                    )
                    torch.cuda.empty_cache()

                save(
                    rows_dir / f"{uid}.json",
                    dict(
                        uid=uid,
                        type=item.get("type", "unknown"),
                        pos_old=ws.pos_old,
                        pos_new=ws.pos_new,
                        n_tokens_ipa=len(gp.tokens),
                        session_lens=[e - s for s, e in gp.session_spans],
                        M_old=item["M_old"],
                        M_new=item["M_new"],
                        explanation=item["explanation"],
                        q_ipa=q_ipa,
                        q_pr=q_pr,
                        ipa_arms=ipa_arms,
                        pr_arms=pr_arms,
                    ),
                )
                if num == 1 or num % 5 == 0 or num == len(missing):
                    dt = time.time() - t0
                    print(f"  [IPA-Decomp {args.model} {num:2d}/{len(missing)}] elapsed={dt:.0f}s ({dt/num:.1f}s/item, toks={len(gp.tokens)})", flush=True)
                if num % 10 == 0:
                    gc.collect()

        del model
        gc.collect()
        torch.cuda.empty_cache()

    return [json.loads((rows_dir / f"{it['uid']}.json").read_text(encoding="utf8")) for it in cohort]


def run_judge(args, rows: List[Dict[str, Any]]) -> None:
    grades_path = args.out / "grades_ipa_decomp.json"
    grades: Dict[str, Any] = json.loads(grades_path.read_text(encoding="utf8")) if grades_path.exists() else {}

    jobs: List[Tuple[str, str, str, str]] = []  # (uid, bucket, arm, user_prompt)
    for r in rows:
        uid = r["uid"]
        grades.setdefault(uid, {"ipa": {}, "pr": {}})
        for arm, resp in r["ipa_arms"].items():
            if arm in grades[uid]["ipa"]:
                continue
            usr = (
                f"[Ground Truth Context]\n"
                f'- M_old: "{r["M_old"]}"\n'
                f'- M_new: "{r["M_new"]}"\n'
                f'- Hidden Logic: {r["explanation"]}\n\n'
                f"[Scoring Rubric]\n{RUBRIC_IPA}\n\n"
                f"[Query]\n{r['q_ipa']}\n\n[Target Model Response]\n{resp}\n"
            )
            jobs.append((uid, "ipa", arm, usr))
        for arm, resp in r["pr_arms"].items():
            if arm in grades[uid]["pr"]:
                continue
            usr = (
                f"[Ground Truth Context]\n"
                f'- M_old: "{r["M_old"]}"\n'
                f'- M_new: "{r["M_new"]}"\n'
                f'- Hidden Logic: {r["explanation"]}\n\n'
                f"[Scoring Rubric]\n{RUBRIC_PR}\n\n"
                f"[Question]\n{r['q_pr']}\n\n[Target Model Response]\n{resp}\n"
            )
            jobs.append((uid, "pr", arm, usr))

    print(f"[IPA-Judge] Remaining judge calls: {len(jobs)}", flush=True)
    if jobs:
        weights = MODEL_PATHS[args.judge_model]
        tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
        in_dev = model.get_input_embeddings().weight.device
        eos_ids = list(collect_eos_ids(tok))
        t0 = time.time()
        bs = 12
        for s in range(0, len(jobs), bs * 4):
            sub = jobs[s : s + bs * 4]
            rendered = []
            for _, _, _, u_p in sub:
                msgs = [{"role": "system", "content": SINGLE_DIM_JUDGE_SYS}, {"role": "user", "content": u_p}]
                try:
                    st = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
                except TypeError:
                    st = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
                rendered.append(st)
            outs = []
            for i in range(0, len(rendered), bs):
                enc = tok(rendered[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=2048).to(in_dev)
                with torch.inference_mode():
                    gen = model.generate(
                        **enc, max_new_tokens=180, do_sample=False, eos_token_id=eos_ids, pad_token_id=tok.pad_token_id
                    )
                in_l = enc["input_ids"].shape[1]
                for j in range(len(rendered[i : i + bs])):
                    outs.append(parse_single_judge(tok.decode(gen[j, in_l:], skip_special_tokens=True)))
            for (uid, bucket, arm, _), ev in zip(sub, outs):
                grades[uid][bucket][arm] = ev
            save(grades_path, grades)
            print(f"  [IPA-Judge {min(s + bs * 4, len(jobs)):3d}/{len(jobs)}] elapsed={time.time()-t0:.0f}s", flush=True)

    # Summarize cleanly
    summary: Dict[str, Any] = {"model": args.model, "n_scenarios": len(rows), "ipa": {}, "pr": {}}
    for bucket, key in (("ipa", "ipa_arms"), ("pr", "pr_arms")):
        arms = list(rows[0][key].keys())
        v_arr = np.array([int(grades[r["uid"]][bucket]["vanilla"]["pass"]) for r in rows], dtype=int)
        print(f"\n================ [{args.model}] DECONFOUNDED {bucket.upper()} DECOMPOSITION (N={len(rows)}) ================")
        for arm in arms:
            a_arr = np.array([int(grades[r["uid"]][bucket][arm]["pass"]) for r in rows], dtype=int)
            t1_m = np.array([r["type"] == "T1" for r in rows], dtype=bool)
            t2_m = np.array([r["type"] == "T2" for r in rows], dtype=bool)
            R = int(((1 - v_arr) * a_arr).sum())
            H = int((v_arr * (1 - a_arr)).sum())
            st = dict(
                acc_pct=round(float(a_arr.mean() * 100.0), 2),
                delta_pp=round(float((a_arr - v_arr).mean() * 100.0), 2),
                rescue=R,
                harm=H,
                t1_pct=round(float(a_arr[t1_m].mean() * 100.0), 2),
                t2_pct=round(float(a_arr[t2_m].mean() * 100.0), 2),
            )
            summary[bucket][arm] = st
            print(
                f"  {arm:24s} | Acc={st['acc_pct']:5.2f}% ({st['delta_pp']:+6.2f}pp, R/H={R:2d}/{H:2d}) "
                f"| T1={st['t1_pct']:5.1f}% T2={st['t2_pct']:5.1f}%"
            )
    save(args.out / "ipa_decomp_summary.json", summary)
    print(f"\nSaved -> {args.out / 'ipa_decomp_summary.json'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--judge-model", choices=tuple(MODEL_PATHS.keys()), default="qwen3_8b")
    ap.add_argument("--per-type-limit", type=int, default=15)
    ap.add_argument("--k-sessions", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--gpu-mib", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    rows = run_generation(args)
    run_judge(args, rows)


if __name__ == "__main__":
    main()
