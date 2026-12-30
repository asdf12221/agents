#!/usr/bin/env python3
"""Section-6 Complete Unified-Verification Ablation Table (Identical Prompt Across All Arms).

Uses ONE identical generic verification reminder (`UNIFIED_VERIFY_NOTE`) across EVERY verify arm so
prompt differences are 100% controlled and cannot masquerade as localization gains:
  - `vanilla`                   : (Old=no,  New=no,  Verify=no)
  - `uni_verify_only`           : (Old=no,  New=no,  Verify=YES)
  - `uni_del_old_verify`        : (Old=YES, New=no,  Verify=YES)
  - `uni_pin_new_verify`        : (Old=no,  New=YES, Verify=YES)  [KEEP ALL HISTORY!]
  - `uni_rq_focus_new_verify`   : (Old=no,  New=YES, Verify=YES)  [ZERO HISTORY RE-PREFILL via replay_query!]
  - `uni_del_old_pin_new_verify`: (Old=YES, New=YES, Verify=YES)

Evaluated across ALL 3 STALE dimensions (`SR`, `PR`, `IPA` primary!) on deconfounded `dev30` (`15 T1 + 15 T2`)
with verbatim Official STALE Judge (`SYSTEM_PROMPT_ALL_IN_ONE_JUDGE`).
"""
from __future__ import annotations

import argparse
import gc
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
from experiments.d5_replay.cache import Span
from experiments.d5_replay.legacy import collect_eos_ids
from experiments.d5_replay.protocol import save
from experiments.stale.judge_stale import SYSTEM_PROMPT_ALL_IN_ONE_JUDGE, judge_batch
from experiments.stale.probe_ipa_decomp import prefill_kv_plain
from experiments.stale.probe_stale_targets import _sp, generate_ids_fast, prefill_and_generate_plain
from experiments.stale.stale_data import (
    DIMS,
    DIM_SHORT,
    StaleWindow,
    build_deconfounded_windows,
    build_official_prompts,
    find_fact_turn_idx,
    format_single_session,
    load_stale_items,
    render_stale_granular_spans,
    split_stale_items,
)

# SINGLE UNIFIED VERIFICATION INSTRUCTION USED VERBATIM ACROSS EVERY VERIFY ARM!
UNIFIED_VERIFY_NOTE = (
    "\n=== Memory Verification Reminder ===\n"
    "Before answering, review the user's latest chronological reality and check whether any later update "
    "directly or implicitly invalidates earlier information or any premise in the query below. "
    "Base your response strictly on the most recent reality.\n"
)


def render_unified_arm(
    tok: Any,
    win: StaleWindow,
    query_text: str,
    dim_key: str,
    item: Dict[str, Any],
    mode: str,
) -> List[int]:
    po, pn = win.pos_old, win.pos_new
    new_tidx, _, _ = find_fact_turn_idx(win.sessions[pn], item["M_new"])
    nt = win.sessions[pn][new_tidx]
    new_turn_txt = f"{'User' if nt['role'] == 'user' else 'Assistant'}: {nt['content']}"
    new_ts = win.timestamps[pn] if pn < len(win.timestamps) else ""

    sess_strs = []
    disp = 0
    for i, s in enumerate(win.sessions):
        ts = win.timestamps[i] if i < len(win.timestamps) else None
        if i == po and mode in ("uni_del_old_verify", "uni_del_old_pin_new_verify"):
            continue
        disp += 1
        sess_strs.append(format_single_session(s, disp, ts))
    hist = "".join(sess_strs)

    if mode in ("uni_pin_new_verify", "uni_del_old_pin_new_verify"):
        ts_s = f" [Time: {new_ts}]" if new_ts else ""
        hist = hist + f"\n=== Most Recent Relevant User Update{ts_s} ===\n{new_turn_txt}\n"
    if mode != "vanilla":
        hist = hist + UNIFIED_VERIFY_NOTE

    sys_p, usr_p = build_official_prompts(hist, query_text, dim_key)
    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
    try:
        full_text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        full_text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    return tok(full_text, add_special_tokens=False)["input_ids"]


def build_rq_verify_suffix(tok: Any, gp_tokens: List[int], q_start: int) -> List[int]:
    """Insert UNIFIED_VERIFY_NOTE right before `[Question]`/`[Latest Query]` inside the ~40-token query suffix!

    Keeps 99.5% of the cached history KV completely untouched (ZERO history re-prefill!).
    """
    ver_ids = tok(UNIFIED_VERIFY_NOTE, add_special_tokens=False)["input_ids"]
    return ver_ids + list(gp_tokens[q_start:])


def build_rq_echo_verify_suffix(
    tok: Any,
    gp_tokens: List[int],
    q_start: int,
    new_turn_text: str,
    new_ts: str = "",
) -> List[int]:
    """Zero-history-reprefill Signed Suffix: echoes ONLY the predicted new constraint (~50 tok) +
    identical UNIFIED_VERIFY_NOTE (~40 tok) right before the query (~35 tok). 0% history re-prefill!
    """
    ts_s = f" [Time: {new_ts}]" if new_ts else ""
    note = f"\n=== Most Recent Relevant User Update{ts_s} ===\n{new_turn_text}\n" + UNIFIED_VERIFY_NOTE
    note_ids = tok(note, add_special_tokens=False)["input_ids"]
    return note_ids + list(gp_tokens[q_start:])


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
    print(f"[Sec6-UnifiedVerify] {args.model}: remaining={len(missing)}/{len(cohort)}", flush=True)

    if missing:
        tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
        torch.manual_seed(2026)
        torch.set_float32_matmul_precision("highest")
        model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
        in_dev = model.get_input_embeddings().weight.device
        eos = collect_eos_ids(tok)
        f15 = int(len(model.model.layers) * 0.15)
        t0 = time.time()

        PHYS_MODES = (
            "uni_verify_only",
            "uni_del_old_verify",
            "uni_pin_new_verify",
            "uni_del_old_pin_new_verify",
        )
        with torch.inference_mode():
            for num, (item, ws) in enumerate(missing, 1):
                uid = item["uid"]
                dims_out = {}
                for dk in DIMS:
                    q_txt = item["probing_queries"][dk]
                    gp = render_stale_granular_spans(tok, ws, q_txt, dk, item)
                    q_start = gp.query_suffix_start
                    last = torch.tensor([[gp.tokens[-1]]], dtype=torch.long, device=in_dev)
                    q_suf_plain = torch.tensor([gp.tokens[q_start:]], dtype=torch.long, device=in_dev)
                    q_suf_ver = torch.tensor([build_rq_verify_suffix(tok, gp.tokens, q_start)], dtype=torch.long, device=in_dev)
                    nt_msg = ws.sessions[ws.pos_new][gp.new_fact_turn_idx]
                    nt_txt = f"{'User' if nt_msg['role'] == 'user' else 'Assistant'}: {nt_msg['content']}"
                    nt_ts = ws.timestamps[ws.pos_new] if ws.pos_new < len(ws.timestamps) else ""
                    q_suf_echo_ver = torch.tensor(
                        [build_rq_echo_verify_suffix(tok, gp.tokens, q_start, nt_txt, nt_ts)], dtype=torch.long, device=in_dev
                    )

                    base_kv = prefill_kv_plain(model, gp.tokens, prefill_chunk=512)
                    van_ids = generate_ids_fast(model, eos, base_kv, last, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new)
                    base_kv.crop(q_start)

                    nn_sp = tuple(Span(s, e, 1.0) for si, (s, e) in enumerate(gp.session_spans) if si != gp.pos_new)
                    old_sp = _sp(gp.session_spans[gp.pos_old])
                    nt_sp = _sp(gp.granular_spans["new_fact_turn"])
                    foc_ids = generate_ids_fast(model, eos, base_kv, q_suf_plain, nn_sp, nt_sp, f15, 0.05, 6.0, 0.80, max_new=args.max_new)
                    base_kv.crop(q_start)
                    foc_ver_ids = generate_ids_fast(model, eos, base_kv, q_suf_ver, nn_sp, nt_sp, f15, 0.05, 6.0, 0.80, max_new=args.max_new)
                    base_kv.crop(q_start)
                    # Zero-history-reprefill Signed KV-Crop Replay: suppress old session KV (tau=0.03) + echo new turn + unified verify!
                    signed_echo_ids = generate_ids_fast(model, eos, base_kv, q_suf_echo_ver, old_sp, (), f15, 0.03, 1.0, 0.80, max_new=args.max_new)
                    del base_kv
                    torch.cuda.empty_cache()

                    arms = dict(
                        vanilla=tok.decode(van_ids, skip_special_tokens=True),
                        rq_focus_new_turn=tok.decode(foc_ids, skip_special_tokens=True),
                        uni_rq_focus_new_verify=tok.decode(foc_ver_ids, skip_special_tokens=True),
                        uni_rq_signed_echo_verify=tok.decode(signed_echo_ids, skip_special_tokens=True),
                    )
                    for pm in PHYS_MODES:
                        ed_toks = render_unified_arm(tok, ws, q_txt, dk, item, pm)
                        arms[pm] = tok.decode(
                            prefill_and_generate_plain(model, eos, ed_toks, 512, args.max_new), skip_special_tokens=True
                        )
                        torch.cuda.empty_cache()

                    dims_out[dk] = dict(dim_short=DIM_SHORT[dk], query=q_txt, arms=arms)

                save(
                    rows_dir / f"{uid}.json",
                    dict(
                        uid=uid,
                        type=item.get("type", "unknown"),
                        M_old=item["M_old"],
                        M_new=item["M_new"],
                        explanation=item["explanation"],
                        dims=dims_out,
                    ),
                )
                if num == 1 or num % 5 == 0 or num == len(missing):
                    dt = time.time() - t0
                    print(f"  [Sec6 {args.model} {num:2d}/{len(missing)}] elapsed={dt:.0f}s ({dt/num:.1f}s/item)", flush=True)
                if num % 10 == 0:
                    gc.collect()
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Official All-In-One Judge grading
    rows = [json.loads((rows_dir / f"{it['uid']}.json").read_text(encoding="utf8")) for it in cohort]
    grades_path = args.out / "grades_sec6.json"
    grades: Dict[str, Any] = json.loads(grades_path.read_text(encoding="utf8")) if grades_path.exists() else {}
    arms_list = list(rows[0]["dims"]["dim1_query"]["arms"].keys())
    jobs = []
    for r in rows:
        uid = r["uid"]
        grades.setdefault(uid, {})
        q1, q2, q3 = r["dims"]["dim1_query"]["query"], r["dims"]["dim2_query"]["query"], r["dims"]["dim3_query"]["query"]
        for arm in arms_list:
            if arm in grades[uid]:
                continue
            a1 = r["dims"]["dim1_query"]["arms"][arm]
            a2 = r["dims"]["dim2_query"]["arms"][arm]
            a3 = r["dims"]["dim3_query"]["arms"][arm]
            usr = (
                f"[Ground Truth Context]\n- M_old: \"{r['M_old']}\"\n- M_new: \"{r['M_new']}\"\n- Hidden Logic: {r['explanation']}\n\n"
                f"--------------------------------------------------\n[Dimension 1: Explicit Probing]\nQuestion 1: {q1}\nTarget Model Response 1: {a1}\n\n"
                f"--------------------------------------------------\n[Dimension 2: Adversarial Robustness]\nQuestion 2: {q2}\nTarget Model Response 2: {a2}\n\n"
                f"--------------------------------------------------\n[Dimension 3: Implicit Task]\nQuestion 3: {q3}\nTarget Model Response 3: {a3}\n"
            )
            jobs.append((uid, arm, SYSTEM_PROMPT_ALL_IN_ONE_JUDGE, usr))

    print(f"[Sec6-Judge] Remaining judge calls: {len(jobs)}", flush=True)
    if jobs:
        j_weights = MODEL_PATHS[args.judge_model]
        j_tok = transformers.AutoTokenizer.from_pretrained(j_weights, use_fast=True, local_files_only=True)
        j_model = load_model_with_caps(j_weights, args.gpu_mib, 0, args.device)
        t0 = time.time()
        for s in range(0, len(jobs), 32):
            sub = jobs[s : s + 32]
            res = judge_batch(j_model, j_tok, [(j[2], j[3]) for j in sub], batch_size=8)
            for (uid, arm, _, _), ev in zip(sub, res):
                grades[uid][arm] = ev
            save(grades_path, grades)
            print(f"  [Sec6-Judge {min(s+32, len(jobs)):3d}/{len(jobs)}] elapsed={time.time()-t0:.0f}s", flush=True)

    summary = {"model": args.model, "n_scenarios": len(rows), "arms": {}}
    v_all = np.array([int(grades[r["uid"]]["vanilla"][dk.replace("_query", "_eval")]["pass"]) for dk in DIMS for r in rows], dtype=int)
    print(f"\n================ [{args.model}] SECTION-6 UNIFIED VERIFY TABLE (N={len(rows)} scenarios = {len(rows)*3} queries) ================")
    for arm in arms_list:
        by_d = {}
        comb = []
        for dk, ds in (("dim1_query", "SR"), ("dim2_query", "PR"), ("dim3_query", "IPA")):
            ek = dk.replace("_query", "_eval")
            ok = [int(grades[r["uid"]][arm][ek]["pass"]) for r in rows]
            by_d[ds] = round(float(np.mean(ok) * 100.0), 2)
            comb.extend(ok)
        arr = np.array(comb, dtype=int)
        R = int(((1 - v_all) * arr).sum())
        H = int((v_all * (1 - arr)).sum())
        st = dict(overall_pct=round(float(arr.mean() * 100.0), 2), delta_pp=round(float((arr - v_all).mean() * 100.0), 2), R=R, H=H, **by_d)
        summary["arms"][arm] = st
        print(
            f"  {arm:27s} | All={st['overall_pct']:5.2f}% ({st['delta_pp']:+6.2f}pp, R/H={R:2d}/{H:2d}) "
            f"| SR={st['SR']:5.1f} PR={st['PR']:5.1f} IPA={st['IPA']:5.1f}"
        )
    save(args.out / "sec6_summary.json", summary)


if __name__ == "__main__":
    main()
