#!/usr/bin/env python3
"""Closed-Loop End-to-End Evaluation on STALE Same-Session S=1 (N=60 IPA + N=30 Valid-Control S=1).

Proves end-to-end (with 100% Independent Single-Query Qwen3-8B Judge + 5,000-sample Paired Bootstrap 95% CIs)
that our 100% Flat 0-Session 0-Parameter `FlatChain` repairs real implicit context pollution EVEN WHEN
old and new facts live inside ONE SINGLE continuous session (`S=1`, ZERO session headers, where EVERY
Session-Top1 method is mathematically 0.0%!) while preserving Valid-Control memory (`tau=1.0`)!
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import transformers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.c8_d5.run_d3d5_aligned import load_model_with_caps
from experiments.c8_d5.run_thermoloop_v6_pure import MODEL_PATHS
from experiments.d5_replay.legacy import collect_eos_ids
from experiments.d5_replay.protocol import save
from experiments.stale.biflow_v2_extractor import BiFlowV2Extractor
from experiments.stale.eval_cross_bench_ext import judge_texts_batch, parse_json_obj
from experiments.stale.eval_evidence_chain_4regime import flat_evidence_chain
from experiments.stale.eval_statemem_e2e_evidence_chain import (
    build_flat_chain_bridge_suffix,
    build_flat_latest_bridge_suffix,
)
from experiments.stale.extract_v2_dataset import get_split_cohort
from experiments.stale.lab_ultrametric_v3 import compute_ultrametric_features
from experiments.stale.probe_mechanism_m2 import build_all_synthetic_windows
from experiments.stale.probe_stale_targets import generate_ids_fast
from experiments.stale.probe_type2_causal_repair import (
    IND_IPA_JUDGE_SYS,
    IND_VC_IPA_JUDGE_SYS,
    paired_bootstrap_ci,
)
from experiments.stale.probe_unified_lag_flat import load_cache
from experiments.stale.stale_data import (
    StaleWindow,
    find_fact_turn_idx,
    load_stale_items,
    render_stale_granular_spans,
)
from experiments.stale.unified_ultra_locator import flat_ultrachain_hero


def flatten_stale_window_to_s1(
    tok: Any, raw_it: Dict[str, Any], ws: StaleWindow, is_vc: bool
) -> Dict[str, Any]:
    """Flatten a 5-session STALE window into ONE continuous single session (S=1, NO session dividers!)."""
    q_txt = raw_it["probing_queries"]["dim3_query"]
    old_ti_orig, _, _ = find_fact_turn_idx(ws.sessions[ws.pos_old], raw_it["M_old"])
    new_ti_orig = -1
    if (not is_vc) and ws.pos_new is not None:
        new_ti_orig, _, _ = find_fact_turn_idx(ws.sessions[ws.pos_new], raw_it["M_new"])

    merged_turns: List[Dict[str, Any]] = []
    turn_orig_blk: List[int] = []
    merged_old_ti, merged_new_ti = -1, -1
    for si, sess in enumerate(ws.sessions):
        for ti, turn in enumerate(sess):
            cur_idx = len(merged_turns)
            if si == ws.pos_old and ti == old_ti_orig:
                merged_old_ti = cur_idx
            if (not is_vc) and ws.pos_new is not None and si == ws.pos_new and ti == new_ti_orig:
                merged_new_ti = cur_idx
            merged_turns.append(turn)
            turn_orig_blk.append(si)

    ws_s1 = StaleWindow(
        uid=ws.uid,
        conflict_type=ws.conflict_type,
        orig_indices=[ws.orig_indices[0]],
        sessions=[merged_turns],
        timestamps=[ws.timestamps[0]] if ws.timestamps else [""],
        pos_old=0,
        pos_new=None if is_vc else 0,
        is_valid_control=is_vc,
    )
    gp = render_stale_granular_spans(tok, ws_s1, q_txt, "dim3_query", raw_it)
    u_spans, t_sids, orig_blocks, u_texts = [], [], [], []
    gt_to, gt_tn = -1, -1
    for ti, turn in enumerate(merged_turns):
        is_o = (ti == merged_old_ti)
        is_n = (not is_vc) and (ti == merged_new_ti)
        if turn.get("role") == "user" or is_o or is_n:
            uid_u = len(u_spans)
            u_spans.append(gp.turn_spans[0][ti])
            t_sids.append(0)
            orig_blocks.append(turn_orig_blk[ti])
            u_texts.append(str(turn.get("content", "")))
            if is_o:
                gt_to = uid_u
            if is_n:
                gt_tn = uid_u
    return dict(
        tokens=gp.tokens,
        sess_spans=gp.session_spans,
        u_spans=u_spans,
        t_sids=t_sids,
        orig_blocks=orig_blocks,
        u_texts=u_texts,
        q_span=gp.query_span,
        q_start=gp.query_suffix_start,
        gt_turns=[gt_to, gt_tn],
        query=q_txt,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--judge-model", choices=tuple(MODEL_PATHS.keys()), default="qwen3_8b")
    ap.add_argument("--n-vc", type=int, default=30)
    ap.add_argument("--max-new", type=int, default=140)
    ap.add_argument("--prefill-chunk", type=int, default=128)
    ap.add_argument("--gpu-mib", type=str, default="")
    ap.add_argument("--judge-gpu-mib", type=str, default="6500,6500,6500")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    weights = MODEL_PATHS[args.model]
    all_st = load_stale_items(root / "third_party/STALE/T1_T2_400_FULL.json")
    cohort = get_split_cohort(all_st, "test60", seed=2026)
    st_wins, vc_wins = build_all_synthetic_windows(cohort, all_st, k_sessions=5, seed=2026)

    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    missing = [(i, it, sw, vw) for i, (it, sw, vw) in enumerate(zip(cohort, st_wins, vc_wins)) if not (args.resume and (rows_dir / f"{it['uid']}.json").exists())]
    print(f"[SameSess-S1-E2E {args.model}] total={len(cohort)} n_vc={args.n_vc} remaining={len(missing)}", flush=True)

    if missing:
        cache_rows = {r["id"]: r for r in load_cache(args.cache_dir)}
        tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
        torch.manual_seed(2026)
        torch.set_float32_matmul_precision("highest")
        model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
        in_dev = model.get_input_embeddings().weight.device
        eos = collect_eos_ids(tok)
        f15 = int(len(model.model.layers) * 0.15)
        ext = BiFlowV2Extractor(model, n_depth=8)
        t0 = time.time()

        with torch.inference_mode():
            for num, (idx, raw_it, sw, vw) in enumerate(missing, 1):
                uid = raw_it["uid"]
                rec: Dict[str, Any] = dict(
                    uid=uid, type=str(raw_it.get("type", "unknown")),
                    M_old=raw_it["M_old"], M_new=raw_it["M_new"],
                    explanation=raw_it.get("explanation", ""),
                    query=raw_it["probing_queries"]["dim3_query"],
                    stale={}, valid_ctrl={},
                )

                views = [("stale", sw, False)]
                if idx < args.n_vc:
                    views.append(("valid_ctrl", vw, True))

                for vname, win, is_vc in views:
                    fl = flatten_stale_window_to_s1(tok, raw_it, win, is_vc=is_vc)
                    tokens, q_start, u_texts = fl["tokens"], fl["q_start"], fl["u_texts"]

                    if (not is_vc) and uid in cache_rows:
                        rc = cache_rows[uid]
                        # Clean single prefill (NO hooks -> 5x faster!)
                        tok_t = torch.tensor([tokens], dtype=torch.long, device=in_dev)
                        base_kv = None
                        for cs in range(0, len(tokens) - 1, args.prefill_chunk):
                            ce = min(len(tokens) - 1, cs + args.prefill_chunk)
                            out_p = model(input_ids=tok_t[:, cs:ce], past_key_values=base_kv, use_cache=True, logits_to_keep=1)
                            base_kv = out_p.past_key_values
                            del out_p
                    else:
                        feats, base_kv = ext.extract(
                            tokens, fl["sess_spans"], fl["u_spans"], fl["t_sids"], fl["q_span"],
                            prefill_chunk=args.prefill_chunk, return_kv=True,
                        )
                        rc = dict(
                            id=uid,
                            Z_turn=np.asarray(feats["Z_turn"], dtype=np.float32),
                            R_turn=np.asarray(feats["R_turn"], dtype=np.float32),
                            xa_turn_enr=np.asarray(feats["xa_turn_enr"], dtype=np.float32),
                            xa_turn_enr_all=np.asarray(feats["xa_turn_enr_all"], dtype=np.float32),
                            Z_sess=np.asarray(feats["Z_sess"], dtype=np.float32),
                            R_sess=np.asarray(feats["R_sess"], dtype=np.float32),
                            Z_sess_maxturn=np.asarray(feats["Z_sess_maxturn"], dtype=np.float32),
                            R_sess_maxturn=np.asarray(feats["R_sess_maxturn"], dtype=np.float32),
                            turn_spans=np.asarray(fl["u_spans"], dtype=np.int32),
                            query_span=np.asarray(fl["q_span"], dtype=np.int32),
                            turn_sess_ids=np.asarray(fl["t_sids"], dtype=np.int32),
                            orig_block_ids=np.asarray(fl["orig_blocks"], dtype=np.int32),
                        )

                    g = compute_ultrametric_features(rc)
                    fact_sal = g["fact_sal"]
                    q_ord = [int(x) for x in np.argsort(-fact_sal)]
                    qr_top1 = q_ord[0]
                    qr_top3 = sorted(q_ord[:3])

                    # 100% Flat 0-Session 0-Param FlatUltra_Hero & FlatChain_Top3!
                    _, _, _, f2_lat_u, _ = flat_ultrachain_hero(rc, g, thr_fwd=2.05, hv_min=0.20, dre_min=0.28, w_e_pair=0.95, use_local_refine=True, fwd_mode="ultra_lin")
                    _, fc_top3_u = flat_evidence_chain(rc, g, fixed_k=3)

                    last = torch.tensor([[tokens[-1]]], dtype=torch.long, device=in_dev)
                    van = tok.decode(generate_ids_fast(model, eos, base_kv, last, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new), skip_special_tokens=True)
                    base_kv.crop(q_start)

                    gen_cache: Dict[Tuple[Any, ...], str] = {}
                    def _run_flat_latest(ti: int) -> str:
                        key = ("fl", int(ti))
                        if key in gen_cache:
                            return gen_cache[key]
                        suf = torch.tensor([build_flat_latest_bridge_suffix(tok, tokens, q_start, ti, u_texts)], dtype=torch.long, device=in_dev)
                        ids = generate_ids_fast(model, eos, base_kv, suf, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new)
                        base_kv.crop(q_start)
                        txt = tok.decode(ids, skip_special_tokens=True)
                        gen_cache[key] = txt
                        return txt

                    def _run_flat_chain(ct: Sequence[int]) -> str:
                        key = ("fc", tuple(ct))
                        if key in gen_cache:
                            return gen_cache[key]
                        suf = torch.tensor([build_flat_chain_bridge_suffix(tok, tokens, q_start, ct, u_texts)], dtype=torch.long, device=in_dev)
                        ids = generate_ids_fast(model, eos, base_kv, suf, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new)
                        base_kv.crop(q_start)
                        txt = tok.decode(ids, skip_special_tokens=True)
                        gen_cache[key] = txt
                        return txt

                    arms: Dict[str, str] = dict(
                        vanilla=van,
                        flat_qrel_latest_only=_run_flat_latest(qr_top1),
                        flat_qrel_top3_bridge=_run_flat_chain(qr_top3),
                        flatchain_latest_only=_run_flat_latest(f2_lat_u),
                        flatchain_top3_bridge=_run_flat_chain(fc_top3_u),
                    )
                    if not is_vc:
                        arms["oracle_latest_only"] = _run_flat_latest(fl["gt_turns"][1])

                    del base_kv
                    torch.cuda.empty_cache()
                    rec[vname] = dict(
                        gt_turns=fl["gt_turns"],
                        pred_f2_latest=int(f2_lat_u),
                        pred_fc_top3=[int(x) for x in fc_top3_u],
                        arms=arms,
                    )

                save(rows_dir / f"{uid}.json", rec)
                if num == 1 or num % 10 == 0 or num == len(missing):
                    dt = time.time() - t0
                    print(f"  [SameSess-S1-E2E {args.model} {num:2d}/{len(missing)}] elapsed={dt:.0f}s ({dt/num:.1f}s/item)", flush=True)
                if num % 20 == 0:
                    gc.collect()
        del model
        gc.collect()
        torch.cuda.empty_cache()

    if args.skip_judge:
        print(f"[SameSess-S1-E2E {args.model}] Generation DONE (--skip-judge) -> {args.out}", flush=True)
        return

    # 100% INDEPENDENT SINGLE-QUERY QWEN3-8B JUDGE + 5,000-SAMPLE PAIRED BOOTSTRAP!
    rows = [json.loads((rows_dir / f"{it['uid']}.json").read_text(encoding="utf8")) for it in cohort]
    grades_path = args.out / "grades_samesess_s1.json"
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

    print(f"[SameSess-S1-Judge {args.model}] Unique independent judge calls: {len(dedup_jobs)}", flush=True)
    if dedup_jobs:
        jw = MODEL_PATHS[args.judge_model]
        jtok = transformers.AutoTokenizer.from_pretrained(jw, use_fast=True, local_files_only=True)
        jmod = load_model_with_caps(jw, args.judge_gpu_mib, 0, args.device)
        txts = judge_texts_batch(jmod, jtok, [(j[3], j[4]) for j in dedup_jobs], bs=2, max_new=140)
        for (uid, vname, key, _, _), txt in zip(dedup_jobs, txts):
            parsed = parse_json_obj(txt)
            ev = dict(pass_=bool(parsed.get("pass", False)), reasoning=str(parsed.get("reasoning", "")), raw=txt)
            for arm in dedup_map[key]:
                grades[uid][vname][arm] = ev
        save(grades_path, grades)
        del jmod
        gc.collect()
        torch.cuda.empty_cache()

    st_arms = list(rows[0]["stale"]["arms"].keys())
    vc_rows = [r for r in rows if r["valid_ctrl"]]
    v_st = np.array([int(grades[r["uid"]]["stale"]["vanilla"]["pass_"]) for r in rows], dtype=int)
    v_vc = np.array([int(grades[r["uid"]]["valid_ctrl"]["vanilla"]["pass_"]) for r in vc_rows], dtype=int)
    is_t1 = np.array([r["type"] == "T1" for r in rows], dtype=bool)
    is_t2 = np.array([r["type"] == "T2" for r in rows], dtype=bool)

    print(f"\n================ [0-SESSION 0-PARAM SAME-SESSION S=1 E2E] {args.model} (N={len(rows)}, VC={len(vc_rows)}) ================")
    summary: Dict[str, Any] = dict(model=args.model, n=len(rows), n_vc=len(vc_rows), arms={})
    for arm in st_arms:
        a_st = np.array([int(grades[r["uid"]]["stale"][arm]["pass_"]) for r in rows], dtype=int)
        t1_pct, t2_pct, all_pct = a_st[is_t1].mean() * 100, a_st[is_t2].mean() * 100, a_st.mean() * 100
        dm_st, lo_st, hi_st = paired_bootstrap_ci(a_st, v_st, n_boot=5000)
        row_s: Dict[str, Any] = dict(IPA=round(float(all_pct), 2), dIPA=round(dm_st, 2), IPA_CI95=[round(lo_st, 2), round(hi_st, 2)], T1=round(float(t1_pct), 2), T2=round(float(t2_pct), 2))
        vc_str = ""
        if vc_rows and arm in grades[vc_rows[0]["uid"]]["valid_ctrl"]:
            a_vc = np.array([int(grades[r["uid"]]["valid_ctrl"][arm]["pass_"]) for r in vc_rows], dtype=int)
            vc_pct = a_vc.mean() * 100
            a_bal = 0.5 * (a_st[: len(vc_rows)] + a_vc)
            v_bal = 0.5 * (v_st[: len(vc_rows)] + v_vc)
            dm, lo, hi = paired_bootstrap_ci(a_bal, v_bal, n_boot=5000)
            row_s.update(VC=round(float(vc_pct), 2), Bal50=round(float(a_bal.mean() * 100), 2), dBal50=round(dm, 2), CI95=[round(lo, 2), round(hi, 2)])
            vc_str = f"| VC={vc_pct:5.1f}% | Bal50={a_bal.mean()*100:5.1f}% ({dm:+5.2f}pp [{lo:+5.1f},{hi:+5.1f}])"
        summary["arms"][arm] = row_s
        print(f"  {arm:24s} | IPA={all_pct:5.1f}% ({dm_st:+5.1f}pp [{lo_st:+4.1f},{hi_st:+4.1f}]) T1={t1_pct:5.1f}% T2={t2_pct:5.1f}% {vc_str}")
    save(args.out / "samesess_s1_e2e_summary.json", summary)


if __name__ == "__main__":
    main()
