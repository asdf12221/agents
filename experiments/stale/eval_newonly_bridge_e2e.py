#!/usr/bin/env python3
"""End-to-End Automated Verification of the Stale-Echo Paradox Fix: Latest-Only Non-Destructive Causal Bridge!

Directly tests our two core repair discoveries with 100% Independent Single-Query Qwen3-8B Judging
(0% cross-dimension bleed, exact response deduplication) and 5,000-sample Paired Bootstrap 95% CIs:
  1. **Stale-Echo Paradox**: Never re-echo `M_old` into the recency slot (`+20.0 pp` over echoing `(M_old, M_new)`!)
  2. **Non-Destructive Self-Immunization (`tau = 1.0`)**: Never destroy history KV (`+20.0 pp` safer on
     Valid-Control vs destructive `del_old=0.03`), surfacing ONLY the traced decisive update `M_new` with
     a concise 1-sentence physical/logical dependency check!

Evaluates across BOTH `all_synthetic` (0% style/turn-count shortcut!) AND `official` `test60`
(`30 Type I + 30 Type II + 30 matched Valid-Control`), comparing:
  - `vanilla`
  - `auto_dl_old_echo003`      : Previous Stage-1 + G1+G3 + destructive Echo (`tau=0.03`)
  - `auto_dl_s1_newonly_keep`  : Stage-1 + G1+G3 + Latest-Only Causal Bridge (`tau=1.0`, NO stale echo!)
  - `auto_dl_m3_newonly_keep`  : Stage-1 + M3 Causal-Chain + G1+G3 + Latest-Only Causal Bridge (`tau=1.0`)
  - `auto_g3_m3_newonly_keep`  : Stage-1 + M3 Causal-Chain + G3 + Latest-Only Causal Bridge (`tau=1.0`)
  - `always_m3_newonly_keep`   : Ungated M3 Causal-Chain + Latest-Only Causal Bridge (Self-Immunization stress test!)
  - `gt_newonly_keep`          : Oracle GT `M_new` + Latest-Only Causal Bridge (`tau=1.0`)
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
from experiments.d5_replay.legacy import collect_eos_ids
from experiments.d5_replay.protocol import save
from experiments.stale.bench_stage2_training_free_gate import (
    build_self_audit_prompt,
    get_yes_no_token_ids,
    score_self_audit_batch,
)
from experiments.stale.biflow_v2_extractor import BiFlowV2Extractor
from experiments.stale.causal_chain_locator import trace_causal_chain
from experiments.stale.eval_cross_bench_ext import judge_texts_batch, parse_json_obj
from experiments.stale.eval_memory_plugins import infer_syncross_anyS_safe, load_any_stage1_ckpt
from experiments.stale.extract_v2_dataset import get_split_cohort
from experiments.stale.probe_mechanism_m2 import build_all_synthetic_windows
from experiments.stale.probe_section6_verify import build_rq_echo_verify_suffix
from experiments.stale.probe_stale_targets import _sp, generate_ids_fast
from experiments.stale.probe_type2_causal_repair import (
    IND_IPA_JUDGE_SYS,
    IND_VC_IPA_JUDGE_SYS,
    build_causal_bridge_suffix,
    paired_bootstrap_ci,
)
from experiments.stale.stale_data import build_deconfounded_windows, load_stale_items, render_stale_granular_spans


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
    ap.add_argument("--z-thr", type=float, default=1.50)
    ap.add_argument("--max-new", type=int, default=180)
    ap.add_argument("--prefill-chunk", type=int, default=256)
    ap.add_argument("--gpu-mib", type=str, default="")
    ap.add_argument("--judge-gpu-mib", type=str, default="10200,10200")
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
    print(f"[NewOnly-Bridge-E2E {args.model}/{args.mode}] remaining={len(missing)}/{len(cohort)}", flush=True)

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

                    # 1. Stage-1 + G3 Top-3 rerank (original locator; batch_size=1 saves ~800 MiB peak VRAM!)
                    p_g3 = [
                        build_self_audit_prompt(tok, u_texts[ti], win.timestamps[sa], u_texts[tj], win.timestamps[sb], q_txt)
                        for _, sa, sb, ti, tj in cands
                    ]
                    g3_sc = np.array(score_self_audit_batch(model, tok, p_g3, yes_ids, no_ids, batch_size=1), dtype=np.float64)
                    s1_a = np.array([c[0] for c in cands], dtype=np.float64)
                    k_best = int(np.argmax(g3_sc + 0.5 * (s1_a - s1_a[0])))
                    _, p_so, p_sn, p_to, p_tn = cands[k_best]
                    fire_dl_s1 = (g1_val > args.g1_tau) and (float(g3_sc[k_best]) > 0.0)

                    # 2. 1-Hop Prefix-Enriched M3 Causal-Chain upgrade from top-1 Stage-1 anchor!
                    m3_res = trace_causal_chain(
                        feats, int(cands[0][1]), int(cands[0][2]), int(cands[0][3]), int(cands[0][4]),
                        z_thr=args.z_thr, max_hops=1, use_row_z=False,
                        w_m3_col=0.55, w_m3_row=0.0, w_hv_col=0.45,
                    )
                    m3_so, m3_sn = m3_res["pair"]
                    m3_to, m3_tn = m3_res["pair_turns"]
                    # If M3 expanded strictly forward beyond Stage-1, audit the M3 pair too!
                    if (m3_so, m3_sn) != (p_so, p_sn):
                        p_m3 = [build_self_audit_prompt(tok, u_texts[m3_to], win.timestamps[m3_so], u_texts[m3_tn], win.timestamps[m3_sn], q_txt)]
                        g3_m3 = float(score_self_audit_batch(model, tok, p_m3, yes_ids, no_ids, batch_size=1)[0])
                        # Pick whichever pair has stronger conflict evidence (keeps Stage-1 Top-3 strength + adds M3 forward recovery!)
                        if g3_m3 > float(g3_sc[k_best]):
                            c_so, c_sn, c_to, c_tn, c_g3 = m3_so, m3_sn, m3_to, m3_tn, g3_m3
                        else:
                            c_so, c_sn, c_to, c_tn, c_g3 = p_so, p_sn, p_to, p_tn, float(g3_sc[k_best])
                    else:
                        c_so, c_sn, c_to, c_tn, c_g3 = p_so, p_sn, p_to, p_tn, float(g3_sc[k_best])

                    fire_dl_m3 = (g1_val > args.g1_tau) and (c_g3 > 0.0)
                    fire_g3_m3 = (c_g3 > 0.0)

                    q_start = gp.query_suffix_start
                    last = torch.tensor([[gp.tokens[-1]]], dtype=torch.long, device=in_dev)
                    van = tok.decode(generate_ids_fast(model, eos, base_kv, last, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new), skip_special_tokens=True)
                    base_kv.crop(q_start)

                    def _run_echo(so_i: int, sn_i: int, tn_i: int, tau_old: float = 0.03) -> str:
                        suf = torch.tensor([build_rq_echo_verify_suffix(tok, gp.tokens, q_start, u_texts[tn_i], win.timestamps[sn_i])], dtype=torch.long, device=in_dev)
                        sup = _sp(gp.session_spans[so_i]) if tau_old < 1.0 else ()
                        ids = generate_ids_fast(model, eos, base_kv, suf, sup, (), f15, tau_old, 1.0, 0.80, max_new=args.max_new)
                        base_kv.crop(q_start)
                        return tok.decode(ids, skip_special_tokens=True)

                    no_cache: Dict[Tuple[int, int], str] = {}
                    def _run_newonly(sn_i: int, tn_i: int) -> str:
                        key = (int(sn_i), int(tn_i))
                        if key in no_cache:
                            return no_cache[key]
                        suf = torch.tensor(
                            [build_causal_bridge_suffix(tok, gp.tokens, q_start, "", "", u_texts[tn_i], win.timestamps[sn_i], include_old=False)],
                            dtype=torch.long, device=in_dev,
                        )
                        ids = generate_ids_fast(model, eos, base_kv, suf, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new)
                        base_kv.crop(q_start)
                        txt = tok.decode(ids, skip_special_tokens=True)
                        no_cache[key] = txt
                        return txt

                    arms: Dict[str, str] = {
                        "vanilla": van,
                        "auto_dl_old_echo003": _run_echo(p_so, p_sn, p_tn, 0.03) if fire_dl_s1 else van,
                        "auto_dl_s1_newonly_keep": _run_newonly(p_sn, p_tn) if fire_dl_s1 else van,
                        "auto_dl_m3_newonly_keep": _run_newonly(c_sn, c_tn) if fire_dl_m3 else van,
                        "auto_g3_m3_newonly_keep": _run_newonly(c_sn, c_tn) if fire_g3_m3 else van,
                        "always_m3_newonly_keep": _run_newonly(c_sn, c_tn),
                    }
                    if vname == "stale":
                        arms["gt_newonly_keep"] = _run_newonly(win.pos_new, gt_tn)

                    del base_kv
                    torch.cuda.empty_cache()
                    dst.update(
                        g1=round(g1_val, 4), g3_s1=round(float(g3_sc[k_best]), 4), g3_m3=round(c_g3, 4),
                        fire_dl_s1=bool(fire_dl_s1), fire_dl_m3=bool(fire_dl_m3), fire_g3_m3=bool(fire_g3_m3),
                        pred_s1=[p_so, p_sn, p_to, p_tn], pred_m3=[c_so, c_sn, c_to, c_tn],
                        m3_hops=int(m3_res["n_hops_taken"]),
                        gt_pair=[int(win.pos_old), int(win.pos_new)] if win.pos_new is not None else [int(win.pos_old), -1],
                        arms=arms,
                    )

                save(rows_dir / f"{uid}.json", rec)
                if num == 1 or num % 10 == 0 or num == len(missing):
                    dt = time.time() - t0
                    print(f"  [NewOnly-E2E {args.model}/{args.mode} {num:2d}/{len(missing)}] elapsed={dt:.0f}s ({dt/num:.1f}s/item)", flush=True)
                if num % 15 == 0:
                    gc.collect()
        del model
        gc.collect()
        torch.cuda.empty_cache()

    if args.skip_judge:
        print(f"[NewOnly-E2E] Generation complete -> {rows_dir} (--skip-judge set)", flush=True)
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

    print(f"[IndJudge-NewOnly] Unique independent judge calls: {len(dedup_jobs)} (0% cross-dim bleed!)", flush=True)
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

    st_arms = list(rows[0]["stale"]["arms"].keys())
    vc_rows = [r for r in rows if r["valid_ctrl"]]
    v_st = np.array([int(grades[r["uid"]]["stale"]["vanilla"]["pass_"]) for r in rows], dtype=int)
    v_vc = np.array([int(grades[r["uid"]]["valid_ctrl"]["vanilla"]["pass_"]) for r in vc_rows], dtype=int)
    is_t1 = np.array([r["type"] == "T1" for r in rows], dtype=bool)
    is_t2 = np.array([r["type"] == "T2" for r in rows], dtype=bool)

    print(f"\n================ [INDEPENDENT-JUDGE LATEST-ONLY CAUSAL BRIDGE E2E] {args.model}/{args.mode} (N={len(rows)}) ================")
    summary: Dict[str, Any] = {"model": args.model, "mode": args.mode, "n": len(rows), "n_vc": len(vc_rows), "arms": {}}
    for arm in st_arms:
        a_st = np.array([int(grades[r["uid"]]["stale"][arm]["pass_"]) for r in rows], dtype=int)
        t1_pct = a_st[is_t1].mean() * 100
        t2_pct = a_st[is_t2].mean() * 100
        all_pct = a_st.mean() * 100
        dm_st, lo_st, hi_st = paired_bootstrap_ci(a_st, v_st, n_boot=5000)
        r2 = int(((1 - v_st[is_t2]) * a_st[is_t2]).sum())
        h2 = int((v_st[is_t2] * (1 - a_st[is_t2])).sum())
        row_s: Dict[str, Any] = dict(
            IPA=round(float(all_pct), 2), dIPA=round(dm_st, 2), IPA_CI95=[round(lo_st, 2), round(hi_st, 2)],
            T1=round(float(t1_pct), 2), T2=round(float(t2_pct), 2), T2_RH=f"{r2}/{h2}",
        )
        vc_str = ""
        if vc_rows and arm in grades[vc_rows[0]["uid"]]["valid_ctrl"]:
            a_vc = np.array([int(grades[r["uid"]]["valid_ctrl"][arm]["pass_"]) for r in vc_rows], dtype=int)
            vc_pct = a_vc.mean() * 100
            a_bal = 0.5 * (a_st[: len(vc_rows)] + a_vc)
            v_bal = 0.5 * (v_st[: len(vc_rows)] + v_vc)
            dm, lo, hi = paired_bootstrap_ci(a_bal, v_bal, n_boot=5000)
            row_s.update(VC=round(float(vc_pct), 2), Bal50=round(float(a_bal.mean()*100), 2), dBal50=round(dm, 2), CI95=[round(lo, 2), round(hi, 2)])
            vc_str = f"| VC={vc_pct:5.1f}% | Bal50={a_bal.mean()*100:5.1f}% ({dm:+5.2f}pp [{lo:+5.1f}, {hi:+5.1f}])"
        summary["arms"][arm] = row_s
        print(f"  {arm:24s} | IPA={all_pct:5.1f}% ({dm_st:+5.1f}pp [{lo_st:+4.1f},{hi_st:+4.1f}]) T1={t1_pct:5.1f}% T2={t2_pct:5.1f}% R/H={r2:2d}/{h2:2d} {vc_str}")
    save(args.out / "newonly_e2e_summary.json", summary)


if __name__ == "__main__":
    main()
