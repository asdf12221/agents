#!/usr/bin/env python3
"""Fast Localization-Only Plug-In Benchmark Over 4 Mainstream Memory Libraries (BM25, Dense-RAG, Mem0, A-MEM).

ZERO slow answer text decoding, ZERO 8B Judge (`return_kv=False`)!
Tests BOTH:
  1. Write-Time & Retrieval-Time Failure of Mainstream Memory Libraries on Implicit Conflict:
     - `HitOld%`, `HitNew%`, `CoRetrieved(Both)%`
     - `Mem0` verbatim `USER_MEMORY_EXTRACTION_PROMPT` + `DEFAULT_UPDATE_MEMORY_PROMPT` write-time
       `OldDeleted% / OldUpdated% / OldSurvived%` failure rate on implicit conflicts!
     - `A-MEM` verbatim Zettelkasten graph edges + 1-hop `search_agentic` co-retrieval rate!
  2. Our Drop-In Read-Time Stage-1 Pure Locator (ZERO retraining!) + Stage-2 Training-Free Gate
     directly inside each library's chronologically ordered retrieved memories `M_ret`, compared
     against `Random`, `BM25_Top2`, `Dense_Top2`, and `ZeroParam_Phys` inside the EXACT SAME `M_ret`!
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
from experiments.stale.bench_stage2_g3_refine import prompt_strict_pair
from experiments.stale.bench_stage2_training_free_gate import (
    build_self_audit_prompt,
    get_yes_no_token_ids,
    score_self_audit_batch,
)
from experiments.stale.biflow_v2_extractor import BiFlowV2Extractor
from experiments.stale.eval_cross_bench_ext import render_multi_session_spans, statemem_row_to_sessions
from experiments.stale.eval_loc_only_crossbench import _exact_random_hits, _top2_ordered, compute_zeroparam_top3
from experiments.stale.eval_memory_plugins import (
    EMBED_MODEL_PATH,
    LocalQwenEmbedder,
    bm25_scores,
    build_amem_store,
    build_bm25_store,
    build_mem0_store,
    infer_syncross_anyS_safe,
    load_any_stage1_ckpt,
    retrieve_amem_agentic,
    retrieve_bm25,
    retrieve_dense,
)
from experiments.stale.extract_v2_dataset import get_split_cohort
from experiments.stale.judge_stale import auroc
from experiments.stale.probe_mechanism_m2 import build_all_synthetic_windows
from experiments.stale.stale_data import DIM_SHORT, build_deconfounded_windows, load_stale_items, select_evidence_window


def localize_retrieved_only(
    model: Any,
    tok: Any,
    ext: BiFlowV2Extractor,
    ws_mods: List[Any],
    cross_mods: List[Any],
    feat_idx: List[int],
    embedder: Optional[LocalQwenEmbedder],
    yes_ids: List[int],
    no_ids: List[int],
    retrieved: List[Dict[str, Any]],
    question: str,
    sys_prompt: str,
    with_g3: bool = True,
    prefill_chunk: int = 512,
) -> Dict[str, Any]:
    S = len(retrieved)
    old_slots = [i for i, it in enumerate(retrieved) if it.get("is_old")]
    new_slots = [i for i, it in enumerate(retrieved) if it.get("is_new")]
    hit_old, hit_new = bool(old_slots), bool(new_slots)
    hit_both = bool(hit_old and hit_new)

    if S < 2:
        return dict(
            S=S, old_slots=old_slots, new_slots=new_slots,
            hit_old=hit_old, hit_new=hit_new, hit_both=hit_both,
            bm25_p1=[-1, -1], dense_p1=[-1, -1], zp_p1=[-1, -1],
            s1_t3=[], g1=0.0,
        )

    # Rerank baselines inside M_ret (enforcing identical strict temporal causality t_a < t_b for fair comparison!)
    src_sids = [int(it["sess_idx"]) for it in retrieved]
    def _top2_cross_ts(scores: np.ndarray) -> List[int]:
        ord_i = np.argsort(-scores)
        for i in range(len(ord_i)):
            for j in range(i + 1, len(ord_i)):
                a, b = int(ord_i[i]), int(ord_i[j])
                if src_sids[a] != src_sids[b]:
                    return [a, b] if a < b else [b, a]
        return list(_top2_ordered(scores))

    ret_docs = [it["text"] for it in retrieved]
    bm_sc = bm25_scores(ret_docs, question)
    bm_pair = _top2_cross_ts(bm_sc)
    # Built-in Turn-Count + BM25 Shortcut Audit (verifies 0% turn-count leakage!)
    u_cnts = np.array([len(it["turns"]) for it in retrieved], dtype=np.float64)
    tc_key = -u_cnts * 1e4 + bm_sc  # shortest turn-count first, tie-broken by BM25!
    tc_bm25_pair = _top2_cross_ts(tc_key)
    dense_pair = [-1, -1]
    if embedder is not None:
        dv = embedder.encode(ret_docs, batch_size=16)
        qv = embedder.encode([question], batch_size=1)[0]
        dense_pair = _top2_cross_ts(dv @ qv)

    sessions_ret = [it["turns"] for it in retrieved]
    dates_ret = [it["ts"] for it in retrieved]
    gp = render_multi_session_spans(tok, sessions_ret, dates_ret, question, sys_prompt)
    feats, _ = ext.extract(
        gp["tokens"], gp["session_spans"], gp["u_spans"], gp["t_sids"], gp["query_span"],
        prefill_chunk=prefill_chunk, return_kv=False,
    )
    zp_t3_raw = compute_zeroparam_top3(feats)
    zp_t3 = [p for p in zp_t3_raw if src_sids[p[0]] != src_sids[p[1]]] or zp_t3_raw
    s1 = infer_syncross_anyS_safe(feats, ws_mods, cross_mods, feat_idx, top_k=3, source_sids=src_sids)
    cands = s1["cands"]
    g1_val = float(s1["g1_absr2_e"])

    g3_info: Dict[str, Any] = {}
    if with_g3:
        k_c = len(cands)
        p_batch = []
        for _, sa, sb, ti, tj in cands:
            p_batch.append(build_self_audit_prompt(tok, gp["u_texts"][ti], dates_ret[sa], gp["u_texts"][tj], dates_ret[sb], question))
        for _, sa, sb, ti, tj in cands:
            p_batch.append(prompt_strict_pair(tok, gp["u_texts"][ti], dates_ret[sa], gp["u_texts"][tj], dates_ret[sb], question))
        sc = score_self_audit_batch(model, tok, p_batch, yes_ids, no_ids, batch_size=len(p_batch))
        go = np.array(sc[:k_c], dtype=np.float64)
        gs = np.array(sc[k_c:], dtype=np.float64)
        gd = 0.5 * (go + gs)
        s1_a = np.array([c[0] for c in cands], dtype=np.float64)
        s1_rel = s1_a - s1_a[0]
        ko = int(np.argmax(go + 0.5 * s1_rel))
        kd = int(np.argmax(gd + 0.5 * s1_rel))
        ks = int(np.argmax(gs + 0.5 * s1_rel))
        g3_info = dict(
            p_o3=[int(cands[ko][1]), int(cands[ko][2])], sc_o3=round(float(go[ko]), 4),
            p_d3=[int(cands[kd][1]), int(cands[kd][2])], sc_d3=round(float(gd[kd]), 4),
            p_s3=[int(cands[ks][1]), int(cands[ks][2])], sc_s3=round(float(gs[ks]), 4),
        )

    return dict(
        S=S, n_tok=len(gp["tokens"]), old_slots=old_slots, new_slots=new_slots,
        hit_old=hit_old, hit_new=hit_new, hit_both=hit_both,
        bm25_p1=bm_pair, tc_bm25_p1=tc_bm25_pair, dense_p1=dense_pair,
        zp_p1=list(zp_t3[0]), zp_t3=[list(x) for x in zp_t3],
        s1_t3=[[int(c[1]), int(c[2])] for c in cands],
        g1=round(g1_val, 4),
        **g3_info,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--bench", choices=("stale", "statemem"), required=True)
    ap.add_argument("--backend", choices=("bm25", "dense_rag", "mem0", "amem"), required=True)
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--stage1-ckpt", type=Path, required=True)
    ap.add_argument("--haystack-k", type=int, default=20)
    ap.add_argument("--stale-mode", choices=("all_synthetic", "matched_official", "raw_official"), default="all_synthetic")
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--dims", type=str, default="dim1_query,dim2_query,dim3_query")
    ap.add_argument("--statemem-subset", choices=("A", "n60"), default="n60")
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--n-valid", type=int, default=30)
    ap.add_argument("--with-g3", action="store_true")
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--gpu-mib", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--embed-device", type=str, default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    weights = MODEL_PATHS[args.model]
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    dims = [d.strip() for d in args.dims.split(",") if d.strip()]

    if args.bench == "stale":
        all_items = load_stale_items(root / "third_party/STALE/T1_T2_400_FULL.json")
        cohort = get_split_cohort(all_items, "test60", seed=2026)[: args.limit]
        ids = [it["uid"] for it in cohort]
        if args.stale_mode == "all_synthetic":
            stale_wins, valid_wins = build_all_synthetic_windows(cohort, all_items, k_sessions=args.haystack_k, seed=2026)
        elif args.stale_mode == "matched_official":
            stale_wins, valid_wins = build_deconfounded_windows(cohort, k_sessions=args.haystack_k, match_length=True, seed=2026)
        else:
            stale_wins = [select_evidence_window(it, k_sessions=args.haystack_k, seed=2026, valid_control=False) for it in cohort]
            valid_wins = [select_evidence_window(it, k_sessions=args.haystack_k, seed=2026, valid_control=True) for it in cohort]
    else:
        ext_root = root / "third_party/ext_benches/StateMemBench"
        files = [ext_root / "set_a.jsonl"] if args.statemem_subset == "A" else [ext_root / "set_a.jsonl", ext_root / "set_b.jsonl"]
        cohort = []
        for fp in files:
            for ln in fp.read_text(encoding="utf8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("in_wrapper_subset"):
                    cohort.append(r)
        cohort = cohort[: args.limit]
        ids = [it["id"] for it in cohort]

    missing = [(i, it, iid) for i, (it, iid) in enumerate(zip(cohort, ids)) if not (args.resume and (rows_dir / f"{iid}.json").exists())]
    print(f"[LocPlugin-{args.bench}/{args.backend}] model={args.model} remaining={len(missing)}/{len(cohort)} | K={args.haystack_k} top_k={args.top_k} | g3={args.with_g3}", flush=True)

    if missing:
        tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
        yes_ids, no_ids = get_yes_no_token_ids(tok) if args.with_g3 else ([], [])
        torch.manual_seed(2026)
        torch.set_float32_matmul_precision("highest")
        model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
        in_dev = model.get_input_embeddings().weight.device
        ext = BiFlowV2Extractor(model, n_depth=8)
        ws_mods, cross_mods, feat_idx, _ = load_any_stage1_ckpt(args.stage1_ckpt)
        emb_dev = args.embed_device if args.embed_device else str(in_dev)
        embedder = LocalQwenEmbedder(EMBED_MODEL_PATH, device=emb_dev)
        extract_cache: Dict[str, Any] = {}
        t0 = time.time()

        def _build_and_ret(sessions, dates, old_s, new_s, sks, queries, gran, u_only):
            if args.backend == "bm25":
                st = build_bm25_store(sessions, dates, old_s, new_s, granularity=gran)
                return [retrieve_bm25(st, q, k=args.top_k) for q in queries], st.stats
            if args.backend == "dense_rag":
                st = build_bm25_store(sessions, dates, old_s, new_s, granularity=gran)
                vecs = embedder.encode([x["text"] for x in st.items], batch_size=16)
                return [retrieve_dense(st, embedder, vecs, q, k=args.top_k) for q in queries], st.stats
            if args.backend == "mem0":
                st, vecs = build_mem0_store(model, tok, embedder, sessions, dates, old_s, new_s, extract_cache, sks, user_only_extract=u_only)
                return [retrieve_dense(st, embedder, vecs, q, k=args.top_k) for q in queries], st.stats
            st, vecs, G = build_amem_store(model, tok, embedder, sessions, dates, old_s, new_s, extract_cache, sks)
            return [retrieve_amem_agentic(st, embedder, vecs, G, q, k=args.top_k) for q in queries], st.stats

        with torch.inference_mode():
            for num, (idx_c, it, iid) in enumerate(missing, 1):
                if args.bench == "stale":
                    ws, wv = stale_wins[idx_c], valid_wins[idx_c]
                    rec: Dict[str, Any] = dict(uid=iid, type=str(it.get("type", "unknown")), stale_dims={}, valid_dims={}, store_stats={})
                    views = [("stale", ws, rec["stale_dims"])]
                    if idx_c < args.n_valid:
                        views.append(("valid_ctrl", wv, rec["valid_dims"]))
                    for vname, win, dst in views:
                        sess_l = [[("User" if m["role"] == "user" else "Assistant", str(m["content"])) for m in s] for s in win.sessions]
                        sks = [f"{iid}::orig_{oi}" for oi in win.orig_indices]
                        old_s = [win.pos_old]
                        new_s = [win.pos_new] if win.pos_new is not None else []
                        q_list = [it["probing_queries"][dk] for dk in dims]
                        rets, st_stats = _build_and_ret(sess_l, win.timestamps, old_s, new_s, sks, q_list, "session", True)
                        rec["store_stats"][vname] = st_stats
                        for dk, q_txt, ret_mems in zip(dims, q_list, rets):
                            sys_p = "You are a helpful assistant reviewing retrieved memories."
                            dst[dk] = localize_retrieved_only(
                                model, tok, ext, ws_mods, cross_mods, feat_idx, embedder, yes_ids, no_ids,
                                ret_mems, q_txt, sys_p, with_g3=args.with_g3, prefill_chunk=args.prefill_chunk,
                            )
                else:
                    sessions, dates, ev_sess = statemem_row_to_sessions(it)
                    q_txt = it["question"]
                    sks = [f"{iid}::s{si}" for si in range(len(sessions))]
                    old_s = ev_sess[:-1] if len(ev_sess) >= 2 else ev_sess
                    new_s = [ev_sess[-1]] if ev_sess else []
                    gran = "turn" if args.backend in ("bm25", "dense_rag") else "session"
                    rets, st_stats = _build_and_ret(sessions, dates, old_s, new_s, sks, [q_txt], gran, False)
                    res = localize_retrieved_only(
                        model, tok, ext, ws_mods, cross_mods, feat_idx, embedder, yes_ids, no_ids,
                        rets[0], q_txt, "You are tracking evolving state from retrieved memories.",
                        with_g3=args.with_g3, prefill_chunk=args.prefill_chunk,
                    )
                    rec = dict(id=iid, mode=it["mode"], anti_trap=bool(it["anti_trap"]), event_sessions=ev_sess, store_stats=st_stats, **res)
                save(rows_dir / f"{iid}.json", rec)
                if num == 1 or num % 10 == 0 or num == len(missing):
                    dt = time.time() - t0
                    print(f"  [LocPlugin-{args.bench}/{args.backend} {num:3d}/{len(missing)}] elapsed={dt:.0f}s ({dt/num:.1f}s/item)", flush=True)
                if num % 15 == 0:
                    torch.cuda.empty_cache()
                    gc.collect()
        del model, embedder
        gc.collect()
        torch.cuda.empty_cache()

    # Complete Localization & Write-Time/Retrieval Diagnostic Report!
    rows = [json.loads((rows_dir / f"{iid}.json").read_text(encoding="utf8")) for iid in ids]

    def _hit_pair(cell: Dict[str, Any], pair: Sequence[int]) -> bool:
        return (pair[0] in cell["old_slots"] and pair[1] in cell["new_slots"])

    def _hit_unordered(cell: Dict[str, Any], pair: Sequence[int]) -> bool:
        ev = set(cell["old_slots"]) | set(cell["new_slots"])
        return (pair[0] in ev and pair[1] in ev and pair[0] != pair[1])

    summary: Dict[str, Any] = {"bench": args.bench, "backend": args.backend, "model": args.model, "n": len(rows)}
    if args.bench == "stale":
        print(f"\n================ [LOC-PLUGIN STALE / {args.backend.upper()} / {args.model}] (K={args.haystack_k}->top{args.top_k}, N={len(rows)}) ================")
        if args.backend == "mem0":
            ss = [r["store_stats"]["stale"] for r in rows]
            m0 = dict(
                old_del=round(float(np.mean([s["old_deleted_on_new"] for s in ss])*100), 1),
                old_upd=round(float(np.mean([s["old_updated_on_new"] for s in ss])*100), 1),
                old_surv=round(float(np.mean([s["old_survived"] for s in ss])*100), 1),
                new_stored=round(float(np.mean([s["new_stored"] for s in ss])*100), 1),
                avg_mem=round(float(np.mean([s["n_stored"] for s in ss])), 1),
            )
            summary["mem0_write"] = m0
            print(f"  [Mem0 Write-Time Audit] OldDeleted={m0['old_del']}% OldUpdated={m0['old_upd']}% OldSurvived={m0['old_surv']}% NewStored={m0['new_stored']}% (avg {m0['avg_mem']} mems)")
        elif args.backend == "amem":
            ss = [r["store_stats"]["stale"] for r in rows]
            summary["amem_graph"] = dict(avg_edges=round(float(np.mean([s["n_edges"] for s in ss])), 1), avg_evolved=round(float(np.mean([s["n_evolved"] for s in ss])), 1))
            print(f"  [A-MEM Graph Audit] avg_edges={summary['amem_graph']['avg_edges']} avg_evolved={summary['amem_graph']['avg_evolved']}")

        summary["dims"] = {}
        for dk in dims:
            ds = DIM_SHORT[dk]
            cells = [r["stale_dims"][dk] for r in rows]
            vc_cells = [r["valid_dims"][dk] for r in rows if r["valid_dims"] and dk in r["valid_dims"]]
            co = [c for c in cells if c["hit_both"]]
            ho = np.mean([c["hit_old"] for c in cells]) * 100
            hn = np.mean([c["hit_new"] for c in cells]) * 100
            hb = np.mean([c["hit_both"] for c in cells]) * 100
            if co:
                rand_b = np.mean([1.0 / max(1, c["S"] * (c["S"] - 1) // 2) for c in co]) * 100
                bm_b = np.mean([_hit_pair(c, c["bm25_p1"]) for c in co]) * 100
                tc_b = np.mean([_hit_pair(c, c.get("tc_bm25_p1", c["bm25_p1"])) for c in co]) * 100
                dn_b = np.mean([_hit_pair(c, c["dense_p1"]) for c in co]) * 100
                zp_b = np.mean([_hit_pair(c, c["zp_p1"]) for c in co]) * 100
                s1_b1 = np.mean([_hit_pair(c, c["s1_t3"][0]) for c in co if c["s1_t3"]]) * 100
                s1_b3 = np.mean([any(_hit_pair(c, p) for p in c["s1_t3"]) for c in co]) * 100
                g3_b1 = np.mean([_hit_pair(c, c["p_d3"]) for c in co if "p_d3" in c]) * 100 if args.with_g3 else 0.0
            else:
                rand_b = bm_b = tc_b = dn_b = zp_b = s1_b1 = s1_b3 = g3_b1 = 0.0
            g1_auc = auroc([1]*len(co) + [0]*len(vc_cells), [c["g1"] for c in co] + [c["g1"] for c in vc_cells]) * 100 if (co and vc_cells) else 0.0
            summary["dims"][ds] = dict(
                hit_old=round(ho,1), hit_new=round(hn,1), co_ret=round(hb,1), n_co=len(co),
                rand=round(rand_b,1), bm25=round(bm_b,1), tc_bm25=round(tc_b,1), dense=round(dn_b,1), zp=round(zp_b,1),
                s1_top1=round(s1_b1,1), s1_top3=round(s1_b3,1), g3_top1=round(g3_b1,1), g1_auroc=round(g1_auc,1),
            )
            print(
                f"  [{ds:3s}] Ret(Old={ho:4.1f}% New={hn:4.1f}% CoRet={hb:4.1f}%, n={len(co):2d}) "
                f"| Loc|CoRet: Rand={rand_b:4.1f}% BM25={bm_b:4.1f}% TC+BM25={tc_b:4.1f}% Dense={dn_b:4.1f}% ZP={zp_b:4.1f}% -> "
                f"Stage1={s1_b1:5.1f}% (Top3={s1_b3:5.1f}%) G3={g3_b1:5.1f}% | G1_AUC={g1_auc:5.1f}%"
            )
    else:
        co = [r for r in rows if r["hit_both"]]
        hn = np.mean([r["hit_new"] for r in rows]) * 100
        hb = np.mean([r["hit_both"] for r in rows]) * 100
        bm_b = np.mean([_hit_unordered(r, r["bm25_p1"]) for r in co]) * 100 if co else 0.0
        dn_b = np.mean([_hit_unordered(r, r["dense_p1"]) for r in co]) * 100 if co else 0.0
        zp_b = np.mean([_hit_unordered(r, r["zp_p1"]) for r in co]) * 100 if co else 0.0
        s1_b1 = np.mean([_hit_unordered(r, r["s1_t3"][0]) for r in co if r["s1_t3"]]) * 100 if co else 0.0
        s1_b3 = np.mean([any(_hit_unordered(r, p) for p in r["s1_t3"]) for r in co]) * 100 if co else 0.0
        g3_b1 = np.mean([_hit_unordered(r, r["p_d3"]) for r in co if "p_d3" in r]) * 100 if (co and args.with_g3) else 0.0
        summary["statemem"] = dict(hit_new=round(hn,1), co_ret=round(hb,1), n_co=len(co), bm25=round(bm_b,1), dense=round(dn_b,1), zp=round(zp_b,1), s1_top1=round(s1_b1,1), s1_top3=round(s1_b3,1), g3_top1=round(g3_b1,1))
        print(f"\n================ [LOC-PLUGIN STATEMEM / {args.backend.upper()} / {args.model}] (N={len(rows)}) ================")
        print(f"  Ret(New={hn:4.1f}% CoRet={hb:4.1f}%, n={len(co):2d}) | Loc|CoRet: BM25={bm_b:4.1f}% Dense={dn_b:4.1f}% ZP={zp_b:4.1f}% -> Stage1={s1_b1:5.1f}% (Top3={s1_b3:5.1f}%) G3={g3_b1:5.1f}%")
    save(args.out / "loc_plugin_summary.json", summary)


if __name__ == "__main__":
    main()
