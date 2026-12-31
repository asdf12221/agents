#!/usr/bin/env python3
"""Extract compact turn- & session-level BiFlowV2 feature caches across 4 regimes:
  1. `statemem_a`        : StateMemBench set_a (N=190, S=18, avgM=163.2)
  2. `stale_syn`         : STALE ALL_SYNTHETIC test60 (N=60, S=5, avgM=22.6)
  3. `stale_off`         : STALE Official test60 (N=60, S=5, avgM=18.4)
  4. `stale_samesess_s1` : STALE ALL_SYNTHETIC test60 flattened into ONE SINGLE continuous session (S=1, NO session dividers!)

Saving compact float16/float32 `.npz` caches once (~5 min on 3B/4B) enables <3s CPU mechanism probing
(RoPE lag-debiasing, global M x M graph calibration, same-session update vs chitchat separation)
with zero redundant GPU prefills!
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
from experiments.stale.biflow_v2_extractor import BiFlowV2Extractor
from experiments.stale.eval_cross_bench_ext import render_multi_session_spans, statemem_row_to_sessions
from experiments.stale.eval_loc_only_crossbench import load_statemem_all
from experiments.stale.extract_v2_dataset import get_split_cohort
from experiments.stale.probe_mechanism_m2 import build_all_synthetic_windows
from experiments.stale.stale_data import (
    StaleWindow,
    build_deconfounded_windows,
    find_fact_turn_idx,
    load_stale_items,
    render_stale_granular_spans,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--bench", choices=("statemem_a", "stale_syn", "stale_off", "stale_samesess_s1"), required=True)
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prefill-chunk", type=int, default=256)
    ap.add_argument("--gpu-mib", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    weights = MODEL_PATHS[args.model]
    args.out.mkdir(parents=True, exist_ok=True)
    npz_dir = args.out / "items"
    npz_dir.mkdir(parents=True, exist_ok=True)

    if args.bench == "statemem_a":
        items = load_statemem_all(root / "third_party/ext_benches/StateMemBench/set_a.jsonl", limit=args.limit)
        ids = [it["id"] for it in items]
    else:
        all_st = load_stale_items(root / "third_party/STALE/T1_T2_400_FULL.json")
        cohort = get_split_cohort(all_st, "test60", seed=2026)
        if args.limit > 0:
            cohort = cohort[: args.limit]
        if args.bench in ("stale_syn", "stale_samesess_s1"):
            wins, _ = build_all_synthetic_windows(cohort, all_st, k_sessions=5, seed=2026)
        else:
            wins, _ = build_deconfounded_windows(cohort, k_sessions=5, match_length=True, seed=2026)
        items = list(zip(cohort, wins))
        ids = [it["uid"] for it in cohort]

    missing = [(i, it, iid) for i, (it, iid) in enumerate(zip(items, ids)) if not (args.resume and (npz_dir / f"{iid}.npz").exists())]
    print(f"[Cache4R {args.bench}/{args.model}] remaining={len(missing)}/{len(items)}", flush=True)

    if missing:
        tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
        torch.manual_seed(2026)
        torch.set_float32_matmul_precision("highest")
        model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
        ext = BiFlowV2Extractor(model, n_depth=8)

        t0 = time.time()
        with torch.inference_mode():
            for num, (_, it, iid) in enumerate(missing, 1):
                gt_to, gt_tn = -1, -1
                if args.bench == "statemem_a":
                    sessions, dates, ev_sess = statemem_row_to_sessions(it)
                    q_txt = it["question"]
                    sys_p = "You are a helpful AI assistant tracking evolving facts and rules across multi-session conversations."
                    gp = render_multi_session_spans(tok, sessions, dates, q_txt, sys_p)
                    tokens, sess_spans, u_spans, t_sids, q_span = gp["tokens"], gp["session_spans"], gp["u_spans"], gp["t_sids"], gp["query_span"]
                    orig_blocks = list(t_sids)
                    mode = str(it["mode"])
                    ev_set = sorted(set(int(x) for x in ev_sess))
                    target_latest = int(max(ev_sess))
                elif args.bench == "stale_samesess_s1":
                    raw_it, ws = it
                    q_txt = raw_it["probing_queries"]["dim3_query"]
                    # Locate exact fact turns inside original blocks BEFORE flattening into S=1
                    old_ti_orig, _, _ = find_fact_turn_idx(ws.sessions[ws.pos_old], raw_it["M_old"])
                    new_ti_orig, _, _ = find_fact_turn_idx(ws.sessions[ws.pos_new], raw_it["M_new"])
                    merged_turns: List[Dict[str, Any]] = []
                    turn_orig_blk: List[int] = []
                    merged_old_ti, merged_new_ti = -1, -1
                    for si, sess in enumerate(ws.sessions):
                        for ti, turn in enumerate(sess):
                            cur_idx = len(merged_turns)
                            if si == ws.pos_old and ti == old_ti_orig:
                                merged_old_ti = cur_idx
                            if si == ws.pos_new and ti == new_ti_orig:
                                merged_new_ti = cur_idx
                            merged_turns.append(turn)
                            turn_orig_blk.append(si)
                    # Build a TRUE S=1 single-session window (NO === Session 2..5 === headers!)
                    ws_s1 = StaleWindow(
                        uid=ws.uid,
                        conflict_type=ws.conflict_type,
                        orig_indices=[ws.orig_indices[0]],
                        sessions=[merged_turns],
                        timestamps=[ws.timestamps[0]] if ws.timestamps else [""],
                        pos_old=0,
                        pos_new=0,
                        is_valid_control=False,
                    )
                    gp = render_stale_granular_spans(tok, ws_s1, q_txt, "dim3_query", raw_it)
                    u_spans, t_sids, orig_blocks = [], [], []
                    for ti, turn in enumerate(merged_turns):
                        is_o = (ti == merged_old_ti)
                        is_n = (ti == merged_new_ti)
                        if turn.get("role") == "user" or is_o or is_n:
                            uid_u = len(u_spans)
                            u_spans.append(gp.turn_spans[0][ti])
                            t_sids.append(0)  # TRUE S=1! Every event is in session 0!
                            orig_blocks.append(turn_orig_blk[ti])  # ONLY for evaluation!
                            if is_o:
                                gt_to = uid_u
                            if is_n:
                                gt_tn = uid_u
                    tokens, sess_spans, q_span = gp.tokens, gp.session_spans, gp.query_span
                    mode = str(raw_it.get("type", "unknown"))
                    ev_set = [int(ws.pos_old), int(ws.pos_new)]
                    target_latest = int(ws.pos_new)
                else:
                    raw_it, ws = it
                    q_txt = raw_it["probing_queries"]["dim3_query"]
                    gp = render_stale_granular_spans(tok, ws, q_txt, "dim3_query", raw_it)
                    u_spans, t_sids = [], []
                    for si, sess in enumerate(ws.sessions):
                        for ti, turn in enumerate(sess):
                            is_o = (si == ws.pos_old and ti == gp.old_fact_turn_idx)
                            is_n = (si == ws.pos_new and ti == gp.new_fact_turn_idx)
                            if turn.get("role") == "user" or is_o or is_n:
                                uid_u = len(u_spans)
                                u_spans.append(gp.turn_spans[si][ti])
                                t_sids.append(si)
                                if is_o:
                                    gt_to = uid_u
                                if is_n:
                                    gt_tn = uid_u
                    orig_blocks = list(t_sids)
                    tokens, sess_spans, q_span = gp.tokens, gp.session_spans, gp.query_span
                    mode = str(raw_it.get("type", "unknown"))
                    ev_set = [int(ws.pos_old), int(ws.pos_new)]
                    target_latest = int(ws.pos_new)

                feats, _ = ext.extract(tokens, sess_spans, u_spans, t_sids, q_span, prefill_chunk=args.prefill_chunk, return_kv=False)
                np.savez_compressed(
                    npz_dir / f"{iid}.npz",
                    Z_turn=np.asarray(feats["Z_turn"], dtype=np.float32),
                    R_turn=np.asarray(feats["R_turn"], dtype=np.float16),
                    xa_turn_enr=np.asarray(feats["xa_turn_enr"], dtype=np.float32),
                    xa_turn_enr_all=np.asarray(feats["xa_turn_enr_all"], dtype=np.float32),
                    Z_sess=np.asarray(feats["Z_sess"], dtype=np.float32),
                    R_sess=np.asarray(feats["R_sess"], dtype=np.float32),
                    Z_sess_maxturn=np.asarray(feats["Z_sess_maxturn"], dtype=np.float32),
                    R_sess_maxturn=np.asarray(feats["R_sess_maxturn"], dtype=np.float32),
                    turn_spans=np.asarray(u_spans, dtype=np.int32),
                    sess_spans=np.asarray(sess_spans, dtype=np.int32),
                    query_span=np.asarray(q_span, dtype=np.int32),
                    turn_sess_ids=np.asarray(t_sids, dtype=np.int32),
                    orig_block_ids=np.asarray(orig_blocks, dtype=np.int32),
                    event_sessions=np.asarray(ev_set, dtype=np.int32),
                    target_latest=np.int32(target_latest),
                    gt_turns=np.asarray([gt_to, gt_tn], dtype=np.int32),
                    mode=np.array(mode),
                    n_tokens=np.int32(len(tokens)),
                )
                if num == 1 or num % 25 == 0 or num == len(missing):
                    dt = time.time() - t0
                    print(f"  [Cache4R {args.bench}/{args.model} {num:3d}/{len(missing)}] S={len(sess_spans)} M={len(u_spans)} elapsed={dt:.0f}s ({dt/num:.2f}s/item)", flush=True)
                if num % 25 == 0:
                    gc.collect()
        del model
        gc.collect()
        torch.cuda.empty_cache()

    manifest = dict(bench=args.bench, model=args.model, n=len(ids), ids=ids)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(f"[Cache4R {args.bench}/{args.model}] DONE ({len(ids)} items saved to {args.out})", flush=True)


if __name__ == "__main__":
    main()
