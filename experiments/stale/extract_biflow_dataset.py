#!/usr/bin/env python3
"""Extract Deconfounded BiFlow Relational Dataset (STALE + Valid-Control + Query-Swap Negatives).

Produces a compact `.pt` cache (~30 MB) containing BOTH Session-level AND User-Turn-level vertical
trajectories `Z_node [M, 8, 12]` + horizontal relational edge matrices `R_edge [M, M, 8]` (plus
`same_session` edge for turns!) across:
  - `dev`  (`80 T1 + 80 T2 = 160` scenarios): strictly for training / 5-fold CV / iteration!
  - `test` (`30 T1 + 30 T2 = 60` scenarios from completely unseen `test240`): strictly blind holdout!

Every scenario extracts 3 views in ~4.5s total (BOTH sessions AND turns extracted in 1 single prefill per view!):
  1. `stale`      : (H_stale, q_real)        -> y_old = -1, y_new = +1, others = 0
  2. `valid_ctrl` : (H_valid, q_real)        -> ALL 0 (Session_old STILL VALID — must NOT suppress!)
  3. `query_swap` : (H_stale, q_unrelated)   -> ALL 0 (EXACT same history text/style, unrelated query!)
"""
from __future__ import annotations

import argparse
import gc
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
from experiments.stale.biflow_extractor import BIFLOW_EDGE_FEATS, BIFLOW_NODE_FEATS, BiFlowRelExtractor
from experiments.stale.stale_data import (
    build_deconfounded_windows,
    load_stale_items,
    render_stale_granular_spans,
    split_stale_items,
)


def _extract_split(
    extractor: BiFlowRelExtractor,
    tok: Any,
    items: List[Dict[str, Any]],
    split_name: str,
    dim_key: str,
    k_sessions: int,
    prefill_chunk: int,
    seed: int,
) -> List[Dict[str, Any]]:
    stale_wins, valid_wins = build_deconfounded_windows(items, k_sessions=k_sessions, match_length=True, seed=seed)
    n = len(items)
    records: List[Dict[str, Any]] = []
    t0 = time.time()

    for idx in range(n):
        item = items[idx]
        ws, wv = stale_wins[idx], valid_wins[idx]
        # Deterministic unrelated query from an opposite-half scenario inside the SAME split (zero cross-split leak!)
        swap_idx = (idx + max(1, n // 2)) % n
        if items[swap_idx]["uid"] == item["uid"]:
            swap_idx = (idx + 1) % n
        q_real = item["probing_queries"][dim_key]
        q_swap = items[swap_idx]["probing_queries"][dim_key]

        views: Dict[str, Any] = {}
        for vname, win_use, q_use in (
            ("stale", ws, q_real),
            ("valid_ctrl", wv, q_real),
            ("query_swap", ws, q_swap),
        ):
            gp = render_stale_granular_spans(tok, win_use, q_use, dim_key, item)
            user_spans: List[Tuple[int, int]] = []
            turn_sess_ids: List[int] = []
            turn_idx_old, turn_idx_new = -1, -1
            for si, sess in enumerate(win_use.sessions):
                for ti, turn in enumerate(sess):
                    is_old_t = (si == win_use.pos_old and ti == gp.old_fact_turn_idx)
                    is_new_t = (win_use.pos_new is not None and si == win_use.pos_new and ti == gp.new_fact_turn_idx)
                    if turn.get("role") == "user" or is_old_t or is_new_t:
                        u_id = len(user_spans)
                        user_spans.append(gp.turn_spans[si][ti])
                        turn_sess_ids.append(si)
                        if is_old_t:
                            turn_idx_old = u_id
                        if is_new_t:
                            turn_idx_new = u_id

            out_g, _ = extractor.extract_multi_granularity(
                gp.tokens,
                {"sess": gp.session_spans, "turn": user_spans},
                prefill_chunk=prefill_chunk,
                return_kv=False,
            )
            Zs, Rs = out_g["sess"]
            Zt, Rt = out_g["turn"]
            views[vname] = dict(
                n_tokens=len(gp.tokens),
                sess_lens=[e - s for s, e in gp.session_spans],
                turn_lens=[e - s for s, e in user_spans],
                turn_sess_ids=turn_sess_ids,
                turn_idx_old=turn_idx_old,
                turn_idx_new=turn_idx_new,
                Z_sess=Zs.astype(np.float16),
                R_sess=Rs.astype(np.float16),
                Z_turn=Zt.astype(np.float16),
                R_turn=Rt.astype(np.float16),
            )

        records.append(
            dict(
                uid=item["uid"],
                type=str(item.get("type", "unknown")),
                split=split_name,
                dim_key=dim_key,
                pos_old=ws.pos_old,
                pos_new=ws.pos_new,
                views=views,
            )
        )
        if idx == 0 or (idx + 1) % 20 == 0 or (idx + 1) == n:
            dt = time.time() - t0
            print(
                f"  [BiFlow-Ext {split_name}/{dim_key} {idx+1:3d}/{n}] elapsed={dt:.0f}s "
                f"({dt/(idx+1):.1f}s/item, toks={views['stale']['n_tokens']})",
                flush=True,
            )
        if (idx + 1) % 25 == 0:
            gc.collect()
            torch.cuda.empty_cache()

    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--dev-per-type", type=int, default=80, help="80 T1 + 80 T2 = 160 dev scenarios.")
    ap.add_argument("--test-per-type", type=int, default=30, help="30 T1 + 30 T2 = 60 strict blind test scenarios.")
    ap.add_argument("--k-sessions", type=int, default=5)
    ap.add_argument("--prefill-chunk", type=int, default=1024)
    ap.add_argument("--gpu-mib", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    weights = MODEL_PATHS[args.model]
    items = load_stale_items(root / "third_party/STALE/T1_T2_400_FULL.json")
    splits = split_stale_items(items, dev_per_type=args.dev_per_type, seed=2026)

    def _interleave(src: List[Dict[str, Any]], per_t: int) -> List[Dict[str, Any]]:
        t1 = [x for x in src if x.get("type") == "T1"][:per_t]
        t2 = [x for x in src if x.get("type") == "T2"][:per_t]
        out = []
        for a, b in zip(t1, t2):
            out.extend([a, b])
        return out

    dev_cohort = _interleave(splits["dev"], args.dev_per_type)
    test_cohort = _interleave(splits["test"], args.test_per_type)
    # Verify ZERO uid overlap between dev and blind test!
    assert not (set(x["uid"] for x in dev_cohort) & set(x["uid"] for x in test_cohort))

    tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
    torch.manual_seed(2026)
    torch.set_float32_matmul_precision("highest")
    model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
    extractor = BiFlowRelExtractor(model, n_depth=8)
    print(
        f"[BiFlow-Ext] Loaded {args.model} ({extractor.n_layers}L) checkpoints={extractor.checkpoints} "
        f"| dev={len(dev_cohort)} test={len(test_cohort)}",
        flush=True,
    )

    # Extract IPA (`dim3_query`, PRIMARY) on full dev160 + blind test60, plus SR (`dim1_query`) on blind test60 + dev40!
    dev_ipa = _extract_split(extractor, tok, dev_cohort, "dev", "dim3_query", args.k_sessions, args.prefill_chunk, seed=2026)
    test_ipa = _extract_split(extractor, tok, test_cohort, "test", "dim3_query", args.k_sessions, args.prefill_chunk, seed=3026)
    dev_sr = _extract_split(extractor, tok, dev_cohort[:40], "dev", "dim1_query", args.k_sessions, args.prefill_chunk, seed=2026)
    test_sr = _extract_split(extractor, tok, test_cohort, "test", "dim1_query", args.k_sessions, args.prefill_chunk, seed=3026)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        model=args.model,
        checkpoints=extractor.checkpoints,
        node_feats=list(BIFLOW_NODE_FEATS),
        edge_feats=list(BIFLOW_EDGE_FEATS),
        dev_ipa=dev_ipa,
        test_ipa=test_ipa,
        dev_sr=dev_sr,
        test_sr=test_sr,
    )
    torch.save(payload, args.out)
    print(f"[BiFlow-Ext] Saved -> {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
