#!/usr/bin/env python3
"""Ultra-Fast (~12 min) Hero-Arm Patch for StateMemBench Closed-Loop E2E (`1hop_enr_m3` Champion!).

Reads already-completed `statemem_causal_e2e_<model>/rows/*.json` (where all 190 `1hop_enr_m3`
session predictions are ALREADY computed!), runs ONE plain chunked prefill (~0.5s/item, zero
Step-5 overhead!) with a single mid-layer hook to pick the exact key turn inside `sn_1hop`,
and appends ONLY our two winning Stale-Echo-Paradox-free hero arms to the 80 `has_gen` rows:
  - `1hop_enr_m3_latest_keep` : `1hop_enr_m3` (58.9%/55.6% Both+Latest!) + Latest-Only Bridge (`tau=1.0`, NO stale echo!)
  - `1hop_enr_m3_chain_keep`  : `1hop_enr_m3` + Multi-Turn Chain Bridge `[s1_a, s1_b, sn_1hop]` (`tau=1.0`)
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers.cache_utils import DynamicCache

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.c8_d5.run_d3d5_aligned import load_model_with_caps
from experiments.c8_d5.run_thermoloop_v6_pure import MODEL_PATHS
from experiments.d5_replay.legacy import collect_eos_ids
from experiments.d5_replay.protocol import save
from experiments.stale.eval_cross_bench_ext import render_multi_session_spans, statemem_row_to_sessions
from experiments.stale.eval_loc_only_crossbench import load_statemem_all
from experiments.stale.eval_statemem_e2e_causal import (
    build_latest_only_bridge_suffix,
    build_multiturn_causal_bridge_suffix,
)
from experiments.stale.probe_stale_targets import generate_ids_fast


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-new", type=int, default=140)
    ap.add_argument("--prefill-chunk", type=int, default=256)
    ap.add_argument("--gpu-mib", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    items = {it["id"]: it for it in load_statemem_all(root / "third_party/ext_benches/StateMemBench/set_a.jsonl")}
    rows_dir = args.out / "rows"
    todo = []
    for f in sorted(rows_dir.glob("*.json")):
        r = json.loads(f.read_text(encoding="utf8"))
        if r.get("has_gen") and r.get("arms") and "1hop_enr_m3_latest_keep" not in r["arms"]:
            todo.append((f, r))
    print(f"[Patch-1Hop-Hero {args.model}] todo={len(todo)} gen rows in {rows_dir}", flush=True)
    if not todo:
        return

    weights = MODEL_PATHS[args.model]
    tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
    torch.manual_seed(2026)
    torch.set_float32_matmul_precision("highest")
    model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
    in_dev = model.get_input_embeddings().weight.device
    eos = collect_eos_ids(tok)
    n_layers = len(model.model.layers)
    f15 = int(n_layers * 0.15)
    mid_li = n_layers // 2
    t0 = time.time()

    with torch.inference_mode():
        for num, (fpath, r) in enumerate(todo, 1):
            it = items[r["id"]]
            sessions, dates, _ = statemem_row_to_sessions(it)
            q_txt = it["question"]
            sys_p = "You are a helpful AI assistant tracking evolving facts and rules across multi-session conversations."
            gp = render_multi_session_spans(tok, sessions, dates, q_txt, sys_p)

            s1_a, s1_b = int(r["s1_pair"][0]), int(r["s1_pair"][1])
            s1_ua, s1_ub = int(r["s1_turns"][0]), int(r["s1_turns"][1])
            p_1hop = r["ablations"]["1hop_enr_m3"]
            sn_1hop = int(p_1hop[1])

            # Single lightweight chunked prefill capturing ONLY mid-layer turn vectors (0.4s!)
            tokens = gp["tokens"]
            q_start = gp["query_suffix_start"]
            toks_t = torch.tensor([tokens[:q_start]], dtype=torch.long, device=in_dev)
            h_chunks: List[torch.Tensor] = []

            def _hook(_m: Any, _inp: Any, out: Any) -> None:
                hs = out[0] if isinstance(out, tuple) else out
                h_chunks.append(hs[0].detach().float().cpu())

            hdl = model.model.layers[mid_li].register_forward_hook(_hook)
            kv = DynamicCache()
            try:
                for st in range(0, q_start, args.prefill_chunk):
                    ed = min(q_start, st + args.prefill_chunk)
                    o = model(input_ids=toks_t[:, st:ed], past_key_values=kv, use_cache=True, logits_to_keep=1)
                    kv = o.past_key_values
                    del o
            finally:
                hdl.remove()

            H_mid = torch.cat(h_chunks, dim=0)  # [q_start, D] on CPU
            del h_chunks
            sids_arr = np.asarray(gp["t_sids"], dtype=int)
            u_spans = gp["u_spans"]

            # Mean centered mid-layer hidden vector per turn
            M = len(u_spans)
            U_vec = torch.zeros((M, H_mid.shape[1]), dtype=torch.float32)
            for u, (lo, hi) in enumerate(u_spans):
                lo_c, hi_c = max(0, lo), min(q_start, hi)
                if hi_c > lo_c:
                    U_vec[u] = H_mid[lo_c:hi_c].mean(dim=0)
            U_vec = F.normalize(U_vec - U_vec.mean(dim=0, keepdim=True), dim=-1)
            del H_mid

            # Pick best turn inside `sn_1hop` (reuses `s1_ub` if unchanged, else max centered cosine to anchor turns!)
            if sn_1hop == s1_b:
                tn_1hop = s1_ub
            else:
                ju = np.where(sids_arr == sn_1hop)[0]
                if ju.size <= 1:
                    tn_1hop = int(ju[0]) if ju.size == 1 else s1_ub
                else:
                    anc = F.normalize(U_vec[[s1_ua, s1_ub]].mean(dim=0, keepdim=True), dim=-1)
                    sims = (U_vec[ju] @ anc.T).squeeze(-1).numpy()
                    tn_1hop = int(ju[int(np.argmax(sims))])

            # Arm 1: `1hop_enr_m3_latest_keep` (reuse `old_s1_latest_keep` if identical turn!)
            if sn_1hop == s1_b and tn_1hop == s1_ub and "old_s1_latest_keep" in r["arms"]:
                txt_latest = r["arms"]["old_s1_latest_keep"]
            else:
                suf = torch.tensor(
                    [build_latest_only_bridge_suffix(tok, tokens, q_start, sn_1hop, tn_1hop, gp["u_texts"], dates)],
                    dtype=torch.long, device=in_dev,
                )
                ids = generate_ids_fast(model, eos, kv, suf, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new)
                kv.crop(q_start)
                txt_latest = tok.decode(ids, skip_special_tokens=True)

            # Arm 2: `1hop_enr_m3_chain_keep` (`[s1_a, s1_b, sn_1hop]`)
            if sn_1hop > s1_b:
                c_sids = [s1_a, s1_b, sn_1hop]
                c_turns = [s1_ua, s1_ub, tn_1hop]
            else:
                c_sids = [s1_a, s1_b]
                c_turns = [s1_ua, s1_ub]
            suf_c = torch.tensor(
                [build_multiturn_causal_bridge_suffix(tok, tokens, q_start, c_sids, c_turns, gp["u_texts"], dates)],
                dtype=torch.long, device=in_dev,
            )
            ids_c = generate_ids_fast(model, eos, kv, suf_c, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new)
            kv.crop(q_start)
            txt_chain = tok.decode(ids_c, skip_special_tokens=True)

            del kv
            torch.cuda.empty_cache()

            r["arms"]["1hop_enr_m3_latest_keep"] = txt_latest
            r["arms"]["1hop_enr_m3_chain_keep"] = txt_chain
            r["hero1hop_turn"] = int(tn_1hop)
            save(fpath, r)

            if num == 1 or num % 10 == 0 or num == len(todo):
                dt = time.time() - t0
                print(f"  [Patch-1Hop {args.model} {num:2d}/{len(todo)}] elapsed={dt:.0f}s ({dt/num:.1f}s/item)", flush=True)
            if num % 20 == 0:
                gc.collect()
    print(f"[Patch-1Hop {args.model}] DONE!", flush=True)


if __name__ == "__main__":
    main()
