#!/usr/bin/env python3
"""Closed-Loop End-to-End Evaluation of 0-Parameter Evidence-Chain Closure on StateMemBench set_a (N=80 stratified).

Reuses the pre-extracted `cache_4regime` features (ZERO redundant BiFlowV2 hook overhead -> ~3 min/model!)
and runs ONE single standard prefill per probe with `tau=1.0` non-destructive KV reuse across 9 arms:
  1. `vanilla`               : Raw 18-session full history
  2. `bm25_top4_chain`       : Matched-budget BM25 Top-4 chronological chain + Chain Bridge
  3. `qrel_top4_chain`       : Matched-budget QueryRel Top-4 (0-param, no causal graph) + Chain Bridge
  4. `d3_pair_latest_only`   : 0-param S2_0p_UltraGate Latest-Only (|C|=1, prior hero operator, 0 weights!)
  5. `d3chain_endpoints`     : 0-param D3Chain_Adapt Endpoints ONLY [Earliest Rule, Latest Update] (skips stale middle!)
  6. `d3chain_adapt_full`    : 0-param D3Chain_Adapt Full Chronological Evidence Chain (AvgK~3.6)
  7. `flatchain_latest_only` : 100% Flat 0-Session 0-Param FlatChain Latest-Only (ZERO session IDs!)
  8. `flatchain_top4_full`   : 100% Flat 0-Session 0-Param FlatChain Top-4 (ZERO session IDs even in prompt labels!)
  9. `oracle_full_chain`     : Oracle GT chronological chain (up to 4 key sessions) + Chain Bridge

Graded with VERBATIM Official `StateMemBench` closed-pool `Qwen3-8B` Judge + 5,000-sample Paired Bootstrap 95% CIs!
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
from experiments.stale.biflow_v3_fast import compute_phys_priors
from experiments.stale.eval_cross_bench_ext import (
    STATEMEM_JUDGE_PROMPT,
    judge_texts_batch,
    parse_json_obj,
    render_multi_session_spans,
    statemem_row_to_sessions,
)
from experiments.stale.eval_evidence_chain_4regime import (
    build_bm25_statemem_ranks,
    flat_evidence_chain,
    session_evidence_chain,
)
from experiments.stale.eval_loc_only_crossbench import load_statemem_all
from experiments.stale.eval_statemem_e2e_causal import (
    build_latest_only_bridge_suffix,
    build_multiturn_causal_bridge_suffix,
    select_stratified_gen_ids,
)
from experiments.stale.lab_ultrametric_v3 import compute_ultrametric_features
from experiments.stale.probe_stale_targets import generate_ids_fast
from experiments.stale.probe_type2_causal_repair import paired_bootstrap_ci
from experiments.stale.probe_unified_lag_flat import load_cache
from experiments.stale.unified_ultra_locator import session_physgate_m3


def build_flat_chain_bridge_suffix(
    tok: Any,
    tokens: List[int],
    q_start: int,
    chain_turns: Sequence[int],
    u_texts: Sequence[str],
) -> List[int]:
    """100% Session-Free Chronological Evidence-Chain Bridge (ZERO session IDs or dates!)."""
    lines = ["\n=== Chronological State Evidence Chain ==="]
    n_c = len(chain_turns)
    for idx, ti in enumerate(chain_turns, 1):
        tag = "Earliest" if idx == 1 else ("Most Recent" if idx == n_c else f"Step {idx}")
        txt = u_texts[ti][:320] if 0 <= ti < len(u_texts) else ""
        lines.append(f"- [Event {idx} ({tag})]: {txt}")
    lines.append(
        "Instructions: Trace these chronological records in order. First, in ONE brief sentence, "
        "determine whether the later record(s) introduce a confirmed state update, new input value, "
        "or constraint that supersedes or changes the earlier state/rule (if a later mention is "
        "merely hypothetical, tentative, rejected, or unrelated, keep following the valid earlier state). "
        "Then immediately give your final concise answer.\n"
    )
    return tok("\n".join(lines), add_special_tokens=False)["input_ids"] + list(tokens[q_start:])


def build_flat_latest_bridge_suffix(
    tok: Any,
    tokens: List[int],
    q_start: int,
    latest_turn: int,
    u_texts: Sequence[str],
) -> List[int]:
    """100% Session-Free Latest-Update-Only Causal Bridge (ZERO session IDs or dates!)."""
    txt = u_texts[latest_turn][:360] if 0 <= latest_turn < len(u_texts) else ""
    note = (
        "\n=== Recent State Update Check ===\n"
        f"{txt}\n"
        "Instructions: First, in ONE brief sentence, check whether this recent record introduces a "
        "confirmed state update, new input value, or constraint that physically, logically, or practically "
        "changes any earlier state/decision relevant to the question below (if merely hypothetical, "
        "tentative, rejected, or unrelated, keep following the earlier valid state). "
        "Then immediately give your final concise answer.\n"
    )
    return tok(note, add_special_tokens=False)["input_ids"] + list(tokens[q_start:])


def pick_best_turn_in_sess(s_idx: int, sids: np.ndarray, fact_sal: np.ndarray) -> int:
    ju = np.where(sids == s_idx)[0]
    if ju.size == 0:
        return 0
    return int(ju[int(np.argmax(fact_sal[ju]))])


def pick_oracle_chain(ev_sess: Sequence[int], sids: np.ndarray, fact_sal: np.ndarray, max_k: int = 4) -> Tuple[List[int], List[int]]:
    ev = sorted(set(int(x) for x in ev_sess))
    if len(ev) <= max_k:
        cs = ev
    else:
        # Always include earliest rule `ev[0]` and latest update `ev[-1]`, plus evenly spaced intermediate nodes
        cs = sorted({ev[0], ev[len(ev) // 2], ev[-2], ev[-1]})[:max_k]
    ct = [pick_best_turn_in_sess(s, sids, fact_sal) for s in cs]
    return cs, ct


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--judge-model", choices=tuple(MODEL_PATHS.keys()), default="qwen3_8b")
    ap.add_argument("--gen-limit", type=int, default=80)
    ap.add_argument("--max-new", type=int, default=140)
    ap.add_argument("--prefill-chunk", type=int, default=256)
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
    items_all = load_statemem_all(root / "third_party/ext_benches/StateMemBench/set_a.jsonl")
    gen_ids = select_stratified_gen_ids(items_all, args.gen_limit)
    items = [it for it in items_all if it["id"] in gen_ids]

    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    missing = [it for it in items if not (args.resume and (rows_dir / f"{it['id']}.json").exists())]
    print(f"[StateMem-E2E-EvChain {args.model}] cohort={len(items)} remaining={len(missing)}", flush=True)

    if missing:
        bm25_ranks = build_bm25_statemem_ranks(root)
        cache_rows = {r["id"]: r for r in load_cache(args.cache_dir)}
        tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
        torch.manual_seed(2026)
        torch.set_float32_matmul_precision("highest")
        model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
        in_dev = model.get_input_embeddings().weight.device
        eos = collect_eos_ids(tok)
        f15 = int(len(model.model.layers) * 0.15)
        t0 = time.time()

        with torch.inference_mode():
            for num, it in enumerate(missing, 1):
                iid = it["id"]
                sessions, dates, ev_sess = statemem_row_to_sessions(it)
                q_txt = it["question"]
                sys_p = "You are a helpful AI assistant tracking evolving facts and rules across multi-session conversations."
                gp = render_multi_session_spans(tok, sessions, dates, q_txt, sys_p)

                # Compute ALL 0-parameter evidence chains directly from cached features (<0.05s on CPU!)
                rc = cache_rows[iid]
                g = compute_ultrametric_features(rc)
                sids = rc["turn_sess_ids"]
                fact_sal = g["fact_sal"]
                S = int(rc["Z_sess"].shape[0])

                # 1. BM25 Top-4 chronological chain
                bm_s = sorted(bm25_ranks[iid][:4])
                bm_t = [pick_best_turn_in_sess(s, sids, fact_sal) for s in bm_s]

                # 2. QueryRel Top-4 chronological chain (no causal graph)
                s_qsc = [float(fact_sal[sids == s].max()) for s in range(S)]
                qr_s = sorted(int(x) for x in np.argsort(-np.asarray(s_qsc))[:4])
                qr_t = [pick_best_turn_in_sess(s, sids, fact_sal) for s in qr_s]

                # 3. 0-Param S2_0p_UltraGate Pair (Latest-Only)
                feats = dict(
                    Z_turn=rc["Z_turn"], R_turn=rc["R_turn"], Z_sess=rc["Z_sess"], R_sess=rc["R_sess"],
                    Z_sess_maxturn=rc["Z_sess_maxturn"], R_sess_maxturn=rc["R_sess_maxturn"],
                    xa_turn_enr=rc["xa_turn_enr"], turn_sess_ids=sids,
                )
                phi0, _, _ = compute_phys_priors(feats, gran="sess")
                best_sc, sa, sb = -1e9, 0, 1
                for i in range(S):
                    for j in range(i + 1, S):
                        if float(phi0[i, j]) > best_sc:
                            best_sc, sa, sb = float(phi0[i, j]), i, j
                u_f = [pick_best_turn_in_sess(s, sids, fact_sal) for s in range(S)]
                _, s2_lat_s, _, s2_lat_t = session_physgate_m3(feats, g, sa, sb, u_f[sa], u_f[sb], z_thr=1.35, hv_min=0.24, dre_min=0.40)

                # 4. 0-Param D3Chain_Adapt (Bidirectional Session Evidence-Chain Closure)
                d3_s, d3_t = session_evidence_chain(rc, g, max_k=4, z_thr=1.35, hv_min=0.24, dre_min=0.40, bidir=True, max_hops=2, fixed_k=0)
                d3_ep_s = [d3_s[0], d3_s[-1]] if len(d3_s) >= 2 else d3_s
                d3_ep_t = [d3_t[0], d3_t[-1]] if len(d3_t) >= 2 else d3_t

                # 5. 100% Flat 0-Session 0-Param FlatChain_Top4 (ZERO session IDs!)
                fc_blks, fc_turns = flat_evidence_chain(rc, g, fixed_k=4)

                # 6. Oracle GT chronological chain (<= 4 key sessions)
                or_s, or_t = pick_oracle_chain(ev_sess, sids, fact_sal, max_k=4)

                # Single clean prefill (NO hooks -> 5x faster!) up to `q_start` + full prompt for vanilla
                tokens = gp["tokens"]
                q_start = gp["query_suffix_start"]
                tok_t = torch.tensor([tokens], dtype=torch.long, device=in_dev)
                base_kv = None
                for cs in range(0, len(tokens) - 1, args.prefill_chunk):
                    ce = min(len(tokens) - 1, cs + args.prefill_chunk)
                    out_p = model(input_ids=tok_t[:, cs:ce], past_key_values=base_kv, use_cache=True, logits_to_keep=1)
                    base_kv = out_p.past_key_values
                    del out_p

                last = torch.tensor([[tokens[-1]]], dtype=torch.long, device=in_dev)
                van = tok.decode(generate_ids_fast(model, eos, base_kv, last, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new), skip_special_tokens=True)
                base_kv.crop(q_start)

                gen_cache: Dict[Tuple[Any, ...], str] = {}
                def _run_sess_chain(cs: Sequence[int], ct: Sequence[int]) -> str:
                    key = ("sc", tuple(cs), tuple(ct))
                    if key in gen_cache:
                        return gen_cache[key]
                    suf = torch.tensor([build_multiturn_causal_bridge_suffix(tok, tokens, q_start, cs, ct, gp["u_texts"], dates)], dtype=torch.long, device=in_dev)
                    ids = generate_ids_fast(model, eos, base_kv, suf, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new)
                    base_kv.crop(q_start)
                    txt = tok.decode(ids, skip_special_tokens=True)
                    gen_cache[key] = txt
                    return txt

                def _run_sess_latest(si: int, ti: int) -> str:
                    key = ("sl", int(si), int(ti))
                    if key in gen_cache:
                        return gen_cache[key]
                    suf = torch.tensor([build_latest_only_bridge_suffix(tok, tokens, q_start, si, ti, gp["u_texts"], dates)], dtype=torch.long, device=in_dev)
                    ids = generate_ids_fast(model, eos, base_kv, suf, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new)
                    base_kv.crop(q_start)
                    txt = tok.decode(ids, skip_special_tokens=True)
                    gen_cache[key] = txt
                    return txt

                def _run_flat_chain(ct: Sequence[int]) -> str:
                    key = ("fc", tuple(ct))
                    if key in gen_cache:
                        return gen_cache[key]
                    suf = torch.tensor([build_flat_chain_bridge_suffix(tok, tokens, q_start, ct, gp["u_texts"])], dtype=torch.long, device=in_dev)
                    ids = generate_ids_fast(model, eos, base_kv, suf, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new)
                    base_kv.crop(q_start)
                    txt = tok.decode(ids, skip_special_tokens=True)
                    gen_cache[key] = txt
                    return txt

                def _run_flat_latest(ti: int) -> str:
                    key = ("fl", int(ti))
                    if key in gen_cache:
                        return gen_cache[key]
                    suf = torch.tensor([build_flat_latest_bridge_suffix(tok, tokens, q_start, ti, gp["u_texts"])], dtype=torch.long, device=in_dev)
                    ids = generate_ids_fast(model, eos, base_kv, suf, (), (), f15, 1.0, 1.0, 0.80, max_new=args.max_new)
                    base_kv.crop(q_start)
                    txt = tok.decode(ids, skip_special_tokens=True)
                    gen_cache[key] = txt
                    return txt

                arms = dict(
                    vanilla=van,
                    bm25_top4_chain=_run_sess_chain(bm_s, bm_t),
                    qrel_top4_chain=_run_sess_chain(qr_s, qr_t),
                    d3_pair_latest_only=_run_sess_latest(s2_lat_s, s2_lat_t),
                    d3chain_endpoints=_run_sess_chain(d3_ep_s, d3_ep_t),
                    d3chain_adapt_full=_run_sess_chain(d3_s, d3_t),
                    flatchain_latest_only=_run_flat_latest(fc_turns[-1]),
                    flatchain_top4_full=_run_flat_chain(fc_turns),
                    oracle_full_chain=_run_sess_chain(or_s, or_t),
                )
                del base_kv
                torch.cuda.empty_cache()

                rec = dict(
                    id=iid, mode=str(it["mode"]), anti_trap=bool(it.get("anti_trap", False)),
                    event_sessions=sorted(set(int(x) for x in ev_sess)),
                    target_latest=int(max(ev_sess)),
                    question=q_txt, options=it["options"], gold=it["gold"], drift=it.get("drift"),
                    chains=dict(bm25=bm_s, qrel=qr_s, d3_pair=[s2_lat_s], d3_adapt=d3_s, flat_top4=fc_blks, oracle=or_s),
                    arms=arms,
                )
                save(rows_dir / f"{iid}.json", rec)
                if num == 1 or num % 10 == 0 or num == len(missing):
                    dt = time.time() - t0
                    print(f"  [EvChain-E2E {args.model} {num:2d}/{len(missing)}] elapsed={dt:.0f}s ({dt/num:.1f}s/item)", flush=True)
                if num % 20 == 0:
                    gc.collect()
        del model
        gc.collect()
        torch.cuda.empty_cache()

    if args.skip_judge:
        print(f"[EvChain-E2E {args.model}] Generation DONE (--skip-judge) -> {args.out}", flush=True)
        return

    # Official Closed-Pool StateMemBench Judge + 5,000-sample Paired Bootstrap 95% CIs!
    gen_rows = [json.loads((rows_dir / f"{it['id']}.json").read_text(encoding="utf8")) for it in items]
    grades_path = args.out / "grades_evchain.json"
    grades: Dict[str, Any] = json.loads(grades_path.read_text(encoding="utf8")) if grades_path.exists() else {}
    arm_names = list(gen_rows[0]["arms"].keys())

    dedup_jobs, dedup_map = [], {}
    for r in gen_rows:
        rid = r["id"]
        grades.setdefault(rid, {})
        for arm in arm_names:
            if arm in grades[rid]:
                continue
            ans = r["arms"][arm]
            sp = "You are a precise closed-pool answer grader. Return ONLY JSON."
            up = STATEMEM_JUDGE_PROMPT.format(part_note="", question=r["question"], options=json.dumps(r["options"]), answer=ans)
            key = (rid, ans)
            if key not in dedup_map:
                dedup_map[key] = [arm]
                dedup_jobs.append((rid, key, sp, up))
            else:
                dedup_map[key].append(arm)

    print(f"[EvChain-Judge {args.model}] Unique official judge calls: {len(dedup_jobs)} (N={len(gen_rows)})", flush=True)
    if dedup_jobs:
        jw = MODEL_PATHS[args.judge_model]
        jtok = transformers.AutoTokenizer.from_pretrained(jw, use_fast=True, local_files_only=True)
        jmod = load_model_with_caps(jw, args.judge_gpu_mib, 0, args.device)
        res_txts = judge_texts_batch(jmod, jtok, [(j[2], j[3]) for j in dedup_jobs], bs=3, max_new=96)
        for (rid, key, _, _), txt in zip(dedup_jobs, res_txts):
            parsed = parse_json_obj(txt)
            for arm in dedup_map[key]:
                grades[rid][arm] = dict(raw=txt, parsed=parsed)
        save(grades_path, grades)
        del jmod
        gc.collect()
        torch.cuda.empty_cache()

    modes = sorted({r["mode"] for r in gen_rows})
    v_gold = np.array([1.0 if grades[r["id"]]["vanilla"]["parsed"].get("matched_option") == r["gold"] else 0.0 for r in gen_rows])
    is_conf = np.array([not r["anti_trap"] for r in gen_rows], dtype=bool)
    is_at = np.array([r["anti_trap"] for r in gen_rows], dtype=bool)

    print(f"\n================ [0-PARAM EVIDENCE-CHAIN E2E: StateMemBench N={len(gen_rows)}] {args.model} ================")
    arms_out = {}
    for arm in arm_names:
        ag = np.array([1.0 if grades[r["id"]][arm]["parsed"].get("matched_option") == r["gold"] else 0.0 for r in gen_rows])
        ad = np.array([1.0 if (grades[r["id"]][arm]["parsed"].get("matched_option") == r["drift"] and r["drift"] != r["gold"]) else 0.0 for r in gen_rows])
        dm, lo, hi = paired_bootstrap_ci(ag, v_gold, n_boot=5000)
        dm_c, lo_c, hi_c = paired_bootstrap_ci(ag[is_conf], v_gold[is_conf], n_boot=5000)
        by_m = {}
        mp = []
        for md in modes:
            idx_m = [i for i, r in enumerate(gen_rows) if r["mode"] == md]
            if idx_m:
                v = float(ag[idx_m].mean() * 100)
                by_m[md] = round(v, 1)
                mp.append(f"{md[:4]}={v:4.1f}")
        arms_out[arm] = dict(
            gold=round(float(ag.mean() * 100), 2),
            drift=round(float(ad.mean() * 100), 2),
            conf_gold=round(float(ag[is_conf].mean() * 100), 2),
            anti_gold=round(float(ag[is_at].mean() * 100), 2) if is_at.any() else 0.0,
            dGold=round(dm, 2), CI95=[round(lo, 2), round(hi, 2)],
            dConf=round(dm_c, 2), Conf_CI95=[round(lo_c, 2), round(hi_c, 2)],
            by_mode=by_m,
        )
        print(
            f"  {arm:24s} | Gold={ag.mean()*100:5.1f}% ({dm:+5.1f}pp [{lo:+5.1f},{hi:+5.1f}]) "
            f"| Drift={ad.mean()*100:4.1f}% | Conf={ag[is_conf].mean()*100:5.1f}% Anti={ag[is_at].mean()*100:5.1f}% | " + " ".join(mp)
        )
    summary = dict(model=args.model, n_gen=len(gen_rows), arms=arms_out)
    save(args.out / "evchain_e2e_summary.json", summary)


if __name__ == "__main__":
    main()
