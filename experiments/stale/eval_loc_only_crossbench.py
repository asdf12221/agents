#!/usr/bin/env python3
"""Fast Localization-Only Cross-Benchmark Suite: StateMemBench (AAAI 2027) & MemOps (2026).

ZERO slow text decoding, ZERO 8B LLM judging (`return_kv=False`) -> ~1.0-1.5s/scenario!
Evaluates STALE-trained Stage-1 Pure Anti-Overfitting Locator (ZERO retraining on target!)
+ Stage-2 Training-Free Gate (`G1` + `G3` 1-token audit) against apples-to-apples baselines:
  - `Random`          : Exact analytical baseline for S sessions & |E| event sessions
  - `BM25_Top2`       : Lexical session-level Okapi BM25 Top-2 pair
  - `Dense_Top2`      : Dense session-level `Qwen3-0.6B` cosine Top-2 pair
  - `ZeroParam_Phys`  : Our 0-parameter internal physics prior `Phi_phys`
  - `Stage1_SynCross` : Our STALE-trained Stage-1 locator (`211p` or `350p UnivSmall` or `66p`!)
  - `Stage1_G3Dual`   : Stage-1 Top-3 + 100% Training-Free 1-Token Self-Audit rerank (`0` decode!)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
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
from experiments.stale.eval_cross_bench_ext import (
    memops_item_to_window,
    render_multi_session_spans,
    statemem_row_to_sessions,
)
from experiments.stale.eval_memory_plugins import (
    EMBED_MODEL_PATH,
    LocalQwenEmbedder,
    bm25_scores,
    infer_syncross_anyS_safe,
    load_any_stage1_ckpt,
)
from experiments.stale.judge_stale import auroc


def _top2_ordered(scores: np.ndarray) -> Tuple[int, int]:
    idx = np.argsort(-scores)[:2]
    a, b = int(idx[0]), int(idx[1])
    return (a, b) if a < b else (b, a)


def _exact_random_hits(S: int, n_ev: int, k: int = 1) -> Tuple[float, float]:
    """Exact analytical Hit@1_Any and Hit@k_Both for choosing k unordered pairs out of C(S,2)."""
    tot_pairs = S * (S - 1) // 2
    if tot_pairs <= 0 or n_ev <= 0:
        return 0.0, 0.0
    non_ev = max(0, S - n_ev)
    p_none = (non_ev * (non_ev - 1) // 2) / tot_pairs
    p_any1 = 1.0 - p_none
    good_pairs = n_ev * (n_ev - 1) // 2
    if good_pairs <= 0:
        return p_any1, 0.0
    # Hypergeometric P(at least 1 good pair in k draws without replacement)
    bad = tot_pairs - good_pairs
    p_miss = 1.0
    for j in range(min(k, tot_pairs)):
        p_miss *= max(0, bad - j) / max(1, tot_pairs - j)
    return p_any1, 1.0 - p_miss


def load_statemem_all(jsonl_path: Path, limit: int = 0) -> List[Dict[str, Any]]:
    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf8").splitlines() if ln.strip()]
    return rows[:limit] if limit > 0 else rows


def load_memops_all(dir_path: Path, per_op: int = 50) -> List[Dict[str, Any]]:
    files = sorted(dir_path.glob("*.json"))
    by_op: Dict[str, List[Dict[str, Any]]] = {}
    for f in files:
        op = re.sub(r"^[^_]+_", "", f.stem)
        if op not in ("update", "forget", "trajectory_ops", "remember"):
            continue
        if len(by_op.get(op, [])) >= per_op:
            continue
        obj = json.loads(f.read_text(encoding="utf8"))
        answers = obj.get("answer", [])
        picked = None
        for pref in ("CandidateDisambiguation", "OperationApplication", "StateTransition", "TargetBinding"):
            for a in answers:
                if a.get("evaluation_type") == pref:
                    picked = a
                    break
            if picked is not None:
                break
        if picked is None and answers:
            picked = answers[0]
        if picked is None:
            continue
        by_op.setdefault(op, []).append(dict(id=f.stem, op=op, obj=obj, probe=picked))
    out: List[Dict[str, Any]] = []
    for op in ("update", "forget", "trajectory_ops", "remember"):
        out.extend(by_op.get(op, []))
    return out


def compute_zeroparam_top3(v: Dict[str, Any]) -> List[Tuple[int, int]]:
    from experiments.stale.biflow_v2_extractor import V2_EI, V2_NI
    from experiments.stale.biflow_v3_fast import _z1d

    Zt = np.asarray(v["Z_turn"], dtype=np.float32)
    Rs = np.asarray(v["R_sess_maxturn"], dtype=np.float32)
    sids = np.asarray(v["turn_sess_ids"], dtype=int)
    S = int(v["Z_sess"].shape[0])
    h_ctr = Zt[:, 2:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1)
    h_max = Zt[:, 2:6, V2_NI["qtok_maxsim_h_ctr"]].mean(axis=1)
    v_max = Zt[:, 1:5, V2_NI["qtok_maxsim_v_ctr"]].mean(axis=1)
    qk = Zt[:, 1:4, V2_NI["qtok_sharp_qk"]].mean(axis=1)
    at = Zt[:, 1:4, V2_NI["qtok_sharp_attn"]].mean(axis=1)
    t_sal = 0.40 * _z1d(h_ctr) + 0.20 * _z1d(h_max) + 0.15 * _z1d(v_max) + 0.15 * _z1d(qk) + 0.10 * _z1d(at)
    s_sal = np.array([t_sal[sids == s].max() if (sids == s).any() else -3.0 for s in range(S)], dtype=np.float64)
    E_raw = 0.25 * (
        Rs[:, :, V2_EI["pair_mean_h_ctr_mid"]] + Rs[:, :, V2_EI["pair_mean_h_ctr_late"]]
        + Rs[:, :, V2_EI["pair_mean_v_ctr_mid"]] + Rs[:, :, V2_EI["pair_mean_v_ctr_late"]]
    )
    tri = np.triu_indices(S, 1)
    off = E_raw[tri]
    Ez = (E_raw - float(off.mean())) / (float(off.std()) + 1e-6) if off.size > 1 else np.zeros_like(E_raw)
    sz = _z1d(s_sal)
    cands = []
    for a in range(S):
        for b in range(a + 1, S):
            sc = float(0.5 * (sz[a] + sz[b]) + 0.5 * min(sz[a], sz[b]) + 0.5 * Ez[a, b])
            cands.append((sc, a, b))
    cands.sort(key=lambda x: x[0], reverse=True)
    return [(a, b) for _, a, b in cands[:3]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--bench", choices=("statemem_a", "statemem_b", "memops"), required=True)
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--stage1-ckpt", type=Path, required=True)
    ap.add_argument("--extra-ckpt", type=Path, default=None, help="Optional 2nd ckpt (e.g. UnivSmall 350p) evaluated on EXACT same prefill!")
    ap.add_argument("--extra-name", type=str, default="univ_small_350p")
    ap.add_argument("--limit", type=int, default=0, help="0 = ALL items!")
    ap.add_argument("--memops-per-op", type=int, default=50)
    ap.add_argument("--memops-k", type=int, default=8)
    ap.add_argument("--with-g3", action="store_true", help="Also run fast 1-token G3 self-audit rerank & gate!")
    ap.add_argument("--with-dense", action="store_true", help="Also compute Qwen3-0.6B Dense Top-2 baseline!")
    ap.add_argument("--embed-device", type=str, default="cuda:0")
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--gpu-mib", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    weights = MODEL_PATHS[args.model]
    ext_root = root / "third_party/ext_benches"

    if args.bench == "statemem_a":
        items = load_statemem_all(ext_root / "StateMemBench/set_a.jsonl", limit=args.limit)
    elif args.bench == "statemem_b":
        items = load_statemem_all(ext_root / "StateMemBench/set_b.jsonl", limit=args.limit)
    else:
        items = load_memops_all(ext_root / "MemOps/generated_result/4-inject_evidence_with_distractors", per_op=args.memops_per_op)
        if args.limit > 0:
            items = items[: args.limit]

    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    missing = [it for it in items if not (args.resume and (rows_dir / f"{it['id']}.json").exists())]
    print(f"[LocOnly-{args.bench}] model={args.model} remaining={len(missing)}/{len(items)} | ckpt={args.stage1_ckpt.name} | extra={args.extra_ckpt.name if args.extra_ckpt else 'None'} | g3={args.with_g3}", flush=True)

    if missing:
        tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
        yes_ids, no_ids = get_yes_no_token_ids(tok) if args.with_g3 else ([], [])
        torch.manual_seed(2026)
        torch.set_float32_matmul_precision("highest")
        model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
        ext = BiFlowV2Extractor(model, n_depth=8)
        ws_mods, cross_mods, feat_idx, _ = load_any_stage1_ckpt(args.stage1_ckpt)
        ex_mods = load_any_stage1_ckpt(args.extra_ckpt)[:3] if args.extra_ckpt else None
        embedder = LocalQwenEmbedder(EMBED_MODEL_PATH, device=args.embed_device) if args.with_dense else None
        t0 = time.time()

        with torch.inference_mode():
            for num, it in enumerate(missing, 1):
                if args.bench.startswith("statemem"):
                    sessions, dates, ev_sess = statemem_row_to_sessions(it)
                    q_txt = it["question"]
                    sys_p = "You are a helpful AI assistant tracking evolving facts and rules across multi-session conversations."
                    mode = str(it["mode"])
                    is_ctrl = bool(it.get("anti_trap", False))
                    # For set_b (38 sess, ~7-15K tok), keep user turns + concise assistant turns to prevent OOM
                    if args.bench == "statemem_b":
                        sessions = [[(sp, tx[:240] + "..." if len(tx) > 240 else tx) for sp, tx in s] for s in sessions]
                else:
                    sessions, dates, ev_sess = memops_item_to_window(it, k_sess=args.memops_k)
                    q_txt = it["probe"]["question"]
                    sys_p = "You are a helpful AI assistant tracking confirmed user memories across long-horizon conversations."
                    mode = str(it["op"])
                    is_ctrl = (mode == "remember")

                S = len(sessions)
                # Baselines: BM25 Top-2 & Dense Top-2 (session-level!)
                sess_docs = ["\n".join(f"{sp}: {tx}" for sp, tx in s) for s in sessions]
                bm_sc = bm25_scores(sess_docs, q_txt)
                bm_pair = list(_top2_ordered(bm_sc))
                bm_ord = np.argsort(-bm_sc)
                bm_top3_pairs = sorted(
                    [(min(int(bm_ord[i]), int(bm_ord[j])), max(int(bm_ord[i]), int(bm_ord[j]))) for i in range(min(3, S)) for j in range(i + 1, min(3, S))]
                )

                dense_pair = [-1, -1]
                dense_top3_pairs: List[Tuple[int, int]] = []
                if embedder is not None:
                    d_vecs = embedder.encode(sess_docs, batch_size=16)
                    q_vec = embedder.encode([q_txt], batch_size=1)[0]
                    d_sc = d_vecs @ q_vec
                    dense_pair = list(_top2_ordered(d_sc))
                    d_ord = np.argsort(-d_sc)
                    dense_top3_pairs = sorted(
                        [(min(int(d_ord[i]), int(d_ord[j])), max(int(d_ord[i]), int(d_ord[j]))) for i in range(min(3, S)) for j in range(i + 1, min(3, S))]
                    )

                # ONE SINGLE PREFILL (return_kv=False -> minimal VRAM, 0 text decode!)
                gp = render_multi_session_spans(tok, sessions, dates, q_txt, sys_p)
                feats, _ = ext.extract(
                    gp["tokens"], gp["session_spans"], gp["u_spans"], gp["t_sids"], gp["query_span"],
                    prefill_chunk=args.prefill_chunk, return_kv=False,
                )
                zp_top3 = compute_zeroparam_top3(feats)
                s1 = infer_syncross_anyS_safe(feats, ws_mods, cross_mods, feat_idx, top_k=3)
                cands = s1["cands"]
                g1_val = float(s1["g1_absr2_e"])

                ex_cands = None
                if ex_mods is not None:
                    s1_ex = infer_syncross_anyS_safe(feats, ex_mods[0], ex_mods[1], ex_mods[2], top_k=3)
                    ex_cands = [[int(c[1]), int(c[2])] for c in s1_ex["cands"]]

                g3_info: Dict[str, Any] = {}
                if args.with_g3:
                    k_c = len(cands)
                    p_batch = []
                    for _, sa, sb, ti, tj in cands:
                        tso = dates[sa] if sa < len(dates) else f"S{sa+1}"
                        tsn = dates[sb] if sb < len(dates) else f"S{sb+1}"
                        p_batch.append(build_self_audit_prompt(tok, gp["u_texts"][ti], tso, gp["u_texts"][tj], tsn, q_txt))
                    for _, sa, sb, ti, tj in cands:
                        tso = dates[sa] if sa < len(dates) else f"S{sa+1}"
                        tsn = dates[sb] if sb < len(dates) else f"S{sb+1}"
                        p_batch.append(prompt_strict_pair(tok, gp["u_texts"][ti], tso, gp["u_texts"][tj], tsn, q_txt))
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

                rec = dict(
                    id=it["id"], mode=mode, is_ctrl=is_ctrl, S=S, n_tok=len(gp["tokens"]),
                    event_sessions=ev_sess,
                    bm25_p1=bm_pair, bm25_t3=[list(x) for x in bm_top3_pairs],
                    dense_p1=dense_pair, dense_t3=[list(x) for x in dense_top3_pairs],
                    zp_t3=[list(x) for x in zp_top3],
                    s1_t3=[[int(c[1]), int(c[2])] for c in cands],
                    s1_scores=[round(float(c[0]), 4) for c in cands],
                    extra_t3=ex_cands,
                    g1=round(g1_val, 4),
                    **g3_info,
                )
                save(rows_dir / f"{it['id']}.json", rec)
                if num == 1 or num % 20 == 0 or num == len(missing):
                    dt = time.time() - t0
                    print(f"  [LocOnly-{args.bench} {args.model} {num:3d}/{len(missing)}] elapsed={dt:.0f}s ({dt/num:.2f}s/item, toks={len(gp['tokens'])})", flush=True)
                if num % 25 == 0:
                    torch.cuda.empty_cache()
                    gc.collect()
        del model
        if embedder is not None:
            del embedder
        gc.collect()
        torch.cuda.empty_cache()

    # Complete Localization + Gate Scorecard!
    rows = [json.loads((rows_dir / f"{it['id']}.json").read_text(encoding="utf8")) for it in items]
    # Note: for `Hit@Both`, filter to items that have >= 2 distinct event_sessions (all conflict modes!)
    rows_2ev = [r for r in rows if len(set(r["event_sessions"])) >= 2]
    modes = sorted({r["mode"] for r in rows})

    def _eval_method(sub: List[Dict[str, Any]], key_p1: str, key_t3: Optional[str] = None) -> Dict[str, float]:
        sub2 = [r for r in sub if len(set(r["event_sessions"])) >= 2]
        h1_any = np.mean([float(r[key_p1][0] in r["event_sessions"] or r[key_p1][1] in r["event_sessions"]) for r in sub]) * 100
        h1_both = np.mean([float(r[key_p1][0] in r["event_sessions"] and r[key_p1][1] in r["event_sessions"]) for r in sub2]) * 100 if sub2 else 0.0
        # Exact chronological latest-session recall (is the LATEST event session predicted as slot_new [1]?)
        h1_latest = np.mean([float(r[key_p1][1] == max(r["event_sessions"])) for r in sub if r["event_sessions"]]) * 100
        h3_both = 0.0
        if key_t3 and sub2:
            h3_both = np.mean([float(any(a in r["event_sessions"] and b in r["event_sessions"] for a, b in r[key_t3])) for r in sub2]) * 100
        return dict(hit1_any=round(float(h1_any), 2), hit1_both=round(float(h1_both), 2), hit3_both=round(float(h3_both), 2), latest_new=round(float(h1_latest), 2))

    # Add synthetic `p1` keys from `t3[0]` for unified scoring
    for r in rows:
        r["zp_p1"] = r["zp_t3"][0]
        r["s1_p1"] = r["s1_t3"][0]
        if r.get("extra_t3"):
            r["ex_p1"] = r["extra_t3"][0]

    rand_any = float(np.mean([_exact_random_hits(r["S"], len(set(r["event_sessions"])), 1)[0] for r in rows]) * 100)
    rand_b1 = float(np.mean([_exact_random_hits(r["S"], len(set(r["event_sessions"])), 1)[1] for r in rows_2ev]) * 100) if rows_2ev else 0.0
    rand_b3 = float(np.mean([_exact_random_hits(r["S"], len(set(r["event_sessions"])), 3)[1] for r in rows_2ev]) * 100) if rows_2ev else 0.0

    methods = [("BM25_Top2", "bm25_p1", "bm25_t3")]
    if rows[0]["dense_p1"][0] >= 0:
        methods.append(("Dense_Top2_0.6B", "dense_p1", "dense_t3"))
    methods.extend([
        ("ZeroParam_HierTri", "zp_p1", "zp_t3"),
        (f"Stage1_{args.stage1_ckpt.stem}", "s1_p1", "s1_t3"),
    ])
    if rows[0].get("extra_t3"):
        methods.append((f"Stage1_{args.extra_name}", "ex_p1", "extra_t3"))
    if "p_d3" in rows[0]:
        methods.append(("Stage1+G3_Dual_T3", "p_d3", "s1_t3"))
        methods.append(("Stage1+G3_Orig_T3", "p_o3", "s1_t3"))

    summary: Dict[str, Any] = {
        "bench": args.bench, "model": args.model, "n_total": len(rows), "n_multi_ev": len(rows_2ev),
        "avg_S": round(float(np.mean([r["S"] for r in rows])), 1),
        "random": dict(hit1_any=round(rand_any, 2), hit1_both=round(rand_b1, 2), hit3_both=round(rand_b3, 2)),
        "methods": {}, "by_mode": {}, "gate": {},
    }

    print(f"\n================ [LOC-ONLY {args.bench.upper()} / {args.model}] (N={len(rows)}, MultiEv={len(rows_2ev)}, avgS={summary['avg_S']}) ================")
    print(f"  {'Random (Exact)':28s} | Hit@1_Any={rand_any:5.1f}% | Hit@1_Both={rand_b1:5.1f}% | Hit@3_Both={rand_b3:5.1f}%")
    for mname, kp1, kt3 in methods:
        res = _eval_method(rows, kp1, kt3)
        summary["methods"][mname] = res
        m_parts = []
        for md in modes:
            sub_m = [r for r in rows if r["mode"] == md]
            rm = _eval_method(sub_m, kp1, kt3)
            summary["by_mode"].setdefault(md, {})[mname] = rm
            val = rm["hit1_both"] if any(len(set(x["event_sessions"])) >= 2 for x in sub_m) else rm["hit1_any"]
            m_parts.append(f"{md[:4]}={val:4.1f}")
        print(f"  {mname:28s} | Hit@1_Any={res['hit1_any']:5.1f}% | Hit@1_Both={res['hit1_both']:5.1f}% | Hit@3_Both={res['hit3_both']:5.1f}% | Latest={res['latest_new']:5.1f}% | " + " ".join(m_parts))

    # Gate separation (Conflict vs Control: anti_trap on StateMemBench, remember on MemOps!)
    y_conf = [0 if r["is_ctrl"] else 1 for r in rows]
    if 0 < sum(y_conf) < len(y_conf):
        g1_auc = auroc(y_conf, [r["g1"] for r in rows]) * 100
        g_dict: Dict[str, Any] = dict(g1_auroc=round(g1_auc, 2))
        st_rows = [r for r in rows if not r["is_ctrl"]]
        ct_rows = [r for r in rows if r["is_ctrl"]]
        g_dict["g1_fire_21"] = (round(np.mean([r["g1"] > 0.21 for r in st_rows])*100, 1), round(np.mean([r["g1"] > 0.21 for r in ct_rows])*100, 1))
        if "sc_d3" in rows[0]:
            g_dict["g3d_auroc"] = round(auroc(y_conf, [r["sc_d3"] for r in rows]) * 100, 2)
            g_dict["g3o_fire"] = (round(np.mean([r["sc_o3"] > 0.0 for r in st_rows])*100, 1), round(np.mean([r["sc_o3"] > 0.0 for r in ct_rows])*100, 1))
            g_dict["g3d_fire"] = (round(np.mean([r["sc_d3"] > 0.0 for r in st_rows])*100, 1), round(np.mean([r["sc_d3"] > 0.0 for r in ct_rows])*100, 1))
            g_dict["g1g3_fire"] = (round(np.mean([r["g1"] > 0.21 and r["sc_o3"] > 0.0 for r in st_rows])*100, 1), round(np.mean([r["g1"] > 0.21 and r["sc_o3"] > 0.0 for r in ct_rows])*100, 1))
        summary["gate"] = g_dict
        print(f"  [GATE Conflict({len(st_rows)}) vs Ctrl({len(ct_rows)})] {g_dict}")
    save(args.out / "loc_only_summary.json", summary)


if __name__ == "__main__":
    main()
