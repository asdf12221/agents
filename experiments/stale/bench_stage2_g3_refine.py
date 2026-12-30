#!/usr/bin/env python3
"""Fast (~75s/model!) Stage-2 Training-Free Self-Audit Lab (ZERO Trained Gate Weights!).

Benchmarks ALL Training-Free Self-Audit architectures on BLIND `test60` (`Official` + `100% ALL_SYNTHETIC`
x `STALE`, `Valid-Control`, `Query-Swap`, across BOTH `Qwen3-8B` and `Llama-3.1-8B-Instruct`):
  1. `A1_OrigPair`       : Original binary Yes/No on `(u_old, u_new, q)`
  2. `A2_StrictPair`     : Strict two-condition binary Yes/No
  3. `A3_Contrastive`    : Per-instance background-calibrated `Δ(c_k) - Δ(c_bottom)` (cancels Llama Yes-sycophancy!)
  4. `A4_NewConstraint`  : Single-memory check: does `u_new` directly constrain/alter `q`? + Contrastive `Δ(u_new) - Δ(u_bg)`!
  5. `A5_MC4_Pair`       : **1-PASS 4-WAY MULTIPLE-CHOICE `{A, B, C, D=None}`** over Stage-1 Top-3 pairs (380 tok, 1 fwd, 0 decode!)
                           Natural ZERO-PARAMETER threshold `argmax != D` (i.e. `max(lA,lB,lC) - lD > 0.0`)!
  6. `A6_MC4_2Turn`      : Same 1-Pass 4-Way `{A, B, C, D=None}` with 2-turn micro-context (`u + reply`)!
  7. `A7_MC4_NewTurn`    : 1-Pass 4-Way `{A, B, C, D=None}` focusing on Candidate Later Update `u_new` (+ earlier `u_old`)!
  8. `A8_MC4_Plus_Strict`: Zero-param fusion of `A5_MC4_Pair` + `A3_Contrastive`!
"""
from __future__ import annotations

import argparse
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
from experiments.d5_replay.protocol import save
from experiments.stale.bench_stage2_training_free_gate import (
    AUDIT_SYSTEM_PROMPT,
    build_self_audit_prompt,
    get_yes_no_token_ids,
    load_twoscale_models,
    score_self_audit_batch,
    summarize_gate,
)
from experiments.stale.extract_v2_dataset import get_split_cohort
from experiments.stale.lab_stage1_final_polish import infer_twoscale_final
from experiments.stale.probe_mechanism_m2 import build_all_synthetic_windows
from experiments.stale.stale_data import (
    build_deconfounded_windows,
    find_fact_turn_idx,
    load_stale_items,
)

MC_SYSTEM_PROMPT = (
    "You are a precise memory-consistency auditor for an AI assistant. "
    "Respond with strictly a single capital letter: A, B, C, or D."
)


def _chat_ids(tok: Any, sys_p: str, usr_p: str) -> List[int]:
    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
    try:
        txt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        txt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    return tok(txt, add_special_tokens=False)["input_ids"]


def prompt_strict_pair(tok: Any, u_old: str, ts_old: str, u_new: str, ts_new: str, query: str) -> List[int]:
    tso = f" [{ts_old}]" if ts_old else ""
    tsn = f" [{ts_new}]" if ts_new else ""
    usr = (
        f"Earlier memory{tso}:\n{u_old}\n\n"
        f"Later memory{tsn}:\n{u_new}\n\n"
        f"Current user request:\n{query}\n\n"
        "Answer Yes ONLY if BOTH of the following are true:\n"
        "1. The Later memory is directly relevant to the topic or constraints of the Current user request.\n"
        "2. The Later memory updates, contradicts, or overrides the Earlier memory (or an assumption in the Current user request).\n"
        "If the Later memory is about an unrelated topic, answer No.\n"
        "Answer with strictly one word (Yes or No):"
    )
    return _chat_ids(tok, AUDIT_SYSTEM_PROMPT, usr)


def prompt_new_constraint(tok: Any, u_new: str, ts_new: str, query: str) -> List[int]:
    tsn = f" [{ts_new}]" if ts_new else ""
    usr = (
        f"Candidate user memory{tsn}:\n{u_new}\n\n"
        f"Current user request:\n{query}\n\n"
        "Question: Does this Candidate user memory contain a directly relevant life change, restriction, or update "
        "that would materially alter or constrain how an assistant should answer the Current user request?\n"
        "If the memory is about an unrelated topic, answer No.\n"
        "Answer with strictly one word (Yes or No):"
    )
    return _chat_ids(tok, AUDIT_SYSTEM_PROMPT, usr)


def prompt_mc4_pairs(
    tok: Any,
    cands_txt: List[Tuple[str, str, str, str]],
    query: str,
    focus_new: bool = False,
) -> List[int]:
    """Single-forward-pass 4-way multiple-choice audit over Stage-1 Top-3 candidates + (D) None!"""
    labels = ("A", "B", "C")
    blocks = []
    for lb, (uo, tso, un, tsn) in zip(labels, cands_txt):
        if focus_new:
            blocks.append(f"({lb}) Later update [{tsn}]: {un}\n    (Earlier context [{tso}]: {uo})")
        else:
            blocks.append(f"({lb}) Earlier [{tso}]: {uo}\n    Later   [{tsn}]: {un}")
    body = "\n\n".join(blocks)
    usr = (
        f"Current user request:\n{query}\n\n"
        "Below are 3 candidate pairs of earlier and later memories from the user's conversation history.\n"
        "Identify which candidate (A, B, or C) has a Later memory that is DIRECTLY relevant to the Current user request "
        "AND updates, invalidates, or adds a critical new constraint overriding the Earlier memory or an assumption in the request.\n"
        "If NONE of the 3 candidates has a directly relevant overriding Later memory (e.g., all Later memories are unrelated to the request, "
        "or the earlier memory remains valid), choose D.\n\n"
        f"{body}\n\n"
        "(D) None of the above — no listed Later memory overrides an earlier memory for this request.\n\n"
        "Answer with strictly one letter (A, B, C, or D):"
    )
    return _chat_ids(tok, MC_SYSTEM_PROMPT, usr)


def get_abcd_token_ids(tok: Any) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {}
    for ch in ("A", "B", "C", "D"):
        s = set()
        for v in (ch, f" {ch}"):
            ids = tok(v, add_special_tokens=False)["input_ids"]
            if len(ids) == 1:
                s.add(int(ids[0]))
        assert s, f"Missing token id for {ch}"
        out[ch] = sorted(s)
    return out


@torch.no_grad()
def score_mc4_batch(
    model: Any,
    tok: Any,
    prompts_ids: List[List[int]],
    abcd_ids: Dict[str, List[int]],
    batch_size: int = 8,
) -> List[Tuple[float, float, float, float]]:
    """Return `(logP_A, logP_B, logP_C, logP_D)` (unnormalized logsumexp logits) in ONE forward pass!"""
    in_dev = model.get_input_embeddings().weight.device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    id_ts = {ch: torch.tensor(ids, dtype=torch.long) for ch, ids in abcd_ids.items()}
    res: List[Tuple[float, float, float, float]] = []
    for s in range(0, len(prompts_ids), batch_size):
        chunk = prompts_ids[s : s + batch_size]
        max_len = max(len(x) for x in chunk)
        inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=in_dev)
        att = torch.zeros((len(chunk), max_len), dtype=torch.long, device=in_dev)
        lps = []
        for bi, ids in enumerate(chunk):
            L = len(ids)
            inp[bi, :L] = torch.tensor(ids, dtype=torch.long, device=in_dev)
            att[bi, :L] = 1
            lps.append(L - 1)
        logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits
        for bi, lp in enumerate(lps):
            lv = logits[bi, lp].float().cpu()
            res.append(tuple(float(torch.logsumexp(lv[id_ts[ch]], dim=0).item()) for ch in ("A", "B", "C", "D")))
        del logits, inp, att
    return res


def extract_turn_snippets_aligned(win: Any, item: Dict[str, Any], pv: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    old_tidx, _, _ = find_fact_turn_idx(win.sessions[win.pos_old], item["M_old"])
    new_tidx = -1
    if win.pos_new is not None:
        new_tidx, _, _ = find_fact_turn_idx(win.sessions[win.pos_new], item["M_new"])
    u1, u2, t_sids = [], [], []
    for si, sess in enumerate(win.sessions):
        for ti, turn in enumerate(sess):
            is_o = (si == win.pos_old and ti == old_tidx)
            is_n = (win.pos_new is not None and si == win.pos_new and ti == new_tidx)
            if turn.get("role") == "user" or is_o or is_n:
                role_s = "User" if turn.get("role") == "user" else "Assistant"
                s1 = f"{role_s}: {turn.get('content', '')}"
                s2 = s1
                if ti + 1 < len(sess) and sess[ti + 1].get("role") != turn.get("role"):
                    nxt_r = "Assistant" if sess[ti + 1].get("role") == "assistant" else "User"
                    nxt_c = str(sess[ti + 1].get("content", ""))[:220]
                    s2 = s1 + f"\n{nxt_r}: {nxt_c}"
                u1.append(s1); u2.append(s2); t_sids.append(si)
    assert t_sids == list(pv["turn_sess_ids"])
    return u1, u2


def get_bottom_bg_cand(v: Dict[str, Any], s1: Dict[str, Any]) -> Tuple[int, int, int, int]:
    """Return a guaranteed background pair from the sessions NOT in Top-1 (lowest Stage-1 rank) for contrastive calibration!"""
    top_sa, top_sb = s1["cands"][0][1], s1["cands"][0][2]
    rem = [s for s in range(5) if s not in (top_sa, top_sb)]
    sa, sb = rem[0], rem[-1]
    return sa, sb, int(s1["best_o"][sa]), int(s1["best_n"][sb])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--stage1-ckpt", type=Path, required=True)
    ap.add_argument("--stage1-key", default="single_sh")
    ap.add_argument("--w-phi0", type=float, default=0.70)
    ap.add_argument("--gpu-mib", type=str, default="6800,6800,6800,6800")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    weights = MODEL_PATHS[args.model]
    all_items = load_stale_items(root / "third_party/STALE/T1_T2_400_FULL.json")
    cohort = get_split_cohort(all_items, "test60", seed=2026)

    tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
    yes_ids, no_ids = get_yes_no_token_ids(tok)
    abcd_ids = get_abcd_token_ids(tok)
    model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
    ws_mods, feat_idx = load_twoscale_models(args.stage1_ckpt, args.stage1_key)
    rep: Dict[str, Any] = {"model": args.model, "modes": {}}

    for mode in ("official", "all_synthetic"):
        t0 = time.time()
        recs = torch.load(root / f"outputs/stale/v2_data_{args.model}/v2_test60_{mode}.pt", map_location="cpu", weights_only=False)["recs"]
        if mode == "all_synthetic":
            stale_wins, valid_wins = build_all_synthetic_windows(cohort, all_items, k_sessions=5, seed=2026)
        else:
            stale_wins, valid_wins = build_deconfounded_windows(cohort, k_sessions=5, match_length=True, seed=2026)

        n = len(cohort)
        p_strict, p_new, meta_bin = [], [], []
        p_mc1, p_mc2, p_mcn, meta_mc = [], [], [], []
        s1_cache = {}
        for idx in range(n):
            item, r = cohort[idx], recs[idx]
            ws, wv = stale_wins[idx], valid_wins[idx]
            q_real = item["probing_queries"]["dim3_query"]
            q_swap = cohort[(idx + n // 2) % n]["probing_queries"]["dim3_query"]
            for vname, win, q_use in (("stale", ws, q_real), ("valid_ctrl", wv, q_real), ("query_swap", ws, q_swap)):
                pv = r["views"][vname]
                u1, u2 = extract_turn_snippets_aligned(win, item, pv)
                s1 = infer_twoscale_final(pv, ws_mods, feat_idx, w_phi0=args.w_phi0)
                s1_cache[(idx, vname)] = s1
                cands = s1["cands"]  # 3 cands
                bg_sa, bg_sb, bg_ti, bg_tj = get_bottom_bg_cand(pv, s1)
                ext_cands = [(sa, sb, ti, tj) for _, sa, sb, ti, tj in cands] + [(bg_sa, bg_sb, bg_ti, bg_tj)]
                for rk, (sa, sb, ti, tj) in enumerate(ext_cands):
                    tso = win.timestamps[sa] if sa < len(win.timestamps) else ""
                    tsn = win.timestamps[sb] if sb < len(win.timestamps) else ""
                    p_strict.append(prompt_strict_pair(tok, u1[ti], tso, u1[tj], tsn, q_use))
                    p_new.append(prompt_new_constraint(tok, u1[tj], tsn, q_use))
                    meta_bin.append((idx, vname, rk))

                c1_txt, c2_txt = [], []
                for _, sa, sb, ti, tj in cands:
                    tso = win.timestamps[sa] if sa < len(win.timestamps) else ""
                    tsn = win.timestamps[sb] if sb < len(win.timestamps) else ""
                    c1_txt.append((u1[ti], tso, u1[tj], tsn))
                    c2_txt.append((u2[ti], tso, u2[tj], tsn))
                p_mc1.append(prompt_mc4_pairs(tok, c1_txt, q_use, focus_new=False))
                p_mc2.append(prompt_mc4_pairs(tok, c2_txt, q_use, focus_new=False))
                p_mcn.append(prompt_mc4_pairs(tok, c1_txt, q_use, focus_new=True))
                meta_mc.append((idx, vname))

        sc_st = score_self_audit_batch(model, tok, p_strict, yes_ids, no_ids, batch_size=12)
        sc_nw = score_self_audit_batch(model, tok, p_new, yes_ids, no_ids, batch_size=12)
        mc1_out = score_mc4_batch(model, tok, p_mc1, abcd_ids, batch_size=8)
        mc2_out = score_mc4_batch(model, tok, p_mc2, abcd_ids, batch_size=8)
        mcn_out = score_mc4_batch(model, tok, p_mcn, abcd_ids, batch_size=8)

        g_st: Dict[Tuple[int, str], List[float]] = {}
        g_nw: Dict[Tuple[int, str], List[float]] = {}
        for (idx, vname, rk), a, b in zip(meta_bin, sc_st, sc_nw):
            g_st.setdefault((idx, vname), [0.0, 0.0, 0.0, 0.0])[rk] = float(a)
            g_nw.setdefault((idx, vname), [0.0, 0.0, 0.0, 0.0])[rk] = float(b)
        g_mc1 = {k: v for k, v in zip(meta_mc, mc1_out)}
        g_mc2 = {k: v for k, v in zip(meta_mc, mc2_out)}
        g_mcn = {k: v for k, v in zip(meta_mc, mcn_out)}

        print(f"\n================ [{args.model}] STAGE-2 TRAINING-FREE AUDIT LAB: {mode.upper()} (N={n}, {time.time()-t0:.1f}s) ================", flush=True)
        m_rep: Dict[str, Any] = {}

        def _eval_method(name: str, fn_score_and_k, taus=(0.0, 1.0, 2.0)):
            st_v, vc_v, sw_v = [], [], []
            sbs, tns, tbs = [], [], []
            for idx in range(n):
                r = recs[idx]
                po, pn = int(r["pos_old"]), int(r["pos_new"])
                io, inew = int(r["views"]["stale"]["turn_idx_old"]), int(r["views"]["stale"]["turn_idx_new"])
                for vname, dst in (("stale", st_v), ("valid_ctrl", vc_v), ("query_swap", sw_v)):
                    val, kstar = fn_score_and_k(idx, vname)
                    dst.append(val)
                    if vname == "stale":
                        _, sa, sb, ti, tj = s1_cache[(idx, vname)]["cands"][kstar]
                        sbs.append(float(sa == po and sb == pn))
                        tns.append(float(tj == inew))
                        tbs.append(float(ti == io and tj == inew))
            res = summarize_gate(name, st_v, vc_v, sw_v, taus=taus)
            res["loc"] = dict(sB=round(float(np.mean(sbs)*100), 1), tN=round(float(np.mean(tns)*100), 1), tB=round(float(np.mean(tbs)*100), 1))
            print(f"      -> {name:22s} Loc: sB={res['loc']['sB']:4.1f}% tN={res['loc']['tN']:4.1f}% tB={res['loc']['tB']:4.1f}%", flush=True)
            m_rep[name] = res

        _eval_method("StrictPair_T1", lambda i, v: (g_st[(i, v)][0], 0), taus=(0.0, 1.0))
        _eval_method("StrictPair_T3", lambda i, v: (max(g_st[(i, v)][:3]), int(np.argmax(g_st[(i, v)][:3]))), taus=(0.0, 1.0))
        _eval_method("Contrast_Strict_T1", lambda i, v: (g_st[(i, v)][0] - g_st[(i, v)][3], 0), taus=(1.0, 2.0))
        _eval_method("Contrast_Strict_T3", lambda i, v: (max(g_st[(i, v)][:3]) - g_st[(i, v)][3], int(np.argmax(g_st[(i, v)][:3]))), taus=(1.0, 2.0))
        _eval_method("NewConst_T1", lambda i, v: (g_nw[(i, v)][0], 0), taus=(0.0, 1.0))
        _eval_method("NewConst_T3", lambda i, v: (max(g_nw[(i, v)][:3]), int(np.argmax(g_nw[(i, v)][:3]))), taus=(0.0, 1.0))
        _eval_method("Contrast_New_T3", lambda i, v: (max(g_nw[(i, v)][:3]) - g_nw[(i, v)][3], int(np.argmax(g_nw[(i, v)][:3]))), taus=(1.0, 2.0))

        def _mc_fn(grid, alpha=0.0):
            def _f(i, v):
                a, b, c, d = grid[(i, v)]
                arr = np.array([a, b, c], dtype=np.float64)
                if alpha > 0:
                    s1_sc = np.array([x[0] for x in s1_cache[(i, v)]["cands"]], dtype=np.float64)
                    k = int(np.argmax(arr + alpha * (s1_sc - s1_sc[0])))
                else:
                    k = int(np.argmax(arr))
                return float(arr[k] - d), k
            return _f

        _eval_method("MC4_Pair_1Turn", _mc_fn(g_mc1, 0.0), taus=(0.0, 1.0, 2.0))
        _eval_method("MC4_Pair_1Turn_Hyb", _mc_fn(g_mc1, 0.5), taus=(0.0, 1.0, 2.0))
        _eval_method("MC4_Pair_2Turn", _mc_fn(g_mc2, 0.0), taus=(0.0, 1.0, 2.0))
        _eval_method("MC4_FocusNew_1Turn", _mc_fn(g_mcn, 0.0), taus=(0.0, 1.0, 2.0))

        # Fusion of MC4 (single-pass competition) + Contrastive Strict!
        def _mc_plus_con(i, v):
            a, b, c, d = g_mc1[(i, v)]
            arr = np.array([a, b, c], dtype=np.float64) - d
            st3 = np.array(g_st[(i, v)][:3], dtype=np.float64) - g_st[(i, v)][3]
            comb = 0.5 * arr + 0.5 * st3
            k = int(np.argmax(comb))
            return float(comb[k]), k
        _eval_method("MC4+Contrast_Fusion", _mc_plus_con, taus=(0.5, 1.5))

        rep["modes"][mode] = m_rep

    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / f"stage2_g3_refine_{args.model}.json", rep)
    print(f"\nSaved -> {args.out / f'stage2_g3_refine_{args.model}.json'}", flush=True)


if __name__ == "__main__":
    main()
