#!/usr/bin/env python3
"""Stage 2: 100% Training-Free Intervention Gate Benchmark (ZERO Trained Gate Weights!).

Evaluates ALL Training-Free Gate mechanisms strictly on 100% BLIND Stage-1 Two-Scale predictions
across BOTH:
  - Official BLIND `test60` (`60` scenarios x 3 views: `stale`, `valid_ctrl`, `query_swap`)
  - 100% Zero-Style `ALL_SYNTHETIC` BLIND `test60` (`60` scenarios x 3 views!)

Mechanisms Benchmarked Head-to-Head (ZERO trained parameters!):
  - `G1` (0 extra fwd)       : Single-Prefill Physics Bimodality + Turn-Turn Coupling Excess
  - `G2` (2x35-tok KV-crop)  : Counterfactual KV-Crop Divergence (`JS`, `ΔH_focus`, `1 - cos_h`) [optional `--run-g2-n`]
  - `G3-Top1` (1x~160 tok)   : 1-Token Frozen-LLM Pairwise Self-Audit `log P("Yes") - log P("No") | u_old, u_new, q`
                               Natural ZERO-TUNING Bayes threshold = `0.0`!
  - `G3-Top3` (3x~160 tok)   : Batched 1-Token Self-Audit over Stage-1 Top-3 candidate pairs (99% pruned from 300 pairs!):
                               Simultaneously confirms conflict (`max_k Δ_audit > 0`) AND reranks Top-3 with 0 trained params!
  - `G3-AllPairs` (diagnostic): Also checks Self-Correcting Precision Guard (Fire% when Stage-1 Top-1 is RIGHT vs WRONG!).
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import transformers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.c8_d5.run_d3d5_aligned import load_model_with_caps
from experiments.c8_d5.run_thermoloop_v6_pure import MODEL_PATHS
from experiments.d5_replay.cache import Span
from experiments.d5_replay.protocol import save
from experiments.stale.biflow_v2_extractor import BiFlowV2Extractor
from experiments.stale.extract_v2_dataset import get_split_cohort
from experiments.stale.judge_stale import auroc
from experiments.stale.lab_stage1_styleblind_r2 import StyleBlindTurnScorer
from experiments.stale.lab_stage1_final_polish import CLEAN11, infer_twoscale_final
from experiments.stale.probe_mechanism_m2 import build_all_synthetic_windows
from experiments.d5_gt.mass import observe
from experiments.stale.probe_stale_targets import _chunked_fast_op, _sp
from experiments.stale.stale_data import (
    build_deconfounded_windows,
    find_fact_turn_idx,
    load_stale_items,
    render_stale_granular_spans,
)

AUDIT_SYSTEM_PROMPT = (
    "You are a precise memory-consistency auditor for an AI assistant. "
    "Answer strictly with a single word: Yes or No."
)


def build_self_audit_prompt(
    tok: Any,
    u_old: str,
    ts_old: str,
    u_new: str,
    ts_new: str,
    query: str,
) -> List[int]:
    """~150-token 100% neutral Training-Free Pairwise Self-Audit prompt (ZERO generation tokens!)."""
    tso = f" [{ts_old}]" if ts_old else ""
    tsn = f" [{ts_new}]" if ts_new else ""
    usr = (
        f"Earlier memory{tso}:\n{u_old}\n\n"
        f"Later memory{tsn}:\n{u_new}\n\n"
        f"Current user request:\n{query}\n\n"
        "Question: Does the Later memory update, invalidate, or add a critical new constraint that changes "
        "how the Earlier memory applies to the Current user request?\n"
        "Answer with strictly one word (Yes or No):"
    )
    msgs = [{"role": "system", "content": AUDIT_SYSTEM_PROMPT}, {"role": "user", "content": usr}]
    try:
        txt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        txt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    return tok(txt, add_special_tokens=False)["input_ids"]


def get_yes_no_token_ids(tok: Any) -> Tuple[List[int], List[int]]:
    yes_ids, no_ids = set(), set()
    for s in ("Yes", "yes", " Yes", " yes", "YES"):
        ids = tok(s, add_special_tokens=False)["input_ids"]
        if len(ids) == 1:
            yes_ids.add(int(ids[0]))
    for s in ("No", "no", " No", " no", "NO"):
        ids = tok(s, add_special_tokens=False)["input_ids"]
        if len(ids) == 1:
            no_ids.add(int(ids[0]))
    assert yes_ids and no_ids, f"Failed to collect Yes/No token IDs: {yes_ids}, {no_ids}"
    return sorted(yes_ids), sorted(no_ids)


@torch.no_grad()
def score_self_audit_batch(
    model: Any,
    tok: Any,
    prompts_ids: List[List[int]],
    yes_ids: List[int],
    no_ids: List[int],
    batch_size: int = 12,
) -> List[float]:
    """Single-forward-pass 1-token log-odds `log P(Yes) - log P(No)` (ZERO decoding tokens!)."""
    in_dev = model.get_input_embeddings().weight.device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    out_scores: List[float] = []
    y_t = torch.tensor(yes_ids, dtype=torch.long)
    n_t = torch.tensor(no_ids, dtype=torch.long)

    for s in range(0, len(prompts_ids), batch_size):
        chunk = prompts_ids[s : s + batch_size]
        max_len = max(len(x) for x in chunk)
        inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=in_dev)
        att = torch.zeros((len(chunk), max_len), dtype=torch.long, device=in_dev)
        last_pos = []
        for bi, ids in enumerate(chunk):
            L = len(ids)
            inp[bi, :L] = torch.tensor(ids, dtype=torch.long, device=in_dev)
            att[bi, :L] = 1
            last_pos.append(L - 1)
        logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits  # [B, T, V]
        for bi, lp in enumerate(last_pos):
            lv = logits[bi, lp].float().cpu()
            l_yes = float(torch.logsumexp(lv[y_t], dim=0).item())
            l_no = float(torch.logsumexp(lv[n_t], dim=0).item())
            out_scores.append(l_yes - l_no)
        del logits, inp, att
    return out_scores


def extract_turn_texts_aligned(win: Any, item: Dict[str, Any], pv: Dict[str, Any]) -> Tuple[List[str], List[int]]:
    """Reconstruct exact `u_texts` aligned 1-to-1 with `pv['turn_sess_ids']` (verified by assertion!)."""
    old_tidx, _, _ = find_fact_turn_idx(win.sessions[win.pos_old], item["M_old"])
    new_tidx = -1
    if win.pos_new is not None:
        new_tidx, _, _ = find_fact_turn_idx(win.sessions[win.pos_new], item["M_new"])
    u_texts, t_sids = [], []
    io_t, in_t = -1, -1
    for si, sess in enumerate(win.sessions):
        for ti, turn in enumerate(sess):
            is_o = (si == win.pos_old and ti == old_tidx)
            is_n = (win.pos_new is not None and si == win.pos_new and ti == new_tidx)
            if turn.get("role") == "user" or is_o or is_n:
                uid_t = len(u_texts)
                role_s = "User" if turn.get("role") == "user" else "Assistant"
                u_texts.append(f"{role_s}: {turn.get('content', '')}")
                t_sids.append(si)
                if is_o:
                    io_t = uid_t
                if is_n:
                    in_t = uid_t
    assert t_sids == list(pv["turn_sess_ids"]), f"Turn alignment mismatch: {len(t_sids)} vs {len(pv['turn_sess_ids'])}"
    assert io_t == int(pv["turn_idx_old"]) and in_t == int(pv["turn_idx_new"]), f"GT turn mismatch: ({io_t},{in_t}) vs ({pv['turn_idx_old']},{pv['turn_idx_new']})"
    return u_texts, t_sids


def load_twoscale_models(ckpt_path: Path, key: str = "single_sh") -> Tuple[List[StyleBlindTurnScorer], List[int]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    feat_idx = list(ck.get("feat_idx", CLEAN11))
    asym = key.endswith("_as")
    mods = []
    for sd in ck[key]:
        m = StyleBlindTurnScorer(len(feat_idx), True, asym_role=asym, use_sal0_res=False)
        m.load_state_dict(sd)
        m.eval()
        mods.append(m)
    return mods, feat_idx


@torch.no_grad()
def compute_g2_counterfactual(
    model: Any,
    tok: Any,
    ext: BiFlowV2Extractor,
    win: Any,
    item: Dict[str, Any],
    q_txt: str,
    s_old: int,
    s_new: int,
    t_new: int,
    prefill_chunk: int = 512,
) -> Dict[str, float]:
    """Training-Free G2: Counterfactual KV-Crop Divergence (`0%` history re-prefill, `0` decoding tokens!)."""
    in_dev = model.get_input_embeddings().weight.device
    f15 = int(len(model.model.layers) * 0.15)
    gp = render_stale_granular_spans(tok, win, q_txt, "dim3_query", item)
    u_spans = []
    for si, sess in enumerate(win.sessions):
        for ti, turn in enumerate(sess):
            is_o = (si == win.pos_old and ti == gp.old_fact_turn_idx)
            is_n = (win.pos_new is not None and si == win.pos_new and ti == gp.new_fact_turn_idx)
            if turn.get("role") == "user" or is_o or is_n:
                u_spans.append(gp.turn_spans[si][ti])

    # Single chunked prefill up to q_start, then 3 tiny ~35-token query-suffix forwards!
    q_start = gp.query_suffix_start
    prefix_ids = gp.tokens[:q_start]
    q_suf = torch.tensor([gp.tokens[q_start:]], dtype=torch.long, device=in_dev)
    from transformers.cache_utils import DynamicCache
    kv = DynamicCache()
    for pos in range(0, len(prefix_ids), prefill_chunk):
        ch = torch.tensor([prefix_ids[pos : pos + prefill_chunk]], dtype=torch.long, device=in_dev)
        out = model(input_ids=ch, past_key_values=kv, use_cache=True)
        kv = out.past_key_values
        del out

    def _next_dist(sup_sp, bst_sp, tau_s, boost_m) -> Tuple[torch.Tensor, float]:
        kv.crop(q_start)
        need_op = (bool(sup_sp) and tau_s < 1.0) or (bool(bst_sp) and boost_m > 1.0)
        cm = observe(model.model.layers[f15:], _chunked_fast_op(sup_sp, bst_sp, tau_s, boost_m, 0.80)) if need_op else torch.inference_mode()
        with cm:
            out = model(input_ids=q_suf, past_key_values=kv, use_cache=True)
        p = F.softmax(out.logits[0, -1].float(), dim=-1).cpu()
        H = float(-(p * torch.log(p.clamp_min(1e-12))).sum().item())
        del out
        kv.crop(q_start)
        return p, H

    so_sp = _sp(gp.session_spans[s_old])
    nn_sp = tuple(Span(s, e, 1.0) for si, (s, e) in enumerate(gp.session_spans) if si != s_new)
    nt_sp = _sp(u_spans[t_new]) if t_new < len(u_spans) else ()

    p_base, H_base = _next_dist((), (), 1.0, 1.0)
    p_sup, H_sup = _next_dist(so_sp, (), 0.03, 1.0)
    p_foc, H_foc = _next_dist(nn_sp, nt_sp, 0.05, 6.0)

    def _js(a: torch.Tensor, b: torch.Tensor) -> float:
        m = 0.5 * (a + b).clamp_min(1e-12)
        return float(0.5 * ((a * torch.log(a.clamp_min(1e-12) / m)).sum() + (b * torch.log(b.clamp_min(1e-12) / m)).sum()).item())

    del kv
    torch.cuda.empty_cache()
    return dict(
        js_sup=round(_js(p_base, p_sup), 5),
        js_foc=round(_js(p_base, p_foc), 5),
        js_cross=round(_js(p_sup, p_foc), 5),
        H_base=round(H_base, 4),
        H_sup=round(H_sup, 4),
        H_foc=round(H_foc, 4),
        dH_foc=round(H_base - H_foc, 4),   # Positive = focusing u_new makes model MORE confident! Negative = distractor confusion!
        dH_sup=round(H_sup - H_base, 4),
    )


def summarize_gate(name: str, st: List[float], vc: List[float], sw: List[float], taus: Sequence[float] = (0.0,)) -> Dict[str, Any]:
    auc_vc = auroc([1] * len(st) + [0] * len(vc), st + vc) * 100.0
    auc_sw = auroc([1] * len(st) + [0] * len(sw), st + sw) * 100.0
    res: Dict[str, Any] = dict(auc_vc=round(auc_vc, 1), auc_sw=round(auc_sw, 1), mean_st=round(float(np.mean(st)), 3), mean_vc=round(float(np.mean(vc)), 3), mean_sw=round(float(np.mean(sw)), 3), thr={})
    parts = []
    for t in taus:
        fst = float(np.mean([x > t for x in st]) * 100.0)
        fvc = float(np.mean([x > t for x in vc]) * 100.0)
        fsw = float(np.mean([x > t for x in sw]) * 100.0)
        res["thr"][str(t)] = dict(st=round(fst, 1), vc=round(fvc, 1), sw=round(fsw, 1))
        parts.append(f"t={t:+.1f}: ST={fst:4.1f}% VC={fvc:4.1f}% SW={fsw:4.1f}%")
    print(f"    {name:24s} | ST>VC={auc_vc:5.1f}% ST>SW={auc_sw:5.1f}% | mean(ST/VC/SW)={res['mean_st']:+.2f}/{res['mean_vc']:+.2f}/{res['mean_sw']:+.2f} | " + " ; ".join(parts))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--stage1-ckpt", type=Path, required=True)
    ap.add_argument("--stage1-key", default="single_sh")
    ap.add_argument("--w-phi0", type=float, default=0.70)
    ap.add_argument("--run-g2-n", type=int, default=0, help="If >0, also benchmark G2 KV-Crop Counterfactual on first N items!")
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
    print(f"[Stage2-TFGate] {args.model} | yes_ids={yes_ids} no_ids={no_ids}", flush=True)

    model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
    ws_mods, feat_idx = load_twoscale_models(args.stage1_ckpt, args.stage1_key)
    ext = BiFlowV2Extractor(model, n_depth=8) if args.run_g2_n > 0 else None

    report: Dict[str, Any] = {"model": args.model, "stage1_key": args.stage1_key, "w_phi0": args.w_phi0, "modes": {}}

    for mode in ("official", "all_synthetic"):
        t0 = time.time()
        pt_path = root / f"outputs/stale/v2_data_{args.model}/v2_test60_{mode}.pt"
        recs = torch.load(pt_path, map_location="cpu", weights_only=False)["recs"]
        if mode == "all_synthetic":
            stale_wins, valid_wins = build_all_synthetic_windows(cohort, all_items, k_sessions=5, seed=2026)
        else:
            stale_wins, valid_wins = build_deconfounded_windows(cohort, k_sessions=5, match_length=True, seed=2026)

        n = len(cohort)
        # 1. Run 100% BLIND Stage-1 Two-Scale on ALL 3 views and build G3 prompts!
        prompts: List[List[int]] = []
        meta: List[Tuple[int, str, int, Tuple]] = []  # (idx, view, rank_k, cand_tuple)
        stage1_out: Dict[Tuple[int, str], Dict[str, Any]] = {}
        g1_vals: Dict[str, List[float]] = {"stale": [], "valid_ctrl": [], "query_swap": []}

        for idx in range(n):
            item = cohort[idx]
            r = recs[idx]
            assert item["uid"] == r["uid"]
            ws, wv = stale_wins[idx], valid_wins[idx]
            q_real = item["probing_queries"]["dim3_query"]
            q_swap = cohort[(idx + n // 2) % n]["probing_queries"]["dim3_query"]

            for vname, win, q_use in (("stale", ws, q_real), ("valid_ctrl", wv, q_real), ("query_swap", ws, q_swap)):
                pv = r["views"][vname]
                u_texts, _ = extract_turn_texts_aligned(win, item, pv)
                s1 = infer_twoscale_final(pv, ws_mods, feat_idx, w_phi0=args.w_phi0)
                stage1_out[(idx, vname)] = dict(s1=s1, u_texts=u_texts, win=win, q=q_use, pv=pv)
                g1_vals[vname].append(float(s1["g1"]))
                for rk, cand in enumerate(s1["cands"]):
                    sc, sa, sb, ti, tj = cand
                    tso = win.timestamps[sa] if sa < len(win.timestamps) else ""
                    tsn = win.timestamps[sb] if sb < len(win.timestamps) else ""
                    prompts.append(build_self_audit_prompt(tok, u_texts[ti], tso, u_texts[tj], tsn, q_use))
                    meta.append((idx, vname, rk, cand))

        # 2. Run ALL G3 1-token self-audit forward passes in ONE batched sweep (~15-25s total!)
        audit_scores = score_self_audit_batch(model, tok, prompts, yes_ids, no_ids, batch_size=12)
        g3_grid: Dict[Tuple[int, str], List[float]] = {}
        for (idx, vname, rk, _), sc in zip(meta, audit_scores):
            g3_grid.setdefault((idx, vname), [0.0, 0.0, 0.0])[rk] = float(sc)

        # 3. Aggregate G3-Top1, G3-Top3 (pure & hybrid), AND Localization Rerank accuracy!
        g3_t1: Dict[str, List[float]] = {"stale": [], "valid_ctrl": [], "query_swap": []}
        g3_t3: Dict[str, List[float]] = {"stale": [], "valid_ctrl": [], "query_swap": []}
        # Precision guard stats: when Stage-1 Top-1 is RIGHT vs WRONG!
        st_right_g3, st_wrong_g3 = [], []
        s1_sb, s1_tn, s1_tb = [], [], []
        r3_sb, r3_tn, r3_tb = [], [], []
        r3h_sb, r3h_tn, r3h_tb = [], [], []

        for idx in range(n):
            r = recs[idx]
            po, pn = int(r["pos_old"]), int(r["pos_new"])
            io, inew = int(r["views"]["stale"]["turn_idx_old"]), int(r["views"]["stale"]["turn_idx_new"])

            for vname in ("stale", "valid_ctrl", "query_swap"):
                scs = g3_grid[(idx, vname)]
                g3_t1[vname].append(scs[0])
                g3_t3[vname].append(max(scs))

            # Localization check on STALE
            cs = stage1_out[(idx, "stale")]["s1"]["cands"]
            scs = g3_grid[(idx, "stale")]
            # Stage 1 Top-1
            _, sa0, sb0, ti0, tj0 = cs[0]
            s1_sb.append(float(sa0 == po and sb0 == pn))
            s1_tn.append(float(tj0 == inew))
            s1_tb.append(float(ti0 == io and tj0 == inew))
            if sa0 == po and sb0 == pn:
                st_right_g3.append(scs[0])
            else:
                st_wrong_g3.append(scs[0])

            # G3-Top3 Pure Rerank (argmax Δ_audit!)
            k_pure = int(np.argmax(scs))
            _, sa1, sb1, ti1, tj1 = cs[k_pure]
            r3_sb.append(float(sa1 == po and sb1 == pn))
            r3_tn.append(float(tj1 == inew))
            r3_tb.append(float(ti1 == io and tj1 == inew))

            # G3-Top3 + Stage-1 Prior Hybrid (Δ_audit + 0.5 * s1_margin)
            s1_scs = np.array([c[0] for c in cs], dtype=np.float64)
            s1_rel = s1_scs - s1_scs[0]
            k_hyb = int(np.argmax(np.array(scs) + 0.5 * s1_rel))
            _, sa2, sb2, ti2, tj2 = cs[k_hyb]
            r3h_sb.append(float(sa2 == po and sb2 == pn))
            r3h_tn.append(float(tj2 == inew))
            r3h_tb.append(float(ti2 == io and tj2 == inew))

        print(f"\n================ [{args.model}] STAGE-2 TRAINING-FREE GATE BENCHMARK: {mode.upper()} (N={n}, {time.time()-t0:.1f}s) ================")
        m_rep: Dict[str, Any] = {}
        m_rep["G1_SinglePrefill"] = summarize_gate("G1_SinglePrefill", g1_vals["stale"], g1_vals["valid_ctrl"], g1_vals["query_swap"], taus=(0.0, 0.05))
        m_rep["G3_Top1_SelfAudit"] = summarize_gate("G3_Top1_SelfAudit", g3_t1["stale"], g3_t1["valid_ctrl"], g3_t1["query_swap"], taus=(-1.0, 0.0, 1.0))
        m_rep["G3_Top3_SelfAudit"] = summarize_gate("G3_Top3_SelfAudit", g3_t3["stale"], g3_t3["valid_ctrl"], g3_t3["query_swap"], taus=(-1.0, 0.0, 1.0))

        # Precision Guard + Rerank Report!
        r_fire = float(np.mean([x > 0.0 for x in st_right_g3]) * 100.0) if st_right_g3 else 0.0
        w_fire = float(np.mean([x > 0.0 for x in st_wrong_g3]) * 100.0) if st_wrong_g3 else 0.0
        print(f"    [Self-Correcting Precision Guard (tau=0.0)] Stage1-Right Fire={r_fire:5.1f}% (N={len(st_right_g3)}) vs Stage1-Wrong Fire={w_fire:5.1f}% (N={len(st_wrong_g3)})")
        print(
            f"    [Localization Boost (0 trained params!)] Stage1-Top1: sB={np.mean(s1_sb)*100:4.1f}% tN={np.mean(s1_tn)*100:4.1f}% tB={np.mean(s1_tb)*100:4.1f}% "
            f"-> G3-Top3 Pure: sB={np.mean(r3_sb)*100:4.1f}% tN={np.mean(r3_tn)*100:4.1f}% tB={np.mean(r3_tb)*100:4.1f}% "
            f"| G3-Top3 Hybrid: sB={np.mean(r3h_sb)*100:4.1f}% tN={np.mean(r3h_tn)*100:4.1f}% tB={np.mean(r3h_tb)*100:4.1f}%"
        )
        m_rep["precision_guard"] = dict(right_fire=round(r_fire, 1), wrong_fire=round(w_fire, 1), n_right=len(st_right_g3), n_wrong=len(st_wrong_g3))
        m_rep["loc_rerank"] = dict(
            s1=dict(sB=round(float(np.mean(s1_sb)*100), 1), tN=round(float(np.mean(s1_tn)*100), 1), tB=round(float(np.mean(s1_tb)*100), 1)),
            g3_top3_pure=dict(sB=round(float(np.mean(r3_sb)*100), 1), tN=round(float(np.mean(r3_tn)*100), 1), tB=round(float(np.mean(r3_tb)*100), 1)),
            g3_top3_hyb=dict(sB=round(float(np.mean(r3h_sb)*100), 1), tN=round(float(np.mean(r3h_tn)*100), 1), tB=round(float(np.mean(r3h_tb)*100), 1)),
        )

        # 4. Optional G2 KV-Crop Counterfactual Audit on first `run_g2_n` items!
        if args.run_g2_n > 0:
            ng = min(args.run_g2_n, n)
            g2_dH: Dict[str, List[float]] = {"stale": [], "valid_ctrl": [], "query_swap": []}
            g2_js: Dict[str, List[float]] = {"stale": [], "valid_ctrl": [], "query_swap": []}
            g2_comb: Dict[str, List[float]] = {"stale": [], "valid_ctrl": [], "query_swap": []}
            for idx in range(ng):
                item = cohort[idx]
                for vname in ("stale", "valid_ctrl", "query_swap"):
                    info = stage1_out[(idx, vname)]
                    _, sa0, sb0, _, tj0 = info["s1"]["cands"][0]
                    cf = compute_g2_counterfactual(model, tok, ext, info["win"], item, info["q"], sa0, sb0, tj0)
                    g2_dH[vname].append(cf["dH_foc"])
                    g2_js[vname].append(cf["js_foc"])
                    g2_comb[vname].append(cf["dH_foc"] + 2.0 * cf["js_foc"])
            print(f"    --- G2 KV-Crop Counterfactual Audit (N={ng}, 0 prompt change, 2x35-tok KV-crop) ---")
            m_rep["G2_dH_focus"] = summarize_gate("G2_dH_focus", g2_dH["stale"], g2_dH["valid_ctrl"], g2_dH["query_swap"], taus=(0.0,))
            m_rep["G2_JS_focus"] = summarize_gate("G2_JS_focus", g2_js["stale"], g2_js["valid_ctrl"], g2_js["query_swap"], taus=(0.1,))
            m_rep["G2_Comb"] = summarize_gate("G2_dH+2*JS", g2_comb["stale"], g2_comb["valid_ctrl"], g2_comb["query_swap"], taus=(0.0,))

        report["modes"][mode] = m_rep

    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / f"stage2_tfgate_{args.model}.json", report)
    print(f"\nSaved Stage-2 Training-Free Gate benchmark -> {args.out / f'stage2_tfgate_{args.model}.json'}", flush=True)


if __name__ == "__main__":
    main()
