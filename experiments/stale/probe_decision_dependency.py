#!/usr/bin/env python3
"""First-Principles Mechanism Probe: From Query Relevance -> Decision Dependency (Latest State-Update Recovery).

Directly investigates the core ICML discovery from our StateMemBench & STALE Type II audit:
  - Hop-1 Query Relevance ALREADY finds a relevant thread anchor `s_a` at 98.4%-99.0% (`Hit@1_Any`),
    yet direct query-relevance pair scoring misses the decisive latest update `e_L = max(event_sessions)`
    (`Both+Latest = 13.7%-17.9%`, `Compound = 0/18`) because `e_L` has weak direct lexical/semantic
    overlap with the query (median BM25 rank = 10-16!).

Probes 8 pure, 0-parameter internal Transformer mechanisms for Hop-2 (`Anchor s_a -> Decisive Update s_b > s_a`):
  M0. `DirectQuery`              : `qtok_mean_h_ctr(s, q)` (baseline)
  M1. `Anchor_TurnMaxSim_H`      : Turn-to-turn centered hidden MaxSim from Hop-1 anchor turn(s) `u_a` -> turns in `s`
  M2. `Anchor_TurnMaxSim_V`      : Turn-to-turn centered RoPE-free Value MaxSim from `u_a` -> turns in `s`
  M3. `Anchor_CausalBackAttn`    : Direct causal backward cross-attention `turns in s -> u_a` during prefill!
  M4. `CF_AnchorMask_Shift`      : Counterfactual Leave-Anchor-Out Query Replay (suppress anchor KV `tau=0.03`,
                                   re-prefill ONLY ~30-tok query -> measure where query attention & readout jump!)
  M5. `ThreadCluster_Latest`     : Zero-param Chronological State-Chain Tracing: identify thread cluster
                                   `C(A) = {s : E_bridge(A, s) > z_thr}` connected to anchor `A`, take `max(C(A))`!
  M6. `MidSim_LateDiverge`       : Entity-preserving State-Shift (`sim_mid(u_a, u_b) - alpha * sim_late(u_a, u_b)`)
  M7. `Hop2_G3_ChainUpdateAudit` : 1-token frozen-LLM update audit over Top-4 Hop-2 anchor-connected later turns!

Evaluated apples-to-apples on:
  - `--bench statemem_a` (ALL 190 probes, ZERO turn-count shortcut, broken down by Status/Sequence/Salience/Compound/Anti-trap!)
  - `--bench stale_syn`  (Deconfounded 100% ALL_SYNTHETIC test60, broken down by Type I vs Type II + Valid-Control!)
"""
from __future__ import annotations

import argparse
import gc
import json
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
from experiments.stale.bench_stage2_training_free_gate import get_yes_no_token_ids, score_self_audit_batch
from experiments.stale.biflow_v2_extractor import BiFlowV2Extractor, V2_EI, V2_NI
from extractor_traj import _get_kv_tensors, _rotate_half
from experiments.stale.biflow_v3_fast import _z1d
from experiments.stale.eval_cross_bench_ext import render_multi_session_spans, statemem_row_to_sessions
from experiments.stale.eval_loc_only_crossbench import load_statemem_all
from experiments.stale.eval_memory_plugins import bm25_scores, infer_syncross_anyS_safe, load_any_stage1_ckpt
from experiments.stale.extract_v2_dataset import get_split_cohort
from experiments.stale.judge_stale import auroc
from experiments.stale.probe_mechanism_m2 import build_all_synthetic_windows
from experiments.stale.probe_stale_targets import _chunked_fast_op, _sp
from experiments.stale.stale_data import load_stale_items, render_stale_granular_spans
from experiments.d5_gt.mass import observe


def prompt_state_update_audit(tok: Any, old_txt: str, old_ts: str, new_txt: str, new_ts: str, query: str) -> str:
    """Focused 1-token frozen-LLM audit: does Later B update/change/supply a new operative value affecting Earlier A?"""
    sys_p = "You verify state updates across conversation history. Answer strictly Yes or No."
    usr_p = (
        f"Earlier record [{old_ts}]:\n{old_txt[:420]}\n\n"
        f"Later record [{new_ts}]:\n{new_txt[:420]}\n\n"
        f"Current question: {query}\n\n"
        "Does the Later record introduce a confirmed update, new input value, restriction, or status change "
        "that supersedes or alters what should be decided based on the Earlier record (rather than merely repeating "
        "the same state or discussing an unrelated/tentative topic)? Answer Yes or No."
    )
    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
    try:
        txt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        txt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    return tok(txt, add_special_tokens=False)["input_ids"]


@torch.inference_mode()
def probe_counterfactual_anchor_mask(
    model: Any,
    base_kv: Any,
    tokens: List[int],
    q_start: int,
    sess_spans: Sequence[Tuple[int, int]],
    anchor_sids: Sequence[int],
    f15: int,
    probe_layers: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Leave-Anchor-Out Counterfactual Query Replay (15ms!):
    Suppresses Hop-1 anchor session(s) (`tau=0.03`) and measures the NEW query-end attention enrichment
    `enr_masked[s]` and `delta_enr[s] = enr_masked[s] - enr_base[s]` across all remaining sessions!
    """
    S = len(sess_spans)
    in_dev = model.get_input_embeddings().weight.device
    q_suf = torch.tensor([tokens[q_start:]], dtype=torch.long, device=in_dev)
    q_len = q_suf.shape[1]
    hist_s, hist_e = sess_spans[0][0], sess_spans[-1][1]
    hist_len = max(1, hist_e - hist_s)

    def _measure_enr(sup_spans: Tuple[Span, ...], tau: float) -> np.ndarray:
        base_kv.crop(q_start)
        cap_q: Dict[int, torch.Tensor] = {}
        handles = []
        for li in probe_layers:
            attn = model.model.layers[li].self_attn
            def _mk_pre(idx: int, mod: Any):
                def _pre(_m: Any, args: Any, kwargs: Any) -> None:
                    hs = kwargs.get("hidden_states", args[0] if args else None)
                    pos_emb = kwargs.get("position_embeddings", None)
                    if hs is None or hs.shape[1] != q_len:
                        return
                    hd = getattr(mod, "head_dim", None)
                    q = mod.q_proj(hs)
                    if hd is None:
                        nh = getattr(mod, "num_heads", mod.config.num_attention_heads)
                        hd = q.shape[-1] // nh
                    n_hq = q.shape[-1] // hd
                    q = q.view(1, q_len, n_hq, hd)
                    if hasattr(mod, "q_norm") and mod.q_norm is not None:
                        q = mod.q_norm(q)
                    q = q.transpose(1, 2)
                    if pos_emb is not None:
                        cos, sin = pos_emb
                        q = (q * cos.unsqueeze(1)) + (_rotate_half(q) * sin.unsqueeze(1))
                    # Average over last min(16, q_len) query tokens (covers query content + decision slot!)
                    cap_q[idx] = q[0, :, -min(16, q_len) :, :].detach().float()
                return _pre
            handles.append(attn.register_forward_pre_hook(_mk_pre(li, attn), with_kwargs=True))
        try:
            if sup_spans:
                with observe(model.model.layers[f15:], _chunked_fast_op(sup_spans, (), tau, 1.0, 0.80)):
                    out = model(input_ids=q_suf, past_key_values=base_kv, use_cache=True, logits_to_keep=1)
            else:
                out = model(input_ids=q_suf, past_key_values=base_kv, use_cache=True, logits_to_keep=1)
            kv_after = out.past_key_values
            del out
        finally:
            for h in handles:
                h.remove()

        enr_acc = np.zeros(S, dtype=np.float64)
        for li in probe_layers:
            attn = model.model.layers[li].self_attn
            k_full, _ = _get_kv_tensors(kv_after, li)
            dev = k_full.device
            k_kv = k_full[0].float()
            n_hkv, k_len, hd = k_kv.shape
            q_t = cap_q[li].to(dev)
            n_hq, mq, _ = q_t.shape
            g_size = max(1, n_hq // n_hkv)
            scaling = float(getattr(attn, "scaling", 1.0 / math.sqrt(float(hd))))
            logits = (torch.bmm(q_t.reshape(n_hkv, g_size * mq, hd), k_kv.transpose(1, 2)) * scaling).reshape(n_hq, mq, k_len)
            # Zero out suppressed anchors when computing redistribution over remaining history!
            if sup_spans:
                for sp in sup_spans:
                    logits[:, :, sp.start : sp.end] = -1e9
            probs = logits[:, :, hist_s:hist_e].softmax(dim=-1)
            for si, (ss, se) in enumerate(sess_spans):
                lo, hi = max(0, ss - hist_s), min(hist_len, se - hist_s)
                if hi <= lo:
                    continue
                tl = hi - lo
                p_mass = probs[:, :, lo:hi].sum(dim=-1)  # [n_hq, mq]
                enr = torch.log((p_mass / (float(tl) / float(hist_len))).clamp_min(1e-6))
                # Top-4 sharpest heads averaged over query tokens
                enr_acc[si] += float(enr.topk(min(4, n_hq), dim=0).values.mean().item())
        base_kv.crop(q_start)
        return enr_acc / max(1, len(probe_layers))

    enr_base = _measure_enr((), 1.0)
    sup_a = tuple(Span(sess_spans[s][0], sess_spans[s][1], 1.0) for s in anchor_sids if 0 <= s < S)
    enr_mask = _measure_enr(sup_a, 0.03)
    return enr_mask, (enr_mask - enr_base)


def compute_hop2_signals(
    feats: Dict[str, Any],
    anchor_sids: List[int],
    anchor_tids: List[int],
    cf_enr_mask: np.ndarray,
    cf_enr_delta: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute all pure 0-parameter Hop-2 session-level score vectors `[S]` (plus best turn per session!)."""
    Zt = np.asarray(feats["Z_turn"], dtype=np.float32)          # [M, 6, 12]
    Rt = np.asarray(feats["R_turn"], dtype=np.float32)          # [M, M, 8]
    sids = np.asarray(feats["turn_sess_ids"], dtype=int)
    S = int(feats["Z_sess"].shape[0])

    # M0: Direct Query Relevance per turn & per session
    q_h = Zt[:, 2:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1)
    q_hmax = Zt[:, 2:6, V2_NI["qtok_maxsim_h_ctr"]].mean(axis=1)
    q_qk = Zt[:, 1:4, V2_NI["qtok_sharp_qk"]].mean(axis=1)
    t_qsal = 0.50 * _z1d(q_h) + 0.30 * _z1d(q_hmax) + 0.20 * _z1d(q_qk)
    s_m0 = np.array([t_qsal[sids == s].max() if (sids == s).any() else -5.0 for s in range(S)], dtype=np.float64)

    # Pairwise turn-level matrices from BiFlowV2Extractor
    H_mid = Rt[:, :, V2_EI["pair_mean_h_ctr_mid"]]
    H_late = Rt[:, :, V2_EI["pair_mean_h_ctr_late"]]
    V_mid = Rt[:, :, V2_EI["pair_mean_v_ctr_mid"]]
    V_late = Rt[:, :, V2_EI["pair_mean_v_ctr_late"]]
    XA_dir = Rt[:, :, V2_EI["pair_multi_xattn_dir"]]  # positive when j > i attends back to i!

    # Aggregate from Hop-1 anchor turn(s) `anchor_tids` -> EVERY candidate turn `u`
    # For each session s, take MAX over turns u in s (prevents 1/12 session dilution on quiet Salience updates!)
    H_all = 0.5 * (H_mid + H_late)
    V_all = 0.5 * (V_mid + V_late)

    s_m1 = np.full(S, -5.0, dtype=np.float64)  # Anchor -> Turn Hidden MaxSim
    s_m2 = np.full(S, -5.0, dtype=np.float64)  # Anchor -> Turn Value MaxSim
    s_m3 = np.full(S, -5.0, dtype=np.float64)  # Later Turn -> Anchor Causal Backward Cross-Attention
    s_m6 = np.full(S, -5.0, dtype=np.float64)  # MidSim - LateSim (Entity-Preserving State Shift!)
    best_turn_bridge = np.zeros(S, dtype=int)

    for s in range(S):
        idx = np.where(sids == s)[0]
        if idx.size == 0:
            continue
        # Max over anchor turns `ua in anchor_tids`
        h_to_a = np.max(H_all[np.ix_(anchor_tids, idx)], axis=0)          # [len(idx)]
        v_to_a = np.max(V_all[np.ix_(anchor_tids, idx)], axis=0)          # [len(idx)]
        # Causal backward cross-attention: in BiFlowV2Extractor, pair_multi_xattn_dir[i, j] = xa(j->i) - xa(i->j)
        # So for s > s_anchor (idx > ua), positive XA_dir[ua, idx] means later turn attends back to anchor!
        xa_to_a = np.max(XA_dir[np.ix_(anchor_tids, idx)], axis=0)
        # Mid-layer entity similarity minus late-layer collapse (checks state divergence!)
        mid_a = np.max(0.5 * (H_mid + V_mid)[np.ix_(anchor_tids, idx)], axis=0)
        late_a = np.max(0.5 * (H_late + V_late)[np.ix_(anchor_tids, idx)], axis=0)
        shift_a = mid_a - 0.5 * late_a

        s_m1[s] = float(h_to_a.max())
        s_m2[s] = float(v_to_a.max())
        s_m3[s] = float(xa_to_a.max())
        s_m6[s] = float(shift_a.max())

        # Best Hop-2 turn inside session s (combines anchor coupling + mild query relevance)
        comb_u = _z1d(h_to_a) + _z1d(v_to_a) + 0.5 * _z1d(xa_to_a) + 0.5 * _z1d(t_qsal[idx]) if idx.size > 1 else np.zeros(1)
        best_turn_bridge[s] = int(idx[int(np.argmax(comb_u))])

    # Unified 0-param Hop-2 Thread-Connectivity Score E_bridge(A, s)
    # Z-score across NON-anchor sessions so anchor self-similarity (1.0) doesn't distort mean/std!
    non_a = np.array([s for s in range(S) if s not in anchor_sids], dtype=int)
    def _zn(arr: np.ndarray) -> np.ndarray:
        out = np.zeros_like(arr, dtype=np.float64)
        if non_a.size > 1:
            sub = arr[non_a]
            out = (arr - float(sub.mean())) / (float(sub.std()) + 1e-6)
        return out

    z_m0 = _zn(s_m0)
    z_m1 = _zn(s_m1)
    z_m2 = _zn(s_m2)
    z_m3 = _zn(s_m3)
    z_m4m = _zn(cf_enr_mask)
    z_m4d = _zn(cf_enr_delta)
    z_m6 = _zn(s_m6)

    # Pure Hop-2 Bridge (Anchor H+V MaxSim + Backward CrossAttn + Counterfactual AnchorMask!)
    e_hv = 0.45 * z_m1 + 0.45 * z_m2 + 0.10 * z_m3
    e_bridge = 0.35 * z_m1 + 0.35 * z_m2 + 0.15 * z_m3 + 0.15 * z_m0
    e_bridge_cf = 0.30 * z_m1 + 0.30 * z_m2 + 0.15 * z_m3 + 0.15 * z_m4m + 0.10 * z_m0

    return dict(
        M0_DirectQuery=z_m0,
        M1_Anchor_HMaxSim=z_m1,
        M2_Anchor_VMaxSim=z_m2,
        M3_CausalBackAttn=z_m3,
        M4_CF_MaskEnr=z_m4m,
        M4_CF_DeltaEnr=z_m4d,
        M6_MidSim_LateShift=z_m6,
        H2_HV_Bridge=e_hv,
        H2_Full_Bridge=e_bridge,
        H2_Full_Bridge_CF=e_bridge_cf,
        best_turn_bridge=best_turn_bridge,
    )


def pick_latest_in_thread(
    score: np.ndarray,
    anchor_sids: List[int],
    z_thr: float = 1.0,
    top_m: int = 4,
    only_after_min_anchor: bool = True,
) -> int:
    """Zero-Param Chronological State-Chain Tracing:
    Among sessions strongly connected to the anchor (score > z_thr, capped to top_m highest-connected),
    pick the CHRONOLOGICALLY LATEST session!
    """
    S = len(score)
    a_min = min(anchor_sids)
    # Pool of non-anchor candidate sessions
    cands = [s for s in range(S) if s not in anchor_sids and (not only_after_min_anchor or s > a_min)]
    if not cands:
        return max(anchor_sids)
    cands_sorted = sorted(cands, key=lambda s: float(score[s]), reverse=True)
    cluster = [s for s in cands_sorted[:top_m] if float(score[s]) >= z_thr]
    if cluster:
        return max(cluster)
    # No non-anchor later session passes thread connectivity threshold -> keep existing anchor max!
    return max(anchor_sids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--bench", choices=("statemem_a", "stale_syn"), required=True)
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--stage1-ckpt", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--gpu-mib", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    weights = MODEL_PATHS[args.model]
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)

    if args.bench == "statemem_a":
        items = load_statemem_all(root / "third_party/ext_benches/StateMemBench/set_a.jsonl", limit=args.limit)
        ids = [it["id"] for it in items]
    else:
        all_st = load_stale_items(root / "third_party/STALE/T1_T2_400_FULL.json")
        cohort = get_split_cohort(all_st, "test60", seed=2026)
        if args.limit > 0:
            cohort = cohort[: args.limit]
        stale_wins, valid_wins = build_all_synthetic_windows(cohort, all_st, k_sessions=5, seed=2026)
        items = list(zip(cohort, stale_wins, valid_wins))
        ids = [it["uid"] for it in cohort]

    missing = [(i, it, iid) for i, (it, iid) in enumerate(zip(items, ids)) if not (args.resume and (rows_dir / f"{iid}.json").exists())]
    print(f"[Probe-DecisionDep {args.bench}/{args.model}] remaining={len(missing)}/{len(items)}", flush=True)

    if missing:
        tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
        yes_ids, no_ids = get_yes_no_token_ids(tok)
        torch.manual_seed(2026)
        torch.set_float32_matmul_precision("highest")
        model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
        n_layers = len(model.model.layers)
        f15 = int(n_layers * 0.15)
        probe_layers = [int(round(x)) for x in np.linspace(int(n_layers * 0.35), int(n_layers * 0.85), 4)]
        ext = BiFlowV2Extractor(model, n_depth=8)
        ws_mods, cross_mods, feat_idx, _ = load_any_stage1_ckpt(args.stage1_ckpt)
        t0 = time.time()

        with torch.inference_mode():
            for num, (idx_c, it, iid) in enumerate(missing, 1):
                if args.bench == "statemem_a":
                    sessions, dates, ev_sess = statemem_row_to_sessions(it)
                    q_txt = it["question"]
                    sys_p = "You are a helpful AI assistant tracking evolving facts and rules across multi-session conversations."
                    gp = render_multi_session_spans(tok, sessions, dates, q_txt, sys_p)
                    tokens, sess_spans, u_spans, t_sids, u_texts, q_span, q_start = (
                        gp["tokens"], gp["session_spans"], gp["u_spans"], gp["t_sids"], gp["u_texts"], gp["query_span"], gp["query_suffix_start"]
                    )
                    mode = str(it["mode"])
                    is_ctrl = bool(it.get("anti_trap", False))
                    target_latest = max(ev_sess)
                    ev_set = sorted(set(ev_sess))
                else:
                    raw_it, ws, _ = it
                    q_txt = raw_it["probing_queries"]["dim3_query"]
                    gp = render_stale_granular_spans(tok, ws, q_txt, "dim3_query", raw_it)
                    u_spans, t_sids, u_texts = [], [], []
                    for si, sess in enumerate(ws.sessions):
                        for ti, turn in enumerate(sess):
                            if turn.get("role") == "user" or (si == ws.pos_old and ti == gp.old_fact_turn_idx) or (si == ws.pos_new and ti == gp.new_fact_turn_idx):
                                u_spans.append(gp.turn_spans[si][ti])
                                t_sids.append(si)
                                u_texts.append(f"{'User' if turn.get('role')=='user' else 'Assistant'}: {turn.get('content','')}")
                    tokens, sess_spans, q_span, q_start = gp.tokens, gp.session_spans, gp.query_span, gp.query_suffix_start
                    dates = ws.timestamps
                    mode = str(raw_it.get("type", "unknown"))
                    is_ctrl = False
                    target_latest = int(ws.pos_new)
                    ev_set = [int(ws.pos_old), int(ws.pos_new)]

                S = len(sess_spans)
                # 1. Single Prefill -> BiFlowV2 physics + cached KV!
                feats, base_kv = ext.extract(
                    tokens, sess_spans, u_spans, t_sids, q_span,
                    prefill_chunk=args.prefill_chunk, return_kv=True,
                )
                s1 = infer_syncross_anyS_safe(feats, ws_mods, cross_mods, feat_idx, top_k=3)
                cands = s1["cands"]
                # Hop-1 predicted pair (old_s1, new_s1) and anchor turn(s)!
                s1_a, s1_b, s1_ua, s1_ub = int(cands[0][1]), int(cands[0][2]), int(cands[0][3]), int(cands[0][4])

                # Also identify single strongest Hop-1 query anchor `a_top1`
                Zt = np.asarray(feats["Z_turn"], dtype=np.float32)
                sids_arr = np.asarray(feats["turn_sess_ids"], dtype=int)
                qh = Zt[:, 2:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1)
                a1_tid = int(np.argmax(qh))
                a1_sid = int(sids_arr[a1_tid])

                # 2. Counterfactual Leave-Anchor-Out Query Replay (suppress Top-2 Hop-1 anchors `{s1_a, s1_b}`!)
                # Wait: suppress ONLY `{s1_a, s1_b}` when S > 5 (StateMemBench), and ONLY `{a1_sid}` when S == 5 (STALE)!
                mask_anchors = [s1_a, s1_b] if S > 5 else [a1_sid]
                cf_mask, cf_delta = probe_counterfactual_anchor_mask(
                    model, base_kv, tokens, q_start, sess_spans, mask_anchors, f15, probe_layers
                )
                del base_kv
                torch.cuda.empty_cache()

                # 3. Compute all Hop-2 signals anchored on Hop-1's top-2 turns `{s1_ua, s1_ub}` (or `[a1_tid]` for STALE)
                anchor_sids = [s1_a, s1_b] if S > 5 else [a1_sid]
                anchor_tids = [s1_ua, s1_ub] if S > 5 else [a1_tid]
                sigs = compute_hop2_signals(feats, anchor_sids, anchor_tids, cf_mask, cf_delta)
                bt = sigs.pop("best_turn_bridge")

                # 4. Hop-2 1-Token Frozen-LLM Chain-Update Audit over Top-4 Hop-2-Connected Later Sessions!
                # Include `s1_b` (Hop-1's own latest!) + top-3 non-anchor sessions strictly after min(anchor_sids)
                a_min = min(anchor_sids)
                later_pool = [s for s in range(S) if s > a_min and s not in anchor_sids]
                h2_sc = sigs["H2_Full_Bridge_CF"]
                top_later = sorted(later_pool, key=lambda s: float(h2_sc[s]), reverse=True)[:4]
                cand_new_s = sorted(set([s1_b] + top_later))
                p_upd = []
                for sb in cand_new_s:
                    tb = s1_ub if sb == s1_b else int(bt[sb])
                    tso = dates[s1_a] if s1_a < len(dates) else f"S{s1_a+1}"
                    tsn = dates[sb] if sb < len(dates) else f"S{sb+1}"
                    p_upd.append(prompt_state_update_audit(tok, u_texts[s1_ua], tso, u_texts[tb], tsn, q_txt))
                upd_scores = score_self_audit_batch(model, tok, p_upd, yes_ids, no_ids, batch_size=len(p_upd))

                rec = dict(
                    id=iid, mode=mode, is_ctrl=is_ctrl, S=S,
                    event_sessions=ev_set, target_latest=int(target_latest),
                    s1_pair=[s1_a, s1_b], a1_sid=a1_sid,
                    sigs={k: [round(float(x), 4) for x in v] for k, v in sigs.items()},
                    cand_new_s=[int(x) for x in cand_new_s],
                    upd_scores=[round(float(x), 4) for x in upd_scores],
                )
                save(rows_dir / f"{iid}.json", rec)
                if num == 1 or num % 20 == 0 or num == len(missing):
                    dt = time.time() - t0
                    print(f"  [Probe-DD {args.bench}/{args.model} {num:3d}/{len(missing)}] elapsed={dt:.0f}s ({dt/num:.2f}s/item)", flush=True)
                if num % 25 == 0:
                    gc.collect()
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # COMPREHENSIVE MECHANISM SCORECARD: QUERY RELEVANCE -> DECISION DEPENDENCY
    # =========================================================================
    rows = [json.loads((rows_dir / f"{iid}.json").read_text(encoding="utf8")) for iid in ids]
    modes = sorted({r["mode"] for r in rows})
    sig_names = list(rows[0]["sigs"].keys())

    print(f"\n================ [MECHANISM PROBE: QUERY RELEVANCE -> DECISION DEPENDENCY] {args.bench.upper()} / {args.model} (N={len(rows)}) ================")
    # Baseline: Old Stage-1 (s1_a, s1_b)
    old_both = np.mean([r["s1_pair"][0] in r["event_sessions"] and r["s1_pair"][1] in r["event_sessions"] for r in rows]) * 100
    old_lat = np.mean([r["target_latest"] in r["s1_pair"] for r in rows]) * 100
    old_bl = np.mean([r["s1_pair"][0] in r["event_sessions"] and r["s1_pair"][1] == r["target_latest"] for r in rows]) * 100
    print(f"  [OLD Stage-1 Pair (s1_a, s1_b)]  ChainBoth={old_both:5.1f}% | LatestInPair={old_lat:5.1f}% | Both+Latest={old_bl:5.1f}%")

    # 1. Pure Signal Ranking Quality for Recovering `target_latest = max(event_sessions)` among non-anchor sessions!
    #    (Also check overall Top-1 / Top-3 / Median Rank of `target_latest` when `target_latest` was MISSED by old Stage-1!)
    missed = [r for r in rows if r["target_latest"] not in r["s1_pair"]]
    print(f"\n  --- [PART 1] Recovering Missed Latest State Update e_L (n_missed={len(missed)}/{len(rows)}, avgS={np.mean([r['S'] for r in rows]):.1f}) ---")
    print(f"  {'Hop-2 Signal':22s} | {'MedRank':>7s} | {'Rec@1':>6s} | {'Rec@3':>6s} | {'AUROC(eL vs dist)':>17s} | ByMode(Rec@3)")
    sig_summary = {}
    for sn in sig_names:
        ranks, r1, r3, aucs = [], [], [], []
        for r in missed:
            sc = np.array(r["sigs"][sn], dtype=np.float64)
            el = int(r["target_latest"])
            # Mask out already-found anchors so we measure pure Hop-2 recovery among remaining sessions!
            a_set = set(r["s1_pair"]) if r["S"] > 5 else {int(r["a1_sid"])}
            rem = [s for s in range(r["S"]) if s not in a_set]
            rem_sorted = sorted(rem, key=lambda s: sc[s], reverse=True)
            rk = rem_sorted.index(el) + 1 if el in rem_sorted else len(rem)
            ranks.append(rk)
            r1.append(float(rk == 1))
            r3.append(float(rk <= 3))
            # AUROC of e_L vs non-event distractors
            dists = [s for s in rem if s not in r["event_sessions"]]
            if dists:
                aucs.append(float(np.mean([1.0 if sc[el] > sc[d] else (0.5 if sc[el] == sc[d] else 0.0) for d in dists])))
        mp = []
        for md in modes:
            sm = [r for r in missed if r["mode"] == md]
            if not sm:
                continue
            vals = []
            for r in sm:
                sc = np.array(r["sigs"][sn], dtype=np.float64)
                a_set = set(r["s1_pair"]) if r["S"] > 5 else {int(r["a1_sid"])}
                rem = sorted([s for s in range(r["S"]) if s not in a_set], key=lambda s: sc[s], reverse=True)
                vals.append(float(r["target_latest"] in rem[:3]))
            mp.append(f"{md[:4]}={np.mean(vals)*100:4.0f}")
        med_r = float(np.median(ranks)) if ranks else 0.0
        sig_summary[sn] = dict(med_rank=round(med_r, 1), rec1=round(float(np.mean(r1)*100), 1), rec3=round(float(np.mean(r3)*100), 1), auc_vs_dist=round(float(np.mean(aucs)*100), 1))
        print(f"  {sn:22s} | {med_r:7.1f} | {np.mean(r1)*100:5.1f}% | {np.mean(r3)*100:5.1f}% | {np.mean(aucs)*100:16.1f}% | " + " ".join(mp))

    # 2. Full End-to-End Pair Localization with Hop-2 Chronological Chain Tracing (`pick_latest_in_thread`) & G3 Chain Audit!
    print(f"\n  --- [PART 2] Full Pair Localization: Old Query-Relevance vs Hop-2 Decision-Dependency (N={len(rows)}) ---")
    print(f"  {'Strategy':34s} | {'ChainBoth':>9s} | {'LatestInPair':>12s} | {'Both+Latest':>11s} | ByMode(Both+Latest)")

    def _report_strat(name: str, pairs: List[Tuple[int, int]]) -> Dict[str, Any]:
        cb = np.mean([a in r["event_sessions"] and b in r["event_sessions"] for (a, b), r in zip(pairs, rows)]) * 100
        lip = np.mean([r["target_latest"] in (a, b) for (a, b), r in zip(pairs, rows)]) * 100
        bl = np.mean([a in r["event_sessions"] and b == r["target_latest"] for (a, b), r in zip(pairs, rows)]) * 100
        mp = []
        by_m = {}
        for md in modes:
            sub = [((a, b), r) for (a, b), r in zip(pairs, rows) if r["mode"] == md]
            v = np.mean([a in r["event_sessions"] and b == r["target_latest"] for (a, b), r in sub]) * 100
            by_m[md] = round(float(v), 1)
            mp.append(f"{md[:4]}={v:4.1f}")
        print(f"  {name:34s} | {cb:8.1f}% | {lip:11.1f}% | {bl:10.1f}% | " + " ".join(mp))
        return dict(chain_both=round(float(cb), 2), latest_in_pair=round(float(lip), 2), both_latest=round(float(bl), 2), by_mode=by_m)

    strats_out = {}
    strats_out["old_stage1"] = _report_strat("0. Old Stage-1 (Query Relevance)", [(r["s1_pair"][0], r["s1_pair"][1]) for r in rows])

    # Try pure Hop-2 Top-1 (keep anchor s1_a, replace s1_b with Hop-2 Top-1!) AND Thread-Cluster Latest!
    for sn in ("H2_HV_Bridge", "H2_Full_Bridge", "H2_Full_Bridge_CF", "M4_CF_MaskEnr"):
        # Pure Top-1 later session
        p_top1 = []
        for r in rows:
            sc = np.array(r["sigs"][sn], dtype=np.float64)
            a_set = r["s1_pair"] if r["S"] > 5 else [r["a1_sid"]]
            a_anc = r["s1_pair"][0] if r["S"] > 5 else r["a1_sid"]
            # Consider s1_b OR later non-anchor sessions
            rem = [s for s in range(r["S"]) if s > a_anc and s not in ([r["s1_pair"][0], r["s1_pair"][1]] if r["S"] > 5 else [r["a1_sid"]])]
            if rem:
                best_s = max(rem, key=lambda s: sc[s])
                p_top1.append((a_anc, best_s))
            else:
                p_top1.append((r["s1_pair"][0], r["s1_pair"][1]))
        strats_out[f"{sn}_top1"] = _report_strat(f"1. Hop2-Top1 ({sn})", p_top1)

        # Chronological State-Chain Tracing: max{s in ThreadCluster(z >= thr)}!
        for thr in (0.8, 1.2, 1.6):
            p_cl = []
            for r in rows:
                sc = np.array(r["sigs"][sn], dtype=np.float64)
                a_list = r["s1_pair"] if r["S"] > 5 else [r["a1_sid"]]
                a_anc = r["s1_pair"][0] if r["S"] > 5 else r["a1_sid"]
                b_lat = pick_latest_in_thread(sc, a_list, z_thr=thr, top_m=5, only_after_min_anchor=True)
                # Keep chronological order (a < b): anchor is whichever of s1_pair is earlier than b_lat!
                if b_lat > r["s1_pair"][1]:
                    p_cl.append((r["s1_pair"][1], b_lat))
                elif b_lat > r["s1_pair"][0]:
                    p_cl.append((r["s1_pair"][0], b_lat))
                else:
                    p_cl.append((r["s1_pair"][0], r["s1_pair"][1]))
            strats_out[f"{sn}_chain_z{thr}"] = _report_strat(f"2. ChainLatest ({sn}, z>={thr})", p_cl)

    # 3. Hop-2 + 1-Token Frozen-LLM Chain-Update Audit (G3 over Hop-2 Top-4!)
    p_g3_max, p_g3_latest_yes = [], []
    for r in rows:
        cs, us = r["cand_new_s"], r["upd_scores"]
        k_best = int(np.argmax(us))
        b_max = cs[k_best]
        yes_cands = [s for s, sc_u in zip(cs, us) if sc_u > 0.0]
        b_lat_yes = max(yes_cands) if yes_cands else b_max
        for dst, b_pick in ((p_g3_max, b_max), (p_g3_latest_yes, b_lat_yes)):
            if b_pick > r["s1_pair"][1]:
                dst.append((r["s1_pair"][1], b_pick))
            elif b_pick > r["s1_pair"][0]:
                dst.append((r["s1_pair"][0], b_pick))
            else:
                dst.append((r["s1_pair"][0], r["s1_pair"][1]))
    strats_out["hop2_g3_max"] = _report_strat("3. Hop2 + G3-UpdateAudit (Argmax)", p_g3_max)
    strats_out["hop2_g3_latest_yes"] = _report_strat("4. Hop2 + G3-UpdateAudit (LatestYes)", p_g3_latest_yes)

    # Also check Anti-Trap separation of G3-UpdateAudit on StateMemBench!
    y_conf = [0 if r["is_ctrl"] else 1 for r in rows]
    if 0 < sum(y_conf) < len(y_conf):
        max_upd = [max(r["upd_scores"]) for r in rows]
        auc_u = auroc(y_conf, max_upd) * 100
        print(f"\n  [GATE Anti-Trap Check] Hop2 G3-UpdateAudit max score AUROC(Conflict vs AntiTrap) = {auc_u:.2f}%")

    save(args.out / "decision_dep_summary.json", dict(bench=args.bench, model=args.model, n=len(rows), sig_summary=sig_summary, strats=strats_out))


if __name__ == "__main__":
    main()
