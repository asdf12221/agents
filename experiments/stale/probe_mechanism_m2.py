#!/usr/bin/env python3
"""Mechanism Discovery M2: 100% ZERO-STYLE All-STALE-Synthetic Control + Centered Token-to-Token Physics.

Two critical upgrades over M1:
  1. ZERO-STYLE ALL-STALE-SYNTHETIC BENCHMARK (`--mode all_synthetic` vs `official`):
     Replaces ALL LongMemEval distractors with UNRELATED STALE synthetic sessions from other items
     (and Valid-Control replaces Session_new with another unrelated STALE synthetic session!),
     with exact uniform 10% `(pos_old, pos_new)` and length matching!
     -> ZERO Position Shortcut + ZERO Length Shortcut + ZERO Corpus/Style Shortcut!
  2. SHARPER FIRST-PRINCIPLES TOKEN-TO-TOKEN & CENTERED PHYSICS (ZERO trained parameters!):
     - Removes Transformer anisotropy & corpus-style mean vector via per-context centering
       `h_tilde = h_t - mean(h_hist)` and `v_tilde = v_t - mean(v_hist)`.
     - Replaces stop-word-diluted mean pooling with **Sharp-Query-Token Late Interaction (MaxSim)**:
       * `qtok_sharp_qk`        : Sharpest query tokens' pre-softmax Q.K peak per turn/session
       * `qtok_sharp_attn`      : Sharpest query tokens' post-softmax attention enrichment
       * `qtok_maxsim_h_ctr`    : Centered Token-to-Token Hidden MaxSim (ColBERT-style, RoPE-free!)
       * `qtok_maxsim_v_ctr`    : Centered Token-to-Token Value MaxSim (RoPE-free!)
       * `qtok_mean_h_ctr`      : Centered mean-pooled hidden cosine (ablation vs MaxSim)
       * `final_top4_mass`      : Final decision-token top-4 head mass (realized readout)
       * `cos_w_mlp`            : Mid-layer MLP opposition (-19.9 pp cross-family!)
       * `cos_w_final`          : Final-layer residual survival flip
       * `cos_u_top5_hq`        : Late-layer answer-slot value alignment with final residual h_q
     - Centered Token-to-Token Horizontal Pairwise Coupling (zero style!):
       * `pair_maxsim_h_ctr`    : Centered Token-to-Token Hidden MaxSim between turn i and turn j
       * `pair_maxsim_v_ctr`    : Centered Token-to-Token Value MaxSim between turn i and turn j
       * `pair_mean_h_ctr`      : Centered mean hidden cosine (ablation vs MaxSim)
       * `pair_mean_v_ctr`      : Centered mean value cosine (ablation vs MaxSim)
       * `pair_multi_xattn`     : Multi-token direct causal cross-attention from turn j -> turn i!
"""
from __future__ import annotations

import argparse
import gc
import math
import random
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
sys.path.insert(0, str(ROOT / "experiments" / "agentflow_traj"))

from extractor_traj import _get_decoder_layers, _get_kv_tensors, _rotate_half, select_depth_checkpoints
from experiments.c8_d5.run_d3d5_aligned import load_model_with_caps
from experiments.c8_d5.run_thermoloop_v6_pure import MODEL_PATHS
from experiments.d5_replay.protocol import save
from experiments.stale.judge_stale import auroc
from experiments.stale.stale_data import (
    StaleWindow,
    _session_char_len,
    build_deconfounded_windows,
    load_stale_items,
    render_stale_granular_spans,
    split_stale_items,
)

M2_NODE_NAMES: Tuple[str, ...] = (
    "qtok_sharp_qk",
    "qtok_sharp_attn",
    "qtok_maxsim_h_ctr",
    "qtok_maxsim_v_ctr",
    "qtok_mean_h_ctr",
    "final_top4_mass",
    "write_to_res",
    "cos_w_mlp",
    "cos_w_final",
    "cos_u_top5_hq",
)

M2_PAIR_NAMES: Tuple[str, ...] = (
    "pair_maxsim_h_ctr",
    "pair_maxsim_v_ctr",
    "pair_mean_h_ctr",
    "pair_mean_v_ctr",
    "pair_multi_xattn",
)

N_IDX = {n: i for i, n in enumerate(M2_NODE_NAMES)}
P_IDX = {n: i for i, n in enumerate(M2_PAIR_NAMES)}


def build_all_synthetic_windows(
    cohort: Sequence[Dict[str, Any]],
    all_items: Sequence[Dict[str, Any]],
    k_sessions: int = 5,
    seed: int = 2026,
) -> Tuple[List[StaleWindow], List[StaleWindow]]:
    """Build 100% ZERO-STYLE All-STALE-Synthetic windows (ALL K=5 sessions are genuine STALE synthetic sessions!).

    - Exact uniform 10% `(pos_old, pos_new)` across all 10 ordered pairs (zero position shortcut).
    - Length-matched synthetic distractor sessions drawn from OTHER STALE items (zero length & style shortcuts!).
    - Valid-Control replaces `Session_new` IN-PLACE with a 4th unrelated STALE synthetic session (exact 5 synthetic sessions!).
    """
    # Pool of all synthetic sessions (both old and new) from all_items
    synth_pool: List[Tuple[str, int, List[Dict[str, Any]], int]] = []
    for it in all_items:
        io, inew = int(it["relevant_session_index"][0]), int(it["relevant_session_index"][1])
        s_old = list(it["haystack_session"][io])
        s_new = list(it["haystack_session"][inew])
        synth_pool.append((it["uid"], 0, s_old, _session_char_len(s_old)))
        synth_pool.append((it["uid"], 1, s_new, _session_char_len(s_new)))

    slot_pairs = [(i, j) for i in range(k_sessions) for j in range(i + 1, k_sessions)]
    rng_slot = random.Random(seed + 101)
    # Exact stratified uniform slot pairs
    assigned: List[Tuple[int, int]] = []
    while len(assigned) < len(cohort):
        blk = list(slot_pairs)
        rng_slot.shuffle(blk)
        assigned.extend(blk)
    assigned = assigned[: len(cohort)]

    stale_wins: List[StaleWindow] = []
    valid_wins: List[StaleWindow] = []
    for idx, item in enumerate(cohort):
        po, pn = assigned[idx]
        uid = item["uid"]
        io, inew = int(item["relevant_session_index"][0]), int(item["relevant_session_index"][1])
        s_old = list(item["haystack_session"][io])
        s_new = list(item["haystack_session"][inew])
        all_ts = item.get("timestamps", [])
        len_old, len_new = _session_char_len(s_old), _session_char_len(s_new)

        rng = random.Random(f"allsynth::{seed}::{uid}")
        cands = [p for p in synth_pool if p[0] != uid]
        rng.shuffle(cands)
        used_uids = {uid}

        def _pick_synth(tgt_len: int) -> List[Dict[str, Any]]:
            sub = [p for p in cands if p[0] not in used_uids][:40]
            best = min(sub, key=lambda p: abs(p[3] - tgt_len))
            used_uids.add(best[0])
            return list(best[2])

        # Build plausible chronological timestamps from the item's own haystack timestamps
        n_tot = len(all_ts)
        ts_slots: List[str] = []
        if n_tot >= k_sessions:
            # Place io's ts at po, inew's ts at pn, pick monotonic timestamps for other slots
            pre_ts = all_ts[:io] if io >= po else []
            mid_ts = all_ts[io + 1 : inew] if (inew - io - 1) >= (pn - po - 1) else []
            post_ts = all_ts[inew + 1 :] if (n_tot - 1 - inew) >= (k_sessions - 1 - pn) else []
            if len(pre_ts) >= po and len(mid_ts) >= (pn - po - 1) and len(post_ts) >= (k_sessions - 1 - pn):
                p_ts = [pre_ts[int((i + 1) * len(pre_ts) / (po + 1))] for i in range(po)]
                m_cnt = pn - po - 1
                m_ts = [mid_ts[int((i + 1) * len(mid_ts) / (m_cnt + 1))] for i in range(m_cnt)]
                q_cnt = k_sessions - 1 - pn
                q_ts = [post_ts[int((i + 1) * len(post_ts) / (q_cnt + 1))] for i in range(q_cnt)]
                ts_slots = p_ts + [all_ts[io]] + m_ts + [all_ts[inew]] + q_ts
        if len(ts_slots) != k_sessions:
            ts_slots = [f"2023/0{i+1}/15 (Mon) 10:00" for i in range(k_sessions)]

        sessions: List[List[Dict[str, Any]]] = []
        for s_idx in range(k_sessions):
            if s_idx == po:
                sessions.append(s_old)
            elif s_idx == pn:
                sessions.append(s_new)
            else:
                tgt = rng.choice([len_old, len_new])
                sessions.append(_pick_synth(tgt))

        stale_wins.append(
            StaleWindow(
                uid=uid,
                conflict_type=str(item.get("type", "unknown")),
                orig_indices=[-1] * k_sessions,
                sessions=sessions,
                timestamps=ts_slots,
                pos_old=po,
                pos_new=pn,
                is_valid_control=False,
            )
        )
        v_sessions = list(sessions)
        v_sessions[pn] = _pick_synth(len_new)
        valid_wins.append(
            StaleWindow(
                uid=uid,
                conflict_type=str(item.get("type", "unknown")),
                orig_indices=[-1] * k_sessions,
                sessions=v_sessions,
                timestamps=ts_slots,
                pos_old=po,
                pos_new=None,
                is_valid_control=True,
            )
        )
    return stale_wins, valid_wins


class MechanismM2Probe:
    """Single-prefill chunked physical probe for Centered Token-to-Token MaxSim + Sharp-Q Retrieval."""

    def __init__(self, model: torch.nn.Module, n_depth: int = 8) -> None:
        self.model = model.eval()
        self.device = model.get_input_embeddings().weight.device
        self.layers = _get_decoder_layers(model)
        self.n_layers = len(self.layers)
        all_ck = select_depth_checkpoints(self.n_layers, n_points=n_depth)
        # Strictly exclude early style-noise depths k=0, 1! Keep k in {2, 3, 4, 5, 6, 7} (6 clean depths).
        self.checkpoints = [all_ck[k] for k in range(2, n_depth)]

    @torch.inference_mode()
    def probe_view(
        self,
        input_ids: List[int],
        sess_spans: Sequence[Tuple[int, int]],
        turn_spans: Sequence[Tuple[int, int]],
        turn_sess_ids: Sequence[int],
        query_span: Tuple[int, int],
        prefill_chunk: int = 1024,
    ) -> Dict[str, Any]:
        seq_len = len(input_ids)
        n_pref = seq_len - 1
        k_cnt = len(self.checkpoints)
        hist_s = sess_spans[0][0]
        hist_e = sess_spans[-1][1]

        # All query content tokens (up to 32 evenly spaced inside query_span)
        qs, qe = max(hist_e, query_span[0]), min(n_pref, max(query_span[0] + 1, query_span[1]))
        if qe - qs <= 32:
            qspan_pos = list(range(qs, qe))
        else:
            qspan_pos = [int(round(x)) for x in np.linspace(qs, qe - 1, 32)]

        # Multi-token Q sampling per turn (up to 4 interior/late tokens per turn for direct cross-attention j -> i)
        turn_q_pos: List[List[int]] = []
        all_turn_q: List[int] = []
        for ts, te in turn_spans:
            if te - ts <= 4:
                pts = list(range(ts, te))
            else:
                pts = [int(round(x)) for x in np.linspace(ts + 1, te - 1, 4)]
            pts = [max(0, min(seq_len - 2, p)) for p in pts]
            turn_q_pos.append(pts)
            all_turn_q.extend(pts)

        # Token positions for hidden-state capture (all tokens inside turn_spans + qspan_pos; subsample very long turns to <= 48 toks)
        turn_h_pos: List[List[int]] = []
        all_h_set_list: List[int] = list(qspan_pos)
        for ts, te in turn_spans:
            if te - ts <= 48:
                pts = list(range(ts, te))
            else:
                pts = [int(round(x)) for x in np.linspace(ts, te - 1, 48)]
            turn_h_pos.append(pts)
            all_h_set_list.extend(pts)
        need_h_pos = sorted(set(all_h_set_list + [n_pref]))
        pos_to_hslot = {p: idx for idx, p in enumerate(need_h_pos)}

        need_q_pos = sorted(set(qspan_pos + all_turn_q + [n_pref]))
        pos_to_qslot = {p: idx for idx, p in enumerate(need_q_pos)}

        d_model = int(self.model.config.hidden_size)
        captured_q: Dict[int, Dict[int, torch.Tensor]] = {li: {} for li in self.checkpoints}
        captured_h: Dict[int, torch.Tensor] = {
            li: torch.zeros((len(need_h_pos), d_model), dtype=torch.float16) for li in self.checkpoints
        }
        captured_mlp: Dict[int, torch.Tensor] = {}

        cur_win = [0, 0]
        handles: List[Any] = []
        for li in self.checkpoints:
            layer = self.layers[li]
            attn = layer.self_attn

            def _mk_attn_pre(idx: int, mod: torch.nn.Module):
                def _pre(_m: Any, args: Any, kwargs: Any) -> None:
                    hs = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
                    pos_emb = kwargs.get("position_embeddings", None)
                    if hs is None:
                        return
                    cs, ce = cur_win
                    hits = [(pos_to_qslot[p], p - cs) for p in need_q_pos if cs <= p < ce]
                    if not hits:
                        return
                    rel_t = torch.tensor([rel for _, rel in hits], dtype=torch.long, device=hs.device)
                    hs_sel = hs[:, rel_t, :]
                    hd = getattr(mod, "head_dim", None)
                    q = mod.q_proj(hs_sel)
                    if hd is None:
                        nh = getattr(mod, "num_heads", mod.config.num_attention_heads)
                        hd = q.shape[-1] // nh
                    n_hq = q.shape[-1] // hd
                    q = q.view(1, len(hits), n_hq, hd)
                    if hasattr(mod, "q_norm") and mod.q_norm is not None:
                        q = mod.q_norm(q)
                    q = q.transpose(1, 2)
                    if pos_emb is not None:
                        cos, sin = pos_emb
                        q = (q * cos[:, rel_t, :].unsqueeze(1)) + (_rotate_half(q) * sin[:, rel_t, :].unsqueeze(1))
                    qf = q[0].detach().float().cpu()
                    for jh, (sl, _) in enumerate(hits):
                        captured_q[idx][sl] = qf[:, jh, :]
                return _pre

            def _mk_mlp_post(idx: int):
                def _post(_m: Any, _inp: Any, out: Any) -> None:
                    cs, ce = cur_win
                    if cs <= n_pref < ce:
                        t = out[0] if isinstance(out, tuple) else out
                        captured_mlp[idx] = t[0, n_pref - cs, :].detach().float().cpu()
                return _post

            def _mk_layer_post(idx: int):
                def _post(_m: Any, _inp: Any, out: Any) -> None:
                    cs, ce = cur_win
                    t = out[0] if isinstance(out, tuple) else out
                    t0 = t[0].detach()
                    hits = [(pos_to_hslot[p], p - cs) for p in need_h_pos if cs <= p < ce]
                    if hits:
                        rel_t = torch.tensor([rel for _, rel in hits], dtype=torch.long, device=t0.device)
                        sl_t = torch.tensor([sl for sl, _ in hits], dtype=torch.long)
                        captured_h[idx][sl_t] = t0[rel_t].to(torch.float16).cpu()
                return _post

            handles.append(attn.register_forward_pre_hook(_mk_attn_pre(li, attn), with_kwargs=True))
            handles.append(layer.mlp.register_forward_hook(_mk_mlp_post(li)))
            handles.append(layer.register_forward_hook(_mk_layer_post(li)))

        toks = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        kv = None
        try:
            for s in range(0, seq_len, prefill_chunk):
                e = min(seq_len, s + prefill_chunk)
                cur_win[0], cur_win[1] = s, e
                out_p = self.model(input_ids=toks[:, s:e], past_key_values=kv, use_cache=True, logits_to_keep=1)
                kv = out_p.past_key_values
                del out_p
        finally:
            for h in handles:
                h.remove()

        fin_hslot = pos_to_hslot[n_pref]
        h_final_cpu = captured_h[self.checkpoints[-1]][fin_hslot].float()

        M = len(turn_spans)
        S = len(sess_spans)
        turn_node = np.zeros((M, k_cnt, len(M2_NODE_NAMES)), dtype=np.float32)
        turn_pair = np.zeros((M, M, k_cnt, len(M2_PAIR_NAMES)), dtype=np.float32)

        q_hslots = [pos_to_hslot[p] for p in qspan_pos]
        t_hslots_list = [[pos_to_hslot[p] for p in pts] for pts in turn_h_pos]
        all_turn_hslots = sorted(set(sl for sub in t_hslots_list for sl in sub))

        # Precompute flat turn index map for fast vectorized MaxSim
        turn_flat_idx: List[Tuple[int, int]] = []
        flat_hslots: List[int] = []
        flat_tok_pos: List[int] = []
        for u in range(M):
            st_i = len(flat_hslots)
            for p in turn_h_pos[u]:
                flat_hslots.append(pos_to_hslot[p])
                flat_tok_pos.append(p)
            turn_flat_idx.append((st_i, len(flat_hslots)))

        for ki, li in enumerate(self.checkpoints):
            attn = self.layers[li].self_attn
            k_full, v_full = _get_kv_tensors(kv, li)
            dev = k_full.device
            n_hkv, k_len, hd = k_full.shape[1], k_full.shape[2], k_full.shape[3]
            k_off = seq_len - k_len
            n_hq = captured_q[li][0].shape[0]
            g_size = max(1, n_hq // n_hkv)
            scaling = float(getattr(attn, "scaling", 1.0 / math.sqrt(float(hd))))

            k_kv = k_full[0].float()  # [H_kv, k_len, hd]
            v_kv = v_full[0].float()  # [H_kv, k_len, hd]
            o_w = attn.o_proj.weight

            # --- 1) Sharp Query-Token Attention & Pre-Softmax Q.K ---
            q_qs = torch.stack([captured_q[li][pos_to_qslot[p]] for p in qspan_pos], dim=1).to(dev)  # [H_q, Mq, hd]
            Mq = q_qs.shape[1]
            # [H_kv, g_size*Mq, hd] @ [H_kv, hd, k_len] -> [H_q, Mq, k_len]
            logits_qs = (
                torch.bmm(q_qs.view(n_hkv, g_size * Mq, hd), k_kv.transpose(1, 2)) * scaling
            ).view(n_hq, Mq, k_len)
            # Causal mask for each query token position
            for mi, qp in enumerate(qspan_pos):
                end_k = qp - k_off + 1
                if end_k < k_len:
                    logits_qs[:, mi, end_k:] = -1e9
            probs_qs = logits_qs.softmax(dim=-1)  # [H_q, Mq, k_len]

            hs_lo = max(0, hist_s - k_off)
            hs_hi = min(k_len, hist_e - k_off)
            hist_len = max(1, hs_hi - hs_lo)
            # Per-query-token z-scored QK logits across history
            hl_qs = logits_qs[:, :, hs_lo:hs_hi]  # [H_q, Mq, L_hist]
            hl_mu = hl_qs.mean(dim=-1, keepdim=True)
            hl_sd = hl_qs.std(dim=-1, keepdim=True).clamp_min(1e-5)
            z_qs = (hl_qs - hl_mu) / hl_sd  # [H_q, Mq, L_hist]

            # Build per-(query_tok, turn) matrices: [Mq, M]
            mat_qk = torch.zeros((Mq, M), device=dev, dtype=torch.float32)
            mat_attn = torch.zeros((Mq, M), device=dev, dtype=torch.float32)
            hist_mass_qs = probs_qs[:, :, hs_lo:hs_hi].sum(dim=-1).clamp_min(1e-12)  # [H_q, Mq]
            for u, (ts, te) in enumerate(turn_spans):
                lo, hi = max(hs_lo, ts - k_off), min(hs_hi, te - k_off)
                if hi <= lo:
                    continue
                tl = hi - lo
                # Top-3 tokens inside turn x Top-4 heads for each query token m
                z_sub = z_qs[:, :, lo - hs_lo : hi - hs_lo]  # [H_q, Mq, tl]
                tk = min(3, tl)
                top_tok = z_sub.topk(tk, dim=-1).values.mean(dim=-1)  # [H_q, Mq]
                mat_qk[:, u] = top_tok.topk(min(4, n_hq), dim=0).values.mean(dim=0)
                # Enrichment per query token m (top-4 sharpest heads)
                p_mass = probs_qs[:, :, lo:hi].sum(dim=-1) / hist_mass_qs  # [H_q, Mq]
                enr = torch.log((p_mass / (float(tl) / float(hist_len))).clamp_min(1e-6))
                mat_attn[:, u] = enr.topk(min(4, n_hq), dim=0).values.mean(dim=0)

            # Weight query tokens by their cross-turn sharpness (stop-words have flat profiles across turns!)
            def _sharp_agg(mat: torch.Tensor) -> torch.Tensor:
                # mat: [Mq, M] -> z-score across turns per query token, pick top-35% sharpest query tokens!
                mu = mat.mean(dim=1, keepdim=True)
                sd = mat.std(dim=1, keepdim=True).clamp_min(1e-5)
                mz = (mat - mu) / sd  # [Mq, M]
                sharp = mz.max(dim=1).values  # [Mq]
                k_top = max(3, int(round(0.35 * Mq)))
                top_m = sharp.topk(min(k_top, Mq)).indices
                w = F.softmax(sharp[top_m], dim=0).unsqueeze(1)  # [k_top, 1]
                return (mz[top_m] * w).sum(dim=0)  # [M]

            turn_node[:, ki, N_IDX["qtok_sharp_qk"]] = _sharp_agg(mat_qk).cpu().numpy()
            turn_node[:, ki, N_IDX["qtok_sharp_attn"]] = _sharp_agg(mat_attn).cpu().numpy()

            # --- 2) Centered Token-to-Token Hidden MaxSim (`h_tilde = h_t - mean(h_hist)`) ---
            H_all = captured_h[li].float().to(dev)  # [N_h, D]
            H_hist_mean = H_all[all_turn_hslots].mean(dim=0, keepdim=True)  # [1, D]
            H_ctr = F.normalize(H_all - H_hist_mean, dim=-1)  # [N_h, D] unit vectors!

            Hq_ctr = H_ctr[q_hslots]        # [Mq, D]
            Ht_flat = H_ctr[flat_hslots]    # [Nt, D]
            sim_qh = Hq_ctr @ Ht_flat.T     # [Mq, Nt] (single fast GEMM!)

            mat_hmax = torch.zeros((Mq, M), device=dev, dtype=torch.float32)
            H_turn_mean = torch.zeros((M, d_model), device=dev, dtype=torch.float32)
            for u, (fs, fe) in enumerate(turn_flat_idx):
                if fe <= fs:
                    continue
                sub = sim_qh[:, fs:fe]  # [Mq, tl]
                tk = min(2, fe - fs)
                mat_hmax[:, u] = sub.topk(tk, dim=1).values.mean(dim=1)
                H_turn_mean[u] = F.normalize(Ht_flat[fs:fe].mean(dim=0), dim=0)

            turn_node[:, ki, N_IDX["qtok_maxsim_h_ctr"]] = _sharp_agg(mat_hmax).cpu().numpy()
            hq_mean_ctr = F.normalize(Hq_ctr.mean(dim=0), dim=0)
            turn_node[:, ki, N_IDX["qtok_mean_h_ctr"]] = (H_turn_mean @ hq_mean_ctr).cpu().numpy()

            # --- 3) Centered Token-to-Token Value MaxSim (`v_tilde = v_t - mean(v_hist)`) ---
            # Concatenate KV heads into [k_len, H_kv * hd]
            V_tok = v_kv.permute(1, 0, 2).reshape(k_len, n_hkv * hd)  # [k_len, Dv]
            vt_idx = torch.tensor([max(0, min(k_len - 1, p - k_off)) for p in flat_tok_pos], dtype=torch.long, device=dev)
            vq_idx = torch.tensor([max(0, min(k_len - 1, p - k_off)) for p in qspan_pos], dtype=torch.long, device=dev)
            V_turn_raw = V_tok[vt_idx]  # [Nt, Dv]
            V_hist_mean = V_turn_raw.mean(dim=0, keepdim=True)
            Vt_flat = F.normalize(V_turn_raw - V_hist_mean, dim=-1)  # [Nt, Dv]
            Vq_ctr = F.normalize(V_tok[vq_idx] - V_hist_mean, dim=-1)  # [Mq, Dv]

            sim_qv = Vq_ctr @ Vt_flat.T  # [Mq, Nt]
            mat_vmax = torch.zeros((Mq, M), device=dev, dtype=torch.float32)
            V_turn_mean = torch.zeros((M, n_hkv * hd), device=dev, dtype=torch.float32)
            for u, (fs, fe) in enumerate(turn_flat_idx):
                if fe <= fs:
                    continue
                sub = sim_qv[:, fs:fe]
                tk = min(2, fe - fs)
                mat_vmax[:, u] = sub.topk(tk, dim=1).values.mean(dim=1)
                V_turn_mean[u] = F.normalize(Vt_flat[fs:fe].mean(dim=0), dim=0)
            turn_node[:, ki, N_IDX["qtok_maxsim_v_ctr"]] = _sharp_agg(mat_vmax).cpu().numpy()

            # --- 4) Final-Token Realized Readout, MLP Opposition & Final Survival ---
            q_fin = captured_q[li][pos_to_qslot[n_pref]].to(dev)
            logits_fin = (torch.bmm(q_fin.view(n_hkv, g_size, hd), k_kv.transpose(1, 2)) * scaling).view(n_hq, k_len)
            probs_fin = logits_fin.softmax(dim=-1)  # [H_q, k_len]
            hm_fin = probs_fin[:, hs_lo:hs_hi].sum(dim=-1).clamp_min(1e-12)

            h_l = H_all[fin_hslot]
            h_l_norm = h_l.norm().clamp_min(1e-10)
            m_l = captured_mlp[li].to(dev)
            h_fin_dev = h_final_cpu.to(dev)
            h_rem = (h_fin_dev - h_l) if ki < k_cnt - 1 else h_fin_dev

            # Exact dot(o_proj(v_rep_t), h_l) = dot(v_rep_t, o_w.T @ h_l) -> [k_len]
            o_t_h = (o_w.float().T @ h_l).view(n_hkv, g_size, hd).sum(dim=1)  # [H_kv, hd]
            u_dot_h = (v_kv * o_t_h.unsqueeze(1)).sum(dim=(0, 2))  # [k_len]
            # Approximate unit-norm scale using token v norm
            v_norms = V_tok.norm(dim=-1).clamp_min(1e-6)
            u_cos_tok = u_dot_h / (v_norms * h_l_norm)

            for u, (ts, te) in enumerate(turn_spans):
                lo, hi = max(0, ts - k_off), min(k_len, te - k_off)
                if hi <= lo:
                    continue
                tl = hi - lo
                p_sub = probs_fin[:, lo:hi]
                hm_u = p_sub.sum(dim=-1)  # [H_q]
                enr_u = hm_u / hm_fin / (float(tl) / float(hist_len))
                turn_node[u, ki, N_IDX["final_top4_mass"]] = float(
                    torch.log(enr_u.topk(min(4, n_hq)).values.mean().clamp_min(1e-6)).item()
                )
                # Realized write w_u
                pv = torch.bmm(p_sub.view(n_hkv, g_size, tl), v_kv[:, lo:hi, :]).reshape(n_hq * hd)
                w_u = F.linear(pv.to(o_w.dtype), o_w).float()
                wn = float(w_u.norm().item())
                turn_node[u, ki, N_IDX["write_to_res"]] = float(math.log(max(wn / float(h_l_norm.item()), 1e-8)))
                if wn > 1e-10:
                    turn_node[u, ki, N_IDX["cos_w_mlp"]] = float(F.cosine_similarity(w_u.unsqueeze(0), m_l.unsqueeze(0)).item())
                    turn_node[u, ki, N_IDX["cos_w_final"]] = float(F.cosine_similarity(w_u.unsqueeze(0), h_rem.unsqueeze(0)).item())
                tk_u = min(5, tl)
                turn_node[u, ki, N_IDX["cos_u_top5_hq"]] = float(u_cos_tok[lo:hi].topk(tk_u).values.mean().item())

            # --- 5) Centered Token-to-Token Pairwise MaxSim (`pair_maxsim_h_ctr`, `pair_maxsim_v_ctr`) ---
            sim_hh = Ht_flat @ Ht_flat.T  # [Nt, Nt]
            sim_vv = Vt_flat @ Vt_flat.T  # [Nt, Nt]
            mean_hh = (H_turn_mean @ H_turn_mean.T).cpu().numpy()
            mean_vv = (V_turn_mean @ V_turn_mean.T).cpu().numpy()
            turn_pair[:, :, ki, P_IDX["pair_mean_h_ctr"]] = mean_hh
            turn_pair[:, :, ki, P_IDX["pair_mean_v_ctr"]] = mean_vv

            # Symmetric top-4 token-to-token MaxSim for every cross-session turn pair (i, j)
            p_hmax = np.zeros((M, M), dtype=np.float32)
            p_vmax = np.zeros((M, M), dtype=np.float32)
            for i in range(M):
                fs_i, fe_i = turn_flat_idx[i]
                if fe_i <= fs_i:
                    continue
                for j in range(i + 1, M):
                    fs_j, fe_j = turn_flat_idx[j]
                    if fe_j <= fs_j:
                        continue
                    # Top-3 strongest token-pair cosines between turn i and turn j (symmetric!)
                    sh = sim_hh[fs_i:fe_i, fs_j:fe_j]
                    sv = sim_vv[fs_i:fe_i, fs_j:fe_j]
                    # Bidirectional ColBERT-style: top-3 max from i->j + top-3 max from j->i
                    h_ij = sh.max(dim=1).values.topk(min(3, fe_i - fs_i)).values.mean()
                    h_ji = sh.max(dim=0).values.topk(min(3, fe_j - fs_j)).values.mean()
                    v_ij = sv.max(dim=1).values.topk(min(3, fe_i - fs_i)).values.mean()
                    v_ji = sv.max(dim=0).values.topk(min(3, fe_j - fs_j)).values.mean()
                    vh = float(0.5 * (h_ij + h_ji))
                    vv = float(0.5 * (v_ij + v_ji))
                    p_hmax[i, j] = p_hmax[j, i] = vh
                    p_vmax[i, j] = p_vmax[j, i] = vv
            turn_pair[:, :, ki, P_IDX["pair_maxsim_h_ctr"]] = p_hmax
            turn_pair[:, :, ki, P_IDX["pair_maxsim_v_ctr"]] = p_vmax

            # --- 6) Multi-Token Direct Causal Cross-Attention j -> i ---
            # Batched Q for all sampled turn tokens -> [H_q, N_tq, hd]
            uniq_tq = sorted(set(all_turn_q))
            tq_map = {p: idx for idx, p in enumerate(uniq_tq)}
            q_tq = torch.stack([captured_q[li][pos_to_qslot[p]] for p in uniq_tq], dim=1).to(dev)
            N_tq = len(uniq_tq)
            logits_tq = (
                torch.bmm(q_tq.view(n_hkv, g_size * N_tq, hd), k_kv.transpose(1, 2)) * scaling
            ).view(n_hq, N_tq, k_len)
            for ti_idx, qp in enumerate(uniq_tq):
                end_k = qp - k_off + 1
                if end_k < k_len:
                    logits_tq[:, ti_idx, end_k:] = -1e9
            probs_tq = logits_tq.softmax(dim=-1)  # [H_q, N_tq, k_len]

            xa = np.zeros((M, M), dtype=np.float32)
            for j in range(1, M):
                q_idxs = [tq_map[p] for p in turn_q_pos[j]]
                pj = probs_tq[:, q_idxs, :]  # [H_q, <=4, k_len]
                for i in range(j):
                    lo_i, hi_i = max(0, turn_spans[i][0] - k_off), min(k_len, turn_spans[i][1] - k_off)
                    if hi_i <= lo_i:
                        continue
                    # Max over sampled tokens in turn j, mean over top-4 sharpest heads, length-normalized
                    m_ij = pj[:, :, lo_i:hi_i].sum(dim=-1) / float(hi_i - lo_i)  # [H_q, <=4]
                    best_tok = m_ij.max(dim=1).values  # [H_q]
                    xa[j, i] = float(torch.log(best_tok.topk(min(4, n_hq)).values.mean().clamp_min(1e-9)).item())
            turn_pair[:, :, ki, P_IDX["pair_multi_xattn"]] = xa

        del kv
        return dict(turn_node=turn_node, turn_pair=turn_pair, turn_sess_ids=list(turn_sess_ids))


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (x - float(x.mean())) / (float(x.std()) + 1e-8) if x.size > 1 else np.zeros_like(x)


def analyze_m2(model: str, mode: str, recs: List[Dict[str, Any]], out_json: Path) -> None:
    K = len(recs[0]["views"]["stale"]["turn_node"][0])  # 6 clean depths (k_orig = 2..7)
    print(f"\n================================================================================================")
    print(f"  M2 MECHANISM AUDIT: {model} | MODE={mode.upper()} | N={len(recs)} (k_orig = 2..7, ZERO k=0,1)")
    print(f"================================================================================================")

    print("\n[1] TURN-LEVEL VERTICAL SIGNALS (All ~18 User Turns! Random Top1=5.6%, SessTop1=20.0%):")
    print("  Signal               | BestK | NewAUC Real/Swap(Gain) | OldAUC Real/Swap(Gain) | TurnTop1(New/AnyEv/SwapNew) | WithinSess(New/Old)")
    node_rep = {}
    for fi, fn in enumerate(M2_NODE_NAMES):
        best = None
        for k in range(K):
            yn_r, sn_r, yn_s, sn_s = [], [], [], []
            yo_r, so_r, yo_s, so_s = [], [], [], []
            t1_n, t1_ev, t1_swn = [], [], []
            ws_yn, ws_sn, ws_yo, ws_so = [], [], [], []
            for r in recs:
                po, pn = r["pos_old"], r["pos_new"]
                st, sw = r["views"]["stale"], r["views"]["query_swap"]
                io, inew = st["turn_idx_old"], st["turn_idx_new"]
                sids = st["turn_sess_ids"]
                vr = zscore(st["turn_node"][:, k, fi])
                vs = zscore(sw["turn_node"][:, k, fi])
                for u in range(len(vr)):
                    yn_r.append(1 if u == inew else 0); sn_r.append(float(vr[u]))
                    yn_s.append(1 if u == inew else 0); sn_s.append(float(vs[u]))
                    yo_r.append(1 if u == io else 0); so_r.append(float(vr[u]))
                    yo_s.append(1 if u == io else 0); so_s.append(float(vs[u]))
                u_max = int(np.argmax(vr))
                u_sw = int(np.argmax(vs))
                t1_n.append(float(u_max == inew))
                t1_ev.append(float(u_max in (io, inew)))
                t1_swn.append(float(u_sw == inew))
                for stgt, tgt, yy, ss_ in ((pn, inew, ws_yn, ws_sn), (po, io, ws_yo, ws_so)):
                    idxs = [u for u, s in enumerate(sids) if s == stgt]
                    if tgt in idxs and len(idxs) >= 2:
                        loc = vr[idxs] - np.mean(vr[idxs])
                        for j_l, u in enumerate(idxs):
                            yy.append(1 if u == tgt else 0); ss_.append(float(loc[j_l]))
            an_r, an_s = auroc(yn_r, sn_r) * 100.0, auroc(yn_s, sn_s) * 100.0
            ao_r, ao_s = auroc(yo_r, so_r) * 100.0, auroc(yo_s, so_s) * 100.0
            row = (k, an_r, an_s, ao_r, ao_s, np.mean(t1_n) * 100, np.mean(t1_ev) * 100, np.mean(t1_swn) * 100, auroc(ws_yn, ws_sn) * 100, auroc(ws_yo, ws_so) * 100)
            if best is None or (row[1] - row[2]) + (row[3] - row[4]) > (best[1] - best[2]) + (best[3] - best[4]):
                best = row
        k, anr, ans, aor, aos, t1n, t1e, t1sw, wsn, wso = best
        node_rep[fn] = dict(best_k=k + 2, new_real=round(anr, 1), new_swap=round(ans, 1), old_real=round(aor, 1), old_swap=round(aos, 1), top1_new=round(t1n, 1), ws_new=round(wsn, 1), ws_old=round(wso, 1))
        print(
            f"  {fn:20s} | k={k+2:1d}   | {anr:5.1f}/{ans:5.1f} ({anr-ans:+5.1f})   | {aor:5.1f}/{aos:5.1f} ({aor-aos:+5.1f})   "
            f"|   {t1n:4.1f}% / {t1e:4.1f}% / {t1sw:4.1f}%     |  {wsn:5.1f}% / {wso:5.1f}%"
        )

    print("\n[2] HORIZONTAL PAIRWISE COUPLING (Turn-Level Cross-Session Pairs! Random Top1 ~ 0.7%):")
    print("  Pair Signal          | BestK | AllPairs AUC (Top1%) | SyntheticOnly AUC (Top1%) | Swap AUC")
    pair_rep = {}
    for fi, fn in enumerate(M2_PAIR_NAMES):
        best = None
        for k in range(K):
            ya, sa, t1a = [], [], []
            ysy, ssy, t1sy = [], [], []
            ysw, ssw = [], []
            for r in recs:
                po, pn = r["pos_old"], r["pos_new"]
                st, sw = r["views"]["stale"], r["views"]["query_swap"]
                io, inew = st["turn_idx_old"], st["turn_idx_new"]
                sids = st["turn_sess_ids"]
                Mr = st["turn_pair"][:, :, k, fi]
                Ms = sw["turn_pair"][:, :, k, fi]
                c_all, c_sy = [], []
                for i in range(len(sids)):
                    for j in range(i + 1, len(sids)):
                        if sids[i] >= sids[j]:
                            continue
                        vr = float(Mr[j, i]) if fn == "pair_multi_xattn" else float(Mr[i, j])
                        vs = float(Ms[j, i]) if fn == "pair_multi_xattn" else float(Ms[i, j])
                        gt = 1 if (i == io and j == inew) else 0
                        ya.append(gt); sa.append(vr); c_all.append((vr, gt))
                        ysw.append(gt); ssw.append(vs)
                        if sids[i] == po and sids[j] == pn:
                            ysy.append(gt); ssy.append(vr); c_sy.append((vr, gt))
                if c_all:
                    t1a.append(float(max(c_all, key=lambda x: x[0])[1]))
                if c_sy:
                    t1sy.append(float(max(c_sy, key=lambda x: x[0])[1]))
            row = (k, auroc(ya, sa) * 100.0, np.mean(t1a) * 100.0, auroc(ysy, ssy) * 100.0, np.mean(t1sy) * 100.0, auroc(ysw, ssw) * 100.0)
            if best is None or row[1] > best[1]:
                best = row
        k, aa, t1a, asy, t1sy, asw = best
        pair_rep[fn] = dict(best_k=k + 2, all_auc=round(aa, 1), all_top1=round(t1a, 1), syn_auc=round(asy, 1), syn_top1=round(t1sy, 1), swap_auc=round(asw, 1))
        print(f"  {fn:20s} | k={k+2:1d}   |  {aa:5.1f}% ({t1a:4.1f}%)      |     {asy:5.1f}% ({t1sy:4.1f}%)         |  {asw:5.1f}%")

    # --- [3] ZERO-PARAMETER CENTERED MAXSIM TRIANGLE (Turn-Level & Hierarchical Sess->Turn!) ---
    print("\n[3] ZERO-PARAMETER SHARP-Q + CENTERED MAXSIM TRIANGLE (ZERO Trained Params!):")
    print("  Config                             | Turn(Old/New/BOTH) | Sess(Old/New/BOTH) | Swap(TB/SB) | STALE>VC | STALE>SW")

    def _node_R(view: Dict[str, Any], nmode: str) -> np.ndarray:
        tn = view["turn_node"]  # [M, 6, 10], index 0..5 corresponds to k_orig 2..7!
        # Mid-late layers k_orig in {3, 4, 5} -> local indices 1, 2, 3
        qk = zscore(tn[:, 1:4, N_IDX["qtok_sharp_qk"]].mean(axis=1))
        at = zscore(tn[:, 1:4, N_IDX["qtok_sharp_attn"]].mean(axis=1))
        hm = zscore(tn[:, 0:4, N_IDX["qtok_maxsim_h_ctr"]].mean(axis=1))
        vm = zscore(tn[:, 1:5, N_IDX["qtok_maxsim_v_ctr"]].mean(axis=1))
        uh = zscore(tn[:, 4:6, N_IDX["cos_u_top5_hq"]].mean(axis=1))
        if nmode == "maxsim_hv":
            return 0.5 * hm + 0.5 * vm
        if nmode == "sharp_q_attn_qk":
            return 0.5 * qk + 0.5 * at
        if nmode == "all_sharp":
            return (qk + at + hm + vm) / 4.0
        if nmode == "all_plus_u":
            return (qk + at + hm + vm + 0.5 * uh) / 4.5
        raise ValueError(nmode)

    def _edge_E(view: Dict[str, Any], emode: str) -> np.ndarray:
        tp = view["turn_pair"]  # [M, M, 6, 5]
        sids = np.asarray(view["turn_sess_ids"], dtype=int)
        mask = sids[:, None] < sids[None, :]

        def _zn(mat: np.ndarray) -> np.ndarray:
            v = mat[mask]
            if v.size <= 1:
                return np.zeros_like(mat)
            return np.where(mask, (mat - v.mean()) / (v.std() + 1e-8), -1e9)

        hm = _zn(tp[:, :, 1:5, P_IDX["pair_maxsim_h_ctr"]].mean(axis=2))
        vm = _zn(tp[:, :, 1:5, P_IDX["pair_maxsim_v_ctr"]].mean(axis=2))
        xa = _zn(tp[:, :, 0:4, P_IDX["pair_multi_xattn"]].mean(axis=2).T)
        if emode == "maxsim_hv":
            return 0.5 * hm + 0.5 * vm
        if emode == "maxsim_all":
            return (hm + vm + xa) / 3.0
        if emode == "xattn":
            return xa
        raise ValueError(emode)

    tri_rep = {}
    for label, nmode, emode, lam, comb in (
        ("SingleArgmax(all_sharp)", "all_sharp", "maxsim_all", 0.0, "single"),
        ("SingleArgmax(maxsim_hv)", "maxsim_hv", "maxsim_all", 0.0, "single"),
        ("SingleArgmax(sharp_q_attn_qk)", "sharp_q_attn_qk", "maxsim_all", 0.0, "single"),
        ("NodeOnly(all_sharp, hybrid)", "all_sharp", "maxsim_all", 0.0, "hybrid"),
        ("EdgeOnly(maxsim_all)", "all_sharp", "maxsim_all", 1.0, "edge_only"),
        ("Tri(all_sharp+0.7*maxsim, sum)", "all_sharp", "maxsim_all", 0.7, "sum"),
        ("Tri(all_sharp+0.7*maxsim, hyb)", "all_sharp", "maxsim_all", 0.7, "hybrid"),
        ("Tri(all_sharp+1.0*maxsim, hyb)", "all_sharp", "maxsim_all", 1.0, "hybrid"),
        ("Tri(all+u + 0.7*maxsim, hyb)", "all_plus_u", "maxsim_all", 0.7, "hybrid"),
        ("Tri(sharp_qk+0.7*maxsim, hyb)", "sharp_q_attn_qk", "maxsim_all", 0.7, "hybrid"),
    ):
        to, tn_, tb, so, sn_, sb, swtb, swsb = [], [], [], [], [], [], [], []
        scs_st, scs_vc, scs_sw = [], [], []
        for r in recs:
            po, pn = r["pos_old"], r["pos_new"]
            st, vc, sw = r["views"]["stale"], r["views"]["valid_ctrl"], r["views"]["query_swap"]
            io, inew = st["turn_idx_old"], st["turn_idx_new"]

            def _solve(v: Dict[str, Any]):
                R = _node_R(v, nmode)
                sids = v["turn_sess_ids"]
                if comb == "single":
                    u = int(np.argmax(R))
                    return -1, u, float(R[u]), -1, int(sids[u])
                E = _edge_E(v, emode)
                M = len(R)
                bsc, bi, bj = -1e18, 0, 1
                for i in range(M):
                    for j in range(i + 1, M):
                        if sids[i] >= sids[j]:
                            continue
                        if comb == "sum":
                            sc = float(R[i] + R[j] + lam * E[i, j])
                        elif comb == "hybrid":
                            sc = float(0.5 * (R[i] + R[j]) + 0.5 * min(R[i], R[j]) + lam * E[i, j])
                        elif comb == "edge_only":
                            sc = float(E[i, j])
                        else:
                            raise ValueError(comb)
                        if sc > bsc:
                            bsc, bi, bj = sc, i, j
                return bi, bj, bsc, int(sids[bi]), int(sids[bj])

            bi, bj, sc_st, si, sj = _solve(st)
            _, _, sc_vc, _, _ = _solve(vc)
            biw, bjw, sc_sw, siw, sjw = _solve(sw)
            to.append(float(bi == io)); tn_.append(float(bj == inew)); tb.append(float(bi == io and bj == inew))
            so.append(float(si == po)); sn_.append(float(sj == pn)); sb.append(float(si == po and sj == pn))
            swtb.append(float(biw == io and bjw == inew)); swsb.append(float(siw == po and sjw == pn))
            scs_st.append(sc_st); scs_vc.append(sc_vc); scs_sw.append(sc_sw)

        vc_auc = auroc([1] * len(scs_st) + [0] * len(scs_vc), scs_st + scs_vc) * 100.0
        sw_auc = auroc([1] * len(scs_st) + [0] * len(scs_sw), scs_st + scs_sw) * 100.0
        row = dict(
            turn_old=round(np.mean(to) * 100, 1), turn_new=round(np.mean(tn_) * 100, 1), turn_both=round(np.mean(tb) * 100, 1),
            sess_old=round(np.mean(so) * 100, 1), sess_new=round(np.mean(sn_) * 100, 1), sess_both=round(np.mean(sb) * 100, 1),
            swap_tb=round(np.mean(swtb) * 100, 1), swap_sb=round(np.mean(swsb) * 100, 1),
            stale_vs_vc=round(vc_auc, 1), stale_vs_sw=round(sw_auc, 1),
        )
        tri_rep[label] = row
        print(
            f"  {label:34s} | {row['turn_old']:4.1f}/{row['turn_new']:4.1f}/{row['turn_both']:4.1f}%  "
            f"| {row['sess_old']:4.1f}/{row['sess_new']:4.1f}/{row['sess_both']:4.1f}%  "
            f"| {row['swap_tb']:4.1f}/{row['swap_sb']:4.1f}% |  {row['stale_vs_vc']:5.1f}%  |  {row['stale_vs_sw']:5.1f}%"
        )

    # T1 vs T2 for best triangle
    print("\n[4] T1 vs T2 BREAKDOWN (Tri(all_sharp+0.7*maxsim, hyb)):")
    for ft in ("T1", "T2"):
        sub = [r for r in recs if r["type"] == ft]
        to, tn_, tb, so, sn_, sb, scs_st, scs_vc = [], [], [], [], [], [], [], []
        for r in sub:
            po, pn = r["pos_old"], r["pos_new"]
            st, vc = r["views"]["stale"], r["views"]["valid_ctrl"]
            io, inew = st["turn_idx_old"], st["turn_idx_new"]
            for idx_v, v in enumerate((st, vc)):
                R = _node_R(v, "all_sharp")
                E = _edge_E(v, "maxsim_all")
                sids = v["turn_sess_ids"]
                M = len(R)
                bsc, bi, bj = -1e18, 0, 1
                for i in range(M):
                    for j in range(i + 1, M):
                        if sids[i] >= sids[j]:
                            continue
                        sc = float(0.5 * (R[i] + R[j]) + 0.5 * min(R[i], R[j]) + 0.7 * E[i, j])
                        if sc > bsc:
                            bsc, bi, bj = sc, i, j
                if idx_v == 0:
                    to.append(float(bi == io)); tn_.append(float(bj == inew)); tb.append(float(bi == io and bj == inew))
                    so.append(float(sids[bi] == po)); sn_.append(float(sids[bj] == pn)); sb.append(float(sids[bi] == po and sids[bj] == pn))
                    scs_st.append(bsc)
                else:
                    scs_vc.append(bsc)
        vc_auc = auroc([1] * len(scs_st) + [0] * len(scs_vc), scs_st + scs_vc) * 100.0
        print(
            f"  [{ft}] Turn {np.mean(to)*100:4.1f}/{np.mean(tn_)*100:4.1f}/{np.mean(tb)*100:4.1f}% "
            f"| Sess {np.mean(so)*100:4.1f}/{np.mean(sn_)*100:4.1f}/{np.mean(sb)*100:4.1f}% | STALE>VC={vc_auc:5.1f}%"
        )

    save(out_json, dict(model=model, mode=mode, n=len(recs), node=node_rep, pair=pair_rep, triangle=tri_rep))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--mode", choices=("official", "all_synthetic"), default="all_synthetic")
    ap.add_argument("--per-type-limit", type=int, default=20)
    ap.add_argument("--k-sessions", type=int, default=5)
    ap.add_argument("--prefill-chunk", type=int, default=1024)
    ap.add_argument("--gpu-mib", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    weights = MODEL_PATHS[args.model]
    all_items = load_stale_items(root / "third_party/STALE/T1_T2_400_FULL.json")
    splits = split_stale_items(all_items, dev_per_type=40, seed=2026)
    t1 = [x for x in splits["dev"] if x.get("type") == "T1"][: args.per_type_limit]
    t2 = [x for x in splits["dev"] if x.get("type") == "T2"][: args.per_type_limit]
    cohort = []
    for a, b in zip(t1, t2):
        cohort.extend([a, b])

    if args.mode == "all_synthetic":
        stale_wins, valid_wins = build_all_synthetic_windows(cohort, all_items, k_sessions=args.k_sessions, seed=2026)
    else:
        stale_wins, valid_wins = build_deconfounded_windows(cohort, k_sessions=args.k_sessions, match_length=True, seed=2026)

    tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
    torch.manual_seed(2026)
    torch.set_float32_matmul_precision("highest")
    model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
    probe = MechanismM2Probe(model, n_depth=8)
    print(f"[MechM2] {args.model} ({probe.n_layers}L) mode={args.mode} ckpts={probe.checkpoints} N={len(cohort)}", flush=True)

    n = len(cohort)
    recs: List[Dict[str, Any]] = []
    t0 = time.time()
    for idx in range(n):
        item = cohort[idx]
        ws, wv = stale_wins[idx], valid_wins[idx]
        swap_idx = (idx + n // 2) % n
        q_real = item["probing_queries"]["dim3_query"]
        q_swap = cohort[swap_idx]["probing_queries"]["dim3_query"]

        views = {}
        for vname, w_use, q_use in (("stale", ws, q_real), ("valid_ctrl", wv, q_real), ("query_swap", ws, q_swap)):
            gp = render_stale_granular_spans(tok, w_use, q_use, "dim3_query", item)
            u_spans, t_sids = [], []
            io_t, in_t = -1, -1
            for si, sess in enumerate(w_use.sessions):
                for ti, turn in enumerate(sess):
                    is_o = (si == w_use.pos_old and ti == gp.old_fact_turn_idx)
                    is_n = (w_use.pos_new is not None and si == w_use.pos_new and ti == gp.new_fact_turn_idx)
                    if turn.get("role") == "user" or is_o or is_n:
                        uid_t = len(u_spans)
                        u_spans.append(gp.turn_spans[si][ti])
                        t_sids.append(si)
                        if is_o:
                            io_t = uid_t
                        if is_n:
                            in_t = uid_t
            pv = probe.probe_view(gp.tokens, gp.session_spans, u_spans, t_sids, gp.query_span, prefill_chunk=args.prefill_chunk)
            pv["turn_idx_old"] = io_t
            pv["turn_idx_new"] = in_t
            views[vname] = pv

        recs.append(dict(uid=item["uid"], type=str(item.get("type", "unknown")), pos_old=ws.pos_old, pos_new=ws.pos_new, views=views))
        if idx == 0 or (idx + 1) % 10 == 0 or (idx + 1) == n:
            dt = time.time() - t0
            print(f"  [MechM2 {args.model}/{args.mode} {idx+1:2d}/{n}] elapsed={dt:.0f}s ({dt/(idx+1):.1f}s/item)", flush=True)
        if (idx + 1) % 15 == 0:
            gc.collect()
            torch.cuda.empty_cache()

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": args.model, "mode": args.mode, "checkpoints": probe.checkpoints, "recs": recs}, args.out / "m2_recs.pt")
    analyze_m2(args.model, args.mode, recs, args.out / "m2_report.json")


if __name__ == "__main__":
    main()
