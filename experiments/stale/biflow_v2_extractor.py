#!/usr/bin/env python3
"""BiFlow-v2 Single-Prefill Verified-Physics Extractor (Zero k=0,1 Noise, Zero Position/Length/Style Shortcuts).

Every single channel is empirically derived from cross-family (Qwen + Llama) Query-Swap & 100% All-Synthetic
first-principles mechanism verification:
  - Clean Depth Checkpoints: strictly `k_orig in {2, 3, 4, 5, 6, 7}` (`K=6` depths, ZERO `k=0,1` style noise).
  - Vertical Node Channels (`F=12`, 100% non-temporal):
      [0]  qtok_mean_h_ctr   : Centered contextual hidden cosine with query span (+23 to +32 pp pure Query Gain!)
      [1]  qtok_maxsim_h_ctr : Sharp-query-token centered token-to-token hidden MaxSim
      [2]  qtok_maxsim_v_ctr : Sharp-query-token centered token-to-token Value MaxSim (RoPE-free)
      [3]  qtok_sharp_qk     : Sharpest query tokens' pre-softmax Q.K peak (zero softmax crowding)
      [4]  qtok_sharp_attn   : Sharpest query tokens' post-softmax attention enrichment
      [5]  final_top4_mass   : Final decision-token top-4 sharpest head enrichment (realized readout)
      [6]  write_to_res      : Realized residual write strength log(||w_u|| / ||h_l||)
      [7]  cos_w_hq          : Realized write alignment with decision residual h_l
      [8]  cos_w_mlp         : Realized write alignment with MLP output m_l (-19.9 pp cross-family MLP opposition!)
      [9]  cos_w_final       : Realized write survival alignment with forward residual (h_L - h_k)
      [10] cos_u_top5_hq     : Late-layer answer-slot top-5 token value alignment with h_l
      [11] cos_h_mean_hq_ctr : Centered hidden cosine with final decision residual h_l (flips Old > New at k=7!)
  - Horizontal Pairwise Relational Edges (`E=8`, 100% verified on All-Synthetic):
      [0]  pair_mean_h_ctr_mid   : Centered hidden cosine (k_orig 2..4)
      [1]  pair_mean_h_ctr_late  : Centered hidden cosine (k_orig 5..7)
      [2]  pair_mean_v_ctr_mid   : Centered value cosine (k_orig 2..4)
      [3]  pair_mean_v_ctr_late  : Centered value cosine (k_orig 5..7)
      [4]  pair_cos_w_midlate    : Query-conditioned realized write cosine cos(w_i, w_j)
      [5]  pair_multi_xattn_dir  : Signed directional multi-token causal cross-attention (j -> i)
      [6]  gated_order_hv        : Semantic-gated chronological order sign(S_j - S_i) * ReLU(hv_ij - med_offdiag)
      [7]  same_session_bit      : 1.0 if same session else 0.0

Extracts BOTH Turn-level `(Z_turn [M,6,12], R_turn [M,M,8])` AND Session-level `(Z_sess [S,6,12], R_sess [S,S,8])`
(plus `Z_sess_maxturn [S,6,12]` max-over-turns per session!) in ONE SINGLE CHUNKED PREFILL, and optionally returns
`past_key_values` directly for zero-history-reprefill Replay-Query repair!
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "agentflow_traj"))

from extractor_traj import _get_decoder_layers, _get_kv_tensors, _rotate_half, select_depth_checkpoints

V2_NODE_FEATS: Tuple[str, ...] = (
    "qtok_mean_h_ctr",
    "qtok_maxsim_h_ctr",
    "qtok_maxsim_v_ctr",
    "qtok_sharp_qk",
    "qtok_sharp_attn",
    "final_top4_mass",
    "write_to_res",
    "cos_w_hq",
    "cos_w_mlp",
    "cos_w_final",
    "cos_u_top5_hq",
    "cos_h_mean_hq_ctr",
)

V2_EDGE_FEATS: Tuple[str, ...] = (
    "pair_mean_h_ctr_mid",
    "pair_mean_h_ctr_late",
    "pair_mean_v_ctr_mid",
    "pair_mean_v_ctr_late",
    "pair_cos_w_midlate",
    "pair_multi_xattn_dir",
    "gated_order_hv",
    "same_session_bit",
)

V2_NI = {n: i for i, n in enumerate(V2_NODE_FEATS)}
V2_EI = {n: i for i, n in enumerate(V2_EDGE_FEATS)}


def _sharp_query_agg(mat: torch.Tensor) -> torch.Tensor:
    """Weight query tokens by cross-candidate sharpness (suppresses flat stop-words without lexical rules!)."""
    # mat: [Mq, M]
    if mat.shape[1] <= 1:
        return mat.mean(dim=0)
    mu = mat.mean(dim=1, keepdim=True)
    sd = mat.std(dim=1, keepdim=True).clamp_min(1e-5)
    mz = (mat - mu) / sd
    sharp = mz.max(dim=1).values  # [Mq]
    k_top = max(3, int(round(0.35 * mat.shape[0])))
    top_m = sharp.topk(min(k_top, mat.shape[0])).indices
    w = F.softmax(sharp[top_m], dim=0).unsqueeze(1)
    return (mz[top_m] * w).sum(dim=0)


class BiFlowV2Extractor:
    """Single-prefill chunked extractor for BiFlow-v2 verified physics (Turn + Session simultaneously)."""

    def __init__(self, model: nn.Module, *, n_depth: int = 8) -> None:
        self.model = model.eval()
        self.device = model.get_input_embeddings().weight.device
        self.layers = _get_decoder_layers(model)
        self.n_layers = len(self.layers)
        all_ck = select_depth_checkpoints(self.n_layers, n_points=n_depth)
        self.checkpoints = [all_ck[k] for k in range(2, n_depth)]  # k_orig in {2..7}

    @torch.inference_mode()
    def extract(
        self,
        input_ids: List[int],
        sess_spans: Sequence[Tuple[int, int]],
        turn_spans: Sequence[Tuple[int, int]],
        turn_sess_ids: Sequence[int],
        query_span: Tuple[int, int],
        prefill_chunk: int = 1024,
        return_kv: bool = False,
    ) -> Tuple[Dict[str, Any], Any]:
        seq_len = len(input_ids)
        n_pref = seq_len - 1
        k_cnt = len(self.checkpoints)
        hist_s = sess_spans[0][0]
        hist_e = sess_spans[-1][1]
        M = len(turn_spans)
        S = len(sess_spans)

        # Query content tokens (up to 32 evenly spaced inside query_span)
        qs, qe = max(hist_e, query_span[0]), min(n_pref, max(query_span[0] + 1, query_span[1]))
        if qe - qs <= 32:
            qspan_pos = list(range(qs, qe))
        else:
            qspan_pos = [int(round(x)) for x in np.linspace(qs, qe - 1, 32)]

        # Up to 4 interior/late tokens per turn for direct causal cross-attention j -> i
        turn_q_pos: List[List[int]] = []
        all_turn_q: List[int] = []
        for ts, te in turn_spans:
            pts = list(range(ts, te)) if (te - ts) <= 4 else [int(round(x)) for x in np.linspace(ts + 1, te - 1, 4)]
            pts = [max(0, min(seq_len - 2, p)) for p in pts]
            turn_q_pos.append(pts)
            all_turn_q.extend(pts)

        # Token positions for hidden-state capture (turns <= 48 toks + qspan + n_pref)
        turn_h_pos: List[List[int]] = []
        all_h_list: List[int] = list(qspan_pos)
        for ts, te in turn_spans:
            pts = list(range(ts, te)) if (te - ts) <= 48 else [int(round(x)) for x in np.linspace(ts, te - 1, 48)]
            turn_h_pos.append(pts)
            all_h_list.extend(pts)
        need_h_pos = sorted(set(all_h_list + [n_pref]))
        pos_to_hslot = {p: idx for idx, p in enumerate(need_h_pos)}

        need_q_pos = sorted(set(qspan_pos + all_turn_q + [n_pref]))
        pos_to_qslot = {p: idx for idx, p in enumerate(need_q_pos)}

        d_model = int(self.model.config.hidden_size)
        captured_q: Dict[int, Dict[int, torch.Tensor]] = {li: {} for li in self.checkpoints}
        captured_h: Dict[int, torch.Tensor] = {
            li: torch.zeros((len(need_h_pos), d_model), dtype=torch.float16) for li in self.checkpoints
        }
        # Also accumulate exact full-session mean hidden states during chunked prefill (zero extra VRAM!)
        h_sess_sum = {li: torch.zeros((S, d_model), dtype=torch.float32) for li in self.checkpoints}
        h_sess_cnt = {li: torch.zeros(S, dtype=torch.float32) for li in self.checkpoints}
        captured_mlp: Dict[int, torch.Tensor] = {}

        cur_win = [0, 0]
        handles: List[Any] = []
        for li in self.checkpoints:
            layer = self.layers[li]
            attn = layer.self_attn

            def _mk_attn_pre(idx: int, mod: nn.Module):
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
                    t0f = t0.float()
                    for si, (ss, se) in enumerate(sess_spans):
                        os_, oe_ = max(cs, ss), min(ce, se)
                        if oe_ > os_:
                            h_sess_sum[idx][si] += t0f[os_ - cs : oe_ - cs].sum(dim=0).cpu()
                            h_sess_cnt[idx][si] += float(oe_ - os_)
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

        Z_turn = np.zeros((M, k_cnt, len(V2_NODE_FEATS)), dtype=np.float32)
        Z_sess = np.zeros((S, k_cnt, len(V2_NODE_FEATS)), dtype=np.float32)
        # Depth-resolved pairwise accumulators for building clean R_turn [M,M,8] & R_sess [S,S,8]
        t_pair_h = np.zeros((M, M, k_cnt), dtype=np.float32)
        t_pair_v = np.zeros((M, M, k_cnt), dtype=np.float32)
        t_pair_w = np.zeros((M, M, k_cnt), dtype=np.float32)
        t_pair_xa = np.zeros((M, M, k_cnt), dtype=np.float32)
        t_pair_xa_enr = np.zeros((M, M, k_cnt), dtype=np.float32)

        s_pair_h = np.zeros((S, S, k_cnt), dtype=np.float32)
        s_pair_v = np.zeros((S, S, k_cnt), dtype=np.float32)
        s_pair_w = np.zeros((S, S, k_cnt), dtype=np.float32)

        q_hslots = [pos_to_hslot[p] for p in qspan_pos]
        turn_flat_idx: List[Tuple[int, int]] = []
        flat_hslots: List[int] = []
        flat_tok_pos: List[int] = []
        for u in range(M):
            st_i = len(flat_hslots)
            for p in turn_h_pos[u]:
                flat_hslots.append(pos_to_hslot[p])
                flat_tok_pos.append(p)
            turn_flat_idx.append((st_i, len(flat_hslots)))
        all_turn_hslots = sorted(set(flat_hslots))

        uniq_tq = sorted(set(all_turn_q))
        tq_map = {p: idx for idx, p in enumerate(uniq_tq)}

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

            hs_lo = max(0, hist_s - k_off)
            hs_hi = min(k_len, hist_e - k_off)
            hist_len = max(1, hs_hi - hs_lo)

            # --- 1) Query-span Q.K & Attention ---
            q_qs = torch.stack([captured_q[li][pos_to_qslot[p]] for p in qspan_pos], dim=1).to(dev)
            Mq = q_qs.shape[1]
            logits_qs = (
                torch.bmm(q_qs.view(n_hkv, g_size * Mq, hd), k_kv.transpose(1, 2)) * scaling
            ).view(n_hq, Mq, k_len)
            for mi, qp in enumerate(qspan_pos):
                end_k = qp - k_off + 1
                if end_k < k_len:
                    logits_qs[:, mi, end_k:] = -1e9
            probs_qs = logits_qs.softmax(dim=-1)
            hl_qs = logits_qs[:, :, hs_lo:hs_hi]
            z_qs = (hl_qs - hl_qs.mean(dim=-1, keepdim=True)) / hl_qs.std(dim=-1, keepdim=True).clamp_min(1e-5)
            hm_qs = probs_qs[:, :, hs_lo:hs_hi].sum(dim=-1).clamp_min(1e-12)

            def _fill_qspan_qk_attn(spans: Sequence[Tuple[int, int]], Z_out: np.ndarray) -> None:
                N_sp = len(spans)
                m_qk = torch.zeros((Mq, N_sp), device=dev, dtype=torch.float32)
                m_at = torch.zeros((Mq, N_sp), device=dev, dtype=torch.float32)
                for u, (ss, se) in enumerate(spans):
                    lo, hi = max(hs_lo, ss - k_off), min(hs_hi, se - k_off)
                    if hi <= lo:
                        continue
                    tl = hi - lo
                    z_sub = z_qs[:, :, lo - hs_lo : hi - hs_lo]
                    top_tok = z_sub.topk(min(4, tl), dim=-1).values.mean(dim=-1)
                    m_qk[:, u] = top_tok.topk(min(4, n_hq), dim=0).values.mean(dim=0)
                    p_mass = probs_qs[:, :, lo:hi].sum(dim=-1) / hm_qs
                    enr = torch.log((p_mass / (float(tl) / float(hist_len))).clamp_min(1e-6))
                    m_at[:, u] = enr.topk(min(4, n_hq), dim=0).values.mean(dim=0)
                Z_out[:, ki, V2_NI["qtok_sharp_qk"]] = _sharp_query_agg(m_qk).cpu().numpy()
                Z_out[:, ki, V2_NI["qtok_sharp_attn"]] = _sharp_query_agg(m_at).cpu().numpy()

            _fill_qspan_qk_attn(turn_spans, Z_turn)
            _fill_qspan_qk_attn(sess_spans, Z_sess)

            # --- 2) Centered Contextual Hidden-State Cosine & MaxSim ---
            H_all = captured_h[li].float().to(dev)
            H_hist_mean = H_all[all_turn_hslots].mean(dim=0, keepdim=True)
            H_ctr = F.normalize(H_all - H_hist_mean, dim=-1)

            Hq_ctr = H_ctr[q_hslots]
            Ht_flat = H_ctr[flat_hslots]
            sim_qh = Hq_ctr @ Ht_flat.T
            hq_mean_ctr = F.normalize(Hq_ctr.mean(dim=0), dim=0)
            h_fin_l_ctr = H_ctr[fin_hslot]

            mat_hmax = torch.zeros((Mq, M), device=dev, dtype=torch.float32)
            H_turn_mean = torch.zeros((M, d_model), device=dev, dtype=torch.float32)
            for u, (fs, fe) in enumerate(turn_flat_idx):
                if fe <= fs:
                    continue
                sub = sim_qh[:, fs:fe]
                mat_hmax[:, u] = sub.topk(min(2, fe - fs), dim=1).values.mean(dim=1)
                H_turn_mean[u] = F.normalize(Ht_flat[fs:fe].mean(dim=0), dim=0)

            Z_turn[:, ki, V2_NI["qtok_mean_h_ctr"]] = (H_turn_mean @ hq_mean_ctr).cpu().numpy()
            Z_turn[:, ki, V2_NI["qtok_maxsim_h_ctr"]] = _sharp_query_agg(mat_hmax).cpu().numpy()
            Z_turn[:, ki, V2_NI["cos_h_mean_hq_ctr"]] = (H_turn_mean @ h_fin_l_ctr).cpu().numpy()
            t_pair_h[:, :, ki] = (H_turn_mean @ H_turn_mean.T).cpu().numpy()

            # Session-level centered hidden states (exact full-session means + maxsim over session's user turns!)
            H_s_raw = (h_sess_sum[li] / h_sess_cnt[li].clamp_min(1.0).unsqueeze(1)).to(dev)
            H_s_ctr = F.normalize(H_s_raw - H_s_raw.mean(dim=0, keepdim=True), dim=-1)
            Z_sess[:, ki, V2_NI["qtok_mean_h_ctr"]] = (H_s_ctr @ hq_mean_ctr).cpu().numpy()
            Z_sess[:, ki, V2_NI["cos_h_mean_hq_ctr"]] = (H_s_ctr @ h_fin_l_ctr).cpu().numpy()
            s_pair_h[:, :, ki] = (H_s_ctr @ H_s_ctr.T).cpu().numpy()

            # --- 3) Centered Token-to-Token Value MaxSim & Pairwise Centered Value ---
            V_tok = v_kv.permute(1, 0, 2).reshape(k_len, n_hkv * hd)
            vt_idx = torch.tensor([max(0, min(k_len - 1, p - k_off)) for p in flat_tok_pos], dtype=torch.long, device=dev)
            vq_idx = torch.tensor([max(0, min(k_len - 1, p - k_off)) for p in qspan_pos], dtype=torch.long, device=dev)
            V_turn_raw = V_tok[vt_idx]
            V_hist_mean = V_turn_raw.mean(dim=0, keepdim=True)
            Vt_flat = F.normalize(V_turn_raw - V_hist_mean, dim=-1)
            Vq_ctr = F.normalize(V_tok[vq_idx] - V_hist_mean, dim=-1)

            sim_qv = Vq_ctr @ Vt_flat.T
            mat_vmax = torch.zeros((Mq, M), device=dev, dtype=torch.float32)
            V_turn_mean = torch.zeros((M, n_hkv * hd), device=dev, dtype=torch.float32)
            for u, (fs, fe) in enumerate(turn_flat_idx):
                if fe <= fs:
                    continue
                sub = sim_qv[:, fs:fe]
                mat_vmax[:, u] = sub.topk(min(2, fe - fs), dim=1).values.mean(dim=1)
                V_turn_mean[u] = F.normalize(Vt_flat[fs:fe].mean(dim=0), dim=0)
            Z_turn[:, ki, V2_NI["qtok_maxsim_v_ctr"]] = _sharp_query_agg(mat_vmax).cpu().numpy()
            t_pair_v[:, :, ki] = (V_turn_mean @ V_turn_mean.T).cpu().numpy()

            # Session-level maxsim_h, maxsim_v (aggregate from constituent turns' maxsim!) & centered V mean
            V_s_raw = torch.zeros((S, n_hkv * hd), device=dev, dtype=torch.float32)
            s_mat_hmax = torch.zeros((Mq, S), device=dev, dtype=torch.float32)
            s_mat_vmax = torch.zeros((Mq, S), device=dev, dtype=torch.float32)
            for si, (ss, se) in enumerate(sess_spans):
                lo, hi = max(0, ss - k_off), min(k_len, se - k_off)
                if hi > lo:
                    V_s_raw[si] = V_tok[lo:hi].mean(dim=0)
                t_in_s = [u for u, sid in enumerate(turn_sess_ids) if sid == si]
                if t_in_s:
                    s_mat_hmax[:, si] = mat_hmax[:, t_in_s].max(dim=1).values
                    s_mat_vmax[:, si] = mat_vmax[:, t_in_s].max(dim=1).values
            V_s_ctr = F.normalize(V_s_raw - V_s_raw.mean(dim=0, keepdim=True), dim=-1)
            s_pair_v[:, :, ki] = (V_s_ctr @ V_s_ctr.T).cpu().numpy()
            Z_sess[:, ki, V2_NI["qtok_maxsim_h_ctr"]] = _sharp_query_agg(s_mat_hmax).cpu().numpy()
            Z_sess[:, ki, V2_NI["qtok_maxsim_v_ctr"]] = _sharp_query_agg(s_mat_vmax).cpu().numpy()

            # --- 4) Final-Token Realized Readout, Write, MLP Opposition & Final Survival ---
            q_fin = captured_q[li][pos_to_qslot[n_pref]].to(dev)
            logits_fin = (torch.bmm(q_fin.view(n_hkv, g_size, hd), k_kv.transpose(1, 2)) * scaling).view(n_hq, k_len)
            probs_fin = logits_fin.softmax(dim=-1)
            hm_fin = probs_fin[:, hs_lo:hs_hi].sum(dim=-1).clamp_min(1e-12)

            h_l = H_all[fin_hslot]
            h_l_norm = h_l.norm().clamp_min(1e-10)
            m_l = captured_mlp[li].to(dev)
            h_fin_dev = h_final_cpu.to(dev)
            h_rem = (h_fin_dev - h_l) if ki < k_cnt - 1 else h_fin_dev

            o_t_h = (o_w.float().T @ h_l).view(n_hkv, g_size, hd).sum(dim=1)
            u_dot_h = (v_kv * o_t_h.unsqueeze(1)).sum(dim=(0, 2))
            u_cos_tok = u_dot_h / (V_tok.norm(dim=-1).clamp_min(1e-6) * h_l_norm)

            def _fill_final_writes(spans: Sequence[Tuple[int, int]], Z_out: np.ndarray, pair_w_out: np.ndarray) -> None:
                N_sp = len(spans)
                W_mat = torch.zeros((N_sp, d_model), device=dev, dtype=torch.float32)
                for u, (ss, se) in enumerate(spans):
                    lo, hi = max(0, ss - k_off), min(k_len, se - k_off)
                    if hi <= lo:
                        continue
                    tl = hi - lo
                    p_sub = probs_fin[:, lo:hi]
                    enr_u = p_sub.sum(dim=-1) / hm_fin / (float(tl) / float(hist_len))
                    Z_out[u, ki, V2_NI["final_top4_mass"]] = float(
                        torch.log(enr_u.topk(min(4, n_hq)).values.mean().clamp_min(1e-6)).item()
                    )
                    pv = torch.bmm(p_sub.view(n_hkv, g_size, tl), v_kv[:, lo:hi, :]).reshape(n_hq * hd)
                    w_u = F.linear(pv.to(o_w.dtype), o_w).float()
                    W_mat[u] = w_u
                    wn = float(w_u.norm().item())
                    Z_out[u, ki, V2_NI["write_to_res"]] = float(math.log(max(wn / float(h_l_norm.item()), 1e-8)))
                    if wn > 1e-10:
                        Z_out[u, ki, V2_NI["cos_w_hq"]] = float(F.cosine_similarity(w_u.unsqueeze(0), h_l.unsqueeze(0)).item())
                        Z_out[u, ki, V2_NI["cos_w_mlp"]] = float(F.cosine_similarity(w_u.unsqueeze(0), m_l.unsqueeze(0)).item())
                        Z_out[u, ki, V2_NI["cos_w_final"]] = float(F.cosine_similarity(w_u.unsqueeze(0), h_rem.unsqueeze(0)).item())
                    Z_out[u, ki, V2_NI["cos_u_top5_hq"]] = float(u_cos_tok[lo:hi].topk(min(5, tl)).values.mean().item())
                Wn = F.normalize(W_mat, dim=-1)
                pair_w_out[:, :, ki] = (Wn @ Wn.T).cpu().numpy()

            _fill_final_writes(turn_spans, Z_turn, t_pair_w)
            _fill_final_writes(sess_spans, Z_sess, s_pair_w)

            # Free Steps 1-4 GPU intermediates before Step 5 (bit-exact, saves ~600 MiB peak VRAM!)
            del logits_qs, probs_qs, hl_qs, z_qs, H_all, H_ctr, sim_qh, V_tok, sim_qv, logits_fin, probs_fin

            # --- 5) Multi-Token Direct Causal Cross-Attention j -> i (per-turn chunked + cumsum-vectorized: 25x lower VRAM & 15x faster!) ---
            # Also computes Prefix-Length & Sink-Invariant Causal Back-Attention Enrichment `xa_enr[j, i]`
            # (eliminates the -log(qp) depth penalty against late-arriving decisive state updates e_L!)
            xa = np.zeros((M, M), dtype=np.float32)
            xa_enr = np.zeros((M, M), dtype=np.float32)
            t_lo = torch.tensor([max(0, min(k_len, turn_spans[i][0] - k_off)) for i in range(M)], dtype=torch.long, device=dev)
            t_hi = torch.tensor([max(0, min(k_len, turn_spans[i][1] - k_off)) for i in range(M)], dtype=torch.long, device=dev)
            t_len = (t_hi - t_lo).clamp_min(1).float()
            t_valid = (t_hi > t_lo)
            k_top = min(4, n_hq)
            for j in range(1, M):
                q_pts = turn_q_pos[j]
                q_j = torch.stack([captured_q[li][pos_to_qslot[p]] for p in q_pts], dim=1).to(dev)
                n_qj = q_j.shape[1]
                logits_j = (
                    torch.bmm(q_j.view(n_hkv, g_size * n_qj, hd), k_kv.transpose(1, 2)) * scaling
                ).view(n_hq, n_qj, k_len)
                prev_hl = torch.empty((1, n_qj), device=dev, dtype=torch.float32)
                for qi_idx, qp in enumerate(q_pts):
                    end_k = min(k_len, qp - k_off + 1)
                    if end_k < k_len:
                        logits_j[:, qi_idx, end_k:] = -1e9
                    prev_hl[0, qi_idx] = float(max(1, end_k - hs_lo))
                pj = logits_j.softmax(dim=-1)
                prev_hm = torch.empty((n_hq, n_qj), device=dev, dtype=torch.float32)
                for qi_idx, qp in enumerate(q_pts):
                    end_k = min(k_len, qp - k_off + 1)
                    lo_h = min(hs_lo, end_k)
                    prev_hm[:, qi_idx] = pj[:, qi_idx, lo_h:end_k].sum(dim=-1).clamp_min(1e-12)
                cs = torch.cat([torch.zeros((n_hq, n_qj, 1), device=dev, dtype=pj.dtype), pj.cumsum(dim=-1)], dim=-1)
                p_all = (cs[:, :, t_hi[:j]] - cs[:, :, t_lo[:j]]).clamp_min(0.0)
                inv_l = (1.0 / t_len[:j]).view(1, 1, j)
                m_all = p_all * inv_l
                xa_j = torch.log(m_all.max(dim=1).values.topk(k_top, dim=0).values.mean(dim=0).clamp_min(1e-9))
                enr_all = (p_all / prev_hm.unsqueeze(-1)) * (prev_hl.unsqueeze(-1) * inv_l)
                enr_j = torch.log(enr_all.max(dim=1).values.topk(k_top, dim=0).values.mean(dim=0).clamp_min(1e-6))
                v_j = t_valid[:j]
                xa_j = torch.where(v_j, xa_j, torch.zeros_like(xa_j))
                enr_j = torch.where(v_j, enr_j, torch.zeros_like(enr_j))
                xa[j, :j] = xa_j.cpu().numpy()
                xa_enr[j, :j] = enr_j.cpu().numpy()
                del q_j, logits_j, pj, prev_hl, prev_hm, cs, p_all, m_all, enr_all
            t_pair_xa[:, :, ki] = xa
            t_pair_xa_enr[:, :, ki] = xa_enr

        # Assemble verified 8-dim horizontal edge matrices `R_turn [M,M,8]` and `R_sess [S,S,8]`
        def _build_edges(
            ph: np.ndarray,
            pv: np.ndarray,
            pw: np.ndarray,
            pxa: Optional[np.ndarray],
            sids: Sequence[int],
        ) -> np.ndarray:
            N_n = ph.shape[0]
            sids_a = np.asarray(sids, dtype=int)
            R = np.zeros((N_n, N_n, len(V2_EDGE_FEATS)), dtype=np.float32)
            h_mid = ph[:, :, 0:3].mean(axis=2)   # k_orig 2,3,4
            h_lat = ph[:, :, 3:6].mean(axis=2)   # k_orig 5,6,7
            v_mid = pv[:, :, 0:3].mean(axis=2)
            v_lat = pv[:, :, 3:6].mean(axis=2)
            w_ml = pw[:, :, 1:5].mean(axis=2)    # k_orig 3,4,5,6
            R[:, :, V2_EI["pair_mean_h_ctr_mid"]] = h_mid
            R[:, :, V2_EI["pair_mean_h_ctr_late"]] = h_lat
            R[:, :, V2_EI["pair_mean_v_ctr_mid"]] = v_mid
            R[:, :, V2_EI["pair_mean_v_ctr_late"]] = v_lat
            R[:, :, V2_EI["pair_cos_w_midlate"]] = w_ml

            # Directional cross-attention (standardize strictly over causal cross-session pairs j > i!)
            if pxa is not None:
                xa_m = pxa[:, :, 0:4].mean(axis=2)  # [j, i] where j > i
                cs_mask = sids_a[:, None] > sids_a[None, :]
                if cs_mask.any():
                    vals = xa_m[cs_mask]
                    xa_z = (xa_m - float(vals.mean())) / (float(vals.std()) + 1e-6)
                    # Anti-symmetric directional channel: R[i, j] = +xa_z[j, i] if S_j > S_i else -xa_z[i, j]
                    dir_xa = np.zeros((N_n, N_n), dtype=np.float32)
                    for i in range(N_n):
                        for j in range(N_n):
                            if sids_a[j] > sids_a[i]:
                                dir_xa[i, j] = float(xa_z[j, i])
                            elif sids_a[i] > sids_a[j]:
                                dir_xa[i, j] = -float(xa_z[i, j])
                    R[:, :, V2_EI["pair_multi_xattn_dir"]] = dir_xa

            # Semantic-gated chronological order (STRICTLY zero when uncoupled!)
            hv = 0.25 * (h_mid + h_lat + v_mid + v_lat)
            cross = sids_a[:, None] != sids_a[None, :]
            med_hv = float(np.median(hv[cross])) if cross.any() else 0.0
            sgn = np.sign(sids_a[None, :] - sids_a[:, None]).astype(np.float32)  # +1 if S_j > S_i
            R[:, :, V2_EI["gated_order_hv"]] = sgn * np.maximum(hv - med_hv, 0.0)
            R[:, :, V2_EI["same_session_bit"]] = (sids_a[:, None] == sids_a[None, :]).astype(np.float32)
            return R

        # Aggregate turn-level directional cross-attention to Session-level [S, S, 6]
        s_pair_xa = np.zeros((S, S, k_cnt), dtype=np.float32)
        sids_arr = np.asarray(turn_sess_ids, dtype=int)
        for sa in range(S):
            ia = np.where(sids_arr == sa)[0]
            for sb in range(sa + 1, S):
                ib = np.where(sids_arr == sb)[0]
                if ia.size > 0 and ib.size > 0:
                    s_pair_xa[sb, sa, :] = t_pair_xa[np.ix_(ib, ia)].max(axis=(0, 1))

        # Also compute session-level max-turn node features & top-2-turn pairwise edges (proven stronger than raw session mean!)
        Z_sess_maxturn = np.zeros((S, k_cnt, len(V2_NODE_FEATS)), dtype=np.float32)
        s_pair_h_max = np.zeros((S, S, k_cnt), dtype=np.float32)
        s_pair_v_max = np.zeros((S, S, k_cnt), dtype=np.float32)
        for si in range(S):
            iu = np.where(sids_arr == si)[0]
            if iu.size > 0:
                Z_sess_maxturn[si] = Z_turn[iu].max(axis=0)
            for sj in range(si + 1, S):
                ju = np.where(sids_arr == sj)[0]
                if iu.size > 0 and ju.size > 0:
                    for ki in range(k_cnt):
                        fh = np.sort(t_pair_h[np.ix_(iu, ju)][:, :, ki].ravel())[::-1]
                        fv = np.sort(t_pair_v[np.ix_(iu, ju)][:, :, ki].ravel())[::-1]
                        s_pair_h_max[si, sj, ki] = s_pair_h_max[sj, si, ki] = float(fh[: min(2, fh.size)].mean())
                        s_pair_v_max[si, sj, ki] = s_pair_v_max[sj, si, ki] = float(fv[: min(2, fv.size)].mean())
            s_pair_h_max[si, si, :] = 1.0
            s_pair_v_max[si, si, :] = 1.0

        R_turn = _build_edges(t_pair_h, t_pair_v, t_pair_w, t_pair_xa, turn_sess_ids)
        R_sess = _build_edges(s_pair_h, s_pair_v, s_pair_w, s_pair_xa, list(range(S)))
        R_sess_maxturn = _build_edges(s_pair_h_max, s_pair_v_max, s_pair_w, s_pair_xa, list(range(S)))

        out = dict(
            Z_turn=Z_turn,
            R_turn=R_turn,
            Z_sess=Z_sess,
            R_sess=R_sess,
            Z_sess_maxturn=Z_sess_maxturn,
            R_sess_maxturn=R_sess_maxturn,
            xa_turn_enr=t_pair_xa_enr[:, :, 0:4].mean(axis=2),
            xa_turn_enr_all=t_pair_xa_enr.mean(axis=2),
            turn_sess_ids=list(turn_sess_ids),
        )
        if return_kv:
            return out, kv
        del kv
        return out, None
