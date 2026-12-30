#!/usr/bin/env python3
"""First-Principles Pure Transformer Mechanism Discovery Probe on Deconfounded STALE (ZERO Trained Weights!).

Measures raw physical Transformer quantities across all 8 depth checkpoints (k = 0..7) at BOTH
Session-level (K=5, uniform 10% slot pairs, length-matched) AND User-Turn-level (~18 turns/ctx)
under THREE matched conditions on `dev40` (`20 T1 + 20 T2`, IPA primary `dim3_query`):
  1. `STALE (Real Query q)`        : Old, New, Distractors
  2. `Valid-Control (Real Query q)`: Valid-Old (EXACT same text/slot/length!), Distractors
  3. `Query-Swap (Unrelated q')`   : EXACT SAME STALE history H with an unrelated query q'!
     -> THE ULTIMATE LITMUS TEST: any genuine query-coupled mechanism MUST satisfy
        AUC(Real q) >> AUC(Swap q') ~ 50%; anything high under Swap q' is exposed as a style artifact!

Four Physical Signal Families Measured (Zero Trained Parameters):
  Family A — Pre-Softmax vs Post-Softmax & Query-Content-Span vs Final-Token Retrieval:
    1. `final_qk_z_mean`      : Final-token pre-softmax Q.K z-score mean over span
    2. `final_qk_z_top5_h4`   : Final-token pre-softmax Q.K top-5 tokens x top-4 retrieval heads!
    3. `final_attn_enrich`    : Final-token post-softmax attention enrichment (HistoFlow)
    4. `final_top4head_mass`  : Final-token post-softmax mass of top-4 sharpest heads
    5. `qspan_qk_z_top5_h4`   : QUERY-CONTENT TOKENS pre-softmax Q.K top-5 x top-4 heads!
    6. `qspan_attn_enrich`    : QUERY-CONTENT TOKENS post-softmax attention enrichment!
  Family B — Realized Residual Write vs Unweighted RoPE-Free Latent Value/Hidden Alignment:
    7. `write_to_res`         : Realized residual write norm log(||w_i|| / ||h_q||)
    8. `cos_w_hq`             : Realized write cosine with query residual h_q
    9. `cos_w_mlp`            : Realized write cosine with MLP output m_q
   10. `cos_w_final`          : Realized write cosine with forward residual (h_L - h_k)
   11. `cos_u_mean_hq`        : Unweighted RoPE-free mean value cos(u_i, h_q)
   12. `cos_u_top5_hq`        : Unweighted RoPE-free top-5 token value peak cos(u_t, h_q)
   13. `cos_h_mean_hq`        : Layer-k contextual residual hidden state cos(h_i, h_q) (RoPE-free!)
   14. `cos_h_mean_qspan`     : Layer-k hidden state cos(h_i, mean(h_{query_span})) (RoPE-free!)
  Family C — Horizontal Memory-Memory Coupling (Does the model link Old <-> New internally?):
   15. `pair_cos_u_mean`      : Pairwise RoPE-free value cosine cos(u_i, u_j)
   16. `pair_cos_h_mean`      : Pairwise layer-k contextual hidden cosine cos(h_i, h_j)
   17. `pair_cos_w`           : Pairwise query-conditioned write cosine cos(w_i, w_j)
   18. `pair_cross_attn`      : Direct causal attention from later span j -> earlier span i
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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
    build_deconfounded_windows,
    load_stale_items,
    render_stale_granular_spans,
    split_stale_items,
)

NODE_SIGNAL_NAMES: Tuple[str, ...] = (
    "final_qk_z_mean",
    "final_qk_z_top5_h4",
    "final_attn_enrich",
    "final_top4head_mass",
    "qspan_qk_z_top5_h4",
    "qspan_attn_enrich",
    "write_to_res",
    "cos_w_hq",
    "cos_w_mlp",
    "cos_w_final",
    "cos_u_mean_hq",
    "cos_u_top5_hq",
    "cos_h_mean_hq",
    "cos_h_mean_qspan",
)

PAIR_SIGNAL_NAMES: Tuple[str, ...] = (
    "pair_cos_u_mean",
    "pair_cos_h_mean",
    "pair_cos_w",
    "pair_cross_attn",
)


class PureMechanismProbe:
    """Single-prefill chunked physical probe capturing ALL 14 vertical + 4 horizontal signals at 8 depths."""

    def __init__(self, model: torch.nn.Module, n_depth: int = 8) -> None:
        self.model = model.eval()
        self.device = model.get_input_embeddings().weight.device
        self.layers = _get_decoder_layers(model)
        self.n_layers = len(self.layers)
        self.checkpoints = select_depth_checkpoints(self.n_layers, n_points=n_depth)

    @torch.inference_mode()
    def probe_view(
        self,
        input_ids: List[int],
        sess_spans: Sequence[Tuple[int, int]],
        turn_spans: Sequence[Tuple[int, int]],
        query_span: Tuple[int, int],
        prefill_chunk: int = 1024,
    ) -> Dict[str, Any]:
        seq_len = len(input_ids)
        n_pref = seq_len - 1
        k_cnt = len(self.checkpoints)
        hist_s = sess_spans[0][0]
        hist_e = sess_spans[-1][1]

        # Query content token indices (subsample up to 24 evenly spaced tokens inside query_span for speed)
        qs, qe = max(hist_e, query_span[0]), min(n_pref, max(query_span[0] + 1, query_span[1]))
        if qe - qs <= 24:
            qspan_pos = list(range(qs, qe))
        else:
            qspan_pos = [int(round(x)) for x in np.linspace(qs, qe - 1, 24)]
        # Representative end token of each session + each turn (for direct cross-attention j -> i)
        sess_rep = [max(0, min(seq_len - 2, e - 1)) for _, e in sess_spans]
        turn_rep = [max(0, min(seq_len - 2, e - 1)) for _, e in turn_spans]
        # Deduplicated positions to capture Q at
        need_q_set = sorted(set(qspan_pos + sess_rep + turn_rep + [n_pref]))
        pos_to_qslot = {p: idx for idx, p in enumerate(need_q_set)}

        captured_q: Dict[int, Dict[int, torch.Tensor]] = {li: {} for li in self.checkpoints}
        captured_mlp: Dict[int, torch.Tensor] = {}
        captured_res_last: Dict[int, torch.Tensor] = {}
        # Accumulate pooled layer hidden states `h` per span on CPU during chunked prefill (0 extra GPU VRAM!)
        d_model = int(self.model.config.hidden_size)
        h_sess_sum = {li: torch.zeros((len(sess_spans), d_model), dtype=torch.float32) for li in self.checkpoints}
        h_sess_cnt = {li: torch.zeros(len(sess_spans), dtype=torch.float32) for li in self.checkpoints}
        h_turn_sum = {li: torch.zeros((len(turn_spans), d_model), dtype=torch.float32) for li in self.checkpoints}
        h_turn_cnt = {li: torch.zeros(len(turn_spans), dtype=torch.float32) for li in self.checkpoints}
        h_qspan_sum = {li: torch.zeros(d_model, dtype=torch.float32) for li in self.checkpoints}
        h_qspan_cnt = {li: 0.0 for li in self.checkpoints}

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
                    hits = [(pos_to_qslot[p], p - cs) for p in need_q_set if cs <= p < ce]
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
                    q = q.transpose(1, 2)  # [1, H_q, n_hit, hd]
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
                    t = out[0] if isinstance(out, tuple) else out  # [1, Lc, D]
                    t0 = t[0].detach().float()
                    if cs <= n_pref < ce:
                        captured_res_last[idx] = t0[n_pref - cs].cpu()
                    # Pool query span hidden state
                    o_s, o_e = max(cs, qs), min(ce, qe)
                    if o_e > o_s:
                        h_qspan_sum[idx] += t0[o_s - cs : o_e - cs].sum(dim=0).cpu()
                        h_qspan_cnt[idx] += float(o_e - o_s)
                    # Pool session spans
                    for si, (ss, se) in enumerate(sess_spans):
                        os_, oe_ = max(cs, ss), min(ce, se)
                        if oe_ > os_:
                            h_sess_sum[idx][si] += t0[os_ - cs : oe_ - cs].sum(dim=0).cpu()
                            h_sess_cnt[idx][si] += float(oe_ - os_)
                    # Pool user turn spans
                    for ti, (ts, te) in enumerate(turn_spans):
                        os_, oe_ = max(cs, ts), min(ce, te)
                        if oe_ > os_:
                            h_turn_sum[idx][ti] += t0[os_ - cs : oe_ - cs].sum(dim=0).cpu()
                            h_turn_cnt[idx][ti] += float(oe_ - os_)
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

        h_final_cpu = captured_res_last[self.checkpoints[-1]]
        n_node_f = len(NODE_SIGNAL_NAMES)
        n_pair_f = len(PAIR_SIGNAL_NAMES)
        sess_node = np.zeros((len(sess_spans), k_cnt, n_node_f), dtype=np.float32)
        turn_node = np.zeros((len(turn_spans), k_cnt, n_node_f), dtype=np.float32)
        sess_pair = np.zeros((len(sess_spans), len(sess_spans), k_cnt, n_pair_f), dtype=np.float32)
        turn_pair = np.zeros((len(turn_spans), len(turn_spans), k_cnt, n_pair_f), dtype=np.float32)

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

            h_l = captured_res_last[li].to(dev)
            m_l = captured_mlp[li].to(dev)
            h_l_norm = h_l.norm().clamp_min(1e-10)
            h_fin_dev = h_final_cpu.to(dev)
            h_rem = (h_fin_dev - h_l) if ki < k_cnt - 1 else h_fin_dev
            h_qs_mean = (h_qspan_sum[li] / max(1.0, h_qspan_cnt[li])).to(dev)

            # 1) Final-token logits & probs [H_q, k_len]
            q_fin = captured_q[li][pos_to_qslot[n_pref]].to(dev)  # [H_q, hd]
            logits_fin = (torch.bmm(q_fin.view(n_hkv, g_size, hd), k_kv.transpose(1, 2)) * scaling).view(n_hq, k_len)
            p_fin = F.softmax(logits_fin, dim=-1)

            # Per-head z-scored pre-softmax logits across history range [hs_w, he_w)
            hs_w, he_w = max(0, hist_s - k_off), min(k_len, hist_e - k_off)
            hl_fin = logits_fin[:, hs_w:he_w]
            z_fin = (logits_fin - hl_fin.mean(dim=-1, keepdim=True)) / hl_fin.std(dim=-1, keepdim=True).clamp_min(1e-5)

            # 2) Query-content-span logits & probs averaged over qspan_pos
            q_sp_mat = torch.stack([captured_q[li][pos_to_qslot[p]] for p in qspan_pos], dim=1).to(dev)  # [H_q, Q, hd]
            n_qsp = q_sp_mat.shape[1]
            lg_qsp = (torch.bmm(q_sp_mat.view(n_hkv, g_size * n_qsp, hd), k_kv.transpose(1, 2)) * scaling).view(n_hq, n_qsp, k_len)
            col = torch.arange(k_off, seq_len, device=dev)[None, :]
            qp_t = torch.tensor(qspan_pos, device=dev, dtype=torch.long)[:, None]
            lg_qsp = lg_qsp.masked_fill(~(col <= qp_t).unsqueeze(0), float("-inf"))
            p_qsp = F.softmax(lg_qsp, dim=-1).mean(dim=1)  # [H_q, k_len]
            # Pre-softmax z-score of query-content tokens on history (take max over query tokens per head & hist token!)
            lg_qsp_h = lg_qsp[:, :, hs_w:he_w]  # [H_q, Q, L_hist]
            z_qsp_h = (lg_qsp_h - lg_qsp_h.mean(dim=-1, keepdim=True)) / lg_qsp_h.std(dim=-1, keepdim=True).clamp_min(1e-5)
            z_qsp_peak = z_qsp_h.max(dim=1).values  # [H_q, L_hist] — strongest match from ANY query content token!

            # 3) Exact token-level RoPE-free value alignment `cos(W_o v_t, h_q)` over history via W_o^T h_q!
            # Compute exact u_t = W_o (rep(v_t)) on history slice in bf16 -> fp32 norms + cosines (~1.5 ms!)
            v_hist_rep = v_kv[:, hs_w:he_w, :].repeat_interleave(g_size, dim=0) if g_size > 1 else v_kv[:, hs_w:he_w, :]
            u_hist = F.linear(v_hist_rep.permute(1, 0, 2).reshape(he_w - hs_w, n_hq * hd).to(o_w.dtype), o_w).float()  # [L_hist, D]
            cos_ut_hq = F.cosine_similarity(u_hist, h_l.unsqueeze(0).expand_as(u_hist), dim=-1)  # [L_hist]

            # Helper to populate node + pair tensors for a given granularity (`sess` or `turn`)
            def _eval_granularity(spans, rep_list, h_sum_t, h_cnt_t, node_out, pair_out):
                M = len(spans)
                lens = torch.tensor([max(1, e - s) for s, e in spans], device=dev, dtype=torch.float32)
                tot_l = lens.sum().clamp_min(1.0)

                # Attention masses from final token and from query-content tokens
                ev_hm_fin = torch.stack([p_fin[:, max(0, s - k_off) : min(k_len, e - k_off)].sum(-1) for s, e in spans], dim=0)  # [M, H_q]
                ev_m_fin = ev_hm_fin.mean(dim=1).clamp_min(1e-12)
                fin_enrich = torch.log(((ev_m_fin / lens) / (ev_m_fin.sum().clamp_min(1e-12) / tot_l)).clamp_min(1e-8))
                fin_top4 = ev_hm_fin.topk(min(4, n_hq), dim=1).values.mean(dim=1)

                ev_hm_qsp = torch.stack([p_qsp[:, max(0, s - k_off) : min(k_len, e - k_off)].sum(-1) for s, e in spans], dim=0)
                ev_m_qsp = ev_hm_qsp.mean(dim=1).clamp_min(1e-12)
                qsp_enrich = torch.log(((ev_m_qsp / lens) / (ev_m_qsp.sum().clamp_min(1e-12) / tot_l)).clamp_min(1e-8))

                qk_zm_list, qk_t5_list, qsp_t5_list = [], [], []
                w_parts, u_means, u_t5_list = [], [], []
                for s, e in spans:
                    sw, ew = max(0, s - k_off), min(k_len, e - k_off)
                    rs = max(0, min(u_hist.size(0) - 1, sw - hs_w))
                    re_ = max(rs + 1, min(u_hist.size(0), ew - hs_w))
                    # Final token pre-softmax z-score
                    zf_sp = z_fin[:, sw:ew]  # [H_q, L]
                    qk_zm_list.append(zf_sp.mean())
                    k_tk = min(5, zf_sp.size(1))
                    t5_h = zf_sp.topk(k_tk, dim=-1).values.mean(dim=-1)  # [H_q]
                    qk_t5_list.append(t5_h.topk(min(4, n_hq)).values.mean())
                    # Query-content pre-softmax z-score peak
                    zq_sp = z_qsp_peak[:, rs:re_]  # [H_q, L]
                    t5_q = zq_sp.topk(min(5, zq_sp.size(1)), dim=-1).values.mean(dim=-1)
                    qsp_t5_list.append(t5_q.topk(min(4, n_hq)).values.mean())
                    # Residual write w_i and unweighted value u_i
                    p_g = p_fin[:, sw:ew].view(n_hkv, g_size, ew - sw)
                    w_parts.append(torch.bmm(p_g, v_kv[:, sw:ew, :]).reshape(n_hq * hd))
                    u_sp = u_hist[rs:re_]
                    u_means.append(u_sp.mean(dim=0))
                    c_sp = cos_ut_hq[rs:re_]
                    u_t5_list.append(c_sp.topk(min(5, c_sp.numel())).values.mean())

                w_proj = F.linear(torch.stack(w_parts, dim=0).to(o_w.dtype), o_w).float()  # [M, D]
                u_proj = torch.stack(u_means, dim=0)  # [M, D]
                h_proj = (h_sum_t / h_cnt_t.clamp_min(1.0).unsqueeze(1)).to(dev)  # [M, D]

                w_norm = w_proj.norm(dim=-1).clamp_min(1e-10)
                w2r = torch.log((w_norm / h_l_norm).clamp_min(1e-8))
                cw_hq = F.cosine_similarity(w_proj, h_l.unsqueeze(0).expand_as(w_proj), dim=-1)
                cw_mlp = F.cosine_similarity(w_proj, m_l.unsqueeze(0).expand_as(w_proj), dim=-1)
                cw_fin = F.cosine_similarity(w_proj, h_rem.unsqueeze(0).expand_as(w_proj), dim=-1)
                cu_hq = F.cosine_similarity(u_proj, h_l.unsqueeze(0).expand_as(u_proj), dim=-1)
                ch_hq = F.cosine_similarity(h_proj, h_l.unsqueeze(0).expand_as(h_proj), dim=-1)
                ch_qs = F.cosine_similarity(h_proj, h_qs_mean.unsqueeze(0).expand_as(h_proj), dim=-1)

                node_out[:, ki, :] = torch.stack(
                    (
                        torch.stack(qk_zm_list),
                        torch.stack(qk_t5_list),
                        fin_enrich,
                        fin_top4,
                        torch.stack(qsp_t5_list),
                        qsp_enrich,
                        w2r,
                        cw_hq,
                        cw_mlp,
                        cw_fin,
                        cu_hq,
                        torch.stack(u_t5_list),
                        ch_hq,
                        ch_qs,
                    ),
                    dim=-1,
                ).detach().cpu().numpy()

                # Pairwise horizontal matrices [M, M]
                un = F.normalize(u_proj, dim=-1)
                hn = F.normalize(h_proj, dim=-1)
                wn = F.normalize(w_proj, dim=-1)
                pair_out[:, :, ki, 0] = (un @ un.T).detach().cpu().numpy()
                pair_out[:, :, ki, 1] = (hn @ hn.T).detach().cpu().numpy()
                pair_out[:, :, ki, 2] = (wn @ wn.T).detach().cpu().numpy()

                # Direct cross-attention from later span rep_pos[j] -> earlier span i
                q_rep_m = torch.stack([captured_q[li][pos_to_qslot[p]] for p in rep_list], dim=1).to(dev)  # [H_q, M, hd]
                lg_rep = (torch.bmm(q_rep_m.view(n_hkv, g_size * M, hd), k_kv.transpose(1, 2)) * scaling).view(n_hq, M, k_len)
                rp_t = torch.tensor(rep_list, device=dev, dtype=torch.long)[:, None]
                lg_rep = lg_rep.masked_fill(~(col <= rp_t).unsqueeze(0), float("-inf"))
                p_rep = F.softmax(lg_rep, dim=-1).mean(dim=0)  # [M, k_len]
                c_att = torch.stack([p_rep[:, max(0, s - k_off) : min(k_len, e - k_off)].sum(-1) for s, e in spans], dim=1)  # [M_q, M_k]
                pair_out[:, :, ki, 3] = c_att.detach().cpu().numpy()

            _eval_granularity(sess_spans, sess_rep, h_sess_sum[li], h_sess_cnt[li], sess_node, sess_pair)
            _eval_granularity(turn_spans, turn_rep, h_turn_sum[li], h_turn_cnt[li], turn_node, turn_pair)
            del k_kv, v_kv, logits_fin, p_fin, lg_qsp, p_qsp, v_hist_rep, u_hist

        del kv
        return dict(sess_node=sess_node, turn_node=turn_node, sess_pair=sess_pair, turn_pair=turn_pair)


def analyze_and_print(model_name: str, recs: List[Dict[str, Any]], out_path: Path) -> None:
    print(f"\n==========================================================================================")
    print(f"   PURE FIRST-PRINCIPLES MECHANISM AUDIT: {model_name} (N={len(recs)} deconfounded IPA)")
    print(f"==========================================================================================")

    report: Dict[str, Any] = {"model": model_name, "n": len(recs), "session": {}, "turn": {}, "pairs": {}}

    for gran, node_k, pair_k in (("SESSION (K=5)", "sess_node", "sess_pair"), ("USER-TURN (~18 turns)", "turn_node", "turn_pair")):
        print(f"\n---------------- [{gran}] VERTICAL SIGNALS: REAL QUERY vs QUERY-SWAP LITMUS TEST ----------------")
        print("Signal               | BestK | New_Real vs New_Swap (PureGain) | Old_Real vs Old_Swap (PureGain) | OldvNew@BestK | StOld_v_ValOld")
        g_dict = {}
        for fi, fn in enumerate(NODE_SIGNAL_NAMES):
            # Evaluate at EVERY depth k=0..7, find best depth by PureGain on New or Old!
            depth_stats = []
            for k in range(8):
                yn_r, sn_r, yo_r = [], [], []
                yn_s, sn_s, yo_s = [], [], []
                s_old_st, s_new_st, s_old_va = [], [], []
                for r in recs:
                    io = r["pos_old"] if node_k == "sess_node" else r["views"]["stale"]["turn_idx_old"]
                    inew = r["pos_new"] if node_k == "sess_node" else r["views"]["stale"]["turn_idx_new"]
                    ar = r["views"]["stale"][node_k][:, k, fi]
                    asw = r["views"]["query_swap"][node_k][:, k, fi]
                    ava = r["views"]["valid_ctrl"][node_k][:, k, fi]
                    # Center within-context (zero cross-context scale bias!)
                    ar_c = ar - np.median(ar)
                    asw_c = asw - np.median(asw)
                    ava_c = ava - np.median(ava)
                    for i in range(len(ar)):
                        yn_r.append(1 if i == inew else 0); yo_r.append(1 if i == io else 0); sn_r.append(float(ar_c[i]))
                        yn_s.append(1 if i == inew else 0); yo_s.append(1 if i == io else 0); sn_s.append(float(asw_c[i]))
                    if io >= 0 and inew >= 0:
                        s_old_st.append(float(ar_c[io])); s_new_st.append(float(ar_c[inew]))
                    io_v = r["pos_old"] if node_k == "sess_node" else r["views"]["valid_ctrl"]["turn_idx_old"]
                    if io_v >= 0:
                        s_old_va.append(float(ava_c[io_v]))

                an_r = auroc(yn_r, sn_r) * 100.0
                an_s = auroc(yn_s, sn_s) * 100.0
                ao_r = auroc(yo_r, sn_r) * 100.0
                ao_s = auroc(yo_s, sn_s) * 100.0
                aon = auroc([1] * len(s_new_st) + [0] * len(s_old_st), s_new_st + s_old_st) * 100.0
                asv = auroc([1] * len(s_old_st) + [0] * len(s_old_va), s_old_st + s_old_va) * 100.0
                depth_stats.append(
                    dict(
                        k=k,
                        new_real=round(an_r, 1),
                        new_swap=round(an_s, 1),
                        new_gain=round(an_r - an_s, 1),
                        old_real=round(ao_r, 1),
                        old_swap=round(ao_s, 1),
                        old_gain=round(ao_r - ao_s, 1),
                        new_gt_old=round(aon, 1),
                        st_old_vs_val_old=round(asv, 1),
                    )
                )
            best = max(depth_stats, key=lambda d: max(abs(d["new_gain"]), abs(d["old_gain"])))
            g_dict[fn] = dict(best=best, by_depth=depth_stats)
            print(
                f"  {fn:20s} |  k={best['k']}  |  {best['new_real']:5.1f}% vs {best['new_swap']:5.1f}% ({best['new_gain']:+5.1f}) "
                f"|  {best['old_real']:5.1f}% vs {best['old_swap']:5.1f}% ({best['old_gain']:+5.1f}) "
                f"|     {best['new_gt_old']:5.1f}%    |     {best['st_old_vs_val_old']:5.1f}%"
            )
        report["session" if node_k == "sess_node" else "turn"] = g_dict

        # Horizontal Pairwise Memory-Memory Coupling Audit!
        print(f"\n---------------- [{gran}] HORIZONTAL PAIRWISE COUPLING: (Old, New) vs All Other Pairs ----------------")
        print("Pair Signal          | Real BestK: (Old,New) AUC (Top1Pair%) | Swap@SameK AUC | Depth Curve (k=0..7 Real AUC)")
        p_dict = {}
        for fi, fn in enumerate(PAIR_SIGNAL_NAMES):
            k_aucs_r, k_aucs_s, k_top1_r = [], [], []
            for k in range(8):
                yr, sr, ys, ss, t1 = [], [], [], [], []
                for r in recs:
                    io = r["pos_old"] if pair_k == "sess_pair" else r["views"]["stale"]["turn_idx_old"]
                    inew = r["pos_new"] if pair_k == "sess_pair" else r["views"]["stale"]["turn_idx_new"]
                    if io < 0 or inew < 0:
                        continue
                    Mr = r["views"]["stale"][pair_k][:, :, k, fi]
                    Ms = r["views"]["query_swap"][pair_k][:, :, k, fi]
                    M = Mr.shape[0]
                    tsids = r["views"]["stale"]["turn_sess_ids"] if pair_k == "turn_pair" else list(range(M))
                    # Evaluate over ALL cross-session pairs (i < j, sess(i) != sess(j))!
                    pairs_vals_r = []
                    for i in range(M):
                        for j in range(i + 1, M):
                            if tsids[i] == tsids[j]:
                                continue
                            # For cross_attn (asymmetric), use j -> i (later attending to earlier!)
                            vr = float(Mr[j, i]) if fn == "pair_cross_attn" else float(Mr[i, j])
                            vs = float(Ms[j, i]) if fn == "pair_cross_attn" else float(Ms[i, j])
                            is_on = 1 if (i == io and j == inew) else 0
                            yr.append(is_on); sr.append(vr)
                            ys.append(is_on); ss.append(vs)
                            pairs_vals_r.append((vr, is_on))
                    if pairs_vals_r:
                        best_p = max(pairs_vals_r, key=lambda x: x[0])
                        t1.append(float(best_p[1]))
                k_aucs_r.append(round(auroc(yr, sr) * 100.0, 1))
                k_aucs_s.append(round(auroc(ys, ss) * 100.0, 1))
                k_top1_r.append(round(float(np.mean(t1) * 100.0), 1))
            bk = int(np.argmax(k_aucs_r))
            p_dict[fn] = dict(best_k=bk, real_auc=k_aucs_r[bk], swap_auc=k_aucs_s[bk], top1_pair_pct=k_top1_r[bk], curve_real=k_aucs_r, curve_swap=k_aucs_s)
            curve_str = " ".join(f"{v:4.1f}" for v in k_aucs_r)
            print(f"  {fn:20s} |  k={bk}: {k_aucs_r[bk]:5.1f}% (Top1={k_top1_r[bk]:4.1f}%) |   {k_aucs_s[bk]:5.1f}%   | [{curve_str}]")
        report["pairs"][gran] = p_dict

    save(out_path, report)
    print(f"\nSaved Pure Mechanism Report -> {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--per-type-limit", type=int, default=20, help="20 T1 + 20 T2 = 40 deconfounded scenarios.")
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
    splits = split_stale_items(items, dev_per_type=40, seed=2026)
    t1 = [x for x in splits["dev"] if x.get("type") == "T1"][: args.per_type_limit]
    t2 = [x for x in splits["dev"] if x.get("type") == "T2"][: args.per_type_limit]
    cohort = []
    for a, b in zip(t1, t2):
        cohort.extend([a, b])

    stale_wins, valid_wins = build_deconfounded_windows(cohort, k_sessions=args.k_sessions, match_length=True, seed=2026)
    tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
    torch.manual_seed(2026)
    torch.set_float32_matmul_precision("highest")
    model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
    probe = PureMechanismProbe(model, n_depth=8)
    print(f"[PureMech] Loaded {args.model} ({probe.n_layers}L) checkpoints={probe.checkpoints} N={len(cohort)}", flush=True)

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
            pv = probe.probe_view(gp.tokens, gp.session_spans, u_spans, gp.query_span, prefill_chunk=args.prefill_chunk)
            pv["turn_sess_ids"] = t_sids
            pv["turn_idx_old"] = io_t
            pv["turn_idx_new"] = in_t
            views[vname] = pv

        recs.append(dict(uid=item["uid"], type=str(item.get("type", "unknown")), pos_old=ws.pos_old, pos_new=ws.pos_new, views=views))
        if idx == 0 or (idx + 1) % 10 == 0 or (idx + 1) == n:
            dt = time.time() - t0
            print(f"  [PureMech {args.model} {idx+1:2d}/{n}] elapsed={dt:.0f}s ({dt/(idx+1):.1f}s/item)", flush=True)
        if (idx + 1) % 15 == 0:
            gc.collect()
            torch.cuda.empty_cache()

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": args.model, "checkpoints": probe.checkpoints, "recs": recs}, args.out / "pure_mech_recs.pt")
    analyze_and_print(args.model, recs, args.out / "pure_mech_report.json")


if __name__ == "__main__":
    main()
