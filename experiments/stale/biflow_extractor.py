"""BiFlow Single-Prefill Vertical + Horizontal Relational Feature Extractor.

Extracts in ONE chunked prefill pass (zero extra forward passes, zero external embedders):
  1. Vertical Node Depth-Trajectories `Z_node` of shape `[M, 8, 12]` (100% NON-TEMPORAL!):
       [0..9]  Exact 10 non-temporal original HistoFlow features (bit-aligned with NativeTrajExtractor):
               attn_enrichment, attn_share_rel, head_focus, rope_low_contrast,
               write_share_rel, write_to_res, cos_w_res, cos_w_mlp, cos_w_prev, cos_w_final
       [10]    cos_u_res   : cos(u_i^k, h_l^k)  — RoPE-free, attention-independent latent relevance!
       [11]    cos_u_final : cos(u_i^k, h_rem^k) — latent value alignment with forward residual!
     where `u_i^k = W_o (mean_{t in S_i} v_t)` is the unweighted value content vector (100% RoPE-free).
  2. Horizontal Pairwise Relational Edge Matrix `R_edge` of shape `[M, M, 8]` (mid/late layers ONLY!):
       [0] cos_u_mid         : mean cos(u_i^k, u_j^k) over mid layers k in {2,3,4} (semantic topic coupling)
       [1] cos_u_late        : mean cos(u_i^k, u_j^k) over late layers k in {5,6,7}
       [2] cos_w_mid         : mean cos(w_i^k, w_j^k) over mid layers k in {2,3,4} (write competition)
       [3] cos_w_late        : mean cos(w_i^k, w_j^k) over late layers k in {5,6,7}
       [4] delta_write_late  : write_to_res_late[j] - write_to_res_late[i]
       [5] delta_latent_mid  : cos_u_res_mid[j] - cos_u_res_mid[i]
       [6] gated_order_u     : sign(j - i) * ReLU(cos_u_mid[i,j] - mean_offdiag(cos_u_mid))
       [7] gated_order_w     : sign(j - i) * ReLU(cos_w_late[i,j] - mean_offdiag(cos_w_late))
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

from extractor_traj import (
    _get_decoder_layers,
    _get_kv_tensors,
    _rotate_half,
    select_depth_checkpoints,
)

BIFLOW_NODE_FEATS: Tuple[str, ...] = (
    "attn_enrichment",
    "attn_share_rel",
    "head_focus",
    "rope_low_contrast",
    "write_share_rel",
    "write_to_res",
    "cos_w_res",
    "cos_w_mlp",
    "cos_w_prev",
    "cos_w_final",
    "cos_u_res",
    "cos_u_final",
)

BIFLOW_EDGE_FEATS: Tuple[str, ...] = (
    "cos_u_mid",
    "cos_u_late",
    "cos_w_mid",
    "cos_w_late",
    "delta_write_late",
    "delta_latent_mid",
    "gated_order_u",
    "gated_order_w",
)


class BiFlowRelExtractor:
    """Single-prefill chunked extractor for BiFlow vertical node trajectories + horizontal relational edges."""

    def __init__(self, model: nn.Module, *, n_depth: int = 8) -> None:
        self.model = model.eval()
        self.device = model.get_input_embeddings().weight.device
        self.layers = _get_decoder_layers(model)
        self.n_layers = len(self.layers)
        self.checkpoints = select_depth_checkpoints(self.n_layers, n_points=n_depth)

    @torch.inference_mode()
    def extract_multi_granularity(
        self,
        input_ids: List[int],
        span_groups: Dict[str, Sequence[Tuple[int, int]]],
        prefill_chunk: int = 1024,
        return_kv: bool = False,
    ) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Any]:
        """Run ONE single chunked prefill over `input_ids` and extract `(Z_node [M,8,12], R_edge [M,M,8])`
        for EVERY span group in `span_groups` simultaneously (e.g. BOTH `sessions` AND `user_turns` in 1 prefill!).
        """
        seq_len = len(input_ids)
        n_pref = seq_len - 1
        k_cnt = len(self.checkpoints)
        assert seq_len >= 4 and len(span_groups) >= 1

        # We ONLY need Q, MLP, Residual at the final prompt position `n_pref` (100% non-temporal — no per-event Q needed!)
        captured_q: Dict[int, torch.Tensor] = {}
        captured_mlp: Dict[int, torch.Tensor] = {}
        captured_res: Dict[int, torch.Tensor] = {}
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
                    if not (cs <= n_pref < ce):
                        return
                    rel = n_pref - cs
                    hs_sel = hs[:, rel : rel + 1, :]  # [1, 1, D]
                    hd = getattr(mod, "head_dim", None)
                    q = mod.q_proj(hs_sel)
                    if hd is None:
                        nh = getattr(mod, "num_heads", mod.config.num_attention_heads)
                        hd = q.shape[-1] // nh
                    n_hq = q.shape[-1] // hd
                    q = q.view(1, 1, n_hq, hd)
                    if hasattr(mod, "q_norm") and mod.q_norm is not None:
                        q = mod.q_norm(q)
                    q = q.transpose(1, 2)  # [1, H_q, 1, hd]
                    if pos_emb is not None:
                        cos, sin = pos_emb
                        c_s = cos[:, rel : rel + 1, :].unsqueeze(1)
                        s_s = sin[:, rel : rel + 1, :].unsqueeze(1)
                        q = (q * c_s) + (_rotate_half(q) * s_s)
                    captured_q[idx] = q[0, :, 0, :].detach().float().cpu()  # [H_q, hd]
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
                    if cs <= n_pref < ce:
                        t = out[0] if isinstance(out, tuple) else out
                        captured_res[idx] = t[0, n_pref - cs, :].detach().float().cpu()
                return _post

            handles.append(attn.register_forward_pre_hook(_mk_attn_pre(li, attn), with_kwargs=True))
            handles.append(layer.mlp.register_forward_hook(_mk_mlp_post(li)))
            handles.append(layer.register_forward_hook(_mk_layer_post(li)))

        toks = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        prefix_kv = None
        last_kv = None
        try:
            if not return_kv:
                for s in range(0, seq_len, prefill_chunk):
                    e = min(seq_len, s + prefill_chunk)
                    cur_win[0], cur_win[1] = s, e
                    out_p = self.model(
                        input_ids=toks[:, s:e],
                        past_key_values=prefix_kv,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    prefix_kv = out_p.past_key_values
                    del out_p
                last_kv = prefix_kv
            else:
                prefix, last = toks[:, :-1], toks[:, -1:]
                for s in range(0, n_pref, prefill_chunk):
                    e = min(n_pref, s + prefill_chunk)
                    cur_win[0], cur_win[1] = s, e
                    out_p = self.model(
                        input_ids=prefix[:, s:e],
                        past_key_values=prefix_kv,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    prefix_kv = out_p.past_key_values
                    del out_p
                cur_win[0], cur_win[1] = n_pref, seq_len
                out_l = self.model(
                    input_ids=last,
                    past_key_values=prefix_kv,
                    use_cache=True,
                    logits_to_keep=1,
                )
                last_kv = out_l.past_key_values
                del out_l
        finally:
            for h in handles:
                h.remove()

        attn_logit_softcapping = getattr(self.model.config, "attn_logit_softcapping", None)
        h_final_cpu = captured_res[self.checkpoints[-1]]

        # Prepare per-group storage
        clamped_groups: Dict[str, List[Tuple[int, int]]] = {}
        z_groups: Dict[str, torch.Tensor] = {}
        prev_writes: Dict[str, Optional[torch.Tensor]] = {}
        cos_u_hist: Dict[str, List[np.ndarray]] = {}
        cos_w_hist: Dict[str, List[np.ndarray]] = {}
        for gname, spans in span_groups.items():
            cb = [(max(0, min(seq_len - 2, int(s))), max(max(0, min(seq_len - 2, int(s))) + 1, min(seq_len - 1, int(e)))) for s, e in spans]
            clamped_groups[gname] = cb
            z_groups[gname] = torch.zeros((len(cb), k_cnt, 12), dtype=torch.float32)
            prev_writes[gname] = None
            cos_u_hist[gname] = []
            cos_w_hist[gname] = []

        for ki, li in enumerate(self.checkpoints):
            layer = self.layers[li]
            attn = layer.self_attn
            k_full, v_full = _get_kv_tensors(last_kv, li)
            dev = k_full.device
            n_hkv, k_len, hd = k_full.shape[1], k_full.shape[2], k_full.shape[3]
            k_off = seq_len - k_len

            q_last = captured_q[li].to(dev)  # [H_q, hd]
            n_hq = q_last.shape[0]
            g_size = max(1, n_hq // n_hkv)
            scaling = float(getattr(attn, "scaling", 1.0 / math.sqrt(float(hd))))

            k_kv = k_full[0].float()  # [H_kv, k_len, hd]
            v_kv = v_full[0].float()  # [H_kv, k_len, hd]

            # Exact final-query attention probabilities [H_q, k_len] via grouped GQA!
            q_grp = q_last.view(n_hkv, g_size, hd)
            logits = (torch.bmm(q_grp, k_kv.transpose(1, 2)) * scaling).view(n_hq, k_len)
            if attn_logit_softcapping:
                logits = float(attn_logit_softcapping) * torch.tanh(logits / float(attn_logit_softcapping))
            p_final = F.softmax(logits, dim=-1)  # [H_q, k_len]

            o_w = attn.o_proj.weight
            h_l = captured_res[li].to(dev)
            m_l = captured_mlp[li].to(dev)
            h_l_norm = h_l.norm().clamp_min(1e-10)
            h_fin_dev = h_final_cpu.to(dev)
            h_rem = (h_fin_dev - h_l) if ki < k_cnt - 1 else h_fin_dev
            half = hd // 2
            b1, b2 = half // 3, (2 * half) // 3

            for gname, span_bounds in clamped_groups.items():
                m_cnt = len(span_bounds)
                win_spans = []
                ev_lens_list = []
                for s_i, e_i in span_bounds:
                    sw = max(0, s_i - k_off)
                    ew = max(sw, min(k_len, e_i - k_off))
                    win_spans.append((sw, ew))
                    ev_lens_list.append(float(max(1, ew - sw)))
                ev_lens_w = torch.tensor(ev_lens_list, device=dev, dtype=torch.float32)
                total_hist_w = ev_lens_w.sum().clamp_min(1.0)

                # 1) Direct attention features (exact HistoFlow)
                ev_head_mass = torch.stack(
                    [p_final[:, sw:ew].sum(dim=-1) if ew > sw else torch.zeros(n_hq, device=dev) for sw, ew in win_spans],
                    dim=0,
                )  # [M, H_q]
                ev_mass = ev_head_mass.mean(dim=1).clamp_min(1e-12)
                ev_head_max = ev_head_mass.amax(dim=1)
                uniform_density = ev_mass.sum().clamp_min(1e-12) / total_hist_w

                attn_enrichment = torch.log(((ev_mass / ev_lens_w) / uniform_density).clamp_min(1e-8))
                attn_share_rel = torch.log((ev_mass / ev_mass.mean().clamp_min(1e-12)).clamp_min(1e-8))
                head_focus = torch.log1p((ev_head_max / ev_mass).clamp_min(0.0))

                # 2) RoPE spectral low-vs-mid contrast (exact 3-band uniform-mean K)
                k_ev_mean_kv = torch.stack(
                    [
                        k_kv[:, sw:ew, :].sum(dim=1) / max(1, ew - sw)
                        if ew > sw
                        else torch.zeros((n_hkv, hd), device=dev)
                        for sw, ew in win_spans
                    ],
                    dim=1,
                )
                k_ev_mean = k_ev_mean_kv.repeat_interleave(g_size, dim=0) if g_size > 1 else k_ev_mean_kv
                pair_prod = (q_last.unsqueeze(1) * k_ev_mean) * scaling
                pair_dot = pair_prod[..., :half] + pair_prod[..., half:]
                qk_mid = pair_dot[..., b1:b2].sum(dim=-1).mean(dim=0)
                qk_low = pair_dot[..., b2:].sum(dim=-1).mean(dim=0)
                rope_low_contrast = (qk_low - qk_mid) / (qk_low.abs() + qk_mid.abs() + 1.0)

                # 3) Query-weighted residual write `w_i` AND RoPE-free unweighted value content `u_i`!
                w_parts, u_parts = [], []
                for sw, ew in win_spans:
                    if ew > sw:
                        v_sp = v_kv[:, sw:ew, :]  # [H_kv, L, hd]
                        p_grp = p_final[:, sw:ew].view(n_hkv, g_size, ew - sw)
                        ctx_w = torch.bmm(p_grp, v_sp).reshape(n_hq * hd)
                        v_mean = v_sp.mean(dim=1)  # [H_kv, hd] — 100% RoPE-free, attention-independent!
                        ctx_u = v_mean.repeat_interleave(g_size, dim=0).reshape(n_hq * hd) if g_size > 1 else v_mean.reshape(n_hq * hd)
                    else:
                        ctx_w = torch.zeros(n_hq * hd, device=dev)
                        ctx_u = torch.zeros(n_hq * hd, device=dev)
                    w_parts.append(ctx_w)
                    u_parts.append(ctx_u)

                w_proj = F.linear(torch.stack(w_parts, dim=0).to(o_w.dtype), o_w).float()  # [M, D]
                u_proj = F.linear(torch.stack(u_parts, dim=0).to(o_w.dtype), o_w).float()  # [M, D]

                w_norm = w_proj.norm(dim=-1).clamp_min(1e-10)
                write_share_rel = torch.log((w_norm / w_norm.mean().clamp_min(1e-10)).clamp_min(1e-8))
                write_to_res = torch.log((w_norm / h_l_norm).clamp_min(1e-8))
                cos_w_res = F.cosine_similarity(w_proj, h_l.unsqueeze(0).expand_as(w_proj), dim=-1)
                cos_w_mlp = F.cosine_similarity(w_proj, m_l.unsqueeze(0).expand_as(w_proj), dim=-1)

                w_cpu = w_proj.detach().cpu()
                if prev_writes[gname] is None:
                    cos_w_prev = torch.zeros_like(cos_w_res)
                else:
                    cos_w_prev = F.cosine_similarity(w_proj, prev_writes[gname].to(dev), dim=-1)
                prev_writes[gname] = w_cpu

                cos_w_final = F.cosine_similarity(w_proj, h_rem.unsqueeze(0).expand_as(w_proj), dim=-1)
                cos_u_res = F.cosine_similarity(u_proj, h_l.unsqueeze(0).expand_as(u_proj), dim=-1)
                cos_u_final = F.cosine_similarity(u_proj, h_rem.unsqueeze(0).expand_as(u_proj), dim=-1)

                z_groups[gname][:, ki, :] = torch.stack(
                    (
                        attn_enrichment,
                        attn_share_rel,
                        head_focus,
                        rope_low_contrast,
                        write_share_rel,
                        write_to_res,
                        cos_w_res,
                        cos_w_mlp,
                        cos_w_prev,
                        cos_w_final,
                        cos_u_res,
                        cos_u_final,
                    ),
                    dim=-1,
                ).detach().cpu()

                # Pairwise cosine similarity matrices [M, M] in u-space (RoPE-free semantic) and w-space (query-conditioned write)
                u_n = F.normalize(u_proj, dim=-1)
                w_n = F.normalize(w_proj, dim=-1)
                cos_u_hist[gname].append((u_n @ u_n.T).detach().cpu().numpy().astype(np.float32))
                cos_w_hist[gname].append((w_n @ w_n.T).detach().cpu().numpy().astype(np.float32))

                del k_ev_mean_kv, k_ev_mean, w_proj, u_proj

            del k_kv, v_kv, logits, p_final

        # Assemble `(Z_node [M, 8, 12], R_edge [M, M, 8])` per group
        results: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        mid_idx = [k for k in (2, 3, 4) if k < k_cnt]
        late_idx = [k for k in (5, 6, 7) if k < k_cnt]
        for gname in clamped_groups.keys():
            Z_arr = z_groups[gname].numpy().astype(np.float32)
            if not np.isfinite(Z_arr).all():
                Z_arr = np.nan_to_num(Z_arr, nan=0.0, posinf=10.0, neginf=-10.0)
            M = Z_arr.shape[0]
            cu = np.stack(cos_u_hist[gname], axis=0)  # [8, M, M]
            cw = np.stack(cos_w_hist[gname], axis=0)  # [8, M, M]
            cu_mid = cu[mid_idx].mean(axis=0)
            cu_late = cu[late_idx].mean(axis=0)
            cw_mid = cw[mid_idx].mean(axis=0)
            cw_late = cw[late_idx].mean(axis=0)

            w_late = Z_arr[:, late_idx, 5].mean(axis=1)     # write_to_res late [M]
            u_mid = Z_arr[:, mid_idx, 10].mean(axis=1)      # cos_u_res mid [M]
            delta_w = w_late[None, :] - w_late[:, None]     # [M, M]: j - i
            delta_u = u_mid[None, :] - u_mid[:, None]       # [M, M]: j - i

            # Gated temporal asymmetry: STRICTLY 0 unless pairwise semantic/write similarity exceeds off-diagonal mean!
            off = ~np.eye(M, dtype=bool)
            mu_cu = float(cu_mid[off].mean()) if off.any() else 0.0
            mu_cw = float(cw_late[off].mean()) if off.any() else 0.0
            idx_arr = np.arange(M)
            sgn_ji = np.sign(idx_arr[None, :] - idx_arr[:, None]).astype(np.float32)  # +1 if j > i (j is LATER)
            gated_u = sgn_ji * np.maximum(0.0, cu_mid - mu_cu)
            gated_w = sgn_ji * np.maximum(0.0, cw_late - mu_cw)

            R_arr = np.stack(
                (cu_mid, cu_late, cw_mid, cw_late, delta_w, delta_u, gated_u, gated_w),
                axis=-1,
            ).astype(np.float32)
            if not np.isfinite(R_arr).all():
                R_arr = np.nan_to_num(R_arr, nan=0.0, posinf=5.0, neginf=-5.0)
            results[gname] = (Z_arr, R_arr)

        if return_kv:
            last_kv.crop(n_pref)
            if last_kv.get_seq_length() != n_pref:
                raise RuntimeError(f"Failed to crop KV cache back to prefix len {n_pref}")
            return results, last_kv
        del last_kv
        return results, None
