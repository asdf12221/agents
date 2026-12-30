"""Chunked 16K-Safe Bit-Exact 8-Depth x 12-Feature Internal Trajectory Extractor for STALE.

100% mathematically aligned with `experiments/agentflow_traj/extractor_traj.py` (`NativeTrajExtractor`):
  - Exact 3-band RoPE low-vs-mid contrast on uniform mean-pooled K with exact `attn.scaling`.
  - Exact `cos_w_final` (using `h_final` at the final checkpoint `ki == k_cnt - 1`, `h_final - h_l` before).
  - Exact `attn_logit_softcapping`, `clamp_min(1e-12)` / `clamp_min(1e-8)`, and `o_proj` dtype casting.
  - Uses grouped GQA math (zero 4x full-sequence K/V copy) + chunked prefill (`prefill_chunk=512`) so
    16K prompts fit cleanly on 24 GiB GPUs while returning `(Z [M, 8, 12], pristine prefix_kv)` in ONE pass.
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
    TRAJ_FEAT_NAMES,
    _get_decoder_layers,
    _get_kv_tensors,
    _rotate_half,
    select_depth_checkpoints,
)

# Explicit split between non-temporal features and chronologically directional relay features
NON_TEMPORAL_FEAT_INDICES: Tuple[int, ...] = (0, 1, 2, 3, 6, 7, 8, 9, 10, 11)
TEMPORAL_ASYM_FEAT_INDICES: Tuple[int, ...] = (4, 5)


class ChunkedStaleTrajExtractor:
    """Single-prefill chunked 8-depth x 12-feature extractor bit-aligned with `NativeTrajExtractor`."""

    def __init__(self, model: nn.Module, *, n_depth: int = 8) -> None:
        self.model = model.eval()
        self.device = model.get_input_embeddings().weight.device
        self.layers = _get_decoder_layers(model)
        self.n_layers = len(self.layers)
        self.checkpoints = select_depth_checkpoints(self.n_layers, n_points=n_depth)

    @torch.inference_mode()
    def prefill_and_extract(
        self,
        input_ids: List[int],
        cand_spans: Sequence[Tuple[int, int]],
        prefill_chunk: int = 512,
        return_kv: bool = True,
    ) -> Tuple[np.ndarray, Any]:
        """Run ONE chunked prefill over `input_ids[:-1]` plus a 1-token probe on `input_ids[-1]`.

        Returns `(Z [M, 8, 12] float32, prefix_kv_cache)` (or `(Z, None)` if `return_kv=False`).
        """
        seq_len = len(input_ids)
        n_pref = seq_len - 1
        m_cnt = len(cand_spans)
        k_cnt = len(self.checkpoints)
        assert m_cnt >= 1 and seq_len >= 4

        # Clamp spans identically to NativeTrajExtractor.observe_view
        span_bounds: List[Tuple[int, int]] = []
        for s, e in cand_spans:
            s_c = max(0, min(seq_len - 2, int(s)))
            e_c = max(s_c + 1, min(seq_len - 1, int(e)))
            span_bounds.append((s_c, e_c))

        # Representative query token positions: end token of each candidate span + final token `seq_len - 1`
        rep_pos = [max(0, min(seq_len - 2, e_c - 1)) for (_, e_c) in span_bounds]
        all_pos = rep_pos + [n_pref]  # length M+1

        captured_q: Dict[int, Dict[int, torch.Tensor]] = {li: {} for li in self.checkpoints}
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
                    hits = [(slot, pos - cs) for slot, pos in enumerate(all_pos) if cs <= pos < ce]
                    if not hits:
                        return
                    rel_t = torch.tensor([rel for _, rel in hits], dtype=torch.long, device=hs.device)
                    hs_sel = hs[:, rel_t, :]  # [1, n_hit, D]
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
                        c_s = cos[:, rel_t, :].unsqueeze(1)
                        s_s = sin[:, rel_t, :].unsqueeze(1)
                        q = (q * c_s) + (_rotate_half(q) * s_s)
                    q_f = q[0].detach().float().cpu()  # [H_q, n_hit, hd]
                    for j_hit, (slot, _) in enumerate(hits):
                        captured_q[idx][slot] = q_f[:, j_hit, :]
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
                # Single unified chunked pass over [0, seq_len) — bit-identical to NativeTrajExtractor when seq_len <= chunk!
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
        z_out = torch.zeros((m_cnt, k_cnt, 12), dtype=torch.float32)
        prev_writes: Optional[torch.Tensor] = None

        for ki, li in enumerate(self.checkpoints):
            layer = self.layers[li]
            attn = layer.self_attn
            k_full, v_full = _get_kv_tensors(last_kv, li)  # [1, H_kv, k_len, hd]
            dev = k_full.device
            n_hkv, k_len, hd = k_full.shape[1], k_full.shape[2], k_full.shape[3]
            k_off = seq_len - k_len  # >0 only on sliding-window layers

            q_mat = torch.stack([captured_q[li][slot] for slot in range(m_cnt + 1)], dim=1).to(dev)  # [H_q, M+1, hd]
            n_hq = q_mat.shape[0]
            g_size = max(1, n_hq // n_hkv)
            scaling = float(getattr(attn, "scaling", 1.0 / math.sqrt(float(hd))))

            # Exact causal attention logits [H_q, M+1, k_len] via grouped GQA (zero 4x K/V expansion!)
            k_kv = k_full[0].float()  # [H_kv, k_len, hd]
            v_kv = v_full[0].float()  # [H_kv, k_len, hd]
            q_grp = q_mat.view(n_hkv, g_size * (m_cnt + 1), hd)
            logits = (torch.bmm(q_grp, k_kv.transpose(1, 2)) * scaling).view(n_hq, m_cnt + 1, k_len)
            if attn_logit_softcapping:
                logits = float(attn_logit_softcapping) * torch.tanh(logits / float(attn_logit_softcapping))

            col = torch.arange(k_off, seq_len, device=dev)[None, :]
            q_pos_t = torch.tensor(all_pos, device=dev, dtype=torch.long)[:, None]
            causal = col <= q_pos_t  # [M+1, k_len]
            logits = logits.masked_fill(~causal.unsqueeze(0), float("-inf"))
            all_masked = ~causal.any(dim=-1)
            if all_masked.any():
                logits[:, all_masked, :] = 0.0
            probs = F.softmax(logits, dim=-1)  # [H_q, M+1, k_len]

            # Adjusted span bounds inside [0, k_len)
            win_spans: List[Tuple[int, int]] = []
            ev_lens_list: List[float] = []
            for s_i, e_i in span_bounds:
                sw = max(0, s_i - k_off)
                ew = max(sw, min(k_len, e_i - k_off))
                win_spans.append((sw, ew))
                ev_lens_list.append(float(max(1, ew - sw)))
            ev_lens_w = torch.tensor(ev_lens_list, device=dev, dtype=torch.float32)
            total_hist_w = ev_lens_w.sum().clamp_min(1.0)

            # 1) Direct attention features from final query (slot M) — verbatim NativeTrajExtractor!
            p_final = probs[:, -1, :]  # [H_q, k_len]
            ev_head_mass = torch.stack(
                [p_final[:, sw:ew].sum(dim=-1) if ew > sw else torch.zeros(n_hq, device=dev) for sw, ew in win_spans],
                dim=0,
            )  # [M, H_q]
            ev_mass = ev_head_mass.mean(dim=1).clamp_min(1e-12)
            ev_head_max = ev_head_mass.amax(dim=1)
            hist_mass_sum = ev_mass.sum().clamp_min(1e-12)
            mean_ev_mass = ev_mass.mean().clamp_min(1e-12)
            uniform_density = hist_mass_sum / total_hist_w

            attn_enrichment = torch.log(((ev_mass / ev_lens_w) / uniform_density).clamp_min(1e-8))
            attn_share_rel = torch.log((ev_mass / mean_ev_mass).clamp_min(1e-8))
            head_focus = torch.log1p((ev_head_max / ev_mass).clamp_min(0.0))

            # 2) RoPE spectral low-vs-mid contrast — EXACT 3-band uniform-mean K verbatim from NativeTrajExtractor!
            half = hd // 2
            b1, b2 = half // 3, (2 * half) // 3
            k_ev_mean_kv = torch.stack(
                [
                    k_kv[:, sw:ew, :].sum(dim=1) / max(1, ew - sw)
                    if ew > sw
                    else torch.zeros((n_hkv, hd), device=dev)
                    for sw, ew in win_spans
                ],
                dim=1,
            )  # [H_kv, M, hd]
            k_ev_mean = k_ev_mean_kv.repeat_interleave(g_size, dim=0) if g_size > 1 else k_ev_mean_kv  # [H_q, M, hd]
            q_last = q_mat[:, -1:, :]  # [H_q, 1, hd]
            pair_prod = (q_last * k_ev_mean) * scaling  # [H_q, M, hd]
            pair_dot = pair_prod[..., :half] + pair_prod[..., half:]  # [H_q, M, half]
            qk_mid = pair_dot[..., b1:b2].sum(dim=-1).mean(dim=0)  # [M]
            qk_low = pair_dot[..., b2:].sum(dim=-1).mean(dim=0)    # [M]
            rope_low_contrast = (qk_low - qk_mid) / (qk_low.abs() + qk_mid.abs() + 1.0)

            # 3) Exact 2-hop suffix propagation flow — verbatim NativeTrajExtractor!
            p_mean_q = probs.mean(dim=0)  # [M+1, k_len]
            a_msg = torch.stack(
                [
                    p_mean_q[:, sw:ew].sum(dim=-1) if ew > sw else torch.zeros(m_cnt + 1, device=dev)
                    for sw, ew in win_spans
                ],
                dim=1,
            )  # [M+1, M]
            a_q_to_k = a_msg[-1, :]  # [M]
            a_k_to_i = torch.tril(a_msg[:-1, :], diagonal=-1)  # [M, M]
            flow_2hop = torch.matmul(a_q_to_k.unsqueeze(0), a_k_to_i).squeeze(0).clamp_min(1e-12)
            mean_2hop = flow_2hop.mean().clamp_min(1e-12)
            multihop_flow_rel = torch.log((flow_2hop / mean_2hop).clamp_min(1e-8))
            indirect_to_direct = torch.log1p((flow_2hop / ev_mass).clamp_min(0.0))

            # 4) Exact grouped-query `o_proj` per-event write vectors w_i [M, D_model] — verbatim NativeTrajExtractor!
            parts_list = []
            for sw, ew in win_spans:
                if ew > sw:
                    p_grp = p_final[:, sw:ew].view(n_hkv, g_size, ew - sw)
                    ctx_i = torch.bmm(p_grp, v_kv[:, sw:ew, :]).reshape(n_hq * hd)
                else:
                    ctx_i = torch.zeros(n_hq * hd, device=dev)
                parts_list.append(ctx_i)
            parts = torch.stack(parts_list, dim=0)  # [M, H_q*hd]
            o_w = attn.o_proj.weight
            w_proj = F.linear(parts.to(o_w.dtype), o_w).float()  # [M, D_model]

            w_norm = w_proj.norm(dim=-1).clamp_min(1e-10)
            h_l = captured_res[li].to(w_proj.device)
            m_l = captured_mlp[li].to(w_proj.device)
            h_l_norm = h_l.norm().clamp_min(1e-10)

            write_share_rel = torch.log((w_norm / w_norm.mean().clamp_min(1e-10)).clamp_min(1e-8))
            write_to_res = torch.log((w_norm / h_l_norm).clamp_min(1e-8))
            cos_w_res = F.cosine_similarity(w_proj, h_l.unsqueeze(0).expand_as(w_proj), dim=-1)
            cos_w_mlp = F.cosine_similarity(w_proj, m_l.unsqueeze(0).expand_as(w_proj), dim=-1)

            # 5) Cross-layer write persistence & forward causal survival — verbatim NativeTrajExtractor!
            w_cpu = w_proj.detach().cpu()
            if prev_writes is None:
                cos_w_prev = torch.zeros_like(cos_w_res)
            else:
                cos_w_prev = F.cosine_similarity(w_proj, prev_writes.to(w_proj.device), dim=-1)
            prev_writes = w_cpu

            h_fin_dev = h_final_cpu.to(w_proj.device)
            h_rem = (h_fin_dev - h_l) if ki < k_cnt - 1 else h_fin_dev
            cos_w_final = F.cosine_similarity(w_proj, h_rem.unsqueeze(0).expand_as(w_proj), dim=-1)

            z_out[:, ki, :] = torch.stack(
                (
                    attn_enrichment,
                    attn_share_rel,
                    head_focus,
                    rope_low_contrast,
                    multihop_flow_rel,
                    indirect_to_direct,
                    write_share_rel,
                    write_to_res,
                    cos_w_res,
                    cos_w_mlp,
                    cos_w_prev,
                    cos_w_final,
                ),
                dim=-1,
            ).detach().cpu()

            del k_kv, v_kv, logits, probs, q_mat, k_ev_mean_kv, k_ev_mean, parts, w_proj

        arr = z_out.numpy().astype(np.float32)
        if not np.isfinite(arr).all():
            arr = np.nan_to_num(arr, nan=0.0, posinf=10.0, neginf=-10.0)

        if return_kv:
            last_kv.crop(n_pref)
            if last_kv.get_seq_length() != n_pref:
                raise RuntimeError(f"Failed to crop KV cache back to prefix len {n_pref}")
            return arr, last_kv
        del last_kv
        return arr, None
