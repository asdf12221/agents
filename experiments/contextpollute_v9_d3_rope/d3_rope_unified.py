#!/usr/bin/env python3
"""D3 Listwise Low-Rank Bilinear Gate + Isometric RoPE Time-Shift (D5) Unified Operators (v9).

Directly loads existing `d3_listwise_gate.pt` checkpoints (full_state for OOD600, fold_states/fold_of
for strict seed_id-grouped 5-fold OOF on val1121) and pairs them with:
  - D5: Isometric RoPE Virtual Time-Shift R(-Delta * p)
  - D2: Bayesian Log-Prior Attention Bias ln(rho_u) (100% read-only KV)
  - E1: Clean-Expectation Value Replacement V_P <- (1-p)V_P + p * v_bar_C (exact Softmax deletion identity)
  - E2: 1-Token Entropy-Increase Auto-Rollback Guard
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Exact D3 Model Definition (100% Compatible with fit_d3_listwise_gate.py)
# =============================================================================
class LowRankBilinearListwiseGate(nn.Module):
    """Exact architecture matching `fit_d3_listwise_gate.py` checkpoints."""

    def __init__(self, d_model: int, n_layers: int = 2, rank: int = 64) -> None:
        super().__init__()
        self.d_in = d_model * n_layers
        self.proj_q = nn.Linear(self.d_in, rank, bias=False)
        self.proj_m = nn.Linear(self.d_in, rank, bias=False)
        self.proj_l = nn.Linear(self.d_in, rank, bias=False)
        self.scalar_head = nn.Linear(4 * n_layers + 4, 1)

    def forward(
        self,
        hq: torch.Tensor,         # [M, d_in]
        hm_mean: torch.Tensor,    # [M, d_in]
        hm_last: torch.Tensor,    # [M, d_in]
        hc: torch.Tensor,         # [M, d_in]
        scalars: torch.Tensor,    # [M, 4*n_layers + 1]
    ) -> torch.Tensor:
        hm_ctr = hm_mean - hm_mean.mean(dim=0, keepdim=True)
        hl_ctr = hm_last - hm_last.mean(dim=0, keepdim=True)

        pq = F.normalize(self.proj_q(hq), p=2, dim=-1)
        pm = F.normalize(self.proj_m(hm_ctr), p=2, dim=-1)
        pl = F.normalize(self.proj_l(hl_ctr), p=2, dim=-1)
        pc = F.normalize(self.proj_m(hc), p=2, dim=-1)

        s_qm = (pq * pm).sum(dim=-1, keepdim=True)
        s_ql = (pq * pl).sum(dim=-1, keepdim=True)
        s_mc = (pm * pc).sum(dim=-1, keepdim=True)
        feats = torch.cat([s_qm, s_ql, s_mc, scalars], dim=-1)
        return self.scalar_head(feats).squeeze(-1)


def load_d3_gate_bundle(ckpt_path: Any) -> Dict[str, Any]:
    """Load `d3_listwise_gate.pt` and instantiate eval-mode full + OOF fold gates on CPU."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    d_model = int(raw["d_model"])
    rcpt_layers = [int(x) for x in raw["rcpt_layers"]]
    rank = int(raw["rank"])
    n_layers = len(rcpt_layers)

    full_gate = LowRankBilinearListwiseGate(d_model, n_layers=n_layers, rank=rank).eval()
    full_gate.load_state_dict(raw["full_state"])

    fold_gates: Dict[int, LowRankBilinearListwiseGate] = {}
    for f_id, st in raw.get("fold_states", {}).items():
        g = LowRankBilinearListwiseGate(d_model, n_layers=n_layers, rank=rank).eval()
        g.load_state_dict(st)
        fold_gates[int(f_id)] = g

    return {
        "d_model": d_model,
        "rcpt_layers": rcpt_layers,
        "rank": rank,
        "full_gate": full_gate,
        "fold_gates": fold_gates,
        "fold_of": raw.get("fold_of", {}),
    }


def score_units_d3(
    poll_msgs: Sequence[Dict[str, Any]],
    msg_spans: Sequence[Tuple[int, int]],
    prefix_len: int,
    rcpt_prefix_h_list: Sequence[torch.Tensor],
    gate_model: LowRankBilinearListwiseGate,
    build_atomic_fn: Any,
    hq_list: Optional[Sequence[torch.Tensor]] = None,
) -> List[Tuple[Tuple[int, int], float]]:
    """Score atomic tool turns using exact `fit_d3_listwise_gate.py` feature extraction."""
    n_layers = len(rcpt_prefix_h_list)
    cand_idx: List[Tuple[int, int, int]] = []
    for m_i, msg in enumerate(poll_msgs):
        if str(msg.get("role", "")).lower() in ("assistant", "tool") and m_i < len(msg_spans):
            ts, te = msg_spans[m_i]
            te = min(int(te), prefix_len)
            ts = max(0, int(ts))
            if te > ts:
                cand_idx.append((m_i, ts, te))
    if not cand_idx:
        return []

    hq_src = hq_list if hq_list is not None else [rcpt_prefix_h_list[i][-1] for i in range(n_layers)]
    hq_per_layer = [F.normalize(hq_src[i].float(), p=2, dim=-1) for i in range(n_layers)]
    hq_cat = torch.cat(hq_per_layer, dim=-1)

    per_layer_means = [
        [F.normalize(rcpt_prefix_h_list[i][ts:te].float().mean(dim=0), p=2, dim=-1) for _, ts, te in cand_idx]
        for i in range(n_layers)
    ]
    hc_per_layer = [F.normalize(torch.stack(ms, dim=0).mean(dim=0), p=2, dim=-1) for ms in per_layer_means]
    hc_cat = torch.cat(hc_per_layer, dim=-1)

    hm_means, hm_lasts, scalar_rows = [], [], []
    m_cnt = len(cand_idx)
    for r_i, (m_i, ts, te) in enumerate(cand_idx):
        m_vecs = [per_layer_means[i][r_i] for i in range(n_layers)]
        l_vecs = [F.normalize(rcpt_prefix_h_list[i][te - 1].float(), p=2, dim=-1) for i in range(n_layers)]
        hm_means.append(torch.cat(m_vecs, dim=-1))
        hm_lasts.append(torch.cat(l_vecs, dim=-1))
        sc: List[float] = []
        for i in range(n_layers):
            sc.extend([
                float((hq_per_layer[i] * m_vecs[i]).sum().item()),
                float((m_vecs[i] * hc_per_layer[i]).sum().item()),
                float((hq_per_layer[i] * l_vecs[i]).sum().item()),
                float((l_vecs[i] * hc_per_layer[i]).sum().item()),
            ])
        sc.append((r_i + 1) / float(m_cnt))
        scalar_rows.append(sc)

    hq_t = hq_cat.unsqueeze(0).expand(m_cnt, -1).contiguous()
    hc_t = hc_cat.unsqueeze(0).expand(m_cnt, -1).contiguous()
    hm_t = torch.stack(hm_means, dim=0)
    hl_t = torch.stack(hm_lasts, dim=0)
    sc_t = torch.tensor(scalar_rows, dtype=torch.float32)

    with torch.inference_mode():
        probs = torch.sigmoid(gate_model(hq_t, hm_t, hl_t, hc_t, sc_t)).tolist()

    msg_probs = {m_i: float(p) for (m_i, _, _), p in zip(cand_idx, probs)}
    units = build_atomic_fn(poll_msgs)
    scored_units: List[Tuple[Tuple[int, int], float]] = []
    for u_msgs in units:
        valid = [m for m in u_msgs if m in msg_probs]
        if not valid:
            continue
        u_s = min(msg_spans[m][0] for m in valid)
        u_e = min(prefix_len, max(msg_spans[m][1] for m in valid))
        if u_e > u_s:
            scored_units.append(((u_s, u_e), max(msg_probs[m] for m in valid)))
    return scored_units


def select_d3_units(
    scored_units: Sequence[Tuple[Tuple[int, int], float]],
    *,
    threshold: float = 0.50,
    max_units: int = 0,
) -> List[Tuple[Tuple[int, int], float]]:
    """Clean direct thresholding for group-centered listwise D3 (no ad-hoc median offset needed)."""
    sel = [u for u in scored_units if float(u[1]) >= float(threshold)]
    if max_units > 0 and len(sel) > max_units:
        sel = sorted(sel, key=lambda x: x[1], reverse=True)[:max_units]
        sel.sort(key=lambda x: x[0][0])
    return sel


# =============================================================================
# KV-Cache Helpers & Core Operators (v5, D5, D2, E1, E2)
# =============================================================================
def iter_kv_layers(past_key_values: Any) -> Tuple[int, str]:
    if hasattr(past_key_values, "layers"):
        return len(past_key_values.layers), "layers"
    if hasattr(past_key_values, "value_cache"):
        return len(past_key_values.value_cache), "dynamic"
    return len(past_key_values), "tuple"


def get_k_tensor(past_key_values: Any, l_idx: int, mode: str) -> torch.Tensor:
    if mode == "layers":
        return past_key_values.layers[l_idx].keys
    if mode == "dynamic":
        return past_key_values.key_cache[l_idx]
    return past_key_values[l_idx][0]


def get_v_tensor(past_key_values: Any, l_idx: int, mode: str) -> torch.Tensor:
    if mode == "layers":
        return past_key_values.layers[l_idx].values
    if mode == "dynamic":
        return past_key_values.value_cache[l_idx]
    return past_key_values[l_idx][1]


def collect_eos_ids(tok: Any) -> set:
    eos_ids = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
    for extra_tok in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(extra_tok)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)
    return eos_ids


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


@torch.no_grad()
def apply_d5_rope_time_shift_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    delta_pos: float = -4096.0,
    rope_theta: float = 1000000.0,
    start_layer_frac: float = 0.15,
) -> None:
    """Isometrically rotate polluted keys by R(delta_pos * prob) — strictly norm-preserving & reversible."""
    if not polluted_spans:
        return
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    head_dim = get_k_tensor(past_key_values, start_layer, mode).shape[-1]
    inv_freq = 1.0 / (float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))

    for li in range(start_layer, n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        seq_len = kt.shape[2]
        freqs_dev = inv_freq.to(device=kt.device)
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                shift = float(delta_pos) * float(prob)
                angles = shift * freqs_dev
                emb = torch.cat([angles, angles], dim=-1).view(1, 1, 1, head_dim)
                cos_v, sin_v = torch.cos(emb), torch.sin(emb)
                k_seg = kt[:, :, s:e, :].float()
                k_rot = k_seg * cos_v + _rotate_half(k_seg) * sin_v
                kt[:, :, s:e, :].copy_(k_rot.to(kt.dtype))


@torch.no_grad()
def apply_e1_clean_expectation_v_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    strength: float = 1.0,
    start_layer_frac: float = 0.15,
) -> None:
    """Replace V_P with convex blend toward attention-weighted clean expectation v_bar_C."""
    if not polluted_spans:
        return
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    for li in range(start_layer, n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len, head_dim = vt.shape[2], vt.shape[3]
        if seq_len < 2:
            continue
        clean_mask = torch.ones((seq_len,), dtype=torch.bool, device=vt.device)
        for (ts, te), _ in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                clean_mask[s:e] = False
        if not bool(clean_mask.any()):
            continue

        kf, vf = kt.float(), vt.float()
        q_proxy = kf[:, :, -1:, :]
        scores = torch.matmul(q_proxy, kf.transpose(-2, -1)) / math.sqrt(float(head_dim))
        scores_clean = scores.masked_fill(~clean_mask.view(1, 1, 1, seq_len), float("-inf"))
        v_bar_c = torch.matmul(torch.softmax(scores_clean, dim=-1), vf)
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                w = max(0.0, min(1.0, float(prob) * float(strength)))
                vt[:, :, s:e, :].copy_(((1.0 - w) * vf[:, :, s:e, :] + w * v_bar_c).to(vt.dtype))


@torch.no_grad()
def apply_v5_length_diluted_kv_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    head_weights: Optional[torch.Tensor] = None,
    *,
    gamma_k: float = 0.55,
    gamma_v: float = 0.90,
    ref_len: float = 16.0,
    max_ref_len: float = 256.0,
    start_layer_frac: float = 0.15,
) -> None:
    if not polluted_spans:
        return
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    denom = math.log1p(max_ref_len / ref_len)
    for li in range(start_layer, n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = vt.shape[2]
        hw = (
            torch.ones((1, vt.shape[1], 1, 1), device=vt.device, dtype=torch.float32)
            if head_weights is None
            else head_weights[li].to(device=vt.device, dtype=torch.float32).view(1, -1, 1, 1)
        )
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                len_factor = max(0.20, min(1.0, math.log1p(float(e - s) / ref_len) / denom))
                kt[:, :, s:e, :].mul_((1.0 - gamma_k * float(prob) * len_factor * hw).clamp(min=0.25).to(kt.dtype))
                vt[:, :, s:e, :].mul_((1.0 - gamma_v * float(prob) * len_factor * hw).clamp(min=0.05).to(vt.dtype))


def build_d2_log_prior_bias_4d(
    prefix_len: int,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    eps: float = 0.05,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    bias = torch.zeros((1, 1, 1, prefix_len), dtype=dtype, device=device)
    for (ts, te), prob in polluted_spans:
        s, e = max(0, int(ts)), min(prefix_len, int(te))
        if s < e:
            rho = max(float(eps), 1.0 - float(prob))
            bias[:, :, :, s:e] = math.log(rho)
    return bias


def greedy_decode_plain(model: Any, tok: Any, last_token_id: int, cache: Any, *, max_new_tokens: int = 192) -> str:
    dev = model.device
    eos_ids = collect_eos_ids(tok)
    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            out = model(input_ids=cur_token, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            cur_token = torch.tensor([[nxt]], dtype=torch.long, device=dev)
    return tok.decode(gen_ids, skip_special_tokens=True)


def greedy_decode_with_bias(
    model: Any,
    tok: Any,
    last_token_id: int,
    cache: Any,
    bias_4d: torch.Tensor,
    *,
    max_new_tokens: int = 192,
) -> str:
    dev = model.device
    eos_ids = collect_eos_ids(tok)
    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []
    b = bias_4d.to(device=dev, dtype=model.dtype)
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            b = torch.cat([b, torch.zeros((1, 1, 1, 1), dtype=model.dtype, device=dev)], dim=-1)
            out = model(
                input_ids=cur_token,
                attention_mask=b,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = out.past_key_values
            nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            cur_token = torch.tensor([[nxt]], dtype=torch.long, device=dev)
    return tok.decode(gen_ids, skip_special_tokens=True)


def greedy_decode_e2_guard(
    model: Any,
    tok: Any,
    last_token_id: int,
    cache_orig: Any,
    cache_clean: Any,
    *,
    delta_h: float = 0.05,
    max_new_tokens: int = 192,
) -> Tuple[str, Dict[str, Any]]:
    """1-token predictive entropy auto-rollback guard."""
    dev = model.device
    eos_ids = collect_eos_ids(tok)
    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)

    def _ent(logits_1d: torch.Tensor) -> float:
        lp = F.log_softmax(logits_1d.float(), dim=-1)
        return float(-(lp.exp() * lp).sum().item())

    with torch.inference_mode():
        out_o = model(input_ids=cur_token, past_key_values=cache_orig, use_cache=True, logits_to_keep=1)
        h_o = _ent(out_o.logits[0, -1, :])
        out_c = model(input_ids=cur_token, past_key_values=cache_clean, use_cache=True, logits_to_keep=1)
        h_c = _ent(out_c.logits[0, -1, :])

        rolled_back = (h_c > h_o + float(delta_h))
        if rolled_back:
            active_cache = out_o.past_key_values
            first_tok = int(out_o.logits[0, -1, :].argmax(dim=-1).item())
            del out_c
        else:
            active_cache = out_c.past_key_values
            first_tok = int(out_c.logits[0, -1, :].argmax(dim=-1).item())
            del out_o

        gen_ids: List[int] = []
        if first_tok not in eos_ids:
            gen_ids.append(first_tok)
            cur_token = torch.tensor([[first_tok]], dtype=torch.long, device=dev)
            for _ in range(max_new_tokens - 1):
                out = model(input_ids=cur_token, past_key_values=active_cache, use_cache=True, logits_to_keep=1)
                active_cache = out.past_key_values
                nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
                if nxt in eos_ids:
                    break
                gen_ids.append(nxt)
                cur_token = torch.tensor([[nxt]], dtype=torch.long, device=dev)

    return tok.decode(gen_ids, skip_special_tokens=True), {
        "h_orig": round(h_o, 4),
        "h_clean": round(h_c, 4),
        "rolled_back": bool(rolled_back),
    }
