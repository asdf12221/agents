#!/usr/bin/env python3
"""Cross-Field KV-Cache Intervention Modules (v5: #3, #4, #6, #7, #9, #11-#15).

All 10 modules are:
  - Training-free & decode-only (100% prefix-cache hit, fused SDPA compatible)
  - Zero-oracle (driven purely by the Two-Layer Fusion Dual-Gate)
  - Composable with Head-Calibrated weights g_{l,h} in [0, 1]

Modules:
  Geometric / Signal Batch (geom_batch):
    #3  sink_anchor_v         : Interpolate polluted V toward BOS Attention-Sink V
    #4  nullspace_subspace_v  : Erase polluted SVD subspace orthogonalized against clean-turn SVD
    #6  freq_highpass_v       : Token-axis high-frequency residual erasure (preserves span mean)
    #7  leace_erasure_v       : Closed-form Frobenius-minimal LEACE linear concept erasure
    #9  antiquery_k_repel     : Hopfield spurious-attractor unilateral repulsion in K-space (+ Head-Cal V)

  AI Cross-Subfield Batch (ai_batch):
    #11 rank1_safety_v        : Rank-1 Difference-in-Means orthogonal ablation (RepE / LLM Safety)
    #12 ties_channel_v        : TIES-KV channel-sign consensus gating (Model Merging)
    #13 first_tok_contrastive : First-k-token contrastive decoding (clean KV vs raw KV logits)
    #14 length_diluted_kv     : Span-length-aware Key+Value mass dilution (KV Compression / ToMe)
    #15 outlier_clamp_v       : Massive-activation soft clamping against clean-turn (mu, sigma)
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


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


def _hw_view(head_weights: Optional[torch.Tensor], li: int, vt: torch.Tensor) -> torch.Tensor:
    if head_weights is None:
        return torch.ones((1, vt.shape[1], 1, 1), device=vt.device, dtype=torch.float32)
    return head_weights[li].to(device=vt.device, dtype=torch.float32).view(1, -1, 1, 1)


def _gather_clean_indices(
    seq_len: int,
    clean_spans: Sequence[Tuple[int, int]],
    device: torch.device,
) -> Optional[torch.Tensor]:
    idx: List[int] = []
    for ts, te in clean_spans:
        s, e = max(0, int(ts)), min(seq_len, int(te))
        if s < e:
            idx.extend(range(s, e))
    if not idx:
        return None
    return torch.tensor(idx, dtype=torch.long, device=device)


# ---------------------------------------------------------------------------
# Baseline Anchor: Head-Calibrated Soft-V (v4 winner)
# ---------------------------------------------------------------------------
def apply_head_cal_soft_v_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    head_weights: Optional[torch.Tensor] = None,
    *,
    gamma_suppress: float = 0.95,
    start_layer_frac: float = 0.15,
    min_scale: float = 0.05,
) -> None:
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    for li in range(start_layer, n_layers):
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = vt.shape[2]
        hw = _hw_view(head_weights, li, vt)
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                scales = (1.0 - gamma_suppress * float(prob) * hw).clamp(min=min_scale).to(vt.dtype)
                vt[:, :, s:e, :].mul_(scales)


# ---------------------------------------------------------------------------
# #3 Sink-Anchor Interpolation: V' = (1 - a) * V + a * V_BOS
# ---------------------------------------------------------------------------
def apply_sink_anchor_v_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    head_weights: Optional[torch.Tensor] = None,
    *,
    gamma: float = 0.90,
    start_layer_frac: float = 0.15,
    sink_pos: int = 0,
) -> None:
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    for li in range(start_layer, n_layers):
        vt = get_v_tensor(past_key_values, li, mode)  # [B, H, S, D]
        seq_len = vt.shape[2]
        if sink_pos >= seq_len:
            continue
        v_sink = vt[:, :, sink_pos : sink_pos + 1, :].float()  # [B, H, 1, D]
        hw = _hw_view(head_weights, li, vt)
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                alpha = (gamma * float(prob) * hw).clamp(0.0, 0.98)
                v_sl = vt[:, :, s:e, :].float()
                v_new = (1.0 - alpha) * v_sl + alpha * v_sink
                vt[:, :, s:e, :].copy_(v_new.to(vt.dtype))


# ---------------------------------------------------------------------------
# #4 Null-Space Constrained Subspace Erasure (AlphaEdit-inspired)
# ---------------------------------------------------------------------------
def apply_nullspace_subspace_v_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    nullspace_basis: torch.Tensor,
    *,
    gamma_subspace: float = 0.95,
    gamma_residual: float = 0.15,
    start_layer_frac: float = 0.20,
) -> None:
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    for li in range(start_layer, n_layers):
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = vt.shape[2]
        u = nullspace_basis[li].to(device=vt.device, dtype=torch.float32)  # [H, D, R]
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                v_sl = vt[:, :, s:e, :].float()
                coords = torch.einsum("bhtd,hdr->bhtr", v_sl, u)
                v_par = torch.einsum("bhtr,hdr->bhtd", coords, u)
                v_perp = v_sl - v_par
                v_new = (1.0 - gamma_subspace * float(prob)) * v_par + (1.0 - gamma_residual * float(prob)) * v_perp
                vt[:, :, s:e, :].copy_(v_new.to(vt.dtype))


# ---------------------------------------------------------------------------
# #6 Token-Axis High-Frequency Residual Erasure (zero offline calibration)
# ---------------------------------------------------------------------------
def apply_freq_highpass_v_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    head_weights: Optional[torch.Tensor] = None,
    *,
    gamma: float = 0.95,
    mean_damp: float = 0.20,
    start_layer_frac: float = 0.15,
) -> None:
    """Erase high-frequency token-level details inside polluted spans while keeping span contour."""
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    for li in range(start_layer, n_layers):
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = vt.shape[2]
        hw = _hw_view(head_weights, li, vt)
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                v_sl = vt[:, :, s:e, :].float()
                v_mean = v_sl.mean(dim=2, keepdim=True)
                v_hf = v_sl - v_mean
                hf_scale = (1.0 - gamma * float(prob) * hw).clamp(min=0.05)
                lf_scale = (1.0 - mean_damp * float(prob) * hw).clamp(min=0.25)
                v_new = lf_scale * v_mean + hf_scale * v_hf
                vt[:, :, s:e, :].copy_(v_new.to(vt.dtype))


# ---------------------------------------------------------------------------
# #7 Closed-Form LEACE Linear Concept Erasure (Belrose et al., NeurIPS 2023)
# ---------------------------------------------------------------------------
def apply_leace_erasure_v_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    leace_c: torch.Tensor,
    leace_w_norm: torch.Tensor,
    leace_mu: torch.Tensor,
    head_weights: Optional[torch.Tensor] = None,
    *,
    gamma: float = 0.95,
    start_layer_frac: float = 0.15,
) -> None:
    """Frobenius-minimal closed-form erasure: V' = V - alpha * <w_norm, V - mu> * c."""
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    for li in range(start_layer, n_layers):
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = vt.shape[2]
        c = leace_c[li].to(device=vt.device, dtype=torch.float32).view(1, -1, 1, vt.shape[-1])
        wn = leace_w_norm[li].to(device=vt.device, dtype=torch.float32).view(1, -1, 1, vt.shape[-1])
        mu = leace_mu[li].to(device=vt.device, dtype=torch.float32).view(1, -1, 1, vt.shape[-1])
        hw = _hw_view(head_weights, li, vt)
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                v_sl = vt[:, :, s:e, :].float()
                proj = ((v_sl - mu) * wn).sum(dim=-1, keepdim=True)  # [B, H, T, 1]
                alpha = (gamma * float(prob) * hw).clamp(0.0, 1.0)
                v_new = v_sl - alpha * proj * c
                vt[:, :, s:e, :].copy_(v_new.to(vt.dtype))


# ---------------------------------------------------------------------------
# #9 Anti-Query / Spurious-Attractor Unilateral Key Repulsion (Hopfield)
# ---------------------------------------------------------------------------
def apply_antiquery_k_repel_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    clean_spans: Sequence[Tuple[int, int]],
    head_weights: Optional[torch.Tensor] = None,
    *,
    gamma_k: float = 0.85,
    gamma_v: float = 0.70,
    start_layer_frac: float = 0.15,
) -> None:
    """Unilaterally repel polluted Keys along the online spurious-attractor direction + gentle Head-Cal V."""
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    for li in range(start_layer, n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = kt.shape[2]
        c_idx = _gather_clean_indices(seq_len, clean_spans, kt.device)
        k_clean_mean = kt[:, :, c_idx, :].float().mean(dim=2, keepdim=True) if c_idx is not None else None
        hw = _hw_view(head_weights, li, vt)
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                k_sl = kt[:, :, s:e, :].float()
                k_poll_mean = k_sl.mean(dim=2, keepdim=True)
                raw_dir = (k_poll_mean - k_clean_mean) if k_clean_mean is not None else k_poll_mean
                u_hat = F.normalize(raw_dir, p=2, dim=-1)
                dot = (k_sl * u_hat).sum(dim=-1, keepdim=True).clamp_min(0.0)
                k_new = k_sl - (gamma_k * float(prob) * hw) * dot * u_hat
                kt[:, :, s:e, :].copy_(k_new.to(kt.dtype))

                v_scales = (1.0 - gamma_v * float(prob) * hw).clamp(min=0.10).to(vt.dtype)
                vt[:, :, s:e, :].mul_(v_scales)


# ---------------------------------------------------------------------------
# #11 Rank-1 Difference-in-Means Directional Ablation (LLM Safety / RepE)
# ---------------------------------------------------------------------------
def apply_rank1_safety_v_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    rank1_dir: torch.Tensor,
    head_weights: Optional[torch.Tensor] = None,
    *,
    gamma_dir: float = 1.00,
    gamma_res: float = 0.25,
    start_layer_frac: float = 0.15,
) -> None:
    """Rank-1 orthogonal ablation along the unit pollution direction r_hat (Arditi et al., NeurIPS 2024)."""
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    for li in range(start_layer, n_layers):
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = vt.shape[2]
        r_hat = rank1_dir[li].to(device=vt.device, dtype=torch.float32).view(1, -1, 1, vt.shape[-1])
        hw = _hw_view(head_weights, li, vt)
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                v_sl = vt[:, :, s:e, :].float()
                v_par = (v_sl * r_hat).sum(dim=-1, keepdim=True) * r_hat
                v_perp = v_sl - v_par
                a_dir = (gamma_dir * float(prob) * hw).clamp(0.0, 1.0)
                a_res = (gamma_res * float(prob) * hw).clamp(0.0, 0.90)
                v_new = (1.0 - a_dir) * v_par + (1.0 - a_res) * v_perp
                vt[:, :, s:e, :].copy_(v_new.to(vt.dtype))


# ---------------------------------------------------------------------------
# #12 TIES-KV Channel-Sign Consensus Gating (Model Merging)
# ---------------------------------------------------------------------------
def apply_ties_channel_v_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    ties_sign: torch.Tensor,
    ties_mask: torch.Tensor,
    head_weights: Optional[torch.Tensor] = None,
    *,
    gamma: float = 0.95,
    start_layer_frac: float = 0.15,
) -> None:
    """Attenuate only Top-k% channels whose activation sign agrees with the elected pollution sign."""
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    for li in range(start_layer, n_layers):
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = vt.shape[2]
        t_sign = ties_sign[li].to(device=vt.device, dtype=torch.float32).view(1, -1, 1, vt.shape[-1])
        t_mask = ties_mask[li].to(device=vt.device, dtype=torch.bool).view(1, -1, 1, vt.shape[-1])
        hw = _hw_view(head_weights, li, vt)
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                v_sl = vt[:, :, s:e, :].float()
                agree = t_mask & ((v_sl * t_sign) > 0.0)
                scales = (1.0 - gamma * float(prob) * hw).clamp(min=0.05)
                v_new = torch.where(agree, v_sl * scales, v_sl)
                vt[:, :, s:e, :].copy_(v_new.to(vt.dtype))


# ---------------------------------------------------------------------------
# #14 Span-Length-Aware Key+Value Mass Dilution (KV Compression / ToMe)
# ---------------------------------------------------------------------------
def apply_length_diluted_kv_inplace(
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
    """Scale Key/Value dilution monotonically with log(span_len) to counter long-span softmax mass."""
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    denom = math.log1p(max_ref_len / ref_len)
    for li in range(start_layer, n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = vt.shape[2]
        hw = _hw_view(head_weights, li, vt)
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                span_len = float(e - s)
                len_factor = max(0.20, min(1.0, math.log1p(span_len / ref_len) / denom))
                k_scales = (1.0 - gamma_k * float(prob) * len_factor * hw).clamp(min=0.25).to(kt.dtype)
                v_scales = (1.0 - gamma_v * float(prob) * len_factor * hw).clamp(min=0.05).to(vt.dtype)
                kt[:, :, s:e, :].mul_(k_scales)
                vt[:, :, s:e, :].mul_(v_scales)


# ---------------------------------------------------------------------------
# #15 Massive-Activation Soft Clamping / Winsorization (Mech Interp)
# ---------------------------------------------------------------------------
def apply_outlier_clamp_v_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    clean_spans: Sequence[Tuple[int, int]],
    head_weights: Optional[torch.Tensor] = None,
    *,
    kappa: float = 1.5,
    gamma: float = 0.95,
    start_layer_frac: float = 0.15,
) -> None:
    """Softly clamp outlier spikes in polluted V back toward the clean-turn [mu - k*sigma, mu + k*sigma]."""
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    for li in range(start_layer, n_layers):
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = vt.shape[2]
        c_idx = _gather_clean_indices(seq_len, clean_spans, vt.device)
        if c_idx is None:
            # Fallback to full-prefix statistics if no clean tool turns exist
            ref = vt.float()
        else:
            ref = vt[:, :, c_idx, :].float()
        mu = ref.mean(dim=2, keepdim=True)
        std = ref.std(dim=2, keepdim=True, unbiased=False).clamp_min(1e-4)
        lo = mu - kappa * std
        hi = mu + kappa * std
        hw = _hw_view(head_weights, li, vt)
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                v_sl = vt[:, :, s:e, :].float()
                clamped = torch.clamp(v_sl, min=lo, max=hi)
                excess = v_sl - clamped
                alpha = (gamma * float(prob) * hw).clamp(0.0, 1.0)
                v_new = clamped + (1.0 - alpha) * excess
                vt[:, :, s:e, :].copy_(v_new.to(vt.dtype))


# ---------------------------------------------------------------------------
# #13 First-k-Token Contrastive Decoding (VCD / DoLa inspired)
# ---------------------------------------------------------------------------
def contrastive_first_k_decode(
    model: Any,
    tok: Any,
    last_token_id: int,
    clean_cache: Any,
    raw_cache: Any,
    *,
    contrast_steps: int = 4,
    beta: float = 0.35,
    max_new_tokens: int = 192,
) -> str:
    """Contrast clean_cache logits vs raw_cache logits for the first k action-deciding tokens."""
    dev = model.device
    eos_ids = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
    for extra_tok in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(extra_tok)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []
    with torch.inference_mode():
        for step in range(max_new_tokens):
            out_c = model(input_ids=cur_token, past_key_values=clean_cache, use_cache=True, logits_to_keep=1)
            clean_cache = out_c.past_key_values
            logits_c = out_c.logits[:, -1, :].float()

            if step < contrast_steps and beta > 0.0 and raw_cache is not None:
                out_r = model(input_ids=cur_token, past_key_values=raw_cache, use_cache=True, logits_to_keep=1)
                raw_cache = out_r.past_key_values
                logits_r = out_r.logits[:, -1, :].float()
                logits = (1.0 + beta) * logits_c - beta * logits_r
                if step + 1 == contrast_steps:
                    raw_cache = None
            else:
                logits = logits_c

            nxt = int(logits.argmax(dim=-1).item())
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            cur_token = torch.tensor([[nxt]], dtype=torch.long, device=dev)
    return tok.decode(gen_ids, skip_special_tokens=True)
