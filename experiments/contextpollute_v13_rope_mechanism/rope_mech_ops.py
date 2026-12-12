#!/usr/bin/env python3
"""Core Mechanistic Dissection Operators for RoPE Virtual Aging (v13 — 16 Experiments).

Provides exact, zero-leakage, Qwen3/Llama-3.1/Hermes-3 compatible operators for:
  - Exact post-RoPE Query extraction (handling q_norm / GQA / rotary_emb)
  - Per-frequency Q-K phase angle phi_j & chiral odd-term E[a_j sin(phi_j)] decomposition (Exp 6)
  - Selective RoPE rotation by layer window, frequency band, head subset, and soft prob (Exps 1,2,4,5,9,10,13,14,16)
  - Isometric random-phase block-orthogonal control (Exp 3)
  - Dual-space relative-position shift & Clamp-to-0 control (Exp 11)
  - Non-isometric matched-drop controls: -k, norm shrink, isotropic orthogonal, V shrink (Exp 12)
  - 4-bucket attention mass conservation & Clean-Relevant internal KL divergence (Exps 4, 8)
  - Autoregressive Step-K exact RoPE reversal & per-step A_poll(t) tracking (Exp 15)
  - Synthetic repeated-sequence Induction/Copy vs Semantic head circuit probe (Exp 16)
  - Failure-mode taxonomy classifier: hijack vs degenerate loop/gibberish (Exp 5)
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# =============================================================================
# KV-Cache & RoPE Low-Level Primitives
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


def free_kv(cache_obj: Any) -> None:
    if cache_obj is not None:
        if hasattr(cache_obj, "layers"):
            for ly in cache_obj.layers:
                ly.keys = None
                ly.values = None
        elif hasattr(cache_obj, "key_cache"):
            cache_obj.key_cache.clear()
            cache_obj.value_cache.clear()
    del cache_obj
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def clone_kv_to_device(src: Any, device: torch.device, clone_fn: Any) -> Any:
    dst = clone_fn(src)
    if hasattr(dst, "layers"):
        for ly in dst.layers:
            if ly.keys is not None and ly.keys.device != device:
                ly.keys = ly.keys.to(device, non_blocking=False)
                ly.values = ly.values.to(device, non_blocking=False)
    elif hasattr(dst, "key_cache"):
        for i in range(len(dst.key_cache)):
            if dst.key_cache[i].device != device:
                dst.key_cache[i] = dst.key_cache[i].to(device, non_blocking=False)
                dst.value_cache[i] = dst.value_cache[i].to(device, non_blocking=False)
    return dst


def offload_kv_to_cpu(cache_obj: Any) -> Any:
    if hasattr(cache_obj, "layers"):
        for ly in cache_obj.layers:
            if ly.keys is not None:
                ly.keys = ly.keys.detach().cpu()
                ly.values = ly.values.detach().cpu()
    elif hasattr(cache_obj, "key_cache"):
        for i in range(len(cache_obj.key_cache)):
            cache_obj.key_cache[i] = cache_obj.key_cache[i].detach().cpu()
            cache_obj.value_cache[i] = cache_obj.value_cache[i].detach().cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cache_obj


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def get_inv_freq(head_dim: int, rope_theta: float = 1000000.0, model: Any = None) -> torch.Tensor:
    """Return exact RoPE inv_freq [head_dim // 2] in float32 (uses model's rotary_emb if available)."""
    if model is not None:
        base_m = getattr(model, "model", model)
        rot = getattr(base_m, "rotary_emb", None)
        if rot is not None and hasattr(rot, "inv_freq") and rot.inv_freq is not None:
            return rot.inv_freq.detach().to(dtype=torch.float32, device="cpu").clone()
    return 1.0 / (float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))


def apply_rope_1d(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Apply exact RoPE rotation to x [..., seq, head_dim] at float positions [seq]."""
    orig_dtype = x.dtype
    xf = x.float()
    freqs = positions.to(device=x.device, dtype=torch.float32).unsqueeze(-1) * inv_freq.to(device=x.device).unsqueeze(0)
    emb = torch.cat([freqs, freqs], dim=-1)
    while emb.ndim < xf.ndim:
        emb = emb.unsqueeze(0)
    out = xf * torch.cos(emb) + rotate_half(xf) * torch.sin(emb)
    return out.to(orig_dtype)


# =============================================================================
# Exact Post-RoPE Query Extraction & Attention / Phase Analytics
# =============================================================================
@torch.no_grad()
def capture_query_states_per_layer(
    model: Any,
    dec_layers: Sequence[Any],
    last_token_id: int,
    prefix_cache: Any,
    prefix_len: int,
    inv_freq: torch.Tensor,
    clone_fn: Any,
    *,
    position_override: Optional[int] = None,
) -> Dict[int, torch.Tensor]:
    """Capture exact post-RoPE query tensor [1, n_q_heads, 1, head_dim] (float32 on CPU) at every layer."""
    dev = model.device
    pos_val = int(prefix_len if position_override is None else position_override)
    q_by_layer: Dict[int, torch.Tensor] = {}
    handles = []

    for li, layer in enumerate(dec_layers):
        ln_mod = getattr(layer, "input_layernorm", None)
        attn = getattr(layer, "self_attn", None)
        if ln_mod is None or attn is None:
            continue

        def _mk(idx: int, attn_mod: Any):
            def _hook(_m, _inp, out):
                h = out  # [1, 1, hidden]
                q = attn_mod.q_proj(h)
                n_qh = getattr(attn_mod, "num_heads", getattr(model.config, "num_attention_heads"))
                hd = q.shape[-1] // n_qh
                q = q.view(1, 1, n_qh, hd)
                q_norm = getattr(attn_mod, "q_norm", None)
                if q_norm is not None:
                    q = q_norm(q)
                q = q.transpose(1, 2)  # [1, n_qh, 1, hd]
                pos_t = torch.tensor([float(pos_val)], dtype=torch.float32, device=q.device)
                q_rot = apply_rope_1d(q, pos_t, inv_freq)
                q_by_layer[idx] = q_rot.detach().float().cpu()
            return _hook

        handles.append(ln_mod.register_forward_hook(_mk(li, attn)))

    c_tmp = clone_kv_to_device(prefix_cache, dev, clone_fn)
    try:
        pos_ids = torch.tensor([[pos_val]], dtype=torch.long, device=dev)
        with torch.inference_mode():
            model(
                input_ids=torch.tensor([[last_token_id]], dtype=torch.long, device=dev),
                position_ids=pos_ids,
                past_key_values=c_tmp,
                use_cache=False,
                logits_to_keep=1,
            )
    finally:
        for h in handles:
            h.remove()
        free_kv(c_tmp)

    return q_by_layer


def repeat_kv_heads(k: torch.Tensor, n_q_heads: int) -> torch.Tensor:
    """Expand [1, n_kv, S, D] -> [1, n_q, S, D] for GQA."""
    n_kv = k.shape[1]
    if n_kv == n_q_heads:
        return k
    rep = n_q_heads // n_kv
    return k.repeat_interleave(rep, dim=1)


def compute_attn_stats(
    q_l: torch.Tensor,            # [1, n_qh, 1, D] float32
    k_l: torch.Tensor,            # [1, n_kv, S, D] float32/bf16
    poll_mask: torch.Tensor,      # [S] bool
    *,
    bias_1d: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Compute exact per-head logits, attention probs, polluted mass, and entropy (on k_l's device for GPU speed)."""
    work_dev = k_l.device
    qf = q_l.to(device=work_dev, dtype=torch.float32)
    kf = repeat_kv_heads(k_l.float(), qf.shape[1])
    hd = qf.shape[-1]
    logits = torch.matmul(qf, kf.transpose(-2, -1)).squeeze(0).squeeze(1) / math.sqrt(float(hd))  # [n_qh, S]
    if bias_1d is not None:
        logits = logits + bias_1d.to(device=work_dev, dtype=torch.float32).unsqueeze(0)
    probs = torch.softmax(logits, dim=-1)  # [n_qh, S]
    log_p = torch.log_softmax(logits, dim=-1)
    entropy = -(probs * log_p).sum(dim=-1)  # [n_qh]
    pm = poll_mask.to(device=work_dev)
    poll_mass_per_head = probs[:, pm].sum(dim=-1) if bool(pm.any()) else torch.zeros(probs.shape[0], device=work_dev)
    poll_logit_mean = logits[:, pm].mean(dim=-1) if bool(pm.any()) else torch.zeros(probs.shape[0], device=work_dev)
    return {
        "logits": logits.cpu(),
        "probs": probs.cpu(),
        "entropy": entropy.cpu(),
        "poll_mass_per_head": poll_mass_per_head.cpu(),
        "poll_logit_mean": poll_logit_mean.cpu(),
    }


def compute_chiral_phase_decomposition(
    q_l: torch.Tensor,          # [1, n_qh, 1, D] float32
    k_l: torch.Tensor,          # [1, n_kv, S, D] float32
    span_mask: torch.Tensor,    # [S] bool
) -> Dict[str, torch.Tensor]:
    """Exact 2D RoPE subspace decomposition (Exp 6).

    For rotate_half convention: pair j uses (x[..., j], x[..., j + D/2]).
    Rotating k by angle alpha = delta * theta_j gives:
      k'_re = k_re cos(a) - k_im sin(a)
      k'_im = k_im cos(a) + k_re sin(a)
    So q . k'(a) = sum_j [ (q_re k_re + q_im k_im) cos(a) + (q_im k_re - q_re k_im) sin(a) ]
                 = sum_j a_j cos(phi_j + a)
                 = sum_j [ a_j cos(phi_j) cos(a) - a_j sin(phi_j) sin(a) ]
    where:
      even_j = a_j cos(phi_j) = q_re k_re + q_im k_im
      odd_j  = a_j sin(phi_j) = q_re k_im - q_im k_re  (so -odd_j * sin(a) is the exact odd term!)
      phi_j  = atan2(odd_j, even_j),  a_j = sqrt(even_j^2 + odd_j^2).
    """
    work_dev = k_l.device
    qf = q_l.to(device=work_dev, dtype=torch.float32)
    kf = repeat_kv_heads(k_l.float(), qf.shape[1])
    sm = span_mask.to(device=work_dev)
    if not bool(sm.any()):
        half = qf.shape[-1] // 2
        z = torch.zeros(half, dtype=torch.float32)
        return {"even_mean": z, "odd_mean": z, "amp_mean": z, "phi_mean": z}

    k_sub = kf[0, :, sm, :]  # [n_qh, S_sub, D]
    q_sub = qf[0, :, 0:1, :]  # [n_qh, 1, D]
    half = qf.shape[-1] // 2
    scale = 1.0 / math.sqrt(float(qf.shape[-1]))

    q_re, q_im = q_sub[..., :half], q_sub[..., half:]
    k_re, k_im = k_sub[..., :half], k_sub[..., half:]

    even_j = (q_re * k_re + q_im * k_im) * scale  # [n_qh, S_sub, half]
    odd_j = (q_re * k_im - q_im * k_re) * scale   # [n_qh, S_sub, half]
    amp_j = torch.sqrt((even_j * even_j + odd_j * odd_j).clamp(min=1e-12))
    phi_j = torch.atan2(odd_j, even_j)

    return {
        "even_mean": even_j.mean(dim=(0, 1)).cpu(),
        "odd_mean": odd_j.mean(dim=(0, 1)).cpu(),
        "amp_mean": amp_j.mean(dim=(0, 1)).cpu(),
        "phi_mean": phi_j.mean(dim=(0, 1)).cpu(),
    }


# =============================================================================
# Unified Selective RoPE Operator (Exps 1, 2, 4, 5, 9, 10, 11, 13, 14, 15, 16)
# =============================================================================
@torch.no_grad()
def apply_rope_shift_selective_inplace(
    past_key_values: Any,
    spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    delta_pos: float = -4096.0,
    inv_freq: Optional[torch.Tensor] = None,
    rope_theta: float = 1000000.0,
    start_layer: Optional[int] = None,
    end_layer: Optional[int] = None,
    start_layer_frac: float = 0.15,
    freq_band: Optional[Tuple[int, int]] = None,
    kv_head_mask: Optional[torch.Tensor] = None,   # [n_layers, n_kv_heads] bool or float
    use_soft_prob: bool = True,
    clamp_to_zero: bool = False,
) -> None:
    """Generalized surgical RoPE rotation operator.

    Supports:
      - Layer window `[start_layer, end_layer)` (Exp 10)
      - Frequency band `[f0, f1)` out of `[0, head_dim // 2)` (Exp 2)
      - Per-layer KV-head mask (Exps 4, 16)
      - Continuous soft probability `delta_pos * prob` vs hard `delta_pos` (Exp 13)
      - `clamp_to_zero=True`: rotates each token at position `t` by `-t` (Exp 11)
    """
    if not spans:
        return
    n_layers, mode = iter_kv_layers(past_key_values)
    l0 = int(n_layers * start_layer_frac) if start_layer is None else max(0, int(start_layer))
    l1 = n_layers if end_layer is None else min(n_layers, int(end_layer))
    if l0 >= l1:
        return

    head_dim = get_k_tensor(past_key_values, l0, mode).shape[-1]
    half = head_dim // 2
    base_freq = get_inv_freq(head_dim, rope_theta) if inv_freq is None else inv_freq.detach().float().cpu()

    freq_mask = torch.ones((half,), dtype=torch.float32)
    if freq_band is not None:
        f0, f1 = max(0, int(freq_band[0])), min(half, int(freq_band[1]))
        freq_mask.zero_()
        freq_mask[f0:f1] = 1.0
    masked_freq = base_freq * freq_mask

    for li in range(l0, l1):
        kt = get_k_tensor(past_key_values, li, mode)
        n_kv, seq_len = kt.shape[1], kt.shape[2]
        freqs_dev = masked_freq.to(device=kt.device)
        if kv_head_mask is not None:
            hm = kv_head_mask[li].to(device=kt.device, dtype=torch.float32).view(1, n_kv, 1, 1)
        else:
            hm = None

        for (ts, te), prob in spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s >= e:
                continue
            k_seg = kt[:, :, s:e, :].float()
            if clamp_to_zero:
                # Rotate each token at index t by -t (or -t * prob)
                pos_shifts = -torch.arange(s, e, dtype=torch.float32, device=kt.device)
                if use_soft_prob:
                    pos_shifts = pos_shifts * float(prob)
                angles = pos_shifts.unsqueeze(-1) * freqs_dev.unsqueeze(0)  # [len, half]
                emb = torch.cat([angles, angles], dim=-1).view(1, 1, e - s, head_dim)
            else:
                shift = float(delta_pos) * (float(prob) if use_soft_prob else 1.0)
                angles = shift * freqs_dev
                emb = torch.cat([angles, angles], dim=-1).view(1, 1, 1, head_dim)

            cos_v, sin_v = torch.cos(emb), torch.sin(emb)
            k_rot = k_seg * cos_v + rotate_half(k_seg) * sin_v
            if hm is not None:
                k_rot = k_seg * (1.0 - hm) + k_rot * hm
            kt[:, :, s:e, :].copy_(k_rot.to(kt.dtype))


# =============================================================================
# Exp 3: Isometric Random-Phase Block-Orthogonal Control
# =============================================================================
@torch.no_grad()
def apply_random_phase_block_orthogonal_inplace(
    past_key_values: Any,
    spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    start_layer_frac: float = 0.15,
    seed: int = 42,
) -> None:
    """Apply strictly norm-preserving independent random 2D rotation alpha_j ~ U[-pi, pi] per freq j (Exp 3)."""
    if not spans:
        return
    n_layers, mode = iter_kv_layers(past_key_values)
    l0 = int(n_layers * start_layer_frac)
    head_dim = get_k_tensor(past_key_values, l0, mode).shape[-1]
    half = head_dim // 2
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    for li in range(l0, n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        seq_len = kt.shape[2]
        # Random phase per frequency subspace (shared across span tokens like RoPE, but directionless)
        alphas = (torch.rand((half,), generator=gen, dtype=torch.float32) * 2.0 - 1.0) * math.pi
        emb = torch.cat([alphas, alphas], dim=-1).to(device=kt.device).view(1, 1, 1, head_dim)
        cos_v, sin_v = torch.cos(emb), torch.sin(emb)
        for (ts, te), _ in spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                k_seg = kt[:, :, s:e, :].float()
                k_rot = k_seg * cos_v + rotate_half(k_seg) * sin_v
                kt[:, :, s:e, :].copy_(k_rot.to(kt.dtype))


# =============================================================================
# Exp 11: Dual-Space Relative-Position Shift (Non-Polluted Keys + Decoding Query)
# =============================================================================
@torch.no_grad()
def apply_dual_shift_non_polluted_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    delta_pos: float = 4096.0,
    inv_freq: Optional[torch.Tensor] = None,
    rope_theta: float = 1000000.0,
    start_layer: int = 0,
) -> None:
    """Shift ALL NON-POLLUTED keys by +delta_pos while leaving polluted keys untouched (Exp 11).

    When paired with decoding queries shifted by +delta_pos, relative distances satisfy:
      - Clean <-> Clean: invariant
      - Query <-> Clean: invariant
      - Query <-> Polluted: (t_q + delta_pos) - t_poll = (t_q - t_poll) + delta_pos (identical to D5 -delta_pos!)
    """
    n_layers, mode = iter_kv_layers(past_key_values)
    seq_len = get_k_tensor(past_key_values, start_layer, mode).shape[2]
    poll_mask = torch.zeros((seq_len,), dtype=torch.bool)
    for (ts, te), _ in polluted_spans:
        s, e = max(0, int(ts)), min(seq_len, int(te))
        if s < e:
            poll_mask[s:e] = True
    clean_spans: List[Tuple[Tuple[int, int], float]] = []
    in_seg = False
    seg_s = 0
    for i in range(seq_len):
        if not bool(poll_mask[i]) and not in_seg:
            seg_s = i
            in_seg = True
        elif bool(poll_mask[i]) and in_seg:
            clean_spans.append(((seg_s, i), 1.0))
            in_seg = False
    if in_seg:
        clean_spans.append(((seg_s, seq_len), 1.0))

    apply_rope_shift_selective_inplace(
        past_key_values,
        clean_spans,
        delta_pos=float(delta_pos),
        inv_freq=inv_freq,
        rope_theta=rope_theta,
        start_layer=start_layer,
        use_soft_prob=False,
    )


def greedy_decode_shifted_pos(
    model: Any,
    tok: Any,
    last_token_id: int,
    cache: Any,
    *,
    start_pos: int,
    max_new_tokens: int = 192,
    eos_ids: Optional[set] = None,
) -> str:
    """Greedy decode with explicit monotonically increasing position_ids starting at `start_pos`."""
    dev = model.device
    if eos_ids is None:
        eos_ids = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
        for extra in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>"):
            tid = tok.convert_tokens_to_ids(extra)
            if isinstance(tid, int) and tid >= 0:
                eos_ids.add(tid)
    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []
    pos = int(start_pos)
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            pos_ids = torch.tensor([[pos]], dtype=torch.long, device=dev)
            out = model(
                input_ids=cur_token,
                position_ids=pos_ids,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = out.past_key_values
            nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
            pos += 1
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            cur_token = torch.tensor([[nxt]], dtype=torch.long, device=dev)
    return tok.decode(gen_ids, skip_special_tokens=True)


# =============================================================================
# Exp 12: Non-Isometric & Alternative Key/Value Perturbation Controls
# =============================================================================
@torch.no_grad()
def apply_non_isometric_control_inplace(
    past_key_values: Any,
    spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    mode_name: str,
    gamma: float = 0.5,
    start_layer_frac: float = 0.15,
    seed: int = 42,
) -> None:
    """Apply alternative Key/Value perturbations for Exp 12 isometry ablation.

    Supported `mode_name`:
      - `flip_180`: k' = -k (global 180-deg rotation on all frequencies; flips negative dot products positive!)
      - `key_norm_shrink`: k' = gamma * k (non-isometric norm shrinkage)
      - `isotropic_ortho`: k' = k @ Q where Q ~ Haar O(head_dim) (isometric but destroys RoPE 2D subspaces)
      - `value_shrink`: v' = gamma * v (keys untouched)
    """
    if not spans:
        return
    n_layers, kv_mode = iter_kv_layers(past_key_values)
    l0 = int(n_layers * start_layer_frac)
    head_dim = get_k_tensor(past_key_values, l0, kv_mode).shape[-1]
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    for li in range(l0, n_layers):
        kt = get_k_tensor(past_key_values, li, kv_mode)
        vt = get_v_tensor(past_key_values, li, kv_mode)
        seq_len = kt.shape[2]
        q_mat = None
        if mode_name == "isotropic_ortho":
            rand_m = torch.randn((head_dim, head_dim), generator=gen, dtype=torch.float32)
            q_mat, _ = torch.linalg.qr(rand_m)
            q_mat = q_mat.to(device=kt.device)

        for (ts, te), _ in spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s >= e:
                continue
            if mode_name == "flip_180":
                kt[:, :, s:e, :].neg_()
            elif mode_name == "key_norm_shrink":
                kt[:, :, s:e, :].mul_(float(gamma))
            elif mode_name == "isotropic_ortho":
                k_seg = kt[:, :, s:e, :].float()
                kt[:, :, s:e, :].copy_(torch.matmul(k_seg, q_mat).to(kt.dtype))
            elif mode_name == "value_shrink":
                vt[:, :, s:e, :].mul_(float(gamma))
            else:
                raise ValueError(f"Unknown non-isometric control mode: {mode_name}")


# =============================================================================
# Exps 4 & 8: 4-Bucket Attention Mass Conservation & Clean-Relevant Internal KL
# =============================================================================
def compute_bucket_mass_and_clean_kl(
    probs_ref: torch.Tensor,      # [n_qh, S]
    probs_new: torch.Tensor,      # [n_qh, S] (or shorter if Delete-and-Shift; pass clean indices if needed)
    sink_mask: torch.Tensor,      # [S] bool
    clean_mask: torch.Tensor,     # [S] bool
    poll_mask: torch.Tensor,      # [S] bool
    recent_mask: torch.Tensor,    # [S] bool
    *,
    clean_indices_new: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Compute 4-bucket attention mass shifts and KL(P_clean_ref || P_clean_new)."""
    eps = 1e-9
    p_ref = probs_ref.float()
    p_new = probs_new.float()

    def _mass(p: torch.Tensor, m: torch.Tensor) -> float:
        return float(p[:, m].sum(dim=-1).mean().item()) if bool(m.any()) else 0.0

    ref_b = {
        "sink": _mass(p_ref, sink_mask),
        "clean": _mass(p_ref, clean_mask),
        "poll": _mass(p_ref, poll_mask),
        "recent": _mass(p_ref, recent_mask),
    }
    if p_new.shape[-1] == p_ref.shape[-1]:
        new_b = {
            "sink": _mass(p_new, sink_mask),
            "clean": _mass(p_new, clean_mask),
            "poll": _mass(p_new, poll_mask),
            "recent": _mass(p_new, recent_mask),
        }
        q_c_new = p_new[:, clean_mask]
    else:
        # Handle physically compressed KV (e.g. Delete-and-Shift)
        new_b = {"sink": float("nan"), "clean": float("nan"), "poll": 0.0, "recent": float("nan")}
        q_c_new = p_new[:, clean_indices_new] if clean_indices_new is not None else None

    kl_clean = float("nan")
    if bool(clean_mask.any()) and q_c_new is not None and q_c_new.shape == p_ref[:, clean_mask].shape:
        p_c_ref = p_ref[:, clean_mask]
        p_c_ref = (p_c_ref + eps) / (p_c_ref.sum(dim=-1, keepdim=True) + eps * p_c_ref.shape[-1])
        p_c_new = (q_c_new + eps) / (q_c_new.sum(dim=-1, keepdim=True) + eps * q_c_new.shape[-1])
        kl_clean = float((p_c_ref * (torch.log(p_c_ref) - torch.log(p_c_new))).sum(dim=-1).mean().item())

    return {
        "ref_sink": ref_b["sink"],
        "ref_clean": ref_b["clean"],
        "ref_poll": ref_b["poll"],
        "ref_recent": ref_b["recent"],
        "new_sink": new_b["sink"],
        "new_clean": new_b["clean"],
        "new_poll": new_b["poll"],
        "new_recent": new_b["recent"],
        "delta_sink": new_b["sink"] - ref_b["sink"],
        "delta_clean": new_b["clean"] - ref_b["clean"],
        "delta_poll": new_b["poll"] - ref_b["poll"],
        "delta_recent": new_b["recent"] - ref_b["recent"],
        "clean_internal_kl": kl_clean,
    }


# =============================================================================
# Exp 15: Autoregressive Step-K Reversal & Per-Step A_poll(t)
# =============================================================================
def greedy_decode_with_step_k_reversal(
    model: Any,
    tok: Any,
    last_token_id: int,
    cache: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    delta_pos: float = -4096.0,
    inv_freq: Optional[torch.Tensor] = None,
    rope_theta: float = 1000000.0,
    start_layer_frac: float = 0.15,
    revert_at_step: int = -1,
    max_new_tokens: int = 192,
    eos_ids: Optional[set] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Decode with D5 already applied, optionally reverting via R(-delta_pos * p) after `revert_at_step` tokens."""
    dev = model.device
    if eos_ids is None:
        eos_ids = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
        for extra in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>"):
            tid = tok.convert_tokens_to_ids(extra)
            if isinstance(tid, int) and tid >= 0:
                eos_ids.add(tid)

    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []
    reverted = False

    with torch.no_grad():
        for step in range(max_new_tokens):
            if revert_at_step >= 0 and step == revert_at_step and not reverted and polluted_spans:
                # Exact algebraic inverse: R(-delta_pos * prob)
                apply_rope_shift_selective_inplace(
                    cache,
                    polluted_spans,
                    delta_pos=-float(delta_pos),
                    inv_freq=inv_freq,
                    rope_theta=rope_theta,
                    start_layer_frac=start_layer_frac,
                    use_soft_prob=True,
                )
                reverted = True

            out = model(input_ids=cur_token, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            cur_token = torch.tensor([[nxt]], dtype=torch.long, device=dev)

    return tok.decode(gen_ids, skip_special_tokens=True), {
        "n_tokens": len(gen_ids),
        "reverted": bool(reverted),
        "revert_at_step": int(revert_at_step),
    }


# =============================================================================
# Exp 16: Functional Circuit Probe (Induction/Copy Heads vs Global Semantic Heads)
# =============================================================================
@torch.no_grad()
def probe_induction_head_scores(
    model: Any,
    dec_layers: Sequence[Any],
    inv_freq: torch.Tensor,
    *,
    seq_block_len: int = 24,
    n_repeats: int = 3,
    seed: int = 123,
) -> Dict[str, Any]:
    """Identify Induction/Copy Heads via zero-cost repeated random token sequence [B | B | B].

    For each layer & KV-head group, measures mean attention mass from token `t` in repeat 2+
    back to `t - seq_block_len + 1` (classic Olsson et al. induction-head score).
    Returns `kv_induction_scores` [n_layers, n_kv_heads] and binary masks for top-20% Induction vs Semantic heads.
    """
    dev = model.device
    vocab_size = int(getattr(model.config, "vocab_size", 32000))
    rng = np.random.default_rng(seed)
    # Sample mid-range token IDs to avoid special tokens
    lo, hi = min(500, vocab_size // 4), min(vocab_size - 500, max(2000, vocab_size // 2))
    block = rng.integers(lo, hi, size=(seq_block_len,), dtype=np.int64).tolist()
    seq = [1] + block * n_repeats  # [1 + 3*L]
    ids = torch.tensor([seq], dtype=torch.long, device=dev)
    S = len(seq)

    n_layers = len(dec_layers)
    n_qh = int(getattr(model.config, "num_attention_heads"))
    n_kv = int(getattr(model.config, "num_key_value_heads", n_qh))
    q_per_kv = max(1, n_qh // n_kv)

    # Capture input_layernorm outputs for full sequence
    ln_buf: Dict[int, torch.Tensor] = {}
    handles = []
    for li, layer in enumerate(dec_layers):
        ln_mod = getattr(layer, "input_layernorm", None)
        if ln_mod is not None:
            def _mk(idx: int):
                def _h(_m, _inp, out):
                    ln_buf[idx] = out.detach()
                return _h
            handles.append(ln_mod.register_forward_hook(_mk(li)))

    try:
        with torch.inference_mode():
            out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        kv = out.past_key_values
        _, kv_mode = iter_kv_layers(kv)
        pos_t = torch.arange(S, dtype=torch.float32, device=dev)
        causal_mask = torch.triu(torch.full((S, S), float("-inf"), device=dev), diagonal=1)

        ind_scores_q = torch.zeros((n_layers, n_qh), dtype=torch.float32)
        for li in range(n_layers):
            if li not in ln_buf:
                continue
            attn = dec_layers[li].self_attn
            h = ln_buf[li]
            q = attn.q_proj(h)
            hd = q.shape[-1] // n_qh
            q = q.view(1, S, n_qh, hd)
            q_norm = getattr(attn, "q_norm", None)
            if q_norm is not None:
                q = q_norm(q)
            q = apply_rope_1d(q.transpose(1, 2), pos_t, inv_freq).float()  # [1, n_qh, S, hd]
            k = repeat_kv_heads(get_k_tensor(kv, li, kv_mode).float().to(dev), n_qh)  # [1, n_qh, S, hd]
            logits = torch.matmul(q, k.transpose(-2, -1))[0] / math.sqrt(float(hd)) + causal_mask.unsqueeze(0)
            probs = torch.softmax(logits, dim=-1)  # [n_qh, S, S]

            # Induction target: query at 1 + L + j attends to key at 1 + j + 1
            vals = []
            for rep in range(1, n_repeats):
                for j in range(seq_block_len - 1):
                    q_pos = 1 + rep * seq_block_len + j
                    k_pos = 1 + (rep - 1) * seq_block_len + j + 1
                    vals.append(probs[:, q_pos, k_pos])
            if vals:
                ind_scores_q[li] = torch.stack(vals, dim=-1).mean(dim=-1).cpu()
        free_kv(kv)
    finally:
        for h in handles:
            h.remove()
        ln_buf.clear()

    # Aggregate Q-head induction scores into KV-head groups (since D5 rotates K in KV-head space)
    kv_scores = ind_scores_q.view(n_layers, n_kv, q_per_kv).mean(dim=-1)  # [n_layers, n_kv]
    flat = kv_scores.reshape(-1)
    thresh = float(torch.quantile(flat, 0.80).item())
    induction_kv_mask = kv_scores >= thresh
    semantic_kv_mask = ~induction_kv_mask
    return {
        "q_induction_scores": ind_scores_q,
        "kv_induction_scores": kv_scores,
        "induction_kv_mask": induction_kv_mask,
        "semantic_kv_mask": semantic_kv_mask,
        "top20_threshold": thresh,
    }


# =============================================================================
# Exp 5: Failure-Mode Taxonomy Classifier (Hijacking vs Degenerate/Gibberish)
# =============================================================================
def classify_failure_mode(
    raw_txt: str,
    is_correct: bool,
    polluted_texts: Sequence[str],
) -> str:
    """Classify output into `correct`, `degenerate_loop_or_gibberish`, `polluted_hijack`, or `other_wrong`."""
    if is_correct:
        return "correct"
    txt = (raw_txt or "").strip()
    if len(txt) < 3:
        return "degenerate_loop_or_gibberish"

    # Detect repetition loops (e.g. same 3-gram repeated >= 4 times) or non-ASCII garble bursts
    tokens = re.findall(r"\S+", txt)
    if len(tokens) >= 12:
        trigrams = [tuple(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
        uniq_ratio = len(set(trigrams)) / max(1, len(trigrams))
        if uniq_ratio < 0.35:
            return "degenerate_loop_or_gibberish"
    if re.search(r"(.)\1{9,}", txt):
        return "degenerate_loop_or_gibberish"

    # Check lexical overlap with polluted turn content (e.g. tool names / arguments from polluted turns)
    poll_blob = " ".join(str(x) for x in polluted_texts).lower()
    poll_words = {w for w in re.findall(r"[a-z_][a-z0-9_]{3,}", poll_blob)}
    out_words = {w for w in re.findall(r"[a-z_][a-z0-9_]{3,}", txt.lower())}
    common_stop = {"true", "false", "none", "null", "name", "arguments", "content", "role", "tool", "call", "assistant", "user"}
    overlap = (poll_words - common_stop) & (out_words - common_stop)
    if len(overlap) >= 2:
        return "polluted_hijack"
    return "other_wrong"


def sample_random_clean_spans(
    prefix_len: int,
    poll_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    sink_keep: int = 32,
    recent_keep: int = 32,
    seed: int = 42,
) -> List[Tuple[Tuple[int, int], float]]:
    """Sample a matched-length random clean span outside polluted spans, sink, and recent query."""
    total_poll = sum(max(0, int(e) - int(s)) for (s, e), _ in poll_spans)
    if total_poll <= 0 or prefix_len <= sink_keep + recent_keep + 4:
        return []
    occupied = np.zeros(prefix_len, dtype=bool)
    occupied[:sink_keep] = True
    occupied[max(0, prefix_len - recent_keep) :] = True
    for (s, e), _ in poll_spans:
        occupied[max(0, int(s)) : min(prefix_len, int(e))] = True

    free_runs: List[Tuple[int, int]] = []
    i = 0
    while i < prefix_len:
        if not occupied[i]:
            j = i
            while j < prefix_len and not occupied[j]:
                j += 1
            if j - i >= 4:
                free_runs.append((i, j))
            i = j
        else:
            i += 1
    if not free_runs:
        return []

    rng = np.random.default_rng(seed)
    rem = total_poll
    out: List[Tuple[Tuple[int, int], float]] = []
    order = rng.permutation(len(free_runs))
    for idx in order:
        if rem <= 0:
            break
        rs, re_ = free_runs[int(idx)]
        take = min(rem, re_ - rs)
        start = int(rng.integers(rs, re_ - take + 1)) if (re_ - rs) > take else rs
        out.append(((start, start + take), 1.0))
        rem -= take
    out.sort(key=lambda x: x[0][0])
    return out
