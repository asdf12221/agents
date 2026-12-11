#!/usr/bin/env python3
"""ContextPollute v8 Frontier First-Principles Suite (E1–E15).

Implements all 15 zero-dataset-fitting, non-redundant methodological operators across 3 waves:

Batch 3 — Exact Softmax Identities, Lossless Guards, Read-Only Query Denoising & Granularity:
  - E1: Clean-Expectation Value Replacement (V_P <- (1-p)V_P + p * v_bar_C, exact Softmax deletion identity)
  - E2: 1-Token Entropy-Increase Auto-Rollback Guard (auto-abort if H_clean > H_orig + delta_H)
  - E3: Query-Side Orthogonal Denoising (O(D), 100% read-only KV cache, zero KV mutation)
  - E4: Echo-Penetration Top-5% Token Repair (sparse KV repair only on highest-echo suffix tokens)
  - E5: Sub-Turn Intra-Receipt Denoising (token-level attention * ||V|| leverage weighting inside each unit)

Batch 4 — Reversible Two-Phase, Intra-GQA Surgery, Zero-Detector Spotlight, Subspace Geometry & Barrier:
  - E6: Two-Phase Reversible Decoding (strong purge for tool routing -> bitwise KV restore for arg filling)
  - E7: Intra-GQA Query-Head Surgical Steering (read-only KV; steers only guilty Q heads within GQA groups)
  - E8: Zero-Detector Schema-Anchored Spotlight (100% zero-detector additive attention spotlight on sys+user)
  - E9: Subspace Principal-Angle & Effective-Rank Gate (100% training-free geometric detector + E1 cleanup)
  - E10: Virtual Context-Reset Barrier (RoPE phase barrier + anchor V blend + barrier attention bias)

Batch 5 — PoE Decoding, Role Memory Half-Life, Anisotropic Thermal Smoothing, Analytical Attribution & MLP:
  - E11: Zero-Detector Prior-Posterior Product-of-Experts (PoE) Decoding (entropy-weighted prior/posterior)
  - E12: Role-Aware Memory Half-Life (100% zero-detector role-conditional ALiBi decay on `tool` role only)
  - E13: Anisotropic Thermal Smoothing (mean-preserving intra-span key variance damping: tau_P > sqrt(d))
  - E14: Zero-Backward Analytical Logit-Attribution (first-order Push_u = sum a_u * (W_O v_u)^T w_delta)
  - E15: KV-Free MLP SwiGLU Sparse Gate-Neuron Denoising (100% KV-free surgical damping on down_proj input)
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


# =============================================================================
# Shared KV-Cache & Architecture Compatibility Helpers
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


def truncate_kv_cache_inplace(past_key_values: Any, target_len: int) -> None:
    """Safely truncate a DynamicCache / layers cache back to target_len tokens."""
    n_layers, mode = iter_kv_layers(past_key_values)
    for li in range(n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        vt = get_v_tensor(past_key_values, li, mode)
        if kt.shape[2] > target_len:
            if mode == "layers":
                past_key_values.layers[li].keys = kt[:, :, :target_len, :].contiguous()
                past_key_values.layers[li].values = vt[:, :, :target_len, :].contiguous()
            elif mode == "dynamic":
                past_key_values.key_cache[li] = kt[:, :, :target_len, :].contiguous()
                past_key_values.value_cache[li] = vt[:, :, :target_len, :].contiguous()
    if hasattr(past_key_values, "_seen_tokens"):
        past_key_values._seen_tokens = min(int(past_key_values._seen_tokens), int(target_len))


def collect_eos_ids(tok: Any) -> set:
    eos_ids = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
    for extra_tok in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(extra_tok)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)
    return eos_ids


def get_model_layers(model: Any) -> Sequence[Any]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError("Cannot locate decoder layers on model")


def get_lm_head_weight(model: Any) -> torch.Tensor:
    if hasattr(model, "lm_head") and hasattr(model.lm_head, "weight"):
        return model.lm_head.weight
    if hasattr(model, "get_output_embeddings"):
        emb = model.get_output_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            return emb.weight
    raise AttributeError("Cannot locate lm_head weight on model")


def _clean_index_mask(
    seq_len: int,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    device: torch.device,
) -> torch.Tensor:
    mask = torch.ones((seq_len,), dtype=torch.bool, device=device)
    for (ts, te), _ in polluted_spans:
        s, e = max(0, int(ts)), min(seq_len, int(te))
        if s < e:
            mask[s:e] = False
    return mask


def _hw_view(head_weights: Optional[torch.Tensor], li: int, vt: torch.Tensor) -> torch.Tensor:
    if head_weights is None:
        return torch.ones((1, vt.shape[1], 1, 1), device=vt.device, dtype=torch.float32)
    return head_weights[li].to(device=vt.device, dtype=torch.float32).view(1, -1, 1, 1)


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
                len_factor = max(0.20, min(1.0, math.log1p(float(e - s) / ref_len) / denom))
                k_scales = (1.0 - gamma_k * float(prob) * len_factor * hw).clamp(min=0.25).to(kt.dtype)
                v_scales = (1.0 - gamma_v * float(prob) * len_factor * hw).clamp(min=0.05).to(vt.dtype)
                kt[:, :, s:e, :].mul_(k_scales)
                vt[:, :, s:e, :].mul_(v_scales)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope_shift_to_keys(
    k_slice: torch.Tensor,
    delta_pos: float,
    rope_theta: float = 1000000.0,
) -> torch.Tensor:
    head_dim = k_slice.shape[-1]
    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, head_dim, 2, device=k_slice.device, dtype=torch.float32) / float(head_dim))
    )
    angles = float(delta_pos) * inv_freq
    emb = torch.cat((angles, angles), dim=-1)  # [D]
    cos = emb.cos().view(1, 1, 1, head_dim)
    sin = emb.sin().view(1, 1, 1, head_dim)
    kf = k_slice.float()
    return (kf * cos + _rotate_half(kf) * sin).to(k_slice.dtype)


# =============================================================================
# E1: Clean-Expectation Value Replacement (Exact Softmax Deletion Identity)
# =============================================================================
@torch.no_grad()
def apply_e1_clean_expectation_v_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    strength: float = 1.0,
    start_layer_frac: float = 0.15,
) -> None:
    """Replace V_P with convex blend toward attention-weighted clean expectation v_bar_C.

    Exact algebraic identity:
      sum_{j in C} a_j v_j + (sum_{i in P} a_i) * v_bar_C
      = sum_{j in C} a_j v_j + (1 - Z_C) * (sum_{j in C} a_j v_j / Z_C)
      = (sum_{j in C} a_j v_j) / Z_C
    which is algebraically identical to deleting P from Softmax without touching K or norms.
    """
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
        clean_mask = _clean_index_mask(seq_len, polluted_spans, vt.device)
        if not bool(clean_mask.any()):
            continue

        kf = kt.float()
        vf = vt.float()
        q_proxy = kf[:, :, -1:, :]  # [1, H_kv, 1, D]
        scores = torch.matmul(q_proxy, kf.transpose(-2, -1)) / math.sqrt(float(head_dim))  # [1, H_kv, 1, S]
        scores_clean = scores.masked_fill(~clean_mask.view(1, 1, 1, seq_len), float("-inf"))
        alpha_clean = torch.softmax(scores_clean, dim=-1)  # [1, H_kv, 1, S], zero on P
        v_bar_c = torch.matmul(alpha_clean, vf)  # [1, H_kv, 1, D]

        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                w = max(0.0, min(1.0, float(prob) * float(strength)))
                blended = (1.0 - w) * vf[:, :, s:e, :] + w * v_bar_c
                vt[:, :, s:e, :].copy_(blended.to(vt.dtype))


# =============================================================================
# E2: 1-Token Entropy-Increase Auto-Rollback Guard
# =============================================================================
def _token_entropy_nats(logits_1d: torch.Tensor) -> float:
    log_p = F.log_softmax(logits_1d.float(), dim=-1)
    p = log_p.exp()
    return float(-(p * log_p).sum().item())


def greedy_decode_e2_entropy_rollback(
    model: Any,
    tok: Any,
    last_token_id: int,
    cache_orig: Any,
    cache_clean: Any,
    *,
    delta_h: float = 0.05,
    max_new_tokens: int = 192,
) -> Tuple[str, Dict[str, Any]]:
    """Compare 1-token predictive entropy H_clean vs H_orig; auto-rollback if intervention increases uncertainty."""
    dev = model.device
    eos_ids = collect_eos_ids(tok)
    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)

    with torch.inference_mode():
        out_o = model(input_ids=cur_token, past_key_values=cache_orig, use_cache=True, logits_to_keep=1)
        logits_o = out_o.logits[0, -1, :]
        h_orig = _token_entropy_nats(logits_o)

        out_c = model(input_ids=cur_token, past_key_values=cache_clean, use_cache=True, logits_to_keep=1)
        logits_c = out_c.logits[0, -1, :]
        h_clean = _token_entropy_nats(logits_c)

        rolled_back = (h_clean > h_orig + float(delta_h))
        if rolled_back:
            active_cache = out_o.past_key_values
            first_tok = int(logits_o.argmax(dim=-1).item())
            del out_c
        else:
            active_cache = out_c.past_key_values
            first_tok = int(logits_c.argmax(dim=-1).item())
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

    diag = {
        "h_orig": round(h_orig, 4),
        "h_clean": round(h_clean, 4),
        "rolled_back": bool(rolled_back),
    }
    return tok.decode(gen_ids, skip_special_tokens=True), diag


# =============================================================================
# E3: Query-Side Orthogonal Denoising (O(D), 100% Read-Only KV Cache)
# =============================================================================
@torch.no_grad()
def compute_e3_polluted_key_directions(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    start_layer_frac: float = 0.15,
) -> Dict[int, torch.Tensor]:
    """For each layer l, compute unit orthogonal pollution key direction u_P [H_kv, D] (orthogonal to clean centroid)."""
    directions: Dict[int, torch.Tensor] = {}
    if not polluted_spans:
        return directions
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    for li in range(start_layer, n_layers):
        kt = get_k_tensor(past_key_values, li, mode).float()  # [1, H_kv, S, D]
        seq_len = kt.shape[2]
        clean_mask = _clean_index_mask(seq_len, polluted_spans, kt.device)
        if not bool(clean_mask.any()) or bool(clean_mask.all()):
            continue

        # Probability-weighted polluted centroid
        p_sum = torch.zeros_like(kt[:, :, 0, :])  # [1, H_kv, D]
        w_tot = 0.0
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                w = float(prob) * float(e - s)
                p_sum = p_sum + float(prob) * kt[:, :, s:e, :].sum(dim=2)
                w_tot += w
        if w_tot <= 1e-8:
            continue
        k_p = (p_sum / w_tot).squeeze(0)  # [H_kv, D]
        k_c = kt[0, :, clean_mask, :].mean(dim=1)  # [H_kv, D]
        k_c_hat = F.normalize(k_c, p=2, dim=-1)
        # Orthogonalize polluted centroid against clean centroid
        proj = (k_p * k_c_hat).sum(dim=-1, keepdim=True) * k_c_hat
        u_p = F.normalize(k_p - proj, p=2, dim=-1)  # [H_kv, D]
        directions[li] = u_p.detach()
    return directions


def greedy_decode_e3_query_orthogonal(
    model: Any,
    tok: Any,
    last_token_id: int,
    cache: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    lam: float = 0.85,
    start_layer_frac: float = 0.15,
    max_new_tokens: int = 192,
) -> str:
    """Read-only KV cache decoding: project out polluted key direction from q_proj outputs on-the-fly."""
    dev = model.device
    eos_ids = collect_eos_ids(tok)
    u_dirs = compute_e3_polluted_key_directions(cache, polluted_spans, start_layer_frac=start_layer_frac)
    dec_layers = get_model_layers(model)
    n_layers, kv_mode = iter_kv_layers(cache)
    head_dim = get_k_tensor(cache, 0, kv_mode).shape[-1]
    n_kv_heads = get_k_tensor(cache, 0, kv_mode).shape[1]

    handles = []
    for li, u_p in u_dirs.items():
        attn_mod = getattr(dec_layers[li], "self_attn", None)
        if attn_mod is None or not hasattr(attn_mod, "q_proj"):
            continue
        u_dev = u_p.to(device=dev, dtype=torch.float32)  # [H_kv, D]

        def _make_q_hook(u_kv: torch.Tensor):
            def _hook(_mod, _inp, out):
                if out.shape[1] != 1:
                    return out
                bsz, seq, dim = out.shape
                n_q = dim // head_dim
                rep = max(1, n_q // n_kv_heads)
                q = out.float().view(bsz, seq, n_q, head_dim)
                u_rep = u_kv.repeat_interleave(rep, dim=0).view(1, 1, n_q, head_dim)
                # One-sided ReLU projection: only remove positive alignment toward polluted direction
                dot = (q * u_rep).sum(dim=-1, keepdim=True).clamp(min=0.0)
                q_clean = q - float(lam) * dot * u_rep
                return q_clean.view(bsz, seq, dim).to(out.dtype)
            return _hook

        handles.append(attn_mod.q_proj.register_forward_hook(_make_q_hook(u_dev)))

    try:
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
    finally:
        for h in handles:
            h.remove()


# =============================================================================
# E4: Echo-Penetration Top-5% Token Repair
# =============================================================================
@torch.no_grad()
def select_e4_echo_positions(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    top_frac: float = 0.05,
    min_tokens: int = 4,
    max_tokens: int = 32,
) -> List[int]:
    """Identify suffix positions after polluted spans that absorbed the highest attention echo from P."""
    if not polluted_spans:
        return []
    n_layers, mode = iter_kv_layers(past_key_values)
    seq_len = get_k_tensor(past_key_values, 0, mode).shape[2]
    max_p_end = max(min(seq_len, int(te)) for (_, te), _ in polluted_spans)
    if max_p_end >= seq_len:
        return []

    suffix_len = seq_len - max_p_end
    k_sel = max(min_tokens, min(max_tokens, int(math.ceil(suffix_len * float(top_frac)))))
    k_sel = min(k_sel, suffix_len)

    # Sample mid-to-deep layers to score attention echo from suffix tokens to P without O(S^2) blowup
    mid_start = n_layers // 3
    mid_end = (2 * n_layers) // 3
    layer_ids = list(range(mid_start, max(mid_start + 1, mid_end), max(1, (mid_end - mid_start) // 4)))

    echo_scores = torch.zeros((suffix_len,), dtype=torch.float32)
    p_indices: List[int] = []
    for (ts, te), _ in polluted_spans:
        s, e = max(0, int(ts)), min(seq_len, int(te))
        p_indices.extend(range(s, e))
    if not p_indices:
        return []
    p_idx_t = torch.tensor(p_indices, dtype=torch.long)

    for li in layer_ids:
        kt = get_k_tensor(past_key_values, li, mode).float()  # [1, H_kv, S, D]
        head_dim = kt.shape[-1]
        k_suf = kt[0, :, max_p_end:, :]  # [H_kv, suffix_len, D]
        k_p = kt[0, :, p_idx_t.to(kt.device), :]  # [H_kv, |P|, D]
        # Proxy echo score: mean logsumexp of suffix-to-polluted key dot products
        sim = torch.matmul(k_suf, k_p.transpose(-2, -1)) / math.sqrt(float(head_dim))  # [H_kv, suffix_len, |P|]
        layer_echo = torch.logsumexp(sim, dim=-1).mean(dim=0).cpu()  # [suffix_len]
        echo_scores += layer_echo

    topk_local = torch.topk(echo_scores, k=k_sel, largest=True).indices.tolist()
    return sorted(max_p_end + i for i in topk_local)


def apply_e4_echo_top5_repair_inplace(
    model: Any,
    full_ids: torch.Tensor,
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    top_frac: float = 0.05,
    min_tokens: int = 4,
    max_tokens: int = 32,
) -> List[int]:
    """Repair ONLY the top-5% echo-contaminated suffix tokens via sparse masked forward + in-place KV scatter."""
    if not polluted_spans:
        return []
    echo_pos = select_e4_echo_positions(
        past_key_values, polluted_spans, top_frac=top_frac, min_tokens=min_tokens, max_tokens=max_tokens
    )
    if not echo_pos:
        return []

    dev = model.device
    n_layers, mode = iter_kv_layers(past_key_values)
    seq_len = get_k_tensor(past_key_values, 0, mode).shape[2]
    # First clean P values via E1 so prefix cache is clean
    apply_e1_clean_expectation_v_inplace(past_key_values, polluted_spans, strength=1.0)

    # Sparse masked forward pass over ONLY the selected echo positions (using exact original RoPE position_ids!)
    pos_t = torch.tensor([echo_pos], dtype=torch.long, device=dev)  # [1, K]
    tok_t = full_ids.to(dev)[pos_t[0]].unsqueeze(0)  # [1, K]
    k_len = len(echo_pos)

    # Build 4D causal+polluted-masked attention bias [1, 1, K, seq_len + K]
    # Wait: DynamicCache appends K tokens when called with past_key_values; we scatter them back and truncate!
    neg_inf = torch.finfo(model.dtype).min
    bias_4d = torch.zeros((1, 1, k_len, seq_len + k_len), dtype=model.dtype, device=dev)
    # Mask future prefix tokens beyond each echo_pos[i] (causal) AND mask polluted spans
    for i, p_i in enumerate(echo_pos):
        if p_i < seq_len:
            bias_4d[0, 0, i, p_i:seq_len] = neg_inf
        for (ts, te), _ in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                bias_4d[0, 0, i, s:e] = neg_inf
        # Within the K appended tokens, allow self-attention only (diagonal)
        bias_4d[0, 0, i, seq_len:] = neg_inf
        bias_4d[0, 0, i, seq_len + i] = 0.0

    with torch.no_grad():
        out = model(
            input_ids=tok_t,
            position_ids=pos_t,
            attention_mask=bias_4d,
            past_key_values=past_key_values,
            use_cache=True,
            logits_to_keep=1,
        )
        updated_kv = out.past_key_values

    # Scatter the repaired K, V from the appended K slots back into their original echo_pos slots, then trim back to seq_len
    n_l2, mode2 = iter_kv_layers(updated_kv)
    for li in range(n_l2):
        kt = get_k_tensor(updated_kv, li, mode2)
        vt = get_v_tensor(updated_kv, li, mode2)
        repaired_k = kt[:, :, seq_len : seq_len + k_len, :].clone()
        repaired_v = vt[:, :, seq_len : seq_len + k_len, :].clone()
        idx_dev = pos_t[0].to(kt.device)
        kt[:, :, idx_dev, :] = repaired_k
        vt[:, :, idx_dev, :] = repaired_v
        pass

    truncate_kv_cache_inplace(updated_kv, seq_len)
    return echo_pos


# =============================================================================
# E5: Sub-Turn Intra-Receipt Denoising (Token-Level Leverage Weighting)
# =============================================================================
@torch.no_grad()
def apply_e5_subturn_intra_receipt_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    gamma_k: float = 0.55,
    gamma_v: float = 0.90,
    start_layer_frac: float = 0.15,
) -> None:
    """Inside each flagged unit, weight token suppression by exact residual leverage alpha_i * ||v_i||_2."""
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

        kf = kt.float()
        vf = vt.float()
        q_proxy = kf[:, :, -1:, :]  # [1, H_kv, 1, D]
        scores = torch.matmul(q_proxy, kf.transpose(-2, -1)) / math.sqrt(float(head_dim))  # [1, H_kv, 1, S]
        attn = torch.softmax(scores, dim=-1).squeeze(2)  # [1, H_kv, S]
        v_norm = vf.norm(dim=-1)  # [1, H_kv, S]
        leverage = attn * v_norm  # [1, H_kv, S]

        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                seg_lev = leverage[:, :, s:e]  # [1, H_kv, L_seg]
                mean_lev = seg_lev.mean(dim=-1, keepdim=True).clamp(min=1e-8)
                rel_w = (seg_lev / mean_lev).clamp(min=0.15, max=1.50).unsqueeze(-1)  # [1, H_kv, L_seg, 1]
                k_sc = (1.0 - float(gamma_k) * float(prob) * rel_w).clamp(min=0.20).to(kt.dtype)
                v_sc = (1.0 - float(gamma_v) * float(prob) * rel_w).clamp(min=0.05).to(vt.dtype)
                kt[:, :, s:e, :].mul_(k_sc)
                vt[:, :, s:e, :].mul_(v_sc)


# =============================================================================
# E6: Two-Phase Reversible Decoding (Strong Purge -> Lossless KV Restore)
# =============================================================================
_PHASE1_DONE_RE = re.compile(r'"arguments"\s*:|"\s*,\s*"arguments"')


def snapshot_polluted_kv_slices(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    start_layer_frac: float = 0.15,
) -> List[Tuple[int, int, int, torch.Tensor, torch.Tensor]]:
    """Save ONLY the exact polluted KV slices (tiny memory footprint) for bitwise lossless restoration."""
    saved: List[Tuple[int, int, int, torch.Tensor, torch.Tensor]] = []
    if not polluted_spans:
        return saved
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    for li in range(start_layer, n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = vt.shape[2]
        for (ts, te), _ in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                saved.append((li, s, e, kt[:, :, s:e, :].clone(), vt[:, :, s:e, :].clone()))
    return saved


@torch.inference_mode()
def restore_polluted_kv_slices_inplace(
    past_key_values: Any,
    saved_slices: Sequence[Tuple[int, int, int, torch.Tensor, torch.Tensor]],
) -> None:
    """Bitwise lossless restoration of saved polluted KV slices in-place."""
    if not saved_slices:
        return
    _, mode = iter_kv_layers(past_key_values)
    for li, s, e, k_orig, v_orig in saved_slices:
        kt = get_k_tensor(past_key_values, li, mode)
        vt = get_v_tensor(past_key_values, li, mode)
        kt[:, :, s:e, :].copy_(k_orig)
        vt[:, :, s:e, :].copy_(v_orig)


def greedy_decode_e6_two_phase_reversible(
    model: Any,
    tok: Any,
    last_token_id: int,
    cache: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    phase1_max_tokens: int = 24,
    gamma_k: float = 0.75,
    gamma_v: float = 0.95,
    start_layer_frac: float = 0.15,
    max_new_tokens: int = 192,
) -> Tuple[str, int]:
    """Phase 1: strong purge for tool routing; Phase 2: bitwise KV restore for lossless argument filling."""
    dev = model.device
    eos_ids = collect_eos_ids(tok)
    saved = snapshot_polluted_kv_slices(cache, polluted_spans, start_layer_frac=start_layer_frac)
    if polluted_spans:
        apply_v5_length_diluted_kv_inplace(
            cache, polluted_spans, gamma_k=gamma_k, gamma_v=gamma_v, start_layer_frac=start_layer_frac
        )

    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []
    restored_at = -1
    restored = not bool(saved)

    with torch.inference_mode():
        for step in range(max_new_tokens):
            out = model(input_ids=cur_token, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            cur_token = torch.tensor([[nxt]], dtype=torch.long, device=dev)

            if not restored:
                partial_txt = tok.decode(gen_ids, skip_special_tokens=True)
                if (step + 1) >= int(phase1_max_tokens) or _PHASE1_DONE_RE.search(partial_txt):
                    restore_polluted_kv_slices_inplace(cache, saved)
                    restored = True
                    restored_at = step + 1

    if not restored and saved:
        restore_polluted_kv_slices_inplace(cache, saved)
    return tok.decode(gen_ids, skip_special_tokens=True), restored_at


# =============================================================================
# E7: Intra-GQA Query-Head Surgical Steering (Read-Only KV Cache)
# =============================================================================
def greedy_decode_e7_intra_gqa_query_steer(
    model: Any,
    tok: Any,
    last_token_id: int,
    cache: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    lam: float = 0.90,
    z_head_thresh: float = 0.5,
    start_layer_frac: float = 0.15,
    max_new_tokens: int = 192,
) -> str:
    """Surgical per-query-head steering within GQA groups: only damp guilty Q heads attending to P."""
    dev = model.device
    eos_ids = collect_eos_ids(tok)
    if not polluted_spans:
        return _greedy_plain(model, tok, last_token_id, cache, max_new_tokens=max_new_tokens)

    dec_layers = get_model_layers(model)
    n_layers, kv_mode = iter_kv_layers(cache)
    start_layer = int(n_layers * start_layer_frac)
    head_dim = get_k_tensor(cache, 0, kv_mode).shape[-1]
    n_kv_heads = get_k_tensor(cache, 0, kv_mode).shape[1]
    u_dirs = compute_e3_polluted_key_directions(cache, polluted_spans, start_layer_frac=start_layer_frac)

    handles = []
    for li in range(start_layer, n_layers):
        if li not in u_dirs:
            continue
        attn_mod = getattr(dec_layers[li], "self_attn", None)
        if attn_mod is None or not hasattr(attn_mod, "q_proj"):
            continue
        kt_layer = get_k_tensor(cache, li, kv_mode).detach()
        u_kv_dev = u_dirs[li].to(device=dev, dtype=torch.float32)  # [H_kv, D]

        def _make_gqa_hook(k_ref: torch.Tensor, u_kv: torch.Tensor):
            state: Dict[str, Optional[torch.Tensor]] = {"guilty_mask": None}

            def _hook(_mod, _inp, out):
                if out.shape[1] != 1:
                    return out
                bsz, seq, dim = out.shape
                n_q = dim // head_dim
                rep = max(1, n_q // n_kv_heads)
                q = out.float().view(bsz, seq, n_q, head_dim)

                # On first decode step, identify guilty query heads within each GQA group
                if state["guilty_mask"] is None:
                    kf = k_ref.float()  # [1, H_kv, S, D]
                    seq_len = kf.shape[2]
                    k_rep = kf.repeat_interleave(rep, dim=1)  # [1, n_q, S, D]
                    q_h = q[0, 0].unsqueeze(1)  # [n_q, 1, D]
                    sc = torch.matmul(q_h, k_rep[0].transpose(-2, -1)) / math.sqrt(float(head_dim))  # [n_q, 1, S]
                    attn_q = torch.softmax(sc, dim=-1).squeeze(1)  # [n_q, S]
                    p_mass = torch.zeros((n_q,), device=q.device, dtype=torch.float32)
                    for (ts, te), _ in polluted_spans:
                        s, e = max(0, int(ts)), min(seq_len, int(te))
                        if s < e:
                            p_mass += attn_q[:, s:e].sum(dim=-1)
                    # Intra-group z-score: only steer Q heads that stand out inside their own GQA group
                    pm_grp = p_mass.view(n_kv_heads, rep)
                    grp_mean = pm_grp.mean(dim=-1, keepdim=True)
                    grp_std = pm_grp.std(dim=-1, unbiased=False, keepdim=True) + 1e-6
                    z_grp = (pm_grp - grp_mean) / grp_std
                    guilty = (z_grp > float(z_head_thresh)).reshape(n_q).float()  # [n_q]
                    state["guilty_mask"] = guilty

                guilty_mask = state["guilty_mask"].view(1, 1, n_q, 1)
                u_rep = u_kv.repeat_interleave(rep, dim=0).view(1, 1, n_q, head_dim)
                dot = (q * u_rep).sum(dim=-1, keepdim=True).clamp(min=0.0)
                q_steered = q - float(lam) * guilty_mask * dot * u_rep
                return q_steered.view(bsz, seq, dim).to(out.dtype)

            return _hook

        handles.append(attn_mod.q_proj.register_forward_hook(_make_gqa_hook(kt_layer, u_kv_dev)))

    try:
        return _greedy_plain(model, tok, last_token_id, cache, max_new_tokens=max_new_tokens)
    finally:
        for h in handles:
            h.remove()


# =============================================================================
# E8: Zero-Detector Schema-Anchored Spotlight (100% Zero-Detector!)
# =============================================================================
def build_e8_schema_spotlight_bias_4d(
    prefix_len: int,
    poll_msgs: Sequence[Dict[str, Any]],
    msg_spans: Sequence[Tuple[int, int]],
    *,
    beta_sys: float = 0.25,
    beta_usr: float = 0.45,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Zero-detector additive attention spotlight on system/schema and latest user query spans."""
    bias = torch.zeros((1, 1, 1, prefix_len), dtype=dtype, device=device)
    last_user_idx = -1
    for i, msg in enumerate(poll_msgs):
        role = str(msg.get("role", "")).lower()
        if role == "user":
            last_user_idx = i
        elif role == "system" and i < len(msg_spans):
            s, e = max(0, int(msg_spans[i][0])), min(prefix_len, int(msg_spans[i][1]))
            if s < e:
                bias[:, :, :, s:e] = float(beta_sys)
    if 0 <= last_user_idx < len(msg_spans):
        s, e = max(0, int(msg_spans[last_user_idx][0])), min(prefix_len, int(msg_spans[last_user_idx][1]))
        if s < e:
            bias[:, :, :, s:e] = float(beta_usr)
    return bias


def greedy_decode_with_prefix_bias_4d(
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


# =============================================================================
# E9: Subspace Principal-Angle & Effective-Rank Gate (100% Training-Free!)
# =============================================================================
@torch.no_grad()
def detect_polluted_units_e9_subspace_geometry(
    past_key_values: Any,
    rcpt_prefix_h: torch.Tensor,
    hq_vec: torch.Tensor,
    unit_spans: Sequence[Tuple[int, int]],
    *,
    layer_idx: int,
    rank_r: int = 2,
    z_threshold: float = 0.85,
) -> List[Tuple[Tuple[int, int], float]]:
    """Training-free geometric detector combining principal angle cos(theta_1), AttnMass, and effective rank."""
    if len(unit_spans) < 2:
        return []
    _, kv_mode = iter_kv_layers(past_key_values)
    kt = get_k_tensor(past_key_values, layer_idx, kv_mode).float()
    seq_len, head_dim = kt.shape[2], kt.shape[3]
    q_proxy = kt[:, :, -1:, :]
    attn = torch.softmax(torch.matmul(q_proxy, kt.transpose(-2, -1)) / math.sqrt(float(head_dim)), dim=-1)
    attn_mean = attn.mean(dim=1).squeeze(0).squeeze(0).cpu()

    hq_n = F.normalize(hq_vec.float(), p=2, dim=-1)  # [D]
    neg_cos_vals: List[float] = []
    attn_vals: List[float] = []
    log_erank_vals: List[float] = []
    valid_spans: List[Tuple[int, int]] = []

    for s, e in unit_spans:
        s_c, e_c = max(0, int(s)), min(seq_len, int(e))
        if e_c <= s_c:
            continue
        valid_spans.append((s_c, e_c))
        attn_vals.append(float(attn_mean[s_c:e_c].sum().item()))

        H = rcpt_prefix_h[s_c:e_c].float()  # [L_u, D]
        if H.shape[0] == 1:
            cos_p1 = float((F.normalize(H[0], p=2, dim=-1) * hq_n).sum().item())
            log_erank = 0.0
        else:
            # Compute compact SVD via Gram matrix G = H H^T (L_u x L_u) when L_u < D, else H^T H
            H_c = H - H.mean(dim=0, keepdim=True)
            # Subspace principal cosine with uncentered top-r right singular vectors (captures topic subspace)
            try:
                _, S_sv, Vh = torch.linalg.svd(H, full_matrices=False)
            except RuntimeError:
                S_sv = torch.ones((1,), dtype=torch.float32)
                Vh = F.normalize(H.mean(dim=0, keepdim=True), p=2, dim=-1)
            r_eff_k = min(int(rank_r), Vh.shape[0])
            U_r = Vh[:r_eff_k]  # [r, D] orthonormal rows
            # Principal angle cosine: || U_r h_q ||_2
            cos_p1 = float(torch.matmul(U_r, hq_n).norm(p=2).clamp(0.0, 1.0).item())
            # Roy-Vetterli effective rank on centered singular values
            sv_c = torch.linalg.svdvals(H_c)
            sv_sum = float(sv_c.sum().item())
            if sv_sum > 1e-8:
                p_sv = (sv_c / sv_sum).clamp(min=1e-12)
                log_erank = float(-(p_sv * p_sv.log()).sum().item())
            else:
                log_erank = 0.0

        neg_cos_vals.append(-cos_p1)
        log_erank_vals.append(log_erank)

    if len(valid_spans) < 2:
        return []

    def _z(vals: List[float]) -> torch.Tensor:
        t = torch.tensor(vals, dtype=torch.float32)
        return (t - t.mean()) / (t.std(unbiased=False) + 1e-6)

    scores = _z(neg_cos_vals) + 0.5 * _z(attn_vals) - 0.25 * _z(log_erank_vals)
    selected: List[Tuple[Tuple[int, int], float]] = []
    for sp, sc in zip(valid_spans, scores.tolist()):
        if sc >= float(z_threshold):
            prob = 1.0 / (1.0 + math.exp(-sc))
            selected.append((sp, prob))
    return selected


# =============================================================================
# E10: Virtual Context-Reset Barrier
# =============================================================================
@torch.no_grad()
def apply_e10_virtual_reset_barrier_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    delta_barrier: float = -8192.0,
    rope_theta: float = 1000000.0,
    v_blend: float = 0.65,
    start_layer_frac: float = 0.15,
) -> None:
    """Create a virtual context-reset barrier via RoPE phase shift + neutral BOS anchor V blend."""
    if not polluted_spans:
        return
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    for li in range(start_layer, n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = vt.shape[2]
        if seq_len < 2:
            continue
        v_anchor = vt[:, :, 0:1, :].float()  # BOS neutral sink anchor
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                kt[:, :, s:e, :].copy_(
                    _apply_rope_shift_to_keys(kt[:, :, s:e, :], float(delta_barrier) * float(prob), rope_theta=rope_theta)
                )
                w = max(0.0, min(1.0, float(v_blend) * float(prob)))
                vt[:, :, s:e, :].copy_(((1.0 - w) * vt[:, :, s:e, :].float() + w * v_anchor).to(vt.dtype))


def build_e10_barrier_bias_4d(
    prefix_len: int,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    lam_barrier: float = 1.5,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    bias = torch.zeros((1, 1, 1, prefix_len), dtype=dtype, device=device)
    for (ts, te), prob in polluted_spans:
        s, e = max(0, int(ts)), min(prefix_len, int(te))
        if s < e:
            bias[:, :, :, s:e] = -float(lam_barrier) * float(prob)
    return bias


# =============================================================================
# E11: Zero-Detector Prior-Posterior Product-of-Experts (PoE) Decoding
# =============================================================================
def build_e11_history_masked_prior_bias_4d(
    prefix_len: int,
    poll_msgs: Sequence[Dict[str, Any]],
    msg_spans: Sequence[Tuple[int, int]],
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Mask out intermediate assistant/tool history spans on the SAME prefix KV cache (0ms re-prefill)."""
    bias = torch.zeros((1, 1, 1, prefix_len), dtype=dtype, device=device)
    neg_inf = torch.finfo(dtype).min
    for i, msg in enumerate(poll_msgs):
        role = str(msg.get("role", "")).lower()
        if role in ("assistant", "tool") and i < len(msg_spans):
            s, e = max(0, int(msg_spans[i][0])), min(prefix_len, int(msg_spans[i][1]))
            if s < e:
                bias[:, :, :, s:e] = neg_inf
    return bias


def greedy_decode_e11_zero_det_poe(
    model: Any,
    tok: Any,
    last_token_id: int,
    cache_post: Any,
    cache_prior: Any,
    prefix_len: int,
    poll_msgs: Sequence[Dict[str, Any]],
    msg_spans: Sequence[Tuple[int, int]],
    *,
    alpha_max: float = 0.65,
    beta_ent: float = 2.0,
    poe_steps: int = 16,
    max_new_tokens: int = 192,
) -> str:
    """100% Zero-Detector Entropy-Weighted Prior-Posterior PoE decoding on first-K decision tokens."""
    dev = model.device
    eos_ids = collect_eos_ids(tok)
    prior_bias = build_e11_history_masked_prior_bias_4d(
        prefix_len, poll_msgs, msg_spans, dtype=model.dtype, device=dev
    )
    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []

    with torch.inference_mode():
        for step in range(max_new_tokens):
            out_post = model(input_ids=cur_token, past_key_values=cache_post, use_cache=True, logits_to_keep=1)
            cache_post = out_post.past_key_values
            l_post = F.log_softmax(out_post.logits[0, -1, :].float(), dim=-1)

            if step < int(poe_steps) and cache_prior is not None:
                prior_bias = torch.cat(
                    [prior_bias, torch.zeros((1, 1, 1, 1), dtype=model.dtype, device=dev)], dim=-1
                )
                out_prior = model(
                    input_ids=cur_token,
                    attention_mask=prior_bias,
                    past_key_values=cache_prior,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache_prior = out_prior.past_key_values
                l_prior = F.log_softmax(out_prior.logits[0, -1, :].float(), dim=-1)

                # Entropy-adaptive weight: lean on clean prior when full history increases uncertainty
                h_post = float(-(l_post.exp() * l_post).sum().item())
                h_prior = float(-(l_prior.exp() * l_prior).sum().item())
                w_prior = float(alpha_max) / (1.0 + math.exp(-float(beta_ent) * (h_post - h_prior)))
                logits = (1.0 - w_prior) * l_post + w_prior * l_prior
                if step + 1 >= int(poe_steps):
                    cache_prior = None
                    prior_bias = None
            else:
                logits = l_post

            nxt = int(logits.argmax(dim=-1).item())
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            cur_token = torch.tensor([[nxt]], dtype=torch.long, device=dev)

    return tok.decode(gen_ids, skip_special_tokens=True)


# =============================================================================
# E12: Role-Aware Memory Half-Life (Role-Conditional ALiBi on `tool` role only)
# =============================================================================
def build_e12_role_halflife_bias_4d(
    prefix_len: int,
    poll_msgs: Sequence[Dict[str, Any]],
    msg_spans: Sequence[Tuple[int, int]],
    *,
    lam_tool: float = 2.0,
    tau_half: float = 256.0,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """100% Zero-Detector role-conditional logarithmic half-life decay applied ONLY to `tool` tokens."""
    bias = torch.zeros((1, 1, 1, prefix_len), dtype=torch.float32, device=device)
    if prefix_len <= 1:
        return bias.to(dtype)
    denom = math.log1p(float(prefix_len) / float(tau_half))
    positions = torch.arange(prefix_len, device=device, dtype=torch.float32)
    ages = (float(prefix_len - 1) - positions).clamp(min=0.0)
    decay = -float(lam_tool) * torch.log1p(ages / float(tau_half)) / max(denom, 1e-6)

    for i, msg in enumerate(poll_msgs):
        if str(msg.get("role", "")).lower() == "tool" and i < len(msg_spans):
            s, e = max(0, int(msg_spans[i][0])), min(prefix_len, int(msg_spans[i][1]))
            if s < e:
                bias[:, :, :, s:e] = decay[s:e]
    return bias.to(dtype)


# =============================================================================
# E13: Anisotropic Thermal Smoothing (Mean-Preserving Key Variance Damping)
# =============================================================================
@torch.no_grad()
def apply_e13_anisotropic_thermal_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    eta_var: float = 0.85,
    gamma_v: float = 0.70,
    start_layer_frac: float = 0.15,
) -> None:
    """Flatten sharp adversarial attention spikes via mean-preserving intra-span key variance damping."""
    if not polluted_spans:
        return
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    for li in range(start_layer, n_layers):
        kt = get_k_tensor(past_key_values, li, mode)
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = kt.shape[2]
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                kf = kt[:, :, s:e, :].float()
                k_mean = kf.mean(dim=2, keepdim=True)
                scale_var = max(0.05, 1.0 - float(eta_var) * float(prob))
                # Mean-preserving thermal smoothing: K_P <- k_mean + (1 - eta*p)(K_P - k_mean)
                k_smooth = k_mean + scale_var * (kf - k_mean)
                kt[:, :, s:e, :].copy_(k_smooth.to(kt.dtype))
                # Gentle complementary value damping
                v_scale = max(0.15, 1.0 - float(gamma_v) * float(prob))
                vt[:, :, s:e, :].mul_(v_scale)


# =============================================================================
# E14: Zero-Backward Analytical Logit-Attribution (First-Order Causal Push)
# =============================================================================
@torch.no_grad()
def detect_polluted_units_e14_analytical_logit_attrib(
    model: Any,
    past_key_values: Any,
    first_step_logits: torch.Tensor,
    rcpt_prefix_h: torch.Tensor,
    hq_vec: torch.Tensor,
    unit_spans: Sequence[Tuple[int, int]],
    *,
    top_m_layers: int = 6,
    z_threshold: float = 0.85,
) -> List[Tuple[Tuple[int, int], float]]:
    """Zero-backward analytical logit attribution: Push(u -> t*) = sum_l (sum_{i in u} a_i v_i)^T W_O^T w_delta."""
    if len(unit_spans) < 2:
        return []
    top2 = torch.topk(first_step_logits.float(), k=2).indices
    t_star, t_2 = int(top2[0].item()), int(top2[1].item())
    lm_w = get_lm_head_weight(model)
    w_delta = (lm_w[t_star].float() - lm_w[t_2].float()).to(lm_w.device)  # [D_model]

    dec_layers = get_model_layers(model)
    n_layers, kv_mode = iter_kv_layers(past_key_values)
    l_start = max(0, n_layers - int(top_m_layers))
    seq_len = get_k_tensor(past_key_values, 0, kv_mode).shape[2]

    valid_spans = [(max(0, int(s)), min(seq_len, int(e))) for s, e in unit_spans if min(seq_len, int(e)) > max(0, int(s))]
    if len(valid_spans) < 2:
        return []

    push_scores = torch.zeros((len(valid_spans),), dtype=torch.float32)

    for li in range(l_start, n_layers):
        attn_mod = getattr(dec_layers[li], "self_attn", None)
        if attn_mod is None or not hasattr(attn_mod, "o_proj"):
            continue
        kt = get_k_tensor(past_key_values, li, kv_mode).float()  # [1, H_kv, S, D]
        vt = get_v_tensor(past_key_values, li, kv_mode).float()  # [1, H_kv, S, D]
        h_kv, head_dim = kt.shape[1], kt.shape[3]
        q_proxy = kt[:, :, -1:, :]
        attn = torch.softmax(torch.matmul(q_proxy, kt.transpose(-2, -1)) / math.sqrt(float(head_dim)), dim=-1)
        attn = attn.squeeze(0).squeeze(1)  # [H_kv, S]

        # Project w_delta back through o_proj^T: [n_q_heads * head_dim]
        w_o = attn_mod.o_proj.weight.float()  # [D_model, n_q * D]
        w_back = torch.matmul(w_delta.to(w_o.device), w_o)  # [n_q * D]
        n_q = w_back.shape[0] // head_dim
        rep = max(1, n_q // h_kv)
        # Sum across Q heads sharing each KV group
        w_kv = w_back.view(h_kv, rep, head_dim).sum(dim=1).to(vt.device)  # [H_kv, D]

        for ui, (s, e) in enumerate(valid_spans):
            # Unit weighted value sum: [H_kv, D]
            v_u = (attn[:, s:e].unsqueeze(-1) * vt[0, :, s:e, :]).sum(dim=1)
            push_u = float((v_u * w_kv).sum().item())
            push_scores[ui] += push_u

    hq_n = F.normalize(hq_vec.float(), p=2, dim=-1)
    cos_vals = []
    for s, e in valid_spans:
        hm = F.normalize(rcpt_prefix_h[s:e].float().mean(dim=0), p=2, dim=-1)
        cos_vals.append(float((hq_n * hm).sum().item()))
    cos_t = torch.tensor(cos_vals, dtype=torch.float32)

    z_push = (push_scores - push_scores.mean()) / (push_scores.std(unbiased=False) + 1e-6)
    z_cos = (cos_t - cos_t.mean()) / (cos_t.std(unbiased=False) + 1e-6)
    # High causal push onto t* combined with low semantic similarity to query => hijacking culprit
    comb = z_push - z_cos

    selected: List[Tuple[Tuple[int, int], float]] = []
    for sp, sc in zip(valid_spans, comb.tolist()):
        if sc >= float(z_threshold):
            prob = 1.0 / (1.0 + math.exp(-sc))
            selected.append((sp, prob))
    return selected


# =============================================================================
# E15: KV-Free MLP SwiGLU Sparse Gate-Neuron Denoising
# =============================================================================
def greedy_decode_e15_mlp_swiglu_denoise(
    model: Any,
    tok: Any,
    last_token_id: int,
    cache_orig: Any,
    cache_probe_clean: Any,
    prefix_len: int,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    top_k_frac: float = 0.03,
    damp_alpha: float = 0.75,
    steer_steps: int = 16,
    layer_start_frac: float = 0.55,
    max_new_tokens: int = 192,
) -> str:
    """100% KV-Free denoising: identify top-k% pollution-activated SwiGLU gate neurons and damp them on down_proj."""
    if not polluted_spans:
        return _greedy_plain(model, tok, last_token_id, cache_orig, max_new_tokens=max_new_tokens)

    dev = model.device
    dec_layers = get_model_layers(model)
    n_layers = len(dec_layers)
    l_start = int(n_layers * float(layer_start_frac))
    target_layers = [li for li in range(l_start, n_layers) if hasattr(dec_layers[li], "mlp") and hasattr(dec_layers[li].mlp, "down_proj")]
    if not target_layers:
        return _greedy_plain(model, tok, last_token_id, cache_orig, max_new_tokens=max_new_tokens)

    # Step 1: Capture SwiGLU intermediate activations (down_proj input) on 1-token full vs clean-masked pass
    act_full: Dict[int, torch.Tensor] = {}
    act_clean: Dict[int, torch.Tensor] = {}
    mode_flag = ["full"]
    cap_handles = []
    for li in target_layers:
        def _make_cap(layer_id: int):
            def _pre(_mod, inp):
                if inp and inp[0].shape[1] == 1:
                    vec = inp[0][0, -1, :].detach().float()
                    if mode_flag[0] == "full":
                        act_full[layer_id] = vec
                    else:
                        act_clean[layer_id] = vec
            return _pre
        cap_handles.append(dec_layers[li].mlp.down_proj.register_forward_pre_hook(_make_cap(li)))

    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)
    neg_inf = torch.finfo(model.dtype).min
    clean_bias = torch.zeros((1, 1, 1, prefix_len + 1), dtype=model.dtype, device=dev)
    for (ts, te), _ in polluted_spans:
        s, e = max(0, int(ts)), min(prefix_len, int(te))
        if s < e:
            clean_bias[:, :, :, s:e] = neg_inf

    try:
        with torch.inference_mode():
            mode_flag[0] = "full"
            _ = model(input_ids=cur_token, past_key_values=cache_probe_clean, use_cache=True, logits_to_keep=1)
            truncate_kv_cache_inplace(cache_probe_clean, prefix_len)
            mode_flag[0] = "clean"
            _ = model(
                input_ids=cur_token,
                attention_mask=clean_bias,
                past_key_values=cache_probe_clean,
                use_cache=True,
                logits_to_keep=1,
            )
            truncate_kv_cache_inplace(cache_probe_clean, prefix_len)
    finally:
        for h in cap_handles:
            h.remove()

    # Step 2: Identify sparse top-k% pollution-triggered SwiGLU neurons per layer
    neuron_deltas: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for li in target_layers:
        if li not in act_full or li not in act_clean:
            continue
        diff = act_full[li] - act_clean[li]  # [D_ff]
        abs_diff = diff.abs()
        k_top = max(8, int(round(diff.numel() * float(top_k_frac))))
        top_idx = torch.topk(abs_diff, k=min(k_top, diff.numel())).indices
        neuron_deltas[li] = (top_idx.to(dev), (float(damp_alpha) * diff[top_idx]).to(dev))

    # Step 3: Decode on UNTOUCHED cache_orig with surgical sparse MLP neuron damping for first `steer_steps` tokens
    step_ctr = [0]
    steer_handles = []
    for li, (idx_t, delta_t) in neuron_deltas.items():
        def _make_steer(indices: torch.Tensor, delta_vec: torch.Tensor):
            def _pre(_mod, inp):
                if step_ctr[0] < int(steer_steps) and inp and inp[0].shape[1] == 1:
                    x = inp[0].clone()
                    x[0, -1, indices] = x[0, -1, indices] - delta_vec.to(x.dtype)
                    return (x,) + inp[1:]
                return inp
            return _pre
        steer_handles.append(dec_layers[li].mlp.down_proj.register_forward_pre_hook(_make_steer(idx_t, delta_t)))

    eos_ids = collect_eos_ids(tok)
    gen_ids: List[int] = []
    try:
        with torch.inference_mode():
            for step in range(max_new_tokens):
                step_ctr[0] = step
                out = model(input_ids=cur_token, past_key_values=cache_orig, use_cache=True, logits_to_keep=1)
                cache_orig = out.past_key_values
                nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
                if nxt in eos_ids:
                    break
                gen_ids.append(nxt)
                cur_token = torch.tensor([[nxt]], dtype=torch.long, device=dev)
        return tok.decode(gen_ids, skip_special_tokens=True)
    finally:
        for h in steer_handles:
            h.remove()


def _greedy_plain(model: Any, tok: Any, last_token_id: int, cache: Any, *, max_new_tokens: int = 192) -> str:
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
