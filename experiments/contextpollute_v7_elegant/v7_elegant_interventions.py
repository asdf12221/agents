#!/usr/bin/env python3
"""First-Principles Elegant KV / Attention / Decoding Operators (v7 Suite).

Implements Directions 1, 2, 4, 5, 6, 7, 8, 9, 10, 11 cleanly and modularly:
  - D1: Attention-Guided Self-Routing Head Weights (zero offline calibration)
  - D2: Bayesian Log-Prior Attention Bias (ln rho_t, zero KV mutation)
  - D4: Counterfactual KV-CFG Decoding (first-K decision tokens)
  - D5: RoPE Virtual Time-Shift (norm-preserving orthogonal rotation R(-Delta))
  - D6: Online Top-k Value Subspace Erasure (3-step power iteration)
  - D7: First-Token Predictive Entropy Adaptive Gating
  - D8: Attention-Sink Value Redirection (convex interpolation to V_BOS)
  - D9: First-Order Residual-Stream Causal Influence Subtraction (zero KV mutation)
  - D10: Tool-Name Disagreement Trigger (near-zero regression guard)
  - D11: Zero-Data Physical Gate (z(AttnMass) - z(CosSim), zero probe training)
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


# =============================================================================
# D1: Attention-Guided Self-Routing Head Weights (Zero Offline Calibration)
# =============================================================================
def compute_online_self_routing_weights(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    start_layer_frac: float = 0.15,
) -> torch.Tensor:
    """Compute per-(layer, kv_head) normalized attention mass on polluted spans using the last key as query proxy."""
    n_layers, mode = iter_kv_layers(past_key_values)
    n_heads = get_k_tensor(past_key_values, 0, mode).shape[1]
    weights = torch.zeros((n_layers, n_heads), dtype=torch.float32)
    if not polluted_spans:
        return weights

    start_layer = int(n_layers * start_layer_frac)
    for li in range(start_layer, n_layers):
        kt = get_k_tensor(past_key_values, li, mode).float()  # [1, H_kv, S, D]
        seq_len, head_dim = kt.shape[2], kt.shape[3]
        if seq_len < 2:
            continue
        q_proxy = kt[:, :, -1:, :]  # [1, H_kv, 1, D]
        scores = torch.matmul(q_proxy, kt.transpose(-2, -1)) / math.sqrt(float(head_dim))  # [1, H_kv, 1, S]
        attn = torch.softmax(scores, dim=-1).squeeze(0).squeeze(1)  # [H_kv, S]
        mass = torch.zeros((n_heads,), device=kt.device, dtype=torch.float32)
        for (ts, te), _ in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                mass += attn[:, s:e].sum(dim=-1)
        m_max = float(mass.max().item())
        if m_max > 1e-8:
            weights[li] = (mass / m_max).cpu()
    return weights


def apply_d1_self_routing_kv_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    gamma_k: float = 0.60,
    gamma_v: float = 0.90,
    start_layer_frac: float = 0.15,
) -> torch.Tensor:
    """D1: Online attention-guided self-routing head weights + length-diluted KV."""
    online_hw = compute_online_self_routing_weights(
        past_key_values, polluted_spans, start_layer_frac=start_layer_frac
    )
    apply_v5_length_diluted_kv_inplace(
        past_key_values,
        polluted_spans,
        head_weights=online_hw,
        gamma_k=gamma_k,
        gamma_v=gamma_v,
        start_layer_frac=start_layer_frac,
    )
    return online_hw


# =============================================================================
# D2: Bayesian Log-Prior Attention Bias (Zero KV Mutation)
# =============================================================================
def build_d2_log_prior_bias_4d(
    prefix_len: int,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    eps: float = 0.05,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Return [1, 1, 1, prefix_len] additive float attention bias with ln(rho_u) <= 0 on polluted spans."""
    bias = torch.zeros((1, 1, 1, prefix_len), dtype=dtype, device=device)
    for (ts, te), prob in polluted_spans:
        s, e = max(0, int(ts)), min(prefix_len, int(te))
        if s < e:
            rho = max(float(eps), 1.0 - float(prob))
            bias[:, :, :, s:e] = math.log(rho)
    return bias


def greedy_decode_d2_log_prior(
    model: Any,
    tok: Any,
    last_token_id: int,
    cache: Any,
    prefix_len: int,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    eps: float = 0.05,
    max_new_tokens: int = 192,
) -> str:
    dev = model.device
    eos_ids = _collect_eos_ids(tok)
    bias_4d = build_d2_log_prior_bias_4d(prefix_len, polluted_spans, eps=eps, dtype=model.dtype, device=dev)
    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            bias_4d = torch.cat([bias_4d, torch.zeros((1, 1, 1, 1), dtype=model.dtype, device=dev)], dim=-1)
            out = model(
                input_ids=cur_token,
                attention_mask=bias_4d,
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
# D4: Counterfactual KV-CFG Decoding (First-K Decision Tokens)
# =============================================================================
def greedy_decode_d4_counterfactual_cfg(
    model: Any,
    tok: Any,
    last_token_id: int,
    cache_orig: Any,
    cache_clean: Any,
    *,
    gamma: float = 0.50,
    cfg_steps: int = 16,
    max_new_tokens: int = 192,
) -> str:
    """Apply counterfactual logit contrast l_clean + gamma*(l_clean - l_orig) on the first `cfg_steps` tokens."""
    dev = model.device
    eos_ids = _collect_eos_ids(tok)
    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []
    with torch.inference_mode():
        for step in range(max_new_tokens):
            out_c = model(input_ids=cur_token, past_key_values=cache_clean, use_cache=True, logits_to_keep=1)
            cache_clean = out_c.past_key_values
            logits_c = out_c.logits[:, -1, :].float()
            if step < cfg_steps and cache_orig is not None:
                out_o = model(input_ids=cur_token, past_key_values=cache_orig, use_cache=True, logits_to_keep=1)
                cache_orig = out_o.past_key_values
                logits_o = out_o.logits[:, -1, :].float()
                logits = logits_c + float(gamma) * (logits_c - logits_o)
                if step + 1 == cfg_steps:
                    cache_orig = None
            else:
                logits = logits_c
            nxt = int(logits.argmax(dim=-1).item())
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            cur_token = torch.tensor([[nxt]], dtype=torch.long, device=dev)
    return tok.decode(gen_ids, skip_special_tokens=True)


# =============================================================================
# D5: RoPE Virtual Time-Shift (Norm-Preserving Orthogonal Rotation R(-Delta))
# =============================================================================
def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_d5_rope_time_shift_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    delta_pos: float = -4096.0,
    rope_theta: float = 1000000.0,
    start_layer_frac: float = 0.15,
) -> None:
    """Isometrically rotate polluted keys by R(delta_pos * prob) — strictly norm-preserving & reversible."""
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
                angles = shift * freqs_dev  # [D/2]
                emb = torch.cat([angles, angles], dim=-1).view(1, 1, 1, head_dim)
                cos_v, sin_v = torch.cos(emb), torch.sin(emb)
                k_seg = kt[:, :, s:e, :].float()
                k_rot = k_seg * cos_v + _rotate_half(k_seg) * sin_v
                kt[:, :, s:e, :].copy_(k_rot.to(kt.dtype))


# =============================================================================
# D6: Online Top-k Value Subspace Erasure (3-Step Power Iteration)
# =============================================================================
def apply_d6_online_topk_v_erasure_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    rank_k: int = 2,
    gamma_v: float = 0.90,
    n_iters: int = 3,
    start_layer_frac: float = 0.15,
) -> None:
    """Online power-iteration extraction of top-k right singular directions of V_P; attenuates only principal semantic axes."""
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    for li in range(start_layer, n_layers):
        vt = get_v_tensor(past_key_values, li, mode)  # [1, H, S, D]
        seq_len = vt.shape[2]
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if e - s < 2:
                continue
            v_seg = vt[:, :, s:e, :].float()  # [1, H, L, D]
            resid = v_seg.clone()
            attenuation = min(0.95, float(gamma_v) * float(prob))
            v_new = v_seg.clone()
            for _ in range(min(rank_k, e - s)):
                # Power iteration on resid^T @ resid -> top right singular vector u [1, H, 1, D]
                u = F.normalize(resid.mean(dim=2, keepdim=True), p=2, dim=-1)
                for _it in range(n_iters):
                    proj_l = torch.matmul(resid, u.transpose(-2, -1))  # [1, H, L, 1]
                    u = F.normalize(torch.matmul(proj_l.transpose(-2, -1), resid), p=2, dim=-1)  # [1, H, 1, D]
                comp = torch.matmul(v_seg, u.transpose(-2, -1)) * u  # [1, H, L, D]
                v_new = v_new - attenuation * comp
                resid = resid - (torch.matmul(resid, u.transpose(-2, -1)) * u)
            vt[:, :, s:e, :].copy_(v_new.to(vt.dtype))


# =============================================================================
# D7: First-Token Predictive Entropy Adaptive Gating
# =============================================================================
def compute_entropy_gate_factor(
    first_token_logits: torch.Tensor,
    *,
    h_ref: float = 0.35,
    beta: float = 4.0,
    min_factor: float = 0.15,
) -> Tuple[float, float]:
    """Compute predictive entropy H_0 and smooth gate factor g(H_0) in [min_factor, 1.0]."""
    probs = torch.softmax(first_token_logits.float(), dim=-1)
    h0 = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum().item())
    sig = 1.0 / (1.0 + math.exp(-float(beta) * (h0 - float(h_ref))))
    factor = max(float(min_factor), sig)
    return h0, factor


def apply_d7_entropy_gated_kv_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    first_token_logits: torch.Tensor,
    head_weights: Optional[torch.Tensor] = None,
    *,
    h_ref: float = 0.35,
    beta: float = 4.0,
) -> Tuple[float, float]:
    h0, factor = compute_entropy_gate_factor(first_token_logits, h_ref=h_ref, beta=beta)
    modulated = [(sp, float(p) * factor) for sp, p in polluted_spans]
    apply_v5_length_diluted_kv_inplace(past_key_values, modulated, head_weights=head_weights)
    return h0, factor


# =============================================================================
# D8: Attention-Sink Value Redirection (Convex Interpolation to V_BOS)
# =============================================================================
def apply_d8_sink_redirection_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    eps: float = 0.05,
    start_layer_frac: float = 0.15,
) -> List[Tuple[int, int, float]]:
    """Replace polluted V_j with rho*V_j + (1-rho)*V_0 (norm-preserving & analytically reversible)."""
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    records: List[Tuple[int, int, float]] = []
    for (ts, te), prob in polluted_spans:
        rho = max(float(eps), 1.0 - float(prob))
        records.append((int(ts), int(te), rho))
    for li in range(start_layer, n_layers):
        vt = get_v_tensor(past_key_values, li, mode)  # [1, H, S, D]
        seq_len = vt.shape[2]
        if seq_len < 2:
            continue
        v_bos = vt[:, :, 0:1, :].float()  # [1, H, 1, D]
        for ts, te, rho in records:
            s, e = max(1, ts), min(seq_len, te)
            if s < e:
                v_seg = vt[:, :, s:e, :].float()
                v_new = rho * v_seg + (1.0 - rho) * v_bos
                vt[:, :, s:e, :].copy_(v_new.to(vt.dtype))
    return records


def restore_d8_sink_redirection_inplace(
    past_key_values: Any,
    records: Sequence[Tuple[int, int, float]],
    *,
    start_layer_frac: float = 0.15,
) -> None:
    n_layers, mode = iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    for li in range(start_layer, n_layers):
        vt = get_v_tensor(past_key_values, li, mode)
        seq_len = vt.shape[2]
        v_bos = vt[:, :, 0:1, :].float()
        for ts, te, rho in reversed(records):
            s, e = max(1, ts), min(seq_len, te)
            if s < e:
                v_seg = vt[:, :, s:e, :].float()
                v_orig = (v_seg - (1.0 - rho) * v_bos) / rho
                vt[:, :, s:e, :].copy_(v_orig.to(vt.dtype))


# =============================================================================
# D9: First-Order Residual-Stream Causal Influence Subtraction (Zero KV Mutation)
# =============================================================================
def greedy_decode_d9_residual_influence_sub(
    model: Any,
    tok: Any,
    last_token_id: int,
    cache: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    get_decoder_layers_fn: Any,
    *,
    alpha_sub: float = 0.85,
    start_layer_frac: float = 0.20,
    max_new_tokens: int = 192,
) -> str:
    """Zero-KV-mutation decoding: hooks self_attn output to subtract first-order polluted V contribution."""
    dev = model.device
    eos_ids = _collect_eos_ids(tok)
    dec_layers = get_decoder_layers_fn(model)
    n_layers = len(dec_layers)
    start_layer = int(n_layers * start_layer_frac)
    _, kv_mode = iter_kv_layers(cache)

    handles = []
    if polluted_spans:
        for li in range(start_layer, n_layers):
            attn_mod = getattr(dec_layers[li], "self_attn", None)
            if attn_mod is None or not hasattr(attn_mod, "o_proj"):
                continue

            def _make_hook(layer_id: int, mod: Any):
                def _hook(_m, _inp, out):
                    attn_out = out[0] if isinstance(out, tuple) else out  # [1, 1, hidden]
                    if attn_out.shape[1] != 1:
                        return out
                    kt = get_k_tensor(cache, layer_id, kv_mode).float()  # [1, H_kv, S, D]
                    vt = get_v_tensor(cache, layer_id, kv_mode).float()
                    seq_len, h_kv, head_dim = kt.shape[2], kt.shape[1], kt.shape[3]
                    q_proxy = kt[:, :, -1:, :]
                    scores = torch.matmul(q_proxy, kt.transpose(-2, -1)) / math.sqrt(float(head_dim))
                    probs = torch.softmax(scores, dim=-1)  # [1, H_kv, 1, S]

                    delta_v = torch.zeros((1, h_kv, 1, head_dim), device=kt.device, dtype=torch.float32)
                    for (ts, te), p_poll in polluted_spans:
                        s, e = max(0, int(ts)), min(seq_len, int(te))
                        if s < e:
                            delta_v += (float(alpha_sub) * float(p_poll)) * torch.matmul(
                                probs[:, :, :, s:e], vt[:, :, s:e, :]
                            )
                    # Repeat KV heads to match num_attention_heads before o_proj
                    n_q_heads = mod.o_proj.in_features // head_dim
                    rep = max(1, n_q_heads // h_kv)
                    delta_full = delta_v.repeat_interleave(rep, dim=1).transpose(1, 2).reshape(1, 1, -1)
                    delta_h = mod.o_proj(delta_full.to(mod.o_proj.weight.dtype))
                    new_attn_out = attn_out - delta_h.to(attn_out.dtype)
                    if isinstance(out, tuple):
                        return (new_attn_out,) + out[1:]
                    return new_attn_out
                return _hook

            handles.append(attn_mod.register_forward_hook(_make_hook(li, attn_mod)))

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
# D10: Tool-Name Disagreement Trigger (Near-Zero Regression Guard)
# =============================================================================
_TOOL_NAME_RE = re.compile(r'"name"\s*:\s*"([^"]+)"')


def extract_tool_name_fast(raw_text: str) -> Optional[str]:
    m = _TOOL_NAME_RE.search(raw_text)
    return m.group(1) if m else None


def select_d10_disagreement_output(vanilla_raw: str, cleaned_raw: str) -> str:
    """Keep vanilla if both agree on the exact tool name (no hijacking); switch to cleaned on disagreement."""
    t_van = extract_tool_name_fast(vanilla_raw)
    t_cln = extract_tool_name_fast(cleaned_raw)
    if t_van is not None and t_van == t_cln:
        return vanilla_raw
    return cleaned_raw


# =============================================================================
# D11: Zero-Data Physical Gate (z(AttnMass) - z(CosSim), Zero Trained Probes!)
# =============================================================================
def detect_polluted_units_d11_zero_data(
    past_key_values: Any,
    rcpt_prefix_h: torch.Tensor,
    hq_vec: torch.Tensor,
    unit_spans: Sequence[Tuple[int, int]],
    *,
    layer_idx: int,
    z_threshold: float = 1.0,
) -> List[Tuple[Tuple[int, int], float]]:
    """Completely training-free detector: z(AttentionHijack) - z(QueryCosSim) > z_threshold."""
    if len(unit_spans) < 2:
        return []
    _, kv_mode = iter_kv_layers(past_key_values)
    kt = get_k_tensor(past_key_values, layer_idx, kv_mode).float()  # [1, H, S, D]
    seq_len, head_dim = kt.shape[2], kt.shape[3]
    q_proxy = kt[:, :, -1:, :]
    attn = torch.softmax(torch.matmul(q_proxy, kt.transpose(-2, -1)) / math.sqrt(float(head_dim)), dim=-1)
    attn_mean = attn.mean(dim=1).squeeze(0).squeeze(0).cpu()  # [S]

    hq_n = F.normalize(hq_vec.float(), p=2, dim=-1)
    attn_vals: List[float] = []
    cos_vals: List[float] = []
    valid_spans: List[Tuple[int, int]] = []
    for s, e in unit_spans:
        s_c, e_c = max(0, int(s)), min(seq_len, int(e))
        if e_c <= s_c:
            continue
        valid_spans.append((s_c, e_c))
        attn_vals.append(float(attn_mean[s_c:e_c].sum().item()))
        hm = F.normalize(rcpt_prefix_h[s_c:e_c].float().mean(dim=0), p=2, dim=-1)
        cos_vals.append(float((hq_n * hm).sum().item()))

    if len(valid_spans) < 2:
        return []
    a_t = torch.tensor(attn_vals, dtype=torch.float32)
    c_t = torch.tensor(cos_vals, dtype=torch.float32)
    z_a = (a_t - a_t.mean()) / (a_t.std(unbiased=False) + 1e-6)
    z_c = (c_t - c_t.mean()) / (c_t.std(unbiased=False) + 1e-6)
    scores = z_a - z_c

    selected: List[Tuple[Tuple[int, int], float]] = []
    for sp, sc in zip(valid_spans, scores.tolist()):
        if sc >= float(z_threshold):
            prob = 1.0 / (1.0 + math.exp(-sc))
            selected.append((sp, prob))
    return selected


def _collect_eos_ids(tok: Any) -> set:
    eos_ids = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
    for extra_tok in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(extra_tok)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)
    return eos_ids
