#!/usr/bin/env python3
"""ContextPollute v22.3 — First-Principles Optimizations of Windowed Nyquist RoPE.

All methods are 100% zero-training, zero-regex, and dataset-agnostic:
  - e1_nyquist_windowed : v22.2 anchor (Nyquist non-aliasing window + step-12 orthogonal inverse).
  - e1_action_only      : Opt 1 — MDP Action/Observation decoupling (ages past `assistant` actions,
                          preserves `tool` observation receipts intact).
  - e1_adaptive_win     : Opt 2 — Entropy-driven adaptive orthogonal restoration (replaces fixed
                          step-12 cutoff by restoring immediately after decision fork settles).
  - e1_cosine_anneal    : Opt 3 — SO(2) group smooth cosine phase annealing back to exact identity.
  - e1_depth_spectral   : Opt 4+5 — Smooth depth envelope (protects shallow syntax/JSON layers) +
                          head-wise intrinsic low-frequency spectral energy gating (zero extra fwd).
  - e1_full_elegant     : Combined zero-overhead flagship (Opt 1 + 2 + 4 + 5).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

_REPO_EXP_V20 = Path(__file__).resolve().parent.parent / "contextpollute_v20_nod3_19routes"
if _REPO_EXP_V20.exists() and str(_REPO_EXP_V20) not in sys.path:
    sys.path.insert(0, str(_REPO_EXP_V20))

from kv_geometry_core import (  # noqa: E402
    ContextRoleSpans,
    clone_kv_to_device,
    free_kv,
    get_k_tensor,
    get_rope_theta,
    greedy_decode_from_kv,
    iter_kv_layers,
    multiscale_poe_decode,
    offload_kv_to_cpu,
    rotate_half,
    segment_context_roles,
    stop_ids,
)

ALL_ELEGANT5_METHODS: List[str] = [
    # v22.5 2x2 controlled-variable ablation & strict Markov working-slot
    "ab_naive_d5",
    "ab_nyquist_perm",
    "ab_fullband_rev",
    "pvm_markov_strict",
    # v22.4 Positional Virtual Memory (PVM) pollution-localization suite
    "pvm_kv_maxsim",
    "pvm_semantic_graph",
    "pvm_kv_maxsim_ds",
    "pvm_causal_verify",
    "pvm_recency_decay",
    # v22.3 optimization suite
    "e1_nyquist_windowed",
    "e1_action_only",
    "e1_adaptive_win",
    "e1_cosine_anneal",
    "e1_depth_spectral",
    "e1_full_elegant",
    # v22.2 retained methods
    "m11_multiscale_poe",
    "e2_tri_perspective_poe",
    "e3_min_envelope_invariance",
    "e4_jsd_divergence_gate",
    "e1_harmonic_bandpass_rope",
    "e5_entropy_intent_anchoring",
]

ELEGANT5_PRESETS: Dict[str, List[str]] = {
    "v22_5_ablation": [
        "vanilla",
        "ab_naive_d5",
        "ab_nyquist_perm",
        "ab_fullband_rev",
        "pvm_recency_decay",
        "pvm_markov_strict",
        "e1_nyquist_windowed",
    ],
    "v22_4": [
        "vanilla",
        "e1_nyquist_windowed",
        "pvm_kv_maxsim",
        "pvm_semantic_graph",
        "pvm_kv_maxsim_ds",
        "pvm_causal_verify",
        "pvm_recency_decay",
    ],
    "v22_3": [
        "vanilla",
        "e1_nyquist_windowed",
        "e1_action_only",
        "e1_adaptive_win",
        "e1_cosine_anneal",
        "e1_depth_spectral",
        "e1_full_elegant",
    ],
    "all": [
        "vanilla",
        "e1_nyquist_windowed",
        "e1_action_only",
        "e1_adaptive_win",
        "e1_cosine_anneal",
        "e1_depth_spectral",
        "e1_full_elegant",
    ],
    "v22_2": [
        "vanilla",
        "m11_multiscale_poe",
        "e1_nyquist_windowed",
        "e2_tri_perspective_poe",
        "e3_min_envelope_invariance",
        "e4_jsd_divergence_gate",
    ],
}


# ---------------------------------------------------------------------------
# Numerically Safe Information-Theoretic Helpers & MDP Role Extraction
# ---------------------------------------------------------------------------
def _entropy_nats(lp: torch.Tensor) -> float:
    """Exact Shannon entropy H(p) = -sum_i p_i log p_i in nats (>= 0, NaN-safe)."""
    p = lp.exp()
    term = torch.where(p > 0.0, p * lp, torch.zeros_like(lp))
    return float((-term.sum()).clamp(min=0.0).item())


def _jsd_bits(lp_a: torch.Tensor, lp_b: torch.Tensor) -> float:
    """Jensen-Shannon divergence in bits in [0, 1] between two log-prob vectors."""
    p_a = lp_a.exp()
    p_b = lp_b.exp()
    m = 0.5 * (p_a + p_b).clamp(min=1e-12)
    log_m = m.log()
    kl_a = torch.where(p_a > 0.0, p_a * (lp_a - log_m), torch.zeros_like(lp_a)).sum()
    kl_b = torch.where(p_b > 0.0, p_b * (lp_b - log_m), torch.zeros_like(lp_b)).sum()
    jsd_nats = 0.5 * (kl_a + kl_b)
    return float(max(0.0, jsd_nats.item() / math.log(2.0)))


def extract_action_spans(
    messages: Sequence[Dict[str, Any]],
    msg_spans: Sequence[Tuple[int, int]],
    prefix_len: int,
) -> List[Tuple[int, int]]:
    """Extract historical `assistant` action spans only (excluding `tool` observations).

    Purely uses Chat Template role metadata (MDP Action vs Observation separation).
    """
    last_user_idx = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    action_spans: List[Tuple[int, int]] = []
    for i, (m, sp) in enumerate(zip(messages, msg_spans)):
        if last_user_idx >= 0 and i >= last_user_idx:
            continue
        s = max(0, min(int(sp[0]), prefix_len))
        e = max(s, min(int(sp[1]), prefix_len))
        if e <= s:
            continue
        role = m.get("role")
        text = str(m.get("content") or "")
        if role == "assistant" and (m.get("tool_calls") or "<tool_call>" in text or '"name"' in text):
            action_spans.append((s, e))
    return action_spans


# ---------------------------------------------------------------------------
# Nyquist Non-Aliasing Weights, Depth Envelope, & Head Spectral Energy Gating
# ---------------------------------------------------------------------------
def compute_nyquist_monotonic_weights(
    inv_freq: torch.Tensor,
    delta_magnitude: float,
    *,
    sharpness: float = 3.0,
) -> torch.Tensor:
    """Smooth Nyquist non-aliasing gate g_k in (0, 1) for a shift of `delta_magnitude`."""
    d_mag = max(256.0, float(delta_magnitude))
    wavelengths = (2.0 * math.pi) / inv_freq.float().clamp(min=1e-12)
    nyquist_wl = 2.0 * d_mag
    log_ratio = torch.log(wavelengths) - math.log(nyquist_wl)
    return torch.sigmoid(float(sharpness) * log_ratio)


compute_harmonic_bandpass_weights = compute_nyquist_monotonic_weights


def _depth_envelope(layer_idx: int, n_layers: int, start_frac: float = 0.25, ramp_width: float = 0.50) -> float:
    """Smooth sin^2 depth envelope: 0 at shallow syntax layers, 1 in deep routing layers."""
    if n_layers <= 1:
        return 1.0
    u = float(layer_idx) / float(n_layers - 1)
    x = max(0.0, min(1.0, (u - float(start_frac)) / max(1e-6, float(ramp_width))))
    return float(math.sin(0.5 * math.pi * x) ** 2)


def _compute_head_spectral_scales(
    kv: Any,
    spans: Sequence[Tuple[int, int]],
    g_ref: torch.Tensor,
    *,
    start_layer_frac: float = 0.15,
    min_scale: float = 0.25,
    max_scale: float = 2.0,
) -> Dict[int, torch.Tensor]:
    """Compute per-layer, per-KV-head normalized low-frequency energy ratios from frozen K.

    Zero extra forward passes. Stored once before aging so forward and inverse rotations
    use the EXACT same per-head scaling (preserving exact SO(2) orthogonality!).
    """
    n_layers, mode = iter_kv_layers(kv)
    l0 = int(n_layers * start_layer_frac)
    head_dim = get_k_tensor(kv, min(l0, n_layers - 1), mode).shape[-1]
    g_full = torch.cat([g_ref, g_ref], dim=-1).view(1, 1, 1, head_dim)
    scales: Dict[int, torch.Tensor] = {}

    for li in range(l0, n_layers):
        k = get_k_tensor(kv, li, mode)
        seq_len = k.shape[2]
        dev = k.device
        gf = g_full.to(dev)
        low_e = torch.zeros(k.shape[1], device=dev, dtype=torch.float32)
        tot_e = torch.zeros(k.shape[1], device=dev, dtype=torch.float32)
        for s, e in spans:
            s_c = max(0, min(int(s), seq_len))
            e_c = max(s_c, min(int(e), seq_len))
            if e_c <= s_c:
                continue
            seg = k[:, :, s_c:e_c, :].float()
            sq = seg * seg
            low_e += (sq * gf).sum(dim=(0, 2, 3))
            tot_e += sq.sum(dim=(0, 2, 3))
        ratio = low_e / tot_e.clamp(min=1e-8)
        mean_r = ratio.mean().clamp(min=1e-8)
        norm_scale = (ratio / mean_r).clamp(min=float(min_scale), max=float(max_scale))
        scales[li] = norm_scale.detach().cpu()
    return scales


def apply_harmonic_bandpass_rope_inplace(
    kv: Any,
    spans: Sequence[Tuple[int, int]],
    query_pos: int,
    *,
    rope_theta: float = 1000000.0,
    start_layer_frac: float = 0.15,
    scale_mult: float = 2.0,
    min_delta: float = 4096.0,
    max_delta: float = 16384.0,
    sharpness: float = 3.0,
    sign: float = -1.0,
    fraction: float = 1.0,
    use_depth_envelope: bool = False,
    head_scales: Optional[Dict[int, torch.Tensor]] = None,
    span_weights: Optional[Sequence[float]] = None,
    use_nyquist: bool = True,
) -> Dict[str, float]:
    """In-place Nyquist non-aliasing RoPE rotation with optional depth/head gating & exact SO(2) fraction.

    Because RoPE rotations form an abelian SO(2) group per frequency pair, passing
    `fraction` in multiple incremental steps summing to `-1.0` followed by `+1.0`
    restores the exact original KV tensor up to float32 precision (~1e-6).
    """
    raw_pairs = [
        (int(s), int(e), 1.0 if span_weights is None else float(span_weights[i]))
        for i, (s, e) in enumerate(spans)
        if int(e) > int(s)
    ]
    valid_pairs = [(s, e, w) for s, e, w in raw_pairs if w > 1e-4]
    if not valid_pairs or abs(float(fraction)) < 1e-9:
        return {"applied": 0.0, "mean_distance": 0.0, "mean_delta": 0.0}

    n_layers, mode = iter_kv_layers(kv)
    l0 = int(n_layers * start_layer_frac)
    head_dim = get_k_tensor(kv, min(l0, n_layers - 1), mode).shape[-1]
    inv_freq = (
        rope_theta.float()
        if torch.is_tensor(rope_theta)
        else 1.0
        / (
            float(rope_theta)
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim))
        )
    )

    span_plans: List[Tuple[int, int, float, torch.Tensor]] = []
    dists: List[float] = []
    deltas: List[float] = []
    for s, e, w_m in valid_pairs:
        mid = 0.5 * (s + e)
        d = max(64.0, float(query_pos) - mid)
        delta_mag = min(float(max_delta), max(float(min_delta), float(scale_mult) * d))
        g_k = (
            compute_nyquist_monotonic_weights(inv_freq, delta_mag, sharpness=sharpness)
            if use_nyquist
            else torch.ones_like(inv_freq)
        )
        dp = float(sign) * float(fraction) * float(w_m) * delta_mag
        span_plans.append((s, e, dp, g_k))
        dists.append(d)
        deltas.append(dp)

    for li in range(l0, n_layers):
        depth_w = _depth_envelope(li, n_layers) if use_depth_envelope else 1.0
        if depth_w < 1e-6:
            continue
        k = get_k_tensor(kv, li, mode)
        seq_len = k.shape[2]
        dev = k.device
        inv_f = inv_freq.to(dev)
        h_w = (
            head_scales[li].to(dev).view(1, -1, 1, 1)
            if (head_scales is not None and li in head_scales)
            else None
        )
        for s, e, dp, g_k in span_plans:
            s_c = max(0, min(s, seq_len))
            e_c = max(s_c, min(e, seq_len))
            if e_c <= s_c:
                continue
            angles = (dp * depth_w * inv_f) * g_k.to(dev)  # [half]
            emb = torch.cat([angles, angles], dim=-1).view(1, 1, 1, head_dim)
            if h_w is not None:
                emb = emb * h_w  # [1, n_kv_heads, 1, head_dim]
            cos_e = torch.cos(emb)
            sin_e = torch.sin(emb)
            seg = k[:, :, s_c:e_c, :].float()
            k[:, :, s_c:e_c, :] = (seg * cos_e + rotate_half(seg) * sin_e).to(k.dtype)

    return {
        "applied": float(len(span_plans)),
        "mean_distance": round(sum(dists) / len(dists), 1),
        "mean_delta": round(sum(deltas) / len(deltas), 1),
    }


def _query_anchor_pos(roles: ContextRoleSpans, base_kv: Any) -> int:
    if roles.last_user_span is not None:
        return int(roles.last_user_span[0])
    _, mode = iter_kv_layers(base_kv)
    return int(get_k_tensor(base_kv, 0, mode).shape[2])


def _prep_head_scales(
    kv: Any,
    spans: Sequence[Tuple[int, int]],
    query_pos: int,
    rope_theta: float,
    min_delta: float = 4096.0,
) -> Dict[int, torch.Tensor]:
    n_layers, mode = iter_kv_layers(kv)
    head_dim = get_k_tensor(kv, 0, mode).shape[-1]
    inv_freq = (
        rope_theta.float()
        if torch.is_tensor(rope_theta)
        else 1.0
        / (float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
    )
    g_ref = compute_nyquist_monotonic_weights(inv_freq, min_delta)
    return _compute_head_spectral_scales(kv, spans, g_ref)


# ---------------------------------------------------------------------------
# Unified Windowed / Adaptive / Cosine-Annealed Nyquist Decoder
# ---------------------------------------------------------------------------
@torch.no_grad()
def nyquist_windowed_decode(
    model: Any,
    tokenizer: Any,
    last_id: int,
    base_kv: Any,
    roles: ContextRoleSpans,
    *,
    target_spans: Optional[Sequence[Tuple[int, int]]] = None,
    rope_theta: float = 1000000.0,
    window_mode: str = "fixed",  # "fixed" | "adaptive_entropy" | "cosine_anneal"
    window_steps: int = 12,
    max_adaptive_steps: int = 16,
    boilerplate_entropy_nats: float = 0.05,
    settle_k: int = 2,
    use_depth_envelope: bool = False,
    use_head_spectral: bool = False,
    span_weights: Optional[Sequence[float]] = None,
    use_nyquist: bool = True,
    reversible: bool = True,
    max_new_tokens: int = 256,
) -> Tuple[str, Dict[str, Any]]:
    """Zero-extra-KV-memory Windowed Nyquist RoPE supporting fixed, adaptive, and cosine modes."""
    spans = list(target_spans) if target_spans is not None else list(roles.hist_tool_spans)
    dev = next(model.parameters()).device
    eos_ids = stop_ids(tokenizer)
    q_pos = _query_anchor_pos(roles, base_kv)

    kv_c = clone_kv_to_device(base_kv, dev)
    head_scales = (
        _prep_head_scales(kv_c, spans, q_pos, rope_theta) if use_head_spectral else None
    )

    meta = apply_harmonic_bandpass_rope_inplace(
        kv_c,
        spans,
        q_pos,
        rope_theta=rope_theta,
        sign=-1.0,
        fraction=1.0,
        use_depth_envelope=use_depth_envelope,
        head_scales=head_scales,
        span_weights=span_weights,
        use_nyquist=use_nyquist,
    )

    cur_id = int(last_id)
    gen_ids: List[int] = []
    restored = False
    restore_step = -1
    saw_decision_fork = False
    low_ent_streak = 0
    # For cosine annealing: track remaining aging fraction (starts at 1.0, smoothly returns to 0.0)
    rem_frac = 1.0

    try:
        for st in range(max_new_tokens):
            if reversible and window_mode == "fixed" and st == window_steps and not restored:
                apply_harmonic_bandpass_rope_inplace(
                    kv_c,
                    spans,
                    q_pos,
                    rope_theta=rope_theta,
                    sign=+1.0,
                    fraction=1.0,
                    use_depth_envelope=use_depth_envelope,
                    head_scales=head_scales,
                    span_weights=span_weights,
                    use_nyquist=use_nyquist,
                )
                restored = True
                restore_step = st
            elif reversible and window_mode == "cosine_anneal" and not restored and st > 0:
                if st >= window_steps:
                    step_restore = rem_frac
                    rem_frac = 0.0
                    restored = True
                    restore_step = st
                else:
                    target_frac = 0.5 * (1.0 + math.cos(math.pi * float(st) / float(window_steps)))
                    step_restore = max(0.0, rem_frac - target_frac)
                    rem_frac = target_frac
                if step_restore > 1e-7:
                    apply_harmonic_bandpass_rope_inplace(
                        kv_c,
                        spans,
                        q_pos,
                        rope_theta=rope_theta,
                        sign=+1.0,
                        fraction=step_restore,
                        use_depth_envelope=use_depth_envelope,
                        head_scales=head_scales,
                        span_weights=span_weights,
                        use_nyquist=use_nyquist,
                    )

            out = model(
                input_ids=torch.tensor([[cur_id]], dtype=torch.long, device=dev),
                past_key_values=kv_c,
                use_cache=True,
                logits_to_keep=1,
            )
            kv_c = out.past_key_values
            logits = out.logits[0, -1].float()
            nxt = int(logits.argmax().item())
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            cur_id = nxt

            if window_mode == "adaptive_entropy" and not restored:
                h_t = _entropy_nats(F.log_softmax(logits, dim=-1))
                if h_t > float(boilerplate_entropy_nats):
                    saw_decision_fork = True
                    low_ent_streak = 0
                elif saw_decision_fork:
                    low_ent_streak += 1

                if (saw_decision_fork and low_ent_streak >= settle_k) or (st + 1 >= max_adaptive_steps):
                    apply_harmonic_bandpass_rope_inplace(
                        kv_c,
                        spans,
                        q_pos,
                        rope_theta=rope_theta,
                        sign=+1.0,
                        fraction=1.0,
                        use_depth_envelope=use_depth_envelope,
                        head_scales=head_scales,
                        span_weights=span_weights,
                        use_nyquist=use_nyquist,
                    )
                    restored = True
                    restore_step = st + 1
    finally:
        free_kv(kv_c)

    meta["restored"] = restored
    meta["restore_step"] = restore_step
    meta["n_spans"] = len(spans)
    return tokenizer.decode(gen_ids, skip_special_tokens=False), meta


# ---------------------------------------------------------------------------
# Retained v22.2 Multi-Scale & Gated Helpers
# ---------------------------------------------------------------------------
def _build_nyquist_multiscale_views(
    base_kv: Any,
    roles: ContextRoleSpans,
    dev: torch.device,
    *,
    rope_theta: float = 1000000.0,
) -> List[Any]:
    q_pos = _query_anchor_pos(roles, base_kv)
    kv0 = clone_kv_to_device(base_kv, dev)
    kv1 = clone_kv_to_device(base_kv, dev)
    apply_harmonic_bandpass_rope_inplace(
        kv1, roles.hist_tool_spans, q_pos, rope_theta=rope_theta, min_delta=1024.0, scale_mult=1.0
    )
    kv2 = clone_kv_to_device(base_kv, dev)
    apply_harmonic_bandpass_rope_inplace(
        kv2, roles.hist_tool_spans, q_pos, rope_theta=rope_theta, min_delta=4096.0, scale_mult=2.0
    )
    return [kv0, kv1, kv2]


@torch.no_grad()
def _multi_view_consensus_decode(
    model: Any,
    tokenizer: Any,
    last_id: int,
    kvs: List[Any],
    *,
    aggregator: str = "poe",
    consensus_k: int = 3,
    min_informative_steps: int = 1,
    boilerplate_entropy_nats: float = 0.05,
    max_multi_steps: int = 24,
    max_new_tokens: int = 256,
) -> Tuple[str, Dict[str, Any]]:
    dev = next(model.parameters()).device
    eos_ids = stop_ids(tokenizer)
    cur_id = int(last_id)
    gen_ids: List[int] = []
    finished = False
    agree_streak = 0
    informative_steps = 0
    multi_steps_used = 0
    disagreements = 0
    try:
        for _ in range(min(max_multi_steps, max_new_tokens)):
            multi_steps_used += 1
            lps: List[torch.Tensor] = []
            top1s: List[int] = []
            for i in range(len(kvs)):
                out = model(
                    input_ids=torch.tensor([[cur_id]], dtype=torch.long, device=dev),
                    past_key_values=kvs[i],
                    use_cache=True,
                    logits_to_keep=1,
                )
                kvs[i] = out.past_key_values
                lp = F.log_softmax(out.logits[0, -1].float(), dim=-1)
                lps.append(lp)
                top1s.append(int(lp.argmax().item()))
            stacked = torch.stack(lps, dim=0)
            score = stacked.min(dim=0).values if aggregator == "min_envelope" else stacked.mean(dim=0)
            nxt = int(score.argmax().item())
            if nxt in eos_ids:
                finished = True
                break
            gen_ids.append(nxt)
            cur_id = nxt
            all_agree = len(set(top1s)) == 1
            if (not all_agree) or (_entropy_nats(lps[0]) > float(boilerplate_entropy_nats)):
                informative_steps += 1
            if all_agree:
                if informative_steps >= min_informative_steps:
                    agree_streak += 1
                    if agree_streak >= consensus_k:
                        break
            else:
                disagreements += 1
                agree_streak = 0
        kv_cont = kvs[0]
        for i in range(1, len(kvs)):
            free_kv(kvs[i])
            kvs[i] = None
        if not finished and len(gen_ids) < max_new_tokens:
            _, rest_ids, kv_cont = greedy_decode_from_kv(
                model, tokenizer, cur_id, kv_cont, max_new_tokens=max_new_tokens - len(gen_ids)
            )
            gen_ids.extend(rest_ids)
        free_kv(kv_cont)
        kvs[0] = None
    finally:
        for kv in kvs:
            if kv is not None:
                free_kv(kv)
    return tokenizer.decode(gen_ids, skip_special_tokens=False), {
        "multi_steps_used": multi_steps_used,
        "informative_steps": informative_steps,
        "disagreements": disagreements,
        "early_exited": agree_streak >= consensus_k,
    }


@torch.no_grad()
def jsd_divergence_gate_decode(
    model: Any,
    tokenizer: Any,
    last_id: int,
    base_kv: Any,
    roles: ContextRoleSpans,
    *,
    rope_theta: float = 1000000.0,
    max_probe_tokens: int = 16,
    max_informative_probes: int = 4,
    boilerplate_entropy_nats: float = 0.05,
    jsd_threshold_bits: float = 0.10,
    consensus_k: int = 3,
    max_multi_steps: int = 24,
    max_new_tokens: int = 256,
    vanilla_text: Optional[str] = None,
) -> Tuple[str, bool, Dict[str, Any]]:
    dev = next(model.parameters()).device
    eos_ids = stop_ids(tokenizer)
    q_pos = _query_anchor_pos(roles, base_kv)
    kv0 = clone_kv_to_device(base_kv, dev)
    kv1 = clone_kv_to_device(base_kv, dev)
    apply_harmonic_bandpass_rope_inplace(
        kv1, roles.hist_tool_spans, q_pos, rope_theta=rope_theta, min_delta=4096.0
    )
    triggered = False
    max_jsd = 0.0
    probe_gen: List[int] = []
    cur_id = int(last_id)
    finished = False
    informative_seen = 0
    probed_tokens = 0
    try:
        for _ in range(min(max_probe_tokens, max_new_tokens)):
            probed_tokens += 1
            out0 = model(
                input_ids=torch.tensor([[cur_id]], dtype=torch.long, device=dev),
                past_key_values=kv0,
                use_cache=True,
                logits_to_keep=1,
            )
            kv0 = out0.past_key_values
            lp0 = F.log_softmax(out0.logits[0, -1].float(), dim=-1)
            out1 = model(
                input_ids=torch.tensor([[cur_id]], dtype=torch.long, device=dev),
                past_key_values=kv1,
                use_cache=True,
                logits_to_keep=1,
            )
            kv1 = out1.past_key_values
            lp1 = F.log_softmax(out1.logits[0, -1].float(), dim=-1)
            jsd = _jsd_bits(lp0, lp1)
            if jsd > max_jsd:
                max_jsd = jsd
            t0 = int(lp0.argmax().item())
            t1 = int(lp1.argmax().item())
            if t0 != t1 and jsd > float(jsd_threshold_bits):
                triggered = True
                break
            if t0 in eos_ids:
                finished = True
                break
            probe_gen.append(t0)
            cur_id = t0
            if (t0 != t1) or (_entropy_nats(lp0) > float(boilerplate_entropy_nats)):
                informative_seen += 1
                if informative_seen >= max_informative_probes:
                    break
        free_kv(kv1)
        kv1 = None
        if not triggered:
            if vanilla_text is not None:
                free_kv(kv0)
                kv0 = None
                return vanilla_text, False, {"max_jsd_bits": round(max_jsd, 4), "probed_tokens": probed_tokens}
            if not finished and len(probe_gen) < max_new_tokens:
                _, rest_ids, kv0 = greedy_decode_from_kv(
                    model, tokenizer, cur_id, kv0, max_new_tokens=max_new_tokens - len(probe_gen)
                )
                probe_gen.extend(rest_ids)
            free_kv(kv0)
            kv0 = None
            return (
                tokenizer.decode(probe_gen, skip_special_tokens=False),
                False,
                {"max_jsd_bits": round(max_jsd, 4), "probed_tokens": probed_tokens},
            )
        free_kv(kv0)
        kv0 = None
    finally:
        if kv0 is not None:
            free_kv(kv0)
        if kv1 is not None:
            free_kv(kv1)
    kvs = _build_nyquist_multiscale_views(base_kv, roles, dev, rope_theta=rope_theta)
    txt, poe_meta = _multi_view_consensus_decode(
        model, tokenizer, last_id, kvs, aggregator="poe", consensus_k=consensus_k,
        max_multi_steps=max_multi_steps, max_new_tokens=max_new_tokens,
    )
    return txt, True, {"max_jsd_bits": round(max_jsd, 4), "probed_tokens": probed_tokens, **poe_meta}


def build_pure_intent_prefix_ids(
    prefix_ids: Sequence[int],
    roles: ContextRoleSpans,
) -> Optional[List[int]]:
    if roles.last_user_span is None:
        return None
    parts: List[int] = []
    if roles.system_schema_span is not None:
        ss, se = roles.system_schema_span
        if se > ss:
            parts.extend(prefix_ids[ss:se])
    us, _ = roles.last_user_span
    if len(prefix_ids) > us:
        parts.extend(prefix_ids[us:])
    return parts if parts else None



# ---------------------------------------------------------------------------
# v22.4 Positional Virtual Memory (PVM): Zero-Training Pollution Localization
# ---------------------------------------------------------------------------
def derotate_keys_span(
    k_layer: torch.Tensor,
    s: int,
    e: int,
    inv_freq: torch.Tensor,
    *,
    max_tokens: int = 256,
) -> Optional[torch.Tensor]:
    """Invert RoPE on cached Keys K_i = R(i) K_i^raw -> K_i^raw in [T, H*D] unit vectors."""
    seq_len = int(k_layer.shape[2])
    s_c = max(0, min(int(s), seq_len))
    e_c = max(s_c, min(int(e), seq_len))
    n_tok = e_c - s_c
    if n_tok <= 0:
        return None
    dev = k_layer.device
    if n_tok > max_tokens:
        pos = torch.linspace(s_c, e_c - 1, steps=max_tokens, device=dev).long()
    else:
        pos = torch.arange(s_c, e_c, dtype=torch.long, device=dev)
    seg = k_layer[:, :, pos, :].float()  # [1, n_kv_heads, T, head_dim]
    inv_f = inv_freq.to(dev)
    angles = pos.float().unsqueeze(-1) * inv_f.unsqueeze(0)  # [T, half]
    emb = torch.cat([angles, angles], dim=-1).view(1, 1, pos.shape[0], -1)
    # Exact SO(2) inverse of R(+pos): cos(-x)=cos(x), sin(-x)=-sin(x)
    k_raw = seg * torch.cos(emb) - rotate_half(seg) * torch.sin(emb)
    flat = k_raw[0].permute(1, 0, 2).reshape(pos.shape[0], -1)  # [T, n_kv_heads * head_dim]
    return F.normalize(flat, p=2, dim=-1, eps=1e-6)


def _maxsim_score(u_vecs: torch.Tensor, s_vecs: torch.Tensor) -> float:
    """ColBERT-style token-level MaxSim: mean_i max_j <u_i, s_j>."""
    sim_mat = torch.matmul(u_vecs, s_vecs.transpose(0, 1))  # [T_u, T_s]
    return float(sim_mat.max(dim=-1).values.mean().item())


@torch.no_grad()
def compute_pvm_span_scores(
    base_kv: Any,
    roles: ContextRoleSpans,
    spans: Sequence[Tuple[int, int]],
    *,
    rope_theta: float = 1000000.0,
    mode: str = "kv_maxsim",  # "kv_maxsim" | "semantic_graph" | "recency_decay"
    beta: float = 10.0,
    gamma: float = 0.9,
) -> Tuple[List[float], Dict[str, Any]]:
    """Compute per-span Page-Out weights p_m in [0, 1] (0=Active Working Memory, 1=Polluted Archive)."""
    n_spans = len(spans)
    if n_spans == 0:
        return [], {"pvm_mode": mode, "weights": []}

    if mode == "recency_decay":
        weights = [0.25] if n_spans == 1 else ([1.0] * (n_spans - 1) + [0.25])
        return weights, {"pvm_mode": mode, "weights": weights}

    if mode == "markov_strict":
        weights = [0.0] if n_spans == 1 else ([1.0] * (n_spans - 1) + [0.0])
        return weights, {"pvm_mode": mode, "weights": weights}

    if roles.last_user_span is None or roles.last_user_span[1] <= roles.last_user_span[0]:
        return [1.0] * n_spans, {"pvm_mode": mode, "fallback": "no_user_span", "weights": [1.0] * n_spans}

    n_layers, kv_mode = iter_kv_layers(base_kv)
    l_lo = max(0, int(0.50 * n_layers))
    l_hi = max(l_lo, min(n_layers - 1, int(0.85 * n_layers)))
    if l_hi > l_lo:
        anchor_layers = sorted(set(int(round(x)) for x in torch.linspace(l_lo, l_hi, steps=min(4, l_hi - l_lo + 1)).tolist()))
    else:
        anchor_layers = [l_lo]

    head_dim = int(get_k_tensor(base_kv, anchor_layers[0], kv_mode).shape[-1])
    inv_freq = (
        rope_theta.float()
        if torch.is_tensor(rope_theta)
        else 1.0
        / (float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
    )

    u_s, u_e = roles.last_user_span
    sys_span = roles.system_schema_span
    has_sys = sys_span is not None and (int(sys_span[1]) - int(sys_span[0])) >= 4

    r_direct_acc = [0.0] * n_spans
    r_sys_acc = 0.0
    n_sys_layers = 0
    pair_acc = [[0.0] * n_spans for _ in range(n_spans)] if (mode == "semantic_graph" and n_spans >= 2) else None
    n_used = 0

    for li in anchor_layers:
        k_l = get_k_tensor(base_kv, li, kv_mode)
        u_vec = derotate_keys_span(k_l, u_s, u_e, inv_freq, max_tokens=64)
        if u_vec is None:
            continue
        s_vecs = [derotate_keys_span(k_l, s, e, inv_freq, max_tokens=256) for s, e in spans]
        for m, sv in enumerate(s_vecs):
            if sv is not None:
                r_direct_acc[m] += _maxsim_score(u_vec, sv)
        if has_sys:
            sys_v = derotate_keys_span(k_l, sys_span[0], sys_span[1], inv_freq, max_tokens=256)
            if sys_v is not None:
                r_sys_acc += _maxsim_score(u_vec, sys_v)
                n_sys_layers += 1
        if pair_acc is not None:
            for a in range(n_spans):
                if s_vecs[a] is None:
                    continue
                for b in range(n_spans):
                    if a == b or s_vecs[b] is None:
                        continue
                    pair_acc[a][b] += _maxsim_score(s_vecs[a], s_vecs[b])
        n_used += 1

    if n_used == 0:
        return [1.0] * n_spans, {"pvm_mode": mode, "fallback": "empty_layers", "weights": [1.0] * n_spans}

    r_direct = [v / float(n_used) for v in r_direct_acc]
    r_sys = (r_sys_acc / float(n_sys_layers)) if n_sys_layers > 0 else 0.35

    if pair_acc is not None:
        r_eff = list(r_direct)
        for m in range(n_spans):
            best = r_direct[m]
            for k in range(n_spans):
                if k == m:
                    continue
                g_km = pair_acc[k][m] / float(n_used)
                hop = float(gamma) * min(r_direct[k], g_km)
                if hop > best:
                    best = hop
            r_eff[m] = best
    else:
        r_eff = r_direct

    denom = max(0.05, 1.0 - r_sys)
    weights: List[float] = []
    for r_m in r_eff:
        margin = (r_m - r_sys) / denom
        # High relevance (margin > 0) -> low page-out weight; low relevance -> high page-out weight
        z = max(-50.0, min(50.0, float(beta) * margin))
        w = 1.0 / (1.0 + math.exp(z))
        if w < 0.05:
            w = 0.0
        weights.append(round(w, 4))

    diag = {
        "pvm_mode": mode,
        "r_sys": round(r_sys, 4),
        "r_eff": [round(x, 4) for x in r_eff],
        "weights": weights,
    }
    return weights, diag


@torch.no_grad()
def pvm_causal_verify_decode(
    model: Any,
    tokenizer: Any,
    last_id: int,
    base_kv: Any,
    roles: ContextRoleSpans,
    *,
    rope_theta: float = 1000000.0,
    window_steps: int = 12,
    jsd_threshold: float = 0.03,
    max_probe_tokens: int = 12,
    max_informative_probes: int = 2,
    boilerplate_entropy_nats: float = 0.05,
    max_new_tokens: int = 256,
    vanilla_text: Optional[str] = None,
) -> Tuple[str, bool, Dict[str, Any]]:
    """L3: Fast L1 semantic screening + boilerplate-skipping JSD causal entrainment verification."""
    spans = list(roles.hist_tool_spans)
    dev = next(model.parameters()).device
    eos_ids = stop_ids(tokenizer)
    q_pos = _query_anchor_pos(roles, base_kv)

    weights, pvm_meta = compute_pvm_span_scores(base_kv, roles, spans, rope_theta=rope_theta, mode="kv_maxsim")
    if not weights or max(weights) < 1e-4:
        if vanilla_text is not None:
            return vanilla_text, False, {**pvm_meta, "causal_gate": "all_active"}
        kv_c = clone_kv_to_device(base_kv, dev)
        txt, _, kv_c = greedy_decode_from_kv(model, tokenizer, last_id, kv_c, max_new_tokens=max_new_tokens)
        free_kv(kv_c)
        return txt, False, {**pvm_meta, "causal_gate": "all_active"}

    kv_v: Optional[Any] = clone_kv_to_device(base_kv, dev)
    kv_c: Optional[Any] = clone_kv_to_device(base_kv, dev)
    meta = apply_harmonic_bandpass_rope_inplace(
        kv_c, spans, q_pos, rope_theta=rope_theta, sign=-1.0, fraction=1.0, span_weights=weights
    )

    triggered = False
    max_jsd = 0.0
    probed_tokens = 0
    informative_seen = 0
    gen_ids: List[int] = []
    cur_id = int(last_id)
    finished = False
    restored = False
    restore_step = -1

    try:
        probe_lim = min(max_probe_tokens, max_new_tokens)
        for st in range(probe_lim):
            probed_tokens += 1
            out_v = model(
                input_ids=torch.tensor([[cur_id]], dtype=torch.long, device=dev),
                past_key_values=kv_v,
                use_cache=True,
                logits_to_keep=1,
            )
            kv_v = out_v.past_key_values
            lp_van = F.log_softmax(out_v.logits[0, -1].float(), dim=-1)
            top1_van = int(lp_van.argmax().item())

            out_a = model(
                input_ids=torch.tensor([[cur_id]], dtype=torch.long, device=dev),
                past_key_values=kv_c,
                use_cache=True,
                logits_to_keep=1,
            )
            kv_c = out_a.past_key_values
            lp_aged = F.log_softmax(out_a.logits[0, -1].float(), dim=-1)
            top1_aged = int(lp_aged.argmax().item())

            jsd = _jsd_bits(lp_van, lp_aged)
            if jsd > max_jsd:
                max_jsd = jsd

            if top1_aged != top1_van or jsd >= float(jsd_threshold):
                triggered = True
                if top1_aged in eos_ids:
                    finished = True
                else:
                    gen_ids.append(top1_aged)
                    cur_id = top1_aged
                break

            if top1_van in eos_ids:
                finished = True
                break
            gen_ids.append(top1_van)
            cur_id = top1_van

            if _entropy_nats(lp_van) > float(boilerplate_entropy_nats):
                informative_seen += 1
                if informative_seen >= max_informative_probes:
                    break

        if not triggered:
            free_kv(kv_c)
            kv_c = None
            if vanilla_text is not None:
                free_kv(kv_v)
                kv_v = None
                return vanilla_text, False, {
                    **pvm_meta,
                    "causal_jsd": round(max_jsd, 4),
                    "probed_tokens": probed_tokens,
                    "causal_gate": "pass_vanilla",
                }
            if not finished and len(gen_ids) < max_new_tokens:
                _, rest_ids, kv_v = greedy_decode_from_kv(
                    model, tokenizer, cur_id, kv_v, max_new_tokens=max_new_tokens - len(gen_ids)
                )
                gen_ids.extend(rest_ids)
            free_kv(kv_v)
            kv_v = None
            return tokenizer.decode(gen_ids, skip_special_tokens=False), False, {
                **pvm_meta,
                "causal_jsd": round(max_jsd, 4),
                "probed_tokens": probed_tokens,
                "causal_gate": "pass_vanilla",
            }

        # Active pollution verified: free vanilla KV and continue reversible Nyquist window
        free_kv(kv_v)
        kv_v = None
        if not finished:
            for st in range(len(gen_ids), max_new_tokens):
                if st >= window_steps and not restored:
                    apply_harmonic_bandpass_rope_inplace(
                        kv_c, spans, q_pos, rope_theta=rope_theta, sign=+1.0, fraction=1.0, span_weights=weights
                    )
                    restored = True
                    restore_step = st
                out = model(
                    input_ids=torch.tensor([[cur_id]], dtype=torch.long, device=dev),
                    past_key_values=kv_c,
                    use_cache=True,
                    logits_to_keep=1,
                )
                kv_c = out.past_key_values
                nxt = int(out.logits[0, -1].float().argmax().item())
                if nxt in eos_ids:
                    break
                gen_ids.append(nxt)
                cur_id = nxt
    finally:
        if kv_v is not None:
            free_kv(kv_v)
        if kv_c is not None:
            free_kv(kv_c)

    txt = tokenizer.decode(gen_ids, skip_special_tokens=False)
    meta.update({
        **pvm_meta,
        "causal_jsd": round(max_jsd, 4),
        "probed_tokens": probed_tokens,
        "causal_gate": "triggered",
        "restored": restored,
        "restore_step": restore_step,
        "n_spans": len(spans),
    })
    return txt, True, meta

# ---------------------------------------------------------------------------
# Unified Dispatcher
# ---------------------------------------------------------------------------
@torch.no_grad()
def execute_elegant5_method(
    method: str,
    model: Any,
    tokenizer: Any,
    base_kv: Any,
    last_id: int,
    roles: ContextRoleSpans,
    *,
    rope_theta: float = 1000000.0,
    max_new_tokens: int = 256,
    vanilla_text: Optional[str] = None,
    pure_intent_kv: Optional[Any] = None,
    action_spans: Optional[Sequence[Tuple[int, int]]] = None,
) -> Tuple[str, bool, Dict[str, Any]]:
    dev = next(model.parameters()).device

    if method == "vanilla" or not roles.hist_tool_spans:
        if vanilla_text is not None:
            return vanilla_text, False, {}
        kv_c = clone_kv_to_device(base_kv, dev)
        txt, _, kv_c = greedy_decode_from_kv(
            model, tokenizer, last_id, kv_c, max_new_tokens=max_new_tokens
        )
        free_kv(kv_c)
        return txt, False, {}

    # v22.4 Positional Virtual Memory (PVM) pollution-localization suite
    # v22.5 2x2 controlled-variable ablation (exact same Markov working-slot spans)
    if method == "ab_naive_d5":
        w, pvm_meta = compute_pvm_span_scores(
            base_kv, roles, roles.hist_tool_spans, rope_theta=rope_theta, mode="recency_decay"
        )
        txt, meta = nyquist_windowed_decode(
            model, tokenizer, last_id, base_kv, roles,
            rope_theta=rope_theta, window_mode="fixed", span_weights=w,
            use_nyquist=False, reversible=False, max_new_tokens=max_new_tokens,
        )
        meta.update(pvm_meta)
        return txt, True, meta

    if method == "ab_nyquist_perm":
        w, pvm_meta = compute_pvm_span_scores(
            base_kv, roles, roles.hist_tool_spans, rope_theta=rope_theta, mode="recency_decay"
        )
        txt, meta = nyquist_windowed_decode(
            model, tokenizer, last_id, base_kv, roles,
            rope_theta=rope_theta, window_mode="fixed", span_weights=w,
            use_nyquist=True, reversible=False, max_new_tokens=max_new_tokens,
        )
        meta.update(pvm_meta)
        return txt, True, meta

    if method == "ab_fullband_rev":
        w, pvm_meta = compute_pvm_span_scores(
            base_kv, roles, roles.hist_tool_spans, rope_theta=rope_theta, mode="recency_decay"
        )
        txt, meta = nyquist_windowed_decode(
            model, tokenizer, last_id, base_kv, roles,
            rope_theta=rope_theta, window_mode="fixed", span_weights=w,
            use_nyquist=False, reversible=True, max_new_tokens=max_new_tokens,
        )
        meta.update(pvm_meta)
        return txt, True, meta

    if method == "pvm_markov_strict":
        w, pvm_meta = compute_pvm_span_scores(
            base_kv, roles, roles.hist_tool_spans, rope_theta=rope_theta, mode="markov_strict"
        )
        if not w or max(w) < 1e-4:
            if vanilla_text is not None:
                return vanilla_text, False, {**pvm_meta, "skipped": "single_working_slot"}
            kv_c = clone_kv_to_device(base_kv, dev)
            txt, _, kv_c = greedy_decode_from_kv(model, tokenizer, last_id, kv_c, max_new_tokens=max_new_tokens)
            free_kv(kv_c)
            return txt, False, {**pvm_meta, "skipped": "single_working_slot"}
        txt, meta = nyquist_windowed_decode(
            model, tokenizer, last_id, base_kv, roles,
            rope_theta=rope_theta, window_mode="fixed", span_weights=w,
            use_nyquist=True, reversible=True, max_new_tokens=max_new_tokens,
        )
        meta.update(pvm_meta)
        return txt, True, meta

    if method == "pvm_kv_maxsim":
        w, pvm_meta = compute_pvm_span_scores(
            base_kv, roles, roles.hist_tool_spans, rope_theta=rope_theta, mode="kv_maxsim"
        )
        if not (w and max(w) > 1e-4) and vanilla_text is not None:
            return vanilla_text, False, pvm_meta
        txt, meta = nyquist_windowed_decode(
            model, tokenizer, last_id, base_kv, roles,
            rope_theta=rope_theta, window_mode="fixed", span_weights=w, max_new_tokens=max_new_tokens,
        )
        meta.update(pvm_meta)
        return txt, bool(w and max(w) > 1e-4), meta

    if method == "pvm_semantic_graph":
        w, pvm_meta = compute_pvm_span_scores(
            base_kv, roles, roles.hist_tool_spans, rope_theta=rope_theta, mode="semantic_graph"
        )
        if not (w and max(w) > 1e-4) and vanilla_text is not None:
            return vanilla_text, False, pvm_meta
        txt, meta = nyquist_windowed_decode(
            model, tokenizer, last_id, base_kv, roles,
            rope_theta=rope_theta, window_mode="fixed", span_weights=w, max_new_tokens=max_new_tokens,
        )
        meta.update(pvm_meta)
        return txt, bool(w and max(w) > 1e-4), meta

    if method == "pvm_kv_maxsim_ds":
        w, pvm_meta = compute_pvm_span_scores(
            base_kv, roles, roles.hist_tool_spans, rope_theta=rope_theta, mode="kv_maxsim"
        )
        if not (w and max(w) > 1e-4) and vanilla_text is not None:
            return vanilla_text, False, pvm_meta
        txt, meta = nyquist_windowed_decode(
            model, tokenizer, last_id, base_kv, roles,
            rope_theta=rope_theta, window_mode="fixed",
            use_depth_envelope=True, use_head_spectral=True,
            span_weights=w, max_new_tokens=max_new_tokens,
        )
        meta.update(pvm_meta)
        return txt, bool(w and max(w) > 1e-4), meta

    if method == "pvm_causal_verify":
        return pvm_causal_verify_decode(
            model, tokenizer, last_id, base_kv, roles,
            rope_theta=rope_theta, max_new_tokens=max_new_tokens, vanilla_text=vanilla_text,
        )

    if method == "pvm_recency_decay":
        w, pvm_meta = compute_pvm_span_scores(
            base_kv, roles, roles.hist_tool_spans, rope_theta=rope_theta, mode="recency_decay"
        )
        txt, meta = nyquist_windowed_decode(
            model, tokenizer, last_id, base_kv, roles,
            rope_theta=rope_theta, window_mode="fixed", span_weights=w, max_new_tokens=max_new_tokens,
        )
        meta.update(pvm_meta)
        return txt, bool(w and max(w) > 1e-4), meta

    # v22.3 first-principles optimizations of e1_nyquist_windowed
    if method == "e1_nyquist_windowed":
        txt, meta = nyquist_windowed_decode(
            model, tokenizer, last_id, base_kv, roles,
            rope_theta=rope_theta, window_mode="fixed", max_new_tokens=max_new_tokens,
        )
        return txt, True, meta

    if method == "e1_action_only":
        act = list(action_spans) if action_spans else []
        if not act:
            if vanilla_text is not None:
                return vanilla_text, False, {"skipped": "no_action_spans"}
            kv_c = clone_kv_to_device(base_kv, dev)
            txt, _, kv_c = greedy_decode_from_kv(model, tokenizer, last_id, kv_c, max_new_tokens=max_new_tokens)
            free_kv(kv_c)
            return txt, False, {"skipped": "no_action_spans"}
        txt, meta = nyquist_windowed_decode(
            model, tokenizer, last_id, base_kv, roles,
            target_spans=act, rope_theta=rope_theta, window_mode="fixed", max_new_tokens=max_new_tokens,
        )
        return txt, True, meta

    if method == "e1_adaptive_win":
        txt, meta = nyquist_windowed_decode(
            model, tokenizer, last_id, base_kv, roles,
            rope_theta=rope_theta, window_mode="adaptive_entropy", max_new_tokens=max_new_tokens,
        )
        return txt, True, meta

    if method == "e1_cosine_anneal":
        txt, meta = nyquist_windowed_decode(
            model, tokenizer, last_id, base_kv, roles,
            rope_theta=rope_theta, window_mode="cosine_anneal", max_new_tokens=max_new_tokens,
        )
        return txt, True, meta

    if method == "e1_depth_spectral":
        txt, meta = nyquist_windowed_decode(
            model, tokenizer, last_id, base_kv, roles,
            rope_theta=rope_theta, window_mode="fixed",
            use_depth_envelope=True, use_head_spectral=True,
            max_new_tokens=max_new_tokens,
        )
        return txt, True, meta

    if method == "e1_full_elegant":
        act = list(action_spans) if action_spans else list(roles.hist_tool_spans)
        txt, meta = nyquist_windowed_decode(
            model, tokenizer, last_id, base_kv, roles,
            target_spans=act, rope_theta=rope_theta, window_mode="adaptive_entropy",
            use_depth_envelope=True, use_head_spectral=True,
            max_new_tokens=max_new_tokens,
        )
        return txt, True, meta

    # Retained v22.2 methods
    if method == "m11_multiscale_poe":
        txt = multiscale_poe_decode(
            model, tokenizer, last_id, base_kv, roles.hist_tool_spans,
            scales=(0.0, -1024.0, -4096.0), rope_theta=rope_theta, max_new_tokens=max_new_tokens,
        )
        return txt, True, {"baseline": "m11"}

    if method == "e1_harmonic_bandpass_rope":
        q_pos = _query_anchor_pos(roles, base_kv)
        kv_c = clone_kv_to_device(base_kv, dev)
        meta = apply_harmonic_bandpass_rope_inplace(kv_c, roles.hist_tool_spans, q_pos, rope_theta=rope_theta)
        txt, _, kv_c = greedy_decode_from_kv(model, tokenizer, last_id, kv_c, max_new_tokens=max_new_tokens)
        free_kv(kv_c)
        return txt, True, meta

    if method == "e2_tri_perspective_poe":
        kvs = _build_nyquist_multiscale_views(base_kv, roles, dev, rope_theta=rope_theta)
        txt, meta = _multi_view_consensus_decode(model, tokenizer, last_id, kvs, aggregator="poe", max_new_tokens=max_new_tokens)
        return txt, True, meta

    if method == "e3_min_envelope_invariance":
        kvs = _build_nyquist_multiscale_views(base_kv, roles, dev, rope_theta=rope_theta)
        txt, meta = _multi_view_consensus_decode(model, tokenizer, last_id, kvs, aggregator="min_envelope", max_new_tokens=max_new_tokens)
        return txt, True, meta

    if method == "e4_jsd_divergence_gate":
        return jsd_divergence_gate_decode(
            model, tokenizer, last_id, base_kv, roles,
            rope_theta=rope_theta, max_new_tokens=max_new_tokens, vanilla_text=vanilla_text,
        )

    raise ValueError(f"Unknown elegant5 method: {method}")
