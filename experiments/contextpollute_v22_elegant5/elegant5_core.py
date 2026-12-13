#!/usr/bin/env python3
"""ContextPollute v22 — Five Elegant, Zero-Training, First-Principles Schemes.

Zero offline training, zero dataset-specific regexes, zero hardcoded frequency cutoffs.
All five schemes share a clean, frozen-LLM inference-time interface compatible with
`experiments/contextpollute_v20_nod3_19routes/kv_geometry_core.py`:

  1. e1_harmonic_bandpass_rope   : Scale-free wavelength-matched Gaussian RoPE bandpass.
  2. e2_tri_perspective_poe      : Orthogonal tri-perspective PoE with consensus early-exit.
  3. e3_min_envelope_invariance  : Parameter-free worst-case time-scale lower-bound decoding.
  4. e4_jsd_divergence_gate      : Zero-regex counterfactual JSD divergence gate -> tri-PoE.
  5. e5_entropy_intent_anchoring : Architecture-agnostic precision-weighted Pure-Query x Full PoE.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

# Allow importing shared KV utilities from sibling v20 directory without duplication
_REPO_EXP_V20 = Path(__file__).resolve().parent.parent / "contextpollute_v20_nod3_19routes"
if _REPO_EXP_V20.exists() and str(_REPO_EXP_V20) not in sys.path:
    sys.path.insert(0, str(_REPO_EXP_V20))

from kv_geometry_core import (  # noqa: E402
    ContextRoleSpans,
    apply_rope_delta_inplace,
    clone_kv_to_device,
    free_kv,
    get_k_tensor,
    get_rope_theta,
    greedy_decode_from_kv,
    iter_kv_layers,
    offload_kv_to_cpu,
    rotate_half,
    segment_context_roles,
    stop_ids,
)

ALL_ELEGANT5_METHODS: List[str] = [
    "e1_harmonic_bandpass_rope",
    "e2_tri_perspective_poe",
    "e3_min_envelope_invariance",
    "e4_jsd_divergence_gate",
    "e5_entropy_intent_anchoring",
]

ELEGANT5_PRESETS: Dict[str, List[str]] = {
    "all": ["vanilla"] + ALL_ELEGANT5_METHODS,
    "rope_geo": [
        "vanilla",
        "e1_harmonic_bandpass_rope",
        "e2_tri_perspective_poe",
        "e3_min_envelope_invariance",
    ],
    "gated_fast": [
        "vanilla",
        "e1_harmonic_bandpass_rope",
        "e4_jsd_divergence_gate",
        "e5_entropy_intent_anchoring",
    ],
}


# ---------------------------------------------------------------------------
# Scheme 1: Scale-Free Wavelength-Adaptive Harmonic Bandpass RoPE
# ---------------------------------------------------------------------------
def compute_harmonic_bandpass_weights(
    inv_freq: torch.Tensor,
    characteristic_distance: float,
    *,
    sigma_log: float = 0.85,
) -> torch.Tensor:
    """Compute smooth log-wavelength Gaussian bandpass weights g_k in [0, 1].

    Each RoPE pair k has natural wavelength lambda_k = 2*pi / omega_k.
    Frequencies whose wavelength matches the prompt's own history-to-query
    scale (2 * D) receive weight ~1; high-frequency semantic pairs (lambda_k << D)
    and ultra-low global pairs (lambda_k >> D) smoothly decay to 0.
    """
    d_eff = max(64.0, float(characteristic_distance))
    wavelengths = (2.0 * math.pi) / inv_freq.float().clamp(min=1e-12)
    target_wl = 2.0 * d_eff
    log_ratio = torch.log(wavelengths) - math.log(target_wl)
    return torch.exp(-0.5 * (log_ratio / float(sigma_log)) ** 2)


def apply_harmonic_bandpass_rope_inplace(
    kv: Any,
    spans: Sequence[Tuple[int, int]],
    query_pos: int,
    *,
    rope_theta: float = 1000000.0,
    start_layer_frac: float = 0.15,
    scale_mult: float = 2.0,
    min_delta: float = 512.0,
    max_delta: float = 8192.0,
    sigma_log: float = 0.85,
) -> Dict[str, float]:
    """In-place scale-free harmonic bandpass RoPE aging on historical spans.

    For each historical span (s, e), its intrinsic distance to the current query
    is D = max(64, query_pos - (s + e) / 2). Both the aging shift (-clip(c*D))
    and the smooth frequency window g_k(D) are determined purely by (D, rope_theta).
    """
    valid_spans = [(int(s), int(e)) for s, e in spans if int(e) > int(s)]
    if not valid_spans:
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

    # Precompute per-span intrinsic distance, shift, and smooth frequency weights
    span_plans: List[Tuple[int, int, float, torch.Tensor]] = []
    dists: List[float] = []
    deltas: List[float] = []
    for s, e in valid_spans:
        mid = 0.5 * (s + e)
        d = max(64.0, float(query_pos) - mid)
        delta_mag = min(float(max_delta), max(float(min_delta), float(scale_mult) * d))
        g_k = compute_harmonic_bandpass_weights(inv_freq, d, sigma_log=sigma_log)
        span_plans.append((s, e, -delta_mag, g_k))
        dists.append(d)
        deltas.append(-delta_mag)

    for li in range(l0, n_layers):
        k = get_k_tensor(kv, li, mode)
        seq_len = k.shape[2]
        dev = k.device
        inv_f = inv_freq.to(dev)
        for s, e, dp, g_k in span_plans:
            s_c = max(0, min(s, seq_len))
            e_c = max(s_c, min(e, seq_len))
            if e_c <= s_c:
                continue
            angles = (dp * inv_f) * g_k.to(dev)
            emb = torch.cat([angles, angles], dim=-1)
            cos_e = torch.cos(emb).view(1, 1, 1, head_dim)
            sin_e = torch.sin(emb).view(1, 1, 1, head_dim)
            seg = k[:, :, s_c:e_c, :].float()
            k[:, :, s_c:e_c, :] = (seg * cos_e + rotate_half(seg) * sin_e).to(k.dtype)

    return {
        "applied": float(len(span_plans)),
        "mean_distance": sum(dists) / len(dists),
        "mean_delta": sum(deltas) / len(deltas),
    }


def _apply_nearfield_schema_inplace(
    kv: Any,
    roles: ContextRoleSpans,
    *,
    rope_theta: float = 1000000.0,
    max_shift: float = 4096.0,
) -> bool:
    """Pull system schema span forward toward the current user turn (m5 geometry)."""
    if roles.system_schema_span is None or roles.last_user_span is None:
        return False
    gap = roles.last_user_span[0] - roles.system_schema_span[1]
    if gap <= 64:
        return False
    shift = min(float(max_shift), 0.85 * float(gap))
    apply_rope_delta_inplace(
        kv,
        [(roles.system_schema_span, +shift)],
        rope_theta=rope_theta,
        low_freq_frac=1.0,
    )
    return True


def _query_anchor_pos(roles: ContextRoleSpans, base_kv: Any) -> int:
    if roles.last_user_span is not None:
        return int(roles.last_user_span[0])
    _, mode = iter_kv_layers(base_kv)
    return int(get_k_tensor(base_kv, 0, mode).shape[2])


def _build_orthogonal_views(
    base_kv: Any,
    roles: ContextRoleSpans,
    dev: torch.device,
    *,
    rope_theta: float = 1000000.0,
) -> List[Any]:
    """Build 3 orthogonal virtual-time KV views:
      View 0: Vanilla (untouched)
      View 1: Harmonic Bandpass Aged History (e1)
      View 2: Near-Field Schema (m5); falls back to stronger harmonic aging if no schema gap
    """
    q_pos = _query_anchor_pos(roles, base_kv)
    kv0 = clone_kv_to_device(base_kv, dev)

    kv1 = clone_kv_to_device(base_kv, dev)
    apply_harmonic_bandpass_rope_inplace(
        kv1, roles.hist_tool_spans, q_pos, rope_theta=rope_theta, scale_mult=2.0
    )

    kv2 = clone_kv_to_device(base_kv, dev)
    pulled = _apply_nearfield_schema_inplace(kv2, roles, rope_theta=rope_theta)
    if not pulled:
        apply_harmonic_bandpass_rope_inplace(
            kv2, roles.hist_tool_spans, q_pos, rope_theta=rope_theta, scale_mult=4.0
        )

    return [kv0, kv1, kv2]


# ---------------------------------------------------------------------------
# Schemes 2 & 3: Tri-Perspective Consensus PoE & Min-Envelope Invariance
# ---------------------------------------------------------------------------
@torch.no_grad()
def _multi_view_consensus_decode(
    model: Any,
    tokenizer: Any,
    last_id: int,
    kvs: List[Any],
    *,
    aggregator: str = "poe",  # "poe" (geometric mean) | "min_envelope" (worst-case lower bound)
    consensus_k: int = 3,
    max_multi_steps: int = 24,
    max_new_tokens: int = 256,
) -> Tuple[str, Dict[str, Any]]:
    """Decode across orthogonal virtual-time views with Consensus Early-Exit.

    As soon as all views agree on the top-1 token for `consensus_k` consecutive
    steps, auxiliary views are freed and decoding finishes on View 0 (untouched KV).
    """
    dev = next(model.parameters()).device
    eos_ids = stop_ids(tokenizer)
    cur_id = int(last_id)
    gen_ids: List[int] = []
    finished = False
    agree_streak = 0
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

            stacked = torch.stack(lps, dim=0)  # [V, vocab]
            if aggregator == "min_envelope":
                score = stacked.min(dim=0).values
            elif aggregator == "poe":
                score = stacked.mean(dim=0)
            else:
                raise ValueError(f"Unknown aggregator: {aggregator}")

            nxt = int(score.argmax().item())
            if nxt in eos_ids:
                finished = True
                break
            gen_ids.append(nxt)
            cur_id = nxt

            if len(set(top1s)) == 1:
                agree_streak += 1
                if agree_streak >= consensus_k:
                    break
            else:
                disagreements += 1
                agree_streak = 0

        # Free auxiliary views and continue cleanly on untouched View 0
        kv_cont = kvs[0]
        for i in range(1, len(kvs)):
            free_kv(kvs[i])
            kvs[i] = None

        if not finished and len(gen_ids) < max_new_tokens:
            _, rest_ids, kv_cont = greedy_decode_from_kv(
                model,
                tokenizer,
                cur_id,
                kv_cont,
                max_new_tokens=max_new_tokens - len(gen_ids),
            )
            gen_ids.extend(rest_ids)
        free_kv(kv_cont)
        kvs[0] = None
    finally:
        for kv in kvs:
            if kv is not None:
                free_kv(kv)

    meta = {
        "multi_steps_used": multi_steps_used,
        "disagreements": disagreements,
        "early_exited": agree_streak >= consensus_k,
    }
    return tokenizer.decode(gen_ids, skip_special_tokens=False), meta


# ---------------------------------------------------------------------------
# Scheme 4: Zero-Regex Counterfactual JSD Divergence Gate
# ---------------------------------------------------------------------------
def _jsd_bits(lp_a: torch.Tensor, lp_b: torch.Tensor) -> float:
    """Jensen-Shannon divergence in bits in [0, 1] between two log-prob vectors."""
    p_a = lp_a.exp()
    p_b = lp_b.exp()
    m = 0.5 * (p_a + p_b).clamp(min=1e-12)
    log_m = m.log()
    kl_a = (p_a * (lp_a - log_m)).sum()
    kl_b = (p_b * (lp_b - log_m)).sum()
    jsd_nats = 0.5 * (kl_a + kl_b)
    return float(max(0.0, jsd_nats.item() / math.log(2.0)))


@torch.no_grad()
def jsd_divergence_gate_decode(
    model: Any,
    tokenizer: Any,
    last_id: int,
    base_kv: Any,
    roles: ContextRoleSpans,
    *,
    rope_theta: float = 1000000.0,
    probe_steps: int = 3,
    jsd_threshold_bits: float = 0.15,
    consensus_k: int = 3,
    max_multi_steps: int = 24,
    max_new_tokens: int = 256,
    vanilla_text: Optional[str] = None,
) -> Tuple[str, bool, Dict[str, Any]]:
    """Zero-regex counterfactual divergence gate.

    Probes up to `probe_steps` initial tokens comparing Vanilla (View 0) vs
    Harmonic Bandpass Aged (View 1).
      - If top-1 disagrees AND JSD(p0 || p1) > jsd_threshold_bits -> triggers
        Tri-Perspective PoE from scratch (clean full consensus).
      - Otherwise -> releases aged KV and returns exact Vanilla output (0 harm).
    """
    dev = next(model.parameters()).device
    eos_ids = stop_ids(tokenizer)
    q_pos = _query_anchor_pos(roles, base_kv)

    kv0 = clone_kv_to_device(base_kv, dev)
    kv1 = clone_kv_to_device(base_kv, dev)
    apply_harmonic_bandpass_rope_inplace(
        kv1, roles.hist_tool_spans, q_pos, rope_theta=rope_theta, scale_mult=2.0
    )

    triggered = False
    max_jsd = 0.0
    probe_gen: List[int] = []
    cur_id = int(last_id)
    finished = False

    try:
        for _ in range(min(probe_steps, max_new_tokens)):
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

        free_kv(kv1)
        kv1 = None

        if not triggered:
            if vanilla_text is not None:
                free_kv(kv0)
                kv0 = None
                return vanilla_text, False, {"max_jsd_bits": round(max_jsd, 4)}
            if not finished and len(probe_gen) < max_new_tokens:
                _, rest_ids, kv0 = greedy_decode_from_kv(
                    model,
                    tokenizer,
                    cur_id,
                    kv0,
                    max_new_tokens=max_new_tokens - len(probe_gen),
                )
                probe_gen.extend(rest_ids)
            free_kv(kv0)
            kv0 = None
            return (
                tokenizer.decode(probe_gen, skip_special_tokens=False),
                False,
                {"max_jsd_bits": round(max_jsd, 4)},
            )

        # Triggered: free probe kv0 and execute Tri-Perspective Consensus PoE
        free_kv(kv0)
        kv0 = None
    finally:
        if kv0 is not None:
            free_kv(kv0)
        if kv1 is not None:
            free_kv(kv1)

    kvs = _build_orthogonal_views(base_kv, roles, dev, rope_theta=rope_theta)
    txt, poe_meta = _multi_view_consensus_decode(
        model,
        tokenizer,
        last_id,
        kvs,
        aggregator="poe",
        consensus_k=consensus_k,
        max_multi_steps=max_multi_steps,
        max_new_tokens=max_new_tokens,
    )
    return txt, True, {"max_jsd_bits": round(max_jsd, 4), **poe_meta}


# ---------------------------------------------------------------------------
# Scheme 5: Precision-Weighted Pure-Query x Full-Context Intent Anchoring
# ---------------------------------------------------------------------------
def build_pure_intent_prefix_ids(
    prefix_ids: Sequence[int],
    roles: ContextRoleSpans,
) -> Optional[List[int]]:
    """Construct history-free pure-intent prefix: [system_schema] + [last_user + assistant_gen_prompt]."""
    if roles.last_user_span is None:
        return None
    parts: List[int] = []
    if roles.system_schema_span is not None:
        ss, se = roles.system_schema_span
        if se > ss:
            parts.extend(prefix_ids[ss:se])
    us, ue = roles.last_user_span
    # Include the trailing assistant generation prompt tokens (prefix_ids[ue:]) so the pure-intent
    # expert decodes from an identical assistant turn header (e.g. <|im_start|>assistant\n<think>\n\n</think>\n).
    if len(prefix_ids) > us:
        parts.extend(prefix_ids[us:])
    return parts if parts else None


@torch.no_grad()
def entropy_intent_anchoring_decode(
    model: Any,
    tokenizer: Any,
    last_id: int,
    base_kv: Any,
    pure_intent_kv: Any,
    *,
    w_max: float = 0.50,
    h0_nats: float = 1.25,
    beta: float = 2.0,
    max_anchor_steps: int = 32,
    abstain_k: int = 4,
    max_new_tokens: int = 256,
) -> Tuple[str, Dict[str, Any]]:
    """Architecture-agnostic Precision-Weighted Pure-Query x Full-Context PoE.

    At step t, the pure-intent expert (seeing only System Schema + Current Query)
    receives weight:
        w_t = w_max / (1 + exp(beta * (H(p_pure, t) - h0_nats)))
    When the current query alone is confident (low entropy, e.g., tool selection),
    w_t anchors the decision against history pollution. When history is needed
    (high entropy on pure query, e.g., BFCL Turn-1 file paths/IDs), w_t -> 0.
    """
    dev = next(model.parameters()).device
    eos_ids = stop_ids(tokenizer)
    kv_full = clone_kv_to_device(base_kv, dev)
    kv_pure = clone_kv_to_device(pure_intent_kv, dev)

    cur_id = int(last_id)
    gen_ids: List[int] = []
    finished = False
    weights_used: List[float] = []
    entropies: List[float] = []
    abstain_streak = 0
    steps_anchored = 0

    try:
        for _ in range(min(max_anchor_steps, max_new_tokens)):
            steps_anchored += 1
            out_f = model(
                input_ids=torch.tensor([[cur_id]], dtype=torch.long, device=dev),
                past_key_values=kv_full,
                use_cache=True,
                logits_to_keep=1,
            )
            kv_full = out_f.past_key_values
            lp_f = F.log_softmax(out_f.logits[0, -1].float(), dim=-1)

            out_p = model(
                input_ids=torch.tensor([[cur_id]], dtype=torch.long, device=dev),
                past_key_values=kv_pure,
                use_cache=True,
                logits_to_keep=1,
            )
            kv_pure = out_p.past_key_values
            lp_p = F.log_softmax(out_p.logits[0, -1].float(), dim=-1)

            p_p = lp_p.exp()
            h_p = float(-(p_p * lp_p).sum().clamp(min=0.0).item())
            w_t = float(w_max) / (1.0 + math.exp(max(-20.0, min(20.0, float(beta) * (h_p - float(h0_nats))))))

            weights_used.append(w_t)
            entropies.append(h_p)

            score = (1.0 - w_t) * lp_f + w_t * lp_p
            nxt = int(score.argmax().item())
            if nxt in eos_ids:
                finished = True
                break
            gen_ids.append(nxt)
            cur_id = nxt

            if w_t < 0.05:
                abstain_streak += 1
                if abstain_streak >= abstain_k:
                    break
            else:
                abstain_streak = 0

        free_kv(kv_pure)
        kv_pure = None

        if not finished and len(gen_ids) < max_new_tokens:
            _, rest_ids, kv_full = greedy_decode_from_kv(
                model,
                tokenizer,
                cur_id,
                kv_full,
                max_new_tokens=max_new_tokens - len(gen_ids),
            )
            gen_ids.extend(rest_ids)
        free_kv(kv_full)
        kv_full = None
    finally:
        if kv_pure is not None:
            free_kv(kv_pure)
        if kv_full is not None:
            free_kv(kv_full)

    meta = {
        "steps_anchored": steps_anchored,
        "mean_w": round(sum(weights_used) / len(weights_used), 4) if weights_used else 0.0,
        "mean_pure_entropy": round(sum(entropies) / len(entropies), 4) if entropies else 0.0,
    }
    return tokenizer.decode(gen_ids, skip_special_tokens=False), meta


# ---------------------------------------------------------------------------
# Unified Dispatcher for Vanilla + All 5 Elegant Schemes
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
) -> Tuple[str, bool, Dict[str, Any]]:
    """Execute `vanilla` or any of the 5 elegant methods. Returns (text, triggered, meta)."""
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

    if method == "e1_harmonic_bandpass_rope":
        q_pos = _query_anchor_pos(roles, base_kv)
        kv_c = clone_kv_to_device(base_kv, dev)
        meta = apply_harmonic_bandpass_rope_inplace(
            kv_c, roles.hist_tool_spans, q_pos, rope_theta=rope_theta
        )
        txt, _, kv_c = greedy_decode_from_kv(
            model, tokenizer, last_id, kv_c, max_new_tokens=max_new_tokens
        )
        free_kv(kv_c)
        return txt, True, meta

    if method == "e2_tri_perspective_poe":
        kvs = _build_orthogonal_views(base_kv, roles, dev, rope_theta=rope_theta)
        txt, meta = _multi_view_consensus_decode(
            model,
            tokenizer,
            last_id,
            kvs,
            aggregator="poe",
            max_new_tokens=max_new_tokens,
        )
        return txt, True, meta

    if method == "e3_min_envelope_invariance":
        kvs = _build_orthogonal_views(base_kv, roles, dev, rope_theta=rope_theta)
        txt, meta = _multi_view_consensus_decode(
            model,
            tokenizer,
            last_id,
            kvs,
            aggregator="min_envelope",
            max_new_tokens=max_new_tokens,
        )
        return txt, True, meta

    if method == "e4_jsd_divergence_gate":
        return jsd_divergence_gate_decode(
            model,
            tokenizer,
            last_id,
            base_kv,
            roles,
            rope_theta=rope_theta,
            max_new_tokens=max_new_tokens,
            vanilla_text=vanilla_text,
        )

    if method == "e5_entropy_intent_anchoring":
        if pure_intent_kv is None:
            if vanilla_text is not None:
                return vanilla_text, False, {"skipped": "no_pure_intent_kv"}
            kv_c = clone_kv_to_device(base_kv, dev)
            txt, _, kv_c = greedy_decode_from_kv(
                model, tokenizer, last_id, kv_c, max_new_tokens=max_new_tokens
            )
            free_kv(kv_c)
            return txt, False, {"skipped": "no_pure_intent_kv"}
        txt, meta = entropy_intent_anchoring_decode(
            model,
            tokenizer,
            last_id,
            base_kv,
            pure_intent_kv,
            max_new_tokens=max_new_tokens,
        )
        return txt, True, meta

    raise ValueError(f"Unknown elegant5 method: {method}")
