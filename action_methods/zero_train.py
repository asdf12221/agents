"""Zero-training mechanism-driven interventions: M3, M6, and M7.

M3 (Parallel-Branch Virtual RoPE):
    Assigns identical virtual RoPE start positions to parallel competing records
    and optionally isolates late->early cross-block attention during prefill.

M6 (Antagonism-Gated Late-MLP Damping):
    Monitors cos(Delta_Attn, Delta_MLP) in late layers (F10/F11/F13). When Attn
    and MLP oppose each other (cos < -tau), softly damps the opposing MLP update
    while leaving the current attention write intact. Measure clean harm separately.

M7 (Jq-Adaptive Counterfactual Neutral-Query Debiasing):
    Reuses history KV H to run one short neutral-selector pass q_null estimating
    a proxy for layout prior R (F5/F6), then removes prior projection weighted by
    Jq-adaptive gate lambda(Jq) (F14) in either residual or logit space.
"""

from contextlib import ExitStack
import math
import torch

from action_control.intervene import finish, position
from .common import (
    antagonism_stats,
    build_block_diagonal_mask,
    build_parallel_position_ids,
    inject_final_residual,
    js_divergence,
    late_layers,
    probe_neutral_prior,
)
from pollution_intervene import hook


# ---------------------------------------------------------------------------
# M3: Parallel-Branch Virtual RoPE (Zero Training, Pure RoPE + Optional Mask)
# ---------------------------------------------------------------------------

def run_m3_parallel_rope(
    ctx,
    full_ids: list,
    cut: int,
    tail: list,
    events: list,
    task: dict,
    block_diagonal: bool = True,
):
    """Prefill history with parallel RoPE coordinates for events[0] and events[1]."""
    early_span, late_span = list(events[0]), list(events[1])
    prefix_ids = list(full_ids[:cut])
    pos_list = build_parallel_position_ids(cut, early_span, late_span)
    input_ids = torch.tensor([prefix_ids], device=ctx.device, dtype=torch.long)
    position_ids = torch.tensor([pos_list], device=ctx.device, dtype=torch.long)

    dtype = next(ctx.model.parameters()).dtype
    attn_mask = None
    if block_diagonal:
        attn_mask = build_block_diagonal_mask(
            cut, early_span, late_span, device=ctx.device, dtype=dtype
        )

    # Fresh prefill with virtual parallel coordinates (does not mutate caller's history).
    out_prefill = ctx.model(
        input_ids=input_ids,
        position_ids=position_ids,
        attention_mask=attn_mask,
        use_cache=True,
        logits_to_keep=1,
    )
    saved_cache = ctx.cache
    try:
        ctx.cache = out_prefill.past_key_values
        tail_ids = torch.tensor([tail], device=ctx.device, dtype=torch.long)
        tail_pos = torch.arange(cut, cut + len(tail), device=ctx.device, dtype=torch.long).unsqueeze(0)
        y = ctx.model(
            input_ids=tail_ids,
            position_ids=tail_pos,
            past_key_values=ctx.cache,
            use_cache=True,
            logits_to_keep=1,
        ).logits[0, -1]
        result = finish(ctx, [], y, task)
    finally:
        ctx.cache = saved_cache
    return result, dict(
        method="M3_parallel_rope",
        block_diagonal=block_diagonal,
        early_start=min(early_span) if early_span else None,
        late_orig_start=min(late_span) if late_span else None,
        late_virtual_start=pos_list[late_span[0]] if late_span else None,
    )


# ---------------------------------------------------------------------------
# M6: Antagonism-Gated Late-MLP Damping (Zero Training, Pure Residual Hook)
# ---------------------------------------------------------------------------

def damp_mlp_vector(
    attn_vec: torch.Tensor,
    mlp_vec: torch.Tensor,
    tau: float = 0.15,
    alpha: float = 0.75,
    axis_only: bool = True,
):
    """Pure tensor op for M6: damp MLP only when cos(attn, mlp) < -tau."""
    a = attn_vec.float()
    m = mlp_vec.float()
    na = a.norm().clamp_min(1e-8)
    nm = m.norm().clamp_min(1e-8)
    cos = float((a @ m) / (na * nm))
    if cos >= -tau:
        return mlp_vec, dict(cos=cos, damp_factor=0.0, triggered=False)

    strength = alpha * min(1.0, max(0.0, (-cos - tau) / max(1e-6, 1.0 - tau)))
    if axis_only:
        # Remove only the component of MLP opposing Attn, preserving orthogonal semantics.
        u = a / na
        opp_proj = (m @ u).clamp_max(0.0) * u  # negative multiple of u
        damped = m - strength * opp_proj
    else:
        damped = (1.0 - strength) * m
    return damped.to(mlp_vec.dtype), dict(cos=cos, damp_factor=strength, triggered=True)


def run_m6_mlp_damping(
    ctx,
    tail: list,
    pre: list,
    task: dict,
    tau: float = 0.15,
    alpha: float = 0.75,
    axis_only: bool = True,
    layers=None,
):
    """Apply antagonism-gated late-MLP damping at the code decision boundary."""
    if layers is None:
        layers = late_layers(ctx)
    pos = position(ctx, tail, pre)
    attn_cache = {}
    layer_diag = {}

    with ExitStack() as stack:
        for j in layers:
            block = ctx.blocks[j]

            def _capture_attn(mod, args, out, j=j):
                attn_cache[j] = out[0][0, -1].detach()

            def _damp_mlp(mod, args, out, j=j):
                a = attn_cache.pop(j, None)
                if a is None:
                    return out
                edited = out.clone()
                new_vec, info = damp_mlp_vector(
                    a, out[0, -1], tau=tau, alpha=alpha, axis_only=axis_only
                )
                edited[0, -1] = new_vec
                layer_diag[j] = info
                return edited

            stack.enter_context(hook(block.self_attn, _capture_attn))
            stack.enter_context(hook(block.mlp, _damp_mlp))

        y = ctx.forward([pre[-1]], pos).logits[0, -1]

    result = finish(ctx, pre, y, task)
    triggered = sum(1 for v in layer_diag.values() if v["triggered"])
    mean_cos = (
        sum(v["cos"] for v in layer_diag.values()) / len(layer_diag)
        if layer_diag
        else 0.0
    )
    return result, dict(
        method="M6_mlp_damping",
        tau=tau,
        alpha=alpha,
        axis_only=axis_only,
        triggered_layers=triggered,
        total_layers=len(layers),
        mean_cos=mean_cos,
    )


# ---------------------------------------------------------------------------
# M7: Jq-Adaptive Counterfactual Neutral-Query Debiasing (Zero Training)
# ---------------------------------------------------------------------------

def adaptive_lambda(jq: float, lam_max: float = 0.85, j0: float = 0.08, kappa: float = 15.0) -> float:
    """Smooth monotone gate lambda(Jq) in (0, lam_max] aligned with F14 repairability."""
    x = max(-30.0, min(30.0, kappa * (jq - j0)))
    return float(lam_max / (1.0 + math.exp(-x)))


def debias_residual_vector(h_real: torch.Tensor, h_null: torch.Tensor, lam: float) -> torch.Tensor:
    """Orthogonal positive-projection removal of neutral prior h_null from h_real."""
    hr = h_real.float()
    hn = h_null.float()
    denom = float((hn @ hn).clamp_min(1e-8))
    proj_coeff = max(0.0, float(hr @ hn)) / denom
    return (-lam * proj_coeff) * hn


def debias_logits_vector(logits_real: torch.Tensor, logits_null: torch.Tensor, lam: float) -> torch.Tensor:
    """Logit-space subtraction: l_tilde = l(q) - lam * l(q_null)."""
    return logits_real.float() - lam * logits_null.float()


def run_m7_neutral_debias(
    ctx,
    tail: list,
    pre: list,
    task: dict,
    rival_tail=None,
    mode: str = "residual",
    lam_max: float = 0.85,
    j0: float = 0.08,
    kappa: float = 15.0,
    jq_override=None,
):
    """Run M7 debiasing at the code boundary using a single cached neutral pass."""
    null_trace = probe_neutral_prior(ctx, tail, rival_tail=rival_tail, pre=pre)
    pos = position(ctx, tail, pre)

    # Measure factual final state and logits to compute Jq if not supplied externally.
    real_states = {}

    def _cap(mod, args):
        real_states["final"] = args[0][0, -1].detach().float().clone()

    h_handle = ctx.model.model.norm.register_forward_pre_hook(_cap)
    try:
        real_logits = ctx.forward([pre[-1]], pos).logits[0, -1].detach().float().clone()
    finally:
        h_handle.remove()

    jq = (
        float(jq_override)
        if jq_override is not None
        else float(js_divergence(real_logits.log_softmax(-1), null_trace["logp"]))
    )
    lam = adaptive_lambda(jq, lam_max=lam_max, j0=j0, kappa=kappa)

    if mode == "logits":
        y = debias_logits_vector(real_logits, null_trace["logits"], lam).to(real_logits.dtype)
        # Re-sync KV cache at pos + 1 by running the factual step cleanly before finish.
        ctx.forward([pre[-1]], pos)
        result = finish(ctx, pre, y, task)
    elif mode == "residual":
        delta = debias_residual_vector(real_states["final"], null_trace["final"], lam)
        with inject_final_residual(ctx, delta):
            y = ctx.forward([pre[-1]], pos).logits[0, -1]
        result = finish(ctx, pre, y, task)
    else:
        raise ValueError(f"Unknown M7 mode: {mode}")

    return result, dict(
        method="M7_neutral_debias",
        mode=mode,
        jq=jq,
        lam=lam,
        prior_cos=float(
            (real_states["final"] @ null_trace["final"])
            / (real_states["final"].norm().clamp_min(1e-8) * null_trace["final"].norm().clamp_min(1e-8))
        ),
    )
