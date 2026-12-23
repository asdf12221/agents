"""Zero-training Round-2 mechanism-native methods.

1. V2_eq_rope     : Equilibrium RoPE Solver (secant root-finding for attn-mass balance).
2. V2_mirror_rope : Mirror RoPE Marginalized Decoding (averages original + mirrored RoPE).
3. V2_mid_cfg     : Mid-Layer Suffix CFG (norm-preserving differential amplification in L/3..L/2).
4. V2_mlp_gain    : Late-MLP Loop-Gain Damping + Pivot Skip-Anchor (F9/F10/F11).
5. V2_m7_fixed    : Fixed-lambda Neutral-Query Debiasing + Temperature-Smoothed J_null(T).
"""

from contextlib import ExitStack, contextmanager
import torch

from action_control.intervene import finish, position, prompt
from action_methods.common import (
    inject_final_residual,
    js_divergence,
    late_layers,
    make_neutral_tail,
    probe_neutral_prior,
    suffix_layers,
)
from controlprobe.layout import rephase
from discovery_carry import kv
from pollution_intervene import hook


# ---------------------------------------------------------------------------
# Continuous real-valued RoPE shift helper (for Eq-RoPE, RoPE-STN, Mirror)
# ---------------------------------------------------------------------------

@contextmanager
def continuous_rephase_late(ctx, events: list, layers, alpha: float, symmetric: bool = False):
    """Apply continuous real-valued RoPE shift proportional to block gap.

    When symmetric=False: shifts late block keys backward by -alpha * gap (M3 continuous).
    When symmetric=True : shifts early block +alpha*gap/2 and late block -alpha*gap/2.
    Restores original K tensors on exit (strictly reversible).
    """
    saved = []
    early_span, late_span = list(events[0]), list(events[1])
    gap = float(min(late_span) - min(early_span)) if (early_span and late_span) else 0.0
    try:
        if abs(alpha) > 1e-6 and gap > 0:
            if symmetric:
                ix = torch.tensor(early_span + late_span, device=ctx.device, dtype=torch.long)
                half = 0.5 * alpha * gap
                steps = torch.tensor(
                    [half] * len(early_span) + [-half] * len(late_span),
                    device=ctx.device,
                    dtype=torch.float32,
                )
            else:
                ix = torch.tensor(late_span, device=ctx.device, dtype=torch.long)
                steps = torch.full((len(late_span),), -alpha * gap, device=ctx.device, dtype=torch.float32)
            for j in layers:
                k = kv(ctx.cache, j)[0]
                old = k.index_select(-2, ix)
                saved.append((j, ix, old))
                k.index_copy_(-2, ix, rephase(ctx, old, steps))
        yield
    finally:
        for j, ix, old in saved:
            kv(ctx.cache, j)[0].index_copy_(-2, ix, old)


def suffix_attn_balance(ctx, neutral_tail: list, events: list, layers, alpha: float) -> float:
    """Measure log(attn_mass_early / attn_mass_late) under neutral query q_null at shift alpha.

    Zero label leakage: depends only on neutral suffix pass and historical block spans.
    """
    e_idx = torch.tensor(events[0], device=ctx.device, dtype=torch.long)
    l_idx = torch.tensor(events[1], device=ctx.device, dtype=torch.long)
    with continuous_rephase_late(ctx, events, layers, alpha, symmetric=True):
        out = ctx.forward(neutral_tail, output_attentions=True)
    log_ratios = []
    for j in layers:
        w = out.attentions[j][0, :, -1, :].float()  # [heads, kv_len]
        ae = w.index_select(-1, e_idx).sum(-1).mean().clamp_min(1e-8)
        al = w.index_select(-1, l_idx).sum(-1).mean().clamp_min(1e-8)
        log_ratios.append(float((ae / al).log()))
    return sum(log_ratios) / max(1, len(log_ratios))


def secant_root(f, a0: float = 0.0, a1: float = 0.5, steps: int = 2, lo: float = -0.25, hi: float = 1.25):
    """Lightweight 2-step damped secant solver for equilibrium alpha* where f(alpha*) = 0."""
    y0 = float(f(a0))
    if abs(y0) < 1e-3:
        return a0, [(a0, y0)]
    y1 = float(f(a1))
    hist = [(a0, y0), (a1, y1)]
    for _ in range(steps):
        denom = y1 - y0
        if abs(denom) < 1e-5:
            break
        a2 = a1 - y1 * (a1 - a0) / denom
        a2 = max(lo, min(hi, float(a2)))
        if abs(a2 - a1) < 1e-3:
            break
        y2 = float(f(a2))
        hist.append((a2, y2))
        a0, y0, a1, y1 = a1, y1, a2, y2
    best_a, _ = min(hist, key=lambda kv_pair: abs(kv_pair[1]))
    return best_a, hist


# ---------------------------------------------------------------------------
# 1. V2_eq_rope: Zero-Bias Equilibrium RoPE Solver (DEQ Fixed-Point)
# ---------------------------------------------------------------------------

def run_v2_eq_rope(ctx, tail: list, rival_tail: list, events: list, task: dict, steps: int = 2):
    """Find equilibrium alpha* under neutral query q_null, then run reversible Suffix RoPE."""
    layers = list(suffix_layers(len(ctx.blocks)))
    n_tail = make_neutral_tail(ctx.tok, tail, rival_tail)
    alpha_star, hist = secant_root(
        lambda a: suffix_attn_balance(ctx, n_tail, events, layers, a),
        a0=0.0,
        a1=0.5,
        steps=steps,
    )
    with continuous_rephase_late(ctx, events, layers, alpha_star, symmetric=True):
        y = ctx.forward(tail).logits[0, -1]
    result = finish(ctx, [], y, task)
    return result, dict(
        method="V2_eq_rope",
        alpha_star=alpha_star,
        residual_hist=hist,
    )


# ---------------------------------------------------------------------------
# 2. V2_mirror_rope: Mirror RoPE Marginalized Decoding (+R / -R Cancellation)
# ---------------------------------------------------------------------------

def run_v2_mirror_rope(ctx, tail: list, pre: list, events: list, task: dict):
    """Average decision logits across original RoPE (alpha=0) and mirrored RoPE (alpha=2.0)."""
    layers = list(suffix_layers(len(ctx.blocks)))

    # View 1: Original coordinates (alpha = 0.0 -> +R + S_+)
    pos0 = position(ctx, tail, pre)
    z_orig = ctx.forward([pre[-1]], pos0).logits[0, -1].detach().float().clone()

    # View 2: Symmetric mirror coordinates (alpha = 2.0 swaps early/late RoPE positions -> -R + S_-)
    with continuous_rephase_late(ctx, events, layers, alpha=2.0, symmetric=True):
        ctx.forward(tail)
        for tok_id in pre[:-1]:
            ctx.forward([tok_id], ctx.cache.get_seq_length())
        z_mirror = ctx.forward([pre[-1]], ctx.cache.get_seq_length()).logits[0, -1].detach().float().clone()

    # Re-sync KV cache on original trajectory and decode with marginalized logits.
    pos_sync = position(ctx, tail, pre)
    ctx.forward([pre[-1]], pos_sync)
    z_marg = 0.5 * (z_orig + z_mirror)
    result = finish(ctx, pre, z_marg.to(z_orig.dtype), task)
    return result, dict(
        method="V2_mirror_rope",
        logit_js=float(js_divergence(z_orig.log_softmax(-1), z_mirror.log_softmax(-1))),
    )


# ---------------------------------------------------------------------------
# 3. V2_mid_cfg: Mid-Layer Suffix CFG (Norm-Preserving Differential Amplification)
# ---------------------------------------------------------------------------

def cfg_amplify_norm_preserving(h_real: torch.Tensor, h_null: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    """Amplify (h_real - h_null) by gamma while preserving original L2 norm of h_real."""
    hr = h_real.float()
    hn = h_null.float()
    orig_norm = hr.norm().clamp_min(1e-8)
    raw = hn + gamma * (hr - hn)
    raw_norm = raw.norm().clamp_min(1e-8)
    return (raw * (orig_norm / raw_norm)).to(h_real.dtype)


def run_v2_mid_cfg(ctx, tail: list, rival_tail: list, events: list, task: dict, gamma: float = 2.0):
    """Capture mid-layer suffix states under q_null, then amplify (h_q - h_null) in L/3..L/2."""
    layers = list(suffix_layers(len(ctx.blocks)))
    n_tail = make_neutral_tail(ctx.tok, tail, rival_tail)

    # Pass 1: Neutral suffix pass to record layerwise h_null on suffix tokens.
    null_states = {}
    with ExitStack() as stack:
        for j in layers:
            def _cap_null(mod, args, out, j=j):
                h = out[0] if isinstance(out, tuple) else out
                null_states[j] = h.detach().clone()

            stack.enter_context(hook(ctx.blocks[j], _cap_null))
        ctx.forward(n_tail)

    # Pass 2: Factual suffix pass with norm-preserving CFG on the same mid-layers.
    with ExitStack() as stack:
        for j in layers:
            def _apply_cfg(mod, args, out, j=j):
                h = out[0] if isinstance(out, tuple) else out
                hn = null_states.get(j)
                if hn is None or hn.shape != h.shape:
                    return out
                edited = h.clone()
                # Amplify only the last suffix token (or full suffix slice) cleanly.
                edited[:, -1, :] = cfg_amplify_norm_preserving(h[:, -1, :], hn[:, -1, :], gamma=gamma)
                return (edited,) + out[1:] if isinstance(out, tuple) else edited

            stack.enter_context(hook(ctx.blocks[j], _apply_cfg))
        y = ctx.forward(tail).logits[0, -1]

    result = finish(ctx, [], y, task)
    return result, dict(method="V2_mid_cfg", gamma=gamma, layers=[layers[0], layers[-1]])


# ---------------------------------------------------------------------------
# 4. V2_mlp_gain: Late-MLP Loop-Gain Damping + Pivot Skip-Anchor (F9/F10/F11)
# ---------------------------------------------------------------------------

def run_v2_mlp_gain(ctx, tail: list, pre: list, task: dict, eta: float = 0.5):
    """Scale late-layer MLP writes by eta < 1 at code boundary while keeping Attention intact."""
    layers = late_layers(ctx)
    pos = position(ctx, tail, pre)
    with ExitStack() as stack:
        for j in layers:
            def _scale_mlp(mod, args, out):
                edited = out.clone()
                edited[:, -1, :] = edited[:, -1, :] * eta
                return edited

            stack.enter_context(hook(ctx.blocks[j].mlp, _scale_mlp))
        y = ctx.forward([pre[-1]], pos).logits[0, -1]
    result = finish(ctx, pre, y, task)
    return result, dict(method="V2_mlp_gain", eta=eta, num_layers=len(layers))


def run_v2_skip_anchor(ctx, tail: list, pre: list, task: dict, alpha: float = 0.35):
    """Anchor final pre-norm residual to pivot layer residual (bypassing F9 late drift)."""
    pos = position(ctx, tail, pre)
    pivot_holder = {}
    with ExitStack() as stack:
        def _cap_pivot(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            pivot_holder["h"] = h[:, -1, :].detach().float().clone()

        def _mix_final(mod, args):
            hp = pivot_holder.get("h")
            if hp is None:
                return args
            x = args[0]
            xf = x.float().clone()
            # Match norm of pivot residual to final residual before blending.
            hn = xf[:, -1, :].norm(dim=-1, keepdim=True).clamp_min(1e-8)
            pn = hp.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            hp_scaled = hp * (hn / pn)
            xf[:, -1, :] = (1.0 - alpha) * xf[:, -1, :] + alpha * hp_scaled
            return (xf.to(x.dtype),) + args[1:]

        stack.enter_context(hook(ctx.blocks[ctx.p], _cap_pivot))
        stack.callback(ctx.model.model.norm.register_forward_pre_hook(_mix_final).remove)
        y = ctx.forward([pre[-1]], pos).logits[0, -1]
    result = finish(ctx, pre, y, task)
    return result, dict(method="V2_skip_anchor", alpha=alpha, pivot=ctx.p)


# ---------------------------------------------------------------------------
# 5. V2_m7_fixed: Fixed-lambda Neutral Debiasing + Temperature-Smoothed J_null
# ---------------------------------------------------------------------------

def run_v2_m7_fixed(
    ctx,
    tail: list,
    rival_tail: list,
    pre: list,
    task: dict,
    lam: float = 1.0,
    temp_diag: float = 3.0,
):
    """Fixed-lambda neutral logit subtraction (removes softmax-saturation gate blindspot)."""
    null_tr = probe_neutral_prior(ctx, tail, rival_tail=rival_tail, pre=pre)
    pos = position(ctx, tail, pre)
    z_real = ctx.forward([pre[-1]], pos).logits[0, -1].detach().float().clone()
    z_null = null_tr["logits"].float()

    # Diagnostic: compare raw T=1 J_null vs temperature-smoothed T=temp_diag J_null.
    j_t1 = float(js_divergence(z_real.log_softmax(-1), z_null.log_softmax(-1)))
    j_temp = float(
        js_divergence((z_real / temp_diag).log_softmax(-1), (z_null / temp_diag).log_softmax(-1))
    )

    z_debias = z_real - lam * z_null
    result = finish(ctx, pre, z_debias.to(z_real.dtype), task)
    return result, dict(
        method="V2_m7_fixed",
        lam=lam,
        j_null_t1=j_t1,
        j_null_temp=j_temp,
        temp=temp_diag,
    )
