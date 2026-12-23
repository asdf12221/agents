"""Stage-aligned direct attention writes and global pre-generation risk features."""

from contextlib import ExitStack
import math
import torch
import torch.nn.functional as F

from action_control.intervene import position
from action_methods.common import js_divergence, late_layers, make_neutral_tail
from discovery_carry import kv
from pollution_intervene import hook


def probe_layers(num_layers: int, count: int = 6) -> list:
    """Select evenly spaced mid-to-late layers covering L//3 .. N-1."""
    start = max(0, num_layers // 3)
    end = num_layers - 1
    if end <= start or count <= 1:
        return [end]
    return sorted({start + round(i * (end - start) / (count - 1)) for i in range(count)})


def direct_event_write(
    attn_mod,
    attn_weights: torch.Tensor,
    v_cache: torch.Tensor,
    span: list,
) -> tuple:
    """Exact GQA-safe direct attention write w_{i,l,k} = sum_h W^h_{O,l} sum_{j in e_i} a_{l,h,k,j} V_{l,h,j}.

    Returns (write_vec [hidden] CPU float32, mean_head_attn_mass float).
    """
    idx = torch.as_tensor(span, device=attn_weights.device, dtype=torch.long)
    a = attn_weights[:, :, -1:, :].index_select(-1, idx).float()  # [1, H, 1, |e_i|]
    mass = float(a.sum(-1).mean().item())
    v_sel = v_cache.index_select(-2, idx).repeat_interleave(
        attn_weights.shape[1] // v_cache.shape[1], dim=1
    )
    weighted = (a @ v_sel.float()).transpose(1, 2).flatten(2)  # [1, 1, hidden]
    write = F.linear(weighted.to(attn_mod.o_proj.weight.dtype), attn_mod.o_proj.weight)
    return write[0, 0].detach().float().cpu(), mass


def _extract_pass_writes(ctx, layers: list, events: list, run_fn):
    """Run one forward pass and capture per-layer direct writes & late MLP/Attn norms."""
    writes = {i: {} for i in range(len(events))}
    masses = {i: {} for i in range(len(events))}
    attn_norms = {}
    mlp_norms = {}
    l_late = set(late_layers(ctx))
    p_set = set(layers)

    with ExitStack() as stack:
        for j in sorted(p_set | l_late):
            block = ctx.blocks[j]

            def _attn_hook(mod, args, out, j=j):
                z = out[0]
                if j in l_late:
                    attn_norms[j] = float(z[0, -1].detach().float().norm().clamp_min(1e-8).item())
                if j in p_set and len(out) > 1 and out[1] is not None:
                    v_cache = kv(ctx.cache, j)[1]
                    for ei, span in enumerate(events):
                        w_vec, m_val = direct_event_write(mod, out[1], v_cache, span)
                        writes[ei][j] = w_vec
                        masses[ei][j] = m_val

            stack.enter_context(hook(block.self_attn, _attn_hook))

            if j in l_late:
                def _mlp_hook(mod, args, out, j=j):
                    mlp_norms[j] = float(out[0, -1].detach().float().norm().clamp_min(1e-8).item())

                stack.enter_context(hook(block.mlp, _mlp_hook))

        out_logits = run_fn()

    for i in writes:
        if set(writes[i]) != p_set:
            raise RuntimeError("Missing attention weights for event writes. Check eager attention.")
    if set(mlp_norms) != l_late or set(attn_norms) != l_late:
        raise RuntimeError("Missing late-layer signals")
    return dict(
        writes=writes,
        masses=masses,
        attn_norms=attn_norms,
        mlp_norms=mlp_norms,
        logits=out_logits.detach().float().cpu(),
    )


def _scalar_stats_for_pass(pass_data: dict, layers: list, events: list) -> list:
    """Build length-normalized scalar features + raw write stack per event for one stage."""
    n_events = len(events)
    per_event_scalars = [[] for _ in range(n_events)]
    per_event_writes = [[] for _ in range(n_events)]

    for j in layers:
        raw_masses = [max(1e-8, pass_data["masses"][i].get(j, 1e-8)) for i in range(n_events)]
        raw_writes = [pass_data["writes"][i].get(j) for i in range(n_events)]
        raw_norms = [float(w.norm().clamp_min(1e-8).item()) if w is not None else 1e-8 for w in raw_writes]
        sum_mass = sum(raw_masses) + 1e-8
        sum_norm = sum(raw_norms) + 1e-8

        for i in range(n_events):
            span_len = max(1, len(events[i]))
            m_val = raw_masses[i]
            n_val = raw_norms[i]
            per_event_scalars[i].extend(
                [
                    m_val,
                    math.log(m_val / span_len),
                    m_val / sum_mass,
                    math.log(n_val / math.sqrt(span_len)),
                    n_val / sum_norm,
                ]
            )
            if raw_writes[i] is not None:
                # Unit-normalized write direction for train-only SVD projection
                per_event_writes[i].append(raw_writes[i] / n_val)
            else:
                per_event_writes[i].append(None)

    return per_event_scalars, per_event_writes


def extract_pair_trajectories(
    ctx,
    tail: list,
    rival_tail: list,
    pre: list,
    events: list,
    layers: list = None,
    temp_js: float = 3.0,
) -> dict:
    """Extract counterfactual event trajectories Z_i = [X_i(q_0), X_i(q) - X_i(q_0)] and global risk.

    Strictly pre-generation:
      - Stage 0: end of request suffix (tail[-1])
      - Stage 1: tool-call field boundary (pre[-1], before field value token)
    """
    if layers is None:
        layers = probe_layers(len(ctx.blocks), count=6)
    n_tail = make_neutral_tail(ctx.tok, tail, rival_tail)

    # --- Stage 0: Request suffix end ---
    p0_real = _extract_pass_writes(
        ctx, layers, events, lambda: ctx.forward(tail, output_attentions=True).logits[0, -1]
    )
    p0_null = _extract_pass_writes(
        ctx, layers, events, lambda: ctx.forward(n_tail, output_attentions=True).logits[0, -1]
    )

    # --- Stage 1: Field boundary (aligned prefix p) ---
    def _boundary(t_seq):
        # Install hooks only on the final forward. Never reuse a suffix write at the boundary.
        pos = position(ctx, t_seq, pre)
        return _extract_pass_writes(
            ctx, layers, events,
            lambda: ctx.forward([pre[-1]], pos, output_attentions=True).logits[0, -1],
        )

    p1_real = _boundary(tail)
    p1_null = _boundary(n_tail)

    # Assemble per-event scalar features and mean normalized write vectors across stages
    s0_r, w0_r = _scalar_stats_for_pass(p0_real, layers, events)
    s0_n, w0_n = _scalar_stats_for_pass(p0_null, layers, events)
    s1_r, w1_r = _scalar_stats_for_pass(p1_real, layers, events)
    s1_n, w1_n = _scalar_stats_for_pass(p1_null, layers, events)

    event_records = []
    for i in range(len(events)):
        sc_null = torch.tensor(s0_n[i] + s1_n[i], dtype=torch.float32)
        sc_real = torch.tensor(s0_r[i] + s1_r[i], dtype=torch.float32)

        # Average unit write direction over probed layers for each stage (compact, stable)
        def _mean_dir(w_list):
            valid = [w for w in w_list if w is not None]
            if not valid:
                return torch.zeros(1, dtype=torch.float32)
            v = torch.stack(valid).mean(0)
            return v / v.norm().clamp_min(1e-8)

        d0_n, d0_r = _mean_dir(w0_n[i]), _mean_dir(w0_r[i])
        d1_n, d1_r = _mean_dir(w1_n[i]), _mean_dir(w1_r[i])

        # Relative position metadata saved ONLY for stratified audit / explicit position control
        rel_start = float(min(events[i])) / float(max(1, ctx.cut))
        rel_len = float(len(events[i])) / float(max(1, ctx.cut))

        event_records.append(
            dict(
                event_idx=i,
                scalar_null=sc_null,
                scalar_delta=sc_real - sc_null,
                dir_s0_null=d0_n,
                dir_s0_delta=d0_r - d0_n,
                dir_s1_null=d1_n,
                dir_s1_delta=d1_r - d1_n,
                rel_start=rel_start,
                rel_len=rel_len,
            )
        )

    # --- Global pre-generation risk features (Section 5: never attributed to a single event) ---
    l_late = late_layers(ctx)
    mlp_attn_ratios = [
        math.log(p1_real["mlp_norms"].get(j, 1e-8) / p1_real["attn_norms"].get(j, 1e-8))
        for j in l_late
    ]
    z_r, z_n = p1_real["logits"], p1_null["logits"]
    js_t1 = float(js_divergence(z_r.log_softmax(-1), z_n.log_softmax(-1)))
    js_t3 = float(
        js_divergence((z_r / temp_js).log_softmax(-1), (z_n / temp_js).log_softmax(-1))
    )

    return dict(
        events=event_records,
        global_risk=dict(
            mlp_attn_log_ratios=mlp_attn_ratios,
            mlp_attn_mean=sum(mlp_attn_ratios) / max(1, len(mlp_attn_ratios)),
            js_t1=js_t1,
            js_t3=js_t3,
        ),
    )
