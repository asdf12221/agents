"""Single-token, paired offline interventions. Never read gold or a candidate logit to choose a direction."""

from contextlib import ExitStack
import torch
import torch.nn.functional as F
from design import digest
from discovery_carry import kv
from pollution_intervene import hook
from .observe import Observation, score
from .plan import ARMS, windows, selected


def transport(a, b, d):
    """Odds multiplier per head. Exact zero edits when either mass is absent."""
    x, y = a.sum(-1, keepdim=True), b.sum(-1, keepdim=True)
    z = d.exp()
    den = (x * z + y).clamp_min(1e-30)
    # analytic changes to event weights, avoiding a large nearly equal subtraction
    return a * (y * (z - 1) / den), b * (x * (1 - z) / den)


def delta(module, w, v, events, d):
    ix = [torch.as_tensor(e, device=w.device) for e in events]
    a, b = [w[:, :, -1:].index_select(-1, k).float() for k in ix]
    da, db = transport(a, b, d)

    def project(coeff, idx):
        values = v.index_select(-2, idx).repeat_interleave(w.shape[1] // v.shape[1], dim=1)
        return coeff @ values.float()

    change = project(da, ix[0]) + project(db, ix[1])
    return F.linear(change.transpose(1, 2).flatten(2).to(v.dtype), module.o_proj.weight)


def shift(own, twin, op):
    i = int(op == "distractor")
    a, b = own[i], twin[i]
    direction = (a - b) / 2 if op == "difference" else (a + b) / 2
    return {"half": -0.5, "amplify": 1}.get(op, -1) * direction.clamp(-2, 2)


def replace_state(state):
    def replace(mod, args, out):
        return (state, *out[1:]) if isinstance(out, tuple) else state

    return replace


def edit(obs, twin):
    ctx = obs.ctx
    loc = windows(obs.p, len(ctx.blocks))
    obs.position()
    # Hold the receiver's prior-token KV cache, exchange only its current residual.
    # Both directions plus the two untreated runs give all four state x cache cells.
    with hook(ctx.blocks[obs.p], replace_state(obs.pivot_state)):
        same = score(ctx, obs.step().logits[0, -1], obs.pair)
    if any(same[k] != obs.r[k] for k in same):
        raise ValueError("Identity swap failed")
    with hook(ctx.blocks[obs.p], replace_state(twin.pivot_state)):
        obs.r["swap"] = score(ctx, obs.step().logits[0, -1], obs.pair)
    if not selected(obs.r):
        return
    # Repeat after the other query has occupied this cache. An identity MLP clamp
    # must reconstruct the full untreated path, including its output suffix.
    with ExitStack() as stack:
        for j in loc["all"]:
            stack.enter_context(hook(ctx.blocks[j].mlp, lambda m, a, x, j=j: obs.mlp[j]))
        base = obs.step(output_attentions=True).logits[0, -1]
    sham = obs.outcome(base)
    if any(sham[k] != obs.r[k] for k in sham):
        raise ValueError("Identity clamp or cache replay changed baseline")
    obs.r["sham"] = True
    norms = {}
    for name in ARMS:
        window, sep, op = name.partition("_")
        if window not in ("near", "far"):
            window, op = "all", name
        changes = {}
        reference = name.removesuffix("_noise") if name != "noise" else "center"
        with ExitStack() as stack:
            for j in loc[window]:
                block = ctx.blocks[j]

                def rewrite(mod, args, out, j=j):
                    is_mlp = op.startswith("mlp")
                    raw = out if is_mlp else out[0]
                    if op.endswith("noise"):
                        seed = int(digest((obs.r["semantic"], name, j))[:12], 16)
                        rand = torch.randn(raw.shape, generator=torch.Generator().manual_seed(seed))
                        u = F.normalize(rand.to(raw.device), dim=-1)
                        dx = (norms[reference][j] * u).to(raw.dtype)
                    elif window != "all":
                        dx = -0.25 * (obs.mlp[j] if is_mlp else obs.attn[j])
                    else:
                        d = shift(obs.odds[j], twin.odds[j], op)
                        dx = delta(
                            mod, out[1], kv(ctx.cache, j)[1], obs.events[int(op == "distractor")], d
                        )
                    changes[j] = dx.float().norm()
                    new = raw + dx
                    return new if is_mlp else (new, *out[1:])

                stack.enter_context(
                    hook(block.mlp if op.startswith("mlp") else block.self_attn, rewrite)
                )
                if op.endswith("_lock"):
                    stack.enter_context(hook(block.mlp, lambda m, a, x, j=j: obs.mlp[j]))
            y = obs.step(output_attentions=True).logits[0, -1]
        norms[name] = changes
        r = obs.outcome(y)
        r["edit_norms"] = torch.stack([changes[j] for j in loc[window]]).tolist()
        obs.r["arms"][name] = r


def run_pair(ctx, rows, p):
    a, b = [Observation(ctx, row, p) for row in rows]
    if a.events != b.events or tuple(a.pair) != tuple(reversed(b.pair)):
        raise ValueError("Paired event order or candidate swap failed")
    if a.r["ok"] and b.r["ok"] and a.pre == b.pre:
        edit(a, b)
        edit(b, a)
    return [a.r, b.r]
