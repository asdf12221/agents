"""No center policy. Interventions are estimated entirely from unedited pairs."""

from collections import defaultdict
from contextlib import ExitStack
import torch
from mechanisms.keys import key
from pollution_intervene import hook
from recovery.intervene import (
    observe,
    eligible,
    locations,
    forward,
    random_like,
    replay_check,
)
from retention.observe import score
from .design import causal, signature

# a,m refer to order contrasts. s is the request contrast in the MLP.
ARMS = (
    "a_down",
    "a_up",
    "m_down",
    "m_up",
    "s_down",
    "s_up",
    "a_down_m_down",
    "a_down_m_up",
    "a_up_m_down",
    "a_up_m_up",
    "a_down_lock",
    "a_up_lock",
    "a_down_half",
    "a_up_half",
    "a_noise_minus",
    "a_noise_plus",
    "m_noise_minus",
    "m_noise_plus",
    "s_noise_minus",
    "s_noise_plus",
)


def trace(obs):
    """All blocks at the natural prediction position, with one shared denominator per request."""
    obs.position()
    ctx = obs.ctx
    norm = ctx.model.model.norm
    raw = {}
    with ExitStack() as stack:

        def grab(mod, args):
            raw["end"] = args[0][0, -1].float().clone()

        stack.callback(norm.register_forward_pre_hook(grab).remove)
        for j, block in enumerate(ctx.blocks):

            def save_a(mod, args, out, j=j):
                raw[j, "a"] = out[0][0, -1].float().clone()

            def save_m(mod, args, out, j=j):
                raw[j, "m"] = out[0, -1].float().clone()

            stack.enter_context(hook(block.self_attn, save_a))
            stack.enter_context(hook(block.mlp, save_m))
        y = obs.step(output_attentions=True).logits[0, -1]
    replay_check(obs, score(ctx, y, obs.pair))
    head = ctx.model.get_output_embeddings().weight[list(obs.pair)].float()
    scale = (raw["end"].square().mean() + ctx.model.config.rms_norm_eps).rsqrt()
    axis = (head[0] - head[1]) * norm.weight.float() * scale
    n = len(ctx.blocks)
    parts = torch.stack([raw[j, k] for j in range(n) for k in ("a", "m")])
    direct = (parts @ axis).reshape(n, 2)
    for j in locations(obs)["all"]:
        for k, m in (("a", obs.attn), ("m", obs.mlp)):
            if not torch.equal(raw[j, k], m[j][0, -1].float()):
                raise ValueError("Factual write drift")
    # Includes embedding and accumulated float-rounding terms in the remainder.
    return dict(
        direct=direct.tolist(),
        scale=float(scale),
        remainder=float((raw["end"] - parts.sum(0)) @ axis),
        read_error=float(raw["end"] @ axis) - obs.r["margin"],
    )


def contrasts(pair, reverse):
    a, b = pair
    c, d = reverse
    values = {k: {} for k in "ams"}
    for j in locations(a)["far"]:
        for k, attr in (("a", "attn"), ("m", "mlp")):
            x, y, z, t = [getattr(obs, attr)[j].float() for obs in (a, b, c, d)]
            values[k][j] = (x + y - z - t) / 4
            if k == "m":
                values["s"][j] = (x - y) / 2
    return values


def edit(obs, changes, lock=False):
    # Compute single-token updates on the live path, remove hooks before suffix.
    from retention.observe import complete

    norms = {}
    with ExitStack() as stack:
        for j in locations(obs)["far"]:
            block = obs.ctx.blocks[j]

            def patch(mod, args, out, j=j, kind="a"):
                raw = out[0] if kind == "a" else out
                if lock and kind == "m":
                    return obs.mlp[j]
                if kind not in changes:
                    return
                dx = changes[kind][j]
                new = (raw.float() + dx).to(raw.dtype)
                norms[kind, j] = (new.float() - raw.float()).norm()
                return (new, *out[1:]) if kind == "a" else new

            stack.enter_context(hook(block.self_attn, patch))
            stack.enter_context(
                hook(block.mlp, lambda m, a, o, fn=patch: fn(m, a, o, kind="m"))
            )
        y = obs.step(output_attentions=True).logits[0, -1]
    r = score(obs.ctx, y, obs.pair)
    r["first"] = r["choice"]
    r.update(complete(obs.ctx, obs.task, obs.pre, y))
    r["norms"] = torch.stack(list(norms.values())).tolist()
    return r


def interventions(pair, reverse):
    base = contrasts(pair, reverse)
    m = pair[0].r
    noise = {
        k: {j: random_like(dx, (m["semantic"], j, k)) for j, dx in d.items()}
        for k, d in base.items()
    }
    table = defaultdict(list)
    for side, obs in enumerate(pair):
        obs.position()
        replay_check(
            obs,
            forward(obs, fixed_attn=obs.attn, fixed_mlp=obs.mlp, complete=True),
            True,
        )
        for name in ARMS:
            words = name.split("_")
            updates = {}
            for k in "ams":
                if k not in words:
                    continue
                sign = (
                    -1 if words[words.index(k) + 1] == "down" or "minus" in words else 1
                )
                strength = (
                    sign
                    * (0.25 if "half" in words else 0.5)
                    * (-1 if k == "s" and side else 1)
                )
                src = (noise if "noise" in words else base)[k]
                updates["a" if k == "a" else "m"] = {
                    j: v * strength for j, v in src.items()
                }
            table[name].append(edit(obs, updates, "lock" in words))
    return table


def aligned(a, b):
    return eligible(a) and eligible(b) and a[0].pre == b[0].pre


def evaluate(ctx, cut, items, p):
    # Observe both orders before any edit. Re-prefill each receiver before editing.
    result = []
    for (layout, k), ab in items.items():
        m = ab[0][0]
        if m["o"] < 0:
            continue
        rev = items[layout, key(dict(m, q=-m["q"], o=-m["o"]))]
        examples = [ab, rev]
        pairs = []
        entries = []
        for rows in examples:
            entry = dict(meta=rows[0][0], signature=signature(rows))
            entries.append(entry)
            if ctx is not None:
                ctx.start(rows[0][1], cut)
                pair = observe(ctx, rows, p)
                pairs.append(pair)
                entry.update(base=[x.r for x in pair], eligible=eligible(pair), arms={})
                if eligible(pair):
                    entry["trace"] = [trace(x) for x in pair]
        if ctx is not None:
            ok = aligned(*pairs)
            for j, r in enumerate(entries):
                r["aligned"] = ok
                if ok and causal(m):
                    ctx.start(examples[j][0][1], cut)
                    r["arms"] = interventions(pairs[j], pairs[1 - j])
        result.extend(entries)
    return result
