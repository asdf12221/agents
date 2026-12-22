"""Change the history available to a particular read, never the aligned token IDs."""

from contextlib import contextmanager, ExitStack
import torch
from discovery_carry import kv
from pollution_intervene import hook
from retention.observe import score
from recovery.intervene import replay_check


def edges(n):
    return [n * i // 6 for i in range(7)]


def aligned(x, y):
    if x.ctx.cache is y.ctx.cache or (
        x.ctx.cut,
        x.cut,
        x.pre,
        x.tail,
        list(x.pair),
    ) != (y.ctx.cut, y.cut, y.pre, y.tail, list(y.pair)):
        raise ValueError(
            "Expected distinct caches with identical selector, prefix and digits"
        )


@contextmanager
def swap(x, y, region, layers, channels="KV"):
    """History ends immediately before the selector. Always restore DynamicCache by index."""
    aligned(x, y)
    cut = x.ctx.cut
    split = cut + len(x.tail)
    lo, hi = {
        "H": (0, cut),
        "S": (cut, x.cut),
        "selector": (cut, cut + 1),
        "rest": (cut + 1, split),
        "assistant": (split, x.cut),
        "all": (0, x.cut),
    }[region]
    if lo >= hi:
        raise ValueError("Empty cache region")
    saved = []
    try:
        for j in layers:
            for u, (a, b) in enumerate(zip(kv(x.ctx.cache, j), kv(y.ctx.cache, j))):
                if "KV"[u] not in channels:
                    continue
                if min(a.shape[-2], b.shape[-2]) < hi:
                    raise ValueError("Truncated cache")
                view = a[..., lo:hi, :]
                saved.append((j, u, view.clone()))
                view.copy_(b[..., lo:hi, :])
        yield
    finally:
        for j, u, old in saved:
            kv(x.ctx.cache, j)[u][..., lo:hi, :].copy_(old)


def axis(obs):
    model = obs.ctx.model
    a, b = model.get_output_embeddings().weight[list(obs.pair)].float()
    return (a - b) * model.model.norm.weight.float()


def trace(obs):
    """Read every post-attention and post-MLP residual, including the unnormalized last state."""
    ctx = obs.ctx
    mid = []
    end = []

    def save(seq):
        def record(mod, args):
            seq.append(args[0][0, -1].float().clone())

        return record

    with ExitStack() as stack:
        for b in ctx.blocks:
            stack.callback(
                b.post_attention_layernorm.register_forward_pre_hook(save(mid)).remove
            )
        stack.callback(ctx.model.model.norm.register_forward_pre_hook(save(end)).remove)
        out = obs.step(output_attentions=True, output_hidden_states=True)
    replay_check(obs, score(ctx, out.logits[0, -1], obs.pair))
    states = [h[0, -1].float() for h in out.hidden_states[:-1]] + end
    if len(states) != len(ctx.blocks) + 1 or len(mid) != len(ctx.blocks):
        raise ValueError("Missing pre-normalization states")
    values = [states[0]]
    for a, b in zip(mid, states[1:]):
        values.extend((a, b))
    h = torch.stack(values)
    num = h @ axis(obs)
    scale = (h.square().mean(-1) + ctx.model.config.rms_norm_eps).rsqrt()
    return dict(
        num=num.tolist(),
        lens=(num * scale).tolist(),
        scale=float(scale[-1]),
        error=abs(float(num[-1] * scale[-1]) - obs.r["margin"]),
    ), states


def fixed_specs(n):
    e = edges(n)
    full = range(n)
    # name, donor, change before digit or at digit, region, layers, channels, frozen module
    for label in ("base", "H", "S", "all", "selector", "rest", "assistant"):
        yield label, "cross", "digit", label, full, "KV", ""
    for label in ("H", "S"):
        yield "null" + label, "filler", "digit", label, full, "KV", ""
    for i, (left, r) in enumerate(zip(e, e[1:]), 1):
        for donor, prefix in (("cross", ""), ("filler", "null")):
            yield prefix + "write" + str(i), donor, "pre", "H", range(left, r), "KV", ""
            yield (
                prefix + "read" + str(i),
                donor,
                "digit",
                "H",
                range(left, r),
                "KV",
                "",
            )
            if i > 1:
                yield prefix + "upto" + str(i), donor, "pre", "H", range(r), "KV", ""
    for k in ("K", "V"):
        yield "via" + k, "cross", "pre", "H", full, k, ""
    for k in ("A", "M"):
        yield "viaLock" + k, "cross", "pre", "H", full, "KV", k
    # block the prefill MLP response for the early cumulative intervention
    for donor, tag in (("cross", "earlyLockM"), ("filler", "nullEarlyLockM")):
        yield tag, donor, "pre", "H", range(e[4]), "KV", "M"


def writes(stack, x, record=None, lock="", refs=None, start=0):
    for j, b in enumerate(x.ctx.blocks):
        if j < start:
            continue
        for k, mod in (("A", b.self_attn), ("M", b.mlp)):
            if record is None and lock != k:
                continue

            def edit(mod, args, out, j=j, k=k):
                z = out[0] if k == "A" else out
                if record is not None:
                    record[j, k] = z.clone()
                    return
                v = refs[j, k]
                if v.shape != z.shape:
                    raise ValueError("Changed prefill schedule")
                return (v, *out[1:]) if k == "A" else v

            stack.enter_context(hook(mod, edit))


def fixed_run(x, y, filler):
    """A prefill intervention ends before the digit sees the cache. Restore *both* regions."""
    if not x.shared:
        raise ValueError("Bulk schedule required")
    aligned(x, y)
    aligned(x, filler)
    n = len(x.ctx.blocks)
    refs = {}
    with ExitStack() as stack:
        writes(stack, x, record=refs)
        x.position()
    t, _ = trace(x)

    def at_digit():
        return score(x.ctx, x.step(output_attentions=True).logits[0, -1], x.pair)

    res = {}
    # All ordinary digit patches must see the factual post-selector cache.
    dirty = False
    for name, donor, when, region, layers, ch, lock in fixed_specs(n):
        target = y if donor == "cross" else filler
        if when == "digit":
            if dirty:
                x.position()
                dirty = False
            if name == "base":
                z = at_digit()
            else:
                with swap(x, target, region, layers, ch):
                    z = at_digit()
        else:
            with swap(x, target, region, layers, ch), ExitStack() as s:
                if lock:
                    writes(s, x, lock=lock, refs=refs)
                x.position()
            z = at_digit()
            dirty = True
        if name in ("base", "viaLockA"):
            replay_check(x, z)
        if name == "all":
            replay_check(y, z)
        res[name] = z
    for a, b in (("S", "upto6"), ("nullS", "nullupto6")):
        if res[a] != res[b]:
            raise ValueError("Recomputed suffix failed exact cache transplant")
    x.position()
    replay_check(x, at_digit())
    return t, res
