"""Interventions on a fixed recipient. All edits are temporary, post-prefill."""

import math
from contextlib import contextmanager
from itertools import product

import torch
import torch.nn.functional as F

from design import digest
from discovery_carry import kv
from discovery_write import redistribute


@contextmanager
def hook(module, fn):
    handle = module.register_forward_hook(fn)
    try:
        yield
    finally:
        handle.remove()


def hidden_hook(idx, value=None, dest=None):
    def edit(mod, args, out):
        x = out[0] if isinstance(out, tuple) else out
        if dest is not None:
            dest.append(x[0, idx].clone())
            return
        y = x.clone()
        y[0, idx] = value
        return (y, *out[1:]) if isinstance(out, tuple) else y

    return edit


def vectors(ctx, seq, points, layers):
    """Read post-block residuals (before final RMSNorm) including selector."""
    from contextlib import ExitStack

    acc = {j: [] for j in layers}
    with ExitStack() as stack:
        for j in layers:
            stack.enter_context(hook(ctx.blocks[j], hidden_hook(points, dest=acc[j])))
        ctx.forward(seq)
    return {j: acc[j][0] for j in layers}


def result(ctx, seq, pair):
    y = ctx.forward(seq).logits[0, -1].float()
    return float(y[pair[0]] - y[pair[1]])


def donor_index(q, v, o, source, digit, position):
    """Signs are relative to the recipient, not raw q,v,o factors."""
    return q * source, v * source * digit, o * source * position


def patch(ctx, rows, donors, layers, free_layer):
    """Cross donor source, digit and physical slot; fixed receiver and prefix."""
    for meta, ids, events, pair, task in rows:
        if meta["cue"] == "rewire":  # donor only
            continue
        q, v, o = meta["q"], meta["v"], meta["o"]
        depth = meta["d"]
        tail = ids[ctx.cut :]
        seq = tail + ctx.code
        points = [0, len(tail) - 1, len(seq) - 3, len(seq) - 1]
        sites = ("selector", "prompt", "key", "value")
        origin = donors[depth, q, v, o, "none"]
        base = result(ctx, seq, pair)
        free_base = ctx.generate(tail, task)
        table = {}
        for j in layers:
            for k, name in enumerate(sites):
                old = origin[j][k]
                with hook(ctx.blocks[j], hidden_hook(points[k], old)):
                    if abs(result(ctx, seq, pair) - base) > 1e-4:
                        raise ValueError("residual sham changed logits")

                def transplant(vector, free_vector):
                    with hook(ctx.blocks[j], hidden_hook(points[k], vector)):
                        delta = result(ctx, seq, pair) - base
                    record = dict(delta=delta, norm=float((vector - old).float().norm()))
                    if free_vector is not None:
                        # Remove hook before autoregressive continuation.
                        with hook(ctx.blocks[j], hidden_hook(points[k], free_vector)):
                            y = ctx.forward(tail).logits[0, -1]
                        record["choice"] = ctx.complete(y, task)["choice"]
                    return record

                # Hard -> hard transfer tests info already present in the hard
                # computation. Direct -> hard can supply missing information.
                for d in (0, 3) if depth == 3 else (3,):
                    tag = f"from{d}/L{j}/{name}/"
                    free = j == free_layer and k == 1
                    for src, dig, pos in product((1, -1), repeat=3):
                        idx = donor_index(q, v, o, src, dig, pos)
                        # In a hard-to-hard swap keep selector identity fixed.
                        cue = "rewire" if d == depth == 3 and src < 0 else "none"
                        donor = donors[(d,) + idx + (cue,)]
                        arm = "".join("+" if x == 1 else "-" for x in (src, dig, pos))
                        entry = transplant(donor[j][k], donor["free"] if free else None)
                        if (
                            free
                            and d == depth
                            and arm == "+++"
                            and entry["choice"] != free_base["choice"]
                        ):
                            raise ValueError("residual sham changed natural choice")
                        table[tag + arm] = entry
                    # Isotropic control at the dose of the double-mismatch
                    # source-preserving donor. Sample independently per site.
                    idx = donor_index(q, v, o, 1, -1, -1)
                    norm = (donors[(d,) + idx + ("none",)][j][k] - old).float().norm()
                    seed = int(digest((meta["prompt_sha"], tag))[:8], 16)
                    z = torch.randn(old.shape, generator=torch.Generator().manual_seed(seed)).to(
                        old.device
                    )
                    unit = F.normalize(z, dim=0)
                    free_noise = None
                    if free:
                        h = origin["free"]
                        n = (donors[(d,) + idx + ("none",)]["free"] - h).float().norm()
                        free_noise = (h.float() + unit * n).to(h.dtype)
                    table[tag + "noise"] = transplant(
                        (old.float() + unit * norm).to(old.dtype), free_noise
                    )
        yield dict(meta, base=base, choice=free_base["choice"], edits=table)


def write_delta(mod, weights, values, pair, log_factor, head=None):
    ix = [torch.tensor(pos, device=values.device) for pos in pair]
    a, b = [weights[:, :, -1:, :].index_select(-1, pos) for pos in ix]
    u, v = redistribute(a, b, log_factor)

    def term(diff, pos):
        vals = values.index_select(-2, pos).repeat_interleave(weights.shape[1] // values.shape[1], dim=1)
        return diff @ vals.float()

    y = term(u - a.float(), ix[0]) + term(v - b.float(), ix[1])
    if head is not None:
        mask = torch.zeros_like(y)
        mask[:, head] = 1
        y = y * mask
    return F.linear(y.transpose(1, 2).flatten(2).to(values.dtype), mod.o_proj.weight)


def attend(ctx, row, layers, args):
    meta, ids, events, pair, task = row
    table = {}
    for phase, p in (("code", ctx.code), ("flag", ctx.flag)):
        seq = ids[ctx.cut :] + p
        # Cache everything except the very last prediction site.
        ctx.forward(seq[:-1])
        cut = ctx.cache.get_seq_length()

        def step(attn=False):
            out = ctx.forward(seq[-1:], cut=cut, output_attentions=attn)
            y = out.logits[0, -1].float()
            return float(y[pair[0]] - y[pair[1]]), out.attentions

        base, weights = step(True)
        for j in layers:
            mod = ctx.blocks[j].self_attn
            _, values = kv(ctx.cache, j)

            def change(delta):
                def edit(_mod, inp, out):
                    return (out[0] + delta, *out[1:])

                with hook(mod, edit):
                    return step()[0] - base

            heads = [None] + (args.heads if j in args.head_layers else [])
            for h in heads:
                key = "all" if h is None else f"h{h}"
                for label, spans in (("target", events[:2]), ("other", events[2:])):
                    # Compute both shifts from the exact same unedited attention.
                    pos, neg = [
                        write_delta(mod, weights[j], values, spans, sign * math.log(args.factor), h)
                        for sign in (1, -1)
                    ]
                    if h is None and label == "target" and abs(change(pos * 0)) > 1e-4:
                        raise ValueError("attention sham changed logits")
                    up, down = change(pos), change(neg)
                    norm = float((pos.float().norm() + neg.float().norm()) / 2)
                    table[f"{phase}/L{j}/{key}/{label}"] = dict(
                        odd=(up - down) / 2, plus=up, minus=down, norm=norm
                    )
    return dict(meta, edits=table)


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


@contextmanager
def phase_swap(ctx, indices, layers, fraction=1.0):
    """Change cached key phases only. No change to V, order, masks or other K."""
    if len(indices[0]) != len(indices[1]):
        raise ValueError("need equal widths")
    ix = torch.tensor(indices[0] + indices[1], device=ctx.device)
    jx = ix.roll(len(indices[0]))
    if int(ix.max()) >= ctx.cut:
        raise ValueError("key outside cached history")
    inv = ctx.model.model.rotary_emb.inv_freq.float().to(ctx.device)
    theta = (jx - ix).float()[:, None] * fraction * inv[None, :]
    cos, sin = [torch.cat([f(theta)] * 2, -1) for f in (torch.cos, torch.sin)]
    saved = []
    try:
        for layer in layers:
            k, _ = kv(ctx.cache, layer)
            old = k.index_select(-2, ix)
            if old.shape[-1] != cos.shape[-1]:
                raise ValueError("requires full rotary head dimension")
            saved.append((layer, old))
            k.index_copy_(-2, ix, rotate(old.float(), cos, sin).to(k.dtype))
        yield
    finally:
        for layer, old in saved:
            kv(ctx.cache, layer)[0].index_copy_(-2, ix, old)


def rope(ctx, row, layers):
    meta, ids, events, pair, task = row
    cfg = ctx.model.config
    if (
        getattr(cfg, "rope_scaling", None)
        or getattr(cfg, "sliding_window", None)
        and getattr(cfg, "use_sliding_window", False)
    ):
        raise ValueError("use unscaled, full attention RoPE only")
    seq = ids[ctx.cut :] + ctx.code

    def measure():
        y = ctx.forward(seq).logits[0, -1].float()
        return float(y[pair[0]] - y[pair[1]]), y.log_softmax(-1)

    base, ref = measure()
    tail = ids[ctx.cut :]
    baseline = ctx.generate(tail, task)["choice"]
    table = {}
    for key, ev, amount in (
        ("sham", events[:2], 0.0),
        ("target", events[:2], 1.0),
        ("other", events[2:], 1.0),
        ("align", events[:2], 0.5),
        ("align_other", events[2:], 0.5),
    ):
        with phase_swap(ctx, ev, layers, amount):
            m, lp = measure()
            action = ctx.generate(tail, task)["choice"]
            table[key] = dict(delta=m - base, kl=float((ref.exp() * (ref - lp)).sum()), choice=action)
    if (
        abs(table["sham"]["delta"]) > 1e-4
        or abs(measure()[0] - base) > 1e-4
        or baseline != table["sham"]["choice"]
    ):
        raise ValueError("RoPE cache restore failed")
    return dict(meta, edits=table, choice=baseline, margin=base)
