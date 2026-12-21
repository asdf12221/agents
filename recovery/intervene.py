"""Last-position edits. Only clean, pre-intervention records determine inclusion."""

from contextlib import ExitStack
import torch
import torch.nn.functional as F
from design import digest
from discovery_carry import kv
from pollution_intervene import hook
from retention.observe import Observation, odds, score
from retention.edit import delta, shift
from retention.plan import selected, windows
from .plan import FULL, CHANNELS, LOCK, primary


class Probe(Observation):
    """Extend the previous measurement to all pairs, retaining identical replay checks."""

    def step(self, **opts):
        if not opts.get("output_hidden_states") or selected(self.r):
            return super().step(**opts)
        opts["output_attentions"] = True
        with ExitStack() as stack:
            for j in range(self.p + 1, len(self.ctx.blocks)):

                def attn(mod, args, out, j=j):
                    self.attn[j] = out[0].clone()
                    self.odds[j] = [odds(out[1], e) for e in self.events]

                def mlp(mod, args, out, j=j):
                    self.mlp[j] = out.clone()

                block = self.ctx.blocks[j]
                stack.enter_context(hook(block.self_attn, attn))
                stack.enter_context(hook(block.mlp, mlp))
            return super().step(**opts)


def observe(ctx, rows, p):
    a, b = [Probe(ctx, row, p) for row in rows]
    if a.events != b.events or tuple(a.pair) != tuple(reversed(b.pair)):
        raise ValueError("Physical spans or candidate swap mismatch")
    return a, b


def eligible(pair):
    a, b = pair
    return a.r["ok"] and b.r["ok"] and a.pre == b.pre


def locations(obs):
    loc = windows(obs.p, len(obs.ctx.blocks))
    far = loc["far"]
    k = (len(far) + 1) // 2
    # A five-block unit-test network only has one block after the midpoint.
    loc.update(attn=far, first=far[:k], last=far[k:])
    return loc


def policy(pair, mode="center"):
    a, b = pair
    return {j: shift(a.odds[j], b.odds[j], mode) for j in locations(a)["all"]}


def random_like(dx, label):
    gen = torch.Generator().manual_seed(int(digest(label)[:12], 16))
    unit = F.normalize(torch.randn(dx.shape, generator=gen).to(dx.device), dim=-1)
    return (unit * dx.float().norm()).to(dx.dtype)


def forward(
    obs,
    *,
    direction=None,
    other=False,
    frozen=None,
    fixed_mlp=None,
    fixed_attn=None,
    capture=None,
    complete=False,
):
    """Use exactly one digit forward. Remove all hooks before decoding the suffix."""
    ctx = obs.ctx
    fixed_attn = {} if fixed_attn is None else fixed_attn
    fixed_mlp = {} if fixed_mlp is None else fixed_mlp
    if sum(x is not None for x in (direction, frozen)) > 1:
        raise ValueError("Ambiguous edit")
    with ExitStack() as stack:
        for j in locations(obs)["all"]:
            block = ctx.blocks[j]

            def attention(mod, args, out, j=j):
                if j in fixed_attn:
                    return (fixed_attn[j], *out[1:])
                if direction is not None:
                    dx = delta(
                        mod, out[1], kv(ctx.cache, j)[1], obs.events[int(other)], direction[j]
                    )
                elif frozen is not None:
                    dx = frozen[j]
                else:
                    return
                if capture is not None:
                    capture["dx"][j] = dx.clone()
                return (out[0] + dx, *out[1:])

            def mlp(mod, args, out, j=j):
                value = fixed_mlp.get(j, out)
                if capture is not None:
                    capture["mlp"][j] = value.clone()
                return value

            stack.enter_context(hook(block.self_attn, attention))
            stack.enter_context(hook(block.mlp, mlp))
        y = obs.step(output_attentions=True).logits[0, -1]
    r = score(ctx, y, obs.pair)
    r["first"] = r["choice"]
    if complete:
        r.update(obs.outcome(y))
    return r


def replay_check(obs, r, full=False):
    fields = ("top", "margin", "mass") + (("tokens", "stop", "choice") if full else ())
    if any(obs.r[k] != r[k] for k in fields):
        raise ValueError("Identity intervention changed untreated output")


def capture_route(obs, direction, complete=False):
    cache = {"dx": {}, "mlp": {}}
    r = forward(obs, direction=direction, capture=cache, complete=complete)
    r["dose"] = torch.stack([dx.float().norm() for dx in cache["dx"].values()]).tolist()
    return r, cache


def pack(pair):
    return dict(base=[x.r for x in pair], eligible=eligible(pair))


def natural(ctx, rows, p):
    pair = observe(ctx, rows, p)
    result = pack(pair)
    if not primary(rows[0][0]) or not eligible(pair):
        return result
    direction = policy(pair)
    result["correction"] = torch.stack(list(direction.values())).flatten(1).tolist()
    for obs, twin in (pair, pair[::-1]):
        obs.position()
        loc = locations(obs)
        out = obs.r["arms"]

        def full(k):
            return k in FULL or selected(obs.r)

        def run(k, **kw):
            out[k] = forward(obs, complete=full(k), **kw)

        replay_check(obs, forward(obs, fixed_attn=obs.attn, fixed_mlp=obs.mlp, complete=True), True)
        obs.r["identity"] = True
        # Remove the response specific to the changed selector, without injecting a gold answer.
        for site in CHANNELS:
            channel = "attn" if site == "attn" else "mlp"
            own, other = getattr(obs, channel), getattr(twin, channel)
            average, noise = {}, {}
            for j in loc[site]:
                average[j] = ((own[j].float() + other[j].float()) * 0.5).to(own[j].dtype)
                noise[j] = own[j] + random_like(average[j] - own[j], (obs.r["semantic"], site, j))
            for op, clamp in (("erase", average), ("null", noise)):
                run(op + "_" + site, **{"fixed_" + channel: clamp})
        out["center"], trace = capture_route(obs, direction, True)
        run("reverse", direction={j: -d for j, d in direction.items()})
        run("distractor", direction=policy(pair, "distractor"), other=True)
        run(
            "noise",
            frozen={
                j: random_like(dx, (obs.r["semantic"], "route", j)) for j, dx in trace["dx"].items()
            },
        )
        for site in LOCK:
            run("lock_" + site, direction=direction, fixed_mlp={j: obs.mlp[j] for j in loc[site]})
        for site in ("near", "far"):
            # Isolate the additive write path: all other modules replay the clean output.
            writes = dict(obs.mlp)
            writes.update({j: trace["mlp"][j] for j in loc[site]})
            run("only_" + site, fixed_attn=obs.attn, fixed_mlp=writes)
    return result
