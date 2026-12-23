"""One natural greedy decision, with all hooks removed before continuation."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import re

import torch

from .tasks import judge
from binding_screen import decode
from controlprobe.layout import rephase
from discovery_carry import kv
from pollution_intervene import hook
from retention.edit import shift, delta
from retention.observe import odds
from retention.plan import windows


@dataclass
class State:
    pre: list
    attn: dict
    mlp: dict
    ratios: dict
    pivot: torch.Tensor
    final: torch.Tensor


@contextmanager
def rotated(ctx, event, layers, offset):
    """Temporarily rephase early/late K with opposite offsets. Keep V and cache order."""
    saved = []
    try:
        if offset:
            ix = torch.tensor(event[0] + event[1], device=ctx.device)
            steps = torch.tensor([offset] * len(event[0]) + [-offset] * len(event[1]),
                                 device=ctx.device)
            for j in layers:
                k = kv(ctx.cache, j)[0]
                old = k.index_select(-2, ix)
                saved.append((j, old))
                k.index_copy_(-2, ix, rephase(ctx, old, steps))
        yield
    finally:
        for j, old in saved:
            # DynamicCache can replace the tensor during the forward.
            kv(ctx.cache, j)[0].index_copy_(-2, ix, old)


def prompt(ctx, tail, events, offset=0):
    n = len(ctx.blocks)
    with rotated(ctx, events, range(n // 3, n // 2), offset):
        return ctx.forward(tail).logits[0, -1]


def finish(ctx, pre, y, task):
    tokens = list(pre)
    while len(tokens) < ctx.args.limit:
        token = int(y.argmax())
        if token in ctx.eos:
            break
        tokens.append(token)
        if len(tokens) < ctx.args.limit:
            y = ctx.forward([token], ctx.cache.get_seq_length()).logits[0, -1]
    result = judge(decode(ctx.tok, tokens), task["gold"]["arguments"], task["foil"])
    return dict(result, tokens=tokens)


def position(ctx, tail, pre):
    prompt(ctx, tail, ())
    for t in pre[:-1]:
        ctx.forward([t], ctx.cache.get_seq_length())
    return ctx.cache.get_seq_length()


def private_norm(mod, args, difference):
    return (args[0] + difference,) + args[1:]


def decision(ctx, pos, pre, events, op, rule=None, orig=None, guide=None,
             update=None, offset=0):
    """Edit one token only. direct/inside are two switches on the current local delta."""
    a, m, ratios, temp, states = {}, {}, {}, {}, {}
    loc = windows(ctx.p, len(ctx.blocks))
    capture = op in ("base", "full")
    with ExitStack() as stack:
        if capture:
            def last(mod, args):
                states["final"] = args[0][0, -1].detach().float().clone()
            stack.callback(ctx.model.model.norm.register_forward_pre_hook(last).remove)

            def pivot(mod, args, out):
                h = out[0] if isinstance(out, tuple) else out
                states["pivot"] = h[0, -1].detach().float().clone()
            stack.enter_context(hook(ctx.blocks[ctx.p], pivot))

        if update is not None:
            def inject(mod, args):
                x = args[0]
                return ((x.float() + update.reshape_as(x)).to(x.dtype),) + args[1:]
            stack.callback(ctx.model.model.norm.register_forward_pre_hook(inject).remove)
        for j in loc["all"]:
            block = ctx.blocks[j]
            mode = ("full" if j in loc["near"] else "private") if op == "hybrid" else op

            def attn(mod, args, out, j=j, mode=mode):
                z = out[0]
                if mode in ("replay", "replay110"):
                    z = (guide if mode == "replay110" and j in loc["near"] else orig).attn[j]
                elif mode == "base":
                    ratios[j] = [odds(out[1], group) for group in (events[:2], events[2:])]
                elif mode in ("direct", "private", "full", "sham"):
                    group = events[2:] if mode == "sham" else events[:2]
                    dx = delta(mod, out[1], kv(ctx.cache, j)[1], group, rule[j])
                    if mode in ("private", "sham"):
                        temp[j] = dx
                    elif mode == "direct":
                        temp[j] = temp[j] + z
                        z = z + dx
                    else:
                        z = z + dx
                if capture:
                    a[j] = z.clone()
                return (z,) + out[1:]

            def norm(mod, args, j=j, mode=mode):
                # Pre-norm block saved its residual BEFORE this hook. Never edit in-place.
                if mode == "direct":
                    return (temp.pop(j),) + args[1:]
                return private_norm(mod, args, temp.pop(j))

            def save_input(mod, args, j=j):
                temp[j] = args[0]

            def mlp(mod, args, out, j=j):
                if op in ("replay", "replay110"):
                    return (guide if op == "replay110" or j in loc["far"] else orig).mlp[j]
                if capture:
                    m[j] = out.clone()

            stack.enter_context(hook(block.self_attn, attn))
            if mode == "direct":
                # Reconstruct the unedited post-attention sum with the same rounding.
                stack.callback(block.register_forward_pre_hook(save_input).remove)
            if mode in ("direct", "private", "sham"):
                stack.callback(block.post_attention_layernorm.register_forward_pre_hook(norm).remove)
            stack.enter_context(hook(block.mlp, mlp))
        if offset:
            n = len(ctx.blocks)
            stack.enter_context(rotated(ctx, events, range(n//3, n//2), offset))
        y = ctx.forward([pre[-1]], pos, output_attentions=True).logits[0, -1]
    if temp:
        raise RuntimeError("Unconsumed attention edit")
    state = State(pre, a, m, ratios, **states) if capture else None
    return y, state


def natural(ctx, tail, events, task):
    """Stop on the emitted field boundary. No requirement on the future token or parse."""
    y = prompt(ctx, tail, events)
    pre = []
    while len(pre) < ctx.args.limit:
        token = int(y.argmax())
        if token in ctx.eos:
            break
        pre.append(token)
        if re.search(r'"code"\s*:\s*"$', decode(ctx.tok, pre)):
            y, state = decision(ctx, ctx.cache.get_seq_length(), pre, events, "base")
            return finish(ctx, pre, y, task), state
        if len(pre) < ctx.args.limit:
            y = ctx.forward([token], ctx.cache.get_seq_length()).logits[0, -1]
    return finish(ctx, pre, y, task), None


def feature(state, far):
    # Only the factual call is used for a learner prediction.
    writes = sum(state.mlp[j].float() for j in far).flatten()
    return torch.cat([state.pivot, state.final, writes]).cpu()


def correct(records):
    return all(r["choice"] == "correct" for r in records)


def interventions(ctx, tails, events, tasks, base, pair, arms, learners):
    eligible = all(pair) and pair[0].pre == pair[1].pre
    loc = windows(ctx.p, len(ctx.blocks))
    rules = {}
    if eligible:
        for name, k in (("center", 0), ("sham", 1)):
            rules[name] = {
                j: shift(pair[0].ratios[j], pair[1].ratios[j], "distractor" if k else "center")
                for j in loc["all"]
            }
    samples = []
    for side, (tail, task, state) in enumerate(zip(tails, tasks, pair)):
        if state is None or (not eligible and not learners):
            for result in arms.values():
                result.append(base[side])
            continue
        pos = position(ctx, tail, state.pre)

        def run(op, **kw):
            y, trace = decision(ctx, pos, state.pre, events, op, **kw)
            return finish(ctx, state.pre, y, task), trace

        fact, _ = run("baseline")
        if fact != base[side]:
            raise RuntimeError("Unedited natural call failed exact replay")
        x = feature(state, loc["far"])
        if eligible:
            full, teacher = run("full", rule=rules["center"])
            arms["full"].append(full)
            for op in ("direct", "private", "hybrid", "sham"):
                if op in arms:
                    arms[op].append(run(op, rule=rules["sham" if op == "sham" else "center"])[0])
            for op in ("replay", "replay110"):
                if op in arms:
                    arms[op].append(run(op, orig=state, guide=teacher)[0])
            if "bridge" in arms:
                d = sum(teacher.mlp[j].float() - state.mlp[j].float() for j in loc["far"])
                arms["bridge"].append(run("sum", update=d)[0])
                samples.append((x, d.cpu().flatten()))
        else:
            for name in arms.keys() - learners.keys():
                arms[name].append(base[side])
        for name, learner in learners.items():
            # Real greedy suffix on the original KV path, not a candidate ranking.
            update = learner.predict(x).to(ctx.device)
            arms[name].append(run("student", update=update)[0])
    return eligible, samples
