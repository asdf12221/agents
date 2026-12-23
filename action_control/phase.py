"""Selector sensitivity versus local phase sensitivity. The policy sees no answers."""

import math
import torch

from .intervene import decision, finish, position, prompt
from binding_screen import prefix


def js(a, b):
    # Inputs are full-vocabulary log probabilities of the next token.
    mid = torch.logaddexp(a, b) - math.log(2)
    return 0.5 * ((a.exp() * (a - mid)).sum() + (b.exp() * (b - mid)).sum()).clamp_min(0)


def select(logps, step, eps):
    """Symmetric in both requests. No gold, target order label or decode outcome."""
    stats = {}
    for d in (0, -step, step):
        req = float(js(*logps[d]))
        sens = float(sum(js(x, y) for x, y in zip(logps[d - eps], logps[d + eps])) / 2)
        stats[d] = dict(request=req, position=sens, risk=sens / (req + 1e-6),
                        utility=req - sens)
        if not all(map(math.isfinite, stats[d].values())):
            raise ValueError("Non-finite phase diagnostic")
    # First tie goes to zero. Abstain if moving would weaken the request response.
    choice = max((d for d in stats if stats[d]["request"] >= stats[0]["request"]),
                 key=lambda d: stats[d]["utility"])
    if stats[choice]["utility"] - stats[0]["utility"] < 1e-4:
        choice = 0
    return choice, {str(d): v for d, v in stats.items()}


def evaluate(ctx, tails, events, tasks, base, pair, step, eps):
    # Identical artificial prefix only for probes, never used for the scored call.
    probe = prefix(ctx.tok, "code", False)
    logps = {}
    for d in (0, -step, step):
        for off in (d - eps, d, d + eps):
            vals = []
            for tail in tails:
                prompt(ctx, tail, events, off)
                logits = ctx.forward(probe, ctx.cache.get_seq_length()).logits[0, -1]
                vals.append(logits.float().log_softmax(-1))
            logps[off] = vals
    choice, stats = select(logps, step, eps)
    results = {}
    for sign, name in ((-1, "phase_neg"), (1, "phase_pos")):
        results[name] = [finish(ctx, [], prompt(ctx, t, events, sign * step), case)
                         for t, case in zip(tails, tasks)]
    results["adaptive"] = {0: list(base), -step: results["phase_neg"],
                           step: results["phase_pos"]}[choice]
    results["phase_reverse"] = {0: list(base), step: results["phase_neg"],
                                -step: results["phase_pos"]}[choice]
    results["phase_other"], results["phase_digit"] = [], []
    for s, (tail, case) in enumerate(zip(tails, tasks)):
        if choice:
            other = prompt(ctx, tail, events[2:], choice)
            results["phase_other"].append(finish(ctx, [], other, case))
        else:
            results["phase_other"].append(base[s])
        if choice and pair[s]:
            pre = pair[s].pre
            pos = position(ctx, tail, pre)
            y, _ = decision(ctx, pos, pre, events, "digit", offset=choice)
            results["phase_digit"].append(finish(ctx, pre, y, case))
        else:
            results["phase_digit"].append(base[s])
    return results, dict(offset=choice, probes=stats)
