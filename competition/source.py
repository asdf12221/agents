"""Keep order, text, values, masks and prefix constant during cached-key phase edits."""

from collections import defaultdict
from pollution_intervene import phase_swap
from recovery.intervene import observe, eligible, locations, replay_check
from retention.observe import score, complete
from .design import signature

ARMS = ("align", "swap", "other_align", "other_swap", "near_swap", "all_swap")


def phase(obs, site, other, amount):
    # phase_swap uses actual inv_freq; only static, full-dimension RoPE is supported.
    config = obs.ctx.model.config
    scaling = getattr(config, "rope_scaling", None) or {}
    if scaling.get("rope_type", scaling.get("type", "default")) not in (
        "default",
        "llama3",
        "linear",
    ):
        raise ValueError("Dynamic or untested RoPE scaling")
    with phase_swap(obs.ctx, obs.events[int(other)], locations(obs)[site], amount):
        y = obs.step(output_attentions=True).logits[0, -1]
    r = score(obs.ctx, y, obs.pair)
    r["first"] = r["choice"]
    r.update(complete(obs.ctx, obs.task, obs.pre, y))
    return r


def interventions(pair):
    table = defaultdict(list)
    for obs in pair:
        obs.position()
        replay_check(obs, phase(obs, "all", False, 0.0), True)
        for name in ARMS:
            block = name.split("_")[0] if name in ("near_swap", "all_swap") else "far"
            table[name].append(
                phase(
                    obs,
                    block,
                    name.startswith("other"),
                    0.5 if "align" in name else 1.0,
                )
            )
        replay_check(
            obs, obs.outcome(obs.step(output_attentions=True).logits[0, -1]), True
        )
    return table


def evaluate(ctx, cut, items, p):
    result = []
    for (layout, k), ab in items.items():
        row = dict(meta=ab[0][0], signature=signature(ab))
        if ctx is not None:
            ctx.start(ab[0][1], cut)
            pair = observe(ctx, ab, p)
            ok = eligible(pair)
            row.update(
                base=[x.r for x in pair],
                eligible=ok,
                arms=interventions(pair) if ok and layout == "wide" else {},
            )
        result.append(row)
    return result
