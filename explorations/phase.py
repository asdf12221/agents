"""Within-family K-phase counterfactuals. Coordinates always follow physical order."""

import torch
from pollution_intervene import phase_swap
from pollution_run import behavior as generate
from explorations.metrics import avg, behavior, changes

PRIMARY = {"phase": "d0/s1_minus_s2/net_swap", "matrix": "d0/mean/raw_D"}
BASIC = {"swap": (1.0, 0.0), "align": (0.5, 0.5)}
MATRIX = {
    **BASIC,
    "ee": (0.0, 0.0),
    "ll": (1.0, 1.0),
    "ea": (0.0, 1 / 3),
    "eb": (0.0, 2 / 3),
    "la": (1.0, 1 / 3),
    "lb": (1.0, 2 / 3),
    "quarter": (0.25, 0.75),
    "three_quarters": (0.75, 0.25),
}


def move(ctx, spans, coords):
    # phase_swap rotates each token toward its counterpart. The second
    # segment starts at 1, so a destination b means a fraction 1-b.
    early, late = sorted(spans, key=lambda e: e[0])
    a, b = coords
    delta = late[0] - early[0]
    if delta <= 0 or len(early) != len(late) or any(y - x != delta for x, y in zip(early, late)):
        raise ValueError("The two events must be translations")
    if a != b and abs(a - b) * delta <= early[-1] - early[0]:
        raise ValueError("Noncoincident phase control overlaps. Increase gap.")
    fractions = torch.tensor(
        [a] * len(early) + [1 - b] * len(late), device=ctx.device, dtype=torch.float32
    )[:, None]
    return phase_swap(ctx, [early, late], range(len(ctx.blocks)), fractions)


def collect(ctx, row):
    meta, ids, events, pair, _ = row
    cfg = ctx.model.config
    if (
        getattr(cfg, "rope_scaling", None)
        or getattr(cfg, "use_sliding_window", False)
        or "sliding_attention" in (getattr(cfg, "layer_types", None) or [])
    ):
        raise ValueError("Requires unscaled full attention RoPE")
    full = meta["mode"] == "phase"
    seq = ids[ctx.cut :] + ctx.code

    def logits():
        y = ctx.forward(seq).logits[0, -1].float()
        return float(y[pair[0]] - y[pair[1]]), y.log_softmax(-1)

    base, ref = logits()
    result = generate(ctx, row) if full else dict(meta, margin=base)
    if abs(result["margin"] - base) > 1e-4:
        raise ValueError("Baseline drift")
    with move(ctx, events[:2], (0.0, 1.0)):
        if abs(logits()[0] - base) > 1e-4:
            raise ValueError("Sham changed baseline")
    result["edits"] = {}
    for kind, spans in (("target", events[:2]), ("other", events[2:])):
        for name, coords in (BASIC if full else MATRIX).items():
            with move(ctx, spans, coords):
                m, lp = logits()
                rec = dict(margin=m, kl=float((ref.exp() * (ref - lp)).sum()))
                if full:
                    pred = ctx.generate(ids[ctx.cut :], row[-1])
                    rec.update(
                        choice=pred["choice"], tokens=pred["tokens"], emitted=pred["emitted"]
                    )
                result["edits"][kind + "_" + name] = rec
    if abs(logits()[0] - base) > 1e-4:
        raise ValueError("Cache restoration changed baseline")
    return result


def metrics(rows):
    full = rows[0]["mode"] == "phase"
    result = {}
    if full:
        result.update({"base/" + k: v for k, v in behavior(rows).items()})
    for kind in ("target", "other"):
        shifts = {}
        for name in BASIC if full else MATRIX:
            key = kind + "_" + name
            condition = [dict(r, **r["edits"][key]) for r in rows]
            shift = avg(rows, lambda r: r["q"] * r["o"] * (r["edits"][key]["margin"] - r["margin"]))
            shifts[name] = shift
            result[key + "/shift"] = shift
            result[key + "/kl"] = avg(condition, lambda z: z["kl"])
            if full:
                out = behavior(condition)
                out.update(changes(rows, condition))
                result.update({key + "/" + k: v for k, v in out.items()})
        result[kind + "_D"] = shifts["align"] - 0.5 * shifts["swap"]
        if not full:
            # Every shift is relative to EL. Its own shift is zero.
            result[kind + "_I"] = shifts["ee"] + shifts["ll"] - shifts["swap"]
            result[kind + "_diagonal"] = shifts["ee"] - shifts["ll"]
            result[kind + "_disjoint_I"] = shifts["ea"] + shifts["lb"] - shifts["eb"] - shifts["la"]
            result[kind + "_mirror"] = shifts["quarter"] + shifts["three_quarters"] - shifts["swap"]
    for name in ("swap", "align"):
        result["net_" + name] = (
            result["target_" + name + "/shift"] - result["other_" + name + "/shift"]
        )
        if full:
            for k in ("B", "both", "correct", "changed"):
                result["net_" + name + "/" + k] = (
                    result["target_" + name + "/" + k] - result["other_" + name + "/" + k]
                )
    for k in ("D",) if full else ("D", "I", "diagonal", "disjoint_I", "mirror"):
        result["raw_" + k] = result["target_" + k]
        result["net_" + k] = result["target_" + k] - result["other_" + k]
    return result
