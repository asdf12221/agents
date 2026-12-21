"""Replay corrected writes in a complete 2^3 factorial with late MLP held corrected."""

from contextlib import ExitStack
from collections import defaultdict
import torch
from pollution_intervene import hook
from recovery.intervene import (
    locations,
    pack,
    forward,
    replay_check,
    policy,
    capture_route,
    random_like,
)
from .basis import group, project, orthogonal, readout
from .plan import BITS, ADAPT


def capture(obs, rule):
    # Registered before the edit hook: record the attention output before its explicit delta.
    native = {}
    with ExitStack() as stack:
        for j in locations(obs)["all"]:

            def save(mod, args, out, j=j):
                if j not in native:
                    native[j] = out[0].clone()

            stack.enter_context(hook(obs.ctx.blocks[j].self_attn, save))
        result, trace = capture_route(obs, rule, True)
    trace["attn"] = {j: t + trace["dx"][j] for j, t in native.items()}
    return result, trace


def adaptive(obs, rule, changes):
    # A fixed decrement, with later activations recomputed. Never edit suffix tokens.
    seen = {}
    with ExitStack() as stack:
        for j, d in changes.items():

            def subtract(mod, args, out, j=j, d=d):
                if j not in seen:
                    value = (out.float() - d).to(out.dtype)
                    seen[j] = (value.float() - out.float()).norm()
                    return value

            stack.enter_context(hook(obs.ctx.blocks[j].mlp, subtract))
        result = forward(obs, direction=rule, complete=True)
    if set(seen) != set(changes):
        raise ValueError("Incomplete adaptive intervention")
    result["dose"] = torch.stack(list(seen.values())).tolist()
    return result


def split(obs, twin, trace, bases):
    """Each edit starts from the same cached factual or corrected donor trajectory."""
    edits = defaultdict(dict)
    changes = defaultdict(dict)
    read = torch.as_tensor(readout(obs.ctx), device=obs.mlp[next(iter(obs.mlp))].device)
    digit = torch.linalg.qr(read.T, mode="reduced").Q.T
    stats = []
    for index, j in enumerate(locations(obs)["far"]):
        w = obs.mlp[j].float()
        d = (w - twin.mlp[j].float()) / 2
        u = trace["mlp"][j].float() - w
        info = {"layer": w.new_tensor(j), "natural": d.norm(), "edit": u.norm()}
        for k, mat in bases.items():
            b = mat[index]
            pd, pu = project(d, b), project(u, b)
            changes["nat_" + k][j] = pd
            changes["art_" + k][j] = pu
            edits["natural_" + k][j] = w - pd
            edits["remove_" + k][j] = w + u - pu
            edits["keep_" + k][j] = w + pu
            info[k + "_nat"] = pd.norm()
            info[k + "_edit"] = pu.norm()
            if k == "recovery":
                # Both requests share the same antisymmetric natural null.
                rand = random_like(
                    torch.ones_like(w), (obs.r["history"], obs.r["schema"], j, "nat")
                )
                sign = 1 if obs.r["q"] * obs.r["o"] == 1 else -1
                exclude = torch.cat((b, digit))
                nd = orthogonal(pd, exclude, rand) * sign
                nu = orthogonal(
                    pu,
                    exclude,
                    random_like(torch.ones_like(w), (obs.r["semantic"], j, "edit")),
                )
                changes["nat_orth"][j] = nd
                changes["art_orth"][j] = nu
                edits["natural_orth"][j] = w - nd
                edits["remove_orth"][j] = w + u - nu
                edits["keep_orth"][j] = w + nu
                edits["erase"][j] = w - d
                edits["lock"][j] = w
                info["cos"] = (pd * pu).sum() / (pd.norm() * pu.norm()).clamp_min(1e-20)
        for name, values in edits.items():
            values[j] = values[j].to(obs.mlp[j].dtype)
            origin = trace["mlp"][j] if name.startswith("remove") else obs.mlp[j]
            info["realized_" + name] = (values[j].float() - origin.float()).norm()
        stats.append(info)
    names = list(stats[0])
    values = torch.stack([torch.stack([r[k] for k in names]) for r in stats]).tolist()
    return edits, changes, [dict(zip(names, row)) for row in values]


def writes(pair, bases):
    record = pack(pair)
    arms = defaultdict(list)
    record["arms"] = arms
    if not record["eligible"]:
        return record
    record.update(group(pair), projection=[], route_dose=[])
    rule = policy(pair)
    for obs, twin in (pair, pair[::-1]):
        obs.position()
        loc = locations(obs)

        def run(name, **kw):
            r = forward(obs, complete=True, **kw)
            arms[name].append(r)
            return r

        clean = forward(obs, fixed_attn=obs.attn, fixed_mlp=obs.mlp, complete=True)
        replay_check(obs, clean, True)
        center, trace = capture(obs, rule)
        record["route_dose"].append(center.pop("dose"))
        arms["center"].append(center)
        for a, b, c in BITS:
            attn = {
                j: (
                    trace["attn"] if (a if j in loc["near"] else c) == "1" else obs.attn
                )[j]
                for j in loc["all"]
            }
            mlp = {
                j: (trace["mlp"] if j in loc["far"] or b == "1" else obs.mlp)[j]
                for j in loc["all"]
            }
            r = run("add" + a + b + c, fixed_attn=attn, fixed_mlp=mlp)
            if a + b + c == "111" and r != center:
                raise ValueError("Full replay failed to reconstruct center")
        run(
            "no_far",
            fixed_attn=trace["attn"],
            fixed_mlp={
                j: (obs.mlp if j in loc["far"] else trace["mlp"])[j] for j in loc["all"]
            },
        )
        for site in ("near", "far"):
            run(
                "lock_" + site,
                direction=rule,
                fixed_mlp={j: obs.mlp[j] for j in loc[site]},
            )
        if bases:
            edits, changes, stats = split(obs, twin, trace, bases)
            record["projection"].append(stats)
            for name in ADAPT:
                arms[name].append(
                    adaptive(
                        obs, rule if name.startswith("art_") else None, changes[name]
                    )
                )
            for name, values in edits.items():
                if name.startswith("keep") or name.startswith("remove"):
                    run(name, fixed_attn=obs.attn, fixed_mlp={**obs.mlp, **values})
                else:
                    run(name, fixed_mlp=values)
            for name, label in (
                ("remove_recovery", "live_remove"),
                ("remove_orth", "live_orth"),
            ):
                run(label, direction=rule, fixed_mlp=edits[name])
    return record
