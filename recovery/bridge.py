"""Interchange serialization, realized prefix, per-head corrections and attention writes."""

from copy import copy
import torch
from binding_screen import decode
from design import digest
from .intervene import (
    observe,
    eligible,
    pack,
    forward,
    replay_check,
    capture_route,
    policy,
    locations,
)
from .plan import CELLS, FIXED, DONORS


def fixed(ctx, rows, p, pre):
    # The same prompt/prefix bulk schedule for every cell. Share only the prefix cache.
    local = copy(ctx)
    local.args = copy(ctx.args)
    local.args.protocol = "shared"
    crossed = []
    for m, ids, events, pair, task in rows:
        txt = decode(ctx.tok, ids + pre)
        if txt != decode(ctx.tok, ids) + decode(ctx.tok, pre):
            raise ValueError("Prefix boundary changed")
        for t, field in zip(pair, ("gold", "foil")):
            if decode(ctx.tok, ids + pre + [t]) != txt + m[field]:
                raise ValueError("Candidate not aligned with the forced prefix")
        crossed.append((dict(m, fixed=pre), ids, events, pair, task))
    return observe(local, crossed, p)


def vectors(table):
    return torch.stack(list(table.values())).flatten(1)


def bridge(ctx, plain, native_rows, plain_rows, p):
    natural = observe(ctx, native_rows, p)
    result = pack(natural)
    canonical = plain_rows[0][0]["fixed"]
    if canonical != plain_rows[1][0]["fixed"]:
        raise ValueError("Unequal canonical prefix")
    valid = eligible(natural)
    cells = {}
    if valid:
        pre = natural[0].pre
        result["same_prefix"] = pre == canonical
        result["prefix_text"] = decode(ctx.tok, pre)
        result["schedule"] = []
        for x in natural:
            x.position()
            result["schedule"].append(forward(x, direction=policy(natural)))
    for cell in CELLS if valid else FIXED:
        context, rows = (ctx, native_rows) if cell[0] == "N" else (plain, plain_rows)
        cells[cell] = fixed(context, rows, p, canonical if cell[1] == "F" else pre)
    policies = {k: policy(v) for k, v in cells.items()}
    result["corrections"] = {k: vectors(t).tolist() for k, t in policies.items()}
    result["cells"] = {}
    if valid:
        result["donor_norms"] = {d: [] for d in DONORS}
    for i in (0, 1):
        donors = {}
        if valid:
            for k in DONORS:
                obs = cells[k][i]
                obs.position()
                corrected, cache = capture_route(obs, policies[k])
                result["donor_norms"][k].append(corrected["dose"])
                donors[k] = cache["dx"]
        for k, pair in cells.items():
            obs = pair[i]
            obs.position()
            clamp = {j: obs.mlp[j] for j in locations(obs)["far"]}
            record = result["cells"].setdefault(k, {})

            def run(name, **kw):
                item = forward(obs, **kw)
                record.setdefault(name, []).append(item)
                return item

            base = run("base")
            replay_check(obs, base)
            replay_check(obs, forward(obs, fixed_mlp=clamp))
            local = run("local", direction=policies[k])
            run("local_lock", direction=policies[k], fixed_mlp=clamp)
            run("reverse", direction={j: -d for j, d in policies[k].items()})
            run("distractor", direction=policy(pair, "distractor"), other=True)
            for d, writes in donors.items():
                direct = run(d + "_route", direction=policies[d])
                frozen = run(d + "_frozen", frozen=writes)
                run(d + "_lock", direction=policies[d], fixed_mlp=clamp)
                if d == k and (local != direct or direct != frozen):
                    raise ValueError("Self-transfer did not reproduce the intervention")
    if valid:
        if result["same_prefix"] and any(
            result["cells"][a] != result["cells"][b] for a, b in (("NN", "NF"), ("SN", "SF"))
        ):
            raise ValueError("Identical prefixes gave unequal measurements")
    result["fixed_sha"] = digest(canonical)
    return result
