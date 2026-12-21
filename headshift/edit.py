"""Preserve the coefficient multiset. Control actual pre-addition write norms separately."""

from contextlib import ExitStack
from copy import copy
from collections import defaultdict
import torch
import torch.nn.functional as F
from pollution_intervene import hook
from discovery_carry import kv
from recovery.bridge import fixed
from recovery.intervene import (
    policy,
    observe,
    eligible,
    locations,
    forward,
    capture_route,
    replay_check,
)

RANDOM = tuple("perm" + str(i) for i in range(4))
KINDS = ("local", "plus", "minus", "within", "across") + RANDOM
MATCH = ("plus", "minus", "within", "across") + RANDOM
ARMS = KINDS + tuple("match_" + k for k in MATCH) + ("base",)
NATIVE = (
    "local",
    "plus",
    "minus",
    "within",
    "across",
    "match_plus",
    "match_minus",
    "base",
)
STAGES = {"smoke": (1, 1927101), "pilot": (64, 1927102), "validate": (192, 1927103)}


def index(heads, kvheads, kind):
    if heads % kvheads or heads <= kvheads or kvheads < 2:
        raise ValueError("Need at least two KV groups with at least two Q heads each")
    ids = torch.arange(heads)
    if kind == "local":
        return ids
    if kind in ("plus", "minus"):
        return ids.roll(1 if kind == "plus" else -1)
    groups = ids.view(kvheads, -1)
    if kind == "within":
        return groups.roll(1, 1).flatten()
    if kind == "across":
        return groups.roll(1, 0).flatten()
    if kind not in RANDOM:
        raise KeyError(kind)
    return ids[
        torch.randperm(
            heads, generator=torch.Generator().manual_seed(90477 + RANDOM.index(kind))
        )
    ]


def assign(rule, idx):
    return {j: d.index_select(1, idx.to(d.device)) for j, d in rule.items()}


def equalize(reference, other):
    # Use identical support. A missing direction cannot be assigned a positive dose.
    matched = {}
    valid = []
    for j, x in reference.items():
        r = x.float().norm()
        y = other[j].float()
        norm = y.norm()
        valid.append((r == 0) | (norm > 0))
        matched[j] = (y * (r / norm.clamp_min(1e-30))).to(x.dtype)
    return matched, bool(torch.stack(valid).all())


def measure(obs, rule=None, frozen=None, full=False, audit=False):
    """Reconstruct clean attention with an explicit query-head to KV-head mapping."""
    raw, err = {}, []
    with ExitStack() as stack:
        for j in locations(obs)["all"]:

            def save(mod, args, out, j=j):
                if j in raw:
                    return
                raw[j] = out[0].clone()
                if audit:
                    w = out[1]
                    v = kv(obs.ctx.cache, j)[1]
                    h, g = w.shape[1], v.shape[1]
                    ids = torch.arange(h, device=w.device) // (h // g)
                    # Explicit group indexing instead of the editing implementation's repeat_interleave.
                    heads = w.to(v.dtype) @ v.index_select(1, ids)
                    pred = F.linear(
                        heads.transpose(1, 2).flatten(2),
                        mod.o_proj.weight,
                        mod.o_proj.bias,
                    )
                    err.append(
                        (pred.float() - raw[j].float()).norm()
                        / raw[j].float().norm().clamp_min(1e-12)
                    )

            stack.enter_context(hook(obs.ctx.blocks[j].self_attn, save))
        if rule is not None:
            r, t = capture_route(obs, rule, full)
            delta = t["dx"]
        else:
            r = forward(obs, frozen=frozen, complete=full)
            delta = frozen
    if audit:
        r["reconstruction"] = torch.stack(err).tolist()
        if max(r["reconstruction"]) > 0.03:
            raise ValueError("Attention head reconstruction failed")
    r["dose"] = torch.stack([v.float().norm() for v in delta.values()]).tolist()
    r["realized"] = torch.stack(
        [((raw[j] + v).float() - raw[j].float()).norm() for j, v in delta.items()]
    ).tolist()
    return r, delta


def study(pair, full):
    rule = policy(pair)
    cfg = pair[0].ctx.model.config
    orders = {
        k: index(cfg.num_attention_heads, cfg.num_key_value_heads, k) for k in KINDS
    }
    routes = {k: assign(rule, idx) for k, idx in orders.items()}
    arms = defaultdict(list)
    wanted = NATIVE if full else ARMS
    for obs in pair:
        obs.position()
        base = forward(obs, complete=full)
        replay_check(obs, base, full)
        arms["base"].append(base)
        for name, route in routes.items():
            if name not in wanted:
                continue
            r, dx = measure(obs, rule=route, full=full, audit=name == "local")
            arms[name].append(r)
            if name == "local":
                reference = dx
            if name in ("local", "plus"):
                probe = forward(obs, frozen=dx, complete=full)
                if any(probe[k] != r[k] for k in probe):
                    raise ValueError("Frozen local delta replay mismatch")
            if "match_" + name in wanted:
                delta, valid = equalize(reference, dx)
                matched, _ = measure(obs, frozen=delta, full=full)
                matched["valid"] = valid
                arms["match_" + name].append(matched)
    return dict(
        arms=arms, coefficients=torch.stack(list(rule.values())).flatten(1).tolist()
    )


def evaluate(ctx, sections, p):
    result = []
    for prefixes, bundles in sections.items():
        if ctx is not None:
            plain = copy(ctx)
            for c, prefix, rows in zip((ctx, plain), prefixes, bundles[0]):
                c.start(rows[0][1], len(prefix))
        for native, shared in bundles:
            row = dict(
                meta=native[0][0],
                signature=[
                    [x[0][k] for k in ("semantic", "gold", "foil", "history")]
                    + [shared[j][0]["rendered"]]
                    for j, x in enumerate(native)
                ],
            )
            if ctx is not None:
                ab = observe(ctx, native, p)
                row.update(base=[x.r for x in ab], eligible=eligible(ab))
                if row["eligible"]:
                    row["native"] = study(ab, True)
                pre = shared[0][0]["fixed"]
                if pre != shared[1][0]["fixed"]:
                    raise ValueError("Prefix mismatch")
                for k, c, rows in (("N", ctx, native), ("S", plain, shared)):
                    row[k] = study(fixed(c, rows, p, pre), False)
            result.append(row)
    return result
