"""Fixed assistant prefix. Cross sign, allocation and dose, then actual residual writes."""

import torch
from recovery.bridge import fixed, vectors
from recovery.intervene import locations, policy, forward, replay_check, capture_route
from .plan import BITS


def unit(x, backup):
    n = x.norm()
    return torch.where(
        n > 0, x / n.clamp_min(1e-30), backup / backup.norm().clamp_min(1e-30)
    )


def mix(a, b, bits):
    # An exact donor endpoint even when one event has zero mass.
    if bits == "000":
        return a
    if bits == "111":
        return b

    def choose(k):
        return (a, b) if bits[k] == "0" else (b, a)

    s, fallback = choose(0)
    sign = torch.where(s == 0, fallback.sign(), s.sign())
    h, g = choose(1)
    d, _ = choose(2)
    return sign * unit(h.abs(), g.abs()) * d.norm()


def cross(x, y, code):
    if code == "00":
        return x
    if code == "11":
        return y
    a, b = (x, y) if code == "01" else (y, x)
    return (unit(a.float(), b.float()) * b.float().norm()).to(a.dtype)


def reversal(ctx, plain, native, shared, p):
    pre = shared[0][0]["fixed"]
    if pre != shared[1][0]["fixed"]:
        raise ValueError("Unequal prefix")
    # A balanced fixed-prefix estimand, even if spontaneous generation has no valid tag.
    receivers = [fixed(c, rows, p, pre) for c, rows in ((ctx, native), (plain, shared))]
    n, s = map(policy, receivers)
    rules = {"route" + bits: {j: mix(n[j], s[j], bits) for j in n} for bits in BITS}
    for k, rule in (("000", n), ("111", s)):
        rules["neg" + k] = {j: -v for j, v in rule.items()}
        rules["half" + k] = {j: v * 0.5 for j, v in rule.items()}
        rules["shuffle" + k] = {j: v.roll(1, dims=1) for j, v in rule.items()}
    record = {
        "prefix": pre,
        "correction": [vectors(t).tolist() for t in (n, s)],
        "cells": {},
        "diagnostics": {},
    }
    for label, pair in zip(("N", "S"), receivers):
        log = record["cells"][label] = {}
        details = record["diagnostics"][label] = []
        for obs in pair:
            obs.position()
            locked = {j: obs.mlp[j] for j in locations(obs)["far"]}

            def run(name, **kw):
                r = forward(obs, **kw)
                log.setdefault(name, []).append(r)
                return r

            replay_check(obs, run("base"))
            replay_check(obs, forward(obs, fixed_mlp=locked))
            donors = []
            info = {}
            for name, d in rules.items():
                result, t = capture_route(obs, d)
                info[name] = result.pop("dose")
                log.setdefault(name, []).append(result)
                if name in ("route000", "route111"):
                    donors.append(t["dx"])
                if name.startswith("route"):
                    run("lock" + name[-3:], direction=d, fixed_mlp=locked)
            x, y = donors
            for bits in ("00", "01", "10", "11"):
                v = {j: cross(x[j], y[j], bits) for j in x}
                r = run("vec" + bits, frozen=v)
                if bits[0] == bits[1] and r != log["route" + bits + bits[0]][-1]:
                    raise ValueError("Exact attention delta replay failed")
            # Hold the same zero mask on both arms, ruling out gains from donor-only layers.
            masked = [(x[j].float().norm() * y[j].float().norm() > 0) for j in x]
            info["common_layers"] = torch.stack(masked).tolist()
            for tag, d in zip(("N", "S"), donors):
                run("zero" + tag, frozen={j: d[j] * m for j, m in zip(x, masked)})
            info["cos"] = torch.stack(
                [
                    (
                        unit(x[j].float(), torch.zeros_like(x[j]))
                        * unit(y[j].float(), torch.zeros_like(y[j]))
                    ).sum()
                    for j in x
                ]
            ).tolist()
            details.append(info)
    return record
