"""Factorial demand/order experiments with matched post-projection doses."""

import torch
import torch.nn.functional as F
from competition.natural import contrasts, aligned
from recovery.intervene import locations, random_like, forward, replay_check
from retention.observe import score, complete
from pollution_intervene import hook
from contextlib import ExitStack
from .design import CELLS
from .common import native, forced, run_pairs, flatten, dose_gap, gap

LAYOUTS = ("wide", "back")
KINDS = ("S", "M", "Sn", "Mn", "So", "Mo", "Sr", "Mr", "Sv", "Mv", "Sd", "Md")
FACTORS = ("pp", "pm", "mp", "mm")
ARMS = tuple(k + "_" + s for k in KINDS for s in ("plus", "minus")) + FACTORS
FIXED = ()
GUARDS = {"matched_gap": 0.10, "max_leak": 0.03}
PRIMARY = ("select_B", "select_abs", "Sadj_net", "Madj_net")
FOCUS = PRIMARY + (
    "matched_gap",
    "max_leak",
    "cosine",
    "orth_select_B",
    "orth_select_abs",
    "So_net",
    "Mo_net",
    "Sr_net",
    "Mr_net",
    "Sv_net",
    "Mv_net",
    "Sd_net",
    "Md_net",
    "S_plus_net",
    "M_minus_net",
    "S_plus_harm",
    "M_minus_harm",
    "S_only",
    "M_only",
    "shared",
    "interaction",
    "combined_net",
    "joint_closure",
    "S_closure",
    "M_closure",
    "layout_loss",
    "S_extra_rescue",
    "M_extra_rescue",
    "S_extra_harm",
    "M_extra_harm",
)


def unit(x):
    return F.normalize(x.float(), dim=-1, eps=1e-20)


def remove(x, v):
    u = unit(v)
    return x - (x * u).sum(-1, keepdim=True) * u


def axis(obs):
    model = obs.ctx.model
    a, b = model.get_output_embeddings().weight[list(obs.pair)].float()
    return unit((a - b) * model.model.norm.weight.float())


def bank(pair, rev, swap, reverse_swap, donor, reverse_donor):
    local = contrasts(pair, rev)
    mapped = contrasts(swap, reverse_swap)
    foreign = contrasts(donor, reverse_donor)
    obs = pair[0]
    u = axis(obs)
    v = unit(remove(axis(donor[0]), u))
    layers = locations(obs)["far"]
    values = {k: {} for k in KINDS}
    diag = []
    for j in layers:
        s, m = local["s"][j], local["m"][j]
        so, mo = remove(s, u), remove(m, u)
        pool = dict(
            S=s,
            M=m,
            So=so,
            Mo=mo,
            Sr=remove(so, mo),
            Mr=remove(mo, so),
            Sv=remove(mapped["s"][j], u),
            Mv=remove(mapped["m"][j], u),
            Sd=remove(remove(foreign["s"][j], u), v),
            Md=remove(remove(foreign["m"][j], u), v),
        )
        for k in "SM":
            pool[k + "n"] = random_like(pool[k], (obs.r["semantic"], j, "matched", k))
        radius = torch.minimum(s.norm(), m.norm()) * 0.5
        support = torch.stack([x.norm() for x in pool.values()]).min()
        for k, x in pool.items():
            values[k][j] = unit(x) * radius
        diag.append(
            torch.stack(
                [
                    radius,
                    support,
                    (unit(s) * unit(m)).sum(),
                    (unit(so) * unit(mo)).sum(),
                    so.norm() / s.norm().clamp_min(1e-12),
                    mo.norm() / m.norm().clamp_min(1e-12),
                ]
            )
        )
    stats = torch.stack(diag)
    info = dict(
        zip(
            (
                "radius",
                "min_norm",
                "cosine",
                "projected_cosine",
                "retained_S",
                "retained_M",
            ),
            stats.mean(0).tolist(),
        )
    )
    info["supported"] = int(bool((stats[:, :2] > 1e-8).all()))
    info["per_layer"] = stats.tolist()
    return values, info


def apply(obs, changes):
    actual = []
    u = axis(obs)
    with ExitStack() as stack:
        for j, dx in changes.items():

            def patch(module, args, out, dx=dx):
                new = (out.float() + dx).to(out.dtype)
                real = new.float() - out.float()
                actual.append(torch.stack([real.norm(), (unit(real) * u).sum().abs()]))
                return new

            stack.enter_context(hook(obs.ctx.blocks[j].mlp, patch))
        y = obs.step(output_attentions=True).logits[0, -1]
    r = score(obs.ctx, y, obs.pair)
    r["first"] = r["choice"]
    r.update(complete(obs.ctx, obs.task, obs.pre, y))
    r["dose"], r["leak"] = torch.stack(actual).T.tolist()
    return r


def edit(pair, values):
    def one(obs, side):
        replay_check(obs, forward(obs, complete=True), True)
        out = {}
        sign = 1 - 2 * side
        for k in KINDS:
            for s, c in [("plus", 1), ("minus", -1)]:
                coeff = c * (sign if k.startswith("S") else 1)
                out[k + "_" + s] = apply(
                    obs, {j: coeff * v for j, v in values[k].items()}
                )
        for xy in FACTORS:
            a, b = [1 if ch == "p" else -1 for ch in xy]
            out[xy] = apply(
                obs,
                {j: sign * a * x + b * values["M"][j] for j, x in values["S"].items()},
            )
        return out

    return run_pairs(pair, one)


def evaluate(ctx, prepared, p):
    cut, data, dcut, donors = prepared
    out = []
    for loc in LAYOUTS:
        for schema, v, o in CELLS:
            if o < 0:
                continue
            keys = [(loc, schema, v, u) for u in (1, -1)]
            entries = [native(ctx, data[k], cut, p, donors[k]) for k in keys]
            out.extend(r for r, _ in entries)
            if ctx is None:
                continue
            ok = aligned(entries[0][1], entries[1][1])
            for r, _ in entries:
                r["diag"]["aligned"] = int(ok)
            if not ok:
                continue
            pre = entries[0][1][0].pre
            swap = [forced(ctx, data[loc, schema, -v, u], cut, p, pre) for u in (1, -1)]
            foreign = [forced(ctx, donors[k], dcut, p, pre) for k in keys]
            for i, (r, pair) in enumerate(entries):
                if tuple(pair[0].pair) != tuple(reversed(swap[i][0].pair)) or set(
                    pair[0].pair
                ) & set(foreign[i][0].pair):
                    raise ValueError("Invalid counterfactual answer controls")
                values, info = bank(
                    pair,
                    entries[1 - i][1],
                    swap[i],
                    swap[1 - i],
                    foreign[i],
                    foreign[1 - i],
                )
                r["geometry"] = info.pop("per_layer")
                r["diag"].update(info)
                if info["supported"]:
                    ctx.start(data[keys[i]][0][1], cut)
                    r["arms"] = edit(pair, values)
    return out


def metrics(row):
    z = flatten(row, ARMS)
    a = row["arms"]
    for k in KINDS:
        if k.endswith("n"):
            continue
        # Orient effects toward S+ and M-. Subtract the corresponding matched noise slope.
        up, down = ("plus", "minus") if k[0] == "S" else ("minus", "plus")
        noise = k[0] + "n_"
        gap(
            z,
            k + "adj" if len(k) == 1 else k,
            k + "_" + up,
            k + "_" + down,
            noise + up,
            noise + down,
            ("B", "R", "absR", "net", "C", "top", "pref"),
        )
    z["interaction"] = z["pp_net"] - z["pm_net"] - z["mp_net"] + z["mm_net"]
    z["combined_net"] = z["pm_net"]
    s, m = z["S_plus_rescue"], z["M_minus_rescue"]
    z.update(shared=s * m, S_only=s * (1 - m), M_only=m * (1 - s))
    for k, benefit, harm, noise1, noise2 in [
        ("S", "S_plus", "S_minus", "Sn_plus", "Sn_minus"),
        ("M", "M_minus", "M_plus", "Mn_minus", "Mn_plus"),
    ]:
        z[k + "_extra_rescue"] = z[benefit + "_rescue"] - z[noise1 + "_rescue"]
        z[k + "_extra_harm"] = z[harm + "_harm"] - z[noise2 + "_harm"]
    if a:
        z["matched_gap"] = max(
            dose_gap(a["S_plus"], a[k]) for k in a if k not in FACTORS
        )
        z["max_leak"] = max(
            max(x["leak"])
            for k in a
            if k[:2] in ("So", "Mo", "Sr", "Mr", "Sv", "Mv", "Sd", "Md")
            for x in a[k]
        )
        for tag, s, m in [
            ("", "Sadj", "Madj"),
            ("orth_", "So", "Mo"),
            ("unique_", "Sr", "Mr"),
            ("donor_", "Sd", "Md"),
        ]:
            # S should increase B more. M should decrease |R| more.
            for f in ("B", "absR"):
                z[tag + "select_" + f.replace("absR", "abs")] = (
                    z[s + "_" + f] - z[m + "_" + f]
                )
    return z


def combine(table):
    for k in CELLS:
        w, b = (table[(loc, *k)] for loc in LAYOUTS)
        w["layout_loss"] = w["actual"] - b["actual"]
        for tag, arm in [("joint", "pm"), ("S", "S_plus"), ("M", "M_minus")]:
            w[tag + "_closure"] = b[arm + "_net"] - w[arm + "_net"]
            w[tag + "_back_net"] = b[arm + "_net"]
