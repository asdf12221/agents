"""Signed evidence access before the midpoint, factorial downstream clamps after it."""

from contextlib import ExitStack
import torch
from discovery_carry import kv
from pollution_intervene import hook
from retention.edit import delta
from retention.observe import score, complete
from recovery.intervene import locations, random_like, replay_check
from .common import native, run_pairs, flatten, dose_gap, gap
from .design import CELLS

LAYOUTS = ("wide",)
TAGS = (
    "push",
    "half",
    "noise",
    "other",
    "lockM",
    "lockA",
    "lockBoth",
    "noiseLockM",
    "whole",
    "axis",
    "orth",
    "orthNull",
)
ARMS = tuple(k + "_" + s for k in TAGS for s in ("late", "early"))
FIXED = ()
GUARDS = {"gain_gap": 0.10}
PRIMARY = ("first_late", "first_early", "mlp_excess", "mediated")
FOCUS = PRIMARY + (
    "attn_excess",
    "half_m",
    "target_minus_other_m",
    "mlp_late",
    "mlp_early",
    "push_late_net",
    "push_early_net",
    "mediated_net",
    "gain_gap",
    "late_flip",
    "early_flip",
    "first_lens",
    "nonlinear",
    "mlp_minus_first",
    "axis_m",
    "orth_m",
    "orth_specific",
    "split_error",
    "orth_mid",
    "direct_remainder",
)


def intervene(
    obs,
    odds=0,
    other=False,
    frozen=None,
    lock="",
    reference=None,
    mid=None,
    save_mid=None,
):
    """The residual at entry to far is measured before any clamp. Only edit one token."""
    ctx = obs.ctx
    loc = locations(obs)
    sent, writes, states = {}, {}, {}
    with ExitStack() as stack:
        if mid is not None:

            def replace(mod, args):
                state = args[0]
                if state.shape[:2] != (1, 1):
                    raise ValueError("Expected the digit query only")
                new = mid.view_as(state).to(state.dtype)
                sent[-1] = new.float() - state.float()
                return (new, *args[1:])

            stack.callback(
                ctx.blocks[loc["far"][0]].register_forward_pre_hook(replace).remove
            )

        def capture(key):
            def save(mod, args):
                states[key] = args[0][0, -1].float().clone()

            return save

        stack.callback(
            ctx.blocks[loc["far"][0]].register_forward_pre_hook(capture("mid")).remove
        )
        stack.callback(
            ctx.model.model.norm.register_forward_pre_hook(capture("final")).remove
        )
        for j in loc["near"]:

            def steer(mod, args, out, j=j):
                if frozen is None:
                    if not odds:
                        return
                    dx = delta(
                        mod,
                        out[1],
                        kv(ctx.cache, j)[1],
                        obs.events[int(other)],
                        torch.full_like(obs.odds[j][0], odds),
                    )
                else:
                    dx = frozen[j]
                new = (out[0].float() + dx.float()).to(out[0].dtype)
                sent[j] = (new.float() - out[0].float()).clone()
                return (new, *out[1:])

            stack.enter_context(hook(ctx.blocks[j].self_attn, steer))
        for j in loc["far"]:

            def record(mod, args, out, j=j, k="A"):
                x = out[0] if k == "A" else out
                if k in lock:
                    x = (obs.attn if k == "A" else obs.mlp)[j]
                writes[j, k] = x[0, -1].float()
                return (x, *out[1:]) if k == "A" else x

            stack.enter_context(hook(ctx.blocks[j].self_attn, record))
            stack.enter_context(
                hook(ctx.blocks[j].mlp, lambda m, a, o, fn=record: fn(m, a, o, k="M"))
            )
        y = obs.step(output_attentions=True).logits[0, -1]
    r = score(ctx, y, obs.pair)
    r["first"] = r["choice"]
    r.update(complete(ctx, obs.task, obs.pre, y))
    norm = ctx.model.model.norm
    axis = ctx.model.get_output_embeddings().weight[list(obs.pair)].float()
    axis = (axis[0] - axis[1]) * norm.weight.float()
    if save_mid is not None:
        save_mid.update(state=states["mid"], axis=axis / axis.norm())

    def scale(h):
        return (h.square().mean() + ctx.model.config.rms_norm_eps).rsqrt()

    if reference is None:
        reference = scale(states["final"])
    # The same positive factual denominator across all edits of this request.
    vecs = [
        states["mid"],
        *(sum(writes[j, k] for j in loc["far"]) for k in "AM"),
        states["final"],
    ]
    proj = (torch.stack(vecs) @ (axis * reference)).tolist()
    r.update(
        mid=proj[0],
        a=proj[1],
        m=proj[2],
        end=proj[3],
        lens=float(states["mid"] @ axis * scale(states["mid"])),
        dose=[float(v.norm()) for v in sent.values()],
    )
    return r, sent, reference


def experiment(pair):
    refs = []

    def one(obs, side):
        original = {}
        ref, _, scale = intervene(obs, save_mid=original)
        replay_check(obs, ref, True)
        replay_check(obs, intervene(obs, lock="AM", reference=scale)[0], True)
        refs.append({k: ref[k] for k in ["mid", "a", "m", "end", "lens"]})
        out = {}
        for label, s in [("late", -1), ("early", 1)]:

            def run(tag, **kw):
                r, dx, _ = intervene(obs, reference=scale, **kw)
                out[tag + "_" + label] = r
                return dx

            target = {}
            dx = run("push", odds=s * 1.5, save_mid=target)
            h, u = original["state"], original["axis"]
            change = target["state"] - h
            along = (change @ u) * u
            perp = change - along
            null = s * random_like(perp, (obs.r["semantic"], "orth"))
            null = null - (null @ u) * u
            null = null * (perp.norm() / null.norm().clamp_min(1e-12))
            run("whole", mid=target["state"])
            run("axis", mid=h + along)
            run("orth", mid=h + perp)
            run("orthNull", mid=h + null)
            # At this position the earlier edited layers can affect later ones
            # only through the residual. Suffix K/V need not be identical.
            if any(
                out["whole_" + label][k] != out["push_" + label][k]
                for k in ("top", "margin", "m", "a")
            ):
                raise ValueError(
                    "Residual replay did not recover downstream computation"
                )
            run("half", odds=s * 0.75)
            run("other", odds=s * 1.5, other=True)
            # Opposite signs reuse one noise orientation per layer and request.
            noise = {
                j: s * random_like(v, (obs.r["semantic"], "gain", j))
                for j, v in dx.items()
            }
            run("noise", frozen=noise)
            run("noiseLockM", frozen=noise, lock="M")
            for lock in ("M", "A", "AM"):
                tag = "lockBoth" if lock == "AM" else "lock" + lock
                run(tag, odds=s * 1.5, lock=lock)
                if out[tag + "_" + label]["mid"] != out["push_" + label]["mid"]:
                    raise ValueError("Clamp affected upstream state")
        return out

    arms = run_pairs(pair, one)
    return arms, refs


def evaluate(ctx, prepared, p):
    cut, data, _, _ = prepared
    out = []
    for k in CELLS:
        row, pair = native(ctx, data[("wide", *k)], cut, p)
        if pair and row["eligible"]:
            row["arms"], row["refs"] = experiment(pair)
        out.append(row)
    return out


def metrics(row):
    z = flatten(row, ARMS)
    for name in ("push", "half", "other", "lockM", "lockA", "lockBoth", "noiseLockM"):
        gap(
            z,
            name,
            "{}_late".format(name),
            name + "_early",
            "noise_late",
            "noise_early",
            ["net", "R", "B", "C", "pref", "top"],
        )
    z["mediated_net"] = z["push_net"] - z["lockM_net"] + z["noiseLockM_net"]
    if not row["arms"]:
        return z
    arms = row["arms"]

    def project(ends, f):
        return (ends[1][f] - ends[0][f]) / 2

    for f in ("mid", "a", "m", "end", "lens"):
        base = project(row["refs"], f)
        z["base_" + f] = base
        for arm, ends in arms.items():
            z[arm + "_" + f] = project(ends, f) - base
        for t in TAGS:
            z[t + "_" + f] = z[t + "_late_" + f] - z[t + "_early_" + f]
    for side, s in [("late", 1), ("early", -1)]:
        for k, f in [("first", "mid"), ("mlp", "m"), ("attn", "a")]:
            z[k + "_" + side] = s * (
                z["push_" + side + "_" + f] - z["noise_" + side + "_" + f]
            )
        z[side + "_flip"] = int(
            s * z["base_lens"] <= 0 < s * (z["base_lens"] + z["push_" + side + "_lens"])
        )
    z["gain_gap"] = max(
        dose_gap(arms["push_" + s], arms["noise_" + s]) for s in ("early", "late")
    )
    z["mlp_excess"] = z["mlp_late"] + z["mlp_early"]
    z["attn_excess"] = z["attn_late"] + z["attn_early"]
    z["target_minus_other_m"] = z["push_m"] - z["other_m"]
    z["first_lens"] = z["push_lens"] - z["noise_lens"]
    z["mediated"] = (z["push_end"] - z["lockM_end"]) - (
        z["noise_end"] - z["noiseLockM_end"]
    )
    z["mediated_R"] = z["push_R"] - z["lockM_R"] + z["noiseLockM_R"]
    z["nonlinear"] = z["push_end"] - z["lockA_end"] - z["lockM_end"] + z["lockBoth_end"]
    z["direct_remainder"] = abs(
        z["push_end"] - z["push_mid"] - z["push_a"] - z["push_m"]
    )
    z["mlp_minus_first"] = z["mlp_excess"] - z["first_late"] - z["first_early"]
    z["orth_specific"] = z["orth_m"] - z["orthNull_m"]
    z["split_error"] = abs(z["push_mid"] - z["axis_mid"] - z["orth_mid"])
    z["split_interaction"] = z["whole_m"] - z["axis_m"] - z["orth_m"]
    return z
