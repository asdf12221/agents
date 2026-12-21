"""Layout crossover with independent cache-content and rotary-phase substitutions."""

from contextlib import contextmanager
import torch
from discovery_carry import kv
from pollution_intervene import rotate
from recovery.intervene import locations, replay_check
from retention.observe import score
from .common import native, forced, flatten
from .design import CELLS

LAYOUTS = ("wide", "back", "front", "rev_wide", "rev_back", "rev_front")
ARMS = ()
PATCH = (
    "history",
    "suffix",
    "joint",
    "early",
    "value",
    "key",
    "late",
    "target",
    "other",
    "phase",
    "raw",
    "placebo",
    "near",
    "far",
    "near_other",
    "far_other",
    "prior",
    "prior_other",
)
PRIMARY = ("loss", "late_capture", "fixed_shift", "content_specific")
FOCUS = PRIMARY + (
    "rev_loss",
    "rev_fixed_shift",
    "prefix_drift",
    "phase_specific",
    "distance_loss",
    "early_gain",
    "late_gain",
    "history_gain",
    "suffix_gain",
    "hist_interaction",
    "value_gain",
    "key_gain",
    "prior_specific",
    "near_specific",
    "far_specific",
    "content_phase",
    "B_loss",
    "mid_shift",
    "both_late",
    "F_base_pref",
    "F_base_R",
    "F_base_B",
    "F_base_candidate",
)


def fixed_names(layout):
    return ("base",) + (PATCH if layout in ("wide", "back") else ())


def rephase(ctx, x, offset):
    cfg = ctx.model.config
    if (getattr(cfg, "rope_scaling", None) or {}).get("rope_type", "default") not in (
        "llama3",
        "default",
        "linear",
    ):
        raise ValueError("Need static RoPE")
    f = ctx.model.model.rotary_emb.inv_freq.float().to(x.device)
    if f.numel() * 2 != x.shape[-1]:
        raise ValueError("Only full rotary heads")
    theta = offset[:, None].float() * f[None, :]
    angles = torch.cat((theta, theta), -1)
    return rotate(x.float(), angles.cos(), angles.sin()).to(x.dtype)


@contextmanager
def replace_cache(obs, donor, mode):
    """Patch only the cache used by the digit query. Index by event identity, not raw row id."""
    ctx = obs.ctx
    if (
        ctx.cut != donor.ctx.cut
        or obs.cut != donor.cut
        or obs.pre != donor.pre
        or obs.tail != donor.tail
    ):
        raise ValueError("Non-equivalent suffix")
    loc = locations(obs)
    layers = range(len(ctx.blocks))
    if mode.startswith(("near", "far", "prior")):
        layers = (
            range(obs.p + 1) if mode.startswith("prior") else loc[mode.split("_")[0]]
        )
    if mode in ("history", "suffix", "joint"):
        left = ctx.cut if mode == "suffix" else 0
        right = ctx.cut if mode == "history" else obs.cut
        r = d = list(range(left, right))
    else:
        other = int(mode in ("other", "placebo") or mode.endswith("_other"))
        sites = (
            (1,) if mode == "late" else (0, 1) if mode in ("target", "other") else (0,)
        )
        r = [i for s in sites for i in obs.events[other][s]]
        d = [i for s in sites for i in donor.events[other][s]]
        if max(r + d) >= ctx.cut or len(r) != len(d):
            raise ValueError("Misaligned events")
    ix = torch.tensor(r, device=ctx.device)
    jx = torch.tensor(d, device=ctx.device)
    phase_only = mode in ("phase", "placebo") or mode.startswith(
        ("prior", "near", "far")
    )
    saved = []
    try:
        for j in layers:
            for u, (old, new) in enumerate(
                zip(kv(ctx.cache, j), kv(donor.ctx.cache, j))
            ):
                if (u == 1 and (phase_only or mode == "key")) or (
                    u == 0 and mode == "value"
                ):
                    continue
                before = old.index_select(-2, ix)
                saved.append((j, u, before))
                if phase_only:
                    after = rephase(ctx, before, jx - ix)
                else:
                    after = new.index_select(-2, jx)
                    if u == 0 and mode not in (
                        "raw",
                        "joint",
                        "history",
                        "suffix",
                        "late",
                    ):
                        after = rephase(ctx, after, ix - jx)
                old.index_copy_(-2, ix, after)
        yield
    finally:
        # DynamicCache appends by changing tensor identity.
        for j, u, old in saved:
            kv(ctx.cache, j)[u].index_copy_(-2, ix, old)


def at_digit(obs):
    return score(obs.ctx, obs.step(output_attentions=True).logits[0, -1], obs.pair)


def fixed_base(row, pair):
    mid = 2 * len(locations(pair[0])["near"])
    row["fixed"]["base"] = []
    for obs in pair:
        obs.position()
        r = at_digit(obs)
        replay_check(obs, r)
        row["fixed"]["base"].append(r)
    for name, j in [("pivot", 0), ("middle", mid)]:
        a, b = (obs.r["trajectory"][j] for obs in pair)
        row["diag"][name + "_R"] = (b - a) / 2
        row["diag"][name + "_B"] = (a + b) / 2
    row["diag"]["F_trajectory"] = [x.r["trajectory"] for x in pair]


def cross(row, receiver, other):
    for obs, donor in zip(receiver, other):
        obs.position()
        donor.position()
        if obs.pair != donor.pair:
            raise ValueError("Layout altered digits")
        for name in PATCH:
            with replace_cache(obs, donor, name):
                r = at_digit(obs)
            if name == "joint":
                replay_check(donor, r)
            row["fixed"].setdefault(name, []).append(r)
        replay_check(obs, at_digit(obs))


def evaluate(ctx, prepared, p):
    cut, data, _, _ = prepared
    out = []
    for key in CELLS:
        fixed = {}
        rows = {}
        for loc in LAYOUTS:
            ab = data[(loc, *key)]
            row, _ = native(ctx, ab, cut, p)
            rows[loc] = row
            out.append(row)
            if ctx is not None:
                pair = forced(ctx, ab, cut, p)
                fixed_base(row, pair)
                row["trajectory"] = row["diag"].pop("F_trajectory")
                if loc in ("wide", "back"):
                    fixed[loc] = pair
        if ctx is not None:
            for a, b in [("wide", "back"), ("back", "wide")]:
                cross(rows[a], fixed[a], fixed[b])
    return out


def metrics(row):
    z = flatten(row, ARMS)
    for j, (a, b) in enumerate(zip(*row["trajectory"])):
        z[f"step{j}_R"] = (b - a) / 2
        z[f"step{j}_B"] = (a + b) / 2
    return z


def combine(table):
    """Each physical contrast contributes once. Positive gain transfers the donor layout."""
    for k in CELLS:
        w, b, f, r, s, _ = [table[(loc, *k)] for loc in LAYOUTS]
        w.update(
            loss=w["actual"] - b["actual"],
            rev_loss=r["actual"] - s["actual"],
            late_capture=b["both_late"] - w["both_late"],
            distance_loss=f["actual"] - b["actual"],
            fixed_shift=b["F_base_R"] - w["F_base_R"],
            rev_fixed_shift=s["F_base_R"] - r["F_base_R"],
            B_loss=w["F_base_B"] - b["F_base_B"],
            mid_shift=b["middle_R"] - w["middle_R"],
            prefix_drift=int(
                not (w["eligible"] and b["eligible"] and w["prefix"] == b["prefix"])
            ),
        )
        for t in list(w):
            if t.startswith("step"):
                w["back_minus_wide_" + t] = b[t] - w[t]
        for name in PATCH:
            for field in ["R", "B", "pref", "C"]:
                key = "F_" + name + "_" + field
                base = "F_base_" + field
                w[name + ("_gain" if field == "R" else "_gain_" + field)] = (
                    (w[key] - w[base]) - (b[key] - b[base])
                ) / 2
        for key, x, y in [
            ("content", "target", "other"),
            ("phase", "phase", "placebo"),
            ("near", "near", "near_other"),
            ("far", "far", "far_other"),
            ("prior", "prior", "prior_other"),
        ]:
            w[key + "_specific"] = w[x + "_gain"] - w[y + "_gain"]
        w["hist_interaction"] = w["joint_gain"] - w["history_gain"] - w["suffix_gain"]
        w["content_phase"] = w["raw_gain"] - w["early_gain"] - w["phase_gain"]
