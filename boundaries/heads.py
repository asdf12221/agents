"""Factor the roll into within-group reassignment and a one-slot boundary transfer."""

import torch
from headshift.edit import index, assign, equalize, measure
from recovery.intervene import policy, forward, locations, replay_check
from retention.observe import prepare
from pollution_design import encode
from controlprobe.common import native, forced, run_pairs, flatten
from controlprobe.design import CELLS

STAGES = {"smoke": (1, 2153101), "pilot": (64, 2153102), "validate": (192, 2153103)}
LAYOUTS = ("wide",)
SCHEMAS = ("code", "flag")
ROUND = (
    "local",
    "within",
    "edge",
    "plus",
    "inner",
    "inner_within",
    "minus",
    "near",
    "far",
)
RANDOM = tuple("rand" + str(i) for i in range(4))
MATCH = ("plus", "within", "edge", "inner_within")
ARMS = ROUND + RANDOM + tuple("match_" + k for k in MATCH)
CROSS = ("base", "local", "plus", "within", "swap_local", "swap_plus")
FIXED = tuple(tag + "_" + op for tag in ("C", "F") for op in CROSS) + tuple(
    tag + "_" + op for tag in ("S", "M") for op in ("base", "local", "plus", "within")
)
PRIMARY = ("field_gain", "field_net", "field_match", "field_within")
CORRECTION = 4
GUARDS = {"match_gap": 0.1, "unsupported": 0.0}
FOCUS = PRIMARY + (
    "plus_net",
    "plus_gain",
    "plus_rescue",
    "plus_harm",
    "plus_invalid",
    "plus_other",
    "plus_match_gain",
    "within_gain",
    "edge_gain",
    "boundary",
    "interior",
    "boundary_specific",
    "match_specific",
    "boundary_interaction",
    "boundary_random",
    "near_gain",
    "far_gain",
    "time_interaction",
    "field_boundary",
    "field_specific",
    "coverage",
    "S_gain",
    "S_net",
    "S_base_candidate",
    "fixed_control",
    "field_near",
    "field_far",
    "field_random",
    "field_fixed",
    "field_flip",
    "prefix_effect",
    "schema_effect",
    "prefix_schema",
    "receiver_effect",
    "donor_effect",
    "route_interaction",
    "mark_effect",
    "flag_mark",
    "F_coverage",
    "full_flip",
    "matched_field_gap",
    "same_prefix",
    "actual_rank",
    "reconstruction",
    "common_fixed",
)


def slot_rotation(p, g, slot, order):
    out = p.view(g, -1).clone()
    out[:, slot] = out[order, slot].clone()
    return out.flatten()


def maps(h, g):
    local = index(h, g, "local")
    within = index(h, g, "within")
    shift = torch.arange(g).roll(1)
    out = {
        "local": local,
        "within": within,
        "edge": slot_rotation(local, g, 0, shift),
        "plus": slot_rotation(within, g, 0, shift),
        "inner": slot_rotation(local, g, 1, shift),
        "inner_within": slot_rotation(within, g, 1, shift),
        "minus": index(h, g, "minus"),
    }
    if not torch.equal(out["plus"], index(h, g, "plus")):
        raise ValueError("Invalid boundary decomposition")
    for i, k in enumerate(RANDOM):
        # One fixed random cycle on the KV groups; exactly one target slot per group changes.
        gen = torch.Generator().manual_seed(21539 + i)
        for _ in range(100):
            perm = torch.randperm(g, generator=gen)
            donor = torch.empty_like(perm)
            donor[perm] = perm.roll(1)
            candidate = slot_rotation(within, g, 0, donor)
            if g < 4 or not any(torch.equal(x, candidate) for x in out.values()):
                break
        out[k] = candidate
    if any(not torch.equal(x.sort().values, local) for x in out.values()):
        raise ValueError("Not a permutation")
    return out


def info(cfg):
    p = maps(cfg.num_attention_heads, cfg.num_key_value_heads)
    return dict(
        permutations={k: v.tolist() for k, v in p.items()},
        unique=len({tuple(x.tolist()) for x in p.values()}),
        random_seeds=list(range(21539, 21543)),
    )


def routes(pair):
    cfg = pair[0].ctx.model.config
    rule = policy(pair)
    loc = locations(pair[0])
    p = maps(cfg.num_attention_heads, cfg.num_key_value_heads)
    paths = {k: assign(rule, ix) for k, ix in p.items()}
    for tag in ("near", "far"):
        paths[tag] = {
            j: paths["plus"][j] if j in loc[tag] else x for j, x in rule.items()
        }
    return paths


def native_arms(pair, row):
    paths = routes(pair)
    row["coefficients"] = torch.stack(list(paths["local"].values())).flatten(1).tolist()

    def one(obs, side):
        replay_check(obs, forward(obs, complete=True), True)
        ends = {}
        for k in ROUND + RANDOM:
            r, dx = measure(obs, rule=paths[k], full=True, audit=k == "local")
            ends[k] = r
            if k == "local":
                reference = dx
            if k in ("local", "plus"):
                frozen = forward(obs, frozen=dx, complete=True)
                if any(frozen[key] != r[key] for key in frozen):
                    raise ValueError("Frozen replay drift")
            if k in MATCH:
                delta, ok = equalize(reference, dx)
                matched, _ = measure(obs, frozen=delta, full=True)
                matched["supported"] = int(ok)
                ends["match_" + k] = matched
        return ends

    return run_pairs(pair, one)


def fixed_arms(pair, other=None):
    paths = routes(pair)
    donor = routes(other) if other is not None else None

    def one(obs, side):
        out = {"base": forward(obs)}
        replay_check(obs, out["base"])
        for k in ("local", "plus", "within"):
            out[k], _ = measure(obs, rule=paths[k], audit=k == "local")
            if donor is not None and k != "within":
                out["swap_" + k], _ = measure(obs, rule=donor[k])
        return out

    return run_pairs(pair, one)


def plain_pair(ctx, ab, p, pre):
    rows = []
    for m, _, _, toks, t in ab:
        ids, spans = encode(ctx.tok, t, "plain")
        rows.append((m, ids, spans, toks, t))
    a, b = [r[1] for r in rows]
    (cut,) = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if len(a) != len(b) or max(map(max, rows[0][2])) >= cut:
        raise ValueError("Plain encoding lost context alignment")
    return forced(ctx, rows, cut, p, pre)


def prefixes(tok, ab):
    result = {}
    for schema in SCHEMAS:
        m = dict(ab[0][0], schema=schema)
        prepare(tok, (m, *ab[0][1:]), "shared")
        result[schema] = m["fixed"]
    text = '<tool_call>\n{"name": "submit", "arguments": {"mark": "0", "code": "'
    result["mark"] = tok.encode(text, add_special_tokens=False)
    if len(result["flag"]) != len(result["mark"]) or result["flag"] == result["mark"]:
        raise ValueError("Length-matched field control unavailable")
    return result


def evaluate(ctx, prepared, p):
    cut, data, _, _ = prepared
    out = []
    for k in CELLS:
        ab = data[("wide", *k)]
        row, pair = native(ctx, ab, cut, p)
        out.append(row)
        if ctx is None:
            continue
        if row["eligible"]:
            row["arms"] = native_arms(pair, row)
        pre = prefixes(ctx.tok, ab)
        row["prefixes"] = pre
        fixed = row["fixed"]
        c, f = [forced(ctx, ab, cut, p, pre[s]) for s in SCHEMAS]
        for tag, x, y in [("C", c, f), ("F", f, c)]:
            fixed.update({tag + "_" + t: v for t, v in fixed_arms(x, y).items()})
        del c, f, x, y
        for tag, x in [
            ("M", forced(ctx, ab, cut, p, pre["mark"])),
            ("S", plain_pair(ctx, ab, p, pre[k[0]])),
        ]:
            fixed.update({tag + "_" + t: v for t, v in fixed_arms(x).items()})
    return out


def metrics(row):
    z = flatten(row, ARMS)
    a = row["arms"]
    if a:
        z["actual_rank"] = row["base"][0].get("code_rank", -1)
        z["reconstruction"] = max(max(x["reconstruction"]) for x in a["local"])
        z["unsupported"] = int(
            any(not x["supported"] for k in MATCH for x in a["match_" + k])
        )
        z["match_gap"] = max(real_gap(a["local"], a["match_" + k]) for k in MATCH)
    for k in ROUND + RANDOM:
        z[k + "_gain"] = z[k + "_net"] - z["local_net"]
    z["plus_match_gain"] = z["match_plus_net"] - z["local_net"]
    z["boundary"] = z["plus_net"] - z["within_net"]
    z["interior"] = z["inner_within_net"] - z["within_net"]
    z["boundary_specific"] = z["boundary"] - z["interior"]
    z["match_specific"] = z["match_plus_net"] - z["match_inner_within_net"]
    z["boundary_interaction"] = z["boundary"] - z["edge_gain"]
    z["boundary_random"] = z["plus_net"] - sum(z[k + "_net"] for k in RANDOM) / len(
        RANDOM
    )
    z["time_interaction"] = z["plus_gain"] - z["near_gain"] - z["far_gain"]
    z["full_flip"] = z["plus_rescue"] + z["plus_harm"]
    for t in ("S", "C", "F", "M"):
        z[t + "_gain"] = z["F_" + t + "_plus_pref"] - z["F_" + t + "_local_pref"]
        z[t + "_net"] = z["F_" + t + "_plus_pref"] - z["F_" + t + "_base_pref"]
        if t in ("C", "F"):
            z[t + "_swapped"] = (
                z["F_" + t + "_swap_plus_pref"] - z["F_" + t + "_swap_local_pref"]
            )
    z["S_base_candidate"] = z["F_S_base_candidate"]
    z["F_coverage"] = min(z["F_" + t + "_base_candidate"] for t in ("C", "F", "M"))
    z["fixed_control"] = z["C_gain"] if z["schema"] == "code" else z["F_gain"]
    return z


def real_gap(x, y):
    a = [v for u in x for v in u["realized"]]
    b = [v for u in y for v in u["realized"]]
    if len(a) != len(b) or not a:
        raise ValueError("Missing doses")
    return sum(abs(i - j) for i, j in zip(a, b)) / max(sum(a), sum(b), 1e-12)


def combine(table):
    for schema, v, o in CELLS:
        if schema != "code":
            continue
        c, f = [table["wide", s, v, o] for s in SCHEMAS]
        if any(c[t] != f[t] for t in ("history", "gold", "foil", "alt")):
            raise ValueError("Schema pair mismatch")
        for z in (c, f):
            z["coverage"] = min(c["eligible"], f["eligible"])
            z["common_fixed"] = min(c["F_coverage"], f["F_coverage"])
        c["same_prefix"] = int(c["coverage"] and c["prefix"] == f["prefix"])
        for name, field in [
            ("gain", "plus_gain"),
            ("net", "plus_net"),
            ("match", "plus_match_gain"),
            ("within", "within_gain"),
            ("boundary", "boundary"),
            ("specific", "boundary_specific"),
            ("near", "near_gain"),
            ("far", "far_gain"),
            ("random", "boundary_random"),
            ("fixed", "fixed_control"),
            ("flip", "full_flip"),
        ]:
            c["field_" + name] = f[field] - c[field]

        def avg(k):
            return (f[k] + c[k]) / 2

        c["prefix_effect"] = avg("F_gain") - avg("C_gain")
        c["schema_effect"] = (f["F_gain"] - c["F_gain"] + f["C_gain"] - c["C_gain"]) / 2
        c["prefix_schema"] = f["F_gain"] - f["C_gain"] - c["F_gain"] + c["C_gain"]
        c["mark_effect"] = avg("M_gain") - avg("C_gain")
        c["flag_mark"] = avg("F_gain") - avg("M_gain")
        # First index is recipient prefix, second index donor prefix.
        cc, ff, cf, fc = [
            avg(t) for t in ("C_gain", "F_gain", "C_swapped", "F_swapped")
        ]
        c["receiver_effect"] = (fc - cc + ff - cf) / 2
        c["donor_effect"] = (cf - cc + ff - fc) / 2
        c["route_interaction"] = ff - fc - cf + cc
        c["matched_field_gap"] = c["field_gain"] - c["field_match"]
