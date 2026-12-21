"""Paired, predeclared estimands for natural computation and protocol crossovers."""

from collections import defaultdict
from itertools import permutations, product
from mechanisms.stats import state
from retention.report import control, path
from retention.plan import selected
from .plan import primary, NATURAL, FULL, CHANNELS, MODES


def endpoint(r):
    x, y = r
    b, offset, c = control(x["margin"], y["margin"])
    return dict(
        C=c,
        B=b,
        absR=abs(offset),
        pref=int(c > 0),
        top=int(all(u.get("first", u["choice"]) == "correct" for u in r)),
        mass=min(u["mass"] for u in r),
        candidate=int(all(u.get("first", u["choice"]) in ("correct", "foil") for u in r)),
    )


def outcome(r):
    return int(all(x["choice"] == "correct" for x in r))


def natural_stats(entry, meta, z):
    base = entry["base"]
    ok = entry["eligible"]
    if ok:
        a, b = base
        z.update(path(a, b, meta["pivot"], meta["layers"]))
        cut = 2 * len(meta["windows"]["near"])
        x, y = [r["trajectory"][cut] for r in base]
        z.update(
            mid=min(x, y),
            side=state(x, y),
            prior=int(
                any(min(u, v) > 0 for u, v in zip(a["trajectory"][:cut:2], b["trajectory"][:cut:2]))
            ),
        )
        z["off"] = int(z["p_both"] and z["mid"] <= 0)
        z["deep"] = int(z["C0"] > 0.25 and z["mid"] < -0.25)
        z["weak"] = int(z["C1"] <= 0)
        z["ever"] = int(z["event"] != "absent")
        z["rank"] = a.get("code_rank", -1)
    if not primary(z):
        return
    for name in NATURAL:
        new = [r["arms"].get(name, r) for r in base]
        if ok:
            out = endpoint(new)
            z[name + "_C"] = out["C"] - z["C1"]
            z[name + "_pref"] = out["pref"] - int(z["f_both"])
            z[name + "_top"] = out["top"] - z["actual"]
        if name in FULL or selected(z):
            diff = outcome(new) - z["actual"]
            z[name + "_net"] = diff
            z[name + "_invalid"] = sum(x["choice"] == "invalid" for x in new) / 2 - z["invalid"]
            z[name + "_other"] = sum(x["choice"] == "other" for x in new) / 2 - z["other"]
            for k, x, y in zip(("early", "late"), new, base):
                z[name + "_" + k] = int(x["choice"] == "correct") - int(y["choice"] == "correct")
    # Same preassigned denominator for the two single-window locks.
    z["far_dependency"] = z["lock_near_net"] - z["lock_far_net"]
    z["far_replay"] = z["only_far_net"]
    z["all_dependency"] = z["center_net"] - z["lock_all_net"]
    z["lock_interaction"] = (
        z["center_net"] - z["lock_near_net"] - z["lock_far_net"] + z["lock_all_net"]
    )
    if ok:
        for site in CHANNELS:
            for metric in ("pref", "C", "top"):
                z[site + "_need_" + metric] = (
                    z["null_" + site + "_" + metric] - z["erase_" + site + "_" + metric]
                )
        z["far_need_call"] = z["null_far_net"] - z["erase_far_net"]
        z["need_vs_attn"] = z["far_need_pref"] - z["attn_need_pref"]
        z["need_vs_near"] = z["far_need_pref"] - z["near_need_pref"]


def decomposition(cube):
    """Attribute F(000)-F(111) using all six orders. Include raw controlled effects."""
    axes = ("prompt", "prefix", "donor")
    result = dict(total=cube[0, 0, 0] - cube[1, 1, 1])
    for i, axis in enumerate(axes):
        effects = []
        for bits in product((0, 1), repeat=3):
            if bits[i]:
                continue
            other = list(bits)
            other[i] = 1
            effects.append(cube[bits] - cube[tuple(other)])
        result[axis + "_avg"] = sum(effects) / 4
        result[axis + "_at_N"] = effects[0]
        result[axis + "_at_S"] = effects[-1]
        result[axis] = 0.0
    for order in permutations(range(3)):
        bits = [0] * 3
        for i in order:
            before = cube[tuple(bits)]
            bits[i] = 1
            result[axes[i]] += (before - cube[tuple(bits)]) / 6
    if abs(sum(result[k] for k in axes) - result["total"]) > 1e-6:
        raise ValueError("Factorial accounting failed")
    return result


def bridge_stats(entry, z):
    cells = entry["cells"]
    table = {k: {op: endpoint(rr) for op, rr in cell.items()} for k, cell in cells.items()}
    for k, t in table.items():
        for name, v in t["base"].items():
            z[k + "_" + name] = v
        for op in ("local", "local_lock", "reverse", "distractor"):
            for metric in ("C", "B", "absR", "pref", "top"):
                z[f"{k}_{op}_{metric}"] = t[op][metric] - t["base"][metric]
    for metric in ("pref", "top", "C"):
        z["fixed_gap_" + metric] = z["NF_local_" + metric] - z["SF_local_" + metric]
    if not entry["eligible"]:
        return
    z["prefix_changed"] = int(not entry["same_prefix"])
    baseline = endpoint(entry["base"])
    center = endpoint(entry["schedule"])
    for metric in ("pref", "top", "C"):
        inc = center[metric] - baseline[metric]
        z["incremental_gap_" + metric] = inc - z["SF_local_" + metric]
        z["schedule_" + metric] = inc - z["NN_local_" + metric]
        for mode in MODES:
            cube = {}
            for i, j, k in product((0, 1), repeat=3):
                cell = ("N", "S")[i] + ("N", "F")[j]
                arm = ("NN", "SF")[k] + "_" + mode
                t = table[cell]
                cube[i, j, k] = t[arm][metric] - t["base"][metric]
            for name, value in decomposition(cube).items():
                z[f"{mode}_{metric}_{name}"] = value
        z["far_interaction_" + metric] = z[f"route_{metric}_total"] - z[f"lock_{metric}_total"]
        for donor in ("NN", "SF"):
            for mode in MODES:
                arm = donor + "_" + mode

                def effect(k):
                    return table[k][arm][metric] - table[k]["base"][metric]

                z[f"{donor}_{mode}_recipient_{metric}"] = effect("NN") - effect("SF")
    z["flip"] = int(z["NN_local_pref"] > 0 and z["SF_local_pref"] < 0)
    z["opposite_flip"] = int(z["NN_local_pref"] < 0 and z["SF_local_pref"] > 0)


def record(entry, meta):
    z = {
        k: entry["meta"][k]
        for k in ("family", "d", "slot", "schema", "alt", "q", "v", "o", "cue", "history")
    }
    z.update(
        eligible=int(entry["eligible"]),
        actual=outcome(entry["base"]),
        invalid=sum(r["choice"] == "invalid" for r in entry["base"]) / 2,
        other=sum(r["choice"] == "other" for r in entry["base"]) / 2,
    )
    if meta["settings"]["study"] == "natural":
        natural_stats(entry, meta, z)
    else:
        bridge_stats(entry, z)
    return z


def match(rows, rescue=False, caliper=0.5):
    """Maximum cardinality 1D caliper matches, no reuse within an estimand."""
    groups = defaultdict(lambda: ([], []))
    for x in rows:
        if not primary(x) or not x["eligible"]:
            continue
        margin, side, ever = (
            (x["C1"], x["end"], x["ever"]) if rescue else (x["mid"], x["side"], x["prior"])
        )
        if margin >= 0 or side not in ("early", "late") or (rescue and x["actual"]):
            continue
        groups[x["family"], x["schema"], side][ever].append((margin, x))
    for empty, prior in groups.values():
        for group in (empty, prior):
            group.sort(key=lambda t: (t[0], t[1]["alt"], t[1]["v"], t[1]["o"]))
        i = j = 0
        while i < len(prior) and j < len(empty):
            gap = prior[i][0] - empty[j][0]
            if abs(gap) <= caliper:
                yield prior[i][1], empty[j][1], gap
                i += 1
                j += 1
            elif gap < 0:
                i += 1
            else:
                j += 1
