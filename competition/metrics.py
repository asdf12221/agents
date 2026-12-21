"""Paired effects. R>0 favors the later source, B tracks response to the selector."""

from collections import defaultdict
from recovery.metrics import endpoint, outcome
from retention.report import path
from .design import causal


def signed(ends):
    x, y = [r["margin"] for r in ends]
    return dict(**endpoint(ends), x=x, y=y, R=(y - x) / 2)


def readouts(z, row, meta):
    for side, t in enumerate(row["trace"]):
        z[f"read_error_{side}"] = abs(t["read_error"])
    a, b = row["base"]
    p = meta["pivot"]
    v = path(a, b, p, meta["layers"])
    mid = 2 * len(meta["windows"]["near"])
    z.update(
        event=v["event"],
        start_C=v["C0"],
        mid_C=min(a["trajectory"][mid], b["trajectory"][mid]),
    )
    z["off"] = int(z["start_C"] > 0 and z["mid_C"] <= 0)
    u, v = a["trajectory"][mid], b["trajectory"][mid]
    z["mid_bias"] = (v - u) / 2
    z["mid_state"] = "late" if u < 0 < v else "early" if v < 0 < u else "other"
    z["mid_to_end"] = min(z["x"], z["y"]) - z["mid_C"]
    for k, tag in enumerate("am"):
        for site in ("near", "far"):
            layers = meta["windows"][site]
            xy = [sum(t["direct"][j][k] for j in layers) for t in row["trace"]]
            x, y = xy
            key = site + "_" + tag
            z[key + "_R"] = (y - x) / 2
            z[key + "_B"] = (x + y) / 2
            z[key + "_x"] = x
            z[key + "_y"] = y
            u, v = [
                sum(
                    r["trajectory"][2 * (j - p) - 1 + k]
                    - r["trajectory"][2 * (j - p) - 2 + k]
                    for j in layers
                )
                for r in (a, b)
            ]
            z[key + "_lens_R"] = (v - u) / 2
            z[key + "_lens_B"] = (u + v) / 2
    z["mlp_counters_mid"] = int(z["mid_bias"] * z["far_m_R"] < 0)
    z["opposed"] = int(z["far_a_R"] * z["far_m_R"] < 0)
    z["predicted_order"] = int(z["far_a_R"] > 0 > z["far_m_R"])
    z["both_helped_by_m"] = int(min(z["far_m_x"], z["far_m_y"]) > 0)
    z["net_R"] = z["far_a_R"] + z["far_m_R"]
    z["net_B"] = z["far_a_B"] + z["far_m_B"]
    z["weaker"] = "early" if z["x"] < z["y"] else "late" if z["x"] > z["y"] else "tie"


def treatment(z, row, arms):
    for name in arms:
        ends = row["arms"].get(name, row["base"])
        y = outcome(ends)
        z[name + "_net"] = y - z["actual"]
        z[name + "_rescue"] = int(y > z["actual"])
        z[name + "_harm"] = int(y < z["actual"])
        z[name + "_invalid"] = sum(r["choice"] == "invalid" for r in ends) / 2
        z[name + "_other"] = sum(r["choice"] == "other" for r in ends) / 2
        for which, before, after in zip(("early", "late"), row["base"], ends):
            z[name + "_induce_" + which] = int(
                before["choice"] == "correct" and after["choice"] == "foil"
            )
            z[name + "_fix_" + which] = int(
                before["choice"] == "foil" and after["choice"] == "correct"
            )
        if name not in row["arms"]:
            continue
        for k, v in signed(ends).items():
            z[name + "_" + k] = v - z[k]
        if "norms" in ends[0]:
            z[name + "_norm"] = sum(sum(r["norms"]) for r in ends) / 2


def contrasts(z):
    for k, toward, away in (
        ("a", "down", "up"),
        ("m", "up", "down"),
        ("s", "up", "down"),
    ):
        for op, arm in (("rescue", toward), ("harm", away)):
            control = "minus" if arm == "down" else "plus"
            z[k + "_excess_" + op] = (
                z[k + "_" + arm + "_" + op] - z[k + "_noise_" + control + "_" + op]
            )
        for op, arm in (("fix", toward), ("induce", away)):
            control = "minus" if arm == "down" else "plus"
            for side in ("early", "late"):
                end = "_" + op + "_" + side
                z[k + "_excess" + end] = (
                    z[k + "_" + arm + end] - z[k + "_noise_" + control + end]
                )
    for f in ("net", "R", "B", "x", "y", "C", "top", "pref"):
        if "a_down_" + f not in z:
            continue

        def g(arm):
            return z[arm + "_" + f]

        for tag in "ams":
            x = g(tag + "_up") - g(tag + "_down")
            placebo = g(tag + "_noise_plus") - g(tag + "_noise_minus")
            z[tag + "_slope_" + f] = x
            z[tag + "_adjusted_" + f] = x - placebo
        z["a_half_" + f] = g("a_up_half") - g("a_down_half")
        z["a_locked_" + f] = g("a_up_lock") - g("a_down_lock")
        z["feedback_" + f] = z["a_slope_" + f] - z["a_locked_" + f]
        z["interaction_" + f] = (
            g("a_up_m_up") - g("a_down_m_up") - g("a_up_m_down") + g("a_down_m_down")
        )
        z["opposed_edit_" + f] = g("a_down_m_up") - g("a_up_m_down")
    if z["treated"]:
        for k in "ams":
            a, b = [z[k + "_" + s + "_norm"] for s in ("up", "down")]
            c, d = [z[k + "_noise_" + s + "_norm"] for s in ("plus", "minus")]
            z[k + "_dose_gap"] = (abs(a - c) + abs(b - d)) / max(a + b, c + d, 1e-12)


def flatten(row, meta):
    m = row["meta"]
    study = meta["settings"]["study"]
    z = {
        k: m[k]
        for k in (
            "family",
            "schema",
            "d",
            "alt",
            "o",
            "v",
            "layout",
            "history",
            "source",
            "gold",
            "foil",
        )
    }
    a, b = row["base"]
    z["early_choice"], z["late_choice"] = a["choice"], b["choice"]
    z.update(
        eligible=int(row["eligible"]),
        actual=outcome((a, b)),
        treated=int(bool(row["arms"])),
        invalid=sum(x["choice"] == "invalid" for x in (a, b)) / 2,
        other=sum(x["choice"] == "other" for x in (a, b)) / 2,
        early_start=m["coords"][0],
        late_start=m["coords"][1],
    )
    if z["eligible"]:
        z.update(signed((a, b)))
        z["rank"] = a.get("code_rank", -1)
        z["to_query"] = m["length"] + len(a["pre"]) - 1 - m["coords"][1]
        z["prefix"] = ",".join(map(str, a["pre"]))
    if study == "natural":
        from .natural import ARMS

        z.update(assigned=int(causal(m)), aligned=int(row["aligned"]))
        if z["eligible"]:
            readouts(z, row, meta)
        if z["assigned"]:
            treatment(z, row, ARMS)
            contrasts(z)
    elif study == "source" and m["layout"] == "wide":
        from .source import ARMS

        treatment(z, row, ARMS)
        for f in ("net", "R", "B", "C", "top"):
            if "swap_" + f in z:
                z["specific_" + f] = z["other_swap_" + f] - z["swap_" + f]
                z["specific_align_" + f] = z["other_align_" + f] - z["align_" + f]
    return z


def source_groups(rows):
    """Orthogonal projections on complete 2x2 blocks. Each block is a single observation."""
    groups = defaultdict(dict)
    for z in rows:
        groups[z["family"], z["schema"], z["alt"]][z["layout"], z["o"], z["v"]] = z
    out = []
    for (i, s, t), grid in groups.items():
        if len(grid) != 12:
            raise ValueError("Incomplete physical crossover")
        r = dict(family=i, schema=s, alt=t)
        ok = (
            all(z["eligible"] for z in grid.values())
            and len({z["prefix"] for z in grid.values()}) == 1
        )
        r["complete"] = int(ok)
        if ok:
            for loc in ("wide", "front", "back"):
                block = [z for z in grid.values() if z["layout"] == loc]
                signs = [
                    (
                        1,
                        1 if z["source"] == "B" else -1,
                        1 if int(z["foil"]) > int(z["gold"]) else -1,
                    )
                    for z in block
                ]
                if len(set(signs)) != 4:
                    raise ValueError("Unbalanced source or digit")
                for k, factor in enumerate(
                    ("late", "letter_A", "higher_digit", "interaction")
                ):
                    weights = [v[k] if k < 3 else v[1] * v[2] for v in signs]
                    r[loc + "_" + factor] = (
                        sum(z["R"] * w for z, w in zip(block, weights)) / 4
                    )
                    r[loc + "_abs_" + factor] = abs(r[loc + "_" + factor])
                for f in ("B", "C", "actual", "to_query"):
                    r[loc + "_" + f] = sum(z[f] for z in block) / 4
            for f in ("late", "letter_A", "higher_digit", "B", "C", "actual"):
                r["distance_" + f] = r["back_" + f] - r["front_" + f]
                r["spacing_" + f] = (
                    r["wide_" + f] - (r["front_" + f] + r["back_" + f]) / 2
                )
            r["late_vs_letter"] = r["wide_abs_late"] - r["wide_abs_letter_A"]
            r["late_vs_digit"] = r["wide_abs_late"] - r["wide_abs_higher_digit"]
        out.append(r)
    return out
