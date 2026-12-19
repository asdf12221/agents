"""Paired family estimates. No task selection based on a model outcome."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from datasets_h123 import load
from pollution_design import arms

# Four fixed primary endpoints per predeclared model. Scans remain exploratory.
PRIMARY = {
    "core": "binding_0_minus_3",
    "cue": "d3/truth_minus_neutral/binding",
    "patch": "d3/from3/L{layer}/prompt/source_contrast",
    "rope": "d3/align/net_early_shift",
}


def avg(rows, f):
    return float(np.mean([f(r) for r in rows]))


def subset(rows, **keys):
    out = [r for r in rows if all(r[k] == v for k, v in keys.items())]
    if not out:
        raise ValueError(f"empty cell {keys}")
    return out


def factors(rows):
    # margin is already signed toward requested value. For recency positive
    # means later wins, independently of source letter and value assignment.
    return dict(
        binding=avg(rows, lambda r: r["margin"]),
        recency=avg(rows, lambda r: -r["q"] * r["o"] * r["margin"]),
        exact=avg(rows, lambda r: r["choice"] == "correct"),
        foil=avg(rows, lambda r: r["choice"] == "foil"),
        invalid=avg(rows, lambda r: r["choice"] == "invalid"),
        other=avg(rows, lambda r: r["choice"] == "other"),
        late_choice=avg(
            rows,
            lambda r: (r["choice"] == "correct" and r["q"] * r["o"] < 0)
            or (r["choice"] == "foil" and r["q"] * r["o"] > 0),
        ),
    )


def add(dest, key, metrics):
    dest.update({key + "/" + k: v for k, v in metrics.items()})


def diff(x, y):
    return {k: v - y[k] for k, v in x.items()}


def behavior(rows, part):
    values = {}
    axis, levels = {
        "core": ("cue", ["none"]),
        "cue": ("cue", ["truth", "neutral", "wrong"]),
        "order": ("layout", ["split", "front", "back", "reverse"]),
        "rival": ("mode", ["conflict", "agree", "swap", "missing"]),
    }[part]
    for d in sorted(set(r["d"] for r in rows)):
        cells = {level: subset(rows, d=d, **{axis: level}) for level in levels}
        root = f"d{d}/"
        for level, group in cells.items():
            # Non-conflict arms have a counterfactual foil, not an emitted rival.
            metrics = factors(group)
            if part == "rival" and level != "conflict":
                metrics = {k: v for k, v in metrics.items() if k in ("exact", "invalid", "binding")}
            add(values, root + level, metrics)
            for early in (True, False):
                side = [r for r in group if (r["q"] * r["o"] > 0) == early]
                values[root + level + ("/early" if early else "/late")] = avg(
                    side, lambda r: r["choice"] == "correct"
                )
        if part == "core":
            pairs = []
            for o in (1, -1):
                for v in (1, -1):
                    a, b = sorted(subset(cells["none"], v=v, o=o), key=lambda r: -r["q"] * o)
                    early, late = a["choice"], b["choice"]
                    pairs.append(
                        dict(
                            both=early == late == "correct",
                            fixed_late=early == "foil" and late == "correct",
                            fixed_early=early == "correct" and late == "foil",
                            response_pos=a["margin"] + b["margin"] > 0,
                            strict_moving=early == "foil"
                            and late == "correct"
                            and a["margin"] < 0 < b["margin"]
                            and a["margin"] + b["margin"] > 0,
                            right_sign_fixed_late=early == "foil"
                            and late == "correct"
                            and a["margin"] + b["margin"] > 0,
                        )
                    )
            add(values, root + "paired", {k: avg(pairs, lambda p: p[k]) for k in pairs[0]})
        if part in ("cue", "order"):
            comparisons = (
                [("truth", "neutral"), ("wrong", "neutral"), ("truth", "wrong")]
                if part == "cue"
                else [("back", "front"), ("reverse", "split")]
            )
            for a, b in comparisons:
                add(values, root + a + "_minus_" + b, diff(factors(cells[a]), factors(cells[b])))
        if part == "cue":
            pairs = []
            for r in cells["neutral"]:
                (p,) = subset(cells["truth"], q=r["q"], v=r["v"], o=r["o"])
                pairs.append(
                    dict(
                        repair=int(r["choice"] != "correct" and p["choice"] == "correct"),
                        foil_repair=int(r["choice"] == "foil" and p["choice"] == "correct"),
                        damage=int(r["choice"] == "correct" and p["choice"] != "correct"),
                    )
                )
            add(values, root + "paired", {k: avg(pairs, lambda r: r[k]) for k in pairs[0]})
        if part == "order":
            ordered = {}
            for level in ("split", "reverse"):
                k = "target_first" if cells[level][0]["first"] else "target_second"
                ordered[k] = factors(cells[level])
                for side in ("early", "late"):
                    ordered[k][side] = values[root + level + "/" + side]
                add(values, root + k, ordered[k])
            add(
                values,
                root + "first_minus_second",
                diff(ordered["target_first"], ordered["target_second"]),
            )
        if part == "rival":
            for ctrl in ("agree", "missing", "swap"):
                p = []
                for r in cells["conflict"]:
                    (c,) = subset(cells[ctrl], q=r["q"], o=r["o"])
                    p.append(
                        dict(
                            exact_loss=int(c["choice"] == "correct") - int(r["choice"] == "correct"),
                            damage=int(c["choice"] == "correct" and r["choice"] != "correct"),
                            induced_foil=int(c["choice"] == "correct" and r["choice"] == "foil"),
                            reverse_foil=int(c["choice"] == "foil" and r["choice"] == "correct"),
                            recovered=int(c["choice"] != "correct" and r["choice"] == "correct"),
                            margin_loss=c["margin"] - r["margin"],
                            gold_gain=r["gold_lp"] - c["gold_lp"],
                            rival_gain=r["foil_lp"] - c["foil_lp"],
                            relative_gain=(r["foil_lp"] - r["third_lp"])
                            - (c["foil_lp"] - c["third_lp"]),
                        )
                    )
                add(values, root + "conflict_vs_" + ctrl, {k: avg(p, lambda r: r[k]) for k in p[0]})
                values[root + "conflict_vs_" + ctrl + "/net_foil_path"] = avg(
                    p, lambda r: r["induced_foil"] - r["reverse_foil"]
                )
    if part == "core":
        for k in ("binding", "recency", "exact"):
            values[k + "_0_minus_3"] = values["d0/none/" + k] - values["d3/none/" + k]
        pairs = []
        for v in (1, -1):
            for o in (1, -1):

                def decisions(d):
                    return [
                        x["choice"]
                        for x in sorted(subset(rows, d=d, v=v, o=o), key=lambda r: -r["q"] * o)
                    ]

                early, late = decisions(0), decisions(3)
                pairs.append(
                    dict(
                        both_to_late=early == ["correct", "correct"] and late == ["foil", "correct"],
                        both_to_early=early == ["correct", "correct"] and late == ["correct", "foil"],
                        early_lost=early[0] == "correct" and late[0] == "foil",
                        late_lost=early[1] == "correct" and late[1] == "foil",
                        fixed_late=all(decisions(d) == ["foil", "correct"] for d in range(4)),
                        fixed_early=all(decisions(d) == ["correct", "foil"] for d in range(4)),
                    )
                )
        add(values, "transition", {k: avg(pairs, lambda r: r[k]) for k in pairs[0]})
    elif part == "cue":
        for k in ("binding", "recency", "exact", "foil"):
            values["cue_interaction_3_minus_0/" + k] = (
                values["d3/truth_minus_neutral/" + k] - values["d0/truth_minus_neutral/" + k]
            )
    elif part == "rival":
        for k in ("exact_loss", "induced_foil", "margin_loss", "rival_gain"):
            values["depth_interaction/" + k] = (
                values["d3/conflict_vs_agree/" + k] - values["d0/conflict_vs_agree/" + k]
            )
        values["conflict_penalty_3_minus_0"] = values["depth_interaction/exact_loss"]
    return values


def intervention(rows, part):
    acc = defaultdict(list)
    for r in rows:
        e = r["edits"]
        root = f"d{r['d']}/"
        if part == "patch":
            tags = sorted(set(key.rsplit("/", 1)[0] + "/" for key in e))
            for p in tags:
                keys = ["+++", "++-", "+-+", "+--", "-++", "-+-", "--+", "---"]
                for arm in keys + ["noise"]:
                    x = e[p + arm]
                    name = root + p + arm + "/"
                    acc[name + "delta"].append(x["delta"])
                    acc[name + "norm"].append(x["norm"])
                    if "choice" in x:
                        acc[name + "rescue"].append(
                            r["choice"] != "correct" and x["choice"] == "correct"
                        )
                        acc[name + "damage"].append(
                            r["choice"] == "correct" and x["choice"] != "correct"
                        )
                        acc[name + "exact_delta"].append(
                            int(x["choice"] == "correct") - int(r["choice"] == "correct")
                        )
                        acc[name + "invalid"].append(x["choice"] == "invalid")
                for i, factor in enumerate(("source", "digit", "slot")):
                    val = sum((1 if k[i] == "+" else -1) * e[p + k]["delta"] for k in keys) / 8
                    acc[root + p + factor + "_contrast"].append(val)
                    if "choice" in e[p + "+++"]:
                        exact = (
                            sum(
                                (1 if k[i] == "+" else -1) * (e[p + k]["choice"] == "correct")
                                for k in keys
                            )
                            / 8
                        )
                        acc[root + p + factor + "_exact_contrast"].append(exact)
                acc[root + p + "source_only_vs_noise"].append(
                    e[p + "+--"]["delta"] - e[p + "noise"]["delta"]
                )
                acc[root + p + "source_when_others_disagree"].append(
                    (e[p + "+--"]["delta"] - e[p + "---"]["delta"]) / 2
                )
        elif part == "rope":
            for key, x in e.items():
                prefix = root + key + "/"
                for m in ("delta", "kl"):
                    acc[prefix + m].append(x[m])
                acc[prefix + "recency_change"].append(-r["q"] * r["o"] * x["delta"])
                acc[prefix + "rescue"].append(r["choice"] != "correct" and x["choice"] == "correct")
                acc[prefix + "damage"].append(r["choice"] == "correct" and x["choice"] != "correct")
                acc[prefix + "invalid"].append(x["choice"] == "invalid")
                acc[prefix + "exact_delta"].append(
                    int(x["choice"] == "correct") - int(r["choice"] == "correct")
                )
            for treatment, control in (("target", "other"), ("align", "align_other")):
                delta = e[treatment]["delta"] - e[control]["delta"]
                acc[root + treatment + "/net_early_shift"].append(delta * r["q"] * r["o"])
                acc[root + treatment + "/net_binding"].append(delta)
                acc[root + treatment + "/net_exact"].append(
                    int(e[treatment]["choice"] == "correct") - int(e[control]["choice"] == "correct")
                )
        else:
            for key in e:
                if key.startswith("code/") and key.endswith("/target"):
                    tag = key[5:-7]

                    def gap(field):
                        p = field + "/" + tag + "/"
                        return e[p + "target"]["odd"] - e[p + "other"]["odd"]

                    net = gap("code") - gap("flag")
                    acc[root + tag + "/net"].append(net)
                    acc[root + tag + "/code"].append(gap("code"))
                    acc[root + tag + "/by_order"].append(net * r["q"] * r["o"])
    estimates = {k: float(np.mean(v)) for k, v in acc.items()}
    if part == "patch":
        for k in list(estimates):
            if k.endswith("/prompt/source_contrast"):
                estimates[k.replace("/prompt/", "/prompt_minus_value/")] = (
                    estimates[k] - estimates[k.replace("/prompt/", "/value/")]
                )
    if part == "rope":
        for name in ("target", "align"):
            estimates[name + "/depth_change"] = (
                estimates["d3/" + name + "/net_early_shift"]
                - estimates["d0/" + name + "/net_early_shift"]
            )
    return estimates


def trajectory(rows):
    out = {}
    for d in (0, 3):
        rr = subset(rows, d=d, cue="none")
        if d == 3:
            rewritten = subset(rows, d=3, cue="rewire")
            add(out, "d3/rewire", factors(rewritten))
            add(out, "d3/standard", factors(rr))
            both, same = [], []
            for r in rr:
                (twin,) = subset(rewritten, q=-r["q"], v=r["v"], o=r["o"], alt=r["alt"])
                both.append(twin["choice"] == r["choice"] == "correct")
                same.append(bool(twin["emitted"] is not None and twin["emitted"] == r["emitted"]))
            out["d3/rewire_both_correct"] = float(np.mean(both))
            out["d3/rewire_same_digit"] = float(np.mean(same))
        key = f"d{d}/"
        for field in ("code", "flag"):
            for metric in ("entity", "source", "late"):
                x = np.array([r[field]["source" if metric == "late" else metric] for r in rr])
                if metric == "late":
                    x *= np.array([-r["q"] * r["o"] for r in rr])[:, None, None]
                out[key + field + "/" + metric] = x.mean(0)
        for metric in ("entity", "source", "late"):
            out[key + "field_gap/" + metric] = out[key + "code/" + metric] - out[key + "flag/" + metric]
        # Use a common physical frame and keep all examples irrespective of outcome.
        late = np.asarray(
            [
                np.mean(r["code"]["source"][len(r["code"]["source"]) // 2 :], axis=0)
                * (-r["q"] * r["o"])
                for r in rr
            ]
        )
        out[key + "late_minus_prompt"] = (late - late[:, :1]).mean(0)
        out[key + "early_to_late"] = float(np.mean((late[:, 0] < 0) & (late[:, -1] > 0)))
        out[key + "late_to_early"] = float(np.mean((late[:, 0] > 0) & (late[:, -1] < 0)))
        n = [r for r in rr if r["natural"] is not None]
        out[key + "natural_coverage"] = len(n) / len(rr)
        out[key + "replay_drift"] = sum(int(r.get("drift", False)) for r in rr) / len(rr)
        if n:
            out[key + "natural_source"] = np.mean([r["natural"] for r in n], axis=0)
            out[key + "natural_late"] = np.mean(
                [np.array(r["natural"]) * (-r["q"] * r["o"]) for r in n], axis=0
            )
    return out


def estimates(items, primary=None):
    """Equal weight per task. Shared bootstrap draws within each coverage set."""
    groups = defaultdict(list)
    for k in sorted(set().union(*(x.keys() for x in items))):
        groups[tuple(i for i, r in enumerate(items) if k in r)].append(k)
    stats = {}
    for idx, keys in groups.items():
        n = len(idx)
        rng = np.random.default_rng(49031)
        w = rng.multinomial(n, np.full(n, 1 / n), size=5000) / n
        # Bound peak memory for dense grids and head scans.
        for k in keys:
            x = np.asarray([items[i][k] for i in idx], dtype=float)
            y = dict(families=n, mean=x.mean(0).tolist())
            if n > 1:
                draws = (w @ x.reshape(n, -1)).reshape((len(w),) + x.shape[1:])
                y["ci95"] = np.quantile(draws, [0.025, 0.975], axis=0).tolist()
                if k == primary:
                    y["ci98_75"] = np.quantile(draws, [0.00625, 0.99375], axis=0).tolist()
            stats[k] = y
    return stats


def report(root):
    cfg = load(root / "manifest.json")["settings"]
    if cfg["audit"]:
        raise ValueError("audit has no model results")
    part = cfg["part"]
    family_stats, all_rows = [], []
    expect = {t for t in arms(part) if part != "patch" or t[-1] != "rewire"}
    for i in range(cfg["n"]):
        rows = load(root / f"{i:05d}.json")
        keys = [tuple(r[k] for k in ("d", "q", "v", "o", "alt", "layout", "mode", "cue")) for r in rows]
        if set(keys) != expect or len(keys) != len(expect):
            raise ValueError(f"incomplete family {i}")
        if part == "trace":
            values = trajectory(rows)
        elif part in ("patch", "write", "rope"):
            values = intervention(rows, part)
        else:
            values = behavior(rows, part)
        family_stats.append(values)
        for r in rows:
            all_rows.append(
                dict(
                    family=i,
                    **{k: v for k, v in r.items() if not isinstance(v, (dict, list)) and k != "natural"},
                )
            )
    primary = PRIMARY.get(part, "").format(layer=cfg["free_layer"]) or None
    if primary and not all(primary in x for x in family_stats):
        raise ValueError(f"missing primary contrast {primary}")
    metrics = estimates(family_stats, primary)
    with (root / "family_stats.csv").open("w", newline="", encoding="utf8") as f:
        keys = sorted(set(k for row in family_stats for k, v in row.items() if np.ndim(v) == 0))
        w = csv.DictWriter(f, fieldnames=["family"] + keys)
        w.writeheader()
        for i, row in enumerate(family_stats):
            w.writerow(dict(family=i, **{k: row.get(k) for k in keys}))
    with (root / "paired.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=sorted(set().union(*(r.keys() for r in all_rows))))
        w.writeheader()
        w.writerows(all_rows)
    summary = dict(settings=cfg, rows=len(all_rows), primary=primary, estimates=metrics)
    (root / "summary.json").write_text(json.dumps(summary, allow_nan=False), encoding="utf8")
    print(root, part, len(all_rows), metrics.get(primary, "exploratory"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
