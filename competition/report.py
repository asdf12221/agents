"""Paired, family-clustered inference from complete checkpoints."""

from collections import Counter
from importlib import import_module
import numpy as np
from mechanisms.stats import read, write
from retention.report import Estimates
from recovery.report import csv_out
from recovery.storage import read_batch
from .design import assignment, causal, ident, STAGES
from .metrics import flatten, source_groups

TARGETS = {
    "natural": {
        "base/far_a_R": 1,
        "base/far_m_R": -1,
        "assigned/a_adjusted_R": 1,
        "assigned/s_adjusted_net": 1,
    },
    "source": {"base/specific_R": 1, "blocks/spacing_late": 1},
}
FOCUS = (
    "actual",
    "eligible",
    "R",
    "C",
    "B",
    "top",
    "pref",
    "far_a_R",
    "far_m_R",
    "far_m_B",
    "opposed",
    "mid_bias",
    "mid_to_end",
    "mlp_counters_mid",
    "far_m_x",
    "far_m_y",
    "far_a_x",
    "far_a_y",
    "predicted_order",
    "far_a_lens_R",
    "far_m_lens_R",
    "net_R",
    "both_helped_by_m",
    "a_down_net",
    "a_up_net",
    "m_down_net",
    "m_up_net",
    "s_down_net",
    "s_up_net",
    "a_adjusted_R",
    "s_adjusted_net",
    "a_adjusted_net",
    "m_adjusted_R",
    "s_adjusted_B",
    "feedback_R",
    "interaction_net",
    "specific_R",
    "specific_net",
    "specific_align_R",
    "swap_net",
    "swap_R",
    "align_R",
    "all_swap_R",
    "other_swap_R",
    "a_down_rescue",
    "a_up_harm",
    "m_down_harm",
    "s_down_harm",
    "s_up_rescue",
    "a_down_m_up_net",
    "a_up_m_down_net",
) + tuple(
    tag + "_excess_" + measure
    for tag in "ams"
    for measure in (
        "rescue",
        "harm",
        "induce_early",
        "fix_early",
        "induce_late",
        "fix_late",
    )
)


def validate(batch, i, meta):
    cfg = meta["settings"]
    study = cfg["study"]
    seen = set()
    for r in batch:
        m = r["meta"]
        idx = ident(r)
        if idx in seen or m["family"] != i or len(r["signature"]) != 2:
            raise ValueError("Bad family or repeated cell")
        seen.add(idx)
        if cfg["audit"]:
            continue
        b = r["base"]
        if len(b) != 2 or r["eligible"] != (
            all(t["ok"] for t in b) and b[0]["pre"] == b[1]["pre"]
        ):
            raise ValueError("Bad pair eligibility")
        if study == "natural":
            if r["eligible"] and (
                len(r["trace"]) != 2
                or any(len(t["direct"]) != meta["layers"] for t in r["trace"])
            ):
                raise ValueError("Incomplete natural trace")
            assigned = r["aligned"] and causal(m)
        else:
            assigned = r["eligible"] and m["layout"] == "wide"
        expected = (
            set(import_module("competition." + study).ARMS) if assigned else set()
        )
        if set(r["arms"]) != expected:
            raise ValueError("Incomplete edits")
        for outcomes in r["arms"].values():
            if len(outcomes) != 2 or any(
                "tokens" not in x or "margin" not in x for x in outcomes
            ):
                raise ValueError("Missing outcome")
    if seen != assignment(i, study):
        raise ValueError("Missing task variant")
    if study == "natural" and not cfg["audit"]:
        for r in batch:
            m = r["meta"]
            twin = next(
                t
                for t in batch
                if all(t["meta"][k] == m[k] for k in ("d", "v", "schema", "alt"))
                and t["meta"]["o"] != m["o"]
            )
            if r["aligned"] != (
                r["eligible"]
                and twin["eligible"]
                and r["base"][0]["pre"] == twin["base"][0]["pre"]
            ):
                raise ValueError("Order twin drift")


def load(folder, hashes):
    meta = read(folder / "manifest.json")
    cfg = meta["settings"]
    if (
        meta["hashes"] != hashes
        or not (meta["weights"] or cfg["audit"])
        or tuple((cfg["n"], cfg["seed"])) != STAGES[cfg["stage"]]
    ):
        raise ValueError("Code, split or weights mismatch")
    rows, signatures = {}, {}
    counts = Counter()
    seen = set()
    for i in range(cfg["n"]):
        batch = read_batch(folder / f"{i:05d}.json.gz")
        validate(batch, i, meta)
        histories = {t["meta"]["history"] for t in batch}
        if histories & seen:
            raise ValueError("Repeated history across tasks")
        seen.update(histories)
        for t in batch:
            k = (i, ident(t))
            signatures[k] = t["signature"]
            if not cfg["audit"]:
                rows[k] = flatten(t, meta)
                for b in t["base"]:
                    counts[b["reason"] + "/" + b["choice"]] += 1
    return meta, signatures, rows, counts


def aggregate(est, z, name, fields=None):
    for k in fields if fields is not None else z:
        if k not in ("family", "d", "v", "o", "alt", "rank") and isinstance(
            z.get(k), (int, float)
        ):
            est.add(z["family"], name + "/" + k, z[k])


def groups(z):
    if z["d"]:
        return ["hop3"]
    if z["layout"] != "wide":
        return [z["layout"]]
    g = ["base", z["schema"]]
    if z.get("assigned"):
        g += ["assigned", "assigned_" + z["schema"]]
    if z.get("assigned"):
        g.append("original_success" if z["actual"] else "original_failure")
        if z["early_choice"] == "foil":
            g.append("early_foil")
        if z["late_choice"] == "foil":
            g.append("late_foil")
    if z.get("event"):
        g.append("mid_" + z["mid_state"])
        g.append(z["event"])
        if z["off"]:
            g += ["off", "off_success" if z["actual"] else "off_failure"]
    return g


def quality(rows, study):
    rates = {}
    for k in ("code", "flag"):
        v = [
            z for z in rows if not z["d"] and z["schema"] == k and z["layout"] == "wide"
        ]
        rates[k] = sum(z["eligible"] for z in v) / len(v)
        if study == "natural":
            a = [z for z in v if z["assigned"]]
            rates["aligned_" + k] = sum(z["treated"] for z in a) / len(a)
        else:
            blocks = source_groups([z for z in rows if z["schema"] == k])
            rates["blocks_" + k] = sum(z["complete"] for z in blocks) / len(blocks)
    return rates


def screens(est, cfg, rates, metrics):
    # 6 two-sided Qwen3-8B tests. Other models are replication estimates only.
    n = cfg["n"]
    w = np.random.default_rng(49031).multinomial(n, np.full(n, 1 / n), 5000)
    out = {}
    for k, sign in TARGETS[cfg["study"]].items():
        item = metrics.get(k, {})
        rate = (
            min(rates["code"], rates["flag"])
            if k.startswith("base/")
            else min(rates.values())
        )
        ok = (
            cfg["stage"] == "validate"
            and rate >= 0.95
            and item.get("families", 0) >= 32
            and "ci95" in item
        )
        if k.startswith("assigned/"):
            dose = "assigned/" + k.split("/")[1][0] + "_dose_gap"
            ok = ok and metrics.get(dose, {}).get("mean", 1) <= 0.1
        ci = None
        if "ci95" in item:
            a, b = (w @ est.d[k]).T
            ci = np.quantile(a[b > 0] / b[b > 0], [0.025 / 6, 1 - 0.025 / 6]).tolist()
        out[k] = dict(
            ci_familywise=ci,
            sign=sign,
            screen="not_evaluable"
            if not ok
            else "aligned"
            if min(sign * x for x in ci) > 0
            else "unresolved",
        )
    return out


def report(folder, hashes):
    meta, _, table, counts = load(folder, hashes)
    cfg = meta["settings"]
    if cfg["audit"]:
        raise ValueError("Audit contains no outcomes")
    est = Estimates(cfg["n"])
    rows = list(table.values())
    for z in rows:
        for g in groups(z):
            aggregate(
                est, z, g, None if g in ("base", "assigned", "off", "hop3") else FOCUS
            )
    if cfg["study"] == "source":
        blocks = source_groups(rows)
        csv_out(folder / "blocks.csv", blocks)
        for b in blocks:
            aggregate(est, b, "blocks")
    if cfg["study"] == "natural":
        # Keep layer estimates separate from the preregistered window averages.
        layers = Estimates(cfg["n"])
        for i in range(cfg["n"]):
            for r in read_batch(folder / f"{i:05d}.json.gz"):
                if not r["eligible"]:
                    continue
                a, b = r["trace"]
                for j, (u, v) in enumerate(zip(a["direct"], b["direct"])):
                    for k, tag in enumerate("am"):
                        pre = f"d{r['meta']['d']}/L{j}/{tag}_"
                        layers.add(i, pre + "R", (v[k] - u[k]) / 2)
                        layers.add(i, pre + "B", (v[k] + u[k]) / 2)
        write(folder / "layers.json", layers.finish())
    csv_out(folder / "pairs.csv", rows)
    rates = quality(rows, cfg["study"])
    metrics = est.finish()
    screen = screens(est, cfg, rates, metrics)
    write(
        folder / "summary.json",
        dict(coverage=rates, metrics=metrics, screen=screen, diagnostics=counts),
    )
    print(folder, rates, screen)


def compare(left, right, out, hashes):
    a, ids, x, _ = load(left, hashes)
    b, other, y, _ = load(right, hashes)
    if ids != other or any(a[k] != b[k] for k in ("settings", "hf", "torch")):
        raise ValueError("Different tasks or runtime")
    cfg = a["settings"]
    if cfg["audit"]:
        print("Matched", len(ids), left, right)
        return
    if sorted(a["weights"].values()) == sorted(b["weights"].values()):
        raise ValueError("Same weights")
    est = Estimates(cfg["n"])
    for k, r in x.items():
        s = y[k]
        paired = {t: r[t] - s[t] for t in FOCUS if t in r and t in s}
        paired["family"] = r["family"]
        paired["common"] = int(r["eligible"] and s["eligible"])
        paired["both_treated"] = int(r["treated"] and s["treated"])
        for g in set(groups(r)) & set(groups(s)):
            aggregate(est, paired, g)
    if cfg["study"] == "source":
        for lft, rgt in zip(source_groups(x.values()), source_groups(y.values())):
            if (lft["family"], lft["schema"]) != (rgt["family"], rgt["schema"]):
                raise ValueError("Wrong blocks")
            est.add(lft["family"], "blocks/common", lft["complete"] * rgt["complete"])
            for k in (
                "spacing_late",
                "distance_late",
                "wide_late",
                "late_vs_digit",
                "late_vs_letter",
            ):
                if k in lft and k in rgt:
                    est.add(lft["family"], "blocks/" + k, lft[k] - rgt[k])
    dest = (
        out
        / "comparison"
        / left.name
        / (left.parent.name + "_minus_" + right.parent.name)
    )
    dest.mkdir(exist_ok=True, parents=True)
    metrics = est.finish()
    write(
        dest / "comparison.json",
        dict(
            left=a,
            right=b,
            metrics=metrics,
            quality=[quality(list(t.values()), cfg["study"]) for t in (x, y)],
        ),
    )
    print(dest)
