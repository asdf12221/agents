"""Reanalyse agents@d3e320b, with Python 3.11+ and NumPy.

Run python recount.py /path/to/agents. Defaults to this repository.
Uses only existing summaries and historical pairs. Does not run models.
All tests are exploratory. Intervals are marginal, with base tasks resampled.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("repo", nargs="?", type=Path, default=OUT.parents[1])
root = parser.parse_args().repo.resolve()
sys.path.insert(0, str(root / "experiments" / "histoflow_h123"))
from binding_data import make_group  # noqa: E402
from pollution_history import historical, placement  # noqa: E402

seed = 130901
models = {"1.7B": "qwen1_7b", "4B": "qwen4b", "8B": "qwen8b"}
group = [list(make_group(seed, i, "similar", "copy", 6))[3] for i in range(24)]
first = np.array([r["trusted"] < r["trusted_other"] for r in group])
if first.sum() != 13:
    raise ValueError("Unexpected layout. Check generator revision.")


def boot(x, y=None):
    # A paired effect is formed within family before calling boot(x).
    # Pass two arrays only for disjoint layout groups.
    rng = np.random.default_rng(49031)

    def draws(v):
        n = len(v)
        w = rng.multinomial(n, np.full(n, 1 / n), size=20000)
        return (w @ v) / n

    stat, samples = x.mean(), draws(x)
    if y is not None:
        stat -= y.mean()
        samples -= draws(y)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return np.round([stat, lo, hi], 5).tolist()


def load_part(model, part):
    path = (
        root / "results/source_control" / ("Qwen3-" + model) / "pilot-native-g6-s130901-n24" / part
    )
    cfg = json.loads((path / "summary.json").read_text(encoding="utf8"))["settings"]
    if (cfg["seed"], cfg["n"], cfg["part"], cfg["gap"], cfg["style"], cfg["audit"]) != (
        seed,
        24,
        part,
        6,
        "native",
        False,
    ) or Path(cfg["model"]).name != "Qwen3-" + model:
        raise ValueError(f"Unexpected settings for {path}")
    with (path / "family_stats.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if [int(r["family"]) for r in rows] != list(range(24)):
        raise ValueError(f"Incomplete task IDs for {part}")
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != "family"}


def old_pairs(name):
    path = root / "results/source_study" / name / "confirm/run"
    list(historical(path))  # checks settings, source IDs, factorial grid and output totals
    with (path / "paired.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = {
            (int(r["family"]), int(r["depth"]), int(r["query"])): r for r in csv.DictReader(file)
        }
    mask = np.array([placement(i)[1] for i in range(96)])
    result = {}
    for d in (0, 3):
        ans = [[rows[i, d, q] for q in (1, -1)] for i in range(96)]
        margin = np.array([[float(v["margin"]) for v in pair] for pair in ans]).mean(1)
        correct = np.array([[v["choice"] == "correct" for v in pair] for pair in ans])
        result[d] = (margin, correct)
    diff = result[0][0] - result[3][0]
    acc_diff = result[0][1].mean(1) - result[3][1].mean(1)
    direct = result[0][1]
    return dict(
        n_first_second=[int(mask.sum()), int((~mask).sum())],
        direct_both_correct=[int(direct[k].all(1).sum()) for k in (mask, ~mask)],
        direct_early_correct=[int(direct[k, 0].sum()) for k in (mask, ~mask)],
        depth_by_layout_margin=boot(diff[mask], diff[~mask]),
        depth_by_layout_accuracy=boot(acc_diff[mask], acc_diff[~mask]),
    )


def grouped(v):
    return {
        "pooled": boot(v),
        "first": boot(v[first]),
        "second": boot(v[~first]),
        "second_minus_first": boot(v[~first], v[first]),
        "first_negative": int((v[first] < 0).sum()),
        "second_positive": int((v[~first] > 0).sum()),
        "min_second_minus_max_first": float(v[~first].min() - v[first].max()),
    }


def count(v, factor):
    if not np.allclose(v * factor, np.round(v * factor)):
        raise ValueError("Noninteger counts")
    return int(round(v.sum() * factor))


def summary(model, data):
    r, c, o = (load_part(model, part) for part in ("rope", "cue", "order"))
    result = {"old96": old_pairs(models[model])}
    for d in (0, 3):
        p = f"d{d}/"
        for metric in ("binding", "recency", "early", "late", "exact", "late_choice"):
            np.testing.assert_allclose(
                np.where(first, o[p + "split/" + metric], o[p + "reverse/" + metric]),
                o[p + "target_first/" + metric],
                rtol=0,
                atol=1e-10,
            )
            np.testing.assert_allclose(
                np.where(first, o[p + "reverse/" + metric], o[p + "split/" + metric]),
                o[p + "target_second/" + metric],
                rtol=0,
                atol=1e-10,
            )
        # Original early candidate minus original late candidate, regardless of gold.
        raw = -r[p + "target/recency_change"]
        middle = -r[p + "align/recency_change"]
        other = -r[p + "other/recency_change"]
        middle_other = -r[p + "align_other/recency_change"]
        net, midnet = raw - other, middle - middle_other
        np.testing.assert_allclose(net, r[p + "target/net_early_shift"])
        np.testing.assert_allclose(midnet, r[p + "align/net_early_shift"])
        np.testing.assert_allclose(r[p + "sham/recency_change"], 0, atol=1e-6)
        np.testing.assert_allclose(r[p + "sham/rescue"] + r[p + "sham/damage"], 0)
        ref = {
            k: grouped(v)
            for k, v in {
                "raw_swap": raw,
                "control_swap": other,
                "net_swap": net,
                "raw_align": middle,
                "net_align": midnet,
                "midpoint_deviation_raw": middle - 0.5 * raw,
                "midpoint_deviation_control": middle_other - 0.5 * other,
                "midpoint_deviation_net": midnet - 0.5 * net,
                "cue_half_difference": c[p + "truth_minus_wrong/binding"] / 2,
                "net_exact_swap": r[p + "target/net_exact"],
            }.items()
        }
        # Within the order experiment both placements are observed for all 24 tasks.
        for slot, mask in (("first", first), ("second", ~first)):
            stem = p + "target_" + slot + "/"
            ref[slot] = dict(
                order_counts_early_late_total=[
                    count(o[stem + k], n) for k, n in [("early", 2), ("late", 2), ("exact", 4)]
                ],
                order_invalid=count(o[stem + "invalid"], 4),
                order_other=count(o[stem + "other"], 4),
                swap_changes={
                    arm: [
                        count(r[p + arm + "/" + k][mask], 8)
                        for k in ("rescue", "damage", "invalid")
                    ]
                    for arm in ("target", "other", "align", "align_other")
                },
                change_rate=boot((r[p + "target/rescue"] + r[p + "target/damage"])[mask]),
            )
            if model != "1.7B":
                # Bounds on matching the explicit hint in BOTH truth and wrong arms,
                # from 4 trials within each family x requested-side cell.
                for arm in ("truth", "wrong"):
                    np.testing.assert_allclose(c[p + arm + "/exact"] + c[p + arm + "/foil"], 1)
                low = high = 0
                for side in ("early", "late"):
                    truth = c[p + "truth/" + side][mask]
                    wrong = c[p + "wrong/" + side][mask]
                    low += count(np.maximum(truth - wrong, 0), 4)
                    high += count(np.minimum(truth, 1 - wrong), 4)
                ref[slot]["obeys_both_hints_min_max_n"] = [low, high, 8 * int(mask.sum())]
        ref["order_first_minus_second"] = {
            k: boot(o[p + "first_minus_second/" + k]) for k in ("binding", "exact", "early", "late")
        }
        result[f"d{d}"] = ref
        for i in range(24):
            data.append(
                dict(
                    model=model,
                    depth=d,
                    family=i,
                    slot=1 if first[i] else 2,
                    swap_raw=raw[i],
                    swap_other=other[i],
                    swap_net=net[i],
                    align_raw=middle[i],
                    align_other=middle_other[i],
                    align_net=midnet[i],
                    midpoint_raw=middle[i] - 0.5 * raw[i],
                    midpoint_net=midnet[i] - 0.5 * net[i],
                    layout_binding_first=o[p + "target_first/binding"][i],
                    layout_binding_second=o[p + "target_second/binding"][i],
                    correct_first=round(4 * o[p + "target_first/exact"][i]),
                    correct_second=round(4 * o[p + "target_second/exact"][i]),
                    rescue_swap=round(8 * r[p + "target/rescue"][i]),
                    damage_swap=round(8 * r[p + "target/damage"][i]),
                )
            )
    result["paired_layout_by_depth"] = {
        k: boot(o["d0/first_minus_second/" + k] - o["d3/first_minus_second/" + k])
        for k in ("binding", "exact", "early", "late")
    }
    result["net_accuracy_swap_3_minus_0"] = boot(
        r["d3/target/net_exact"] - r["d0/target/net_exact"]
    )
    return result


records = []
stats = {k: summary(k, records) for k in models}
with (OUT / "families.csv").open("w", newline="", encoding="utf8") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
(OUT / "estimates.json").write_text(json.dumps(stats, indent=2, allow_nan=False), encoding="utf8")
for k, v in stats.items():
    print(k, "swap first, second", v["d0"]["net_swap"]["first"], v["d0"]["net_swap"]["second"])
    print("layout x depth", v["paired_layout_by_depth"], "old", v["old96"])
print(
    "Intervals [mean, lower, upper]. order denominators 48,48,96. swap_changes counts rescue,damage,invalid."
)
