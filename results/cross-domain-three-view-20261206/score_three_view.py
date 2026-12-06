import argparse
import json
from math import exp, log
from pathlib import Path
import random


MASKS = (1, 2, 4, 3, 5, 6, 7)
NAMES = ("A", "B", "C", "AB", "AC", "BC", "ABC")


def candidates(mask, counts, left):
    if mask > 7:
        yield tuple(sum(counts[m-1] for m in range(1, 8) if (m & k) == k)
                    for k in MASKS), sum(counts)
        return
    for count in range(left + 1):
        yield from candidates(mask + 1, counts + [count], left - count)


def stable_add(a, b):
    if a == float("-inf"):
        return b
    maximum = max(a, b)
    return maximum + log(exp(a-maximum) + exp(b-maximum))


def estimate(row, worlds, sizes, ask):
    obs = row["predictions"]
    # Composite likelihood over count queries. Equal prior mass per total,
    # uniform over compatible visibility assignments conditional on the total.
    columns = [obs[name]["logits"] for name in NAMES[:7 if ask else 6]]
    totals = [float("-inf")] * 10
    for signature, total in worlds:
        value = sum(logits[signature[i]] for i, logits in enumerate(columns))
        totals[total] = stable_add(totals[total], value)
    return [score - log(sizes[k]) for k, score in enumerate(totals)]


def margin(values):
    first, second, *_ = sorted(values, reverse=True)
    return first - second


def hard_interval(row):
    x = row["predictions"]
    a, b, c, ab, ac, bc = [x[name]["digit"] for name in NAMES[:6]]
    base = a+b+c-ab-ac-bc
    low = max(0, ab+ac-a, ab+bc-b, ac+bc-c)
    high = min(ab, ac, bc)
    return None if low > high else (base+low, base+high)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.predictions.read_text().splitlines()]
    worlds = list(candidates(1, [], 9))
    sizes = [sum(total == k for _, total in worlds) for k in range(10)]
    for row in rows:
        row["hard_interval"] = hard_interval(row)
        row["pairwise"] = estimate(row, worlds, sizes, False)
        row["all_queries"] = estimate(row, worlds, sizes, True)
    budget = max(1, round(0.2*len(rows)))
    random_order = rows.copy()
    random.Random(4251).shuffle(random_order)
    active = sorted(rows, key=lambda row: margin(row["pairwise"]))
    width = sorted(rows, key=lambda row: (
        1 if row["hard_interval"] is None else 0,
        0 if row["hard_interval"] is None else row["hard_interval"][0]-row["hard_interval"][1],
        margin(row["pairwise"]),
    ))
    def choose(order):
        probed = {r["scene"] for r in order[:budget]}
        return lambda row: peak(row["all_queries"] if row["scene"] in probed else row["pairwise"])
    def peak(scores):
        return max(range(10), key=scores.__getitem__)
    methods = {
        "direct": lambda r: r["predictions"]["union"]["digit"],
        "max_single": lambda r: max(r["predictions"][k]["digit"] for k in "ABC"),
        "soft_pairwise": lambda r: peak(r["pairwise"]),
        "soft_all_queries": lambda r: peak(r["all_queries"]),
        "extra_random": choose(random_order),
        "extra_low_margin": choose(active),
        "extra_interval_width": choose(width),
    }
    def report(group):
        return {
            "n": len(group),
            "hard_infeasible": sum(r["hard_interval"] is None for r in group),
            "hard_covered": sum(r["hard_interval"] is not None
                                and r["hard_interval"][0] <= r["truth"]["union"] <= r["hard_interval"][1]
                                for r in group),
            "controls": {k: sum(r["truth"][k] == r["predictions"][k]["digit"] for r in group)
                         for k in (*NAMES, "union")},
            "methods": {name: {
                "exact": sum(predict(r) == r["truth"]["union"] for r in group),
                "mae": sum(abs(predict(r)-r["truth"]["union"]) for r in group)/len(group)
            } for name, predict in methods.items()},
        }
    result = {"budget": budget, "all": report(rows),
              "ambiguous_matched_pair": report([r for r in rows if r["scene"] < 16])}
    if any(r["scene"] >= 16 for r in rows):
        result["other_scenes"] = report([r for r in rows if r["scene"] >= 16])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
