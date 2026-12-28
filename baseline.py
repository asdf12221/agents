"""Read the frozen Dual-HR baseline or compare arms in new v5 summaries. CPU only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / "baseline.json").read_text(encoding="utf-8"))
COUNTS = ("poll_ok", "clean_ok", "both_ok", "rescue", "harm", "clean_harm", "induced_rescued")


def read_cohorts(paths, dataset, split):
    cohorts = {}
    selected_batch = None
    for path in paths:
        raw = json.loads(path.read_text(encoding="utf-8"))
        model = raw["model"]
        if raw["dataset"] != dataset or model in cohorts:
            raise ValueError(f"{path}: expected {dataset}, one summary per model")
        batch = raw["batch"] if split == "all" else split
        if selected_batch is not None and batch != selected_batch:
            raise ValueError(f"{path}: cannot pool {batch} with {selected_batch}")
        selected_batch = batch
        if split == "all" or raw["batch"] == split:
            table = raw["all"]
        else:
            table = raw.get("by_split", {}).get(split)
        if not table or not table["n"]:
            raise ValueError(f"{path}: no observations for {split}")
        v = table["arms"]["vanilla"]
        if v["clean_ok"] - v["both_ok"] != table["induced_n"]:
            raise ValueError(f"{path}: inconsistent induced denominator")
        cohorts[model] = table
    return cohorts


def totals(cohorts, arm, regime):
    key = arm if arm == "vanilla" else f"{arm}_{regime}"
    out = dict.fromkeys(("n", "induced_n", *COUNTS), 0)
    for model, table in cohorts.items():
        if key not in table["arms"]:
            raise ValueError(f"{model}: no {key} arm in this run")
        row = table["arms"][key]
        v = table["arms"]["vanilla"]
        if row["poll_ok"] - v["poll_ok"] != row["rescue"] - row["harm"]:
            raise ValueError(f"{model}: inconsistent rescue counts for {key}")
        if not (0 <= row["induced_rescued"] <= min(row["rescue"], table["induced_n"])):
            raise ValueError(f"{model}: inconsistent induced rescues for {key}")
        for col in COUNTS:
            out[col] += row[col]
        out["n"] += table["n"]
        out["induced_n"] += table["induced_n"]
    out["comb"] = 50.0 * (out["poll_ok"] + out["clean_ok"]) / out["n"]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=SPEC["primary_dataset"], choices=SPEC["reference_files"])
    parser.add_argument("--regime", choices=SPEC["regimes"])
    parser.add_argument("--split", choices=("all", "pilot", "check", "fresh"), default="all")
    parser.add_argument("--summary", type=Path, action="append", help="New v5 summary.json, repeat per model")
    parser.add_argument("--compare", action="append", help="Arm stem without _in or _out, replaces optional controls")
    parser.add_argument("--by-model", action="store_true")
    args = parser.parse_args()
    paths = args.summary or [ROOT / SPEC["reference_dir"] / f for f in SPEC["reference_files"][args.dataset]]
    controls = args.compare or (["vanilla"] if args.summary else SPEC["controls"])
    names = list(dict.fromkeys(["vanilla", *controls, SPEC["arm"]]))
    try:
        cohorts = read_cohorts(paths, args.dataset, args.split)
        groups = [(key, {key: row}) for key, row in cohorts.items()] if args.by_model else [("pooled", cohorts)]
        for label, group in groups:
            for regime in [args.regime] if args.regime else SPEC["regimes"]:
                v = totals(group, "vanilla", regime)
                base = totals(group, SPEC["arm"], regime)
                print(f"{args.dataset} {args.split} {regime} {label} n={v['n']} models={','.join(group)}")
                print("arm                            P    C    B    R/H   CH   IR/n    Comb    vs V   vs HR (pp)")
                for arm in names:
                    t = totals(group, arm, regime)
                    rh = f"{t['rescue']}/{t['harm']}"
                    ir = f"{t['induced_rescued']}/{t['induced_n']}"
                    print(f"{arm:28} {t['poll_ok']:4} {t['clean_ok']:4} {t['both_ok']:4} "
                          f"{rh:>6} {t['clean_harm']:4} {ir:>6} {t['comb']:7.2f}% "
                          f"{t['comb'] - v['comb']:+7.2f} {t['comb'] - base['comb']:+7.2f}")
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
