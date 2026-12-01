#!/usr/bin/env python3
"""Plot v4 accuracy and communication accounting from audited summaries."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


CASES = (("vsi40", "VSI-Bench (Qwen3-VL 4B)"), ("rendered40", "Rendered-GT (Qwen3-VL 8B)"),
         ("mario200", "MaRiO (Qwen3-VL 8B)"))
CONDITIONS = (
    ("none/default/single_view", "Anchor only"),
    ("none/default/centralized_concat", "All RGB"),
    ("none/default/nl_debate", "Text debate"),
    ("none/default/crdt_raw", "Raw CRDT"),
    ("none/default/crdt_audit_only", "Audit only"),
    ("none/default/spatial_crdt_full", "v4 full"),
    ("none/no_anchor/spatial_crdt_full", "No anchor RGB / hint"),
    ("none/no_queries/spatial_crdt_full", "No independent query trigger"),
    ("none/verbose/spatial_crdt_full", "Verbose Patch"),
    ("none/no_dots/spatial_crdt_full", "Hide relation dots"),
    ("gt_oracle/default/spatial_crdt_full", "Oracle camera poses"),
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 5.8), sharey=True, layout="constrained")
    for ax, (case, title) in zip(axes, CASES):
        groups = json.loads((args.run / f"{case}-summary.json").read_text())["groups"]
        for i, (k, label) in enumerate(CONDITIONS):
            row = groups.get("discrete_bearing/" + k)
            if row is None:
                continue
            c = row["counts"]
            pct = 100 * c["correct"] / c["n"]
            ax.barh(i, pct, color="#207875" if label == "v4 full" else "#a3b8c3", height=0.63)
            ax.text(pct + 1, i, f"{c['correct']}/{c['n']}", va="center", fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set(yticks=list(range(len(CONDITIONS))), yticklabels=[label for _, label in CONDITIONS],
               ylim=(len(CONDITIONS) - 0.5, -0.5), xlim=(0, 100), xlabel="Strict MCQ accuracy (%)")
        ax.grid(axis="x", color="#dddddd", linewidth=0.65)
        ax.set_axisbelow(True)
    fig.suptitle("SpatialCRDT v4 Step 1: matched-sample ablations", fontweight="bold")
    for fmt in ("png", "svg"):
        fig.savefig(args.run / f"accuracy-ablation.{fmt}", dpi=175)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.5), sharey=True, layout="constrained")
    for ax, (case, title) in zip(axes, CASES):
        groups = json.loads((args.run / f"{case}-summary.json").read_text())["groups"]
        choices = [(k, label) for k, label in CONDITIONS if k not in ("none/default/single_view", "none/default/centralized_concat",
                                                                      "none/default/crdt_raw", "none/no_anchor/spatial_crdt_full",
                                                                      "none/no_dots/spatial_crdt_full", "gt_oracle/default/spatial_crdt_full")]
        colors = ["#4d6380", "#207875", "#b25232", "#76569e", "#3f6d94"]
        for i, (k, label) in enumerate(choices):
            row = groups.get("discrete_bearing/" + k)
            if row is None:
                continue
            c = row["counts"]
            x = sum(row["mean_tokens"].values())
            ax.scatter(x, 100*c["correct"]/c["n"], color=colors[i], s=55, label=label)
        ax.set_title(title, fontsize=11)
        ax.set(xlabel="Measured text tokens / question")
        ax.grid(color="#dddddd", linewidth=0.65)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Strict MCQ accuracy (%)")
    # MaRiO has all shown conditions; its legend serves all panels.
    axes[-1].legend(loc="best", fontsize=8)
    fig.suptitle("Measured text payload: accepted Patch + repair requests (or debate text)", fontweight="bold")
    for fmt in ("png", "svg"):
        fig.savefig(args.run / f"text-accuracy.{fmt}", dpi=175)


if __name__ == "__main__":
    main()
