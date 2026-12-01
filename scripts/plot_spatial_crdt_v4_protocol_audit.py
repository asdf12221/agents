#!/usr/bin/env python3
"""Plot the held-out four-robot test and pooled order/repair diagnostics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def bars(ax, title, labels, values, shown, colors, limit):
    positions = list(range(len(values)))
    ax.barh(positions, values, height=.54, color=colors)
    ax.set_yticks(positions, labels)
    ax.set_xlim(0, limit)
    ax.invert_yaxis()
    for i, (v, label) in enumerate(zip(values, shown)):
        ax.text(v + limit*.025, i, label, va="center", fontsize=9)
    ax.set_title(title, loc="left", weight="bold", fontsize=11)
    ax.grid(axis="x", alpha=.22)
    ax.set_axisbelow(True)
    for edge in ("top", "right", "left"):
        ax.spines[edge].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=9)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    out = json.loads((a.root / "summary.json").read_text())
    new = out["egoteam-4-new"]["modes"]
    pooled = out["egoteam-4-pooled"]["modes"]
    old, domain = (new[key] for key in ("commcp_gate", "commcp_domain"))
    full, strict, audit = (pooled[key] for key in ("full_original", "spatial_crdt_strict", "crdt_audit_only"))
    fig, ax = plt.subplots(1, 3, figsize=(13.8, 3.0), layout="constrained")
    fig.suptitle("SpatialCRDT v4 | EgoTeam Habitat, frozen Qwen3-VL-8B", weight="bold", fontsize=13)
    gray, blue, purple = "#9ca6b0", "#467aa0", "#996CA4"
    series = [old, domain]
    bars(ax[0], "A  Gate accuracy, held-out", ["Object-pair calibration", "EgoTeam development"],
         [r["correct"] for r in series],
         [f"{r['correct']}/{r['n']}" for r in series], [gray, blue], 32)
    ax[0].set_xlabel("Questions answered correctly")
    series = [pooled[k] for k in ("lww_overwrite", "lww_reverse", "crdt_raw")]
    bars(ax[1], "B  Arrival order, pooled", ["LWW forward", "LWW reverse", "CRDT Raw (both)"],
         [r["correct"] for r in series], [f"{r['correct']}/{r['n']}" for r in series], [purple, purple, blue], 48)
    ax[1].set_xlabel("Questions answered correctly")
    series = [full, strict, audit]
    bars(ax[2], "C  Round-1 use, pooled", ["Original Full", "Strict repair", "Audit-only"],
         [r["repair_questions"] for r in series],
         [f"{r['repair_questions']}/{r['n']}" for r in series], [gray, blue, gray], 48)
    ax[2].set_xlabel("Questions with Round-1 dispatch")
    for ext in ("svg", "pdf"):
        fig.savefig(a.root / f"protocol-audit.{ext}")
    svg = a.root / "protocol-audit.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    main()
