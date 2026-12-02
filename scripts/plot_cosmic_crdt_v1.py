#!/usr/bin/env python3
"""Plot same-sample COSMIC accuracy and paired effect intervals."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("folder",type=Path)
a = p.parse_args()
d = json.loads((a.folder/"aggregate.json").read_text())
labels = {"single_view":"Single view","nl_dialogue":"Natural language","board_lww":"Board LWW",
          "board_crdt":"Board CRDT","both_views":"Both views"}
keys = list(labels)
colors = ["#7d8da3","#bf774c","#547493","#267e6a","#b5bac5"]
fig, (ax1,ax2) = plt.subplots(1,2,figsize=(9.6,3.75), layout="constrained")
x = [100*d["modes"][m]["acc"] for m in keys]
bars=ax1.barh(list(labels.values()),x,color=colors)
ax1.invert_yaxis()
ax1.set_xlim(0,max(x)+13)
ax1.set(xlabel="Correct answers (%)",title=f"COSMIC — {d['n']} questions")
ax1.bar_label(bars,fmt="%.1f%%",padding=3)
paired = [m for m in keys if m != "board_crdt"]
for j,m in enumerate(paired):
    e=d["crdt_vs"][m]
    lo,hi=e["scene_cluster_ci95_pp"]
    ax2.hlines(j,lo,hi,color=colors[keys.index(m)],linewidth=2)
    ax2.scatter(e["delta_pp"],j,color=colors[keys.index(m)],s=36,zorder=3)
ax2.axvline(0,linestyle="--",color="#727985",linewidth=1)
ax2.set_yticks(range(len(paired)),[labels[m] for m in paired])
ax2.invert_yaxis()
ax2.set(xlabel="Board CRDT minus baseline (percentage points)",title="Matched effect, 95% scene bootstrap")
for ax in (ax1,ax2):
    ax.grid(axis="x",alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[["top","right"]].set_visible(False)
fig.savefig(a.folder/"accuracy.svg",metadata={"Date":None})
