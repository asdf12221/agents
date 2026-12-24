"""Post-hoc four-source retrieval only. No gold labels are used in the scores."""
import json
from collections import Counter
from pathlib import Path
import numpy as np


def hit(scores, target):
    winners = scores == scores.max()
    return float(winners[target]) / int(winners.sum())


def summarize(path):
    rows = json.loads(path.read_text(encoding="utf8"))
    counts = Counter()
    for row in rows:
        layers = row["mlp"][-1]  # Before generating the field value.
        signed = np.asarray([layer["signed"] for layer in layers], dtype=float)
        gain = np.asarray([layer["gain"] for layer in layers], dtype=float)
        if signed.shape != (len(layers),4,4) or not np.isfinite(signed).all() or not np.isfinite(gain).all():
            raise ValueError("Incomplete probes")
        scores = (4 * np.diagonal(signed,axis1=1,axis2=2) - signed.sum(axis=2))/3
        target = row["meta"]["target"]
        counts["value_only_gap"] += hit(np.array([r["gap"] for r in row["scores"]["value_only"]]),target)
        for k, x in [("gain",gain), ("signed",scores), ("abs_signed",np.abs(scores))]:
            counts[k+"_all"] += hit(x.mean(axis=0),target)
            counts[k+"_last_two"] += hit(x[-2:].mean(axis=0),target)
    return dict(n=len(rows),families=len({r["meta"]["family"] for r in rows}),
                outcomes=Counter(r["choice"] for r in rows), requested_hit_credit=counts)


if __name__ == "__main__":
    paths = sorted(Path("results/histoflow_t").glob("*/*/four/events.json"))
    if not paths:
        raise SystemExit("Run from the agents repository root with histoflow_t pilot data")
    for path in paths:
        print(path, summarize(path))
