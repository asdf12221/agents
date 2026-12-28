"""Recalculate the paired, family-clustered CP intervals from aggregate counts."""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(file):
    with (HERE / file).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def interval(values):
    # Each cluster contributes the same three models x two views.
    values = np.asarray(values, dtype=np.int64)
    size = len(values)
    rng = np.random.default_rng(17043)
    samples = []
    for _ in range(20):
        ids = rng.integers(0, size, size=(1000, size))
        samples.extend((values[ids].sum(axis=1) / (6 * size)).tolist())
    return 100 * np.array([values.sum() / (6 * size), *np.quantile(samples, [0.025, 0.975])])


def main():
    rows, contrasts = read("family_deltas.csv"), read("paired.csv")
    for rec in contrasts:
        tag = rec["sample"]
        col = rec["contrast"]
        values = [int(row[col]) for row in rows if tag == "all" or row["split"] == tag]
        if len(values) != int(rec["families"]) or len(values) * 3 != int(rec["pairs"]):
            raise ValueError(f"{tag} {col}: inconsistent group count")
        ref = [float(rec[k]) for k in ("delta_comb_pp", "ci95_low", "ci95_high")]
        np.testing.assert_allclose(interval(values), ref, rtol=0, atol=0.000501, err_msg=f"{tag} {col}")
    print(f"Verified {len(contrasts)} paired comparisons, including both 95% limits.")


if __name__ == "__main__":
    main()
