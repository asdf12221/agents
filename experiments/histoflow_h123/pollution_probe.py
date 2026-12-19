"""Family-held-out linear readouts on the SAME tool trajectory. Descriptive only."""

import argparse
import json
from pathlib import Path

import numpy as np

from datasets_h123 import load


def ridge(train, test, y):
    # One fixed scale, with training-only centering and trace-scaled penalty.
    center = train.mean(0)
    z = train - center
    mu = y.mean(0)
    cov = z.T @ z
    lam = max(1e-7, float(np.trace(cov)) / len(cov))
    w = np.linalg.solve(cov + np.eye(len(cov)) * lam, z.T @ (y - mu))
    return (test - center) @ w + mu


def folds(groups):
    n = len(np.unique(groups))
    if n < 4:
        raise ValueError("probe needs at least four families")
    for f in range(min(5, n)):
        test = groups % min(5, n) == f
        yield ~test, test


def decode(x, rows, groups):
    # Binary source, item identity (smaller ID of two), requested block;
    # nine possible gold digits and nine emitted digits. Unknowns aren't negatives.
    labels = np.array(
        [[int(r["source"] == "A"), r["entity_label"], int(r["q"] * r["o"] > 0)] for r in rows],
        dtype=float,
    )
    g = np.array([int(r["gold"]) - 1 for r in rows])
    f = np.array([int(r["foil"]) - 1 for r in rows])
    emitted = np.array(
        [int(r["emitted"]) - 1 if r["emitted"] in list("123456789") else -1 for r in rows]
    )
    y = np.column_stack([labels, np.eye(9)[g]])
    values = np.zeros_like(y)
    pred = np.full((len(rows), 9), np.nan)
    for train, test in folds(groups):
        values[test] = ridge(x[train], x[test], y[train])
        valid = train & (emitted >= 0)
        if np.unique(groups[valid]).size >= 2:
            pred[test] = ridge(x[valid], x[test], np.eye(9)[emitted[valid]])
    ret = {
        key: (values[:, i] > 0.5) == labels[:, i]
        for i, key in enumerate(["terminal", "item", "requested_early"])
    }
    scores = values[:, 3:]
    idx = np.arange(len(g))
    ret["gold_digit"] = scores.argmax(1) == g
    ret["gold_vs_foil"] = (np.sign(scores[idx, g] - scores[idx, f]) + 1) / 2
    # Pair opposite selectors from exactly the same history. A static preference
    # for one of the two digits cancels before taking the sign.
    key = {(groups[i], r["v"], r["o"], r["alt"], r["cue"], r["q"]): i for i, r in enumerate(rows)}
    other = np.array(
        [key[groups[i], r["v"], r["o"], r["alt"], r["cue"], -r["q"]] for i, r in enumerate(rows)]
    )
    if not np.array_equal(g[other], f):
        raise ValueError("contrast labels not reversed")
    delta = scores[idx, g] - scores[idx, f]
    ret["digit_query_response"] = (np.sign(delta + delta[other]) + 1) / 2
    if rows[0]["d"] == 3:
        # Both trajectories have exactly the same selector. Only the two
        # terminal labels in the routing graph exchange places.
        twin = np.array(
            [
                key[
                    groups[i],
                    r["v"],
                    r["o"],
                    r["alt"],
                    "none" if r["cue"] == "rewire" else "rewire",
                    -r["q"],
                ]
                for i, r in enumerate(rows)
            ]
        )
        assert np.array_equal(g[twin], f)
        ret["digit_rewire_response"] = (np.sign(delta + delta[twin]) + 1) / 2
        ret["terminal_rewire_response"] = (
            np.sign((values[:, 0] - values[twin, 0]) * (2 * labels[:, 0] - 1)) + 1
        ) / 2
    ret["emitted_digit"] = np.where(
        (emitted >= 0) & np.isfinite(pred[:, 0]), pred.argmax(1) == emitted, np.nan
    )
    return ret


def run(path):
    cfg = load(path / "manifest.json")["settings"]
    if cfg["part"] != "trace" or cfg["audit"]:
        raise ValueError("requires trace model run")
    n = cfg["n"]
    arrays = [np.load(path / f"{i:05d}.npy", mmap_mode="r", allow_pickle=False) for i in range(n)]
    keys = "source entity_label q v o alt cue d gold foil emitted choice prompt_sha".split()
    # Keep the large write-norm matrices out of probe memory.
    meta = [[{k: row[k] for k in keys} for row in load(path / f"{i:05d}.json")] for i in range(n)]
    if not all(len(x) == len(y) == 48 for x, y in zip(arrays, meta)):
        raise ValueError("incomplete projected features")
    result = {}
    # Stream held-out predictions per layer to avoid retaining millions of rows.
    import csv

    with (path / "probe_oof.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["family", "prompt_sha", "depth", "site", "layer", "choice", "metric", "score"])
        _evaluate(arrays, meta, n, writer, result)
    (path / "readouts.json").write_text(json.dumps(result, allow_nan=False), encoding="utf8")
    print("out-of-family readouts", path, n)


def _evaluate(arrays, meta, n, writer, result):
    for d in (0, 3):
        ix = [[i for i, r in enumerate(block) if r["d"] == d] for block in meta]
        rows = [block[j] for block, indices in zip(meta, ix) for j in indices]
        groups = np.repeat(np.arange(n), list(map(len, ix)))
        for site, name in enumerate(("prompt", "key", "value")):
            for layer in range(arrays[0].shape[1]):
                x = np.vstack([a[k, layer, site] for a, k in zip(arrays, ix)]).astype(np.float64)
                if not np.isfinite(x).all():
                    raise ValueError("nonfinite features")
                for metric, vals in decode(x, rows, groups).items():
                    # Outcome strata are descriptive, never used to train a probe.
                    for stratum in ("all", "correct", "foil"):
                        mask = np.array([stratum == "all" or r["choice"] == stratum for r in rows])
                        a = np.where(mask, vals, np.nan).reshape(n, -1)
                        ok = np.isfinite(a).any(1)
                        means = np.nanmean(a[ok], axis=1)
                        result[f"d{d}/{name}/L{layer}/{stratum}/{metric}"] = dict(
                            mean=float(means.mean()) if ok.any() else None,
                            families=int(ok.sum()),
                            rows=int(np.isfinite(a).sum()),
                        )
                    if metric in (
                        "terminal",
                        "requested_early",
                        "gold_vs_foil",
                        "digit_query_response",
                        "digit_rewire_response",
                        "terminal_rewire_response",
                    ):
                        for i, r in enumerate(rows):
                            writer.writerow(
                                (
                                    int(groups[i]),
                                    r["prompt_sha"],
                                    d,
                                    name,
                                    layer,
                                    r["choice"],
                                    metric,
                                    float(vals[i]),
                                )
                            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
