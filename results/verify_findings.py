"""Recount archived pairs or check the uploaded pilot summaries. No model inference."""

import argparse
import csv
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REV = "76c16518cb921c5367dd85eae68c175e337676cb"
MODELS = ("qwen4b", "qwen8b", "hermes3_8b", "llama31_8b")


def read(path, expected):
    raw = subprocess.check_output(["git", "show", f"{REV}:results/{path}.jsonl"], cwd=ROOT)
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(rows) != expected or len({r["id"] for r in rows}) != expected:
        raise ValueError(f"Missing or duplicate rows in {path}")
    return rows


def transitions(pairs):
    counts = Counter(pairs)
    if any(x not in (0, 1) for pair in counts for x in pair):
        raise ValueError("Invalid correctness flag")
    return [counts[k] for k in ((1, 1), (1, 0), (0, 1), (0, 0))]


def context(model, audit=False):
    if audit:
        rows = read(f"contextpollute_causal_audit_{model}/ood600_causal_audit", 600)
        names = ("clean_full_recompute", "polluted_vanilla")
    else:
        rows = read(f"gt_rope_ablation_{model}/gt_rope_ood600", 600)
        names = ("oracle_clean", "vanilla", "gt_d5_orig")
    table = {}
    for r in rows:
        arms = r["arms"]
        values = [arms[k]["eval"] if audit else arms[k] for k in names]
        table[(r["seed_id"], r["id"])] = tuple(v["behavior_correct"] for v in values)
    return table


def harm_interval(table):
    # Resample entire seed clusters. Keep row weighting in the point estimate
    # and in each replicate. A seed with no eligible rows contributes zero.
    seeds = sorted({seed for seed, _ in table})
    if len(seeds) != 328:
        raise ValueError("Unexpected seed count")
    idx = {seed: i for i, seed in enumerate(seeds)}
    totals = np.zeros((len(seeds), 2), dtype=int)
    for (seed, _), (clean, changed, *_) in table.items():
        totals[idx[seed]] += [int(clean and not changed), int(clean)]
    rng = np.random.default_rng(2027)
    weights = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=10000)
    lost, eligible = (weights @ totals).T
    return np.round(np.quantile(100 * lost / eligible, [0.025, 0.975]), 2).tolist()


def shared_loss(tables):
    # All three must have the same inputs and get the unmodified call right.
    eligible = sorted(k for k in tables[0] if all(t[k][0] for t in tables))
    losses = {k: tuple(not t[k][1] for t in tables) for k in eligible}
    counts = Counter(sum(row) for row in losses.values())
    seeds = sorted({k[0] for k in eligible})
    print(
        "Clean correct in three models",
        len(eligible),
        "seeds",
        len(seeds),
        "lost in 0/1/2/3 models",
        [counts[i] for i in range(4)],
    )
    # Descriptive check for the two Qwen sizes on this same subset.
    by_seed = {sid: np.zeros(4, dtype=int) for sid in seeds}
    for (sid, _), (lost4, lost8, _) in losses.items():
        by_seed[sid] += [lost4 and lost8, lost4, not lost4 and lost8, not lost4]
    data = np.stack(list(by_seed.values()))
    n = len(seeds)
    draws = np.random.default_rng(2027).multinomial(n, np.full(n, 1 / n), size=10000)
    both, lost4, only8, kept4 = (draws @ data).T
    diff = 100 * (both / lost4 - only8 / kept4)
    print(
        "8B losses by 4B lost/kept [count, total, count, total]",
        data.sum(0).tolist(),
        "difference CI (pp)",
        np.round(np.quantile(diff, [0.025, 0.975]), 2).tolist(),
    )


def check_pilot():
    """Recompute scalar endpoints from the archived per-family tables."""
    root = ROOT / "results" / "source_control"
    parts = ("core", "cue", "order", "rival", "rope", "trace", "write")
    n = 24
    w = np.random.default_rng(49031).multinomial(n, np.full(n, 1 / n), size=5000) / n
    checked = tables = 0
    for model in ("Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"):
        for part in parts + (("patch",) if model == "Qwen3-8B" else ()):
            folder = root / model / "pilot-native-g6-s130901-n24" / part
            report = json.loads((folder / "summary.json").read_text(encoding="utf8"))
            cfg = report["settings"]
            if (
                (cfg["n"], cfg["seed"], cfg["style"], cfg["gap"], cfg["part"])
                != (n, 130901, "native", 6, part)
                or Path(cfg["model"]).name != model
                or cfg["audit"]
            ):
                raise ValueError(f"Unexpected run settings in {folder}")
            with (folder / "family_stats.csv").open(encoding="utf8", newline="") as file:
                rows = list(csv.DictReader(file))
            if [int(r["family"]) for r in rows] != list(range(n)):
                raise ValueError(f"Missing, duplicated or reordered tasks in {folder}")
            fields = {
                k: v for k, v in report["estimates"].items() if isinstance(v["mean"], (float, int))
            }
            if set(fields) != rows[0].keys() - {"family"}:
                raise ValueError(f"Scalar fields differ in {folder}")
            values = np.array([[float(row[k]) for k in fields] for row in rows])
            means = values.mean(axis=0)
            draws = w @ values
            bounds = np.quantile(draws, [0.025, 0.975], axis=0)
            for i, (key, ref) in enumerate(fields.items()):
                label = f"{model}/{part}/{key}"
                actual = [n, means[i], *bounds[:, i]]
                expected = [ref["families"], ref["mean"], *ref["ci95"]]
                if key == report["primary"]:
                    actual.extend(np.quantile(draws[:, i], [0.00625, 0.99375]))
                    expected.extend(ref["ci98_75"])
                    print(label, round(means[i], 4), "98.75% CI", np.round(actual[-2:], 4).tolist())
                np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0, err_msg=label)
            checked += len(fields)
            tables += 1
    print("Verified scalar estimates and intervals:", checked, "tables:", tables)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Check the 24-task local pilot only")
    if parser.parse_args().pilot:
        check_pilot()
        return
    if subprocess.run(
        ["git", "cat-file", "-e", REV + "^{commit}"], cwd=ROOT, stderr=subprocess.DEVNULL
    ).returncode:
        raise SystemExit(
            "Missing archived commit. Run git fetch --depth=1 origin tag "
            "archive/histoflow-before-source-control"
        )
    print("All counts in order [both right, lost, gained, both wrong].")
    shared = context("qwen4b", audit=True)
    gt = []
    for model in MODELS:
        table = context(model, audit=model == "llama31_8b")
        pairs = {k: v[:2] for k, v in table.items()}
        if table.keys() != shared.keys() or (model == "qwen4b" and pairs != shared):
            raise ValueError("Cross-run pairing mismatch")
        print(
            "ContextPollute",
            model,
            transitions(pairs.values()),
            "loss rate CI (%)",
            harm_interval(table),
        )
        if model != "llama31_8b":
            gt.append(pairs)
            c = Counter(table.values())
            print(
                "  GT D5: restored, improved from both wrong, damaged",
                c[1, 0, 1],
                c[0, 0, 1],
                c[1, 1, 0] + c[0, 1, 0],
            )
    shared_loss(gt)
    bfcl = {}
    for model in MODELS:
        rows = read(
            f"contextpollute_v10_bfcl_hard_{model}/bfcl_v10", 83 if model == "hermes3_8b" else 400
        )
        pairs, exact = [], []
        bfcl[model] = {}
        for r in rows:
            pair = tuple(r["arms"][k]["correct"] for k in ("clean_ref", "polluted_vanilla"))
            bfcl[model][r["id"]] = (r["gold_names"], pair)
            pairs.append(pair)
            overlap, selected, inserted = r["d3_span_prf"]
            if overlap == selected == inserted and inserted > 0:
                exact.append(pair)
        print("BFCL", model, transitions(pairs), "exact span", transitions(exact))
    a, b = bfcl["qwen4b"], bfcl["qwen8b"]
    if a.keys() != b.keys() or any(a[k][0] != b[k][0] for k in a):
        raise ValueError("BFCL pairing mismatch")
    print(
        "BFCL 4B/8B where both clean correct [both kept, 4B only kept, 8B only kept, both lost]",
        transitions((a[k][1][1], b[k][1][1]) for k in a if a[k][1][0] and b[k][1][0]),
    )


if __name__ == "__main__":
    main()
