"""Read-only check of the compact results at 0425b65. Run with Python and NumPy.

Read family statistics, never generate model responses. Keep the three seeds
separate. Numerical intervals describe tasks within a single model and design.
"""

import csv
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "experiments" / "histoflow_h123"))
from binding_data import make_group  # noqa: E402

EXP = {"layout": 64, "anchor": 32, "phase": 64, "matrix": 64, "cue": 192}
MAIN = dict(core=32, rival=32, cue=48, trace=48, order=32, patch=16, rope=16, write=16)
SIZES = ("1.7B", "4B", "8B")
VALID = {
    "1.7B": ("core", "cue", "rival"),
    "4B": ("core", "cue", "rival", "order", "trace"),
    "8B": tuple(MAIN),
}


@lru_cache(None)
def weights(n):
    rng = np.random.default_rng(49031)
    return rng.multinomial(n, np.full(n, 1 / n), size=5000) / n


def estimate(x):
    lo, hi = np.quantile(weights(len(x)) @ x, [0.025, 0.975])
    return f"{x.mean():.5f} [{lo:.5f}, {hi:.5f}]"


def verify(folder, n, seed, size):
    part = folder.name
    report = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    grid = EXP if seed == 230511 else MAIN
    if report["rows"] != n * grid[part]:
        raise ValueError(f"Unexpected reported grid size in {folder}")
    if grid is MAIN:
        s = report["settings"]
        if (
            s["seed"],
            s["n"],
            s["part"],
            s["style"],
            s["gap"],
            s["audit"],
            Path(s["model"]).name,
        ) != (seed, n, part, "native", 6, False, "Qwen3-" + size):
            raise ValueError(f"Unexpected settings in {folder}")
    elif report["part"] != part:
        raise ValueError(f"Wrong exploration label in {folder}")
    with (folder / "family_stats.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if [int(r["family"]) for r in rows] != list(range(n)):
        raise ValueError(f"Incomplete family IDs in {folder}")
    refs = {k: v for k, v in report["estimates"].items() if isinstance(v["mean"], (int, float))}
    if rows[0].keys() - {"family"} != refs.keys() or any(v["families"] != n for v in refs.values()):
        raise ValueError(f"Unexpected scalar coverage in {folder}")
    data = {k: np.array([float(r[k]) for r in rows]) for k in refs}
    # Chunk the wide intervention tables. Recreate the published bootstrap.
    keys = list(data)
    for start in range(0, len(keys), 128):
        sub = keys[start : start + 128]
        x = np.stack([data[k] for k in sub], axis=1)
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite data in {folder}")
        ci = np.quantile(weights(n) @ x, [0.025, 0.975], axis=0)
        actual = np.vstack((x.mean(0), ci)).T
        expected = [[refs[k]["mean"], *refs[k]["ci95"]] for k in sub]
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0, err_msg=str(folder))
    key = report["primary"]
    if key:
        print(size, seed, part, key, estimate(data[key]), end=" ")
        if grid is MAIN:
            ci = np.quantile(weights(n) @ data[key], [0.00625, 0.99375])
            np.testing.assert_allclose(ci, refs[key]["ci98_75"], atol=1e-9, rtol=0)
            print("98.75%", ci.round(5), end="")
        print()
    return data


def bounds(a, b, per_group):
    """Bounds on the size of an intersection from matched marginal rates."""
    counts = np.stack([a, b]) * per_group
    np.testing.assert_allclose(counts, counts.round(), atol=1e-9, rtol=0)
    if counts.min() < 0 or counts.max() > per_group:
        raise ValueError("Rates outside [0,1]")
    low = np.maximum(counts.sum(0) - per_group, 0)
    high = counts.min(0)
    return int(round(low.sum())), int(round(high.sum()))


def explore(t):
    layout, phase, cue = (t[p] for p in ("layout", "phase", "cue"))
    for k, x in layout.items():
        head, tail = k.rsplit("/", 1)
        np.testing.assert_array_equal(x, phase[f"{head}/base/{tail}"])
    for k in phase.keys() & t["matrix"].keys():
        np.testing.assert_array_equal(phase[k], t["matrix"][k])
    for p, k in (("layout", "B"), ("phase", "net_swap"), ("cue", "follows_both")):
        a = t[p]
        diffs = []
        for d in (0, 3):
            diff = a[f"d{d}/s1/{k}"] - a[f"d{d}/s2/{k}"]
            np.testing.assert_allclose(diff, a[f"d{d}/s1_minus_s2/{k}"], atol=1e-10)
            diffs.append(diff)
        np.testing.assert_allclose(diffs[0] - diffs[1], a["depth_by_slot/" + k], atol=1e-10)
    for d in ("d0", "d3"):
        for k in ("net_swap", "target_swap/shift"):
            a, b = (phase[f"{d}/s{s}/{k}"] for s in (1, 2))
            print(d, k, estimate(a), estimate(b), "sign flips", ((a < 0) & (b > 0)).sum())
        print(d, "neutral accuracy gap", estimate(cue[d + "/s1_minus_s2/neutral/correct"]))
        for s in (1, 2):
            pre = f"{d}/s{s}/"
            keys = (
                "neutral/correct",
                "truth/correct",
                "wrong/correct",
                "follows_both",
                "truth/rescue",
                "repaired_follows_wrong",
                "neutral_to_wrong_foil",
            )
            print(pre, "cue counts /384", {k: round(cue[pre + k].sum() * 16) for k in keys})
            print(
                pre,
                "both /192",
                round(layout[pre + "both"].sum() * 8),
                "fixed late /192",
                round(layout[pre + "fixed_late"].sum() * 8),
                "swap vs control both",
                estimate(phase[pre + "net_swap/both"]),
            )

        def items(table, slot, metric):
            return np.concatenate([table[f"{d}/item{i}/s{slot}/{metric}"] for i in (0, 1)])

        # These are deterministic bounds, not confidence intervals.
        print(
            d,
            "cue follows only in first /384",
            bounds(items(cue, 1, "follows_both"), 1 - items(cue, 2, "follows_both"), 8),
        )
        print(
            d,
            "both first -> fixed late second /192",
            bounds(items(layout, 1, "both"), items(layout, 2, "fixed_late"), 4),
        )
    for table, key in (
        (layout, "depth_by_slot/both"),
        (layout, "depth_by_slot/correct"),
        (phase, "d0/s1_minus_s2/net_swap/both"),
        (t["matrix"], "d0/mean/net_disjoint_I"),
    ):
        print(key, estimate(table[key]))


def main():
    # Split was randomized between tasks in the original suite. Check the
    # reconstructed labels against the independent order tables before use.
    tasks = [list(make_group(741293, i, "similar", "copy", 6))[3] for i in range(96)]
    first = np.array([r["trusted"] < r["trusted_other"] for r in tasks])
    tables = scalars = 0
    for size in SIZES:
        base = "Qwen3-" + size
        for seed, n, stage, parts in (
            (230511, 24, "pilot", EXP),
            (130901, 24, "pilot", MAIN),
            (741293, 96, "validate", VALID[size]),
        ):
            group = "explorations" if seed == 230511 else "source_control"
            folder = ROOT / group / base / f"{stage}-native-g6-s{seed}-n{n}"
            t = {p: verify(folder / p, n, seed, size) for p in parts}
            tables += len(t)
            scalars += sum(map(len, t.values()))
            if seed == 230511:
                explore(t)
                continue
            if "write" in t:
                layers = (20, 21) if size == "1.7B" else (24, 25)
                for d in ("d0", "d3"):
                    a, b = (t["write"][f"{d}/L{j}/all/net"] for j in layers)
                    print(d, layers, estimate(a), estimate(b), "+/-", ((a > 0) & (b < 0)).sum())
            if size == "8B" or seed == 130901:
                for p in ("transfer3", "transfer5"):
                    z = json.loads((folder / p / "summary.json").read_text(encoding="utf8"))[
                        "estimates"
                    ]
                    for style in ("records", "prose"):
                        for d in ("d0", "d3"):
                            e = z[f"{style}/{d}/unmatched"]
                            total = n * int(p[-1]) ** 2
                            fields = ("exact", "leading_exact", "leading_unmatched", "unmatched")
                            counts = {
                                k: round(z[f"{style}/{d}/{k}"]["mean"] * total) for k in fields
                            }
                            if e["families"] != n:
                                raise ValueError(f"Unexpected transfer coverage in {folder / p}")
                            print(size, seed, p, style, d, "of", total, counts)
            if seed != 741293 or "order" not in t:
                continue
            order = t["order"]
            for metric in ("binding", "exact", "recency"):
                contrasts = []
                for d in ("d0", "d3"):
                    a, b = (order[f"{d}/target_{slot}/{metric}"] for slot in ("first", "second"))
                    np.testing.assert_array_equal(
                        np.where(first, a, b), order[f"{d}/split/{metric}"]
                    )
                    contrasts.append(a - b)
                print(size, "order interaction", metric, estimate(contrasts[0] - contrasts[1]))
            if size == "8B":
                for indices in (first, ~first):
                    x = t["rope"]["d0/target/net_early_shift"][indices]
                    cue = t["cue"]
                    both = bounds(cue["d3/truth/exact"][indices], cue["d3/wrong/foil"][indices], 8)
                    print(
                        "split",
                        len(x),
                        "target swap",
                        estimate(x),
                        "negative",
                        (x < 0).sum(),
                        "cue both",
                        both,
                        "of",
                        len(x) * 8,
                    )
    print("Verified", scalars, "scalar means and intervals from", tables, "family tables")


if __name__ == "__main__":
    main()
