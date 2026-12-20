"""Paired cross-size checks with archived Qwen3 family tables. No inference."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from mechanisms.stats import interval  # noqa: E402


def load(group, tag, part, n, seed):
    data = {}
    for model in ("4B", "8B"):
        folder = ROOT / group / f"Qwen3-{model}" / tag / part
        with (folder / "family_stats.csv").open(encoding="utf8", newline="") as file:
            rows = list(csv.DictReader(file))
        assert [int(r["family"]) for r in rows] == list(range(n))
        if group == "source_control":
            s = json.loads((folder / "summary.json").read_text())["settings"]
            assert (s["seed"], s["style"], s["gap"], s["n"], s["audit"]) == (
                seed,
                "native",
                6,
                n,
                False,
            )
        if group == "dynamics":
            s = json.loads((folder / "manifest.json").read_text())["settings"]
            assert (s["seed"], s["style"], s["gap"], s["n"], s["audit"]) == (
                seed,
                "native",
                6,
                n,
                False,
            )
        data[model] = {
            k: np.array([float(r[k]) if r[k] else np.nan for r in rows]) for k in rows[0]
        }
    return data


def contrast(data, fn):
    a, b = [fn(data[m]) for m in ("8B", "4B")]
    if not np.isfinite([a, b]).all():
        raise ValueError("Incomplete paired tasks")
    return {"8B": float(a.mean()), "4B": float(b.mean()), "difference": interval(a - b)}


def analyse():
    out = {}
    for group, tag, part, n, seed in (
        ("source_control", "pilot-native-g6-s130901-n24", "order", 24, 130901),
        ("source_control", "validate-native-g6-s741293-n96", "order", 96, 741293),
        ("explorations", "pilot-native-g6-s230511-n24", "layout", 24, 230511),
        ("dynamics", "pilot-native-g6-s843101-n32", "trace", 32, 843101),
    ):
        data = load(group, tag, part, n, seed)

        def effect(t, d):
            if part == "order":
                return t[f"d{d}/target_first/exact"] - t[f"d{d}/target_second/exact"]
            root = "H1/" if part == "trace" else ""
            return t[f"{root}d{d}/s1/correct"] - t[f"{root}d{d}/s2/correct"]

        result = {f"d{d}": contrast(data, lambda t: effect(t, d)) for d in (0, 3)}
        result["d0_minus_d3"] = contrast(data, lambda t: effect(t, 0) - effect(t, 3))
        if part == "trace":

            def post(t):
                def change(s):
                    return t[f"H1/d0/s{s}/L35/control"] - t[f"H1/d0/s{s}/L24/control"]

                return change(1) - change(2)

            result["lens_post"] = contrast(data, post)
        out[str(seed)] = result
    return out


if __name__ == "__main__":
    print(json.dumps(analyse(), indent=2, allow_nan=False))
