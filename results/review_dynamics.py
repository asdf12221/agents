"""Verify the fe93f54 compact files. Run from repo root, NumPy only."""

import csv
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_dynamics as runner  # noqa: E402

SIZES = ("1.7B", "4B", "8B")
TAG = "pilot-native-g6-s843101-n32"


@lru_cache(None)
def weights(n):
    return np.random.default_rng(49031).multinomial(n, np.full(n, 1 / n), size=5000) / n


def describe(x):
    x = x[np.isfinite(x)]
    lo, hi = np.quantile(weights(len(x)) @ x, [0.025, 0.975])
    return f"{x.mean():.5f} [{lo:.5f},{hi:.5f}] +{sum(x > 0)} -{sum(x < 0)} /{len(x)}"


def read(m):
    table = {}
    count = 0
    for part in ("trace", "edit"):
        path = ROOT / "results/dynamics" / ("Qwen3-" + m) / TAG / part
        j = json.loads((path / "summary.json").read_text(encoding="utf8"))
        meta = json.loads((path / "manifest.json").read_text(encoding="utf8"))
        cfg = meta["settings"]
        assert meta["hashes"] == runner.fingerprint() and cfg == j["settings"]
        assert cfg["model"].endswith("Qwen3-" + m) and cfg["part"] == part
        assert (cfg["seed"], cfg["n"], cfg["gap"], cfg["style"], cfg["audit"], cfg["dose"]) == (
            843101,
            32,
            6,
            "native",
            False,
            0.01,
        )
        assert j["rows"] == (3072 if part == "trace" else 512) and not j["warnings"]
        if part == "trace":
            assert j["train_families"] == list(range(16))
            identity = [
                meta[k] for k in ("config", "vocab", "template", "layers", "edits", "pivot")
            ]
        else:
            assert identity == [
                meta[k] for k in ("config", "vocab", "template", "layers", "edits", "pivot")
            ]
        with (path / "family_stats.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        assert [int(r["family"]) for r in rows] == list(range(32))
        assert rows[0].keys() - {"family"} == j["estimates"].keys()
        for k in j["estimates"]:
            x = np.array([float(r[k]) if r[k] else np.nan for r in rows])
            n = 16 if k.startswith(("H2/", "H4/", "H1/probe")) else 32
            assert np.isnan(x[:-n]).all() and np.isfinite(x[-n:]).all()
            table[k] = x
        for n in (16, 32):
            keys = [k for k, v in j["estimates"].items() if v["families"] == n]
            count += len(keys)
            for start in range(0, len(keys), 128):
                sub = keys[start : start + 128]
                x = np.stack([table[k][-n:] for k in sub], 1)
                assert all(np.isfinite(table[k]).sum() == n for k in sub)
                ci = np.quantile(weights(n) @ x, [0.025, 0.975], axis=0)
                ref = [j["estimates"][k] for k in sub]
                np.testing.assert_allclose(
                    np.vstack([x.mean(0), ci]).T,
                    [[v["mean"], *v["ci95"]] for v in ref],
                    rtol=0,
                    atol=1e-9,
                )
        for k, v in j["primary"].items():
            assert v == j["estimates"][k]
            x = table[k][-v["families"] :]
            ci = np.quantile(weights(len(x)) @ x, [0.00625, 0.99375])
            np.testing.assert_allclose(ci, v["ci98_75"], rtol=0, atol=1e-9)
            print(m, k, x.mean(), ci)
    assert count == len(table)
    return table, meta


def combo(r, k):
    return np.mean([r[k.format(d=d, s=s)] for d in (0, 3) for s in (1, 2)], axis=0)


def review():
    data = {}
    for m in SIZES:
        r, z = read(m)
        data[m] = r
        p = z["pivot"]
        f = z["layers"] - 1

        def layout(j, d):
            return r[f"H1/d{d}/s1/L{j}/control"] - r[f"H1/d{d}/s2/L{j}/control"]

        def sensitivity(j, arm):
            def mean(k):
                return combo(r, "H3/d{d}/s{s}/L" + str(j) + "/" + arm + "/" + k)

            return (
                sum(mean(sign + "/" + k) for k in ("rescue", "damage") for sign in ("1", "-1")) / 2
            )

        def delta(key):
            return r[f"H2/d3/L{p}/{key}"] - r[f"H2/d3/L{p - 2}/{key}"]

        np.testing.assert_allclose(
            r["H1/control_change"],
            layout(p, 0) - layout(p - 2, 0) - layout(p, 3) + layout(p - 2, 3),
        )
        np.testing.assert_allclose(r["H2/divergence"], delta("emitted") - delta("matched_gold"))
        late = z["edits"][-1]
        np.testing.assert_allclose(
            r["H3/sensitivity_drop"],
            sensitivity(p, "target")
            - sensitivity(p, "random")
            - sensitivity(late, "target")
            + sensitivity(late, "random"),
        )
        for k in ("static", "metadata", "pooled", "unordered", "shifted"):
            gap = np.mean([r[f"H4/d{d}/{k}"] - r[f"H4/d{d}/dynamic"] for d in (0, 3)], axis=0)
            print(m, k, "minus dynamic", describe(gap))
            if k == "static":
                np.testing.assert_allclose(gap, r["H4/gain"])
        for j in z["edits"]:
            net = combo(r, "H3/d{d}/s{s}/L" + str(j) + "/target/odd") - combo(
                r, "H3/d{d}/s{s}/L" + str(j) + "/other/odd"
            )
            print(
                m,
                j,
                "net odd",
                describe(net),
                "target switches",
                round(sensitivity(j, "target").sum() * 32),
            )
        for k in (
            "H1/probe_control_change",
            "H2/output_gain",
            "H2/gold_gain",
            f"H2/d3/L{p}/source",
            f"H2/d3/L{p}/rewire",
            "H3/other/abs_shift_drop",
        ):
            print(m, k, describe(r[k]))
        match = combo(r, "H1/d{d}/s{s}/prefix_match")
        np.testing.assert_array_equal(match, 1 - np.arange(32) % 2)
        window = []
        for d in (0, 3):

            def step(key):
                return r[f"H2/d{d}/L{p}/{key}"] - r[f"H2/d{d}/L{p - 1}/{key}"]

            change = step("gold_vs_foil") - step("source")
            window.append(change)
            print(
                m,
                d,
                "source and candidate shifts",
                describe(step("source")),
                describe(step("gold_vs_foil")),
            )
        print(m, "readout interaction", describe(window[0] - window[1]))
        for stage in ("pilot-native-g6-s130901-n24", "validate-native-g6-s741293-n96"):
            path = ROOT / "results/source_control" / ("Qwen3-" + m) / stage / "trace/readouts.json"
            if path.exists():
                old = json.loads(path.read_text(encoding="utf8"))
                for d in (0, 3):
                    for k in ("terminal", "gold_vs_foil"):
                        print(
                            m,
                            stage,
                            d,
                            k,
                            [old[f"d{d}/value/L{j}/all/{k}"]["mean"] for j in (p - 1, p)],
                        )
        dis = combo(r, "H1/d{d}/s{s}/L" + str(f) + "/disagreement")
        print(m, "disagreement by prefix", *[round(dis[match == g].sum() * 32) for g in (1, 0)])
        for slot in (1, 2):
            name = f"H1/d0/s{slot}/"
            print(
                m,
                slot,
                "post change",
                describe(r[name + f"L{f}/control"] - r[name + f"L{p}/control"]),
            )
    print("Verified scalars", sum(len(r) for r in data.values()))
    # Each task has eight opposite-request pairs per depth/slot. Use only
    # necessary overlap from marginal counts, without inventing trajectories.
    for m in ("4B", "8B"):

        def rate(key):
            return data[m]["H1/d0/s1/" + key]

        early = rate("L24/control")
        late = rate("L35/fixed_late")
        both = rate("both")
        for keep in (np.ones(32, dtype=bool), rate("prefix_match") == 1):
            lower = [
                np.maximum(v, 0)[keep].sum() * 8
                for v in (early + late - 1, early - both, both - early)
            ]
            print(
                m,
                keep.sum(),
                "L24 both, lower bounds to late / lost / gained",
                int(early[keep].sum() * 8),
                [int(a) for a in lower],
            )
    effects = {}
    for slot in (1, 2):
        for probe in (False, True):

            def post(m):
                def layer(j):
                    k = f"H1/probe/d0/s{slot}/L{j}" if probe else f"H1/d0/s{slot}/L{j}/control"
                    return data[m][k]

                return layer(35) - layer(24)

            contrast = post("8B") - post("4B")
            effects[slot, probe] = contrast
            print(
                "8B - 4B late change",
                slot,
                "probe" if probe else "lens",
                describe(contrast),
                "matched only",
                describe(contrast[::2]),
            )
    for probe in (False, True):
        diff = effects[1, probe] - effects[2, probe]
        finite = diff[np.isfinite(diff)]
        loo = (finite.sum() - finite) / (len(finite) - 1)
        print("Leave-one-task-out for fixed readouts", loo.min(), loo.max())
        print(
            "model x slot x late change",
            "probe" if probe else "lens",
            describe(diff),
            describe(diff[::2]),
        )
    return data


if __name__ == "__main__":
    review()
