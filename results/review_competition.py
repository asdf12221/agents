"""Read-only audit of 8e515d7. Run python results/review_competition.py (NumPy, pandas)."""

from pathlib import Path
from itertools import combinations
import json
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODELS = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Hermes-3-Llama-3.1-8B"]
BOOT = np.random.default_rng(49031).multinomial(64, np.full(64, 1 / 64), 5000)
KEY = ["family", "schema", "alt", "v", "o"]
DATA = {}
MANIFEST = {}


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def stats(d, x):
    v = np.asarray(x, float)
    ok = np.isfinite(v)
    i = d.family.to_numpy()[ok]
    a = np.bincount(i, weights=v[ok], minlength=64)
    b = np.bincount(i, minlength=64)
    n = BOOT @ b
    z = (BOOT @ a)[n > 0] / n[n > 0]
    return [
        int(b.sum()),
        int((b > 0).sum()),
        a.sum() / b.sum(),
        *np.quantile(z, [0.025, 0.975, 0.025 / 6, 1 - 0.025 / 6]),
    ]


def report(d, name, x):
    n, f, v, lo, h, *_ = stats(d, x)
    print(f"{name} {n}/{f} {v:.4f} [{lo:.4f},{h:.4f}]")


def check(d, x, entry, screen=None):
    n, f, v, lo, h, a, b = stats(d, x)
    assert (n, f) == (entry["pairs"], entry["families"])
    np.testing.assert_allclose([v, lo, h], [entry["mean"], *entry["ci95"]], atol=1e-8)
    if screen:
        np.testing.assert_allclose([a, b], screen["ci_familywise"], atol=1e-8)


def audit(t):
    heads = t == "heads"
    root = ROOT / ("headshift" if heads else "competition")
    stage = "pilot-" + t
    compare = {}
    for m in MODELS:
        folder = root / m / stage
        meta = read(folder / "manifest.json")
        MANIFEST[t, m] = meta
        c = meta["settings"]
        assert (c["n"], c["stage"], c["audit"], c["seed"]) == (
            64,
            "pilot",
            False,
            1927102 if heads else 1815102,
        )
        assert meta["weights"] and len(meta["hashes"]) == (69 if heads else 65)
        for file, digest in meta["hashes"].items():
            assert (
                hashlib.sha256(
                    (ROOT.parent / file).read_text(encoding="utf8").encode()
                ).hexdigest()
                == digest
            )
        summary = read(folder / "summary.json")
        d = pd.read_csv(folder / "pairs.csv", float_precision="round_trip")
        keys = KEY + ([] if heads else ["d", "layout"])
        d = d.sort_values(keys).reset_index(drop=True)
        assert not d.duplicated(keys).any() and set(d.family) == set(range(64))
        assert (
            d.groupby("family").size() == dict(natural=20, source=24, heads=8)[t]
        ).all()
        DATA[t, m] = d
        groups = {}
        if heads:
            groups["all"] = d
            perm = meta["permutations"]
            assert len({tuple(x) for x in perm.values()}) == len(perm) == 9
            assert np.array_equal(perm["plus"], np.roll(perm["local"], 1))
            assert (
                d.S_match_plus_supported.min() == 1 and d.S_reconstruction.max() < 0.03
            )
            for p in ("S", "N"):
                assert (
                    d[p + "_plus_gain"] == d[p + "_plus_pref"] - d[p + "_local_pref"]
                ).all()
            assert (
                d.native_plus_net == (d.native_plus_call - d.native_base_call).fillna(0)
            ).all()
            assert (
                d.native_plus_gain
                == (d.native_plus_call - d.native_local_call).fillna(0)
            ).all()
            targets = [
                "all/" + k
                for k in "S_plus_gain S_match_plus_gain S_within_gain S_across_gain S_plus_minus_random N_plus_gain native_plus_gain native_plus_net".split()
            ]
        else:
            base = d.query("layout=='wide' and d==0")
            groups["base"] = base
            np.testing.assert_allclose(d.R, (d.y - d.x) / 2, equal_nan=True)
            np.testing.assert_allclose(d.C, d.B - d.R.abs(), equal_nan=True)
            targets = list(summary["screen"])
            if t == "natural":
                u = d.query("assigned==1")
                assert (
                    len(u) == 512
                    and len(base) == 1024
                    and (u.treated == u.aligned).all()
                )
                groups["assigned"] = u
                for k in "ams":
                    for metric in ["net", "R"]:
                        np.testing.assert_allclose(
                            u[k + "_adjusted_" + metric],
                            u[k + "_up_" + metric]
                            - u[k + "_down_" + metric]
                            - u[k + "_noise_plus_" + metric]
                            + u[k + "_noise_minus_" + metric],
                            equal_nan=True,
                        )
                for arm in [
                    "s_up",
                    "s_down",
                    "m_down",
                    "m_up",
                    "a_up",
                    "a_down",
                    "a_up_m_down",
                ]:
                    assert (
                        u[arm + "_net"] == u[arm + "_rescue"] - u[arm + "_harm"]
                    ).all()
                layers = read(folder / "layers.json")
                for k in ("a_R", "m_R", "a_B", "m_B"):
                    np.testing.assert_allclose(
                        sum(
                            layers[f"d0/L{j}/{k}"]["mean"]
                            for j in meta["windows"]["far"]
                        ),
                        base["far_" + k].mean(),
                    )
            else:
                b = (
                    pd.read_csv(folder / "blocks.csv")
                    .sort_values(["family", "schema"])
                    .reset_index(drop=True)
                )
                assert len(b) == 128 and not b.duplicated(["family", "schema"]).any()
                groups["blocks"] = b
                r = d.groupby(["family", "schema", "layout"]).R.mean().unstack()
                np.testing.assert_allclose(
                    b.spacing_late,
                    (r.wide - (r.front + r.back) / 2)
                    .where(b.complete.to_numpy() == 1)
                    .to_numpy(),
                    equal_nan=True,
                )
                np.testing.assert_allclose(
                    base.specific_R, base.other_swap_R - base.swap_R, equal_nan=True
                )
        for name in targets:
            g, k = name.split("/")
            z = groups[g]
            check(
                z, z[k], summary["metrics"][name], summary.get("screen", {}).get(name)
            )
            compare[m, name] = z
        print(t, m, summary.get("quality", summary.get("coverage")))
    seen = set()
    for f in (root / "comparison" / stage).glob("*/comparison.json"):
        x, y = f.parent.name.split("_minus_")
        seen.add(frozenset((x, y)))
        obj = read(f)
        for side, m in [("left", x), ("right", y)]:
            assert obj[side] == MANIFEST[t, m]
        meta_cols = keys + ["history", "gold", "foil"]
        assert DATA[t, x][meta_cols].equals(DATA[t, y][meta_cols])
        for name in targets:
            k = name.split("/")[1]
            a, b = compare[x, name], compare[y, name]
            check(a, a[k] - b[k], obj["metrics"]["paired/" + k if heads else name])
    assert seen == set(map(frozenset, combinations(MODELS, 2)))


def explore(m):
    print("\n", m, "pairs / contributing tasks, mean [95% task bootstrap]")
    d = DATA["natural", m]
    z = d.query("d==0 and eligible==1")
    w = d.query("assigned==1")
    src = DATA["source", m]
    h = DATA["heads", m]
    assert all(
        MANIFEST[t, m]["weights"] == MANIFEST["natural", m]["weights"]
        for t in ["heads", "source"]
    )
    same = KEY + ["history", "gold", "foil", "actual", "R", "B"]
    assert (
        w[same]
        .reset_index(drop=True)
        .equals(src.query("layout=='wide'")[same].reset_index(drop=True))
    )
    for state, y in z.groupby("mid_state"):
        if state != "other":
            for k in ["far_a_R", "far_m_R", "actual"]:
                report(y, state + " " + k, y[k])
    for state, y in w.groupby("mid_state"):
        for k in ["a_adjusted_R", "m_adjusted_R"]:
            report(y, state + " " + k, y[k])
    for factor in ["o", "v", "alt"]:
        flip = z.query("mid_state=='early'").merge(
            z.query("mid_state=='late'"),
            on=[k for k in KEY if k != factor],
            suffixes=("_early", "_late"),
        )
        if not len(flip):
            continue
        assert (flip[factor + "_early"] != flip[factor + "_late"]).all()
        for k in ["far_a_R", "far_m_R"]:
            report(
                flip,
                factor + " switch late minus early " + k,
                flip[k + "_late"] - flip[k + "_early"],
            )
    for k in ["B", "absR", "net"]:
        report(w, "S up minus M down " + k, w["s_up_" + k] - w["m_down_" + k])
    for layout, g in src.groupby("layout"):
        report(
            g,
            layout + " both choose late",
            (g.early_choice == "foil") & (g.late_choice == "correct"),
        )
    print(
        w.groupby(["off", "actual"])[["s_up_rescue", "s_down_harm"]].agg(
            ["size", "sum"]
        )
    )
    for arm in [
        "s_up",
        "s_down",
        "s_noise_plus",
        "s_noise_minus",
        "a_up",
        "a_down",
        "m_down",
        "m_up",
        "a_up_m_down",
        "a_down_m_up",
    ]:
        print(
            arm,
            "rescue/harm",
            int(w[arm + "_rescue"].sum()),
            int(w[arm + "_harm"].sum()),
        )
    for arm, ctrl, measure in [
        ("s_up", "s_noise_plus", "rescue"),
        ("s_down", "s_noise_minus", "harm"),
        ("m_down", "m_noise_minus", "rescue"),
        ("m_up", "m_noise_plus", "harm"),
        ("a_up", "a_noise_plus", "rescue"),
        ("a_down", "a_noise_minus", "harm"),
    ]:
        g = w[w.actual == int(measure == "harm")]
        k = "_" + measure
        report(g, arm + " excess " + measure, g[arm + k] - g[ctrl + k])
    for side in ("early", "late"):
        for arm, control, op, choice in [
            ("s_up", "s_noise_plus", "fix", "foil"),
            ("s_down", "s_noise_minus", "induce", "correct"),
        ]:
            g = w[w[side + "_choice"] == choice]
            k = "_" + op + "_" + side
            if len(g):
                report(g, arm + " excess" + k, g[arm + k] - g[control + k])
    for arm in ["s_up", "m_down", "a_up", "a_up_m_down"]:
        for k in ["B", "absR", "net"]:
            report(w, arm + " " + k, w[arm + "_" + k])
    print("s_up and m_down both rescue", int((w.s_up_rescue * w.m_down_rescue).sum()))
    for k in ["R", "B", "actual"]:
        table = src.pivot(index=KEY, columns="layout", values=k).reset_index()
        for ref in ["wide", "front"]:
            report(table, "back minus " + ref + " " + k, table.back - table[ref])
        if k == "actual":
            print(
                "wide to back loss/gain",
                int((table.wide > table.back).sum()),
                int((table.wide < table.back).sum()),
            )
    for layout, s in src.groupby("layout"):
        print(layout, "actual/invalid", s.actual.mean(), s.invalid.mean())
    print(
        "native plus rescue/harm", h.native_plus_rescue.sum(), h.native_plus_harm.sum()
    )
    for k in ["S_plus_gain", "N_plus_gain", "native_plus_gain", "native_plus_net"]:
        by = h.pivot(
            index=["family", "alt", "v", "o"], columns="schema", values=k
        ).reset_index()
        for field in ["code", "flag"]:
            report(by, k + " " + field, by[field])
        report(by, k + " flag minus code", by.flag - by.code)
    report(h, "S minus N gain", h.S_plus_gain - h.N_plus_gain)


if __name__ == "__main__":
    for t in ["natural", "source", "heads"]:
        audit(t)
    for m in MODELS:
        explore(m)
