"""Reconstruct available endpoints of ca09a29. Read only, run with NumPy."""

import csv
import json
import itertools
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_mechanisms import hashes  # noqa: E402
from mechanisms.stats import interval  # noqa: E402

BASE = ROOT / "results/mechanisms"
MODELS = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Hermes-3-Llama-3.1-8B"]
W = np.random.default_rng(49031).multinomial(24, np.full(24, 1 / 24), size=5000)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check(a, b):
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=0)


@lru_cache(None)
def resample(n):
    return np.random.default_rng(49031).multinomial(n, np.full(n, 1 / n), size=5000) / n


def verify(x, v, primary=False):
    z = np.asarray(x, dtype=float)
    z = z[np.isfinite(z)]
    assert len(z) == v["families"]
    a = (
        interval(z)
        if primary
        else dict(mean=z.mean(), ci95=np.quantile(resample(len(z)) @ z, [0.025, 0.975]))
    )
    for k in ("mean", "ci95", "ci98_75", "positive", "negative"):
        if k in v:
            check(a[k], v[k])
    if primary:
        assert "ci98_75" in v


def describe(x):
    y = interval(np.array(x))
    return np.round([y["mean"], *y["ci95"]], 6).tolist()


def grid(rows):
    idx = {}
    for r in rows:
        k = (
            int(r["family"]),
            r["schema"],
            int(r["d"]),
            int(r["slot"]),
            int(r["v"]),
            int(r["o"]),
            int(r["alt"]),
        )
        assert k not in idx
        idx[k] = r
        r["act"] = {
            ("correct", "correct"): "both",
            ("correct", "foil"): "early",
            ("foil", "correct"): "late",
            ("foil", "foil"): "reverse",
        }.get((r["early_choice"], r["late_choice"]), "other")
        assert (r["eligible"] == "True") == (
            r["natural_P"] != "missing" and r["natural_F"] != "missing"
        )
    assert set(idx) == set(
        itertools.product(range(24), ("code", "flag"), (0, 3), (1, 2), (1, -1), (1, -1), (0, 1))
    )
    return idx


def vec(idx, d, s, fn, sch=None):
    return np.array(
        [
            np.mean(
                [
                    fn(r)
                    for k, r in idx.items()
                    if k[0] == i and k[2:4] == (d, s) and (not sch or k[1] == sch)
                ]
            )
            for i in range(24)
        ]
    )


def rates(idx, d, s, site, state="both", sch=None):
    return vec(idx, d, s, lambda r: r[site] == state, sch)


def g(idx, d, sch=None):
    def change(s):
        return rates(idx, d, s, "natural_F", sch=sch) - rates(idx, d, s, "natural_P", sch=sch)

    return change(1) - change(2)


def transitions(name, idx, j):
    print(
        name,
        "eligible",
        sum(r["eligible"] == "True" for r in idx.values()),
        Counter(r[k] for r in idx.values() for k in ("early_choice", "late_choice")),
    )
    for d, s in itertools.product((0, 3), (1, 2)):
        sub = [r for k, r in idx.items() if k[2:4] == (d, s)]
        for sch in ("code", "flag"):
            base = f"d{d}/s{s}/{sch}"
            for state in ("both", "late"):
                verify(
                    rates(idx, d, s, "act", state, sch), j["estimates"][base + "/actual_" + state]
                )
            verify(
                vec(idx, d, s, lambda r: r["eligible"] == "True", sch),
                j["estimates"][base + "/pair_coverage"],
            )
            for field in ("natural", "fixed", "legacy", "fixed_all"):
                cells = [[] for _ in range(24)]
                for r in sub:
                    if r["schema"] == sch and (r["eligible"] == "True" or field == "fixed_all"):
                        cells[int(r["family"])].append(r)
                if not any(cells):
                    continue
                src = "fixed" if field == "fixed_all" else field
                for a, b in itertools.product(
                    ("both", "late", "early", "reverse", "tie"), repeat=2
                ):
                    v = [
                        np.mean([r[src + "_P"] == a and r[src + "_F"] == b for r in group])
                        if group
                        else np.nan
                        for group in cells
                    ]
                    verify(v, j["estimates"][base + "/" + field + "/" + a + "_to_" + b])
        if d == 0:
            print(
                s,
                "P both to actual",
                Counter(r["act"] for r in sub if r["natural_P"] == "both"),
                "actual both from P",
                Counter(r["natural_P"] for r in sub if r["act"] == "both"),
            )
    if j["primary"]:
        verify(g(idx, 0), j["primary"], True)
        print("G by schema", *[describe(g(idx, 0, sch)) for sch in ("code", "flag")])
    print(
        "disagreements",
        *[
            sum(
                (r["act"] == "both") != (r[k + "_F"] == "both")
                for r in idx.values()
                if r["eligible"] == "True"
            )
            for k in ("natural", "fixed", "legacy")
        ],
    )


def intervention(j, meta):
    # Reconstruct factorial means from reported arm shifts and rescues/damages.
    def v(k):
        return j["estimates"][k]["mean"]

    p = meta["pivot"]
    for d in ("d0", "d3"):
        for metric in ("shift", "correct"):

            def arm(name):
                base = d + "/arm/" + name + "/"
                return (
                    v(base + "shift")
                    if metric == "shift"
                    else v(base + "rescue") - v(base + "damage")
                )

            root = d + "/" + metric + "/"
            if meta["settings"]["part"] == "bridge":
                for phase, tag in (
                    ("pre", str(p - 1)),
                    ("post", str(p)),
                    ("hold", "hold" + str(p)),
                    ("late_hold", "hold" + str(p + 1)),
                ):
                    for i, name in enumerate(("source", "digit", "position")):
                        effect = (
                            sum(
                                (1 if x[i] == "+" else -1) * arm(tag + "/" + "".join(x))
                                for x in itertools.product("+-", repeat=3)
                            )
                            / 8
                        )
                        check(effect, v(root + phase + "/" + name))
                check(v(root + "pre/source") - v(root + "hold/source"), v(root + "source_block"))
            else:
                for dose in ("0.02", "0.01"):
                    delta = {}
                    for kind in ("target", "random", "other"):
                        tag = dose + "/" + kind + "/"
                        free = (arm(tag + "1,0") - arm(tag + "-1,0")) / 2
                        held = (arm(tag + "clamp1") - arm(tag + "clamp-1")) / 2
                        delta[kind] = held - free
                        check(delta[kind], v(root + tag + "held_minus_free"))
                        second = (arm(tag + "0,1") - arm(tag + "0,-1")) / 2
                        joint = (arm(tag + "1,1") - arm(tag + "-1,-1")) / 2
                        check(joint - free - second, v(root + tag + "nonadditive"))
                    for ctrl in ("other", "random"):
                        check(
                            delta["target"] - delta[ctrl],
                            v(root + dose + "/attenuation_vs_" + ctrl),
                        )
    main = "source_block" if meta["settings"]["part"] == "bridge" else "0.02/attenuation_vs_other"
    check(v("d0/shift/" + main), v(j["endpoint"]))
    if j["primary"]:
        check(v(j["endpoint"]), j["primary"]["mean"])


def linked(idx1, idx2):
    for key in idx1:
        assert idx1[key]["history"] == idx2[key]["history"]
    common = np.zeros((24, 2, 2), int)
    per = np.zeros((2, 24, 2, 2), int)
    for key, r in idx1.items():
        if key[2:4] != (0, 1):
            continue
        q = idx2[key]
        if not (r["eligible"] == q["eligible"] == "True"):
            continue
        it = (key[0], int(r["act"] == "both"), int(q["act"] == "both"))
        per[(int(key[1] == "flag"),) + it] += 1
        if r["natural_P"] == q["natural_P"] == "both":
            common[it] += 1
    z = W @ common.reshape(24, 4)
    print(
        "Both read correctly at pivot",
        common.sum(0).tolist(),
        "families",
        np.sum(common.sum((1, 2)) > 0),
        "CI",
        np.quantile((z[:, 2] - z[:, 1]) / z.sum(1), [0.025, 0.975]),
    )

    def phi(z):
        a, b, c, d = z.reshape(-1, 4).T
        return (a * d - b * c) / np.sqrt((a + b) * (c + d) * (a + c) * (b + d))

    corr = []
    for mat in [*per, per.sum(0)]:
        draws = phi(W @ mat.reshape(24, 4))
        corr.append(draws)
        print(
            "schema table",
            mat.sum(0).tolist(),
            "phi",
            phi(mat.sum(0)),
            np.nanquantile(draws, [0.025, 0.975]),
        )
    print("flag minus code phi interval", np.nanquantile(corr[1] - corr[0], [0.025, 0.975]))


def main():
    data = {}
    meta = {}
    checks = hashes()
    for p in sorted(BASE.glob("*/*/*/summary.json")):
        name = p.parents[2].name
        part = p.parent.name
        x = read(p.parent / "manifest.json")
        cfg = x["settings"]
        style = cfg["style"]
        j = read(p)
        assert x["hashes"] == checks and p.parents[1].name == f"pilot-{style}-g6-s957202-n24"
        assert (
            Path(cfg["model"]).name,
            cfg["n"],
            cfg["part"],
            cfg["audit"],
            cfg["doses"],
            cfg["seed"],
            cfg["gap"],
        ) == (name, 24, part, False, [0.02, 0.01], 957202, 6)
        assert j["rows"] == (3072 if part == "track" else 384)
        assert bool(j["primary"]) == (not bool(j["warnings"]))
        assert x["weights"] and meta.setdefault(name, x["weights"]) == x["weights"]
        print(name, style, part, j["primary"] or "unavailable")
        if part == "track":
            with (p.parent / "pairs.csv").open(encoding="utf-8-sig", newline="") as f:
                idx = grid(list(csv.DictReader(f)))
            transitions(name, idx, j)
            data[name, style] = idx
        else:
            intervention(j, x)
    total = 0
    for path in BASE.glob("comparison/*/*/*/*.json"):
        with path.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as f:
            records = list(csv.DictReader(f))
        assert [int(r["family"]) for r in records] == list(range(24))
        obj = read(path)
        assert records[0].keys() - {"family"} == obj["estimates"].keys()
        for key, v in obj["estimates"].items():
            verify([float(r[key]) for r in records if r[key]], v)
            total += 1
        if obj["primary"]:
            k = "shared" if path.stem == "track" else obj["endpoint"]
            verify([float(r[k]) for r in records], obj["primary"], True)
        if path.stem == "bridge":
            for metric in ("shift", "correct"):
                k = metric + "/source_block"
                print(
                    metric,
                    "paired difference of layout contrasts",
                    describe(
                        np.array([float(r["d0/s1/" + k]) - float(r["d0/s2/" + k]) for r in records])
                    ),
                )
    print("Recomputed comparison fields", total)
    _, a, b, h = [data[name, "native"] for name in MODELS]
    for i in b:
        assert (b[i]["early_sha"], b[i]["late_sha"]) == (a[i]["early_sha"], a[i]["late_sha"])
    print(
        "8B minus 4B",
        interval(g(b, 0) - g(a, 0)),
        "depth interaction",
        describe(g(b, 0) - g(a, 0) - g(b, 3) + g(a, 3)),
    )
    linked(b, a)
    linked(b, h)
    for idx in (a, b, h):
        gap = rates(idx, 0, 1, "act") - rates(idx, 0, 2, "act")
        print(
            "strict layout effect, adverse bound",
            describe(gap),
            describe(gap - rates(idx, 0, 2, "act", "other")),
        )
        effect = [
            rates(idx, 0, 1, "act", sch=s) - rates(idx, 0, 2, "act", sch=s)
            for s in ("code", "flag")
        ]
        print("schema interaction", describe(effect[1] - effect[0]))


if __name__ == "__main__":
    main()
