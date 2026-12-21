"""Audit compact reports in 8e8f1b0 and reproduce exploratory contrasts. No weights needed."""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_retention import hashes
from retention.plan import ARMS
from retention.report import Estimates, accumulate, gates

root = Path(__file__).resolve().parent / "retention"


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


models = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Hermes-3-Llama-3.1-8B"]


def path(m, p):
    return root / models[m] / ("pilot-" + p if p != "legacy" else "replay-legacy")


def cast(v):
    if v in ["True", "False"]:
        return int(v == "True")
    try:
        return int(v) if v.lstrip("-").isdigit() else float(v)
    except ValueError:
        return v


def rows(m, p="native"):
    with (path(m, p) / "pairs.csv").open(encoding="utf8") as f:
        return [{k: cast(v) for k, v in r.items() if v != ""} for r in csv.DictReader(f)]


def data(m, p="native", d=0, s=1, e=False, ok=False):
    return [
        x
        for x in rows(m, p)
        if (x["d"] == d or d is None)
        and (x["slot"] == s or s is None)
        and (not e or x["selected"])
        and (not ok or x["eligible"])
    ]


def avg(rs, keys):
    return (
        " ".join(str(round(sum(x[k] for x in rs) / len(rs), 2)) for k in keys.split())
        if rs
        else "-"
    )


def counts(rs, keys):
    return " ".join(str(int(sum(x[k] for x in rs))) for k in keys.split())


def filt(rs, k, v=1):
    return [x for x in rs if x.get(k) == v]


def key(x):
    return tuple(x[t] for t in "family schema d slot alt v o history".split())


def join(xs, ys):
    y = {key(b): b for b in ys}
    return [(a, y[key(a)]) for a in xs if key(a) in y]


def summ(z, k):
    return (sum(x[k] > x["actual"] for x in z), sum(x[k] < x["actual"] for x in z))


W = np.random.default_rng(49031).multinomial(32, np.full(32, 1 / 32), size=5000)


def boot(rows, fn):
    a = np.zeros((32, 2))
    for x in rows:
        i = (x[0] if isinstance(x, tuple) else x)["family"]
        a[i] += (fn(x), 1)
    num, den = a.T
    if not den.sum():
        return None
    total = W @ den
    draws = (W @ num)[total > 0] / total[total > 0]
    return (
        num.sum() / den.sum(),
        *np.quantile(draws, [0.025, 0.975, 0.00625, 0.99375]),
        len(rows),
        np.count_nonzero(den),
        len(draws),
    )


def show(label, rs, fn, check=None):
    stats = boot(rs, fn)
    if not stats:
        return
    if stats[-1] < 4950:
        print(label, "sparse", stats[0], *stats[5:])
        return
    if check:
        assert np.allclose(stats[:5], [check["mean"], *check["ci95"], *check["ci98_75"]])
        assert stats[5:7] == (check["pairs"], check["families"])
    print(label, " ".join(f"{x:.4f}" for x in stats[:5]), *stats[5:])


def mid(x):
    return x["C0"] + x["near_attn_dC"] + x["near_mlp_dC"]


def audit():
    ref = {}
    weights = {}
    total = 0
    h = hashes()
    for p in ("native", "shared", "legacy"):
        for m in range(4) if p != "legacy" else (2, 3):
            f = path(m, p)
            meta = read(f / "manifest.json")
            cfg = meta["settings"]
            n = cfg["n"]
            assert (
                meta["hashes"] == h
                and meta["weights"]
                and meta["weights"] == weights.setdefault(m, meta["weights"])
            )
            assert (n, cfg["seed"]) == ((24, 957202) if p == "legacy" else (32, 1064102))
            v = rows(m, p)
            assert len(v) == len(set(map(key, v))) == 64 * n
            assert set(map(key, v)) == ref.setdefault(n, set(map(key, v)))
            assert all(x["family"] in range(n) for x in v)
            report = read(f / "summary.json")
            for k, value in gates(dict(enumerate(v)), p).items():
                assert value == report["quality"][k]
            e = Estimates(n)
            for x in v:
                assert x["edited"] == x["eligible"] * x["selected"]
                if x["selected"]:
                    assert all(k in x for k in ARMS)
                if x["eligible"]:
                    assert abs(x["B1"] - x["state_effect"] - x["cache_effect"]) < 1e-6
                    assert abs(mid(x) + x["far_mlp_dC"] + x["far_attn_dC"] - x["C1"]) < 1e-6
                    assert abs(x["dC"] - x["dB"] + x["dAbsR"]) < 1e-6
                    if x["edited"]:
                        for k in ARMS:
                            assert (
                                abs(x[k + "_effectC"] - x[k + "_effectB"] + x[k + "_effectAbsR"])
                                < 1e-6
                            )
                accumulate(e, x)
            assert set(e.d) == set(report["metrics"])
            for k, z in e.d.items():
                stat = report["metrics"][k]
                num, den = z.sum(axis=0)
                assert den == stat["pairs"] and np.count_nonzero(z[:, 1]) == stat["families"]
                assert abs(num / den - stat["mean"]) < 1e-7
                total += 1
            print(
                "audit", m, p, len(v), report["quality"]["reason"], report["quality"]["low_cells"]
            )
    print("recomputed metrics", total)


def primary():
    for p in ("native", "shared"):
        for m in (1, 3):
            file = (
                root
                / "comparison"
                / ("pilot-" + p)
                / (models[2] + "_minus_" + models[m])
                / "comparison.json"
            )
            stats = read(file)["metrics"]
            z = [
                (a, b)
                for a, b in join(data(2, p), data(m, p))
                if a.get("p_both") and b.get("p_both")
            ]
            for k in ("actual", "swap_transfer"):
                show((p, m, k), z, lambda q: q[0][k] - q[1][k], stats["d0/s1/P/" + k])
        z = data(1, p, e=True)
        stats = read(path(1, p) / "summary.json")["metrics"]
        show(
            p + " attention vs MLP",
            z,
            lambda x: x["near_attn"] - x["near_attn_noise"] - x["near_mlp"] + x["near_mlp_noise"],
            stats["d0/s1/itt/near_specific"],
        )
        show(
            p + " center vs distractor",
            z,
            lambda x: x["center"] - x["distractor"],
            stats["d0/s1/itt/center_minus_distractor"],
        )


def explore():
    for p in ("native", "shared"):
        joint = [(a, b) for a, b in join(data(1, p), data(2, p)) if a["p_both"] and b["p_both"]]
        print(p, Counter((a["event"], b["event"]) for a, b in joint))
        for case in ((0, 0), (0, 1), (1, 0), (1, 1)):
            subset = [(a, b) for a, b in joint if (a["actual"], b["actual"]) == case]
            print(
                "swap decomposition",
                case,
                len(subset),
                sum(b["swap_transfer"] - a["swap_transfer"] for a, b in subset),
            )
        for side in zip(*joint):
            print(
                "joint",
                counts(side, "actual"),
                avg(side, "C0 state_effect cache_effect dB dAbsR swap_transfer"),
            )
        for k in ["recovered", "maintained"]:
            show(k, joint, lambda j: int(j[1]["event"] == k) - int(j[0]["event"] == k))
        for t in (0, -0.25):
            z = [(a, b) for a, b in joint if mid(a) <= t and mid(b) <= t]
            show("both off midpoint " + str(t), z, lambda j: j[1]["actual"] - j[0]["actual"])
            for v in zip(*z):
                print(len(v), counts(v, "actual"), avg(v, "far_attn_dC far_mlp_dC C1"))
        for m in range(4):
            raw = data(m, p)
            z = filt(raw, "eligible")
            print(p, m, counts(raw, "actual candidate eligible"), Counter(x["event"] for x in z))
            groups = defaultdict(list)
            for x in z:
                groups[x["family"], x["schema"], x["alt"]].append(x["end"])
            print(
                "all permutations",
                Counter(g[0] for g in groups.values() if len(g) == 4 and len(set(g)) == 1),
            )
            if m not in (1, 2):
                continue
            on = filt(z, "p_both")
            off = [x for x in on if mid(x) <= 0]
            show("off midpoint -> both", off, lambda x: x["f_both"])
            print("robust", sum(x["C0"] > 0.25 and mid(x) < -0.25 and x["C1"] > 0.25 for x in z))
            for k in ("lost", "maintained", "recovered", "acquired"):
                u = filt(z, "event", k)
                print(
                    k,
                    len(u),
                    Counter(x["end"] for x in u),
                    sum(x["dB"] > 0 for x in u),
                    sum(x["far_mlp_dC"] > 0 for x in u),
                    avg(
                        u,
                        "C0 dB dAbsR dC state_effect cache_effect near_attn_dC near_mlp_dC far_attn_dC far_mlp_dC",
                    ),
                )
            ed = filt(raw, "selected")
            print("dose", Counter((x["actual"], x["half"], x["center"]) for x in ed))
            print(
                "center early/late,lock",
                Counter(
                    (x["center_early"], x["center_late"], x["center_lock"] - x["actual"])
                    for x in ed
                ),
            )
            print("layout", Counter(x["end"] for x in data(m, p, s=2)))
            for stage in ("lost", "recovered", "maintained", "acquired"):
                g = filt(ed, "event", stage)
                print(
                    "event editing",
                    stage,
                    len(g),
                    summ(g, "center"),
                    summ(g, "center_lock"),
                    summ(g, "far_mlp"),
                    summ(g, "far_attn"),
                )
            print("baseline", counts(ed, "actual p_both"))
            for name in ARMS:
                print(
                    name,
                    summ(ed, name),
                    counts(ed, name + "_early " + name + "_late"),
                    avg(ed, " ".join(name + "_effect" + k for k in ("B", "AbsR", "C"))),
                )
            for k in ("actual", "center_lock", "noise", "amplify"):
                show("center minus " + k, ed, lambda x: x["center"] - x[k])
            show("free minus lock C", ed, lambda x: x["center_effectC"] - x["center_lock_effectC"])
            print(
                "rescues",
                Counter(x["event"] for x in ed if x["center"] > x["actual"]),
                "harms",
                Counter(x["event"] for x in ed if x["center"] < x["actual"]),
            )
            for flag in (True, False):
                failed = [x for x in ed if not x["actual"] and (x["event"] != "absent") == flag]
                print(
                    "earlier both", flag, len(failed), counts(failed, "center"), avg(failed, "C1")
                )
    for m in (1, 2):
        z = join(data(m, e=True), data(m, "shared", e=True))

        def effect(q):
            a, b = q
            return a["center"] - a["actual"] - b["center"] + b["actual"]

        show("protocol interaction " + str(m), z, effect)
        show(
            "interaction pref",
            z,
            lambda q: q[0]["center_pref"] - q[0]["f_both"] - q[1]["center_pref"] + q[1]["f_both"],
        )
        show(
            "interaction vs distractor",
            z,
            lambda q: q[0]["center"] - q[0]["distractor"] - q[1]["center"] + q[1]["distractor"],
        )
        show(
            "interaction versus lock",
            z,
            lambda q: q[0]["center"] - q[0]["center_lock"] - q[1]["center"] + q[1]["center_lock"],
        )
        for schema in ("code", "flag"):
            show("interaction " + schema, [(a, b) for a, b in z if a["schema"] == schema], effect)
        show("protocol interaction C", z, lambda q: q[0]["center_effectC"] - q[1]["center_effectC"])
        show(
            "both fail C",
            [(a, b) for a, b in z if not a["actual"] and not b["actual"]],
            lambda q: q[0]["center_effectC"] - q[1]["center_effectC"],
        )
        print(
            "matched center effects",
            Counter((a["center"] - a["actual"], b["center"] - b["actual"]) for a, b in z),
        )
        print(
            "leave one task out",
            np.round(
                [np.mean([effect(q) for q in z if q[0]["family"] != i]) for i in range(32)], 3
            ),
        )


if __name__ == "__main__":
    audit()
    print("mean, CI95, CI98.75, pairs, tasks, valid bootstrap draws")
    primary()
    explore()
