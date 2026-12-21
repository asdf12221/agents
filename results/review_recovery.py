"""Offline audit of 0642a87. Only reads uploaded compact files. Run from the repository root."""

from pathlib import Path
from collections import Counter
import json
import csv
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_recovery import hashes
from recovery.plan import primary, expected, NATURAL
from recovery.metrics import match
from recovery.report import Estimates, accumulate, matched, quality
from recovery.support import overlap
from mechanisms.keys import key

root = Path(__file__).resolve().parent / "recovery"
names = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Hermes-3-Llama-3.1-8B"]


def path(m, b=0):
    return root / names[m] / ("pilot-bridge" if b else "pilot-natural")


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def comp(m, b=0):
    return read(
        root
        / "comparison"
        / path(m, b).name
        / (names[2] + "_minus_" + names[m])
        / "comparison.json"
    )


def summ(m, b=0):
    return read(path(m, b) / "summary.json")


def fmt(x, adj=False):
    if not x:
        return "-"
    return "%.4f [%s] %d/%d" % (
        x["mean"],
        ",".join("%.4f" % n for n in x.get("ci98_75" if adj else "ci95", [])),
        x["pairs"],
        x["families"],
    )


def cast(v):
    if v in ("True", "False"):
        return int(v == "True")
    try:
        return int(v) if v.lstrip("-").isdigit() else float(v)
    except ValueError:
        return v


def rows(m, b=0, main=True):
    with (path(m, b) / "pairs.csv").open(encoding="utf8") as f:
        allr = [{k: cast(v) for k, v in r.items() if v != ""} for r in csv.DictReader(f)]
    return [x for x in allr if primary(x) or not main]


def filt(g, k, v=1):
    return [x for x in g if x.get(k) == v]


def idx(x):
    return x["family"], key(x), x["history"]


def join(a, b):
    m = {idx(x): x for x in b}
    return [(x, m[idx(x)]) for x in a if idx(x) in m]


def tot(g, k):
    return sum(x[k] for x in g)


def av(g, ks):
    return " ".join("%.3f" % np.mean([x[k] for x in g if k in x]) for k in ks.split()) if g else "-"


def counts(g, ks):
    return " ".join(str(int(tot(g, k))) for k in ks.split())


def gains(g, k):
    return sum(x[k] > 0 for x in g), sum(x[k] < 0 for x in g)


W = np.random.default_rng(49031).multinomial(48, np.full(48, 1 / 48), size=5000)


def estimate(g, fn):
    stat = np.zeros((48, 2))
    for x in g:
        stat[(x[0] if isinstance(x, tuple) else x)["family"]] += [fn(x), 1]
    if not len(g):
        return "empty"
    a, b = stat.T
    num, den = W @ a, W @ b
    if (den > 0).sum() < 4950:
        return "sparse"
    ci = np.quantile(num[den > 0] / den[den > 0], [0.025, 0.975])
    return "%.2f[%.2f,%.2f] %d/%d" % (
        a.sum() * 100 / b.sum(),
        100 * ci[0],
        100 * ci[1],
        len(g),
        (b > 0).sum(),
    )


def nat(x):
    return x["last_need_pref"] - x["first_need_pref"]


def art(x):
    return x["lock_first_pref"] - x["lock_last_pref"]


def replay(x):
    return x["only_far_net"] - x["center_net"]


def same_metric(ref, rs, fn):
    e = Estimates(48)
    for q in rs:
        e.add((q[0] if isinstance(q, tuple) else q)["family"], "test", fn(q))
    result = e.finish()["test"]
    for k, v in ref.items():
        assert np.allclose(result[k], v), (k, result[k], v)
    return fmt(result, True)


def audit():
    ids = {}
    weights = {}
    meta = {}
    count = 0
    h = hashes()
    for m in range(4):
        for b in (0, 1):
            p = path(m, b)
            info = read(p / "manifest.json")
            meta[m, b] = info
            cfg = info["settings"]
            part = cfg["study"]
            assert (cfg["seed"], cfg["n"], cfg["gap"]) == (1217402, 48, 6)
            assert info["hashes"] == h and info["weights"] == weights.setdefault(m, info["weights"])
            r = rows(m, b, False)
            table = set(map(idx, r))
            assert len(r) == len(table) and table == ids.setdefault(b, table)
            assert set((x["family"], key(x)) for x in r) == {
                (i, k) for i in range(48) for k in expected(i, part)
            }
            s = summ(m, b)
            assert s["quality"] == quality(r, part)
            e = Estimates(48)
            for x in r:
                accumulate(e, x, part)
                if not x["eligible"]:
                    continue
                if b:
                    assert not x["prefix_changed"]
                    for mode in ("route", "lock", "frozen"):
                        for metric in ("pref", "top", "C"):
                            prefix = mode + "_" + metric + "_"
                            assert (
                                abs(
                                    x[prefix + "total"]
                                    - sum(x[prefix + k] for k in ("prefix", "prompt", "donor"))
                                )
                                < 1e-6
                            )
                            assert not x[prefix + "prefix"]
                else:
                    assert abs(x["mid"] - x["C0"] - x["near_attn_dC"] - x["near_mlp_dC"]) < 1e-6
                    assert abs(x["C1"] - x["mid"] - x["far_attn_dC"] - x["far_mlp_dC"]) < 1e-6
                    if primary(x):
                        assert all(k + "_pref" in x for k in NATURAL)
                        assert x["far_need_call"] == x["null_far_net"] - x["erase_far_net"]
                        assert x["far_dependency"] == x["lock_near_net"] - x["lock_far_net"]
            if not b:
                pairs = matched(e, r)
                with (p / "matches.csv").open(encoding="utf8") as f:
                    assert list(csv.DictReader(f)) == [
                        {k: str(v) for k, v in row.items()} for row in pairs
                    ]
                for k, rescue in (("natural", False), ("rescue", True)):
                    result = overlap(r, 48, rescue)
                    for field, v in read(p / "overlap.json")[k].items():
                        assert np.allclose(v, result[field])
            assert set(e.d) == set(s["metrics"])
            for k, a in e.d.items():
                metric = s["metrics"][k]
                num, den = a.sum(0)
                assert (
                    np.isclose(num / den, metric["mean"])
                    and den == metric["pairs"]
                    and (a[:, 1] > 0).sum() == metric["families"]
                )
                count += 1
            print(names[m], part, len(r), s["quality"])
        both = join(rows(m), rows(m, 1))
        assert len(both) == 384 and all(
            x["actual"] == y["actual"] and x["eligible"] == y["eligible"] for x, y in both
        )
        assert all(
            x["center_pref"] == y["NN_local_pref"] + y["schedule_pref"]
            for x, y in both
            if x["eligible"]
        )
    for m in (0, 1, 3):
        for b in (0, 1):
            c = comp(m, b)
            assert c["left"] == meta[2, b] and c["right"] == meta[m, b]
            g = join(rows(2, b), rows(m, b))
            assert len(g) == (384 if b else 768)
            if not b:
                off = [(x, y) for x, y in g if x.get("off") and y.get("off")]
                print(
                    "off cross 8B minus",
                    names[m],
                    same_metric(
                        c["metrics"]["off/actual"], off, lambda q: q[0]["actual"] - q[1]["actual"]
                    ),
                )
                print("paired calls", Counter((x["actual"], y["actual"]) for x, y in off))
                if m == 1:
                    for group in ("p_both", "off", "deep"):
                        pool = [(x, y) for x, y in g if x[group] and y[group]]
                        print(
                            group,
                            Counter((x["actual"], y["actual"]) for x, y in pool),
                            Counter((x["event"], y["event"]) for x, y in pool),
                        )
                    print(
                        "caliper",
                        sum(
                            x["side"] == y["side"] and abs(x["mid"] - y["mid"]) <= 0.5
                            for x, y in off
                        ),
                    )
            else:
                usable = [(x, y) for x, y in g if x["eligible"] and y["eligible"]]
                print(
                    "bridge differential",
                    names[m],
                    same_metric(
                        c["metrics"]["route_pref_total"],
                        usable,
                        lambda q: q[0]["route_pref_total"] - q[1]["route_pref_total"],
                    ),
                )
    print("Verified means and denominators", count)
    for m, b, k, subset, fn in [
        (
            2,
            0,
            "off/far_need_call",
            filt(rows(2), "off"),
            lambda x: x["null_far_net"] - x["erase_far_net"],
        ),
        (1, 0, "main/far_dependency", rows(1), lambda x: x["lock_near_net"] - x["lock_far_net"]),
        (
            1,
            1,
            "main/route_pref_total",
            rows(1, 1),
            lambda x: x["NN_local_pref"] - x["SF_local_pref"],
        ),
    ]:
        print(k, same_metric(summ(m, b)["metrics"][k], subset, fn))


def specificity(v, other):
    """Among successful pairs, reweight overlapping schema x final-margin bins."""
    pools = {}
    for x in v:
        if not (x["actual"] and x["C1"] > 0 and x["event"] in ("recovered", other)):
            continue
        block = pools.setdefault((x["schema"], int(x["C1"] / 0.5)), np.zeros((48, 2, 2)))
        block[x["family"], int(x["event"] == "recovered")] += (1, x["far_need_call"])
    draws = np.vstack((np.ones(48), W))
    num = np.zeros(len(draws))
    den = num.copy()
    support = np.zeros((48, 2))
    for block in pools.values():
        if not block[:, :, 0].sum(0).all():
            continue
        support += block[:, :, 0]
        n0, s0, n1, s1 = (draws @ block.reshape(48, 4)).T
        scale = np.maximum(n0 + n1, 1)
        num += (s1 * n0 - s0 * n1) / scale
        den += n0 * n1 / scale
    valid = den[1:] > 0
    if min((support > 0).sum(0)) < 20 or valid.sum() < 4950:
        return "sparse"
    return (
        support.sum(0),
        num[0] / den[0],
        np.quantile(num[1:][valid] / den[1:][valid], [0.025, 0.975]),
    )


def natural(m):
    r = rows(m)
    v = filt(r, "eligible")
    o = filt(v, "off")
    print(names[m], len(r), len(v), tot(r, "actual"), Counter(x["event"] for x in v))
    print("center and locked", Counter((x["center_net"], x["lock_far_net"]) for x in v))
    print("loss side", Counter(x["end"] for x in v if x["event"] == "lost"))
    print(
        "conditional on success by event",
        [(k, specificity(v, k)) for k in ("acquired", "maintained")],
    )
    print(
        "joint over failure groups",
        [
            (len(g), tot(g, "center_net"))
            for i in (1, 0)
            for g in [[x for x in v if not x["actual"] and x["ever"] == i]]
        ],
    )
    print("new successes by task", len(set(x["family"] for x in v if x["center_net"] == 1)))
    print("losses by event", Counter(x["event"] for x in v if x["center_net"] == -1))
    print(
        "schema subgroups",
        [
            (s, estimate(filt(v, "schema", s), nat), estimate(filt(v, "schema", s), art))
            for s in ("code", "flag")
        ],
    )
    print("off", len(o), tot(o, "actual"), "all/off gains, harms, final success")
    for k in ("erase_far", "null_far", "center", "lock_near", "lock_far", "lock_all", "only_far"):
        print(k, [(gains(g, k + "_net"), tot(g, k + "_net") + tot(g, "actual")) for g in (r, o)])
    print(
        "only_far minus center",
        estimate(r, replay),
        "lock_near minus center",
        estimate(r, lambda x: x["lock_near_net"] - x["center_net"]),
    )
    print("center versus late lock off", estimate(o, lambda x: x["center_net"] - x["lock_far_net"]))
    print("all center/only_far net", Counter((x["center_net"], x["only_far_net"]) for x in r))
    print("early/late responses", Counter((x["center_early"], x["center_late"]) for x in r))
    for label, g in [("off", o), ("all", v)]:
        print(label, "late minus early dependence", estimate(g, nat), estimate(g, art))
        print(
            "first,last,attention,center-first,center-last",
            av(g, "first_need_pref last_need_pref attn_need_pref"),
            av(g, "center_pref lock_first_pref lock_last_pref"),
        )
        print(
            "same contrast, margins",
            estimate(g, lambda x: (x["last_need_C"] - x["first_need_C"]) / 100),
            estimate(g, lambda x: (x["lock_first_C"] - x["lock_last_C"]) / 100),
        )
    for event in ("maintained", "recovered", "acquired"):
        g = filt(filt(v, "actual"), "event", event)
        print(event, len(g), counts(g, "erase_far_net null_far_net center_net"), av(g, "C1"))
    for rescue in (False, True):
        g = list(match(v, rescue))
        print(
            "match",
            rescue,
            len(g),
            [
                (counts(h, "actual center_net only_far_net"), av(h, "mid C1"))
                for h in list(zip(*g))[:2]
            ],
        )
        if not rescue:
            for c in (0.25, 0.5, 1.0):
                z = list(match(v, False, c))
                print(
                    c,
                    "matched midpoint, historical edge on edit",
                    estimate(z, lambda q: q[0]["center_net"] - q[1]["center_net"]),
                    estimate(z, lambda q: q[0]["only_far_net"] - q[1]["only_far_net"]),
                )
            print("terminal advantage", estimate(g, lambda q: (q[0]["C1"] - q[1]["C1"]) / 100))


def bridge(m):
    g = filt(rows(m, 1), "eligible")
    print(
        "independent protocol responses",
        av(g, "NN_local_B NN_local_absR NN_local_C SF_local_B SF_local_absR SF_local_C"),
    )
    print(
        "baseline conditioning",
        Counter((x["NN_pref"], x["SF_pref"], x["NN_local_pref"], x["SF_local_pref"]) for x in g),
    )
    print(
        names[m],
        "base",
        counts(g, "NN_pref SF_pref"),
        "pref changes",
        Counter((x["NN_local_pref"], x["SF_local_pref"]) for x in g),
    )
    print(
        "margin up/down",
        sum(x["NN_local_C"] > 0 > x["SF_local_C"] for x in g),
        sum(x["NN_local_C"] < 0 < x["SF_local_C"] for x in g),
    )
    for mode in ("route", "frozen", "lock"):
        name = "local_lock" if mode == "lock" else "local"
        for met in ("pref", "C"):

            def matrix(x):
                a = x["NN_" + name + "_" + met]
                b = x["SF_" + name + "_" + met]
                return (
                    a,
                    a - x[mode + "_" + met + "_donor_at_N"],
                    b + x[mode + "_" + met + "_donor_at_S"],
                    b,
                )

            print(
                mode,
                met,
                "NN NS SN SS",
                *(
                    estimate(g, lambda x: matrix(x)[j] / (100 if met == "C" else 1))
                    for j in range(4)
                ),
            )
    print(
        "change in donor component after lock",
        estimate(g, lambda x: x["route_pref_donor"] - x["lock_pref_donor"]),
    )
    print(
        "recipient-specific advantage",
        estimate(g, lambda x: (x["route_pref_donor_at_N"] - x["route_pref_donor_at_S"]) / 2),
    )
    for k in (
        "route_pref_prompt",
        "route_pref_donor",
        "schedule_pref",
        "route_top_total",
        "far_interaction_pref",
        "lock_pref_total",
    ):
        print(k, estimate(g, lambda x: x[k]))


if __name__ == "__main__":
    audit()
    print(
        "Exploratory estimates are pp [95% CI], except margins in logits. Counts are pairs/tasks."
    )
    for i in (1, 2, 3, 0):
        natural(i)
        bridge(i)
