"""Audit ae38cd8 from repository root with NumPy and pandas. No raw model rerun."""

import hashlib
from itertools import combinations
from pathlib import Path
import json
import pandas as pd
import numpy as np
from functools import lru_cache

mods = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Hermes-3-Llama-3.1-8B"]


def path(t, m):
    return Path(
        "results", "boundaries" if t == "heads" else "controlprobe", m, "pilot-" + t
    )


@lru_cache(None)
def read(t, m, f="summary"):
    return json.loads((path(t, m) / (f + ".json")).read_text())


def df(t, m, f="pairs"):
    return pd.read_csv(
        path(t, m) / (f + ".csv"), low_memory=False, float_precision="round_trip"
    )


ts = ["gain", "layout", "separate", "joined", "heads"]
W = np.random.default_rng(49031).multinomial(64, np.full(64, 1 / 64), 5000)


def stat(d, y, n_tests=1):
    v = np.asarray(y, float)
    ok = np.isfinite(v)
    i = d.family.to_numpy()[ok]
    a = np.bincount(i, weights=v[ok], minlength=64)
    b = np.bincount(i, minlength=64)
    n = W @ b
    z = (W @ a)[n > 0] / n[n > 0]
    return [
        int(b.sum()),
        int((b > 0).sum()),
        a.sum() / b.sum(),
        *np.quantile(z, [0.025 / n_tests, 1 - 0.025 / n_tests]),
    ]


def rpt(d, k, y):
    n, f, v, lo, h = stat(d, y)
    print(f"{k} {n}/{f} {v:.4f} [{lo:.4f},{h:.4f}]")


key = ["family", "schema", "v", "o"]


def ordered(d, loc="wide"):
    return d[d.layout == loc].sort_values(key).reset_index(drop=True)


def check(x, y):
    np.testing.assert_allclose(x, y, atol=1e-8, equal_nan=True)


def verify(d, y, item, screen=None, t=""):
    n, f, v, *ci = stat(d, y)
    assert (n, f) == (item["pairs"], item["families"])
    check([v, *ci], [item["mean"], *item["ci95"]])
    if screen:
        check(stat(d, y, 4 if t == "heads" else 12)[3:], screen["ci_familywise"])
        assert screen["screen"] == "not_evaluable"


def inventory():
    for directory in ("controlprobe", "boundaries"):
        root = Path("results") / directory
        items = json.loads((root / "inventory.json").read_text())
        for file, digest in items.items():
            raw = (root / file).read_bytes()
            lf = raw.replace(b"\r\n", b"\n")
            assert digest in {
                hashlib.sha256(b).hexdigest()
                for b in (raw, lf, lf.replace(b"\n", b"\r\n"))
            }, file
        print(directory, len(items), "files verified allowing CRLF/LF conversion")


def audit():
    data = {}
    for t in ts:
        for m in mods:
            raw = df(t, m)
            assert (
                len(raw)
                == dict(gain=512, layout=3072, separate=1024, joined=512, heads=512)[t]
            )
            assert (
                set(raw.family) == set(range(64))
                and not raw.duplicated(
                    key + (["layout"] if t != "joined" else [])
                ).any()
            )
            d = (
                raw.sort_values(key).reset_index(drop=True)
                if t == "joined"
                else ordered(raw)
            )
            data[t, m] = d
            summary = read(t, m)
            if t != "joined":
                meta = read(t, m, "manifest")
                c = meta["settings"]
                assert (c["stage"], c["n"], c["seed"], c["audit"]) == (
                    "pilot",
                    64,
                    2153102 if t == "heads" else 2041102,
                    False,
                )
                assert meta["weights"] == read("gain", m, "manifest")["weights"]
                for file, digest in meta["hashes"].items():
                    assert (
                        hashlib.sha256(
                            Path(file).read_text(encoding="utf8").encode()
                        ).hexdigest()
                        == digest
                    ), file
                assert (
                    ((raw.early_choice == "correct") & (raw.late_choice == "correct"))
                    .eq(raw.actual)
                    .all()
                )
                check(raw.C, raw.B - raw.absR)
                for k, screen in summary["screen"].items():
                    verify(d, d[k.split("/")[1]], summary["metrics"][k], screen, t)
                targets = list(summary["screen"])
            if t == "gain":
                for s, sign in [("early", -1), ("late", 1)]:
                    check(
                        d["first_" + s],
                        sign * (d["push_" + s + "_mid"] - d["noise_" + s + "_mid"]),
                    )
                for k, name in [("m", "mlp_excess"), ("a", "attn_excess")]:
                    check(
                        d[name],
                        d["push_late_" + k]
                        - d["push_early_" + k]
                        - d["noise_late_" + k]
                        + d["noise_early_" + k],
                    )
                check(
                    d.mediated,
                    d.push_end - d.noise_end - d.lockM_end + d.noiseLockM_end,
                )
            if t in ("layout", "separate"):
                b = ordered(raw, "back")
                cols = key + [
                    "history",
                    "gold",
                    "foil",
                    "actual",
                    "R",
                    "B",
                    "eligible",
                    "early_choice",
                    "late_choice",
                    "prefix",
                ]
                assert d[cols].equals(data["gain", m][cols])
                if t == "layout":
                    data["back", m] = b
                    check(d.loss, d.actual - b.actual)
                    check(d.late_capture, b.both_late - d.both_late)
                    check(d.fixed_shift, b.F_base_R - d.F_base_R)
                    check(
                        d.content_specific,
                        (d.F_target_R - d.F_other_R - b.F_target_R + b.F_other_R) / 2,
                    )
                    for field in ["R", "B", "pref"]:
                        check(d["F_history_" + field], b["F_suffix_" + field])
                        check(b["F_history_" + field], d["F_suffix_" + field])
                        check(d["F_joint_" + field], b["F_base_" + field])
                        check(b["F_joint_" + field], d["F_base_" + field])
                else:
                    assert b[cols].equals(data["back", m][cols])
                    data["sb", m] = b
                    for k in ["S", "M", "So", "Mo", "Sr", "Mr", "Sd", "Md", "Sv", "Mv"]:
                        name = k + "adj" if len(k) == 1 else k
                        ctrl = k[0] + "n"
                        for metric in ("net", "absR", "B"):

                            def slope(label):
                                return (
                                    raw[label + "_plus_" + metric]
                                    - raw[label + "_minus_" + metric]
                                )

                            check(
                                raw[name + "_" + metric],
                                (1 if k.startswith("S") else -1)
                                * (slope(k) - slope(ctrl)),
                            )
                    check(raw.select_B, raw.Sadj_B - raw.Madj_B)
                    check(raw.select_abs, raw.Sadj_absR - raw.Madj_absR)
            if t == "joined":
                w, b = data["separate", m], data["sb", m]
                check(d.loss, w.actual - b.actual)
                assert (d.group.eq("lost") == d.loss.eq(1)).all()
                check(d.mlp_excess, data["gain", m].mlp_excess)
                targets = list(summary)
                targets = [k for k in targets if k.startswith("assigned/")]
                for k in targets:
                    verify(d, d[k.split("/")[1]], summary[k])
                for tag in (
                    "pm",
                    "S_plus",
                    "M_minus",
                    "So_plus",
                    "Mo_minus",
                    "Sd_plus",
                    "Md_minus",
                ):
                    check(d[tag + "_closure"], b[tag + "_net"] - w[tag + "_net"])
                    check(d[tag + "_back"], b[tag + "_net"])
            if t == "heads":
                a, b = [d[d.schema == s] for s in ["code", "flag"]]
                assert (
                    a[["family", "o", "v", "history"]].values.tolist()
                    == b[["family", "o", "v", "history"]].values.tolist()
                )
                check(d.plus_gain, d.plus_net - d.local_net)
                for tag, var in [
                    ("gain", "plus_gain"),
                    ("net", "plus_net"),
                    ("within", "within_gain"),
                    ("match", "plus_match_gain"),
                ]:
                    check(a["field_" + tag], b[var].values - a[var].values)
                check(d.plus_net, d.plus_rescue - d.plus_harm)
        root = path(t, mods[0]).parents[1] / "comparison" / ("pilot-" + t)
        seen = set()
        for file in root.glob("*/comparison.json"):
            x, y = file.parent.name.split("_minus_")
            seen.add(frozenset((x, y)))
            obj = json.loads(file.read_text())
            a, b = data[t, x], data[t, y]
            assert a[key + ["history"]].equals(b[key + ["history"]])
            if t != "joined":
                assert obj["left"] == read(t, x, "manifest") and obj["right"] == read(
                    t, y, "manifest"
                )
                obj = obj["metrics"]
            for k in targets:
                v = k.split("/")[1]
                verify(a, a[v] - b[v], obj[k])
        assert seen == set(map(frozenset, combinations(mods, 2)))
        print(
            t, len(targets), "contrasts checked on each model and all six model pairs"
        )
    return data


def explore(data):
    for m in mods:
        print("\n", m, "n / families, mean [95% task-bootstrap CI]")
        g, lw, lb, s, b, h, j = [
            data[t, m]
            for t in ["gain", "layout", "back", "separate", "sb", "heads", "joined"]
        ]
        rpt(g, "far net projected writes", g.mlp_excess + g.attn_excess)
        rpt(g, "locked end", g.lockM_end - g.noiseLockM_end)
        rpt(g, "orth final subtract random", g.orth_end - g.orthNull_end)
        for side, k in [("early", -1), ("late", 1)]:
            p = g[g[side + "_flip"] == 1]
            after = p.base_m + p["push_" + side + "_m"]
            print(
                side,
                "readout flips / tasks / M delta follows / M signed write flips",
                len(p),
                p.family.nunique(),
                int((p["push_" + side + "_m"] * k > 0).sum()),
                int((p.base_m * after < 0).sum()),
            )
        for field in ["R", "B", "pref"]:
            y00, y10, y01, y11 = [
                lw["F_" + cell + "_" + field]
                for cell in ("base", "history", "suffix", "joint")
            ]
            rpt(lw, "four-cell interaction " + field, y11 - y10 - y01 + y00)
        for tag, z in [("wide", lw), ("back", lb)]:
            for op in ["early", "late", "key", "value", "phase", "history", "suffix"]:
                rpt(z, tag + " <- " + op, z["F_" + op + "_R"] - z.F_base_R)
        lost = j.loss.eq(1)
        # Both perturbations and clamps were measured on Wide, including
        # for the matched subset that failed naturally on Back.
        for group, x in [
            ("successful Wide", g[g.actual == 1]),
            ("lost on Back", g[lost]),
        ]:
            for side, opposite in [("late", "early"), ("early", "late")]:
                a, noise, locked, sham = [
                    x[name + "_" + side + "_induce_" + opposite]
                    for name in ("push", "noise", "lockM", "noiseLockM")
                ]
                print(
                    group,
                    side,
                    "induced / locked / overlap",
                    int(a.sum()),
                    int(locked.sum()),
                    int((a * locked).sum()),
                )
                rpt(
                    x,
                    side + " targeted induction by free minus locked",
                    (a - noise) - (locked - sham),
                )
        z = lb[lost]
        n = max(
            int(k.split("_")[0][4:])
            for k in z
            if k.startswith("step") and k.endswith("_R")
        )
        R = z[[f"step{i}_R" for i in range(n + 1)]].values
        B = z[[f"step{i}_B" for i in range(n + 1)]].values
        late = R > abs(B)
        print(
            "natural lost, tasks, both late",
            len(z),
            z.family.nunique(),
            z.both_late.sum(),
        )
        rpt(z, "late at P on lost", late[:, 0])
        rpt(z, "late throughout on lost", late.all(axis=1))
        print("last new late", int((~late[:, -2] & late[:, -1]).sum()))
        print("late at P, before and after last MLP", late[:, [0, -2, -1]].sum(axis=0))
        print(
            "weak margins before and after last MLP",
            (B - abs(R))[:, [-2, -1]].mean(axis=0),
        )
        rpt(lw, "shift at P", lw.back_minus_wide_step0_R)
        rpt(s, "joint dose difference Back minus Wide", b.pm_dose - s.pm_dose)
        for field in ["R", "B"]:
            rpt(
                lw,
                "final sublayer shift " + field,
                lw[f"back_minus_wide_step{n}_{field}"]
                - lw[f"back_minus_wide_step{n - 1}_{field}"],
            )
        for loc, x in [("wide", s), ("back", b)]:
            print(
                loc,
                "S / M / shared / joint rescue / joint harm",
                x[["S_plus_rescue", "M_minus_rescue", "shared", "pm_rescue", "pm_harm"]]
                .sum()
                .tolist(),
            )
            rpt(x, loc + " joint net", x.pm_net)
        rpt(s, "reduction of layout loss", b.pm_net - s.pm_net)
        for tag in ["Sadj", "Madj"]:
            other = tag[0] + "o"
            rpt(s, tag + " minus projected", s[tag + "_net"] - s[other + "_net"])
        rpt(b[lost], "joint rescue on lost", b[lost].pm_net)
        q = b[lost & b.treated.eq(1)]
        print(
            "lost edited/improved/mean before, delta, after",
            len(q),
            int((q.pm_C > 0).sum()),
            q.C.mean(),
            q.pm_C.mean(),
            (q.C + q.pm_C).mean(),
        )
        for cut in (q.C <= -15, (q.C > -15) & (q.C <= -5), q.C > -5):
            print("by C band", int(cut.sum()), int(q.loc[cut, "pm_rescue"].sum()))
        for schema, x in h.groupby("schema"):
            rpt(x, schema + " native shift net", x.plus_net)
            print(schema, "rescue / harm", x.plus_rescue.sum(), x.plus_harm.sum())
        rpt(h, "receiver minus donor", h.receiver_effect - h.donor_effect)
        rpt(h, "prefix minus schema", h.prefix_effect - h.schema_effect)


if __name__ == "__main__":
    inventory()
    explore(audit())
