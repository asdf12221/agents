"""Audit 0203346 compact results and compute exploratory paired contrasts.
Run from repository root. Needs NumPy and pandas. No model weights required.
"""

from pathlib import Path
from itertools import combinations, product
import json
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_writepaths import hashes
from writepaths.report import Estimates, specificity

ROOT = Path(__file__).resolve().parent / "writepaths"
MODELS = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Hermes-3-Llama-3.1-8B"]
KEY = ["family", "schema", "alt", "v", "o"]
META = KEY + ["history", "gold", "foil"]
BOOT = np.random.default_rng(49031).multinomial(64, np.full(64, 1 / 64), 5000)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def folder(i, p):
    return ROOT / MODELS[i] / ("pilot-" + p)


def load(i, p):
    data = pd.read_csv(folder(i, p) / "pairs.csv", float_precision="round_trip")
    assert len(data) == (1024 if p == "writes" else 512)
    assert not data.duplicated(KEY).any()
    expected = {
        (f, s, a, v, o)
        for f, s, a, v, o in product(
            range(64), ("code", "flag"), (0, 1), (1, -1), (1, -1)
        )
        if p == "writes" or a == f % 2
    }
    assert set(data[KEY].itertuples(index=False, name=None)) == expected
    return data


def check(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-8, atol=1e-9)


def stats(family, x):
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    a = np.bincount(family[ok], weights=x[ok], minlength=64)
    b = np.bincount(family[ok], minlength=64)
    n = BOOT @ b
    draws = (BOOT @ a)[n > 0] / n[n > 0]
    return [
        int(b.sum()),
        int((b > 0).sum()),
        a.sum() / b.sum(),
        *np.quantile(draws, [0.025, 0.975, 0.00625, 0.99375]),
    ]


def verify(d, x, entry, ci=False):
    x = np.asarray(x, float)
    fam = d.family.to_numpy()
    assert entry["pairs"] == np.isfinite(x).sum()
    assert entry["families"] == len(np.unique(fam[np.isfinite(x)]))
    check(np.nanmean(x), entry["mean"])
    if ci and "ci95" in entry:
        check(stats(fam, x)[3:], entry["ci95"] + entry["ci98_75"])


def coverage(d, p):
    return (
        d.eligible.eq(1)
        if p == "writes"
        else d.N_base_candidate.eq(1) & d.S_base_candidate.eq(1)
    )


def audit(i, p, d):
    s = read(folder(i, p) / "summary.json")
    m = read(folder(i, p) / "manifest.json")
    assert m["hashes"] == hashes() and m["weights"]
    assert [
        m["settings"][k] for k in ("n", "train", "seed", "fit_seed", "study", "stage")
    ] == [64, 48, 1476103, 1476102, p, "pilot"]
    for k, v in s["coverage"].items():
        check(coverage(d, p)[d.schema.eq(k)].mean(), v)
    groups = {
        "all": pd.Series(True, index=d.index),
        "flag": d.schema.eq("flag"),
        "code": d.schema.eq("code"),
    }
    matched = {}
    if p == "writes":
        assert s["fit"] == read(folder(i, p) / "fit.json")
        assert s["fit"]["available"] == ("natural_drop" in d.columns)
        groups.update(
            off=d.off.eq(True),
            off_failure=d.off.eq(True) & d.actual.eq(0),
            off_success=d.off.eq(True) & d.actual.eq(1),
            baseline_failure=d.eligible.eq(1) & d.actual.eq(0),
        )
        for event in d.event.dropna().unique():
            groups[event] = d.event.eq(event)
            groups["success_" + event] = d.event.eq(event) & d.actual.eq(1)
        if s["fit"]["available"]:
            est = Estimates(64)
            specificity(d[d.eligible.eq(1)].to_dict("records"), est)
            matched = est.finish()
        check(d.itt_replay, d.itt_add000 - d.itt_center)
        check(d.replay_gain, d.near_attn + d.near_mlp + d.far_attn)
        for k in ["call", "early", "late", "C", "top", "pref"]:
            check(d["add111_" + k], d["center_" + k])
        if s["fit"]["available"]:
            check(d.natural_drop, d.nat_orth_call - d.nat_recovery_call)
            check(d.edit_drop, d.art_orth_call - d.art_recovery_call)
    else:
        for t in ("N_", "S_"):
            check(d[t + "gap"], d[t + "sign"] + d[t + "allocation"] + d[t + "dose"])
            check(d[t + "gap"], d[t + "direction"] + d[t + "norm"])
            for b in ("0", "1"):
                for field in ("pref", "C", "top"):
                    check(
                        d[t + "route" + b * 3 + "_" + field],
                        d[t + "vec" + b * 2 + "_" + field],
                    )
    for name, entry in s["metrics"].items():
        g, k = name.split("/")
        if name in matched:
            for field in ("pairs", "families", "mean"):
                check(matched[name][field], entry[field])
        else:
            verify(
                d,
                d[k].where(groups[g]),
                entry,
                name
                in (
                    "all/itt_replay",
                    "off/natural_drop",
                    "off/edit_drop",
                    "all/S_direction",
                    "all/far_attn",
                ),
            )
    return len(s["metrics"])


def compare(tables, p):
    count = 0
    for a, b in combinations([2, 1, 3, 0], 2):
        root = (
            ROOT / "comparison" / ("pilot-" + p) / (MODELS[a] + "_minus_" + MODELS[b])
        )
        result = read(root / "comparison.json")
        x, y = tables[a, p], tables[b, p]
        ok = coverage(x, p) & coverage(y, p)
        assert result["coverage_ok"] == bool(ok.groupby(x.schema).mean().min() >= 0.95)
        for name, entry in result["metrics"].items():
            g, k = name.split("/")
            if g == "common":
                value = ok.where(x.schema.eq(k))
            else:
                value = x[k] - y[k]
                if g == "covered":
                    value = value.where(ok)
                if g == "both_off":
                    value = value.where(x.off.eq(True) & y.off.eq(True))
            verify(
                x,
                value,
                entry,
                k
                in (
                    "natural_drop",
                    "edit_drop",
                    "itt_replay",
                    "S_direction",
                    "far_attn",
                ),
            )
            count += 1
    return count


def extra(w, r):
    z = w[w.eligible == 1]

    def show(frame, label, v):
        n, f, m, lo, hi, *_ = stats(frame.family.to_numpy(), v)
        print(f"{label} {n}/{f} {m:.5f} [{lo:.5f}, {hi:.5f}]")

    def bias(arm):
        return (z[arm + "_late"] - z[arm + "_early"]) / 2

    a = bias("add111") - bias("add110")
    b = bias("add111") - bias("no_far")
    # No shared endpoint in this alternative attention contrast.
    alt = bias("add001") - bias("add000")
    show(z, "late_attention_R", a)
    show(z, "late_MLP_R", b)
    show(z, "opposite", a * b < 0)
    show(z, "opposite_disjoint", alt * b < 0)
    print(
        "attention positive, MLP negative, joint, family means",
        int((a > 0).sum()),
        int((b < 0).sum()),
        int(((a > 0) & (b < 0)).sum()),
        int((a.groupby(z.family).mean() > 0).sum()),
        int((b.groupby(z.family).mean() < 0).sum()),
    )
    for code in ("00", "01", "10", "11"):
        x = z["add" + code + "0_call"] - z["add" + code + "1_call"]
        show(z, "withhold_far_attention_" + code, x)
        print(
            "wins, losses, early/late margin <=0 among wins",
            int((x > 0).sum()),
            int((x < 0).sum()),
            z.loc[x > 0, ["add" + code + "1_early", "add" + code + "1_late"]]
            .le(0)
            .sum()
            .tolist(),
        )
    show(z, "100_minus_center", z.add100_call - z.center_call)
    show(z, "100_minus_000", z.add100_call - z.add000_call)
    show(z, "late_attn_early", z.add111_early - z.add110_early)
    show(z, "late_attn_late", z.add111_late - z.add110_late)
    if "natural_drop" in z:
        o = z[z.off.eq(True)]
        show(o, "natural_free_minus_clamp_C", o.natural_drop_C - o.nat_fixed_C)
        show(o, "edit_free_minus_clamp_C", o.edit_drop_C - o.edit_fixed_C)
        show(o, "natural_minus_edit", o.natural_drop - o.edit_drop)
        show(o, "natural_minus_edit_C", o.natural_drop_C - o.edit_drop_C)
        show(
            o,
            "acquired_minus_recovery_edit_energy",
            o.energy_acquired_edit - o.energy_recovery_edit,
        )
        show(o, "raw_minus_clean_loss", o.nat_raw_drop - o.nat_loss)
    show(r, "allocation_minus_sign", r.S_allocation - r.S_sign)
    for bits in ("011", "101", "110"):
        show(
            r,
            "S_" + bits + "_vs_111",
            r["S_route" + bits + "_pref"] - r.S_route111_pref,
        )
    print(
        "S shift C up/down",
        int((r.S_shuffle111_C > r.S_route111_C).sum()),
        int((r.S_shuffle111_C < r.S_route111_C).sum()),
    )
    for s in ("code", "flag"):
        u = r[r.schema.eq(s)]
        show(u, "S_shift_" + s, u.S_shuffle111_pref - u.S_route111_pref)
    show(r, "S_shuffle_vs_S", r.S_shuffle111_pref - r.S_route111_pref)
    show(r, "S_shuffle_vs_base", r.S_shuffle111_pref - r.S_base_pref)
    show(r, "S_shuffle_top_vs_S", r.S_shuffle111_top - r.S_route111_top)
    show(r, "S_shuffle_vs_N", r.S_shuffle111_pref - r.S_route000_pref)
    show(r, "S_shuffle_C_vs_S", r.S_shuffle111_C - r.S_route111_C)
    show(r, "N_shuffle_vs_N", r.N_shuffle000_pref - r.N_route000_pref)
    show(r, "matched_vs_cross", (r.N_gap - r.S_gap) / 2)
    show(r, "S_lock_gap", r.S_lock000_pref - r.S_lock111_pref)
    for name in ["S_base", "S_route000", "S_route111", "S_shuffle111"]:
        print(
            name,
            int(r[name + "_pref"].sum()),
            int(r[name + "_top"].sum()),
            int((r[name + "_pref"] > r.S_base_pref).sum()),
            int((r[name + "_pref"] < r.S_base_pref).sum()),
        )


def main():
    tables = {}
    count = 0
    for i, m in enumerate(MODELS):
        print(m)
        for p in ("writes", "reversal"):
            d = load(i, p)
            count += audit(i, p, d)
            tables[i, p] = d.sort_values(KEY).reset_index(drop=True)
            assert tables[i, p][META].equals(tables[0, p][META])
        w, r = tables[i, "writes"], tables[i, "reversal"]
        ma, mb = [read(folder(i, p) / "manifest.json") for p in ("writes", "reversal")]
        assert all(
            ma[k] == mb[k]
            for k in ("weights", "configs", "vocab", "template", "torch", "hf")
        )
        assert w[w.alt == w.family % 2][META].reset_index(drop=True).equals(r[META])
        extra(w, r)
    print(
        "verified single model and pairwise metrics",
        count,
        sum(compare(tables, p) for p in ("writes", "reversal")),
    )
    x, y = [tables[i, "reversal"] for i in (1, 2)]
    for state in (0, 1):
        joint = x.S_route111_pref.eq(state) & y.S_route111_pref.eq(state)
        for name, d in [("4B", x), ("8B", y)]:
            print(
                "common starting state",
                state,
                name,
                stats(
                    d.family.to_numpy(),
                    (d.S_shuffle111_pref - d.S_route111_pref).where(joint),
                ),
            )
    print(
        "Qwen4 minus Qwen8 shift",
        stats(
            x.family.to_numpy(),
            (x.S_shuffle111_pref - x.S_route111_pref)
            - (y.S_shuffle111_pref - y.S_route111_pref),
        ),
    )


if __name__ == "__main__":
    main()
