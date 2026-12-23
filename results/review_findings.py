"""Offline recount for SOURCE_CONTROL_FINDINGS.md from compact pilot tables."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ("Qwen3-8B", "Qwen3-4B", "Qwen3-1.7B", "Hermes-3-Llama-3.1-8B")
WEIGHTS = np.random.default_rng(2578198).multinomial(64, np.ones(64) / 64, 5000)


def check(ok, label):
    if not ok:
        raise ValueError(label)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def estimate(values):
    # Sorted by family, with equal number of observations in each family.
    a = values.reshape(64, -1).mean(axis=1)
    lo, hi = np.quantile(WEIGHTS @ a / 64, [.025, .975])
    return [round(float(n), 3) for n in (a.mean(), lo, hi)]


def layout(model):
    data = sorted(rows(ROOT / "layoutpath" / model / "pilot-path/pairs.csv"),
                  key=lambda r: (int(r["family"]), r["schema"], r["v"], r["source"]))

    def col(key):
        return np.array([float(r[key]) if r[key] else np.nan for r in data])

    check(np.array_equal(col("family"), np.arange(64).repeat(8)), "family count")
    check(len({tuple(r[k] for k in ("family", "schema", "v", "o")) for r in data}) == 512,
          "layout keys")
    for a, b in zip(data[::2], data[1::2]):
        check(a["source"] == "A" and b["source"] == "B" and a["o"] != b["o"]
              and all(a[k] == b[k] for k in ("family", "schema", "v"))
              and a["gold"] == b["foil"] and a["foil"] == b["gold"], "order pair")

    out = {}
    for side in ("W", "B"):
        actual = col(side + "_actual")
        out[side] = dict(success=actual.sum(), both_orders=actual.reshape(-1, 2).prod(1).sum())
    s = col("fixed_B_B")
    r = col("fixed_B_R")
    out["response"] = dict(
        positive=(s > 0).sum(), A_first=s[::2].mean(), B_first=s[1::2].mean(),
        order_difference=estimate(s[::2] - s[1::2]),
        layout_difference=estimate(s - col("fixed_W_B")),
        bias_difference=estimate(r - col("fixed_W_R")),
    )
    # Matched natural prefixes. Keep separate from the fixed-prefix diagnostics.
    target = (col("W_actual") == 1) & (col("B_late") == 1)
    target &= (col("W_eligible") == 1) & (col("B_eligible") == 1)

    def native(side):
        x, y = (col(side + "_" + k)[target] for k in ("x", "y"))
        check(np.isfinite(x + y).all(), "natural margins")
        return (x + y) / 2, (y - x) / 2

    sw, rw = native("W")
    sb, rb = native("B")
    out["lost_to_late"] = dict(
        n=target.sum(), families=len(set(col("family")[target])),
        means_Ws_Bs_Wr_Br=[x.mean() for x in (sw, sb, rw, rb)],
        positive=(sb > 0).sum(), weaker=(sb < sw).sum(), later=(rb > rw).sum(),
        joint=((sb > 0) & (sb < sw) & (rb > rw)).sum(),
    )
    late = (col("W_late") == 1) & (col("B_late") == 1)
    for side in ("W", "B"):
        prefix = "fixed_" + side + "_"
        late &= (col(prefix + "candidate") == 1) & (col(prefix + "x") < 0) & (col(prefix + "y") > 0)
    out["late_subset"] = int(late.sum())
    out["fixed_top_coverage_late_hits_families"] = {}
    for arm in ("base", "write3", "nullwrite3", "read3", "upto3", "nullupto3", "upto4"):
        # F_*_into_B is a change from Back, including for the coverage flag.
        def endpoint(key):
            base = col("fixed_B_" + key)
            z = base if arm == "base" else base + col(f"F_{arm}_{key}_into_B")
            check(np.isin(z, [0, 1]).all(), arm)
            return z == 1

        top, valid = endpoint("top"), endpoint("candidate")
        check((~top | valid).all(), "top without candidate")
        out["fixed_top_coverage_late_hits_families"][arm] = [
            top.sum(), valid.sum(), (top & late).sum(), len(set(col("family")[top & late]))]
    return out


def action(model):
    folder = ROOT / "action_control" / model / "pilot-345"
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    check(meta["schedule"] == [96, 2578103, 64, 2578104], "pilot seed")
    mismatches = []
    for name, expected in meta["hashes"].items():
        path = (ROOT.parent / name).resolve()
        check(ROOT.parent in path.parents, "source path outside repository")
        if name.endswith(".py") and (not path.exists() or
                hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected):
            mismatches.append(name)
    data = {}
    for r in rows(folder / "pairs.csv"):
        key = int(r["family"]), int(r["v"]), int(r["o"]), r["view"], r["arm"]
        check(key not in data, "duplicate pilot row")
        data[key] = r
    keys = [(i, v, o) for i in range(64) for v in (-1, 1) for o in (-1, 1)]

    def column(field, arm="base", view="back"):
        return np.array([data[k + (view, arm)][field] for k in keys])

    def choices(arm, view="back"):
        return np.stack([column(side, arm, view) for side in ("early", "late")], axis=1)

    first = column("source_early")
    check(all(set(a) == {"A", "B"} for a in first.reshape(-1, 2)), "order balance")
    check(all(len(set(a)) == 1 for a in column("schema").reshape(-1, 2)), "schema")
    base = choices("base")
    good = (base == "correct").all(1)
    arms = {}
    for arm in ("base", "direct", "full", "private", "flow", "adaptive"):
        c = choices(arm)
        ok = (c == "correct").all(1)
        late = (c[:, 0] == "rival") & (c[:, 1] == "correct")
        arms[arm] = dict(success=ok.sum(), gain=(ok & ~good).sum(), loss=(good & ~ok).sum(),
                         A_first=ok[first == "A"].sum(), B_first=ok[first == "B"].sum(),
                         both_orders=ok.reshape(-1, 2).all(1).sum(),
                         late_both_orders=late.reshape(-1, 2).all(1).sum())
    tied = np.isin(base, ["correct", "rival"]).all(1) & (base[:, 0] != base[:, 1])
    tied &= column("eligible") == "1"
    rescue = tied & (choices("direct") == "correct").all(1)
    family = np.array([k[0] for k in keys])
    scores = {}
    for field in ("request", "position"):
        x = column(field).astype(float)
        check(np.isfinite(x).all(), field)
        # Only compare a rescue with a non-rescue from the same stratum.
        schema = column("schema")
        wins, comparisons = 0.0, 0
        for source, name in sorted(set(zip(first, schema))):
            group = tied & (first == source) & (schema == name)
            gap = x[group & rescue][:, None] - x[group & ~rescue][None, :]
            wins += (gap > 0).sum() + 0.5 * (gap == 0).sum()
            comparisons += gap.size
        chosen = np.zeros(len(keys), dtype=bool)
        for test in (family < 32, family >= 32):
            cutoff = np.quantile(x[tied & ~test], .75)
            chosen |= tied & test & (x >= cutoff)
        scores[field] = dict(selected=chosen.sum(), hits=(chosen & rescue).sum(),
                             concordance=wins / comparisons if comparisons else None)
    # Clean0 contains two early values, clean1 two late values. Only infer code
    # changes when both controls passed and all conflict calls used a candidate.
    clean = [(choices("base", view) == "correct").sum() for view in ("clean0", "clean1")]
    changes = None
    if clean == [base.size, base.size] and np.isin(base, ["correct", "rival"]).all():
        early = np.array([(base[:, 0] == "correct").sum(), (base[:, 1] == "rival").sum()])
        changes = np.column_stack((early, len(keys) - early)).tolist()
    return dict(test_tasks=summary["test_tasks"], hash_mismatches=mismatches,
                arms=arms, retry_pool=tied.sum(), rescued=rescue.sum(), scores=scores,
                clean_correct=clean, changed_by_early_late=changes)


if __name__ == "__main__":
    report = {model: dict(layout=layout(model), action=action(model)) for model in MODELS}
    check(len({v["action"]["test_tasks"] for v in report.values()}) == 1, "test task digest")
    print(json.dumps(report, indent=2, default=lambda x: x.item()))
