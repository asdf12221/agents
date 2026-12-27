"""One independent observation per CP family. All gains are paired."""

import argparse
import csv
from pathlib import Path

import numpy as np
from .echo import echo_report

P, C = "polluted", "clean"


def arm(r, name, side=P):
    return r["views"][side]["arms"][name]


def ok(r, name="vanilla", side=P):
    return int(arm(r, name, side)["ok"])


def induced(r):
    return bool(ok(r, "vanilla", C) and not ok(r))


def positive(r):
    return {
        i for i, u in enumerate(r["views"][P]["turns"]) if set(u) & set(r["positive"])
    }


def write(out, key, records):
    if not records:
        return
    with (out / (key + ".csv")).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


def interval(values, scale=1.0):
    if not values:
        return dict(n=0, mean=None, lo=None, hi=None)
    vals = np.array(values, dtype=float) * scale
    group = np.random.default_rng(17043).choice(vals, (4000, len(vals))).mean(1)
    lo, hi = np.quantile(group, [0.025, 0.975])
    return dict(n=len(vals), mean=float(vals.mean()), lo=float(lo), hi=float(hi))


def behavior(rows, method):
    d = dict(method=method, n=len(rows), induced_n=sum(map(induced, rows)))
    for s in [P, C]:
        diff = [ok(r, method, s) - ok(r, "vanilla", s) for r in rows]
        d.update(
            {
                s + "_ok": sum(ok(r, method, s) for r in rows),
                s + "_fix": diff.count(1),
                s + "_harm": diff.count(-1),
                s + "_fire": sum(arm(r, method, s)["triggered"] for r in rows),
                s + "_not_call": sum(arm(r, method, s)["invalid"] for r in rows),
                s + "_fallback": sum(method not in r["views"][s]["ranks"] for r in rows)
                if method not in ("vanilla", "strict")
                else 0,
            }
        )
    d.update(
        rescued=sum(induced(r) * ok(r, method) for r in rows),
        preserved_rescue=sum(
            induced(r) * ok(r, method) * ok(r, method, C) for r in rows
        ),
        both_ok=sum(ok(r, method) * ok(r, method, C) for r in rows),
    )
    return d


def ranked(r, key):
    return r["views"][P]["ranks"][key]


def hit(r, key):
    return int(ranked(r, key)[0] in positive(r))


def risk(r, key):
    view = r["views"][P]
    values = view["c8"] if key == "c8" else view["signals"][key]["score"]
    return max(values)


def diagnostics(rows, method):
    # Fallback is never counted as coverage by the new locator.
    subset = [r for r in rows if method in r["views"][P]["ranks"] and positive(r)]
    fail = [r for r in subset if induced(r)]
    safe = [r for r in subset if ok(r, "vanilla", C) and ok(r)]
    a = np.array([risk(r, method) for r in fail])
    b = np.array([risk(r, method) for r in safe])
    auc = None
    if len(a) and len(b):
        auc = float(np.mean((a[:, None] > b) + 0.5 * (a[:, None] == b)))
    return dict(
        method=method,
        total=len(rows),
        covered=len(subset),
        hits=sum(hit(r, method) for r in subset),
        c8_same_rows=sum(hit(r, "c8") for r in subset),
        reranked_hits=sum(arm(r, method)["unit"] in positive(r) for r in subset),
        c8_at2=sum(bool(set(ranked(r, "c8")[:2]) & positive(r)) for r in subset),
        induced_n=len(fail),
        induced_hits=sum(hit(r, method) for r in fail),
        safe_n=len(safe),
        safe_hits=sum(hit(r, method) for r in safe),
        risk_auc=auc,
    )


def comparisons(rows, methods):
    for name in methods:
        baselines = ["vanilla", "c8"]
        if name == "inherit":
            baselines += ["static", "shift"]
        if name == "amplify":
            baselines += ["random", "raw_gain"]
        for ref in baselines:
            if name == ref or name == "vanilla":
                continue
            for label, fn in [
                (P, lambda r, k: ok(r, k)),
                (C, lambda r, k: ok(r, k, C)),
                ("both", lambda r, k: ok(r, k) * ok(r, k, C)),
            ]:
                diff = [fn(r, name) - fn(r, ref) for r in rows]
                yield dict(
                    method=name,
                    reference=ref,
                    metric=label,
                    gained=diff.count(1),
                    lost=diff.count(-1),
                    **interval(diff, 100),
                )
            if "vanilla" not in (ref, name) and "strict" not in (ref, name):
                paired = [
                    r
                    for r in rows
                    if positive(r)
                    and all(k in r["views"][P]["ranks"] for k in (ref, name))
                ]
                diff = [hit(r, name) - hit(r, ref) for r in paired]
                yield dict(
                    method=name,
                    reference=ref,
                    metric="hit1",
                    gained=diff.count(1),
                    lost=diff.count(-1),
                    **interval(diff, 100),
                )


def contrasts(row):
    """One number per family, stage and contrast. Never pool layers as cases."""
    view = row["views"][P]
    yes = sorted(positive(row))
    no = sorted(set(range(len(view["turns"]))) - set(yes))
    if not yes or not no:
        return {}
    tr = view["trace"]

    def gap(vals):
        return float(np.mean(np.asarray(vals)[yes]) - np.mean(np.asarray(vals)[no]))

    data = {}

    def add(label, kind, value):
        data.setdefault((label, kind), []).append(value)

    for method, details in view["signals"].items():
        for unit in details["steps"]:
            add(method + "_z_gap", unit["kind"], gap(unit["z"]))
    for s in tr["stages"]:
        x = np.asarray(s["x"])
        if x.shape[-1] < 15:
            continue
        kind = s["kind"]
        # Same h, direction matched in norm. Direction uses native top vs runner up.
        for label, i in [("gain", 6), ("alignment", 7), ("signed", 8)]:
            real = x[:, :, i] if i != 6 else np.expm1(x[:, :, i])
            rand = x[:, :, i + 6] if i != 6 else np.expm1(x[:, :, i + 6])
            half = x[:, :, i + 3] if i != 6 else np.expm1(x[:, :, i + 3])
            adjusted = real - rand
            mid = len(tr["layers"]) // 2
            add(label + "_gap", kind, gap(real))
            add(label + "_over_random_injected", kind, float(adjusted[yes].mean()))
            add(label + "_over_random_gap", kind, gap(adjusted))
            add(
                label + "_late_minus_mid_gap",
                kind,
                gap(adjusted[:, mid:]) - gap(adjusted[:, :mid]),
            )
            add(label + "_dose_disagreement", kind, float(np.abs(real - half).mean()))
        add("direct_axis_gap", kind, gap(x[:, :, 5]))
    return {key: float(np.mean(v)) for key, v in data.items()}


def mechanism(rows):
    records = [(r, contrasts(r)) for r in rows]
    for key in sorted(set().union(*(set(v) for _, v in records))):
        fail = [v[key] for r, v in records if key in v and induced(r)]
        safe = [
            v[key] for r, v in records if key in v and ok(r, "vanilla", C) and ok(r)
        ]
        for group, a in [("induced", fail), ("stable_correct", safe)]:
            yield dict(metric=key[0], stage=key[1], group=group, **interval(a))
        if fail and safe:
            rng = np.random.default_rng(17043)
            draws = rng.choice(fail, (4000, len(fail))).mean(1) - rng.choice(
                safe, (4000, len(safe))
            ).mean(1)
            lo, hi = np.quantile(draws, [0.025, 0.975])
            yield dict(
                metric=key[0],
                stage=key[1],
                group="induced_minus_stable",
                n=len(fail) + len(safe),
                mean=float(np.mean(fail) - np.mean(safe)),
                lo=float(lo),
                hi=float(hi),
            )


def report(rows, out):
    if not rows or len({r["family"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate families")
    names = list(rows[0]["views"][P]["arms"])
    if any(set(r["views"][s]["arms"]) != set(names) for r in rows for s in (P, C)):
        raise ValueError("mixed arms")
    write(out, "behavior", [behavior(rows, k) for k in names])
    write(out, "paired_pp", list(comparisons(rows, names)))
    write(
        out,
        "localization",
        [diagnostics(rows, k) for k in names if k not in ("vanilla", "strict")],
    )
    write(out, "mechanism", list(mechanism(rows)))
    coverage = []
    for s in (P, C):
        for k in ("prompt", "tool", "key", "value"):
            subset = [
                r
                for r in rows
                if any(j["kind"] == k for j in r["views"][s]["trace"]["stages"])
            ]
            coverage.append(
                dict(
                    side=s,
                    stage=k,
                    n=len(rows),
                    available=len(subset),
                    aligned_available=sum(r["views"][s]["aligned"] for r in subset),
                    induced_n=sum(map(induced, rows)),
                    induced_available=sum(map(induced, subset)),
                    numerical_mismatch=sum(
                        r["views"][s]["trace"].get("mismatch") is not None for r in rows
                    ),
                )
            )
    write(out, "coverage", coverage)
    write(
        out,
        "echo",
        list(echo_report(rows, [k for k in names if k not in ("vanilla", "strict")])),
    )


def pool(paths, out):
    from .run import read
    from ..d5_replay.protocol import save

    rows = []
    seen = None
    for path in paths:
        meta = read(path / "manifest.json")
        done = read(path / "complete.json")
        sig = meta["signature"]
        run = meta["run"]
        spec = {k: v for k, v in run["options"].items() if k != "batch"}
        key = (
            spec,
            run["code_hash"],
            run["probe_files"],
            run["files"],
            run["versions"],
            run["shards"],
            read(path / "detector.json"),
        )
        if seen is not None and key != seen:
            raise ValueError("incompatible detector, model or protocol")
        seen = key
        block = [read(p) for p in sorted((path / "rows").glob("*.json"))]
        if (
            done != {"signature": sig, "n": len(block)}
            or len(block) != len(run["ids"])
            or {r["id"] for r in block} != set(run["ids"])
            or any(r["signature"] != sig for r in block)
        ):
            raise ValueError("incomplete or stale run")
        rows.extend(block)
    out.mkdir(exist_ok=False, parents=True)
    report(rows, out)
    save(
        out / "inputs.json", dict(paths=[str(p.resolve()) for p in paths], n=len(rows))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    pool(args.inputs, args.out)
