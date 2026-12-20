"""Reconstruction of task-level diagnostics. No model needed."""

from collections import defaultdict
import csv
import itertools
import json
from pathlib import Path
import zipfile

import numpy as np
from dynamics.probes import evaluate

PRIMARY = ("H1/control_change", "H2/divergence", "H3/sensitivity_drop", "H4/gain")


def check(rows, i, part):
    actual = {(r["d"], r["slot"], r["alt"], r["o"], r["v"], r["q"], r["cue"]) for r in rows}
    items, values = (0, 1), (1, -1)
    if part == "edit":
        items, values = (i // 2 % 2,), ((1, -1)[i // 4 % 2],)
    expected = {
        (d, s, a, o, v, q, c)
        for d, s, a, o, v, q in itertools.product((0, 3), (1, 2), items, (1, -1), values, (1, -1))
        for c in (("none", "rewire") if d == 3 and part == "trace" else ("none",))
    }
    if (
        actual != expected
        or len(rows) != len(expected)
        or any(r["family"] != i for r in rows)
        or len({r["prompt_sha"] for r in rows}) != len(rows)
    ):
        raise ValueError(f"Bad grid in task {i}")
    for a, b in pairs(rows):
        if (a["gold"], a["foil"], a["history"]) != (b["foil"], b["gold"], b["history"]):
            raise ValueError("Mismatched requests")


def pairs(rows):
    by = defaultdict(list)
    for r in rows:
        by[tuple(r[k] for k in ("family", "d", "slot", "v", "o", "alt", "cue"))].append(r)
    for group in by.values():
        a, b = sorted(group, key=lambda r: -r["q"] * r["o"])
        if a["q"] != -b["q"]:
            raise ValueError("Missing opposite request")
        yield a, b


def coordinates(early, late):
    # Both input margins already point towards their respective gold digits.
    b, r = (early + late) / 2, (late - early) / 2
    return b, r, b - np.abs(r)


def trace_stats(rows, meta):
    out = {}
    p = meta["pivot"]
    for d, s in itertools.product((0, 3), (1, 2)):
        sub = [r for r in rows if r["cue"] == "none" and r["d"] == d and r["slot"] == s]
        pre = f"H1/d{d}/s{s}/"
        ab = list(pairs(sub))
        x, y = np.array([[a["margin"], b["margin"]] for a, b in ab]).transpose(1, 0, 2)
        if x.shape != (8, meta["layers"]):
            raise ValueError("Invalid layer grid")
        b, r, c = coordinates(x, y)
        both = np.array([a["choice"] == z["choice"] == "correct" for a, z in ab])
        for k, z in dict(
            B=b,
            R=r,
            C=c,
            control=c > 0,
            fixed_late=(x < 0) & (y > 0),
            fixed_early=(x > 0) & (y < 0),
            ties=(x == 0) | (y == 0),
            reverse=(x < 0) & (y < 0),
            relative_C=c / (np.abs(b) + np.abs(r) + 1e-10),
            disagreement=(c > 0) != both[:, None],
        ).items():
            for j, val in enumerate(z.mean(0)):
                out[pre + f"L{j}/" + k] = float(val)
        out[pre + "change"] = float((c[:, p] > 0).mean() - (c[:, p - 2] > 0).mean())
        out[pre + "both"] = float(both.mean())
        out[pre + "prefix_match"] = float(np.mean([z["prefix_match"] for z in sub]))
        out[pre + "gain"] = float(((c[:, p] > 0) & (c[:, p - 2] <= 0)).mean())
        out[pre + "loss"] = float(((c[:, p] <= 0) & (c[:, p - 2] > 0)).mean())
        for key in ("correct", "foil", "other", "invalid"):
            out[pre + key] = float(np.mean([z["choice"] == key for z in sub]))
    for d in (0, 3):
        out[f"H1/d{d}/layout"] = out[f"H1/d{d}/s1/change"] - out[f"H1/d{d}/s2/change"]
    out["H1/control_change"] = out["H1/d0/layout"] - out["H1/d3/layout"]
    return out


def edit_stats(rows, meta):
    out = {}
    arms = ("target", "other", "random")
    keys = {f"{j}/{k}/{sgn}" for j in meta["edits"] for k in arms for sgn in (1, -1)}
    if any(set(r["edits"]) != keys for r in rows):
        raise ValueError("Incomplete interventions")
    for d, s in itertools.product((0, 3), (1, 2)):
        sub = [r for r in rows if r["d"] == d and r["slot"] == s]
        pre = f"H3/d{d}/s{s}/"
        out[pre + "coverage"] = sum(r["eligible"] for r in sub) / len(sub)
        out[pre + "drift"] = sum(r["replay_mismatch"] for r in sub) / len(sub)
        for label in ("correct", "foil", "other", "invalid"):
            out[pre + "base/" + label] = sum(r["choice"] == label for r in sub) / len(sub)
        for j, name in itertools.product(meta["edits"], arms):
            arm = pre + f"L{j}/{name}/"
            for sign in (1, -1):
                edits = [r["edits"][f"{j}/{name}/{sign}"] for r in sub]
                # Policy estimand: abstain on ineligible outputs, retain in denominator.
                base = np.array([r["choice"] for r in sub])
                after = np.array(
                    [e["choice"] if r["eligible"] else r["choice"] for r, e in zip(sub, edits)]
                )
                paired = list(pairs([dict(r, choice=choice) for r, choice in zip(sub, after)]))
                delta = np.array([e["margin"] - r["base"] for r, e in zip(sub, edits)])
                metrics = dict(
                    both=[a["choice"] == b["choice"] == "correct" for a, b in paired],
                    rescue=(base != "correct") & (after == "correct"),
                    damage=(base == "correct") & (after != "correct"),
                    correct=after == "correct",
                    invalid=after == "invalid",
                    foil=after == "foil",
                    other=after == "other",
                    active=[e["active"] for e in edits],
                    kl=[e["kl"] for e in edits],
                    displacement=delta,
                    abs_shift=abs(delta),
                    preference_flip=[(e["margin"] * r["base"]) < 0 for r, e in zip(sub, edits)],
                )
                for k, v in metrics.items():
                    out[arm + str(sign) + "/" + k] = float(np.mean(v))
            for k in ("rescue", "damage", "correct", "preference_flip", "abs_shift"):
                out[arm + k] = (out[arm + "1/" + k] + out[arm + "-1/" + k]) / 2
            out[arm + "odd"] = (out[arm + "1/displacement"] - out[arm + "-1/displacement"]) / 2
            out[arm + "changed"] = out[arm + "damage"] + out[arm + "rescue"]
    for metric in ("changed", "abs_shift", "preference_flip", "rescue", "damage", "odd"):
        for ctrl in ("random", "other"):

            def net(j):
                return np.mean(
                    [
                        out[f"H3/d{d}/s{s}/L{j}/target/{metric}"]
                        - out[f"H3/d{d}/s{s}/L{j}/{ctrl}/{metric}"]
                        for d, s in itertools.product((0, 3), (1, 2))
                    ]
                )

            out[f"H3/{ctrl}/{metric}_drop"] = float(net(meta["pivot"]) - net(meta["edits"][-1]))
    out["H3/sensitivity_drop"] = out["H3/random/changed_drop"]
    return out


def summarize(items):
    groups = defaultdict(list)
    for k in sorted(set().union(*(r.keys() for r in items))):
        groups[tuple(i for i, r in enumerate(items) if k in r)].append(k)
    stats = {}
    for indices, keys in groups.items():
        n = len(indices)
        weights = np.random.default_rng(49031).multinomial(n, np.full(n, 1 / n), size=5000) / n
        for start in range(0, len(keys), 128):
            cols = keys[start : start + 128]
            x = np.array([[items[i][k] for k in cols] for i in indices])
            if not np.isfinite(x).all():
                raise ValueError("Non-finite result")
            z = weights @ x
            ci = np.quantile(z, [0.025, 0.975], axis=0)
            for j, key in enumerate(cols):
                result = dict(families=n, mean=float(x[:, j].mean()))
                if n > 1:
                    result["ci95"] = ci[:, j].tolist()
                    if key in PRIMARY:
                        result["ci98_75"] = np.quantile(z[:, j], [0.00625, 0.99375]).tolist()
                stats[key] = result
    return stats


def report(folder, hashes):
    folder = Path(folder)
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    if meta["hashes"] != hashes:
        raise ValueError("Use the producing code version")
    cfg = meta["settings"]
    part = cfg["part"]
    files, rows, arrays, items = ["manifest.json"], [], [], []
    for i in range(cfg["n"]):
        path = folder / f"{i:05d}.json"
        group = json.loads(path.read_text(encoding="utf8"))
        check(group, i, part)
        files.append(path.name)
        rows.extend(group)
        if cfg["audit"]:
            continue
        if part == "trace":
            with np.load(path.with_suffix(".npz"), allow_pickle=False) as r:
                if (
                    r["ids"].tolist() != [z["prompt_sha"] for z in group]
                    or r["x"].shape[:2] != (len(group), meta["layers"])
                    or not np.isfinite(r["x"]).all()
                ):
                    raise ValueError("Mismatched projections")
                arrays.append(r["x"])
            items.append(trace_stats(group, meta))
        else:
            items.append(edit_stats(group, meta))
    if arrays:
        pred = evaluate(rows, np.concatenate(arrays), meta["pivot"], items)
        if pred:
            files.append("heldout.jsonl")
            with (folder / files[-1]).open("w", encoding="utf8") as f:
                for rec in pred:
                    f.write(json.dumps(rec, allow_nan=False) + "\n")
    if items:
        stats = summarize(items)
        primary = {k: stats.get(k) for k in PRIMARY if (k.startswith("H3") == (part == "edit"))}
        summary = dict(settings=cfg, rows=len(rows), primary=primary, estimates=stats)
        warnings = []
        if cfg["stage"] == "smoke":
            warnings.append("Engineering check only. Do not interpret effect estimates.")
        if part == "edit":
            coverage = sum(r["eligible"] for r in rows) / len(rows)
            if coverage < 0.95 or any(not e["active"] for r in rows for e in r["edits"].values()):
                warnings.append(
                    "H3 insufficient replay coverage or degenerate direction. Diagnostics only."
                )
                primary["H3/sensitivity_drop"] = None
        if arrays:
            summary["train_families"] = list(range(cfg["n"] // 2)) if pred else []
            if not pred:
                warnings.append("H2/H4 require at least eight families.")
            else:
                for d in (0, 3):
                    if stats[f"H2/d{d}/coverage"]["mean"] < 0.95:
                        primary["H2/divergence"] = None
                        warnings.append(f"H2 low digit coverage d{d}.")
                    for fit in (True, False):
                        labels = {
                            r["choice"] == "correct"
                            for r in rows
                            if r["d"] == d
                            and r["cue"] == "none"
                            and (r["family"] < cfg["n"] // 2) == fit
                        }
                        if len(labels) != 2:
                            primary["H4/gain"] = None
                            warnings.append(f"H4 single class d{d}, fit={fit}.")
        summary["warnings"] = warnings
        for warning in warnings:
            print(warning)
        (folder / "summary.json").write_text(
            json.dumps(summary, allow_nan=False, indent=2), encoding="utf8"
        )
        with (folder / "family_stats.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["family"] + sorted(stats))
            writer.writeheader()
            writer.writerows(dict(family=i, **r) for i, r in enumerate(items))
        files += ["summary.json", "family_stats.csv"]
        print(part, primary)
    dest = folder.with_suffix(".zip")
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for file in files:
            z.write(folder / file, arcname=part + "/" + file)
    print(len(rows), "rows", dest, flush=True)
