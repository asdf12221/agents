"""Train each arm on clean histories and publish row-level held-out results."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from .arms import controls, fit_score
from .cache import checksums, dump, read_cache, version
from .data import canonical, digest
from .metrics import compare, evaluate, summarize

COMPARATORS = {"peer": "peer_distance", "transition": "no_previous",
               "binding": "change_size", "response": "response_size"}


def features(row, view):
    # Whitelist prevents access to mask oracle, clean counterpart and labels.
    return {k: row[view][k] for k in ("context", "peers", "state", "change", "response")
            if k in row[view]}


def compatible(train_info, test_info, arms):
    for k in ("model", "model_revision", "files", "weights", "layers", "dtype", "delta",
              "source", "controlled", "strip_templates", "transformers"):
        if train_info[k] != test_info[k]:
            raise ValueError(f"Source and target caches differ on {k}")
    if not set(arms) <= set(train_info["arms"]) & set(test_info["arms"]):
        raise ValueError("Missing measurement. Re-extract the requested arms")


def reports(rows):
    return dict(overall=summarize(rows), by_type={
        kind: summarize([r for r in rows if r["kind"] == kind])
        for kind in sorted({r["kind"] for r in rows})})


def collapse(reports_by_seed):
    out = {}
    for name, runs in reports_by_seed.items():
        main = [r["overall"] for r in runs]
        stats = dict(n=main[0]["n"], families=main[0]["families"],
                     n_localizable=main[0]["n_localizable"])
        for k in ("event_auc", "traj_auc", "hit1", "hit3", "random_hit1", "alarm_recall",
                  "clean_fpr", "tpr_at_10fpr", "caught_and_located"):
            values = [r[k] for r in main]
            if all(x is not None for x in values):
                stats[k] = dict(mean=float(np.mean(values)), std=float(np.std(values)))
        if "digit_audit" in main[0]:
            stats["digit_audit"] = {}
            for k in main[0]["digit_audit"]:
                values = [r["digit_audit"][k] for r in main]
                stats["digit_audit"][k] = None if None in values else float(np.mean(values))
        out[name] = stats
    return out


def score(args):
    if len(set(args.seeds)) != len(args.seeds) or args.epochs < 1 or args.k_z < 2 or args.k_z % 2:
        raise ValueError("Need distinct seeds, positive epochs and an even k_z >= 2")
    if not 0 < args.alpha < 1 or args.k_t < 1 or args.bootstrap < 0:
        raise ValueError("Bad alpha, time grid or bootstrap count")
    target, ti, tc = read_cache(args.cache)
    source, si, sc = read_cache(args.source) if args.source else (target, ti, tc)
    arms = args.arms or ti["signature"]["arms"]
    compatible(si["signature"], ti["signature"], arms)
    test = [r for r in target if r["split"] == "test"]
    fit = [r for r in source if r["split"] == "fit"]
    cal = [r for r in (target if args.target_cal else source) if r["split"] == "cal"]
    for a, b in ((fit, cal), (fit, test), (cal, test)):
        if {r["sid"] for r in a} & {r["sid"] for r in b}:
            raise ValueError("Overlap in source/target task families")
        if {r["clean_hash"] for r in a} & {r["clean_hash"] for r in b}:
            raise ValueError("Duplicate clean history across source/target splits")

    fit_views = [features(r, "clean") for r in fit]
    views = [features(r, "clean") for r in cal]
    views += [features(r, view) for r in test for view in ("clean", "polluted")]
    # Repeated clean contexts in test belong to the same pair denominator.
    names = ["static", *arms]
    if "transition" in arms:
        names.append("no_previous")
    diagnostics = [controls(view, arms) for view in views]
    m = len(cal)
    dest = args.out
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("Use a fresh score output directory")
    manifest = dict(git=version(), command=sys.argv,
                    source_cache=digest(si), target_cache=digest(ti), seeds=args.seeds,
                    source_coverage=sc, target_coverage=tc, arms=names, aggregation=args.aggregation,
                    checksum=checksums([*Path(__file__).parent.glob("*.py"),
                                        Path(__file__).parents[1] / "histoflow_v4_slim_v4/flow_v4_slim.py"]),
                    fit_rows=len(fit), fit_groups=len({r["sid"] for r in fit}),
                    cal_rows=m, cal_groups=len({r["sid"] for r in cal}), alpha=args.alpha,
                    min_p=1 / (m + 1), target_cal=args.target_cal,
                    transfer=args.source is not None, no_peer_test_fraction=float(np.mean(
                        [not g for v in views[m:] for g in v["peers"]])))
    if manifest["min_p"] > args.alpha:
        print("WARNING: calibration too small to trigger the chosen alpha, rankings remain available.")
    dump(dest / "manifest.json", manifest)
    records, summaries = defaultdict(list), defaultdict(list)
    for seed in args.seeds:
        out = dest / str(seed)
        report = {}
        for arm in [*diagnostics[0], *names]:
            if arm in names:
                scores, model_info = fit_score(fit_views, views, arm, seed, args)
            else:
                scores = [d[arm][:, None] for d in diagnostics]
                model_info = None
            result = evaluate(scores[:m], test, zip(scores[m::2], scores[m+1::2]), args)
            z = reports(result)
            z["training"] = model_info
            report[arm] = z
            summaries[arm].append(z)
            out.mkdir(parents=True, exist_ok=True)
            with (out / (arm + ".jsonl")).open("w", encoding="utf-8") as stream:
                for row in result:
                    stream.write(canonical(row) + "\n")
            # Keep only compact paired outcomes for clustered resampling.
            records[arm].append([{k: v for k, v in row.items() if k in
                                  ("uid", "sid", "hit1", "caught", "false_alarm", "net", "clean_harm")}
                                 for row in result])
            overall = z["overall"]
            print(f"seed={seed} {arm:16s} n={len(test)} hit1={overall['hit1']} "
                  f"caught={overall['caught_and_located']:.4f} clean_fpr={overall['clean_fpr']:.4f}",
                  flush=True)
        dump(out / "metrics.json", report)
    contrasts = {}
    for arm in arms:
        for ref in ("static", COMPARATORS[arm], "recent"):
            contrasts[f"{arm}_minus_{ref}"] = compare(records[arm], records[ref], args.bootstrap, 241)
    dump(dest / "summary.json", dict(metrics=collapse(summaries), paired=contrasts))
