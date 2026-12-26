"""Compare H1-Link to the original H1 and locked controls on frozen probe caches."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import platform
import sys

import numpy as np
import torch

from .arms import fit_score
from .cache import checksums, dump, read_cache, version
from .data import canonical, digest
from .h1 import FACTORS, Histories, ROLES, VARIANTS
from .metrics import compare, evaluate
from .score import collapse, compatible, features, reports

ERROR_KINDS = ("_neg_extra_param_error", "_neg_missing_required_error", "_neg_wrong_param_name_error")


def development(sid):
    return int(digest(["h1v2", sid]), 16) % 3 == 0


def split_inputs(args):
    target, ti, tc = read_cache(args.cache)
    source, si, sc = read_cache(args.source) if args.source else (target, ti, tc)
    compatible(si["signature"], ti["signature"], [])
    for info in (ti, si):
        sig = info["signature"]
        if sig["controlled"] and sig.get("readout") != "code_all":
            raise ValueError("Incompatible controlled prefix. Re-extract fit/cal/test with Code= in a new cache.")
    fit = [r for r in source if r["split"] == "fit"]
    cal = [r for r in (target if args.target_cal else source) if r["split"] == "cal"]
    test = [r for r in target if r["split"] == "test"]
    if args.partition != "all":
        test = [r for r in test if development(r["sid"]) == (args.partition == "dev")]
    if not fit or not cal or not test:
        raise ValueError("Missing clean fit, calibration, or test rows")
    for a, b in ((fit, cal), (fit, test), (cal, test)):
        for key in ("sid", "clean_hash"):
            if {r[key] for r in a} & {r[key] for r in b}:
                raise ValueError(f"Overlapping {key} between splits")
    if len({r["uid"] for r in test}) != len(test):
        raise ValueError("Repeated evaluation id")
    return fit, cal, test, dict(source_cache=digest(si), target_cache=digest(ti),
                                source_coverage=sc, target_coverage=tc,
                                model=Path(ti["signature"]["model"]).name,
                                layers=ti["signature"]["layers"], plan_sha=ti["signature"]["plan_sha"])


def groups(test, cp):
    all_rows = np.arange(len(test))
    out = {"all": all_rows}
    if cp:
        out.update(dev=[i for i, r in enumerate(test) if development(r["sid"])],
                   holdout=[i for i, r in enumerate(test) if not development(r["sid"])])
        for name in ("all", "holdout"):
            subset = out[name]
            out[name + "_no_error"] = [i for i in subset if not test[i]["uid"].endswith(ERROR_KINDS)]
            mixed = []
            for i in subset:
                z = test[i]
                c = z["polluted"]["context"]
                calls = {j for j in range(len(c)-1) if c[j][1] and c[j+1][2]}
                positive = set(z["positive"])
                if calls & positive and calls - positive:
                    mixed.append(i)
            out[name + "_mixed_calls"] = mixed
    return {k: list(map(int, v)) for k, v in out.items() if len(v)}


def compact_entry(row):
    keys = ("uid", "sid", "hit1", "caught", "false_alarm", "net", "clean_harm")
    return dict({k: row[k] for k in keys if k in row}, a=row["clean"]["score"],
                b=row["polluted"]["score"], detected=row["detected"])


def diagnostics(trials):
    # This diagnostic uses the test clean distribution. Never changes the stored flags.
    values = defaultdict(list)
    for rows in trials:
        q = np.quantile([r["a"] for r in rows], .9)
        values["retrospective_fpr"].append(np.mean([r["a"] > q for r in rows]))
        values["retrospective_joint"].append(np.mean([bool(r["hit1"]) and r["b"] > q for r in rows]))
        for key in ("caught", "hit1", "detected", "false_alarm", "net", "clean_harm"):
            raw = [r[key] for r in rows if r.get(key) is not None]
            if raw:
                values[key].append(np.mean(raw))
    return {k: float(np.mean(z)) for k, z in values.items()}


def subset_summary(records, indices, draws):
    if not indices:
        return None
    data = {k: [[seed[i] for i in indices] for seed in runs] for k, runs in records.items()}
    rows = data["link"][0]
    paired = {key: compare(data["link"], z, draws, 241) for key, z in data.items() if key != "link"}
    return dict(n=len(indices), families=len({r["sid"] for r in rows}),
                n_localizable=sum(r["hit1"] is not None for r in rows),
                rates={k: diagnostics(z) for k, z in data.items()}, link_minus=paired)


def run(args):
    if (not 0 < args.alpha < 1 or args.epochs < 1 or args.k_z < 2 or args.k_z % 2 or args.k_t < 1
            or args.bootstrap < 0 or len(args.seeds) != len(set(args.seeds))):
        raise ValueError("Invalid alpha, epochs, quadrature, bootstrap or seeds")
    if args.target_cal and not args.source:
        raise ValueError("--target-cal is for cross-domain evaluation")
    fit, cal, test, meta = split_inputs(args)
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Use a fresh --out directory")
    train = [features(r, "clean") for r in fit]
    views = [features(r, "clean") for r in cal]
    views += [features(r, k) for r in test for k in ("clean", "polluted")]
    histories = Histories(train, views)
    m = len(cal)
    arms = FACTORS if args.factors else VARIANTS if args.controls else ("link",)
    ctrl = histories.controls()
    modules = Path(__file__).parent
    meta.update(git=version(), command=sys.argv, numpy=np.__version__, torch=str(torch.__version__),
                python=platform.python_version(), device=args.device, seeds=args.seeds, epochs=args.epochs,
                alpha=args.alpha, aggregation=args.aggregation, bootstrap=args.bootstrap, partition=args.partition,
                source=bool(args.source), target_cal=args.target_cal, variants=arms, min_p=1/(m+1),
                k_z=args.k_z, k_t=args.k_t, metadata_controls=list(ctrl),
                checksum=checksums([*modules.glob("*.py"), modules.parent / "histoflow_v4_slim_v4/flow_v4_slim.py"]))
    for key, rows in (("fit", fit), ("cal", cal), ("test", test)):
        meta[key] = dict(n=len(rows), groups=len({r["sid"] for r in rows}),
                         unique_clean=len({r["clean_hash"] for r in rows}))
    meta["fit_events"] = dict(zip(ROLES, np.bincount(histories.train_role, minlength=len(ROLES)).tolist()))
    calls = [len(e.calls) for e in histories.views[m+1::2]]
    meta["test_pairing"] = dict(calls=sum(calls), no_pair=sum(k == 0 for k in calls),
                                rotation_changes_history=sum(k > 1 for k in calls),
                                rotated_calls=sum(k for k in calls if k > 1))
    dump(args.out / "manifest.json", meta)
    if not sum(calls):
        print("No assistant/tool pairs. The structural reference is absent.", flush=True)
    if meta["min_p"] > args.alpha:
        print("The calibration sample is too small to trigger the requested alpha.", flush=True)
    records, summaries = defaultdict(list), defaultdict(list)
    for seed in args.seeds:
        folder = args.out / str(seed)
        folder.mkdir(exist_ok=False)
        metrics = {}

        def save(name, scores, training=None):
            result = evaluate(scores[:m], test, zip(scores[m::2], scores[m+1::2]), args)
            report = reports(result)
            report["training"] = training
            metrics[name] = report
            summaries[name].append(report)
            records[name].append([compact_entry(r) for r in result])
            with (folder / (name + ".jsonl")).open("w", encoding="utf8") as f:
                for r in result:
                    f.write(canonical(r) + "\n")
            s = report["overall"]
            print(seed, name, "hit1", s["hit1"], "joint", s["caught_and_located"],
                  "fpr", s["clean_fpr"], flush=True)

        for key, values in ctrl.items():
            save(key, values)
        save("peer", *fit_score(train, views, "peer", seed, args))
        for arm in arms:
            scores, info = histories.fit_score(arm, seed, args)
            for name, values in scores.items():
                save(name, values, info)
        dump(folder / "metrics.json", metrics)

    slices = groups(test, args.cp_slices)
    if args.cp_slices:
        for k in ("all", "holdout"):
            slices[k + "_longest_missed"] = [i for i in slices.get(k, [])
                                              if records["longest_call"][0][i]["hit1"] == 0]
    tables = {k: subset_summary(records, v, args.bootstrap) for k, v in slices.items() if v}
    if args.factors:
        for key, table in tables.items():
            def select(name):
                return [[batch[i] for i in slices[key]] for batch in records[name]]
            table["no_length_minus_rotated"] = compare(
                select("no_length"), select("no_length_rotated"), args.bootstrap, 241)
    dump(args.out / "summary.json", dict(metrics=collapse(summaries), slices=tables))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--source", type=Path, help="Source cache for cross-domain training")
    p.add_argument("--target-cal", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=140)
    p.add_argument("--k-t", type=int, default=8)
    p.add_argument("--k-z", type=int, default=16)
    p.add_argument("--aggregation", choices=("soft_margin", "raw_max"), default="soft_margin")
    p.add_argument("--alpha", type=float, default=.10)
    p.add_argument("--bootstrap", type=int, default=4000)
    p.add_argument("--partition", choices=("all", "dev", "holdout"), default="all")
    controls = p.add_mutually_exclusive_group()
    controls.add_argument("--controls", action="store_true", help="Fit all locked ablations as well")
    controls.add_argument("--factors", action="store_true", help="Post-hoc paired state vs text diagnostics")
    p.add_argument("--cp-slices", action="store_true", help="Report ContextPollute subgroups")
    run(p.parse_args())


if __name__ == "__main__":
    main()
