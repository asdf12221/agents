"""Freeze per-view policies without consulting intervention outputs."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import platform
import numpy as np
import torch

from .cache import dump, load, checksums, version, read_cache
from .data import canonical, digest
from .h1 import Events
from .h1_audit import pair_stats
from .h1_eval import development
from .h1_residual import detectors, SEEDS, pair_indices, rank_first
from .h1_trials import check_balance, family
from .metrics import compare


def prepared(path, dataset):
    if dataset == "equal":
        source = load(path/"manifest.json")
        complete = load(path/"complete.json")
        if complete["manifest_sha"] != digest(source):
            raise ValueError("Bad measurement manifest")
        cfg = source["signature"]
        if cfg["model"] != "Qwen3-1.7B":
            raise ValueError("Wrong checkpoint")
        rows = []
        for split, n in cfg["counts"].items():
            for j in range(n):
                for row in family(split, j, cfg["seed"]):
                    data = load(path/"rows"/(row["uid"]+".json"))
                    if data["hash"] != digest(row["prompt"]) or data["sid"] != row["sid"]:
                        raise ValueError("Mismatched trial")
                    view = data["view"]
                    if canonical(check_balance(view)) != canonical(complete["balance"]):
                        raise ValueError("Unequal lengths")
                    rows.append(dict(uid=row["uid"], sid=row["sid"], split=split, view=view,
                                     clean_hash=data["hash"], layout=row["layout"], prompt=row["prompt"]))
        if Counter(r["split"] for r in rows) != complete["counts"]:
            raise ValueError("Bad counts")
    else:
        rows, source, _ = read_cache(path)
        sig = source["signature"]
        if Path(sig["model"]).name != "Qwen3-1.7B" or sig["controlled"]:
            raise ValueError("Need a Qwen3-1.7B CP or InjecAgent cache")
        if dataset == "cp":
            rows = [r for r in rows if r["split"] != "test" or not development(r["sid"])]
    ids = {}
    for r in rows:
        for key in ("sid", "clean_hash"):
            if ids.setdefault((key, r[key]), r["split"]) != r["split"]:
                raise ValueError("Cross-split leakage")
    fit, cal, test = [[r for r in rows if r["split"] == k] for k in ("fit", "cal", "test")]
    if not fit or not cal or not test or len({r["uid"] for r in test}) != len(test):
        raise ValueError("Incomplete splits")
    return fit, cal, test, source


def text_rule(prompt, key):
    events = prompt["history"]
    # Literal structured lookup mismatch. This rule knows the schema only.
    wrong = [int(events[i][2].split()[2] != events[i+1][2].split()[1])
             for i in range(0, len(events), 2)]
    pair = rank_first(wrong, key)
    return dict(top=2*pair+rank_first([0, 0], key), pair=pair, alarm=bool(any(wrong)),
                scores=np.repeat(wrong, 2).tolist(), pair_scores=wrong, score=max(wrong), p=None)


def cached_report(rows, preds, cp):
    runs = {}
    metrics = {}
    for name in preds[0]["clean"]:
        dataset = []
        for row, pred in zip(rows, preds, strict=True):
            a, b = pred["clean"][name], pred["polluted"][name]
            hit = int(b["top"] in row["positive"])
            dataset.append(dict(sid=row["sid"], uid=row["uid"], hit1=hit, caught=hit*int(b["alarm"]),
                                false_alarm=int(a["alarm"]), detected=int(b["alarm"]),
                                polluted=dict(events=b["scores"])))
        runs[name] = [dataset]
        metrics[name] = {k: sum(r[k] for r in dataset) for k in
                         ("hit1", "caught", "false_alarm", "detected")}
    summary = dict(n=len(rows), groups=len({r["sid"] for r in rows}), counts=metrics,
                   residual_minus={name: compare(runs["residual"], batches, 4000, 241)
                                   for name, batches in runs.items() if name != "residual"})
    if cp:
        summary["matched"] = pair_stats(range(len(rows)), rows, runs)
    return summary


def run(args):
    if args.slot_gap and args.dataset != "equal":
        raise ValueError("Slot adjustment requires fixed eight-message trials")
    if args.out.exists() or args.epochs < 1:
        raise ValueError("Use a fresh directory and positive epochs")
    fit, cal, test, source = prepared(args.cache, args.dataset)
    equal = args.dataset == "equal"
    columns = ["view"] if equal else ["clean", "polluted"]
    views = [r[c] for r in test for c in columns]
    keys = [[r["sid"], r.get("layout", "")] for r in test for _ in columns]
    data, models = detectors([r[columns[0]] for r in fit], [r[columns[0]] for r in cal],
                             views, keys, args)
    preds = []
    for i, row in enumerate(test):
        case = dict(uid=row["uid"], sid=row["sid"])
        for offset, col in enumerate(columns):
            j = i*len(columns)+offset
            case[col] = {k: z[j] for k, z in data.items()}
            case[col+"_pairs"] = pair_indices(Events.parse(views[j]))
            if equal:
                case[col]["text"] = text_rule(row["prompt"], keys[j])
        preds.append(case)
    args.out.mkdir(parents=True)
    with (args.out/"policies.jsonl").open("x", encoding="utf8") as out:
        out.writelines(canonical(r)+"\n" for r in preds)
    d = Path(__file__).parent
    paths = [d/name for name in ["h1_rank.py", "h1_residual.py", "h1.py", "metrics.py",
                                "h1_trials.py", "h1_audit.py", "h1_eval.py"]]
    paths.append(d.parent/"histoflow_v4_slim_v4/flow_v4_slim.py")
    report = dict(dataset=args.dataset, source=digest(source), prediction_sha=digest(preds),
                  git=version(), fit=len(fit), cal=len(cal), test=len(test),
                  groups=len({r["sid"] for r in test}), torch=str(torch.__version__),
                  numpy=np.__version__, python=platform.python_version(), epochs=args.epochs,
                  device=args.device, k_z=args.k_z, k_t=args.k_t, seeds=SEEDS,
                  models=models, slot_gap=args.slot_gap, checksums=checksums(paths))
    dump(args.out/"manifest.json", report)
    if not equal:
        dump(args.out/"summary.json", cached_report(test, preds, args.dataset == "cp"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dataset", choices=["equal", "cp", "inj"], required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=140)
    p.add_argument("--slot-gap", action="store_true")
    p.set_defaults(k_t=8, k_z=16)
    run(p.parse_args())
