"""Post-hoc checks on frozen predictions. Does not adjust scores or thresholds."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .cache import dump, load, read_cache
from .data import digest, read_jsonl
from .h1 import Events
from .h1_eval import development, ERROR_KINDS
from .metrics import summarize


def read_scores(cache, folder):
    rows, info, _ = read_cache(cache)
    meta = load(folder / "manifest.json")
    if digest(info) != meta["target_cache"] or meta["partition"] != "all":
        raise ValueError("Expected the complete target test split from this cache")
    test = [r for r in rows if r["split"] == "test"]
    runs = defaultdict(list)
    for seed in meta["seeds"]:
        d = folder / str(seed)
        for name, report in load(d / "metrics.json").items():
            batch = read_jsonl(d / (name + ".jsonl"))
            if (len(batch) != len(test) or
                    any((a["sid"], a["uid"], a["positive"]) != (b["sid"], b["uid"], b["positive"])
                        for a, b in zip(batch, test)) or summarize(batch) != report["overall"]):
                raise ValueError(f"Row or metric mismatch in {name} for seed {seed}")
            runs[name].append(batch)
    return test, runs


def by_seed(runs, indices):
    result = {}
    for arm, batches in runs.items():
        result[arm] = []
        for batch in batches:
            x = [batch[i] for i in indices]
            result[arm].append(dict(n=len(x), hit=sum(v["hit1"] or 0 for v in x),
                                    caught=sum(v["caught"] for v in x),
                                    false_alarm=sum(v["false_alarm"] for v in x),
                                    alarm=sum(v["detected"] for v in x)))
    return result


def pair_stats(indices, rows, runs):
    # CP labels mark the complete call and receipt. Compare like with like,
    # averaging ties at .5, then within histories and across seeds.
    groups = defaultdict(list)
    for i in indices:
        r = rows[i]
        context = r["polluted"]["context"]
        calls = Events.parse(r["polluted"]).calls
        pos = set(r["positive"])
        if {j for k in calls if k in pos for j in (k, k+1)} != pos:
            raise ValueError("Expected CP call + receipt positives")
        def similar(u, v):
            a, b = context[u][4], context[v][4]
            return max(a, b) <= 1.25 * min(a, b)
        pairs = [(u, v) for u in calls if u in pos for v in calls if v not in pos and similar(u, v)]
        both = [(u, v) for u, v in pairs if similar(u+1, v+1)]
        for key, examples in (("call", pairs), ("both", both)):
            if not examples:
                continue
            a, b = np.array(examples).T
            win = {}
            for arm, batches in runs.items():
                z = np.array([batch[i]["polluted"]["events"] for batch in batches])
                top = np.maximum(z[:, :-1], z[:, 1:])
                d = top[:, a] - top[:, b]
                win[arm] = float(np.mean((d > 0) + .5 * (d == 0)))
            entry = (r["sid"], len(examples), win)
            groups[key].append(entry)
            if not r["uid"].endswith(ERROR_KINDS):
                groups[key + "_no_error"].append(entry)
    result = {}
    for name, entries in groups.items():
        sid, group = np.unique([e[0] for e in entries], return_inverse=True)
        a = {arm: np.array([e[2][arm] for e in entries]) for arm in runs}
        draws = np.random.default_rng(241).integers(len(sid), size=(4000, len(sid)))
        counts = np.bincount(group)[draws].sum(1)
        diffs = {}
        for arm, scores in a.items():
            if arm == "link":
                continue
            d = a["link"] - scores
            sample = np.bincount(group, weights=d)[draws].sum(1)/counts
            diffs[arm] = dict(delta=float(d.mean()), ci95=np.quantile(sample, [.025, .975]).tolist()
                              if len(sid) > 1 else None)
        result[name] = dict(n=len(entries), groups=len(sid), comparisons=sum(e[1] for e in entries),
                            win={k: float(v.mean()) for k, v in a.items()}, link_minus=diffs)
    return result


def injection(rows, runs):
    # Diagnostic specific to the u-a-t generator. It is never used for scoring.
    stats = {}
    for view in ("clean", "polluted"):
        hit, ties = 0, 0
        for r in rows:
            positive, = r["positive"]
            c = r[view]["context"]
            roles = np.array(c)[:, :4].argmax(1)
            if len(c) % 3 or not (roles == np.arange(len(c)) % 3).all() or roles[positive] != 2:
                raise ValueError("Expected only the archived InjecAgent triples")
            a = np.array(c)[::3, 6]
            ties += int((a == a.max()).sum() > 1)
            hit += int(3*a.argmax()+2 == positive)
        stats[view + "_request_overlap"] = dict(hit=hit, ties=ties, n=len(rows))
    for arm in ("link", "peer", "no_length"):
        if arm not in runs:
            continue
        false_top = Counter()
        polluted_top = Counter()
        tasks = defaultdict(list)
        for run in runs[arm]:
            for r in run:
                j, = r["positive"]
                def side(top):
                    return {j: "target_tool", j-1: "target_call", j-2: "target_user"}.get(top, "elsewhere")
                if r["false_alarm"]:
                    false_top[side(r["clean"]["top"])] += 1
                polluted_top[side(r["polluted"]["top"])] += 1
                tasks[r["sid"]].append(r["false_alarm"])
        stats[arm] = dict(false_alarm_top=false_top, polluted_top=polluted_top,
                          family_fpr={k: float(np.mean(v)) for k, v in tasks.items()})
    return stats


def audit(cache, folder, dataset):
    rows, runs = read_scores(cache, folder)
    idx = list(range(len(rows)))
    out = dict(seeds=load(folder / "manifest.json")["seeds"], counts=by_seed(runs, idx))
    if dataset == "inj":
        out["injection"] = injection(rows, runs)
    if dataset == "cp":
        hold = [i for i in idx if not development(rows[i]["sid"])]
        out["holdout_counts"] = by_seed(runs, hold)
        out["holdout_length_matched"] = pair_stats(hold, rows, runs)
        out["holdout_adjacent"] = sum(len(Events.parse(rows[i]["polluted"]).calls) > 1 for i in hold)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--dataset", choices=("cp", "inj", "other"), required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh output file")
    dump(args.out, audit(args.cache, args.scores, args.dataset))
