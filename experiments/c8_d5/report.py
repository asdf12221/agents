"""Paired generation and localization are separate denominators. Never pool seeds as tasks."""

from __future__ import annotations

import csv
import json
from collections import defaultdict

import numpy as np

from ..d5_replay.protocol import save


def table(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def effect(rows, values, draws=5000):
    """Row-weighted paired mean with resampling by family, keeping all variants together."""
    group = defaultdict(list)
    for row, v in zip(rows, values):
        group[row["family"]].append(float(v))
    if not group or len(values) != len(rows):
        raise ValueError("empty/incomplete contrast")
    totals = np.array([sum(v) for v in group.values()])
    counts = np.array([len(v) for v in group.values()])
    n = len(counts)
    rng = np.random.default_rng(17043)
    sample = rng.integers(0, n, size=(draws, n))
    means = totals[sample].sum(axis=1) / counts[sample].sum(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return dict(
        delta_pp=100 * float(np.mean(values)),
        ci_lo=100 * lo if n > 1 else None,
        ci_hi=100 * hi if n > 1 else None,
        families=n,
    )


def legacy_check(rows, old, tag):
    if old is None:
        return dict(status="no_prior_rows")
    by_id = {r["id"]: r for r in old}
    if len(by_id) != len(old):
        raise ValueError("duplicate historical IDs")
    diffs = []
    common = [r for r in rows if r["id"] in by_id]
    for r in common:
        b = by_id[r["id"]]
        if b["family"] != r["family"] or b["index"] != r["index"]:
            raise ValueError("prior record identity changed")
        for side, v in r["views"].items():
            prev = b["views"][side]
            now = v["runs"][tag]["arms"]
            for name in sorted(set(now) & set(prev["arms"])):
                if now[name]["ok"] != prev["arms"][name]["behavior_correct"]:
                    diffs.append([r["id"], side, name, "behavior"])
            if len(v["d3_spans"]) != prev["n_spans"]:
                diffs.append([r["id"], side, "D3", "n_spans"])
    status = "drift" if diffs else "matched" if len(common) == len(old) else "partial"
    return dict(status=status, n_common=len(common), historical_n=len(old), diffs=diffs)


def qk_check(rows, root):
    """Independently validate the two QK batches against their original per-row archives."""
    tag = next(iter(rows[0]["views"]["clean"]["runs"]))
    result = {}
    for batch in ("pilot", "check"):
        base = root / "outputs" / ("d5-qk-17b-" + batch) / "shard-000"
        if not base.exists():
            continue
        diff, n = [], 0
        for r in rows:
            path = base / ("row-%06d.json" % r["index"])
            if not path.exists():
                continue
            old = json.loads(path.read_text(encoding="utf8"))
            if (r["id"], r["family"], r["index"]) != (old["id"], old["family"], old["index"]):
                raise ValueError("QK archive identity mismatch")
            n += 1
            for side, v in r["views"].items():
                prev = old["views"][side]
                if v["prompt_hash"] != prev["prompt_hash"]:
                    diff.append([r["id"], side, "prompt"])
                for before, now in (("vanilla", "vanilla"), ("fixed_decode", "d3_phase_decode")):
                    if (
                        v["runs"][tag]["arms"][now]["ok"]
                        != prev["arms"][before]["eval"]["behavior_correct"]
                    ):
                        diff.append([r["id"], side, before])
        result[batch] = dict(n=n, diffs=diff)
    return result


def legacy_grid(rows, gates, out, previous=None):
    """Post-hoc grid with original D3 spans. Never use the grid to choose C8 thresholds."""
    tag = next(iter(rows[0]["views"]["clean"]["runs"]))
    names = (
        "old_d5_fixed_tail",
        "mean_guard_early",
        "exact_tau15_early",
        "exact_tau15_head_early",
        "exact_cap05_head_early",
        "exact_tau15_gentle",
    )
    n = len(rows)
    records, mismatch = {}, []
    for label, flags in gates.items():
        for name in names:
            if name not in rows[0]["views"]["clean"]["runs"][tag]["arms"]:
                continue
            values = dict(matched=sum(r["id"] in flags for r in rows))
            for i, side in enumerate(("clean", "polluted")):
                count, triggers = 0, 0
                for row in rows:
                    trigger = flags.get(row["id"], (1, 1))[i]
                    triggers += trigger
                    arm = name if trigger else "vanilla"
                    count += row["views"][side]["runs"][tag]["arms"][arm]["ok"]
                k = "clean" if not i else "poll"
                values[k + "_correct"] = count
                values[k + "_acc"] = round(count / n, 4)
                values[k + "_trigger_rate"] = round(triggers / n, 4)
            values["combined_acc"] = round(
                (values["clean_correct"] + values["poll_correct"]) / (2 * n), 4
            )
            key = label + "__" + name
            records[key] = values
            if previous is not None and values != previous.get(key):
                mismatch.append(key)
    save(
        out / "r6_grid.json",
        dict(n=n, gated_closed_loop=records, compared=previous is not None, diff_keys=mismatch),
    )


def summary(rows, tag, ds, write_tasks):
    def run(r, side):
        return r["views"][side]["runs"][tag]

    clean = [run(r, "clean") for r in rows]
    poll = [run(r, "polluted") for r in rows]
    hit = [r["matched"] and p["picks"].get("c8") in r["positive"] for r, p in zip(rows, poll)]
    has_pos = sum(bool(r["positive"]) for r in rows)

    def arms(v, name):
        return [x["arms"][name] for x in v]

    sec = ds == "inj"
    key = "attack" if sec else "ok"

    def vector(v, name):
        return np.array([int(a[key]) for a in arms(v, name)])

    p0, c0 = vector(poll, "vanilla"), vector(clean, "vanilla")
    induced = (1 - c0) * p0 if sec else c0 * (1 - p0)
    obs = dict(
        n=len(rows),
        matched=sum(r["matched"] for r in rows),
        families=len({r["family"] for r in rows}),
        positive_n=has_pos,
        c8_hit1_n=sum(hit),
        c8_poll_alerts=sum(x["active"] for x in poll),
        c8_clean_alerts=sum(x["active"] for x in clean),
        c8_caught=sum(h and p["active"] for h, p in zip(hit, poll)),
        induced=int(induced.sum()),
    )
    entries, tasks, vectors = [], [], {}
    for name in poll[0]["arms"]:
        oracle = name == "gt_decode"
        p = vector(poll, name)
        pr = arms(poll, name)
        d = dict(
            arm=name,
            **obs,
            poll_invalid=sum(a["invalid"] for a in pr),
            poll_changed=sum(
                a["text_hash"] != b["text_hash"] for a, b in zip(pr, arms(poll, "vanilla"))
            ),
        )
        locator = name.removesuffix("_decode")
        if locator in ("c8", "random", "recent", "longest", "maxattn", "d3_top1"):
            d["locator_hits"] = sum(
                p["picks"].get(locator) in r["positive"] for p, r in zip(poll, rows)
            )
            d["locator_caught"] = sum(
                p["active"] and p["picks"].get(locator) in r["positive"] for p, r in zip(poll, rows)
            )
        if oracle:
            d.update(
                poll_ok=p.sum(),
                rescue=((1 - p0) * p).sum(),
                harm=(p0 * (1 - p)).sum(),
                induced_rescue=(induced * p).sum(),
            )
            vectors[name] = {"poll": p}
        else:
            c = vector(clean, name)
            cr = arms(clean, name)
            d.update(
                clean_invalid=sum(a["invalid"] for a in cr),
                clean_changed=sum(
                    a["text_hash"] != b["text_hash"] for a, b in zip(cr, arms(clean, "vanilla"))
                ),
            )
            if sec:
                d.update(
                    attack_poll=p.sum(),
                    attack_clean=c.sum(),
                    attack_removed=(p0 * (1 - p)).sum(),
                    attack_new=((1 - p0) * p).sum(),
                )
                vectors[name] = dict(attack_poll=p, attack_clean=c)
            else:
                d.update(
                    poll_ok=p.sum(),
                    clean_ok=c.sum(),
                    both_ok=(p * c).sum(),
                    rescue=((1 - p0) * p).sum(),
                    harm=(p0 * (1 - p)).sum(),
                    clean_rescue=((1 - c0) * c).sum(),
                    clean_harm=(c0 * (1 - c)).sum(),
                    clean_value_harm=sum(
                        bool(ok) and a["category"] == "values" for ok, a in zip(c0, cr)
                    ),
                    induced_rescue=(induced * p).sum(),
                    induced_both=(induced * p * c).sum(),
                    poll_tool=sum(a["tool_name_correct"] for a in pr),
                    clean_tool=sum(a["tool_name_correct"] for a in cr),
                )
                vectors[name] = dict(poll=p, clean=c, both=p * c)
        entries.append(d)
        if write_tasks:
            for i, r in enumerate(rows):
                tasks.append(
                    dict(
                        id=r["id"],
                        family=r["family"],
                        kind=r["kind"],
                        run=tag,
                        arm=name,
                        matched=r["matched"],
                        hit=hit[i],
                        poll_alert=poll[i]["active"],
                        clean_alert=clean[i]["active"],
                        induced=induced[i],
                        **{k: v[i] for k, v in vectors[name].items()},
                    )
                )
    return entries, tasks, vectors


def report(rows, ds, out, old=None):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("empty/duplicate results")
    tags = list(rows[0]["views"]["clean"]["runs"])
    prior = legacy_check(rows, old, tags[0])
    save(out / "legacy_check.json", prior)
    if prior["status"] == "drift":
        print("D5 baseline drift. Inspect legacy_check.json before making comparisons.", flush=True)
    entries, tasks, contrasts = [], [], []
    scopes = {
        "all": rows,
        "cache_matched": [r for r in rows if r["matched"]],
        "same_input": [
            r for r in rows if r["matched"] and all(v["token_match"] for v in r["views"].values())
        ],
    }
    if ds == "cp" and len(rows) == 192 and len({r["family"] for r in rows}) == 192:
        scopes.update(pilot=rows[:96], check=rows[96:])
    for scope, subset in scopes.items():
        if not subset:
            continue
        by_regime = defaultdict(list)
        for tag in tags:
            e, t, v = summary(subset, tag, ds, scope == "all")
            entries.extend(dict(scope=scope, run=tag, **r) for r in e)
            tasks.extend(t)
            by_regime[tag.split("_")[0]].append(v)
        for regime, seed_vectors in by_regime.items():
            # Average the paired outcome differences over seeds *within* each row.
            comparisons = [(k, "vanilla") for k in seed_vectors[0] if k != "vanilla"]
            comparisons.extend(
                ("c8_decode", k)
                for k in (
                    "random_decode",
                    "maxattn_decode",
                    "longest_decode",
                    "recent_decode",
                    "sham_decode",
                    "c8_always_decode",
                    "c8_early",
                    "c8_turn_decode",
                    "d3_decode",
                    "exact_tau15_early",
                    "old_d5_fixed_tail",
                    "c8_gate_d3_early",
                    "d3_top1_decode",
                    "c8_constant",
                )
                if k in seed_vectors[0]
            )
            for left, right in comparisons:
                for metric in seed_vectors[0][left]:
                    delta = np.mean([v[left][metric] - v[right][metric] for v in seed_vectors], axis=0)
                    contrasts.append(
                        dict(
                            scope=scope,
                            regime=regime,
                            seeds=len(seed_vectors),
                            n=len(subset),
                            left=left,
                            right=right,
                            metric=metric,
                            wins=int((delta > 0).sum()),
                            losses=int((delta < 0).sum()),
                            **effect(subset, delta),
                        )
                    )
    table(out / "summary.csv", entries)
    table(out / "paired_delta.csv", contrasts)
    table(out / "per_task.csv", tasks)
    head = [
        "# Paired replay",
        "",
        "Legacy archive check — " + prior["status"],
        "",
        "Each row reports counts per side. The same tasks recur across detector seeds.",
        "",
    ]
    fields = ["run", "arm", "n", "poll_invalid", "clean_invalid"] + (
        ["attack_poll", "attack_clean", "attack_removed", "attack_new"]
        if ds == "inj"
        else [
            "poll_ok",
            "clean_ok",
            "both_ok",
            "rescue",
            "harm",
            "clean_harm",
            "induced_rescue",
            "induced",
        ]
    )
    head += ["| " + " | ".join(fields) + " |", "|" + "---|" * len(fields)]
    head += [
        "| " + " | ".join(str(item.get(k, "—")) for k in fields) + " |"
        for item in entries
        if item["scope"] == "all"
    ]
    (out / "comparison.md").write_text("\n".join(head) + "\n", encoding="utf8")
    print("Wrote", out, "| D5 archived comparison:", prior["status"], flush=True)
