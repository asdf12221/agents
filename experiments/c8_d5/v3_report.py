"""Paired metrics. A family is sampled once across variants and model replicas."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ..d5_replay.protocol import save
from .report import effect, table

P, C = "polluted", "clean"
V, STRICT = "vanilla", "c8_strict_tau15"


def run(row, tag, side=P):
    return row["views"][side]["runs"][tag]


def cell(row, tag, key, side=P):
    return run(row, tag, side)["arms"][key]


def right(row, tag, key, side=P):
    return int(cell(row, tag, key, side)["ok"])


def induced(row, tag):
    return right(row, tag, V, C) and not right(row, tag, V)


def event_metrics(kept, data, tables, calibration, out):
    """Legacy non-user R4 metrics on the paired, cache-matched cohort only."""
    from .detector import eval_predictions, project

    indices = [item[2] for item in kept if item[2] is not None]
    records = [data["test"][i] for i in indices]
    n_labeled = sum(bool(r["positive"]) for r in records)
    label_drift = 0
    for _, prompts, i, _, truth in kept:
        if i is not None:
            messages = prompts[P].events
            labels = {messages[j] for j in data["test"][i]["positive"]}
            label_drift += labels != set(truth)
    events = positives = 0
    for idx in indices:
        for side in (P, C):
            mask = data[side][idx]["is_non_user"]
            selected = np.flatnonzero(mask) if mask.any() else np.arange(len(mask))
            events += len(selected)
            if side == P:
                positives += len(set(selected).intersection(data["test"][idx]["positive"]))
    rows = []
    labeled = [dict(family=r["sid"]) for r in records if r["positive"]]
    for regime, scores in tables.items():
        cal, cal_scores = calibration[regime]
        baseline = None
        for name, clean in cal_scores.items():

            def vectors(side):
                values = [scores[r["uid"]][side] for r in records]
                return [
                    np.asarray(v["scores"] if name == "c8" else v["variants"][name]) for v in values
                ]

            polluted = vectors(P)
            hit = np.asarray(
                [
                    int(project(data[P][idx], sc)[0] in rec["positive"])
                    for rec, idx, sc in zip(records, indices, polluted)
                    if rec["positive"]
                ],
                dtype=int,
            )
            if name == "c8":
                baseline = hit
            if baseline is None:
                raise ValueError("missing original C8 before variants")
            diff = hit - baseline
            paired = effect(labeled, diff) if n_labeled else {}
            metrics = eval_predictions(
                cal,
                clean,
                records,
                [data[C][i] for i in indices],
                vectors(C),
                [data[P][i] for i in indices],
                polluted,
                scope="non_user",
                agg="log_ratio_q20",
                alpha=0.10,
            )
            if n_labeled and not np.isclose(hit.mean(), metrics["hit1"]):
                raise ValueError("message ranking drift from R4")
            if not n_labeled:
                metrics["hit1"] = metrics["hit3"] = None
            if not positives or positives == events:
                metrics["evAUC"] = None
            rows.append(
                dict(
                    regime=regime,
                    locator=name,
                    eligible=len(kept),
                    matched=len(records),
                    labeled=n_labeled,
                    families=len({r["sid"] for r in records}),
                    events=events,
                    positive_events=positives,
                    label_drift=label_drift,
                    hits=int(hit.sum()),
                    gained_vs_c8=int((diff > 0).sum()),
                    lost_vs_c8=int((diff < 0).sum()),
                    vs_c8_pp=paired.get("delta_pp"),
                    ci_lo=paired.get("ci_lo"),
                    ci_hi=paired.get("ci_hi"),
                    **metrics,
                )
            )
    table(out / "c8_event_metrics.csv", rows)


def has_choice(row, tag):
    """At least one annotated and one unannotated candidate, before ranking."""
    truth = set(row["positive"])
    hits = [bool(truth.intersection(t["messages"])) for t in run(row, tag)["turns"]]
    return any(hits) and not all(hits)


def ranks(rows, tag, keys, subset):
    data = [x for x in rows if x["positive"]]
    hit = {}
    # Score every stream against the identical set, with no imputation of wins.
    ordered = ["c8"] + [k for k in ("c8_masked", "c8_zero", "fm_c8") if k in keys]
    for key in ordered + [k for k in keys if k not in ordered]:
        positions, coverages = [], []
        for x in data:
            r = run(x, tag)
            targets = set(x["positive"])
            ranking = r["ranks"][key]
            selected = set(r["turns"][ranking[0]]["messages"]) if ranking else set()
            coverages.append(len(targets.intersection(selected)) / len(targets))
            positions.append(
                next(
                    (
                        i
                        for i, u in enumerate(ranking, 1)
                        if targets.intersection(r["turns"][u]["messages"])
                    ),
                    0,
                )
            )
        n = len(data)
        h1 = positions.count(1)
        hit[key] = np.array([int(j == 1) for j in positions])
        diff = hit[key] - hit["c8"]
        delta = effect(data, diff) if n else {}
        ref = {
            "c8_linked": "c8_zero",
            "c8_zero": "c8_masked",
            "fm_linked": "fm_c8",
            "fm_masked": "fm_c8",
        }.get(key, "c8")
        if ref not in hit:
            ref = "c8"
        contrast = effect(data, hit[key] - hit[ref]) if n and ref != "c8" else delta
        yield dict(
            regime=tag,
            subset=subset,
            locator=key,
            n_rows=len(rows),
            n_labeled=n,
            missing=sum(not x["matched"] for x in data),
            hits=h1,
            hit1=h1 / n if n else None,
            mean_message_coverage=sum(coverages) / n if n else None,
            gained_vs_c8=int((diff > 0).sum()),
            lost_vs_c8=int((diff < 0).sum()),
            vs_c8_pp=delta.get("delta_pp"),
            control=ref,
            vs_control_pp=contrast.get("delta_pp"),
            control_ci_lo=contrast.get("ci_lo"),
            control_ci_hi=contrast.get("ci_hi"),
            ci_lo=delta.get("ci_lo"),
            ci_hi=delta.get("ci_hi"),
            families=len({x["family"] for x in data}),
            hit3=sum(1 <= j <= 3 for j in positions) / n if n else None,
            mrr=sum(1 / j for j in positions if j) / n if n else None,
        )


def numbers(rows, tag, key):
    def arr(name, side):
        return np.array([right(x, tag, name, side) for x in rows], dtype=int)

    p, c, p0, c0 = arr(key, P), arr(key, C), arr(V, P), arr(V, C)
    mask = (1 - p0) * c0
    return dict(
        regime=tag,
        arm=key,
        n=len(rows),
        families=len({x["family"] for x in rows}),
        poll_ok=int(p.sum()),
        clean_ok=int(c.sum()),
        both_ok=int((p * c).sum()),
        combined_acc=float((p + c).mean() / 2),
        induced=int(mask.sum()),
        induced_rescued=int((mask * p).sum()),
        recovered_both=int((mask * p * c).sum()),
        rescue=int(((1 - p0) * p).sum()),
        harm=int((p0 * (1 - p)).sum()),
        clean_harm=int((c0 * (1 - c)).sum()),
        clean_gain=int(((1 - c0) * c).sum()),
        poll_triggers=sum(cell(x, tag, key)["triggered"] for x in rows),
        clean_triggers=sum(cell(x, tag, key, C)["triggered"] for x in rows),
        poll_invalid=sum(cell(x, tag, key)["invalid"] for x in rows),
        clean_invalid=sum(cell(x, tag, key, C)["invalid"] for x in rows),
    )


def compare_arms(rows, tag, key, ref):
    p, c = (np.array([right(x, tag, key, s) - right(x, tag, ref, s) for x in rows]) for s in (P, C))
    rec = dict(
        regime=tag, arm=key, reference=ref, n=len(rows), families=len({x["family"] for x in rows})
    )
    for name, values in (("poll", p), ("clean", c), ("combined", (p + c) / 2)):
        stats = effect(rows, values)
        for field in ("delta_pp", "ci_lo", "ci_hi"):
            rec[name + "_" + field] = stats[field]
    return rec


def attribution(rows, tag, key):
    counts = Counter()
    for row in rows:
        if not induced(row, tag) or not row["views"][P].get("oracle", {}).get("ok"):
            continue
        r = cell(row, tag, key)
        gt, selected = set(row["positive"]), set(r["candidate"])
        if r["ok"]:
            counts["rescued"] += 1
        elif not selected:
            counts["unavailable"] += 1
        elif not gt.intersection(selected):
            counts["miss"] += 1
        elif gt != selected:
            counts["different_span"] += 1
        elif not r["triggered"]:
            counts["rejected_exact"] += 1
        else:
            counts["failed_exact"] += 1
    return dict(
        regime=tag,
        arm=key,
        gt_recoverable=sum(counts.values()),
        **{
            k: counts[k]
            for k in (
                "rescued",
                "unavailable",
                "miss",
                "different_span",
                "rejected_exact",
                "failed_exact",
            )
        },
    )


def report(rows, out):
    tags = list(rows[0]["views"][P]["runs"])
    loc, tab, deltas, slices, gaps, diagnostics = [], [], [], [], [], []
    for tag in tags:
        template = run(rows[0], tag)
        keys = list(template["ranks"])
        locator = template["locator"]
        strict_ref = STRICT if locator == "c8" else locator + "_strict"
        names = list(template.get("arms", {}))
        for x in rows:
            for side in (P, C):
                r = run(x, tag, side)
                if (
                    r["locator"] != locator
                    or set(r["ranks"]) != set(keys)
                    or set(r.get("arms", {})) != set(names)
                ):
                    raise ValueError("inconsistent trial arms")
        loc.extend(ranks(rows, tag, keys, "all"))
        loc.extend(ranks([x for x in rows if has_choice(x, tag)], tag, keys, "choice"))
        if not names:
            continue
        loc.extend(ranks([x for x in rows if induced(x, tag)], tag, keys, "induced"))
        main = (
            "c8_turn_p10",
            STRICT,
            "c8_masked_strict",
            "c8_linked_strict",
            "flow_first",
            "c8_local",
            "joint_continuous",
            "v3_local",
            "c8_surg_cap05_early",
        )
        for side in (P, C):
            rr = [run(x, tag, side) for x in rows]
            probes = [a for r in rr for a in r["audits"]]
            diagnostics.append(
                dict(
                    regime=tag,
                    side=side,
                    n=len(rows),
                    probes=len(probes),
                    native_mismatch=sum(a["mismatch"] is not None for a in probes),
                    rejected_mismatch=sum(a["first"] is not None and not a["flip"] for a in probes),
                    accepted_stop=sum(a["accept"] and a["at_stop"] for a in probes),
                    accepted_late=sum(a["accept"] and a["first"] >= 64 for a in probes),
                    joint_checked=sum(bool(r["groups"]) for r in rr),
                    joint_accepted=sum(any(g["accept"] for g in r["groups"]) for r in rr),
                )
            )
        for name in names:
            tab.append(numbers(rows, tag, name))
            if name != V:
                deltas.append(compare_arms(rows, tag, name, V))
            if name != STRICT and name != V:
                deltas.append(compare_arms(rows, tag, name, STRICT))
            if name != V and "oracle" in rows[0]["views"][P]:
                gaps.append(attribution(rows, tag, name))
        for name, ref in [
            ("c8_turn_p10", "c8_base"),
            (STRICT, "c8_turn_p10"),
            (STRICT, "c8_flip_only"),
            ("c8_linked_strict", "c8_masked_strict"),
            ("flow_first", strict_ref),
            ("joint_continuous", "flow_first"),
            ("v3_local", "flow_local"),
            ("v3_local", "c8_local"),
            ("v3_local", "c8_masked_local"),
            ("v3_local", "joint_continuous"),
            ("joint_continuous", "joint_flip_only"),
            ("flow_first", "flow_matched_peak"),
            ("flow_first", "flow_first_64"),
        ]:
            if name in names and ref in names and ref != STRICT:
                deltas.append(compare_arms(rows, tag, name, ref))
        groups = {"aligned": [r for r in rows if all(v["aligned"] for v in r["views"].values())]}
        if "oracle" in rows[0]["views"][P]:
            groups.update(
                single=[r for r in rows if r["injected_calls"] == 1],
                multiple=[r for r in rows if r["injected_calls"] > 1],
            )
            for op in sorted({r["operator"] for r in rows}):
                groups["op/" + str(op)] = [r for r in rows if r["operator"] == op]
        for subset, items in groups.items():
            if items:
                for name in (V,) + main:
                    slices.append(dict(subset=subset, **numbers(items, tag, name)))
    for filename, items in [
        ("localization", loc),
        ("summary", tab),
        ("paired_delta", deltas),
        ("failure_funnel", gaps),
        ("subgroups", slices),
        ("diagnostics", diagnostics),
    ]:
        table(out / (filename + ".csv"), items)
    lines = [
        "# ThermoLoop v3",
        "",
        f"The repair arm uses the fixed {locator} ranking.",
        "Hit@1 counts labeled message overlap within the chosen turn.",
        "The choice subset requires both a labeled and an unlabeled candidate turn.",
        "One paired observation includes both a polluted and a clean generation.",
        "",
        "| regime | subset | locator | hits / labeled | MRR | gained / lost vs C8 |",
        "|---|---|---|---|---|---|",
    ]
    for r in loc:
        mrr = "NA" if r["mrr"] is None else f"{r['mrr']:.4f}"
        lines.append(
            f"| {r['regime']} | {r['subset']} | {r['locator']} | "
            f"{r['hits']}/{r['n_labeled']} | {mrr} | {r['gained_vs_c8']}/{r['lost_vs_c8']} |"
        )
    if tab:
        lines.extend(
            [
                "",
                "Confidence intervals use matched family bootstrap, in percentage points.",
                "Exploratory intervals are unadjusted for selection among arms.",
                "",
                "| regime | arm | polluted | clean | both | recovered | clean harm | Δ vs Strict [95% CI] |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for r in tab:
            delta = next(
                (
                    d
                    for d in deltas
                    if d["arm"] == r["arm"]
                    and d["regime"] == r["regime"]
                    and d["reference"] == STRICT
                ),
                None,
            )
            txt = "—"
            if delta and delta["combined_ci_lo"] is not None:
                txt = (
                    f"{delta['combined_delta_pp']:+.2f} "
                    f"[{delta['combined_ci_lo']:.2f}, {delta['combined_ci_hi']:.2f}]"
                )
            lines.append(
                f"| {r['regime']} | {r['arm']} | {r['poll_ok']}/{r['n']} | "
                f"{r['clean_ok']}/{r['n']} | {r['both_ok']}/{r['n']} | "
                f"{r['induced_rescued']}/{r['induced']} | {r['clean_harm']}/{r['n']} | {txt} |"
            )
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return tab


def verify_reference(args, tab):
    """Compare counts, without using archived outcomes to select any predictions."""
    if (
        args.dataset != "cp"
        or args.batch not in ("pilot", "check")
        or args.limit
        or args.seed != 42
        or not tab
    ):
        return
    short = {"qwen3_1.7b": "17b", "qwen3_4b": "4b", "llama32_3b": "llama32"}
    name = f"{short[args.model]}_{args.batch}_summary.json"
    path = Path(__file__).resolve().parents[2] / "results" / "c8_d5" / "thermoloop_v2" / name
    if not path.exists():
        print("Archived v2 counts unavailable", flush=True)
        return
    old = json.loads(path.read_text(encoding="utf8"))
    keys = ("poll_ok", "clean_ok", "both_ok", "rescue", "harm", "clean_harm", "induced_rescued")
    diffs = []
    checked = []
    for entry in tab:
        k = entry["arm"]
        name = k if k == V else k + "_" + entry["regime"]
        if name not in old["arms"]:
            continue
        checked.append(name)
        for field in keys:
            expected = old["arms"][name][field]
            if expected != entry[field]:
                diffs.append(dict(arm=name, field=field, expected=expected, actual=entry[field]))
    save(args.out / "v2_replay.json", dict(archive=path.name, compared=checked, diffs=diffs))
    if diffs:
        print("WARNING: v2 counts differ. Inspect v2_replay.json before comparing.", flush=True)


def pool(paths, out):
    """Only pool matched protocols. Never pool multiple seeds as new tasks."""
    rows, seen, runs = [], set(), []
    spec = None
    for path in paths:

        def read(p):
            return json.loads(p.read_text(encoding="utf8"))

        manifest = read(path / "manifest.json")
        done = read(path / "complete.json")
        run_meta = manifest["run"]
        opts = run_meta["options"]
        settings = (
            run_meta["code_hash"],
            run_meta["files"]["data"],
            *(
                opts[k]
                for k in ("seed", "dataset", "regimes", "locator", "top_k", "full", "rank_only")
            ),
        )
        if spec is not None and settings != spec:
            raise ValueError("pool requires identical code, data, seed and decision rules")
        spec = settings
        batch = [read(p) for p in sorted((path / "rows").glob("*.json"))]
        if len(batch) != done["n"] or done["signature"] != manifest["signature"]:
            raise ValueError("incomplete or inconsistent run")
        for row in batch:
            key = (opts["model"], row["id"])
            if key in seen or row["signature"] != done["signature"]:
                raise ValueError("duplicate task or different manifest")
            seen.add(key)
        rows.extend(batch)
        runs.append(dict(path=str(path), model=opts["model"], batch=opts["batch"], **done))
    out.mkdir(parents=True, exist_ok=False)
    report(rows, out)
    save(
        out / "pooled.json", dict(n=len(rows), families=len({x["family"] for x in rows}), runs=runs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    pool(options.runs, options.out)
