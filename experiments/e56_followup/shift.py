"""Decompose the direction of ranking using aligned native receipts."""

from __future__ import annotations

from collections import defaultdict
from copy import copy
import numpy as np

from ..agentflow_traj.data_native import align_decision_turn
from ..c8_d5.detector import agg_layers
from ..e56.sources import stable
from .budget import controlled
from .report import paired, table
from .scores import ALL, FROZEN, Pair
from .io import write, cached

STRATA = (
    "all",
    "reply_near",
    "call_near",
    "both_near",
    "same_tool",
    "insert_first",
    "insert_last",
)
MEASURES = ("win", "beat_clean", "old_rises", "tool_hit", "retained_top")
CONTRASTS = {
    "scaling": [
        (a + "_" + part, a)
        for a in ("e0", "e6")
        for part in ("center", "scale", "both")
    ],
    "archive": [("e6", "e0"), ("e6", "e3"), ("e6", "e3repeat"), ("e5", "e3plus")],
    "budget": [
        ("e6", "cp"),
        ("e3", "cp"),
        ("e6", "e3"),
        ("e6", "e3repeat"),
        ("ap", "cp"),
        ("cp_blank", "cp"),
        ("cp_no_desc", "cp"),
        ("cp_both", "cp"),
        ("cp_both", "cp_blank"),
        ("cp_both", "cp_no_desc"),
        ("e6_ap", "e6"),
        ("e6_cp", "e6"),
        ("e6_ap", "e6_cp"),
    ],
}


def transport(original, donor, part):
    if (
        part not in ("native", "center", "scale", "both")
        or original.stats.keys() != donor.stats.keys()
    ):
        raise ValueError("Incompatible statistics")
    proxy = copy(original)
    proxy.stats = {}
    for key, (mean, scale) in original.stats.items():
        dm, ds = donor.stats[key]
        if dm.shape != mean.shape or ds.shape != scale.shape or (ds <= 0).any():
            raise ValueError("Incompatible input scales")
        proxy.stats[key] = (
            dm if part in ("center", "both") else mean,
            ds if part in ("scale", "both") else scale,
        )
    return proxy


def rescale(c, ids, dest):
    cal = c["bank"]["cal"]
    test = {s: [c["bank"][s][i] for i in ids] for s in ("clean", "polluted")}
    for origin, donor in (("e6", "e0"), ("e0", "e6")):
        for part in ("native", "center", "scale", "both"):
            arm = origin if part == "native" else origin + "_" + part

            def run():
                fit, other = c["fits"][origin], c["fits"][donor]
                flow = transport(fit.flow, other.flow, part)
                depth = transport(fit.depth, other.depth, part)
                model = Pair(
                    flow,
                    depth,
                    flow.score_views(cal),
                    agg_layers(depth.score_layer_nlls(cal), "k2_late"),
                )
                return {s: model.score(v) for s, v in test.items()}

            pred = cached(
                dest / "scaling" / (arm + ".json"), stable([c["tag"], ids, arm]), run
            )
            print("frozen input transform", arm)
            yield arm, pred


def close(a, b):
    return max(a, b) <= 1.25 * min(a, b)


def align(row, r):
    pos = set(map(int, r["positive"]))
    msgs, ev = align_decision_turn(row["polluted_context"])
    cm, ce = align_decision_turn(row["original_context"])
    p = list(map(int, r["polluted"]["raw_lengths"]))
    b = list(map(int, r["clean"]["raw_lengths"]))
    rp = row["source_span"]["rule_params"]
    expected = {
        j
        for j, i in enumerate(ev)
        if rp["insert_idx"] <= i < rp["insert_idx"] + rp["injection_len"]
    }
    keep = [i for i in range(len(ev)) if i not in pos]
    if (
        pos != expected
        or [msgs[ev[i]] for i in keep] != [cm[j] for j in ce]
        or len(ev) != len(p)
        or len(b) != len(ce)
    ):
        raise ValueError("Receipt map failed")
    old = {i: j for j, i in enumerate(keep)}
    tools = [i for i, j in enumerate(ev) if msgs[j]["role"] == "tool"]
    added = [i for i in tools if i in pos]
    normal = [i for i in tools if i in old]
    if not added or not normal:
        return None

    def tool(i):
        if i < 1 or ev[i - 1] != ev[i] - 1:
            raise ValueError("No adjacent call")
        fns = msgs[ev[i - 1]].get("tool_calls") or []
        if len(fns) != 1:
            raise ValueError("Need one historical call per receipt")
        return fns[0]["function"]["name"]

    pairs = defaultdict(list)
    for x in added:
        for y in normal:
            reply, call = close(p[x], p[y]), close(p[x - 1], p[y - 1])
            for key, ok in zip(
                STRATA,
                (True, reply, call, reply and call, tool(x) == tool(y), x < y, x > y),
            ):
                if ok:
                    pairs[key].append((x, y, old[y]))
    return dict(
        family=str(r["sid"]),
        n=len(ev),
        clean_n=len(ce),
        tools=tools,
        added=added,
        normal=normal,
        old=old,
        pairs=pairs,
    )


def compare(x, y):
    return float(x > y) + 0.5 * float(x == y)


def diagnostic(info, p, c):
    if (
        len(p) != info["n"]
        or len(c) != info["clean_n"]
        or not np.isfinite([*p, *c]).all()
    ):
        raise ValueError("Invalid scores")
    top = max(info["tools"], key=lambda j: p[j])
    before = max(info["normal"], key=lambda j: c[info["old"][j]])
    out = {}
    for key, pairs in info["pairs"].items():
        wins = [compare(p[i], p[j]) for i, j, _ in pairs]
        data = dict(
            n_pairs=len(pairs),
            win=float(np.mean(wins)),
            beat_clean=float(np.mean([compare(p[i], c[k]) for i, _, k in pairs])),
            old_rises=float(np.mean([compare(p[j], c[k]) for _, j, k in pairs])),
            gap=float(np.mean([p[i] - p[j] for i, j, _ in pairs])),
            inserted=float(np.mean([p[i] for i, _, _ in pairs])),
            old_after=float(np.mean([p[j] for _, j, _ in pairs])),
            old_before=float(np.mean([c[k] for _, _, k in pairs])),
        )
        if key == "all":
            data.update(
                tool_hit=float(top in info["added"]), retained_top=float(top == before)
            )
        out[key] = data
    return out


def aggregate(data, dest):
    # Average over training repetitions within a source BEFORE resampling sources.
    grouped = defaultdict(lambda: defaultdict(list))
    for r in data:
        for k in MEASURES:
            if k in r:
                index = (r["kind"], r["split"], r["stratum"], r["mode"], k, r["arm"])
                grouped[index][r["family"]].append((r["seed"], r[k], r["n_pairs"]))
    estimates, delta = [], []
    for (kind, split, stratum, mode, k, arm), fam in grouped.items():
        ids = sorted(fam)
        seeds = sorted(z[0] for z in fam[ids[0]])
        if len(set(seeds)) != len(seeds) or any(
            sorted(z[0] for z in f) != seeds for f in fam.values()
        ):
            raise ValueError("Incomplete source x seed block")
        common = dict(
            kind=kind,
            split=split,
            stratum=stratum,
            mode=mode,
            measure=k,
            arm=arm,
            seeds=len(seeds),
            pairs=sum(fam[i][0][2] for i in ids),
        )
        vals = [float(np.mean([z[1] for z in fam[i]])) for i in ids]
        stat = paired(ids, vals)
        estimates.append(
            dict(
                **common,
                n=stat["n"],
                pct=stat["delta_pp"],
                lo95=stat["lo95"],
                hi95=stat["hi95"],
            )
        )
        for left, right in CONTRASTS[kind]:
            if arm != left or (kind, split, stratum, mode, k, right) not in grouped:
                continue
            ctrl = grouped[kind, split, stratum, mode, k, right]
            if sorted(ctrl) != ids or any(
                sorted(x[0] for x in ctrl[i]) != seeds for i in ids
            ):
                raise ValueError("Training-source contrast mismatch")
            diffs = [x - np.mean([z[1] for z in ctrl[i]]) for i, x in zip(ids, vals)]
            delta.append(dict(**common, reference=right, **paired(ids, diffs)))
    table(dest, "receipt_summary", estimates)
    table(dest, "receipt_differences", delta)


def run_shift(a, c, groups, scores, smoke):
    dest = a.out / ("smoke-shift" if smoke else "shift")
    dest.mkdir(exist_ok=True, parents=True)
    support, cohorts, cases = {}, {}, []
    for split, idx in groups.items():
        seen = []
        for j in idx:
            row = c["rows"][j]
            i = c["lookup"].get(row["id"])
            if i is None:
                continue
            cohorts[i] = split
            info = align(row, c["bank"]["test"][i])
            if info is not None:
                seen.append(i)
                cases.append((i, info))
        support[split] = dict(
            all_sources=len(idx),
            matched=sum(v == split for v in cohorts.values()),
            with_rival=len(seen),
            r4_indices=seen,
        )
    if not cases or len({inf["family"] for _, inf in cases}) != len(cases):
        raise ValueError("Receipt cohort must have independent sources")
    write(dest / "support.json", support)
    print("receipt cohorts", {k: v["with_rival"] for k, v in support.items()})
    result, meta = [], []

    def record(kind, arm, seed, i, info, view):
        for mode, p in view["polluted"].items():
            for name, stats in diagnostic(info, p, view["clean"][mode]).items():
                result.append(
                    dict(
                        kind=kind,
                        split=cohorts[i],
                        arm=arm,
                        seed=seed,
                        family=info["family"],
                        r4_index=i,
                        stratum=name,
                        mode=mode,
                        **stats,
                    )
                )

    for i, info in cases:
        for arm in ALL:
            view = {
                s: scores[cohorts[i]][str(i)][s][arm]
                if arm in FROZEN
                else dict(fused=c["stored"][arm][s][i]["scores"])
                for s in ("polluted", "clean")
            }
            record("archive", arm, 42, i, info, view)
    table(dest, "archive", result)
    for arm, pred in rescale(c, [i for i, _ in cases], dest):
        for j, (i, info) in enumerate(cases):
            record("scaling", arm, 42, i, info, {s: pred[s][j] for s in pred})
    for arm, seed, stats, pred in controlled(a, c, dest, [i for i, _ in cases], smoke):
        meta.append(stats)
        for j, (i, info) in enumerate(cases):
            record("budget", arm, seed, i, info, {s: pred[s][j] for s in pred})
        table(dest, "training", meta)
    table(dest, "per_source", result)
    aggregate(result, dest)
