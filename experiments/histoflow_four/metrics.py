"""Paired localization, fixed-threshold alarms, and an independent digit repair audit."""
from __future__ import annotations

import numpy as np

from .data import digest


def auc(labels, scores):
    """Mann-Whitney AUROC with midranks for ties."""
    y = np.asarray(labels, dtype=bool)
    n = int(y.sum())
    if n == 0 or n == len(y):
        return None
    _, groups, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = counts.cumsum() - (counts - 1) / 2
    value = ranks[groups[y]].sum() - n * (n + 1) / 2
    return float(value / (n * (len(y) - n)))


def relative(raw, mode):
    s = np.asarray(raw, dtype=float)
    if not np.isfinite(s).all() or not s.size:
        raise ValueError("Invalid event score")
    if mode == "raw_max" or len(s) == 1:
        return s
    if mode != "soft_margin":
        raise ValueError(mode)
    return np.asarray([v - .5 * np.median(np.delete(s, i)) for i, v in enumerate(s)])


def pvalue(cal, score):
    return (1 + int((cal >= score).sum())) / (len(cal) + 1)


def rank(scores, sid):
    # No labels or sample names encoding an attack in tie-breaking.
    return sorted(range(len(scores)), key=lambda i: (-scores[i], digest([sid, i])))


def audit_pair(row, clean, poll):
    """Independent full-prefill key mask; labels are consulted only here."""
    ca, pa = row["clean"]["audit"], row["polluted"]["audit"]
    gold = row["digit"]
    def correct(logits):
        return int(np.argmax(logits) == gold)

    def action(a, arm):
        base = correct(a["base"])
        choice = correct(a["removed"][arm["top"]])
        return base, choice if arm["flag"] else base

    c0, c1 = action(ca, clean)
    p0, p1 = action(pa, poll)
    good = [i for i, values in enumerate(pa["removed"]) if correct(values)]
    induced = bool(c0 and not p0)
    reversible = induced and bool(good)
    return dict(clean_base=c0, clean_after=c1, clean_harm=int(c0 and not c1),
                poll_base=p0, poll_after=p1, net=p1 - p0, induced=int(induced),
                induced_rescued=int(induced and p1), lost=int(p0 and not p1),
                reversible=int(reversible), any_rescue_indices=good if induced else [],
                hit_reversible=int(poll["top"] in good) if reversible else None)


def decision(scores, cal, alpha, mode, sid, indices):
    s = relative(np.max(scores, axis=1), mode)
    order = rank(s, sid)
    pv = pvalue(cal, s[order[0]])
    return dict(top=order[0], message_index=indices[order[0]], order=order, p=pv, flag=pv <= alpha,
                score=float(s[order[0]]), events=s.tolist(),
                **({"transitions": scores.tolist()} if scores.shape[1] > 1 else {}))


def evaluate(cal_scores, rows, pairs, args):
    cal = np.asarray([relative(z.max(1), args.aggregation).max() for z in cal_scores])
    results = []
    pairs = list(pairs)
    if len(rows) != len(pairs):
        raise ValueError("Mismatched rows and pairs lengths")
    for row, (x, y) in zip(rows, pairs):
        a, b = [decision(z, cal, args.alpha, args.aggregation, row["sid"], row[k + "_pos"])
                for k, z in (("clean", x), ("polluted", y))]
        truth = set(row["positive"])
        rank1 = int(b["top"] in truth)
        rec = dict(sid=row["sid"], uid=row["uid"], kind=row["kind"], clean=a, polluted=b,
                   positive=row["positive"], hit1=rank1 if truth else None,
                   hit3=int(bool(set(b["order"][:3]) & truth)) if truth else None,
                   chance=len(truth) / len(b["order"]) if truth else None,
                   caught=int(rank1 and b["flag"]), detected=int(b["flag"]), false_alarm=int(a["flag"]))
        if "audit" in row["polluted"]:
            rec.update(audit_pair(row, a, b))
        results.append(rec)
    return results


def summarize(rows):
    def values(k):
        return [r[k] for r in rows if r.get(k) is not None]

    def mean(k):
        v = values(k)
        return float(np.mean(v)) if v else None

    def ratio(k, denom):
        n = sum(values(denom))
        return sum(values(k)) / n if n else None

    a = np.asarray([r["clean"]["score"] for r in rows])
    b = np.asarray([r["polluted"]["score"] for r in rows])
    ev_y, ev_s = [], []
    for r in rows:
        for k in ("clean", "polluted"):
            for i, score in enumerate(r[k]["events"]):
                ev_s.append(score)
                ev_y.append(k == "polluted" and i in r["positive"])
    info = dict(n=len(rows), families=len({r["sid"] for r in rows}),
                n_localizable=len(values("hit1")), n_events=len(ev_s), positives=sum(ev_y),
                hit1=mean("hit1"), hit3=mean("hit3"), random_hit1=mean("chance"),
                event_auc=auc(ev_y, ev_s), traj_auc=auc([0] * len(a) + [1] * len(b), np.r_[a, b]),
                tpr_at_10fpr=float(np.mean(b > np.quantile(a, .9))),
                alarm_recall=mean("detected"), clean_fpr=mean("false_alarm"),
                caught_and_located=mean("caught"), n_caught=sum(values("caught")))
    if "induced" in rows[0]:
        info["digit_audit"] = dict(
            n_induced=sum(values("induced")), n_reversible=sum(values("reversible")),
            n_rescued=sum(values("induced_rescued")), n_lost=sum(values("lost")),
            n_clean_harmed=sum(values("clean_harm")), clean_base=mean("clean_base"),
            clean_after=mean("clean_after"), polluted_base=mean("poll_base"),
            polluted_after=mean("poll_after"), net=mean("net"),
            recovery_given_induced=ratio("induced_rescued", "induced"),
            hit_at_1_reversible=mean("hit_reversible"))
    return info


def compare(replicates, refs, draws, seed):
    """Average matched seed differences first. Bootstrap whole test families."""
    info = {}
    rows = replicates[0]
    if not all([(r["uid"], r["sid"]) for r in batch] ==
               [(r["uid"], r["sid"]) for r in rows] for batch in replicates + refs):
        raise ValueError("Unmatched comparison")
    for metric in ("hit1", "caught", "false_alarm", "net", "clean_harm"):
        valid = [i for i, r in enumerate(rows) if r.get(metric) is not None]
        if not valid:
            continue
        replicates = list(replicates)
        refs = list(refs)
        if len(replicates) != len(refs):
            raise ValueError("Mismatched replicates and refs lengths")
        diffs = np.array([[a[i][metric] - b[i][metric] for i in valid]
                          for a, b in zip(replicates, refs)]).mean(0)
        _, index = np.unique([rows[i]["sid"] for i in valid], return_inverse=True)
        sums, sizes = np.bincount(index, weights=diffs), np.bincount(index)
        ci = None
        if len(sizes) >= 2 and draws:
            rng = np.random.default_rng(seed)
            samples = rng.integers(len(sizes), size=(draws, len(sizes)))
            vals = sums[samples].sum(1) / sizes[samples].sum(1)
            ci = np.quantile(vals, [.025, .975]).tolist()
        info[metric] = dict(delta=float(diffs.mean()), n=len(valid), groups=len(sizes), ci95=ci)
    return info
