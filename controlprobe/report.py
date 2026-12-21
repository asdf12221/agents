"""Raw checkpoint validation, paired cluster bootstrap and pre-registered screens."""

from collections import Counter
import numpy as np
from mechanisms.stats import read, write
from retention.report import Estimates
from recovery.storage import read_batch
from recovery.report import csv_out
from .design import CELLS, cell

BASIC = (
    "eligible",
    "treated",
    "invalid",
    "other",
    "actual",
    "B",
    "R",
    "absR",
    "C",
    "pref",
    "top",
    "both_late",
    "both_early",
)


def validate(batch, i, meta, study):
    seen = {}
    cfg = meta["settings"]
    for r in batch:
        m = r["meta"]
        key = cell(m)
        if (
            key in seen
            or m["family"] != i
            or m["d"] != 0
            or m["slot"] != 1
            or m["alt"] != i % 2
            or m["q"] != m["o"]
        ):
            raise ValueError("Bad assignment")
        seen[key] = r
        sig = r["signature"]
        if (
            len(sig) != (4 if cfg["study"] == "separate" else 2)
            or sig[0][1] != sig[1][1]
            or sig[0][3:] != sig[1][3:][::-1]
            or sig[0][0] != m["semantic"]
        ):
            raise ValueError("Bad semantic twin")
        if len(sig) == 4 and (
            sig[0][1] == sig[2][1] or set(sig[0][3:]) & set(sig[2][3:])
        ):
            raise ValueError("Donor overlap")
        if cfg["audit"]:
            continue
        b = r["base"]
        if len(b) != 2 or r["eligible"] != (
            all(t["ok"] for t in b) and b[0]["pre"] == b[1]["pre"]
        ):
            raise ValueError("Replay eligibility mismatch")
        if not all(t["semantic"] == u[0] for t, u in zip(b, sig)):
            raise ValueError("Wrong natural pair")
        fixed = (
            study.fixed_names(m["layout"])
            if hasattr(study, "fixed_names")
            else study.FIXED
        )
        if set(r["fixed"]) != set(fixed):
            raise ValueError("Missing fixed cell")
        for kind in ("arms", "fixed"):
            for ends in r[kind].values():
                if len(ends) != 2 or not all(
                    ("tokens" in t) == (kind == "arms") and "margin" in t for t in ends
                ):
                    raise ValueError("Bad endpoint")
        if cfg["study"] == "layout" and (
            len(r["trajectory"]) != 2
            or any(
                len(y) != 1 + 2 * len(meta["windows"]["all"]) for y in r["trajectory"]
            )
        ):
            raise ValueError("Layout trajectory")
    if set(seen) != {(loc, *k) for loc in study.LAYOUTS for k in CELLS}:
        raise ValueError("Incomplete crossed family")
    if cfg["audit"]:
        return
    for (locus, s, v, o), r in seen.items():
        treated = r["eligible"]
        if cfg["study"] == "separate":
            other = seen[locus, s, v, -o]
            ok = (
                treated
                and other["eligible"]
                and r["base"][0]["pre"] == other["base"][0]["pre"]
            )
            if ok != r["diag"]["aligned"] or (
                ok and len(r["geometry"]) != len(meta["windows"]["far"])
            ):
                raise ValueError("Order donor drift")
            treated = ok and r["diag"]["supported"]
        if set(r["arms"]) != (set(study.ARMS) if treated else set()):
            raise ValueError("Missing or unassigned edit")
        if cfg["study"] == "gain" and treated and len(r["refs"]) != 2:
            raise ValueError("Missing factual projection")


def load(folder, hashes, study, stages):
    meta = read(folder / "manifest.json")
    c = meta["settings"]
    if (
        meta["hashes"] != hashes
        or (c["n"], c["seed"]) != stages[c["stage"]]
        or not (c["audit"] or meta["weights"])
        or c["study"] != study.__name__.split(".")[-1]
    ):
        raise ValueError("Code, split or weights mismatch")
    ids, rows = {}, {}
    seen = set()
    reasons = Counter()
    for i in range(c["n"]):
        batch = read_batch(folder / f"{i:05d}.json.gz")
        validate(batch, i, meta, study)
        histories = {s[1] for r in batch for s in r["signature"]}
        if seen & histories:
            raise ValueError("History reused between tasks")
        seen.update(histories)
        for r in batch:
            ids[i, cell(r["meta"])] = r["signature"]
        if c["audit"]:
            continue
        table = {cell(r["meta"]): study.metrics(r) for r in batch}
        if hasattr(study, "combine"):
            study.combine(table)
        for k, z in table.items():
            rows[i, k] = z
        for r in batch:
            for t in r["base"]:
                reasons[t["reason"] + "/" + t["choice"]] += 1
    return meta, ids, rows, reasons


def add(est, z, group, fields=None):
    for k in z if fields is None else fields:
        if k not in (
            "family",
            "o",
            "v",
            "alt",
            "early_start",
            "late_start",
        ) and isinstance(z.get(k), (int, float)):
            est.add(z["family"], group + "/" + k, z[k])


def quality(rows, study):
    result = {}
    for loc in study.LAYOUTS:
        for schema in ("code", "flag"):
            cells = [z for z in rows if z["schema"] == schema and z["layout"] == loc]
            for name in ("eligible", "treated", "F_base_candidate", "coverage"):
                if name in cells[0] and (name != "treated" or study.ARMS):
                    result[loc + "/" + schema + "/" + name] = sum(
                        t[name] for t in cells
                    ) / len(cells)
    return result


def screens(est, metrics, meta, rates, study):
    c = meta["settings"]
    n = c["n"]
    w = np.random.default_rng(49031).multinomial(n, np.full(n, 1 / n), 5000)
    correction = getattr(study, "CORRECTION", 12)
    result = {}
    for k in study.PRIMARY:
        name = "wide/" + k
        item = metrics.get(name, {})
        ci = None
        if "ci95" in item:
            a, b = (w @ est.d[name]).T
            ci = np.quantile(
                a[b > 0] / b[b > 0], [0.025 / correction, 1 - 0.025 / correction]
            ).tolist()
        fixed = c["study"] == "layout" and k in ("fixed_shift", "content_specific")
        required = {
            x: v
            for x, v in rates.items()
            if x.startswith(("wide/", "back/"))
            and (
                x.endswith("/F_base_candidate")
                if fixed
                else not x.endswith("/F_base_candidate")
            )
        }
        valid = (
            c["stage"] == "validate"
            and meta["primary_model"]
            and item.get("families", 0) >= 32
            and bool(required)
            and min(required.values()) >= 0.95
            and ci is not None
        )
        for field, limit in getattr(study, "GUARDS", {}).items():
            val = metrics.get("wide/" + field, {}).get("mean")
            valid = valid and val is not None and val <= limit
        result[name] = dict(
            ci_familywise=ci,
            screen="not_evaluable"
            if not valid
            else "aligned"
            if ci[0] > 0
            else "opposite"
            if ci[1] < 0
            else "unresolved",
        )
    return result


def report(folder, hashes, study, stages):
    meta, _, rows, counts = load(folder, hashes, study, stages)
    c = meta["settings"]
    if c["audit"]:
        raise ValueError("Audit has no outcomes")
    est = Estimates(c["n"])
    for z in rows.values():
        loc = z["layout"]
        add(est, z, loc)
        add(est, z, loc + "_" + z["schema"], BASIC + study.FOCUS)
        if loc == "wide":
            add(est, z, "success" if z["actual"] else "failure", BASIC + study.FOCUS)
            if "base_lens" in z:
                add(
                    est,
                    z,
                    "mid_late"
                    if z["base_lens"] > 0
                    else "mid_early"
                    if z["base_lens"] < 0
                    else "mid_tie",
                    study.FOCUS,
                )
    rates = quality(rows.values(), study)
    metrics = est.finish()
    screen = screens(est, metrics, meta, rates, study)
    csv_out(folder / "pairs.csv", list(rows.values()))
    write(
        folder / "summary.json",
        dict(coverage=rates, diagnostics=counts, metrics=metrics, screen=screen),
    )
    print(folder, rates, screen, flush=True)


def compare(left, right, out, hashes, study, stages):
    a, ids, x, _ = load(left, hashes, study, stages)
    b, other, y, _ = load(right, hashes, study, stages)
    if ids != other or any(a[k] != b[k] for k in ("settings", "hf", "torch")):
        raise ValueError("Nonidentical tasks or runtime")
    c = a["settings"]
    if c["audit"]:
        print("Matched task signatures", len(ids), flush=True)
        return
    if sorted(a["weights"].values()) == sorted(b["weights"].values()):
        raise ValueError("Repeated model")
    est = Estimates(c["n"])
    for key, z in x.items():
        t = y[key]
        d = {k: z[k] - t[k] for k in set(BASIC + study.FOCUS) if k in z and k in t}
        d.update(
            family=z["family"],
            common=min(z["eligible"], t["eligible"]),
            both_edited=min(z["treated"], t["treated"]),
        )
        for field in ("coverage", "F_base_candidate"):
            if field in z:
                d["common_" + field] = min(z[field], t[field])
        add(est, d, z["layout"])
        add(est, d, z["layout"] + "_" + z["schema"])
    dest = (
        out
        / "comparison"
        / left.name
        / (left.parent.name + "_minus_" + right.parent.name)
    )
    dest.mkdir(parents=True, exist_ok=True)
    write(
        dest / "comparison.json",
        dict(
            left=a,
            right=b,
            metrics=est.finish(),
            quality=[quality(r.values(), study) for r in (x, y)],
        ),
    )
    print(dest, flush=True)
