"""Reports recomputed from compressed checkpoints; task-clustered, paired comparisons."""

from collections import Counter
import csv
from mechanisms.keys import key
from mechanisms.stats import read, write
from retention.report import Estimates
from .metrics import record, match
from .plan import primary, validate
from .storage import read_batch
from .support import overlap


def load(folder, hashes):
    meta = read(folder / "manifest.json")
    cfg = meta["settings"]
    if meta["hashes"] != hashes or (not cfg["audit"] and not meta["weights"]):
        raise ValueError("Use the producing revision and complete inference files")
    signatures, table = {}, {}
    reasons = Counter()
    for i in range(cfg["n"]):
        batch = read_batch(folder / f"{i:05d}.json.gz")
        validate(batch, i, cfg["study"], cfg["audit"])
        for entry in batch:
            k = (i, key(entry["meta"]))
            signatures[k] = entry["signature"]
            if not cfg["audit"]:
                table[k] = record(entry, meta)
                for x in entry["base"]:
                    reasons[x["reason"] + "/" + x["choice"]] += 1
    return meta, signatures, table, reasons


def quality(rows, part):
    main = [x for x in rows if primary(x)]
    rates = {}
    for schema in ("code", "flag"):
        group = [x for x in main if x["schema"] == schema]
        if not group:
            raise ValueError("Missing schema")
        rates[schema] = sum(x["eligible"] for x in group) / len(group)
        if part == "bridge":
            for cell in ("NF", "SF", "NN", "SN"):
                rates[schema + "_" + cell] = sum(
                    x.get(cell + "_candidate", 0) for x in group
                ) / len(group)
    return dict(
        pairs=len(main),
        rates=rates,
        native_ok=min(rates["code"], rates["flag"]) >= 0.95,
        top_ok=part == "bridge" and min(rates.values()) >= 0.95,
    )


def accumulate(est, z, part):
    i = z["family"]

    def add(name, value):
        est.add(i, name, value)

    pre = f"d{z['d']}/s{z['slot']}/"
    for k in ("eligible", "actual", "invalid", "other"):
        add(pre + k, z[k])
    if part == "natural" and z["eligible"]:
        for k in ("p_both", "f_both", "off", "C0", "mid", "C1"):
            add(pre + k, z[k])
        for k in ("maintained", "recovered", "lost", "transient", "absent", "acquired"):
            add(pre + "event/" + k, z["event"] == k)
        if z["p_both"]:
            add(pre + "P/actual", z["actual"])
        if z["off"]:
            add(pre + "off/actual", z["actual"])
    if not primary(z):
        return
    ids = {"family", "schema", "alt", "q", "v", "o", "slot", "d", "rank"}
    for name, value in z.items():
        if name in ids or not isinstance(value, (int, float)):
            continue
        add("main/" + name, value)
        if part == "bridge":
            if name in (
                "route_pref_total",
                "route_C_total",
                "fixed_gap_pref",
                "schedule_pref",
                "far_interaction_pref",
            ):
                add(z["schema"] + "/" + name, value)
                if z["eligible"]:
                    add(("changed/" if z["prefix_changed"] else "identical/") + name, value)
            continue
        if name.endswith("_net"):
            add(("harm/" if z["actual"] else "rescue/") + name, abs(value))
        if not z["eligible"]:
            continue
        if name.endswith(("_net", "_need_call", "_need_pref", "_need_C", "_need_top")) or name in (
            "actual",
            "far_dependency",
            "need_vs_attn",
            "need_vs_near",
        ):
            if z["off"]:
                add("off/" + name, value)
            if z["deep"]:
                add("deep/" + name, value)
            if z["p_both"]:
                add("P/" + name, value)
            add("event/" + z["event"] + "/" + name, value)


def matched(est, rows):
    output = []
    for rescue in (False, True):
        for caliper in (0.25, 0.5, 1.0):
            for a, b, gap in match(rows, rescue, caliper):
                target = "center_net" if rescue else "actual"
                pre = ("rescue" if rescue else "natural") + f"/{caliper}/"
                for k, v in (
                    ("gap", gap),
                    ("abs_gap", abs(gap)),
                    ("prior", a[target]),
                    ("absent", b[target]),
                    ("difference", a[target] - b[target]),
                ):
                    est.add(a["family"], pre + k, v)
                output.append(
                    dict(
                        family=a["family"],
                        purpose=pre,
                        prior=str(key(a)),
                        absent=str(key(b)),
                        gap=gap,
                        delta=a[target] - b[target],
                    )
                )
    return output


def csv_out(path, rows):
    names = sorted(set().union(*(x.keys() for x in rows)))
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=names)
        w.writeheader()
        w.writerows(rows)


def report(folder, hashes):
    meta, _, table, reasons = load(folder, hashes)
    cfg = meta["settings"]
    if cfg["audit"]:
        raise ValueError("Audit has no outcomes")
    part = cfg["study"]
    rows = list(table.values())
    q = quality(rows, part)
    est = Estimates(cfg["n"])
    for z in rows:
        accumulate(est, z, part)
    if part == "natural":
        csv_out(folder / "matches.csv", matched(est, rows))
        write(
            folder / "overlap.json",
            {
                name: overlap(rows, cfg["n"], rescue)
                for name, rescue in (("natural", False), ("rescue", True))
            },
        )
    csv_out(folder / "pairs.csv", rows)
    write(folder / "summary.json", dict(quality=q, diagnostics=reasons, metrics=est.finish()))
    print(folder, q)


def compare(left, right, out, hashes):
    a, ids, x, _ = load(left, hashes)
    b, other, y, _ = load(right, hashes)
    cfg = a["settings"]
    if ids != other or any(a[k] != b[k] for k in ("settings", "hf", "torch")):
        raise ValueError("Tasks, shared text, runtime or settings differ")
    if cfg["audit"]:
        print("Matched inputs", left, right, len(ids))
        return
    if sorted(a["weights"].values()) == sorted(b["weights"].values()):
        raise ValueError("Same weights")
    part = cfg["study"]
    est = Estimates(cfg["n"])
    for k, r in x.items():
        s = y[k]
        if not primary(r):
            continue
        i = r["family"]
        ok = r["eligible"] and s["eligible"]
        est.add(i, "common", ok)
        est.add(i, "actual", r["actual"] - s["actual"])
        if part == "natural":
            for name in ("center_net", "far_dependency", "far_replay", "all_dependency"):
                est.add(i, "itt/" + name, r[name] - s[name])
            if not ok:
                continue
            for group, cond in (
                ("P", r["p_both"] and s["p_both"]),
                ("off", r["off"] and s["off"]),
                ("deep", r["deep"] and s["deep"]),
            ):
                if cond:
                    for metric in ("actual", "far_need_call", "far_need_pref", "center_net"):
                        est.add(i, group + "/" + metric, r[metric] - s[metric])
                    if r["rank"] == s["rank"]:
                        est.add(i, group + "/rank_actual", r["actual"] - s["actual"])
                    if (
                        group == "off"
                        and r["side"] == s["side"]
                        and abs(r["mid"] - s["mid"]) <= 0.5
                    ):
                        est.add(i, "off/same_side_caliper_actual", r["actual"] - s["actual"])
        else:
            for metric in ("fixed_gap_pref", "NF_local_pref", "SF_local_pref"):
                est.add(i, metric, r[metric] - s[metric])
            if not ok:
                continue
            for metric in (
                "route_pref_total",
                "far_interaction_pref",
                "route_pref_prompt",
                "route_pref_prefix",
                "route_pref_donor",
                "schedule_pref",
            ):
                est.add(i, metric, r[metric] - s[metric])
    gates = [quality(t.values(), part) for t in (x, y)]
    metrics = est.finish()
    dest = out / "comparison" / left.name / (left.parent.name + "_minus_" + right.parent.name)
    dest.mkdir(parents=True, exist_ok=True)
    write(
        dest / "comparison.json",
        dict(
            left=a,
            right=b,
            quality=gates,
            coverage_ok=bool(
                all(z["native_ok"] for z in gates) and metrics["common"]["mean"] >= 0.95
            ),
            metrics=metrics,
        ),
    )
    print(dest, gates)
