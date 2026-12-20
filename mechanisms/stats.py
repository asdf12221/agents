"""Task-first estimates and matched cross-model comparisons. Only NumPy required."""

import csv
import json
import zipfile
import numpy as np
from dynamics.report import summarize as old_summary
from .keys import check, key, pairs
from .holdout import heldout

PRIMARY = {
    "track": "d0/natural/slot_change",
    "bridge": "d0/source_block",
    "joint": "d0/attenuation_vs_other",
}
STATES = ("both", "late", "early", "reverse", "tie")


def state(a, b):
    if min(a, b) > 0:
        return "both"
    if a < 0 < b:
        return "late"
    if a > 0 > b:
        return "early"
    if max(a, b) < 0:
        return "reverse"
    return "tie"


def average(xs):
    vals = list(xs)
    if not vals:
        raise ValueError("Empty cell")
    return float(np.mean(vals))


def add(out, pre, k, v):
    out[pre + "/" + k] = float(v)


def tracks(rows, p, out):
    for d in (0, 3):
        for s in (1, 2):
            diffs = {}
            for schema in ("code", "flag"):
                pre = f"d{d}/s{s}/{schema}"
                group = [r for r in rows if (r["d"], r["slot"], r["schema"]) == (d, s, schema)]
                ab = list(pairs(group))
                valid = [(a, b) for a, b in ab if a["ok"] and b["ok"]]
                same = [
                    (a, b)
                    for a, b in valid
                    if a["tokens"][: a["before"]] == b["tokens"][: b["before"]]
                ]
                add(out, pre, "pair_coverage", len(valid) / len(ab))
                add(out, pre, "same_prefix", len(same) / len(ab))
                add(out, pre, "fixed_match", average(r["match"] for r in group))
                add(
                    out,
                    pre,
                    "actual_both",
                    average(a["choice"] == b["choice"] == "correct" for a, b in ab),
                )
                add(
                    out,
                    pre,
                    "actual_late",
                    average((a["choice"], b["choice"]) == ("foil", "correct") for a, b in ab),
                )
                for typ, sub in (
                    ("natural", valid),
                    ("same", same),
                    ("fixed", valid),
                    ("legacy", valid),
                    ("fixed_all", ab),
                ):
                    if not sub:
                        continue
                    field = (
                        "fixed"
                        if typ.startswith("fixed")
                        else ("legacy" if typ == "legacy" else "natural")
                    )
                    path = pre + "/" + typ
                    x, y = np.array([[a[field], b[field]] for a, b in sub]).transpose(1, 0, 2)
                    good = np.minimum(x, y) > 0
                    b = (x + y) / 2
                    r = (y - x) / 2
                    for j in range(len(b[0])):
                        for k, val in (("B", b), ("R", r), ("C", np.minimum(x, y)), ("both", good)):
                            add(out, path, f"L{j}/{k}", val[:, j].mean())
                    start = [state(a, b) for a, b in zip(x[:, p], y[:, p])]
                    end = [state(a, b) for a, b in zip(x[:, -1], y[:, -1])]
                    for source in STATES:
                        for dest in STATES:
                            add(
                                out,
                                path,
                                source + "_to_" + dest,
                                average(u == source and v == dest for u, v in zip(start, end)),
                            )
                    change = float(good[:, -1].mean() - good[:, p].mean())
                    add(out, path, "change", change)
                    add(out, path, "loss", np.mean(good[:, p] & ~good[:, -1]))
                    add(out, path, "gain", np.mean(~good[:, p] & good[:, -1]))
                    add(
                        out,
                        path,
                        "disagree",
                        average(
                            bool(flag) != (a["choice"] == z["choice"] == "correct")
                            for flag, (a, z) in zip(good[:, -1], sub)
                        ),
                    )
                    diffs[schema, typ] = change
            for typ in ("fixed", "fixed_all", "natural", "same", "legacy"):
                if all((order, typ) in diffs for order in ("code", "flag")):
                    out[f"d{d}/s{s}/{typ}/change"] = 0.5 * (diffs["code", typ] + diffs["flag", typ])
                    out[f"d{d}/s{s}/{typ}/schema_effect"] = diffs["code", typ] - diffs["flag", typ]
        for typ in ("fixed", "fixed_all", "natural", "same", "legacy"):
            names = [f"d{d}/s{s}/{typ}/change" for s in (1, 2)]
            if all(k in out for k in names):
                out[f"d{d}/{typ}/slot_change"] = out[names[0]] - out[names[1]]
        if f"d{d}/natural/slot_change" in out:
            out[f"d{d}/prefix_bias"] = (
                out[f"d{d}/fixed/slot_change"] - out[f"d{d}/natural/slot_change"]
            )


def effects(r, p, part, doses):
    arms = r["arms"]
    base = r["choice"] == "correct"
    result = {}
    for name, v in arms.items():
        correct = v["choice"] == "correct"
        for k, x in dict(
            rescue=correct and not base,
            damage=base and not correct,
            invalid=v["choice"] == "invalid",
            other=v["choice"] == "other",
            kl=v["kl"],
            shift=v["shift"],
        ).items():
            result["arm/" + name + "/" + k] = float(x)
    for metric in ("shift", "correct"):

        def value(k):
            v = arms[k]
            return v["shift"] if metric == "shift" else float(v["choice"] == "correct") - base

        if part == "bridge":
            for j, label in (
                (p - 1, "pre"),
                (p, "post"),
                ("hold" + str(p), "hold"),
                ("hold" + str(p + 1), "late_hold"),
            ):
                for axis, k in enumerate(("source", "digit", "position")):
                    result[f"{metric}/{label}/{k}"] = average(
                        (1 if tag[axis] == "+" else -1) * value(f"{j}/{tag}") for tag in r["donors"]
                    )
            for k in ("source", "digit", "position"):
                result[f"{metric}/{k}_block"] = (
                    result[f"{metric}/pre/{k}"] - result[f"{metric}/hold/{k}"]
                )
                result[f"{metric}/{k}_specific"] = (
                    result[f"{metric}/late_hold/{k}"] - result[f"{metric}/hold/{k}"]
                )
            result[f"{metric}/conversion"] = (
                result[f"{metric}/pre/source"] - result[f"{metric}/post/source"]
            ) + (result[f"{metric}/post/digit"] - result[f"{metric}/pre/digit"])
            result[f"{metric}/selectivity"] = (
                result[f"{metric}/source_block"] - result[f"{metric}/digit_block"]
            )
        else:
            for dose in doses:
                path = f"{metric}/{dose}"
                for arm in ("target", "other", "random"):

                    def y(a, b):
                        return value(f"{dose}/{arm}/{a},{b}")

                    first = (y(1, 0) - y(-1, 0)) / 2
                    second = (y(0, 1) - y(0, -1)) / 2
                    joint = (y(1, 1) - y(-1, -1)) / 2
                    result[f"{path}/{arm}/P"] = first
                    result[f"{path}/{arm}/Q"] = second
                    result[f"{path}/{arm}/joint"] = joint
                    held = (value(f"{dose}/{arm}/clamp1") - value(f"{dose}/{arm}/clamp-1")) / 2
                    result[f"{path}/{arm}/held_minus_free"] = held - first
                    result[f"{path}/{arm}/nonadditive"] = joint - first - second
                    result[f"{path}/{arm}/mixed"] = (y(1, 1) + y(-1, -1) - y(1, -1) - y(-1, 1)) / 4
                    for sign in (1, -1):
                        result[f"{path}/{arm}/excess{sign}"] = (
                            y(sign, sign) - y(sign, 0) - y(0, sign)
                        )
                for control in ("other", "random"):
                    result[f"{path}/attenuation_vs_{control}"] = (
                        result[f"{path}/target/held_minus_free"]
                        - result[f"{path}/{control}/held_minus_free"]
                    )
                    result[f"{path}/target_minus_{control}"] = (
                        result[f"{path}/target/nonadditive"]
                        - result[f"{path}/{control}/nonadditive"]
                    )
    return result


def family(rows, meta):
    cfg = meta["settings"]
    part = cfg["part"]
    p = meta["pivot"]
    out = dict(
        coverage=average(r["ok"] for r in rows),
        drift=average(r["reason"] == "replay_drift" for r in rows),
    )
    for k in ("correct", "foil", "invalid", "other"):
        out["base/" + k] = average(r["choice"] == k for r in rows)
    if part == "track":
        tracks(rows, p, out)
    else:
        for d in (0, 3):
            cells = [r for r in rows if r["d"] == d]
            vals = [effects(r, p, part, cfg["doses"]) if r["ok"] else {} for r in cells]
            # Missing replays count as abstentions (zero change); flag the endpoint below.
            for k in sorted(set().union(*(v.keys() for v in vals))):
                out[f"d{d}/" + k] = average(v.get(k, 0) for v in vals)
                if not k.startswith("arm/"):
                    for s in (1, 2):
                        out[f"d{d}/s{s}/" + k] = average(
                            v.get(k, 0) for r, v in zip(cells, vals) if r["slot"] == s
                        )
            suffix = "source_block" if part == "bridge" else "attenuation_vs_other"
            mid = "" if part == "bridge" else str(cfg["doses"][0]) + "/"
            if vals and f"d{d}/shift/{mid}{suffix}" in out:
                out[f"d{d}/{suffix}"] = out[f"d{d}/shift/{mid}{suffix}"]
    if part == "track":
        for d in (0, 3):
            if f"d{d}/legacy/slot_change" in out:
                out[f"d{d}/execution_bias"] = (
                    out[f"d{d}/legacy/slot_change"] - out[f"d{d}/fixed/slot_change"]
                )
    return out


def interval(x):
    x = np.asarray(x, float)
    n = len(x)
    ret = dict(
        mean=float(x.mean()), families=n, positive=int((x > 0).sum()), negative=int((x < 0).sum())
    )
    if n > 1:
        draws = np.random.default_rng(49031).multinomial(n, np.full(n, 1 / n), size=5000) @ x / n
        ret["ci95"] = np.quantile(draws, [0.025, 0.975]).tolist()
        ret["ci98_75"] = np.quantile(draws, [0.00625, 0.99375]).tolist()
    return ret


def assess(meta, items, rows):
    cfg = meta["settings"]
    keyname = PRIMARY[cfg["part"]]
    why = []
    if cfg["audit"] or cfg["stage"] == "smoke":
        why.append("Engineering check only")
    if items:
        if len(items) < 8:
            why.append("Too few families")
        if any(keyname not in x for x in items):
            why.append("Missing primary cell")
        for d, s in ((0, 1), (0, 2), (3, 1), (3, 2)):
            group = [r for r in rows if r["d"] == d and r["slot"] == s]
            valid = average(r["ok"] for r in group)
            if valid < 0.95:
                why.append(f"d{d} s{s} coverage {valid:.4f}")
        if cfg["part"] == "track" and any(not x.get("coverage", 0) for x in items):
            why.append("Missing natural traces")
    return why


def table(path, items):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["family"] + sorted(set().union(*(x.keys() for x in items)))
        )
        w.writeheader()
        w.writerows(dict(family=i, **r) for i, r in enumerate(items))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, allow_nan=False, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def load(folder, hashes):
    meta = read(folder / "manifest.json")
    if meta["hashes"] != hashes:
        raise ValueError("Code changed, use producing revision")
    cfg = meta["settings"]
    rows = []
    items = []
    files = ["manifest.json"]
    for i in range(cfg["n"]):
        name = f"{i:05d}.json"
        group = read(folder / name)
        check(group, i, cfg["part"])
        files.append(name)
        rows.append(group)
        if not cfg["audit"]:
            if cfg["part"] != "track":
                total = 34 if cfg["part"] == "bridge" else 1 + 30 * len(cfg["doses"])
                if any(r["ok"] and len(r["arms"]) != total for r in group):
                    raise ValueError("Incomplete intervention grid")
            items.append(family(group, meta))
    warnings = assess(meta, items, [r for group in rows for r in group])
    return meta, rows, items, files, warnings


def transitions(rows, p):
    for group in rows:
        for a, b in pairs(group):
            row = {k: a[k] for k in ("family", "schema", "slot", "alt", "d", "v", "o", "history")}
            row.update(
                early_sha=a["prompt_sha"],
                late_sha=b["prompt_sha"],
                eligible=a["ok"] and b["ok"],
                early_choice=a["choice"],
                late_choice=b["choice"],
            )
            for prefix in ("natural", "fixed", "legacy"):
                for layer in (p, -1):
                    row[f"{prefix}_{'P' if layer == p else 'F'}"] = (
                        state(a[prefix][layer], b[prefix][layer])
                        if prefix != "natural" or row["eligible"]
                        else "missing"
                    )
            yield row


def report(folder, hashes):
    meta, rows, items, files, warnings = load(folder, hashes)
    cfg = meta["settings"]
    name = PRIMARY[cfg["part"]]
    result = dict(endpoint=name, warnings=warnings, primary=None, rows=sum(map(len, rows)))
    if items:
        if cfg["part"] == "track":
            with (folder / "pairs.csv").open("w", encoding="utf8", newline="") as f:
                records = list(transitions(rows, meta["pivot"]))
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
            files.append("pairs.csv")
            predictions = heldout(rows, items, meta["pivot"])
            if predictions:
                write(folder / "heldout.json", predictions)
                files.append("heldout.json")
        table(folder / "families.csv", items)
        result["estimates"] = old_summary(items)
        if not warnings:
            result["primary"] = interval([r[name] for r in items])
        files.append("families.csv")
    print(folder, {k: v for k, v in result.items() if k != "estimates"}, flush=True)
    write(folder / "summary.json", result)
    files.append("summary.json")
    with zipfile.ZipFile(folder.with_suffix(".zip"), "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in files:
            z.write(folder / name, arcname=cfg["part"] + "/" + name)


def compare(left, right, out, hashes):
    a, x, u, _, wa = load(left, hashes)
    b, y, v, _, wb = load(right, hashes)
    cfg = a["settings"]
    for field in ("part", "stage", "seed", "style", "gap", "n", "limit", "doses", "audit"):
        if cfg[field] != b["settings"][field]:
            raise ValueError("Different " + field)
    if cfg["audit"] or a["weights"] == b["weights"]:
        raise ValueError("Need two measured, distinct checkpoints")
    if a["arch"] != b["arch"] and cfg["style"] != "plain":
        raise ValueError("Use identical plain serialization for different architectures")
    part = cfg["part"]
    name = PRIMARY[part]
    paired = []
    warnings = wa + wb
    for i, (xx, yy) in enumerate(zip(x, y)):
        r1 = {key(r): r for r in xx}
        r2 = {key(r): r for r in yy}
        if r1.keys() != r2.keys() or any(r1[k]["semantic"] != r2[k]["semantic"] for k in r1):
            raise ValueError("Different semantic stimuli")
        if a["vocab"] == b["vocab"] and any(r1[k]["prompt_sha"] != r2[k]["prompt_sha"] for k in r1):
            raise ValueError("Token drift with same vocabulary")
        vals = {
            k: u[i][k] - v[i][k]
            for k in u[i].keys() & v[i].keys()
            if not k.startswith("d0/arm/") and not k.startswith("d3/arm/") and "/L" not in k
        }
        for k in r1:
            r1[k]["ok"] = r2[k]["ok"] = r1[k]["ok"] and r2[k]["ok"]
        vals["shared_coverage"] = average(t["ok"] for t in xx)
        if part == "track":
            fx, fy = family(xx, a), family(yy, b)
            if name in fx and name in fy:
                vals["shared"] = fx[name] - fy[name]
            else:
                warnings.append(f"Missing shared pairs in task {i}")
        paired.append(vals)
    if part == "track":
        # Fit both secondary readouts on matching valid prompts only.
        left_metrics = [{} for _ in x]
        right_metrics = [{} for _ in y]
        heldout(x, left_metrics, a["pivot"])
        heldout(y, right_metrics, b["pivot"])
        for i, (lhs, r) in enumerate(zip(left_metrics, right_metrics)):
            paired[i].update({k: lhs[k] - r[k] for k in lhs.keys() & r.keys()})
    if average(t["shared_coverage"] for t in paired) < 0.95:
        warnings.append("Insufficient common coverage")
    result = dict(
        left=str(left),
        right=str(right),
        architecture=[a["arch"], b["arch"]],
        warnings=warnings,
        endpoint=name,
        estimates=old_summary(paired),
        primary=None,
    )
    if not warnings:
        result["primary"] = interval([r["shared" if part == "track" else name] for r in paired])
    out.mkdir(exist_ok=True, parents=True)
    write(out / (part + ".json"), result)
    table(out / (part + ".csv"), paired)
    print(part, result["primary"], warnings)
