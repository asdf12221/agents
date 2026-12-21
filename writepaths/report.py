"""All estimates are paired within a task. Confidence intervals condition on the frozen fit."""

from collections import Counter, defaultdict
from itertools import permutations, product
from math import factorial
from mechanisms.keys import key
from mechanisms.stats import read, write
from recovery.metrics import endpoint, outcome
from recovery.report import csv_out
from recovery.storage import read_batch
from retention.report import Estimates
from .plan import validate, MIN_TASKS, PATHS, BITS


def effects(values, names):
    """Shapley contributions to f(000)-f(111) and averaged second differences."""
    n = len(names)
    out = dict.fromkeys(names, 0.0)
    for order in permutations(range(n)):
        bits = ["0"] * n
        for j in order:
            before = values["".join(bits)]
            bits[j] = "1"
            out[names[j]] += (before - values["".join(bits)]) / factorial(n)
    for j in range(n):
        for k in range(j):
            v = sum(y * (1 if s[j] == s[k] else -1) for s, y in values.items())
            out[names[k] + "_x_" + names[j]] = v / (2 ** (n - 2))
    return out


def record_writes(row, z):
    base = row["base"]
    ok = row["eligible"]
    z.update(
        eligible=int(ok),
        actual=outcome(base),
        invalid=sum(x["choice"] == "invalid" for x in base) / 2,
        other=sum(x["choice"] == "other" for x in base) / 2,
    )
    for name in PATHS:
        z["itt_" + name] = outcome(row["arms"].get(name, base)) - z["actual"]
    z["itt_replay"] = z["itt_add000"] - z["itt_center"]
    if not ok:
        return
    for k in ("event", "mid", "off", "C0", "C1"):
        z[k] = row[k]
    arms = row["arms"]
    for name, ends in arms.items():
        z[name + "_call"] = outcome(ends)
        z[name + "_rescue"] = int(not z["actual"] and outcome(ends))
        z[name + "_harm"] = int(z["actual"] and not outcome(ends))
        z[name + "_invalid"] = sum(x["choice"] == "invalid" for x in ends) / 2
        z[name + "_other"] = sum(x["choice"] == "other" for x in ends) / 2
        for k, x in endpoint(ends).items():
            z[name + "_" + k] = x
        z[name + "_early"] = ends[0]["margin"]
        z[name + "_late"] = ends[1]["margin"]
    if "art_recovery" in arms:
        for label in ("art_recovery", "art_orth", "art_acquired"):
            z[label + "_blocked"] = int(
                not z["actual"] and z["center_call"] and not z[label + "_call"]
            )
            z[label + "_gained"] = int(
                not z["actual"] and not z["center_call"] and z[label + "_call"]
            )
            z[label + "_spoiled"] = int(
                z["actual"] and z["center_call"] and not z[label + "_call"]
            )
        z["extra_blocked"] = z["art_recovery_blocked"] - z["art_orth_blocked"]
        z["extra_spoiled"] = z["art_recovery_spoiled"] - z["art_orth_spoiled"]
    for field in ("call", "C", "pref", "top", "B", "absR", "early", "late"):

        def get(k):
            return z[k + "_" + field]

        suffix = "" if field == "call" else "_" + field
        cube = {b: get("add" + b) for b in BITS}
        z["replay_gain" + suffix] = cube["000"] - cube["111"]
        for k, x in effects(cube, ["near_attn", "near_mlp", "far_attn"]).items():
            z[k + suffix] = x
        z["joint3" + suffix] = sum((-1) ** b.count("1") * v for b, v in cube.items())
        z["near_feedback" + suffix] = get("lock_near") - cube["101"]
        z["far_feedback" + suffix] = get("lock_far") - get("no_far")
        if "natural_recovery" in arms:
            for k, a, b in (
                ("natural_drop", "nat_orth", "nat_recovery"),
                ("edit_drop", "art_orth", "art_recovery"),
                ("nat_fixed", "natural_orth", "natural_recovery"),
                ("edit_fixed", "remove_orth", "remove_recovery"),
                ("kept_gain", "keep_recovery", "keep_orth"),
                ("live_drop", "live_orth", "live_remove"),
                ("natural_specific", "nat_acquired", "nat_recovery"),
                ("edit_specific", "art_acquired", "art_recovery"),
                ("natural_random", "nat_random", "nat_recovery"),
                ("edit_random", "art_random", "art_recovery"),
                ("nat_raw_drop", "lock", "nat_raw"),
                ("art_raw_drop", "center", "art_raw"),
                ("nat_loss", "lock", "nat_recovery"),
                ("art_loss", "center", "art_recovery"),
                ("total_natural", "lock", "erase"),
                ("total_edit", "add000", "lock"),
            ):
                z[k + suffix] = get(a) - get(b)
    details = sum(row["projection"], [])
    if details:
        for label in ("nat", "art"):
            x, y = [
                sum((u["dose"] for u in arms[label + "_" + k]), [])
                for k in ("recovery", "orth")
            ]
            z["mismatch_" + label] = sum(abs(a - b) for a, b in zip(x, y)) / max(
                sum(x), sum(y), 1e-12
            )
        for space in ("recovery", "random", "acquired", "raw"):
            for label, base in (("nat", "natural"), ("edit", "edit")):
                num = sum(r[space + "_" + label] ** 2 for r in details)
                den = sum(r[base] ** 2 for r in details)
                if den > 0:
                    z["energy_" + space + "_" + label] = num / den
        for k in details[0]:
            z["dose_" + k] = sum(r[k] for r in details) / len(details)
        for tag, u, v in (
            ("natural", "natural_recovery", "natural_orth"),
            ("edit", "remove_recovery", "remove_orth"),
        ):
            a, b = [sum(r["realized_" + t] for r in details) for t in (u, v)]
            z["imbalance_" + tag] = abs(a - b) / max(a, b, 1e-12)


def record_reversal(row, z):
    for label, cell in row["cells"].items():
        prefix = label + "_"
        e = {k: endpoint(v) for k, v in cell.items()}
        for arm, x in e.items():
            for field, y in x.items():
                z[prefix + arm + "_" + field] = y
        for field in ("pref", "C", "top", "B", "absR"):
            suffix = "" if field == "pref" else "_" + field
            f = {k: x[field] for k, x in e.items()}
            for bits in ("000", "111"):
                z[prefix + "net" + bits + suffix] = f["route" + bits] - f["base"]
            gap = f["route000"] - f["route111"]
            z[prefix + "gap" + suffix] = gap
            z[prefix + "amplify" + suffix] = gap - f["lock000"] + f["lock111"]
            z[prefix + "common" + suffix] = f["zeroN"] - f["zeroS"]
            for arm, names in (
                ("route", ["sign", "allocation", "dose"]),
                ("vec", ["direction", "norm"]),
            ):
                cells = {k[len(arm) :]: v for k, v in f.items() if k.startswith(arm)}
                for k, v in effects(cells, names).items():
                    z[prefix + k + suffix] = v
            locked = effects(
                {b: f["lock" + b] for b in BITS}, ["sign", "allocation", "dose"]
            )
            for k, v in locked.items():
                z[prefix + "amplify_" + k + suffix] = z[prefix + k + suffix] - v
            z[prefix + "direction_minus_norm" + suffix] = (
                z[prefix + "direction" + suffix] - z[prefix + "norm" + suffix]
            )
            z[prefix + "joint3" + suffix] = sum(
                (-1) ** b.count("1") * f["route" + b] for b in BITS
            )
        logs = row["diagnostics"][label]
        for k in logs[0]:
            vs = sum((r[k] for r in logs), [])
            z[prefix + "diag_" + k] = sum(vs) / len(vs)
    for suffix in ("", "_C", "_top"):
        z["protocol" + suffix] = z["N_net000" + suffix] - z["S_net111" + suffix]
    n, s = row["correction"]
    pairs = [(a, b) for left, right in zip(n, s) for a, b in zip(left, right)]
    z["opposite"] = sum(a * b < 0 for a, b in pairs) / len(pairs)
    z["zero"] = sum(a * b == 0 for a, b in pairs) / len(pairs)
    z["clipped"] = sum(abs(a) == 2 or abs(b) == 2 for a, b in pairs) / len(pairs)


def flatten(row, study):
    z = {
        k: row["meta"][k]
        for k in ("family", "schema", "v", "o", "alt", "history", "gold", "foil")
    }
    (record_writes if study == "writes" else record_reversal)(row, z)
    return z


def load(folder, hashes):
    from design import file_hash

    meta = read(folder / "manifest.json")
    cfg = meta["settings"]
    if meta["hashes"] != hashes or not (meta["weights"] or cfg["audit"]):
        raise ValueError("Incomplete manifest or code drift")
    fit = {}
    ids, rows = {}, {}
    reasons = Counter()
    seen = set()
    for discovery in [True, False] if cfg["study"] == "writes" else [False]:
        if discovery and not cfg["audit"]:
            fit = read(folder / "fit.json")
            if fit["sha256"] != file_hash(folder / "basis.npz"):
                raise ValueError("Fitted directions changed")
        for i in range(cfg["train"] if discovery else cfg["n"]):
            root = folder / "discovery" if discovery else folder
            f = root / f"{i:05d}.json.gz"
            batch = read_batch(f)
            validate(
                batch,
                i,
                cfg["study"],
                discovery or cfg["audit"],
                fit.get("available", False),
            )
            histories = {r["meta"]["history"] for r in batch}
            if histories & seen:
                raise ValueError("Repeated history")
            seen.update(histories)
            if discovery and fit and fit["sources"][i] != file_hash(f):
                raise ValueError("Discovery records changed")
            for row in batch:
                k = (discovery, i, key(row["meta"]))
                ids[k] = row["signature"]
                if discovery or cfg["audit"]:
                    continue
                rows[k] = flatten(row, cfg["study"])
                for r in row.get("base", []):
                    reasons[r["reason"] + "/" + r["choice"]] += 1
    return meta, fit, ids, rows, reasons


def valid(z):
    if "eligible" in z:
        return z["eligible"]
    return min(z[x + "_base_candidate"] for x in ("N", "S"))


def coverage(rows):
    out = {}
    for schema in ("code", "flag"):
        group = [z for z in rows if z["schema"] == schema]
        out[schema] = sum(valid(z) for z in group) / len(group)
    return out


W = (
    "extra_blocked",
    "extra_spoiled",
    "energy_recovery_nat",
    "energy_recovery_edit",
    "energy_acquired_nat",
    "energy_acquired_edit",
    "energy_random_nat",
    "energy_random_edit",
    "dose_cos",
    "center_rescue",
    "center_harm",
    "art_recovery_blocked",
    "art_orth_blocked",
    "art_recovery_gained",
    "art_orth_gained",
    "mismatch_nat",
    "mismatch_art",
    "nat_fixed",
    "edit_fixed",
    "nat_raw_drop",
    "art_raw_drop",
    "nat_loss",
    "art_loss",
    "natural_drop",
    "edit_drop",
    "kept_gain",
    "live_drop",
    "natural_specific",
    "edit_specific",
    "natural_random",
    "edit_random",
    "total_natural",
    "total_edit",
    "replay_gain",
    "near_attn",
    "near_mlp",
    "far_attn",
    "near_feedback",
    "far_feedback",
)
R = ("protocol", "N_net000", "S_net111", "S_net000", "N_net111") + tuple(
    c + "_" + k
    for c, k in product(
        "NS",
        (
            "gap",
            "amplify",
            "sign",
            "allocation",
            "dose",
            "direction",
            "norm",
            "common",
            "direction_minus_norm",
            "amplify_sign",
            "amplify_allocation",
            "amplify_dose",
        ),
    )
)


def targets(cfg):
    return [
        k + suffix
        for k, suffix in product(
            W if cfg["study"] == "writes" else R, ("", "_C", "_pref", "_top")
        )
    ]


def specificity(rows, est):
    """Within-task descriptive sensitivity, conditioned on untreated endpoint."""
    pools = defaultdict(list)
    for z in rows:
        if "natural_drop" in z and z["actual"] and z["C1"] > 0:
            pools[z["family"], z["schema"]].append(z)
    matches = []
    for (i, schema), pool in pools.items():
        for control in ("acquired", "maintained"):
            candidates = sorted(
                (abs(a["C1"] - b["C1"]), j, k)
                for j, a in enumerate(pool)
                if a["off"]
                for k, b in enumerate(pool)
                if b["event"] == control
            )
            used = set()
            for gap, j, k in candidates:
                if gap > 0.5 or j in used or k in used:
                    continue
                used.update((j, k))
                a, b = pool[j], pool[k]
                pre = "matched_" + control + "/"
                record = dict(
                    family=i,
                    schema=schema,
                    control=control,
                    gap=gap,
                    recovery_key=[a[t] for t in ("alt", "v", "o")],
                    control_key=[b[t] for t in ("alt", "v", "o")],
                )
                for name in (
                    "natural_drop",
                    "edit_drop",
                    "natural_specific",
                    "edit_specific",
                    "natural_drop_C",
                    "edit_drop_C",
                ):
                    record[name] = a[name] - b[name]
                    est.add(i, pre + name, record[name])
                matches.append(record)
    return matches


def report(folder, hashes):
    meta, fit, _, rows, reasons = load(folder, hashes)
    cfg = meta["settings"]
    if cfg["audit"]:
        raise ValueError("No outcomes in audit")
    est = Estimates(cfg["n"])
    keys = targets(cfg)
    for z in rows.values():
        i = z["family"]
        groups = [z["schema"]]
        if z.get("eligible"):
            groups.append(z["event"])
            if z["off"]:
                groups.append("off")
                groups.append("off_success" if z["actual"] else "off_failure")
            if z["actual"]:
                groups.append("success_" + z["event"])
            else:
                groups.append("baseline_failure")
        for k, x in z.items():
            if k not in ("family", "v", "o", "alt") and isinstance(x, (float, int)):
                est.add(i, "all/" + k, x)
        for k in keys:
            if k in z:
                for g in groups:
                    est.add(i, g + "/" + k, z[k])
    if cfg["study"] == "writes":
        write(folder / "matched.json", specificity(rows.values(), est))
    metrics = est.finish()
    rates = coverage(rows.values())
    screen = {}
    for k in ("off/natural_drop", "off/edit_drop", "all/itt_replay", "all/S_direction"):
        item = metrics.get(k, {})
        label = {"off/natural_drop": "nat", "off/edit_drop": "art"}.get(k)
        balanced = (
            not label or metrics.get("off/mismatch_" + label, {}).get("mean", 1) <= 0.1
        )
        ready = (
            cfg["stage"] == "validate"
            and balanced
            and min(rates.values()) >= 0.95
            and item.get("families", 0) >= MIN_TASKS
            and "ci98_75" in item
        )
        screen[k] = (
            "positive"
            if ready and item["ci98_75"][0] > 0
            else "inconclusive"
            if ready
            else "not_evaluable"
        )
    csv_out(folder / "pairs.csv", list(rows.values()))
    write(
        folder / "summary.json",
        dict(
            coverage=rates, fit=fit, diagnostics=reasons, screen=screen, metrics=metrics
        ),
    )
    print(folder, rates, screen)


def compare(left, right, out, hashes):
    a, fa, ids, x, _ = load(left, hashes)
    b, fb, other, y, _ = load(right, hashes)
    if ids != other or any(a[k] != b[k] for k in ("settings", "torch", "hf")):
        raise ValueError("Unmatched task, history, text, settings or runtime")
    cfg = a["settings"]
    if cfg["audit"]:
        print("Matched", left, right, len(ids))
        return
    if sorted(a["weights"].values()) == sorted(b["weights"].values()):
        raise ValueError("Identical weights")
    est = Estimates(cfg["n"])
    keys = targets(cfg) + ["actual", "itt_center", "itt_add000", "itt_replay"]
    for k, z in x.items():
        t = y[k]
        i = z["family"]
        common = min(valid(z), valid(t))
        est.add(i, "common/" + z["schema"], common)
        for name in keys:
            if name in z and name in t:
                diff = z[name] - t[name]
                est.add(i, "paired/" + name, diff)
                if common:
                    est.add(i, "covered/" + name, diff)
                if z.get("off") and t.get("off"):
                    est.add(i, "both_off/" + name, diff)
    dest = (
        out
        / "comparison"
        / left.name
        / (left.parent.name + "_minus_" + right.parent.name)
    )
    dest.mkdir(parents=True, exist_ok=True)
    metrics = est.finish()
    ok = min(metrics["common/" + k]["mean"] for k in ("flag", "code")) >= 0.95
    write(
        dest / "comparison.json",
        dict(left=a, right=b, fits=[fa, fb], coverage_ok=ok, metrics=metrics),
    )
    print(dest, "coverage", ok)
