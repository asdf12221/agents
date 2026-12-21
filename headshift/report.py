"""Evaluate each permutation relative to its own unshifted policy and untreated base."""

from mechanisms.keys import key
from mechanisms.stats import read, write
from recovery.plan import expected
from recovery.storage import read_batch
from recovery.metrics import endpoint, outcome
from recovery.report import csv_out
from retention.report import Estimates
from .edit import NATIVE, ARMS, RANDOM, STAGES


def validate(batch, i, meta):
    cfg = meta["settings"]
    if len(batch) != 8 or {key(x["meta"]) for x in batch} != expected(i, "bridge"):
        raise ValueError("Incomplete assignment")
    for row in batch:
        if row["meta"]["family"] != i or len(row["signature"]) != 2:
            raise ValueError("Bad identity")
        if cfg["audit"]:
            continue
        if ("native" in row) != row["eligible"]:
            raise ValueError("Eligibility drift")
        b = row["base"]
        if len(b) != 2 or row["eligible"] != (
            all(x["ok"] for x in b) and b[0]["pre"] == b[1]["pre"]
        ):
            raise ValueError("Bad alignment")
        for t in ("N", "S", "native"):
            if t == "native" and not row["eligible"]:
                continue
            table = row[t]["arms"]
            if set(table) != set(NATIVE if t == "native" else ARMS):
                raise ValueError("Missing permutation")
            for name, ends in table.items():
                if len(ends) != 2 or any(
                    ("tokens" in u) != (t == "native") or "margin" not in u
                    for u in ends
                ):
                    raise ValueError("Bad endpoint")
                if name != "base" and any(
                    len(x["realized"]) != meta["layers"] - meta["pivot"] - 1
                    for x in ends
                ):
                    raise ValueError("Missing layer dose")


def flatten(row):
    z = {
        k: row["meta"][k]
        for k in ("family", "schema", "v", "o", "alt", "history", "gold", "foil")
    }
    z.update(
        eligible=int(row["eligible"]),
        actual=outcome(row["base"]),
        invalid=sum(u["choice"] == "invalid" for u in row["base"]) / 2,
    )
    for t in ("N", "S", "native"):
        full = t == "native"
        if full and not z["eligible"]:
            for name in NATIVE:
                z[t + "_" + name + "_net"] = 0
                z[t + "_" + name + "_gain"] = 0
            continue
        arms = row[t]["arms"]

        def score(name):
            return outcome(arms[name]) if full else endpoint(arms[name])["pref"]

        base, local = score("base"), score("local")
        z[t + "_reconstruction"] = max(max(x["reconstruction"]) for x in arms["local"])
        for name, ends in arms.items():
            k = t + "_" + name + "_"
            for j, v in endpoint(ends).items():
                z[k + j] = v
            z[k + "net"] = score(name) - base
            z[k + "gain"] = score(name) - local
            z[k + "rescue"] = int(score(name) > base)
            z[k + "harm"] = int(score(name) < base)
            if full:
                z[k + "call"] = score(name)
                for label in ("other", "invalid"):
                    z[k + label] = sum(u["choice"] == label for u in ends) / 2
            if name == "base":
                continue
            z[k + "supported"] = int(all(x.get("valid", True) for x in ends))
            for tag in ("dose", "realized"):
                a, b = [sum([u[tag] for u in arms[n]], []) for n in (name, "local")]
                z[k + tag] = sum(a) / len(a)
                z[k + tag + "_gap"] = sum(abs(x - y) for x, y in zip(a, b)) / max(
                    sum(a), sum(b), 1e-12
                )
        z[t + "_within_minus_across"] = score("within") - score("across")
        z[t + "_plus_minus_reverse"] = score("plus") - score("minus")
        if not full:
            for prefix in ("", "match_"):
                avg = sum(score(prefix + n) for n in RANDOM) / len(RANDOM)
                z[t + "_" + prefix + "plus_minus_random"] = score(prefix + "plus") - avg
                z[t + "_" + prefix + "random_gain"] = avg - local
                z[t + "_" + prefix + "gqa"] = score(prefix + "within") - score(
                    prefix + "across"
                )
    return z


def load(folder, hashes):
    meta = read(folder / "manifest.json")
    cfg = meta["settings"]
    if (
        meta["hashes"] != hashes
        or not (meta["weights"] or cfg["audit"])
        or (cfg["n"], cfg["seed"]) != STAGES[cfg["stage"]]
    ):
        raise ValueError("Implementation, model or stage mismatch")
    ids, rows = {}, {}
    seen = set()
    for i in range(cfg["n"]):
        batch = read_batch(folder / f"{i:05d}.json.gz")
        validate(batch, i, meta)
        histories = {r["meta"]["history"] for r in batch}
        if histories & seen:
            raise ValueError("Repeated history")
        seen.update(histories)
        for row in batch:
            k = (i, key(row["meta"]))
            ids[k] = row["signature"]
            if not cfg["audit"]:
                rows[k] = flatten(row)
    return meta, ids, rows


def valid(z):
    return min(z["S_base_candidate"], z["N_base_candidate"])


def quality(rows):
    rates = {}
    for s in ("code", "flag"):
        v = [x for x in rows if x["schema"] == s]
        rates[s] = sum(valid(x) for x in v) / len(v)
        rates["native_" + s] = sum(x["eligible"] for x in v) / len(v)
    return rates


def group(est, z):
    for k, v in z.items():
        if k not in ("family", "o", "v", "alt") and isinstance(v, (int, float)):
            est.add(z["family"], "all/" + k, v)
            if k.endswith(("_gain", "_net", "_gqa", "_minus_random")):
                est.add(z["family"], z["schema"] + "/" + k, v)


def report(folder, hashes):
    meta, _, rows = load(folder, hashes)
    cfg = meta["settings"]
    if cfg["audit"]:
        raise ValueError("No outcomes")
    est = Estimates(cfg["n"])
    for z in rows.values():
        group(est, z)
    csv_out(folder / "pairs.csv", list(rows.values()))
    write(
        folder / "summary.json",
        dict(quality=quality(rows.values()), metrics=est.finish()),
    )
    print(folder, quality(rows.values()), flush=True)


def compare(left, right, out, hashes):
    a, ids, x = load(left, hashes)
    b, other, y = load(right, hashes)
    if ids != other or any(a[k] != b[k] for k in ("settings", "torch", "hf")):
        raise ValueError("Different input or runtime")
    cfg = a["settings"]
    if cfg["audit"]:
        print("Matched", len(ids), left, right)
        return
    if sorted(a["weights"].values()) == sorted(b["weights"].values()):
        raise ValueError("Same weights")
    est = Estimates(cfg["n"])
    for k, z in x.items():
        v = y[k]
        i = z["family"]
        est.add(i, z["schema"] + "/common", min(valid(z), valid(v)))
        est.add(i, z["schema"] + "/common_native", min(z["eligible"], v["eligible"]))
        for name in z.keys() & v.keys():
            if name.endswith(
                ("_net", "_gain", "_minus_random", "_gqa", "_minus_reverse")
            ):
                est.add(i, "paired/" + name, z[name] - v[name])
        for state in (0, 1):
            if z["S_local_pref"] == v["S_local_pref"] == state:
                est.add(
                    i,
                    f"common_{state}/S_plus_gain",
                    z["S_plus_gain"] - v["S_plus_gain"],
                )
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
            quality=[quality(t.values()) for t in (x, y)],
        ),
    )
    print(dest)
