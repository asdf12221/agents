"""Construct and audit the E5/E6 pools with only the Python standard library."""

from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path

from .history import TAGS, BAD, ap_groups, exclusions, example, users
from .sources import AP, read, sha, stable, write, nv_rows, validate


def choose(records, n=5000, extra=1000, seed=17043, excluded=()):
    """Deterministic, nested random controls. Redistribute scarce strata without replacement."""
    if min(n, extra) < 1:
        raise ValueError("positive sizes required")
    seen = set()
    pools = defaultdict(list)
    tags = {}
    blocked = set(excluded)
    for r in records:
        sid = r["sid"]
        if sid in seen:
            raise ValueError("duplicate training family")
        seen.add(sid)
        if sid not in blocked:
            pools[r["source"]].append(sid)
            tags[sid] = r["tag"]
    for p in pools.values():
        p.sort(key=lambda i: stable([seed, i]))
    base = pools["nv"]
    local = pools["ap"]
    if len(base) < n + extra or len(local) < extra:
        raise ValueError(
            f"insufficient distinct eligible prefixes: nv={len(base)}, ap={len(local)}"
        )
    by_tag = {t: [i for i in base if tags[i] == t] for t in TAGS}
    # Water filling: first take one from each supported bucket, then a second, etc.
    selected = []
    for level in range(max(map(len, by_tag.values()), default=0)):
        for t in TAGS:
            if len(selected) < n and level < len(by_tag[t]):
                selected.append(by_tag[t][level])
        if len(selected) == n:
            break
    if len(selected) < n:
        raise ValueError(
            f"only {len(selected)} tagged NV prefixes for E6, need {n}. Never duplicate or pad with untagged examples."
        )
    included = set(selected)
    chosen = {
        "e3": base[:n],
        "e3plus": base[: n + extra],
        "e5": base[:n] + local[:extra],
        "e6": [i for i in base if i in included],
    }
    # E3-repeat is a size-matched control conditional on having a tag.
    tagged = [i for i in base if tags[i] in TAGS]
    chosen["e3repeat"] = tagged[:n]
    return chosen


def summary(chosen, records):
    meta = {r["sid"]: r for r in records}

    def info(ids):
        return dict(
            n=len(ids),
            sources=Counter(meta[i]["source"] for i in ids),
            tags=Counter(meta[i]["tag"] for i in ids),
            historical_events=sum(meta[i]["events"] for i in ids),
            char_mean=round(sum(meta[i]["chars"] for i in ids) / len(ids), 1),
            ids_sha=stable(ids),
        )

    return dict(
        arms={k: info(v) for k, v in chosen.items()},
        overlap={
            a: {b: len(set(v) & set(w)) for b, w in chosen.items()}
            for a, v in chosen.items()
        },
    )


def build(raw, cp, out, n=5000, extra=1000, seed=17043):
    raw_meta = validate(raw)
    ap = read(raw / AP[2])
    groups = ap_groups(ap)
    paths = dict(val=cp / "val.jsonl", ood=cp / "test_ood_600.jsonl")
    blocked, dialogs, starts, report = exclusions(paths, ap, groups)
    if len(ap) != 5000 or report["ood"]["rows"] != 600 or report["val"]["rows"] != 1121:
        raise ValueError(f"unexpected release: {report}")
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "pool.jsonl.partial"
    counters = {"ap": Counter(), "nv": Counter()}
    seen = set()
    records = []
    with tmp.open("wb") as f:

        def add(row, sid, source):
            tally = counters[source]
            tally["raw"] += 1
            if not sid or sid in seen:
                tally["duplicate_sid"] += 1
                return
            seen.add(sid)
            if sid in blocked:
                tally["cp_family"] += 1
                return
            if source == "ap" and groups[sid] != "train":
                tally["outside_reconstructed_train"] += 1
                return
            try:
                e = example(row, sid, source == "ap")
                if not e:
                    tally["no_eligible_call"] += 1
                    return
                u = users(e["messages"])
                h = stable(u)
                if h in dialogs or u[0] in starts:
                    tally["duplicate_dialog_or_cp_opener"] += 1
                    return
                dialogs.add(h)
                text = json.dumps(
                    e, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                )
            except BAD:
                tally["invalid"] += 1
                return
            tally["kept"] += 1
            records.append(
                dict(
                    sid=sid,
                    tag=e["tag"],
                    source=source,
                    offset=f.tell(),
                    events=sum(m["role"] != "system" for m in e["messages"]) - 1,
                    chars=len(text),
                    dialog=h,
                    record_hash=stable(e),
                )
            )
            f.write(text.encode("utf-8") + b"\n")

        for i, r in enumerate(ap):
            add(r, f"apigen_{i:04d}", "ap")
        for row in nv_rows(raw):
            uid = row.get("uuid")
            add(row, "nv_" + uid if uid else None, "nv")
    pools = {
        key: Counter(r["tag"] for r in records if r["source"] == key)
        for key in counters
    }
    print("eligible by weak tag", pools, flush=True)
    arms = choose(records, n, extra, seed)
    plan = summary(arms, records)
    code = {
        name: sha(Path(__file__).with_name(name))
        for name in ("history.py", "sources.py", "build.py")
    }
    manifest = dict(
        n=n,
        extra=extra,
        seed=seed,
        source=raw_meta,
        cp={k: sha(p) for k, p in paths.items()},
        exclusions=report,
        blocked_families=len(blocked),
        reconstructed=Counter(groups.values()),
        available=pools,
        filters=counters,
        plan=plan,
        code=code,
    )
    os.replace(tmp, out / "pool.jsonl")
    write(out / "index.json", records)
    write(out / "planned.json", arms)
    manifest["files"] = {
        fn: sha(out / fn) for fn in ("pool.jsonl", "index.json", "planned.json")
    }
    write(out / "manifest.json", manifest)
    for k, v in plan["arms"].items():
        print(k, v["n"], v["tags"])
    return manifest


def load_pool(out, cp):
    manifest = read(out / "manifest.json")
    for name, h in manifest["files"].items():
        if sha(out / name) != h:
            raise ValueError(f"pool changed: {name}")
    for name, h in manifest["code"].items():
        if sha(Path(__file__).with_name(name)) != h:
            raise ValueError("builder changed, rebuild the pool")
    for name, filename in (("val", "val.jsonl"), ("ood", "test_ood_600.jsonl")):
        if sha(cp / filename) != manifest["cp"][name]:
            raise ValueError("changed CP " + name)
    return manifest, read(out / "index.json")


def read_record(f, meta):
    f.seek(meta["offset"])
    r = json.loads(f.readline())
    if stable(r) != meta["record_hash"] or r["sid"] != meta["sid"]:
        raise ValueError("prefix index mismatch")
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--cp", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--extra", type=int, default=1000)
    p.add_argument("--seed", type=int, default=17043)
    a = p.parse_args()
    build(a.raw, a.cp, a.out, a.n, a.extra, a.seed)


if __name__ == "__main__":
    main()
