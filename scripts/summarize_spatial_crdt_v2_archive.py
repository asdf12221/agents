#!/usr/bin/env python3
"""Validate complete v2 shards and report evidence coverage and paired deltas."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import comb
from pathlib import Path
from statistics import mean
import sys
import zipfile

from summarize_spatial_crdt_v1 import explicit_answer, strict_json


def load_rows(root, hashes, expected_n=None):
    rows, shards = {}, []
    identity = None
    for d in sorted(root.glob("shard-*")):
        cfg = json.loads((d / "config.json").read_text())
        done = json.loads((d / "done.json").read_text())
        if cfg["source_sha256"] != hashes:
            raise ValueError(f"Archive differs from imported files: {d}")
        if sha256(Path(cfg["manifest"]).read_bytes()).hexdigest() != cfg["manifest_sha256"]:
            raise ValueError(f"Manifest hash mismatch: {d}")
        keys = ("model", "dataset", "manifest_sha256", "runner_sha256", "schemas", "modes")
        exp = tuple(cfg[k] for k in keys) + (bool(cfg["base_url"]), cfg.get("backend_sha256"), cfg.get("versions"))
        if identity and identity != exp:
            raise ValueError(f"Different shard settings: {d}")
        identity = exp
        expected = [(sid, s, m) for sid in cfg["sample_ids"] for s in cfg["schemas"] for m in cfg["modes"]]
        data = [json.loads(l) for l in (d / "traces.jsonl").read_text().splitlines()]
        actual = [(r["sample_id"], r["schema_mode"], r["mode"]) for r in data]
        if done["rows"] != len(expected) or actual != expected or any(k in rows for k in actual):
            raise ValueError(f"Missing, duplicate or misordered rows: {d}")
        gold = [json.loads(l) for l in Path(cfg["manifest"]).read_text().splitlines()][cfg["start"]:cfg["end"]]
        if [r["id"] for r in gold] != cfg["sample_ids"]:
            raise ValueError(f"Unexpected manifest slice: {d}")
        answers = {r["id"]: r["answer"] for r in gold}
        if any(r["ground_truth"] != answers[r["sample_id"]] for r in data):
            raise ValueError(f"Answer key mismatch: {d}")
        rows.update(zip(actual, data))
        shards.append(cfg)
    if not rows:
        raise ValueError(f"No completed shards found in {root}")
    if expected_n is not None and len({sid for sid, _, _ in rows}) != expected_n:
        raise ValueError(f"Expected {expected_n} unique samples in {root}")
    return rows, shards


def read_calls(r, audit, validators):
    for event in r["calls"]:
        role = audit[event["role"]]
        role["calls"] += 1
        role["model_generated"] += not event["cache_hit"]
        role["retry"] += event["retry"]
        raw = strict_json(event["raw"])
        role["json_object"] += isinstance(raw, dict)
        role["json_ops_envelope"] += isinstance(raw, dict) and isinstance(raw.get("ops"), list)
        role["nonempty_json_ops"] += isinstance(raw, dict) and isinstance(raw.get("ops"), list) and bool(raw["ops"])
        if validators and event["role"] in {"patch_round0", "patch_repair", "final_answer"}:
            key = (r["schema_mode"],) if event["role"].startswith("patch") else tuple(sorted(r["options"]))
            role["matches_full_schema"] += validators[key].is_valid(raw)
        if event.get("local_schema"):
            role["xgrammar_applied"] += 1
        if not event["retry"]:
            role["first_attempts"] += 1
            role["first_json_ops_envelope"] += isinstance(raw, dict) and isinstance(raw.get("ops"), list)
        got = event["http_attempts"]
        if got:
            used = got[-1]
            role[f"http_{used['format']}_{used['status']}"] += 1
            role["http_fallback"] += len(got) > 1
            if len(got) > 1:
                for x in got[:-1]:
                    role[f"rejected_{x['format']}_{x['status']}"] += 1


def compare(a, b, scorer):
    keys = set(a) & set(b)
    counts = Counter()
    for sid in keys:
        off, on = scorer(a[sid]), scorer(b[sid])
        counts["wrong_to_correct"] += not off and on
        counts["correct_to_wrong"] += off and not on
        counts["left_correct"] += off
        counts["right_correct"] += on
    wins, losses = counts["wrong_to_correct"], counts["correct_to_wrong"]
    discordant = wins + losses
    p_exact = min(1.0, 2.0 * sum(comb(discordant, i) for i in range(min(wins, losses) + 1)) / 2 ** discordant)
    return dict(n=len(keys), p_exact_unclustered=p_exact, **counts)


def compute(root, hashes, v1_root, expected_n=None, source=None):
    data, shards = load_rows(root, hashes, expected_n)
    validators = {}
    if source:
        from jsonschema import Draft7Validator
        sys.path.insert(0, str(source.resolve()))
        from spatial_crdt.patches import get_final_answer_json_schema, get_patch_json_schema
        for _, schema, _ in data:
            if (schema,) not in validators:
                validators[schema,] = Draft7Validator(get_patch_json_schema(schema)["schema"])
        for options in {tuple(sorted(r["options"])) for r in data.values()}:
            validators[options] = Draft7Validator(get_final_answer_json_schema(list(options))["schema"])
    groups = defaultdict(dict)
    for (sample, schema, mode), row in data.items():
        groups[schema, mode][sample] = row
    results = defaultdict(dict)
    for (schema, mode), byid in groups.items():
        rows = list(byid.values())
        attempts = defaultdict(Counter)
        statuses = Counter()
        geo = Counter()
        categories = defaultdict(Counter)
        metrics = {}
        for r in rows:
            read_calls(r, attempts, validators)
            categories[r["category"]].update(n=1, correct=r["correct"], missing=r["missing_answer"])
            statuses.update(r["parse_statuses_round0"])
            geo["repair_questions"] += any(c["role"] == "patch_repair" for c in r["calls"])
            geo["repair_first_attempts"] += sum(c["role"] == "patch_repair" and not c["retry"] for c in r["calls"])
            geo["violations_reduced"] += r["num_geo_violations_final"] < r["num_geo_violations_round0"]
            geo["violations_increased"] += r["num_geo_violations_final"] > r["num_geo_violations_round0"]
            geo["zero_active_ops"] += r["total_ops_final"] == 0
            if r["order_invariant"] is not None and mode.startswith(("crdt_", "spatial_crdt")):
                geo["order_checked"] += 1
                geo["order_invariant"] += r["order_invariant"]
        for k in ("yaw_mae_deg", "xy_rmse_m", "bearing_acc"):
            observed = [r[k] for r in rows if r[k] is not None]
            metrics[k] = dict(n=len(observed), mean=mean(observed) if observed else None)
        results[schema][mode] = dict(n=len(rows), correct=sum(r["correct"] for r in rows),
                                     missing=sum(r["missing_answer"] for r in rows),
                                     round0_status=Counter(r["audit_status_round0"] for r in rows),
                                     final_status=Counter(r["audit_status_final"] for r in rows),
                                     chosen_parse_status=statuses, calls=attempts, geometry=geo,
                                     mean_ops=mean(r["total_ops_final"] for r in rows),
                                     estimated_comm_tokens_mean=mean(r["comm_tokens"] for r in rows),
                                     categories=categories, gt=metrics)
    paired = {}
    for schema in results:
        for left, right in (("single_view", "centralized_concat"), ("centralized_concat", "spatial_crdt_full"),
                            ("nl_debate", "spatial_crdt_full"), ("crdt_raw", "crdt_audit_only"),
                            ("crdt_audit_only", "spatial_crdt_full")):
            if (schema, left) in groups and (schema, right) in groups:
                paired[f"{schema}:{left}->{right}"] = compare(groups[schema, left], groups[schema, right], lambda r: r["correct"])
                if (left, right) == ("crdt_audit_only", "spatial_crdt_full"):
                    repaired = {sid: r for sid, r in groups[schema, right].items() if any(
                        c["role"] == "patch_repair" for c in r["calls"])}
                    paired[f"{schema}:{left}->{right}:repair_triggered"] = compare(
                        groups[schema, left], repaired, lambda r: r["correct"])
    for mode in {m for s, m in groups}:
        if ("continuous_xy", mode) in groups and ("discrete_bearing", mode) in groups:
            paired[f"{mode}:continuous_xy->discrete_bearing"] = compare(
                groups["continuous_xy", mode], groups["discrete_bearing", mode], lambda r: r["correct"])
    v1 = defaultdict(dict)
    if v1_root:
        for path in sorted(v1_root.glob("shard-*/traces.jsonl")):
            for line in path.read_text().splitlines():
                r = json.loads(line)
                v1[r["mode"]][r["sample_id"]] = r
        for (schema, mode), byid in groups.items():
            old_mode = "crdt_no_geotest" if mode == "crdt_audit_only" else mode
            if old_mode not in v1:
                continue
            left = {sid: dict(correct=explicit_answer(r) == r["ground_truth"]) for sid, r in v1[old_mode].items()}
            paired[f"v1:{old_mode}->v2:{schema}:{mode}"] = compare(left, byid, lambda r: r["correct"])
    return dict(shards=shards, results=results, paired=paired)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    provenance = p.add_mutually_exclusive_group(required=True)
    provenance.add_argument("--zip", type=Path)
    provenance.add_argument("--source", type=Path)
    p.add_argument("--v1", type=Path)
    p.add_argument("--expected-n", type=int)
    args = p.parse_args()
    if args.zip:
        with zipfile.ZipFile(args.zip) as z:
            hashes = {Path(n).name: sha256(z.read(n)).hexdigest() for n in z.namelist() if "/spatial_crdt/" in n and n.endswith(".py")}
    else:
        hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in (args.source / "spatial_crdt").glob("*.py")}
    print(json.dumps(compute(args.run, hashes, args.v1, args.expected_n, args.source), indent=2, ensure_ascii=False))
