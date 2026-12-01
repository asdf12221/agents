"""Validate v3 shards, count real generations/repair, and report matched effects."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

from summarize_spatial_crdt_v1 import strict_json
from summarize_spatial_crdt_v2_archive import compare


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(root, source, expected, partial=False):
    data, cfgs = {}, []
    hashes = {p.name: digest(p) for p in sorted((source / "spatial_crdt").glob("*.py"))}
    for d in sorted(root.glob("shard-*")):
        paths = [d / f for f in ("config.json", "traces.jsonl", "done.json")]
        if partial and not all(x.exists() for x in paths):
            continue
        cfg, trac, done = paths
        cfg = json.loads(cfg.read_text())
        baseline = cfgs[0] if cfgs else cfg
        keys = ("model", "model_config_sha256", "dataset", "manifest_sha256", "runner_sha256",
                "geometry_runner_sha256", "schemas", "modes", "poses", "hf_schema_batch", "versions",
                "backend_sha256", "base_url")
        if any(cfg.get(k) != baseline.get(k) for k in keys):
            raise ValueError(f"Shard configuration mismatch: {d}")
        cfgs.append(cfg)
        manifest = Path(cfg["manifest"])
        if digest(manifest) != cfg["manifest_sha256"] or hashes != cfg["source_sha256"]:
            raise ValueError(f"Source or manifest mismatch: {d}")
        for k, h in cfg["pose_record_sha256"].items():
            if digest(Path(cfg["pose_dir"]) / f"{k}.json") != h:
                raise ValueError(f"Pose artifact mismatch: {d}/{k}")
        gold = {r["id"]: r["answer"] for r in read(manifest)}
        ids = list(gold)
        if cfg["select"]:
            ids = Path(cfg["select"]).read_text().splitlines()
        ids = ids[cfg["start"]:cfg["end"]]
        if ids != cfg["sample_ids"]:
            raise ValueError(f"Unexpected sample IDs: {d}")
        expect = [(i, s, p, m) for i in ids for s in cfg["schemas"] for p in cfg["poses"] for m in cfg["modes"]
                  if p == cfg["poses"][0] or m not in {"single_view", "centralized_concat", "nl_debate"}]
        rows = read(trac)
        actual = [(r["sample_id"], r["schema_mode"], r["pose_source"], r["mode"]) for r in rows]
        if actual != expect or len(actual) != json.loads(done.read_text())["rows"] or any(k in data for k in actual):
            raise ValueError(f"Invalid trace inventory: {d}")
        for r in rows:
            if r["ground_truth"] != gold[r["sample_id"]] or r["correct"] != (r["predicted_answer"] == r["ground_truth"]):
                raise ValueError(f"Invalid trace ground truth or score: {d}")
        data.update(zip(actual, rows))
    ids = {k[0] for k in data}
    if not ids or (not partial and len(ids) != expected):
        raise ValueError(f"Expected {expected} examples; got {len(ids)}")
    return data, cfgs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--expected", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--v2", type=Path)
    p.add_argument("--partial", action="store_true", help="Only summary of completed shards, omit full-run claims")
    args = p.parse_args()
    from jsonschema import Draft7Validator
    sys.path.insert(0, str(args.source))
    from spatial_crdt.patches import get_patch_json_schema, get_final_answer_json_schema
    data, cfgs = load(args.root, args.source, args.expected, args.partial)
    groups = defaultdict(dict)
    for (sid, schema, pose, mode), row in data.items():
        groups[schema, pose, mode][sid] = row
    out = {"configs": cfgs, "expected": args.expected, "partial": args.partial, "groups": {}, "paired": {}}
    for (schema, pose, mode), rows in groups.items():
        patch_v = Draft7Validator(get_patch_json_schema(schema)["schema"])
        c, audit, final, tests, trace_parse, roles, geom, entities = (Counter() for _ in range(8))
        perrole = defaultdict(Counter)
        category = defaultdict(Counter)
        for sid, r in rows.items():
            c.update(n=1, correct=r["correct"], missing=r["missing_answer"],
                     order_checked=mode.startswith(("crdt", "spatial_crdt")) and r["order_invariant"] is not None,
                     order_invariant=r["order_invariant"] is True)
            category[r["category"]].update(n=1, correct=r["correct"])
            audit[r["audit_status_round0"]] += 1
            final[r["audit_status_final"]] += 1
            trace_parse.update(r["parse_statuses_round0"])
            r0tests = (r.get("audit_round0") or {}).get("tests", {})
            tests.update(k for k, v in r0tests.items() if not v["passed"])
            calls = r["calls"]
            had_repair = any(e["role"] == "patch_repair" for e in calls)
            c.update(with_repair=had_repair, with_applied_poses=bool(r.get("applied_pose_edges")),
                     applied_pose_edges=len(r.get("applied_pose_edges", [])),
                     violations_reduced=(had_repair and r["num_geo_violations_final"] < r["num_geo_violations_round0"]),
                     violations_increased=(had_repair and r["num_geo_violations_final"] > r["num_geo_violations_round0"]))
            final_v = Draft7Validator(get_final_answer_json_schema(list(r["options"]))["schema"])
            has_occlusion_report = False
            for event in calls:
                key = event["role"]
                roles[key] += 1
                if not (key.startswith("patch") or key == "final_answer"):
                    continue
                obj = strict_json(event["raw"])
                valid = (patch_v if key.startswith("patch") else final_v).is_valid(obj)
                bin = perrole[key]
                bin.update(calls=1, generated=not event["cache_hit"], schema_ok=valid,
                           first=not event["retry"], first_schema_ok=not event["retry"] and valid,
                           valid_object=isinstance(obj, dict))
                if key.startswith("patch") and isinstance(obj, dict):
                    ops = obj.get("ops")
                    if not isinstance(ops, list):
                        continue
                    for op in ops:
                        if not isinstance(op, dict) or not isinstance(op.get("args"), dict):
                            continue
                        fields = op["args"]
                        if key == "patch_repair":
                            bin[f"op_{op.get('op')}"] += 1
                            bin["with_supersedes"] += bool(fields.get("supersedes_dots"))
                            bin["explicit_retract_relations"] += op.get("op") == "retract_relation_dots"
                        if op.get("op") in ("add_entity", "assert_relation"):
                            bin.update(local_frame_ops=1, wrong_frame_label=fields.get("frame_id") != event["agent"])
                        if key == "patch_round0" and op.get("op") == "report_occlusion":
                            has_occlusion_report = True
            c["with_explicit_occlusion_op_r0"] += has_occlusion_report
            c["occlusion_op_but_disconnected_no_repair"] += has_occlusion_report and r["audit_status_round0"] == "DISCONNECTED_ABSTAIN" and not had_repair
            for k, v in r.get("geometry_counts", {}).items():
                if k == "gt_matches":
                    entities.update(v.keys())
                else:
                    geom[k] += v
        out["groups"]["/".join((schema, pose, mode))] = dict(
            **c, round0_audit=audit, final_audit=final, round0_failed_tests=tests, selected_round0_parse=trace_parse,
            roles=roles, schema_diagnostics=perrole, geom=geom, entity_matches=entities, category=category,
            avg_comm_tokens_heuristic=mean(r["comm_tokens"] for r in rows.values()))
    score = lambda r: r["correct"]
    for (schema, pose, mode), a in groups.items():
        if mode == "spatial_crdt_full":
            for mode2 in ("crdt_raw", "crdt_audit_only", "centralized_concat", "nl_debate"):
                a0 = groups.get((schema, pose, mode2))
                if a0 is not None:
                    key = f"{schema}/{pose}/{mode2} -> {mode}"
                    out["paired"][key] = compare(a0, a, score)
                    if mode2 == "crdt_audit_only":
                        sub = {k: r for k, r in a.items() if any(e["role"] == "patch_repair" for e in r["calls"])}
                        out["paired"][key + " [actual repair only]"] = compare(a0, sub, score)
            if pose != "none" and (schema, "none", mode) in groups:
                a0 = groups[schema, "none", mode]
                key = f"{schema}/none -> {pose}/{mode}"
                out["paired"][key] = compare(a0, a, score)
                used = {k: r for k, r in a.items() if r.get("applied_pose_edges")}
                out["paired"][key + " [edge applied only]"] = compare(a0, used, score)
    if args.v2:
        old = defaultdict(dict)
        for f in args.v2.glob("shard-*/traces.jsonl"):
            for r in read(f):
                old[r["schema_mode"], r["mode"]][r["sample_id"]] = r
        for (s, pose, mode), rows in groups.items():
            if (s, mode) in old:
                out["paired"][f"v2 {s}/{mode} -> v3 {s}/{pose}/{mode}"] = compare(old[s, mode], rows, score)
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
