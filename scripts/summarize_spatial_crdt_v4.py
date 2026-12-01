#!/usr/bin/env python3
"""Check v4 shard integrity and summarize answer pairs, effective repairs and text payloads."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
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


def load(root, source, expected, allow_partial=False):
    hashes = {p.name: digest(p) for p in sorted((source / "spatial_crdt").glob("*.py"))}
    rows, configs = {}, []
    for d in sorted(root.glob("shard-*")):
        if not (d / "done.json").exists() and allow_partial:
            continue
        cfg = json.loads((d / "config.json").read_text())
        if configs:
            compare_keys = ("model", "model_config_sha256", "dataset", "manifest_sha256", "runner_sha256",
                            "geometry_runner_sha256", "schemas", "modes", "poses", "variants",
                            "hf_schema_batch", "versions", "backend_sha256", "base_url")
            if any(cfg.get(k) != configs[0].get(k) for k in compare_keys):
                raise ValueError(f"Shard run settings differ: {d}")
        manifest = Path(cfg["manifest"])
        if cfg["source_sha256"] != hashes or digest(manifest) != cfg["manifest_sha256"]:
            raise ValueError(f"Source/manifest mismatch: {d}")
        for sample_id, record in cfg["pose_record_sha256"].items():
            if digest(Path(cfg["pose_dir"]) / f"{sample_id}.json") != record:
                raise ValueError(f"Pose cache mismatch: {sample_id}")
        configs.append(cfg)
        gold = {r["id"]: r["answer"] for r in read(manifest)}
        ids = Path(cfg["select"]).read_text().splitlines() if cfg["select"] else list(gold)
        ids = ids[cfg["start"]:cfg["end"]]
        if ids != cfg["sample_ids"]:
            raise ValueError(f"Unexpected sample IDs: {d}")
        expect = [(sid, sch, pose, var, mode) for sid in ids for sch in cfg["schemas"] for pose in cfg["poses"]
                  for var in cfg["variants"] for mode in cfg["modes"]
                  if mode == "spatial_crdt_full" or (pose == cfg["poses"][0] and var == "default")]
        data = read(d / "traces.jsonl")
        keys = [(x["sample_id"], x["schema_mode"], x["pose_source"], x["variant"], x["mode"]) for x in data]
        if keys != expect or len(keys) != json.loads((d / "done.json").read_text())["rows"] or any(k in rows for k in keys):
            raise ValueError(f"Incorrect trace inventory: {d}")
        for row in data:
            if row["ground_truth"] != gold[row["sample_id"]] or row["correct"] != (row["predicted_answer"] == row["ground_truth"]):
                raise ValueError(f"Invalid labels or score: {d}")
        rows.update(zip(keys, data))
    seen = {key[0] for key in rows}
    if not seen or (not allow_partial and len(seen) != expected):
        raise ValueError(f"Expected {expected} sample IDs; found {len(seen)}")
    return rows, configs


def analyze_trace(row, validators, tokenize):
    c = Counter(n=1, correct=row["correct"], missing=row["missing_answer"],
                original_violations=row["num_geo_violations_round0"], final_violations=row["num_geo_violations_final"],
                order_checked=row["mode"].startswith(("crdt", "spatial_crdt")) and row["order_invariant"] is not None,
                order_ok=row["order_invariant"] is True)
    stages = defaultdict(Counter)
    bytes_out = Counter()
    token_out = Counter()
    relations, tombstones = {}, set()
    requested_occ, targeted_occ, resolved_occ, targeted_tasks = set(), set(), set(), set()
    for call in row["calls"]:
        role = call["role"]
        part = stages[role]
        part.update(calls=1, generated=not call["cache_hit"], first=not call["retry"])
        if role == "nl_debate_turn":
            part_text = f"[{call['agent']} r{call['round']}]: {call['raw']}"
            token_out["discussion"] += tokenize(part_text)
            bytes_out["discussion"] += len(part_text.encode())
        if role == "final_answer":
            c["final_anchor_image_count"] = len(call["images"]) if row["mode"] != "centralized_concat" else 0
            key = ("final", tuple(sorted(row["options"])))
        elif role.startswith("patch"):
            key = (row["schema_mode"], call["schema_name"].startswith("spatial_crdt_compact"))
        else:
            continue
        valid = validators(*key).is_valid(strict_json(call["raw"]))
        part.update(schema_ok=valid, first_schema_ok=not call["retry"] and valid)
        if role == "patch_repair" and not call["retry"]:
            t_ids = call["task_ids"]
            targeted_tasks.update(t_ids)
            targeted_occ.update(x for x in t_ids if x.startswith("occ:"))
            c["repair_call_count"] += 1
            c["occlusion_recipient_deliveries"] += sum(x.startswith("occ:") for x in t_ids)
            token_out["repair_requests"] += tokenize(call["user_prompt"])
            bytes_out["repair_requests"] += len(call["user_prompt"].encode())
        if not call.get("accepted"):
            continue
        part["accepted"] += 1
        part["accepted_with_ops"] += bool(call.get("effective_ops"))
        raw = call["raw"].strip()
        token_out["accepted_patch"] += tokenize(raw)
        bytes_out["accepted_patch"] += len(raw.encode())
        agent = call["agent"]
        for index, op in enumerate(call.get("effective_ops") or []):
            name, a = op["op"], op["args"]
            part[f"op_{name}"] += 1
            if name in ("assert_relation", "retract_relation_dots"):
                if name == "assert_relation" and not all(str(a.get(k, "")).strip() for k in ("subject_id", "object_id", "predicate")):
                    continue
                refs = a.get("supersedes_dots") if name == "assert_relation" else a.get("dots")
                for ref in refs or []:
                    part["proposed_dot_retractions"] += 1
                    if ref in relations:
                        part["removed_live_dot"] += 1
                        part["removed_live_peer_dot"] += int(relations.pop(ref) != agent)
                    else:
                        part["dot_not_live_at_dispatch"] += 1
                    tombstones.add(ref)
                dot = f"{agent}:r{call['round']}:op{index}"
                if name == "assert_relation" and dot not in tombstones:
                    relations[dot] = agent
            if name == "report_occlusion" and not call["round"]:
                requested_occ.add(f"occ:{agent}:{a['occluder_id']}:{a['target_id']}")
            if name == "resolve_blind_spot" and role == "patch_repair" and a["task_id"] in call["task_ids"] and a["task_id"].startswith("occ:"):
                resolved_occ.add(a["task_id"])
    c["repair_questions"] = int(c["repair_call_count"] > 0)
    c["violations_decreased"] = int(c["repair_questions"] and c["final_violations"] < c["original_violations"])
    c["violations_increased"] = int(c["repair_questions"] and c["final_violations"] > c["original_violations"])
    c["reported_occlusion_tasks"] = len(requested_occ)
    c["dispatched_occlusion_tasks"] = len(targeted_occ)
    c["dispatched_all_tasks"] = len(targeted_tasks)
    c["dispatched_all_ids_over_compact_limit"] = sum(len(x) > 48 for x in targeted_tasks) if row["variant"] != "verbose" else 0
    c["dispatched_occlusion_ids_over_compact_limit"] = sum(len(x) > 48 for x in targeted_occ) if row["variant"] != "verbose" else 0
    c["marked_resolved_occlusion_tasks"] = len(resolved_occ)
    c["had_occlusion_dispatch"] = int(bool(targeted_occ))
    c["had_occlusion_report"] = int(bool(requested_occ))
    c["occlusion_dispatch_when_disconnected"] = int(bool(targeted_occ) and row["audit_status_round0"] == "DISCONNECTED_ABSTAIN")
    c["had_live_retraction"] = int(stages["patch_repair"]["removed_live_dot"] > 0)
    c["retraction_tombstones"] = row["retracted_relation_dots_count"]
    c["questions_under_200_patch_tokens"] = int(bool(stages["patch_round0"]["calls"]) and token_out["accepted_patch"] < 200)
    c["questions_under_200_total_text_tokens"] = int(bool(stages["patch_round0"]["calls"]) and sum(token_out.values()) < 200)
    c["rounds_used"] = row["rounds_used"]
    return dict(counts=c, stages=dict(stages), tokens=token_out, bytes=bytes_out,
                occ_tasks=dict(reported=sorted(requested_occ), dispatched=sorted(targeted_occ), marked_resolved=sorted(resolved_occ)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--expected", required=True, type=int)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--tokenizer", required=True, type=Path)
    p.add_argument("--v3", type=Path)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    sys.path.append("/usr/lib/python3/dist-packages")
    from jsonschema import Draft7Validator
    from tokenizers import Tokenizer
    sys.path.insert(0, str(args.source.resolve()))
    from spatial_crdt.patches import get_patch_json_schema, get_final_answer_json_schema
    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    @lru_cache(maxsize=24)
    def schema(k, v):
        body = get_final_answer_json_schema(list(v)) if k == "final" else get_patch_json_schema(k, compact=v)
        return Draft7Validator(body["schema"])

    def tokenize(v):
        return len(tokenizer.encode(v, add_special_tokens=False).ids)

    rows, configs = load(args.root, args.source, args.expected, args.partial)
    groups = defaultdict(dict)
    for (sid, sch, pose, var, mode), row in rows.items():
        groups[sch, pose, var, mode][sid] = row
    result = dict(configs=configs, groups={}, paired={}, expected=args.expected, partial=args.partial,
                  tokenizer_sha256=digest(args.tokenizer))
    diagnostics = {}
    for key, rs in groups.items():
        tag = "/".join(key)
        ag, categories, view_counts, st, audit, final, geom, parse_r0 = (
            Counter(), defaultdict(Counter), defaultdict(Counter), defaultdict(Counter), Counter(), Counter(), Counter(), Counter()
        )
        keys_for_payload = ("accepted_patch", "repair_requests", "discussion")
        aa = {sid: analyze_trace(row, schema, tokenize) for sid, row in rs.items()}
        diagnostics[key] = aa
        for sid, a in aa.items():
            rr = rs[sid]
            ag.update(a["counts"])
            categories[rr["category"]].update(n=1, correct=rr["correct"])
            n_agents = sum(e["role"] == "patch_round0" and not e["retry"] for e in rr["calls"])
            if n_agents:
                view_counts[n_agents].update(n=1, correct=rr["correct"],
                    repair_questions=a["counts"]["repair_questions"], queried=a["counts"]["had_occlusion_dispatch"])
            audit[rr["audit_status_round0"]] += 1
            final[rr["audit_status_final"]] += 1
            parse_r0.update(rr["parse_statuses_round0"])
            for k, v in a["stages"].items():
                st[k].update(v)
            geom.update({k: v for k,v in rr["geometry_counts"].items() if k != "gt_matches"})
        result["groups"][tag] = dict(counts=ag, category=categories, agent_count=view_counts,
            round0=audit, final=final, stages=st, geometry=geom, parse_statuses_round0=parse_r0,
            mean_tokens={kk: mean(x["tokens"][kk] for x in aa.values()) for kk in keys_for_payload},
            mean_bytes={kk: mean(x["bytes"][kk] for x in aa.values()) for kk in keys_for_payload},
            scores={sid: dict(answer=rs[sid]["predicted_answer"], gold=rs[sid]["ground_truth"], **a) for sid, a in aa.items()})
    score = lambda r: r["correct"]
    for key, rs in groups.items():
        sch, pose, var, mode = key
        if mode != "spatial_crdt_full":
            continue
        controls = []
        if var == "default":
            controls += [(sch, pose, "default", m) for m in ("single_view", "crdt_raw", "crdt_audit_only", "nl_debate", "centralized_concat")]
            if pose != "none":
                controls += [(sch, "none", "default", mode)]
        else:
            controls += [(sch, pose, "default", mode)]
        for key0 in controls:
            if key0 not in groups:
                continue
            tag = "/".join(key0) + " -> " + "/".join(key)
            base = groups[key0]
            result["paired"][tag] = compare(base, rs, score)
            ds = diagnostics[key]
            if key0[-1] == "crdt_audit_only":
                result["paired"][tag+" [repair sent]"] = compare(base, {k: v for k,v in rs.items() if ds[k]["counts"]["repair_questions"]}, score)
            if var == "no_queries":
                off = diagnostics[key0]
                changed = {k: v for k,v in rs.items() if ds[k]["occ_tasks"]["dispatched"] != off[k]["occ_tasks"]["dispatched"]}
                result["paired"][tag+" [dispatch differs]"] = compare(base, changed, score)
    if args.v3:
        old = defaultdict(dict)
        for f in sorted(args.v3.glob("shard-*/traces.jsonl")):
            for row in read(f):
                old[row["schema_mode"], row["pose_source"], "default", row["mode"]][row["sample_id"]] = row
        for key in groups.keys() & old.keys():
            tag = "/".join(key)
            result["paired"][f"historical v3 -> v4 {tag}"] = compare(old[key], groups[key], score)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
