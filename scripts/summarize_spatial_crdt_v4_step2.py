#!/usr/bin/env python3
"""Validate the Step 2 boundary trace and add a paired comparison against Step 1."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import summarize_spatial_crdt_v4 as shared
from summarize_spatial_crdt_v2_archive import compare

BOUNDARIES = ("blocked_cross_agent_retractions", "blocked_inactive_retractions",
              "blocked_unassigned_task_closures", "occlusion_verified_seen",
              "occlusion_not_seen_or_uncertain", "gated_out_guess_ops")

base_analysis = shared.analyze_trace


def analyze(row, validators, tokenize):
    # Make sure the captured selected raw Patch is the one sent (the runner
    # normally observes exact raw equality; it flags a discarded retry).
    selected = set()
    for i, call in enumerate(row["calls"]):
        if not call.get("selected"):
            continue
        assert call.keys() >= {"boundary_counts", "effective_ops", "parsed_ops", "parse_status"}
        if not call["accepted"]:
            assert call["retry"] and i > 0
            first = row["calls"][i - 1]
            assert not first["retry"] and (first["agent"], first["role"]) == (call["agent"], call["role"])
            selected.add(i)
            call["accepted"] = True
            call["_discarded_retry_raw"] = call["raw"]
            call["raw"] = first["raw"]
    baseline = base_analysis(row, validators, tokenize)
    for i in selected:
        event = row["calls"][i]
        event["accepted"] = False
        event["raw"] = event.pop("_discarded_retry_raw")
        # Schema diagnostics must use the actual generation, not the fallback.
        key = (row["schema_mode"], event["schema_name"].startswith("spatial_crdt_compact"))
        valid = validators(*key).is_valid
        delta = int(valid(shared.strict_json(event["raw"]))) - int(valid(shared.strict_json(row["calls"][i - 1]["raw"])))
        baseline["stages"][event["role"]]["schema_ok"] += delta

    totals = Counter()
    requested, dispatched, marked, positive = set(), set(), set(), set()
    round0 = baseline["stages"].get("patch_round0", {})
    repair = baseline["stages"].get("patch_repair", {})
    for call in row["calls"]:
        if call["role"] == "patch_repair":
            tasks = {t["task_id"]: t for t in call["assigned_tasks"]}
            if list(tasks) != call["task_ids"]:
                raise ValueError("Repair prompt does not match dispatch metadata")
            if not call["retry"]:
                current = {tid for tid, t in tasks.items() if t["kind"] == "occlusion_query"}
                dispatched.update(current)
                totals["occlusion_recipient_deliveries"] += len(current)
                totals["max_dispatched_id_length"] = max(totals["max_dispatched_id_length"], max(map(len, tasks), default=0))
        if not call.get("selected"):
            continue
        counts = call["boundary_counts"]
        assert set(counts) == set(BOUNDARIES)
        totals.update(counts)
        resp = set()
        for op in call["effective_ops"]:
            x, a = op["op"], op["args"]
            if x == "report_occlusion" and call["role"] == "patch_round0":
                from spatial_crdt.patches import make_short_task_id
                requested.add(make_short_task_id("occ", call["agent"], a["occluder_id"], a["target_id"]))
            if x == "resolve_blind_spot":
                assert call["role"] == "patch_repair" and a["task_id"] in tasks
                tid = a["task_id"]
                if tasks[tid]["kind"] == "occlusion_query":
                    marked.add(tid)
                    resp.add(tid)
                    status = a.get("status", "missing")
                    totals["response_" + status] += 1
                    if status == "seen":
                        positive.add(tid)
                        totals["seen_with_text"] += bool(a.get("evidence", "").strip())
        if call["role"] == "patch_repair":
            totals["deliveries_without_response"] += sum(
                t["kind"] == "occlusion_query" and tid not in resp for tid, t in tasks.items())
    for name in BOUNDARIES:
        if name in row and totals[name] != row[name]:
            raise ValueError(f"Boundary counter mismatch: {name}")
    assert repair.get("removed_live_peer_dot", 0) == 0 and repair.get("dot_not_live_at_dispatch", 0) == 0
    assert totals["response_seen"] == totals["occlusion_verified_seen"]
    assert totals["response_not_seen"] + totals["response_uncertain"] == totals["occlusion_not_seen_or_uncertain"]
    assert dispatched <= requested and marked <= dispatched
    assert len(dispatched) == row.get("occlusion_queries_dispatched", 0)
    totals["round0_audit_trigger_questions"] = int(bool(round0) and row["audit_status_round0"] in (
        "FAILED_CONFLICT", "INSUFFICIENT_EVIDENCE"))
    totals.update(reported_occlusion_tasks=len(requested), dispatched_occlusion_tasks=len(dispatched),
                  marked_resolved_occlusion_tasks=len(marked), tasks_reported_seen=len(positive),
                  had_occlusion_dispatch=int(bool(dispatched)), had_occlusion_report=int(bool(requested)),
                  occlusion_dispatch_when_disconnected=int(bool(dispatched) and row["audit_status_round0"] == "DISCONNECTED_ABSTAIN"),
                  dispatched_occlusion_ids_over_compact_limit=sum(len(x) > 48 for x in dispatched),
                  trace_discarded_retries=len(selected))
    # Replace legacy task counters: Counter.update() would add the old IDs'
    # counts to the short-ID counts (notably for reported occlusions).
    for name, value in totals.items():
        baseline["counts"][name] = value
    baseline["occ_tasks"] = dict(reported=sorted(requested), dispatched=sorted(dispatched), marked_resolved=sorted(marked))
    return baseline


def assert_controls(rows):
    groups = defaultdict(dict)
    for (sid, sch, pose, var, mode), row in rows.items():
        groups[sid, sch][pose, var, mode] = row
    n = 0
    for modes in groups.values():
        raw = modes["none", "default", "crdt_audit_only"]
        sig = lambda row: [(e["agent"], e["raw"], e["effective_ops"]) for e in row["calls"]
                           if e["role"] == "patch_round0" and e.get("selected")]
        reference = sig(raw)
        for key, row in modes.items():
            if key[-1] not in ("crdt_raw", "crdt_audit_only", "spatial_crdt_full"):
                continue
            assert sig(row) == reference
            if key[0] == "none" and key[-1] == "spatial_crdt_full" and row["rounds_used"] == 1:
                assert row["predicted_answer"] == raw["predicted_answer"]
            n += 1
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step1", type=Path, required=True, help="Frozen Step 1 dataset summary")
    p.add_argument("--out", type=Path, required=True)
    args, opts = p.parse_known_args()
    sys.argv[1:] = opts + ["--out", str(args.out)]
    shared.analyze_trace = analyze
    original_load = shared.load
    validation = {}

    def load(*a, **kw):
        rows, configs = original_load(*a, **kw)
        validation["shared_round0_controls_checked"] = assert_controls(rows)
        return rows, configs

    shared.load = load
    shared.main()
    result = json.loads(args.out.read_text())
    old = json.loads(args.step1.read_text())
    result["validation"] = validation
    result["historical_step1"] = {}
    stable = ("model_config_sha256", "dataset", "manifest_sha256", "schemas", "hf_schema_batch", "versions", "backend_sha256",
              "sample_ids", "start", "end")
    historic_cfg = {cfg["start"]: cfg for cfg in old["configs"]}
    for cfg in result["configs"]:
        before = historic_cfg[cfg["start"]]
        if any(cfg.get(k) != before.get(k) for k in stable):
            raise ValueError(f"Step 1 input or backend differs for shard beginning {cfg['start']}")
    assert old["tokenizer_sha256"] == result["tokenizer_sha256"]
    for key in old["groups"].keys() & result["groups"].keys():
        current, previous = result["groups"][key], old["groups"][key]
        current_scores, previous_scores = current["scores"], previous["scores"]
        assert current_scores.keys() <= previous_scores.keys() and all(
            sc["gold"] == previous_scores[sid]["gold"] for sid, sc in current_scores.items())
        score = lambda r: r["answer"] == r["gold"]
        masks = {"all": current_scores, "repaired_in_both": {
            sid: sc for sid, sc in current_scores.items()
            if sc["counts"].get("repair_questions") and previous_scores[sid]["counts"].get("repair_questions")}}
        pairs = {k: compare(previous_scores, v, score) for k, v in masks.items()}
        result["historical_step1"][key] = dict(paired=pairs, step1_counts=previous["counts"],
                                             step1_mean_tokens=previous["mean_tokens"])
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
