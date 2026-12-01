#!/usr/bin/env python3
"""Verify intended v4 ablation boundaries from saved, complete model calls."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


def before_final(row):
    return [call for call in row["calls"] if call["role"] != "final_answer"]


def only_round0(row):
    return [call for call in row["calls"] if call["role"] == "patch_round0"]


def signatures(seq):
    return [tuple(e.get(k) for k in ("role", "agent", "round", "images", "system_prompt", "user_prompt",
                                      "raw", "local_schema", "schema_name", "accepted", "effective_ops")) for e in seq]


def audit(root):
    cases = defaultdict(dict)
    checks = Counter()
    for shard in sorted(root.glob("shard-*")):
        n = json.loads((shard / "done.json").read_text())["rows"]
        raw = (shard / "traces.jsonl").read_text().splitlines()
        if len(raw) != n:
            raise ValueError(f"Incomplete shard {shard}")
        for line in raw:
            r = json.loads(line)
            if r["mode"] == "spatial_crdt_full":
                cases[r["sample_id"], r["pose_source"], r["schema_mode"]][r["variant"]] = r
    for (sid, pose, schema), v in cases.items():
        base = v["default"]
        rnd0 = signatures(only_round0(base))
        if (pose != "none" and (sid, "none", schema) in cases
                and rnd0 != signatures(only_round0(cases[sid, "none", schema]["default"]))):
            raise ValueError(f"Pose changes the observations: {sid}/{pose}")
        if pose != "none":
            checks["pose_round0_invariant"] += 1
        for label, current in v.items():
            if label == "default" or label == "verbose":
                continue
            if rnd0 != signatures(only_round0(current)):
                raise ValueError(f"Unintended change to Round-0: {sid}/{pose}/{label}")
            checks[label + "_round0_invariant"] += 1
            if label == "no_anchor":
                if signatures(before_final(current)) != signatures(before_final(base)):
                    raise ValueError(f"Anchor ablation changes pre-answer calls: {sid}/{pose}")
                a = current["calls"][-1]
                b = base["calls"][-1]
                if not (a["role"] == b["role"] == "final_answer" and b["images"] and not a["images"]
                        and b["user_prompt"].split("\n", 1)[1] == a["user_prompt"]
                        and (b["system_prompt"], b["schema_name"]) == (a["system_prompt"], a["schema_name"])):
                    raise ValueError(f"Anchor ablation changes non-anchor answer inputs: {sid}/{pose}")
                checks["no_anchor_only_final_anchor_rgb_and_note"] += 1
            if label == "no_dots":
                a = [call for call in before_final(current) if call["role"] == "patch_repair" and not call["retry"]]
                b = [call for call in before_final(base) if call["role"] == "patch_repair" and not call["retry"]]
                route = lambda es: [(e["agent"], e["images"], e["task_ids"]) for e in es]
                if route(a) != route(b):
                    raise ValueError(f"Dot ablation changes repair routing: {sid}/{pose}")
                checks["no_dots_repair_routing_invariant"] += 1
                if a:
                    checks["no_dots_actually_repaired"] += 1
                for call in a:
                    if re.search(r"[A-Za-z0-9_]+:r[0-9]+:op[0-9]+", call["user_prompt"]):
                        raise ValueError(f"Unmasked relation dot: {sid}/{pose}")
                checks["no_dots_questions_with_changed_repair_prompt"] += any(
                    a1["user_prompt"] != b1["user_prompt"] for a1, b1 in zip(a,b))
    return dict(cases=len(cases), **checks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--cases", nargs="+", default=["vsi40", "rendered40", "mario200"])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = {case: audit(args.run / case) for case in args.cases}
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
