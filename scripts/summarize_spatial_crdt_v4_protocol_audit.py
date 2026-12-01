#!/usr/bin/env python3
"""Summarize paired follow-up runs and keep EgoTeam scenes as the inference units."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from math import comb
from pathlib import Path

from tokenizers import Tokenizer


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_run(path):
    rows = read(path / "traces.jsonl")
    config = json.loads((path / "config.json").read_text())
    assert len(rows) == json.loads((path / "done.json").read_text())["rows"]
    assert len(rows) == len(config["sample_ids"]) * len(config["modes"])
    assert {(r["sample_id"], r["mode"]) for r in rows} == {
        (sid, mode) for sid in config["sample_ids"] for mode in config["modes"]}
    return rows


def metrics(rows, tokenizer):
    d = Counter()
    for r in rows:
        for e in r["calls"]:
            if e["role"] not in ("patch_round0", "patch_repair") or not e.get("selected"):
                continue
            if e["role"] == "patch_repair":
                d["repair_calls"] += 1
            elif e.get("gate") is not None:
                d["agent_attempts"] += 1
                d["empty_uploads"] += e.get("no_upload", False)
                d["proposed_entities"] += len(e["gate"])
                d["kept_entities"] += sum(o["op"] == "add_entity" for o in e["effective_ops"])
            if e.get("no_upload"):
                continue
            raw = e["raw"]
            if not e.get("accepted", True) and e["role"] in ("patch_round0", "patch_repair"):
                fallback = [c["raw"] for c in r["calls"] if c["role"] == e["role"]
                            and c["agent"] == e["agent"] and c["round"] == e["round"] and not c["retry"]]
                if fallback:
                    raw = fallback[-1]
            d["upload_tokens"] += len(tokenizer.encode(raw.strip(), add_special_tokens=False).ids)
    d.update(n=len(rows), correct=sum(r["correct"] for r in rows), missing=sum(r["missing_answer"] for r in rows),
             repair_questions=sum(r["rounds_used"] > 1 for r in rows),
             occlusion_tasks=sum(r["occlusion_queries_dispatched"] for r in rows),
             disconnected=sum(r["audit_status_round0"] == "DISCONNECTED_ABSTAIN" for r in rows))
    out = dict(d)
    out["mean_upload_tokens"] = d["upload_tokens"] / len(rows)
    if rows[0]["mode"] in ("commcp_gate", "commcp_domain"):
        out["empty_uploads"] = d["empty_uploads"]
        out["kept_entities"] = d["kept_entities"]
    return out


def paired(left, right, scenes):
    if not left:
        return dict(n=0)
    assert left.keys() == right.keys()
    wins = sum(right[k]["correct"] and not left[k]["correct"] for k in left)
    losses = sum(left[k]["correct"] and not right[k]["correct"] for k in left)
    discordant = wins + losses
    p = min(1., 2 * sum(comb(discordant, i) for i in range(min(wins, losses) + 1)) / 2**discordant)
    by_scene = Counter()
    for k in left:
        by_scene[scenes[k]] += int(right[k]["correct"]) - int(left[k]["correct"])
    counts = Counter({0: 1})
    for delta in by_scene.values():
        nxt = Counter()
        for v, n in counts.items():
            nxt[v+delta] += n
            nxt[v-delta] += n
        counts = nxt
    p_scene = sum(n for v, n in counts.items() if abs(v) >= abs(wins-losses)) / sum(counts.values())
    return dict(n=len(left), scenes=len(by_scene), wins=wins, losses=losses, mcnemar_p=p, scene_flip_p=p_scene,
                answer_changed=sum(right[k]["predicted_answer"] != left[k]["predicted_answer"] for k in left),
                ids_answer_changed=[k for k in left if right[k]["predicted_answer"] != left[k]["predicted_answer"]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "old", "expansion-manifest", "tokenizer"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--replay-only", action="store_true")
    p.add_argument("--without-domain-gate", action="store_true")
    a = p.parse_args()
    tokenizer = Tokenizer.from_file(str(a.tokenizer))
    datasets = Path("datasets")
    old_manifest = datasets / "spatial-crdt-v4-egoteam-clips/agents-4.jsonl"
    old_scenes = {r["id"]: r["scene_id"] for r in read(old_manifest)}
    exp_scenes = {r["id"]: r["scene_id"] for r in read(a.expansion_manifest)}
    assert not set(exp_scenes.values()) & set(old_scenes.values())
    per_question = []
    cohort = {}
    for case in ("egoteam-2", "egoteam-3", "egoteam-4", "rendered40"):
        by_mode = {}
        for r in read_run(a.root / "replay" / case):
            by_mode.setdefault(r["mode"], {})[r["sample_id"]] = r
        historic = {"commcp_gate": "commcp_legacy", "spatial_crdt_full": "full_original",
                    "crdt_raw": "raw_original", "lww_overwrite": "lww_original", "single_view": "single_view"}
        for r in read(a.old / case / "shard-0/traces.jsonl"):
            if r["mode"] in historic:
                by_mode.setdefault(historic[r["mode"]], {})[r["sample_id"]] = r
        cohort[case] = by_mode, (old_scenes if case != "rendered40" else {k:k for k in by_mode["crdt_raw"]})
    if not a.replay_only:
        expanded = {}
        for shard in range(4):
            for r in read_run(a.root / "expansion" / f"egoteam-4-shard-{shard}"):
                mode = "full_original" if r["mode"] == "spatial_crdt_full" else r["mode"]
                by_id = expanded.setdefault(mode, {})
                assert r["sample_id"] not in by_id
                by_id[r["sample_id"]] = r
        assert set(expanded["crdt_raw"]) == set(exp_scenes)
        old_four = cohort["egoteam-4"][0]
        cohort["egoteam-4-pooled"] = (
            {k: dict(old_four[k], **v) for k, v in expanded.items()}, dict(old_scenes, **exp_scenes))
        if not a.without_domain_gate:
            cal = a.root / "commcp-egoteam-dev-calibration.json"
            digest = sha256(cal.read_bytes()).hexdigest()
            assert set(json.loads(cal.read_text())["dev_sample_ids"]) == set(old_scenes)
            for shard in range(4):
                path = a.root / "domain-gate" / f"egoteam-4-shard-{shard}"
                assert json.loads((path / "config.json").read_text())["calibration_sha256"] == digest
                for r in read_run(path):
                    mode = {"crdt_raw":"raw_domain_replay", "commcp_gate":"commcp_domain"}[r["mode"]]
                    by_id = expanded.setdefault(mode, {})
                    assert r["sample_id"] not in by_id
                    by_id[r["sample_id"]] = dict(r, mode=mode)
            for mode in ("commcp_domain", "raw_domain_replay"):
                assert expanded[mode].keys() == expanded["crdt_raw"].keys()
        cohort["egoteam-4-new"] = expanded, exp_scenes
    out = {}
    for case, (by_mode, scenes) in cohort.items():
        comparisons = (("lww_overwrite", "lww_reverse"), ("crdt_raw", "lww_overwrite"),
                       ("crdt_raw", "lww_reverse"), ("crdt_raw", "crdt_raw_reverse"),
                       ("commcp_legacy", "commcp_gate"), ("crdt_raw", "crdt_audit_only"),
                       ("crdt_raw", "full_original"), ("crdt_audit_only", "full_original"),
                       ("full_original", "spatial_crdt_strict"), ("raw_original", "crdt_raw"),
                       ("lww_original", "lww_overwrite"), ("commcp_gate", "commcp_domain"),
                       ("crdt_raw", "raw_domain_replay"), ("raw_domain_replay", "commcp_domain"))
        stats = {f"{x}_vs_{y}": paired(by_mode[x], by_mode[y], scenes)
                 for x, y in comparisons if x in by_mode and y in by_mode}
        active = {k:r for k,r in by_mode["full_original"].items() if r["rounds_used"] > 1}
        for mode in ("crdt_raw", "crdt_audit_only", "spatial_crdt_strict"):
            stats[f"active_full_vs_{mode}"] = paired(active, {k:by_mode[mode][k] for k in active}, scenes)
        stats["occlusion_tasks_on_disconnected"] = sum(r["occlusion_queries_dispatched"] for r in by_mode["full_original"].values()
                                                        if r["audit_status_round0"] == "DISCONNECTED_ABSTAIN")
        reverse = by_mode["lww_reverse"]
        stats["lww_entity_slots_changed"] = sum(r["control"]["entity_slots_changed_under_reverse"] for r in reverse.values())
        stats["lww_relation_slots_changed"] = sum(r["control"]["relation_slots_changed_under_reverse"] for r in reverse.values())
        stats["lww_final_prompts_changed"] = sum(by_mode["lww_overwrite"][k]["scene_code"] != r["scene_code"]
                                                  for k,r in reverse.items())
        stats["crdt_state_hash_equal"] = sum(r["control"]["state_hash_equal"] for r in by_mode["crdt_raw_reverse"].values())
        stats["crdt_scene_code_equal"] = sum(r["control"]["scene_code_equal"] for r in by_mode["crdt_raw_reverse"].values())
        out[case] = dict(modes={m:metrics(list(rr.values()), tokenizer) for m,rr in by_mode.items()}, paired=stats)
        for m, rr in by_mode.items():
            for k, r in rr.items():
                per_question.append(dict(case=case, sample_id=k, scene=scenes[k], mode=m, pred=r["predicted_answer"],
                                         answer=r["ground_truth"], correct=r["correct"], rounds=r["rounds_used"],
                                         queries=r["occlusion_queries_dispatched"], audit_status=r["audit_status_round0"]))
    (a.root / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    with (a.root / "per-question.tsv").open("w") as f:
        w = csv.DictWriter(f, list(per_question[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(per_question)


if __name__ == "__main__":
    main()
