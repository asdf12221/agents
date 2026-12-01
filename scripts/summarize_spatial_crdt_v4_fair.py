#!/usr/bin/env python3
"""Validate matched image and Patch inventories, then score paired QA and payloads."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
from math import comb, ceil
from pathlib import Path
from statistics import mean
import sys

from summarize_spatial_crdt_v4 import digest, load, read, strict_json
from summarize_spatial_crdt_v4_step2 import analyze

MODES = ("single_view", "nl_debate", "commcp_gate", "lww_overwrite", "spatial_crdt_full", "centralized_concat", "crdt_raw")
CASES = {"egoteam-2": 16, "egoteam-3": 16, "egoteam-4": 16, "rendered40": 40}
PAIRS = (("spatial_crdt_full", "single_view"), ("spatial_crdt_full", "nl_debate"),
         ("spatial_crdt_full", "commcp_gate"), ("spatial_crdt_full", "lww_overwrite"),
         ("spatial_crdt_full", "centralized_concat"), ("crdt_raw", "lww_overwrite"),
         ("spatial_crdt_full", "crdt_raw"), ("commcp_gate", "crdt_raw"))


def selected(calls, role):
    for i, c in enumerate(calls):
        if c["role"] == role and c.get("selected"):
            raw = c["raw"]
            if not c["accepted"]:
                assert c["retry"] and calls[i-1]["role"] == role and calls[i-1]["agent"] == c["agent"]
                raw = calls[i-1]["raw"]
            yield c, raw


def assess(row, sample, tokenize, thresholds, validators, parse):
    mode, calls = row["mode"], row["calls"]
    owned = {a.agent_id: a.image_paths for a in sample.agents}
    anchor = sample.agents[0].image_paths
    final = [c for c in calls if c["role"] == "final_answer"]
    assert len(final) == 1 and calls[-1] is final[0]
    peers = [path for agent in sample.agents[1:] for path in agent.image_paths]
    assert final[0]["images"] == (anchor + peers if mode == "centralized_concat" else anchor)
    for c in calls[:-1]:
        assert c["role"] in ("patch_round0", "patch_repair", "nl_debate_turn")
        assert c["images"] == owned[c["agent"]]
    tally = Counter()
    wire = []
    if mode == "nl_debate":
        hist = []
        for i, c in enumerate(calls[:-1]):
            assert c["agent"] == sample.agents[i % len(owned)].agent_id and c["round"] == i // len(owned)
            prior = "\n".join(hist)
            if prior:
                assert f"Prior team messages:\n{prior}\n" in c["user_prompt"]
                tally["nl_transcript_context_tokens"] += tokenize(prior)
            hist.append(f"[{c['agent']} r{c['round']}]: {c['raw']}")
        assert len(hist) == 2 * len(owned)
        assert "Team discussion:\n" + "\n".join(hist) in final[0]["user_prompt"]
        tally["nl_transcript_context_tokens"] += tokenize("\n".join(hist))
        wire.extend(hist)
    elif mode == "commcp_gate":
        seen = []
        assert all(c["role"] == "patch_round0" for c in calls[:-1])
        for c in calls[:-1]:
            seen.append(c["agent"])
            parsed = parse(c["agent"], 0, c["raw"])
            assert not parsed.view_summary and [op.to_dict() for op in parsed.ops] == c["effective_ops"]
            assert bool(parsed.ops) != c.get("no_upload", False)
            for letter, prob, kept in c["gate"].values():
                assert letter in "ABCD" and 0 <= prob <= 1 and kept == (letter in thresholds and prob >= thresholds[letter])
                tally["gate_candidates"] += 1
                tally["gate_qualified"] += kept
            passed = {k for k, (_, _, keep) in c["gate"].items() if keep}
            for op in parsed.ops:
                args = op.args
                if op.op == "add_entity":
                    assert args["entity_id"] in passed
                    tally["gate_entities_sent"] += 1
                elif op.op == "assert_relation":
                    assert {args["subject_id"], args["object_id"]} <= passed
                elif op.op == "link_alias":
                    assert {args["entity_a"], args["entity_b"]} <= passed
                else:
                    raise ValueError(f"Unfiltered opcode: {op.op}")
            if parsed.ops:
                wire.append(c["raw"])
            else:
                tally["gate_empty_uploads"] += 1
        assert seen == list(owned)
    elif mode in ("crdt_raw", "lww_overwrite", "spatial_crdt_full"):
        for role in ("patch_round0", "patch_repair"):
            emitted = list(selected(calls, role))
            if role == "patch_round0":
                # LWW clones the selected result. In case of a rejected retry, the equivalent
                # original fallback is represented by the raw trace, validated outside assess.
                assert [c["agent"] for c, _ in emitted] == list(owned)
            for c, raw in emitted:
                wire.append(raw)
                tally[f"{role}_selected"] += 1
                tally[f"{role}_selected_with_ops"] += bool(c["effective_ops"])
                tally[f"{role}_selected_schema_ok"] += validators(
                    row["schema_mode"], True).is_valid(strict_json(raw))
        if mode in ("crdt_raw", "spatial_crdt_full"):
            tally.update(analyze(row, validators, tokenize)["counts"])
            for c in calls:
                if c["role"] == "patch_repair" and not c["retry"]:
                    tally["repair_request_tokens"] += tokenize(c["user_prompt"])
        tally.update(row.get("control", {}))
    elif mode == "centralized_concat":
        tally["peer_image_bytes"] = sum(Path(p).stat().st_size for p in peers)
        tally["peer_images"] = len(peers)
    else:
        assert len(calls) == 1
    tally["answer_schema_ok"] = validators("final", tuple(sorted(row["options"]))).is_valid(strict_json(final[0]["raw"]))
    count = sum(tokenize(x) for x in wire)
    return dict(sample_id=row["sample_id"], mode=mode, category=sample.category, correct=row["correct"],
                answer=row["predicted_answer"], gold=row["ground_truth"], n_agents=len(owned),
                missing=row["missing_answer"], upload_tokens=count, upload_bytes=sum(len(x.encode("utf8")) for x in wire),
                final_context_tokens=tokenize(final[0]["user_prompt"]), audit=row["audit_status_round0"],
                repaired=row["rounds_used"] > 1 and mode == "spatial_crdt_full",
                occlusion_dispatched=row["occlusion_queries_dispatched"], counts=dict(tally),
                geometry=row.get("geometry_counts", {}))


def pair(a, b):
    assert a.keys() == b.keys()
    flips = Counter()
    for k in a:
        x, y = a[k], b[k]
        flips["wins"] += x["correct"] and not y["correct"]
        flips["losses"] += y["correct"] and not x["correct"]
        flips["both_correct"] += x["correct"] and y["correct"]
        flips["both_wrong"] += not x["correct"] and not y["correct"]
    n = flips["wins"] + flips["losses"]
    p_exact = min(1.0, 2 * sum(comb(n, i) for i in range(min(flips["wins"], flips["losses"])+1)) / 2**n)
    return dict(flips, delta_pp=100*(flips["wins"]-flips["losses"])/len(a),
                mcnemar_p_unadjusted=p_exact, mean_upload_delta=mean(a[k]["upload_tokens"]-b[k]["upload_tokens"] for k in a))


def summarize(group):
    cost = sorted(g["upload_tokens"] for g in group)
    c, geo = Counter(), Counter()
    for g in group:
        c.update(g["counts"])
        geo.update({k:v for k,v in g["geometry"].items() if isinstance(v, (int, float))})
    return dict(n=len(group), correct=sum(g["correct"] for g in group), missing=sum(g["missing"] for g in group),
                mean_upload_tokens=mean(cost), median_upload_tokens=mean(cost[(len(cost)-1)//2:len(cost)//2+1]),
                p90_upload_tokens=cost[ceil(.9*len(cost))-1], upload_at_most_300=sum(x<=300 for x in cost),
                mean_upload_bytes=mean(g["upload_bytes"] for g in group),
                mean_final_context_tokens=mean(g["final_context_tokens"] for g in group),
                repaired=sum(g["repaired"] for g in group), occlusion_dispatched=sum(g["occlusion_dispatched"] for g in group),
                audit_status=dict(Counter(g["audit"] for g in group)), counts=dict(c), geometry=dict(geo))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--source", type=Path, default=Path("evaluation/spatial_crdt_v4_step2"))
    p.add_argument("--cases", nargs="+", choices=tuple(CASES), default=list(CASES))
    p.add_argument("--partial", action="store_true", help="Only read completed shards; keep outputs distinct")
    args = p.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    from jsonschema import Draft7Validator
    from tokenizers import Tokenizer
    from spatial_crdt.datasets import load_mario_jsonl
    from spatial_crdt.patches import get_compact_patch_json_schema, get_final_answer_json_schema, parse_patch_text

    def validator(spec):
        return Draft7Validator(spec["schema"])

    @lru_cache
    def validators(schema, compact_or_choices):
        return validator(get_final_answer_json_schema(list(compact_or_choices)) if schema == "final"
                         else get_compact_patch_json_schema(schema))

    calibration_file = args.root/"commcp-qwen-calibration.json"
    cal = json.loads(calibration_file.read_text())
    summary = {}
    tsv = []
    config_signature = None
    nested = {}
    for case in args.cases:
        rows, configs = load(args.root/case, args.source, CASES[case], args.partial)
        by_id = defaultdict(dict)
        for cfg in configs:
            signature = {k: cfg[k] for k in ("model", "model_config_sha256", "runner_sha256",
                         "control_code_sha256", "versions", "calibration_sha256", "backend_sha256")}
            if config_signature is None:
                config_signature = signature
            assert config_signature == signature
            assert cfg["poses"] == ["none"] and cfg["calibration_sha256"] == digest(calibration_file)
            assert set(cfg["modes"]) == set(MODES)
        model_tokenizer = Path(configs[0]["model"])/"tokenizer.json"
        assert digest(model_tokenizer) == cal["tokenizer_sha256"] == configs[0]["model_config_sha256"]["tokenizer.json"]
        tokenizer = Tokenizer.from_file(str(model_tokenizer))
        tokenize = lru_cache(maxsize=32768)(lambda x: len(tokenizer.encode(x, add_special_tokens=False).ids))
        samples = {s.sample_id:s for s in load_mario_jsonl(configs[0]["manifest"], dataset_name=configs[0]["dataset"])}
        for row in rows.values():
            assert row["missing_answer"] == (row["predicted_answer"] is None)
            by_id[row["sample_id"]][row["mode"]] = row
        scores = {mode: {} for mode in MODES}
        for sid, modes in by_id.items():
            raw = list(selected(modes["crdt_raw"]["calls"], "patch_round0"))
            full = list(selected(modes["spatial_crdt_full"]["calls"], "patch_round0"))
            lww = [c for c in modes["lww_overwrite"]["calls"] if c.get("selected")]
            gated = [c for c in modes["commcp_gate"]["calls"] if c.get("selected")]
            assert len(raw) == len(full) == len(lww) == len(gated) == len(samples[sid].agents)
            for (origin, wire), (f, fwire), l, g in zip(raw, full, lww, gated):
                assert origin["agent"] == f["agent"] == l["agent"] == g["agent"]
                assert wire == fwire == g["proposed_raw"]
                assert origin["raw"] == l["raw"] and origin["effective_ops"] == l["effective_ops"] == f["effective_ops"]
                assert g["images"] == origin["images"]
                if not l["accepted"]:
                    # Rehydrate the original selected fallback for wire accounting only.
                    l.update(accepted=True, raw=wire)
            assert modes["crdt_raw"]["wire_bytes_total"] == modes["lww_overwrite"]["wire_bytes_total"]
            for mode in MODES:
                data = assess(modes[mode], samples[sid], tokenize, cal["thresholds"], validators, parse_patch_text)
                scores[mode][sid] = data
                tsv.append(dict(case=case, **data))
        if case.startswith("egoteam-"):
            nested[case] = {r["id"]: r for r in read(Path(configs[0]["manifest"]))}
        summary[case] = dict(groups={m:summarize(list(rows.values())) for m, rows in scores.items()},
                             paired={f"{a} vs {b}":pair(scores[a], scores[b]) for a,b in PAIRS},
                             same_round0_checked=len(by_id), image_inventory_checked=len(by_id)*len(MODES))
    if len(nested) == 3:
        two, three, four = (nested[f"egoteam-{i}"] for i in (2, 3, 4))
        assert two.keys() == three.keys() == four.keys()
        for k, r in two.items():
            other = (three[k], four[k])
            assert all(all(x[field] == r[field] for field in ("question", "answer", "options", "t")) for x in other)
            assert r["images"] == three[k]["images"][:2] == four[k]["images"][:2]
            assert three[k]["images"] == four[k]["images"][:3]
    suffix = "-partial" if args.partial else ""
    (args.root/f"summary{suffix}.json").write_text(json.dumps(dict(results=summary, config=config_signature),
                                                              ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    with (args.root/f"per-question{suffix}.tsv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(tsv[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in tsv:
            w.writerow({k:json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, dict) else v for k,v in r.items()})
    for case, result in summary.items():
        print(case, {k:(v["correct"], v["n"], round(v["mean_upload_tokens"],1)) for k,v in result["groups"].items()})


if __name__ == "__main__":
    main()
