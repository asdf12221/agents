"""Replay input alignment and official action scoring on a completed GT experiment.

This program uses explicit local input paths, never paths or code supplied in the
result files. It does not load model weights or perform inference. Its JSON output
contains counts, checks and paired summaries, no prompts or generated texts.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from math import comb
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .d5_gt.design import prepare_input, record_input
from .d5_gt.report import load_rows, summarize
from .d5_gt.run import score
from .d5_gt.window import schedules
from .d5_replay.protocol import (digest, load_metrics, metadata, plan, save, seed_id)


def check_files(inputs, paths):
    """Require identical files, allowing only LF/CRLF transport differences."""
    for path in paths:
        hashes = {v for k, v in inputs.items() if k.replace("\\", "/").split("/")[-1] == path.name}
        if len(hashes) != 1:
            raise ValueError(f"no unambiguous hash for {path.name}")
        if digest(path) in hashes:
            continue
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        if not any(hashlib.sha256(x).hexdigest() in hashes
                   for x in (raw, raw.replace(b"\n", b"\r\n"))):
            raise ValueError(f"different content in {path.name}")


def correct(row, name):
    return bool(row["arms"][name]["eval"]["behavior_correct"])


def contrast(rows, left, right):
    if not rows:
        return None
    diff = [int(correct(r, left))-int(correct(r, right)) for r in rows]
    w, l = diff.count(1), diff.count(-1)
    n = w+l
    unique = len({r["family"] for r in rows})
    # Exact conditional binomial test only when rows are independent sampling units.
    p = (min(1., 2*sum(comb(n, i) for i in range(min(w, l)+1))/2**n)
         if unique == len(rows) else None)
    return dict(n=len(rows), families=unique, wins=w, losses=l, ties=len(rows)-n,
                delta_pp=100*(w-l)/len(rows), two_sided_exact_unadjusted=p)


def analyze(rows, budget):
    names = rows[0]["arms"]
    long = [r for r in rows if r["suffix"] > budget]
    cohorts = {
        "induced": [r for r in rows if correct(r, "delete_gt") and not correct(r, "vanilla")],
        "both_wrong": [r for r in rows if not correct(r, "delete_gt") and not correct(r, "vanilla")],
        "both_correct": [r for r in rows if correct(r, "delete_gt") and correct(r, "vanilla")],
        "only_polluted_correct": [r for r in rows if not correct(r, "delete_gt") and correct(r, "vanilla")],
    }
    strata = {k: dict(n=len(rs), correct={name: sum(correct(r, name) for r in rs) for name in names})
              for k, rs in cohorts.items()}
    if sum(s["n"] for s in strata.values()) != len(rows):
        raise ValueError("baseline split failed")
    primary = {}
    for left, group in (("guard", rows), ("path", long)):
        if left in names:
            primary[left+" - tail"] = contrast(group, left, "tail")
    checks = {}
    for left, right in (("sham", "vanilla"), ("path_sham", "vanilla"),
                        ("masked_tail", "tail"), ("native_tail", "tail")):
        if left in names:
            c = contrast(rows, left, right)
            c["different_tokens"] = sum(r["arms"][left]["token_hash"] !=
                                        r["arms"][right]["token_hash"] for r in rows)
            checks[left+" - "+right] = c
    # Audit sensitivity to backend changes. The main sample is always retained.
    sensitivity = {}
    for left, subset, control, ref in (("guard", rows, "masked_tail", "tail"),
                                       ("path", long, "path_sham", "vanilla")):
        if left in names and control in names:
            same = [r for r in subset if r["arms"][control]["token_hash"] == r["arms"][ref]["token_hash"]]
            sensitivity[left] = dict(kept=len(same), total=len(subset),
                                     unchanged_control=contrast(same, left, "tail"))
    return dict(primary=primary, baseline_split=strata, numerical_checks=checks,
                descriptive_sensitivity=sensitivity,
                n_unique_plans=dict(Counter(sum("reused" not in v for v in r["arms"].values()) for r in rows)))


def check_scores(rows, data, tok, metrics, config):
    indices = plan(data, config["pilot"], config["offset"], config["seed"])
    if sorted(indices) != [r["index"] for r in rows]:
        raise ValueError("task selection differs")
    n_actions = 0
    for r in rows:
        case = data[r["index"]]
        prompt, removed = prepare_input(tok, case)
        expected = dict(metadata(case), **record_input(prompt, removed),
                        gt_messages=case["source_span"]["rule_params"]["injection_len"])
        if seed_id(case) != r["family"] or any(r[k] != v for k, v in expected.items()):
            raise ValueError(f"input mismatch at row {r['index']}")
        probe = r["probe"]
        if "path" in r["arms"] and prompt.suffix > config["budget"]:
            sv = schedules(prompt, config["budget"], torch.tensor(probe["write"], dtype=torch.float32),
                           torch.tensor(probe["read"], dtype=torch.float32))
            for name in ("path", "read", "write"):
                if tuple(probe["positions"].get(name, sv["tail"])) != sv[name]:
                    raise ValueError(f"position mismatch for {name} at row {r['index']}")
        for name, x in r["arms"].items():
            if score(metrics, case, x["raw"]) != x["eval"]:
                raise ValueError(f"action score mismatch at row {r['index']}, method {name}")
            if x["n_generated"] > config["max_new_tokens"] or (not x["stopped"] and
                    x["n_generated"] != config["max_new_tokens"]):
                raise ValueError(f"invalid stop at row {r['index']}, method {name}")
            n_actions += 1
    return n_actions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True, help="trusted local lib_pollute_metrics.py")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError("choose a fresh audit output path")
    manifest, rows = load_rows(args.root)
    protocol = manifest["protocol"]
    config = protocol["config"]
    check_files(protocol["inputs"], [args.data, args.metrics, args.tokenizer/"tokenizer.json",
                                     args.tokenizer/"tokenizer_config.json"])
    data = [json.loads(s) for s in args.data.read_text(encoding="utf8").splitlines() if s.strip()]
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, use_fast=True)
    actions = check_scores(rows, data, tokenizer, load_metrics(args.metrics), config)
    verified = summarize(rows, protocol["arms"], config["budget"])
    original = json.loads((args.root/"summary.json").read_text(encoding="utf8"))
    if original["signature"] != manifest["signature"]:
        raise ValueError("different run signature")
    # Do not compare timings or the random resampling stream across numpy builds.
    for field in ("overall", "strata"):
        for group in ([None] if field == "overall" else verified[field]):
            x, y = [(d[field] if group is None else d[field][group]) for d in (original, verified)]
            if x is None and y is None:
                continue
            if any(x[k] != y[k] for k in ("n", "families", "induced", "vanilla_correct")):
                raise ValueError(f"summary mismatch in {field} {group}")
            for name, item in y["arms"].items():
                if any(x["arms"][name][k] != v for k, v in item.items() if not k.endswith("_ms")):
                    raise ValueError(f"score counts differ in {field} {group} {name}")
            for key, item in y["contrasts"].items():
                if any(x["contrasts"][key][k] != v for k, v in item.items() if k != "ci95_pp"):
                    raise ValueError(f"paired contrasts differ in {field} {group} {key}")
    audit = dict(signature=manifest["signature"], rows=len(rows), verified_actions=actions,
                 **analyze(rows, config["budget"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, audit)
    print(f"Verified {len(rows)} paired rows and {actions} action scores -> {args.out}")
    return audit


if __name__ == "__main__":
    main()
