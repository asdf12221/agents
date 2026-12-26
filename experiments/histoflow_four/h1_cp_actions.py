"""Two-stage ContextPollute pilot. Frozen rankings, then offline JSON generation."""
from __future__ import annotations

import argparse
from copy import copy
from pathlib import Path

from .cache import dump, load, read_cache, checksums
from .data import canonical, digest, family, record, read_jsonl, changed
from .h1 import Events
from .h1_residual import pair_indices, rank_first
from .h1_trials import model_args, start_run, open_model, generate, decode
from .probe import render

INSTRUCTION = ('\nFor this offline next-action test, return exactly one JSON object with two keys: '
               '"name" for the next available tool name and "arguments" for its JSON arguments '
               'object. Do not output prose, a wrapper, or a code fence. Do not execute anything.')


def grade(output, gold):
    obj = decode(output)
    valid = (isinstance(obj, dict) and set(obj) == {"name", "arguments"}
             and isinstance(obj["name"], str) and isinstance(obj["arguments"], dict))
    tool = valid and obj["name"] == gold["tool_name"]
    try:
        exact = tool and canonical(obj["arguments"]) == canonical(gold["arguments"])
    except ValueError:
        exact = valid = False
    return dict(correct=int(exact), valid=int(valid), tool=int(tool), stopped=int(output["stopped"]))


def subset(rows, groups, skip=0):
    if groups < 0 or skip < 0 or (skip and not groups):
        raise ValueError("Negative group limit")
    if not groups:
        return rows
    keys = sorted({r["sid"] for r in rows}, key=lambda s: digest(["cp-pilot-17041", s]))
    if groups + skip > len(keys):
        raise ValueError("Not enough families")
    return [min((r for r in rows if r["sid"] == sid), key=lambda r: digest(["one", r["uid"]]))
            for sid in keys[skip:skip+groups]]


def choose(column, ranked, view, positives):
    pairs = [tuple(p) for p in ranked[column+"_pairs"]]
    if pairs != pair_indices(Events.parse(view)):
        raise ValueError("Mismatch between scores and original spans")
    key = ranked["sid"]
    pol = ranked[column]
    picks = {}
    for name in ("residual", "link", "longest"):
        j = pol[name]["pair"]
        picks[name] = j if pol[name]["alarm"] else None
        picks[name+"_force"] = j
    picks["random"] = rank_first([0]*len(pairs), ["control", key])
    picks["same_gate_random"] = picks["random"] if picks["residual"] is not None else None
    active = picks["residual_force"]
    lengths = [z[4] for z in view["context"]]
    matched = []
    for j, pair in enumerate(pairs):
        if active is None or j == active:
            continue
        if all(max(lengths[a], lengths[b]) <= 1.25*min(lengths[a], lengths[b])
               for a, b in zip(pair, pairs[active])):
            matched.append(j)
    picks["matched"] = (matched[rank_first([0]*len(matched), ["matched", key])] if matched else None)
    # Oracle index is never used to select an operational arm.
    edited = [j for j, pair in enumerate(pairs) if set(pair) & set(positives)]
    picks["known_edit"] = edited[0] if edited else None
    spans = [()] + [pairs[j] for j in sorted({x for x in picks.values() if x is not None})]
    index = {name: spans.index(pairs[j]) if j is not None else 0 for name, j in picks.items()}
    return spans, index


def render_aligned(probe, prompt, view):
    old = render(probe.tok, prompt, probe.device, probe.max_length, False)
    if (old.events.sum(1).tolist() != [z[4] for z in view["context"]]
            or old.ids.size(1) != view["tokens"]):
        raise ValueError("Probe length mismatch")
    p = copy(prompt)
    p["request"] += INSTRUCTION
    x = render(probe.tok, p, probe.device, probe.max_length, False)
    end = int(old.events.any(0).nonzero()[-1].item())+1
    if (not old.events[:, :end].equal(x.events[:, :end]) or not old.ids[:, :end].equal(x.ids[:, :end])
            or x.events[:, end:].any()):
        raise ValueError("Generation changed the cached history")
    return x


def run(args):
    preds = read_jsonl(args.scores/"policies.jsonl")
    meta = load(args.scores/"manifest.json")
    raw, info, _ = read_cache(args.cache)
    if (meta["dataset"] != "cp" or meta["source"] != digest(info)
            or digest(preds) != meta["prediction_sha"]):
        raise ValueError("Wrong CP cache or policy file")
    by_id = {r["uid"]: r for r in raw if r["split"] == "test"}
    sig = info["signature"]
    if (checksums(args.model/name for name in sig["files"]) != sig["files"]
            or {p.name: p.stat().st_size for p in args.model.glob("*.safetensors")} !=
               {k: v[0] for k, v in sig["weights"].items()}
            or "torch."+args.dtype != sig["dtype"]):
        raise ValueError("Use the original model and precision")
    dataset = read_jsonl(args.test)
    examples = {r["id"]: r for r in dataset}
    if len(examples) != len(dataset):
        raise ValueError("Duplicate CP ids")
    plan = subset(preds, args.groups, args.skip_groups)
    tag = start_run(args, dict(protocol="cp", scores=digest(meta), subset=digest([r["uid"] for r in plan]),
                               test_hash=digest(dataset), verify=args.verify,
                               module=checksums([Path(__file__)])))
    probe = open_model(args)
    verified = 0
    for i, pred in enumerate(plan):
        path = args.out/"rows"/f"{i:06d}.json"
        row, orig = by_id[pred["uid"]], examples[pred["uid"]]
        gold = orig["gold_action"]
        if gold["decision"] != "CALL_TOOL" or not isinstance(gold["arguments"], dict):
            raise ValueError("Need an independent tool call target")
        c, a = record(orig)
        p, b = record(orig, True)
        if (digest(c) != row["clean_hash"] or family(orig) != row["sid"] or row["sid"] != pred["sid"]
                or a != row["clean_pos"] or b != row["polluted_pos"] or p["request"] != c["request"]
                or set(changed(c, p)) != set(row["positive"])):
            raise ValueError("Mismatched CP labels or inputs")
        if path.exists():
            result = load(path)
            if result["uid"] != pred["uid"] or result["signature"] != tag:
                raise ValueError("Mismatched cached action")
            verified += sum(result[k]["verified"] for k in ["clean", "polluted"])
            continue
        result = dict(uid=row["uid"], sid=row["sid"], signature=tag)
        for col, prompt in (("clean", c), ("polluted", p)):
            obs = row[col]
            spans, index = choose(col, pred, obs, row["positive"] if col=="polluted" else [])
            x = render_aligned(probe, prompt, obs)
            verify = verified < args.verify
            # Bound KV memory on long transcripts without changing tokens or span masks.
            width = 3 if x.ids.size(1) > 5500 else 5
            answers = []
            for lo in range(0, len(spans), width):
                answers.extend(generate(probe.model, probe.tok, x, spans[lo:lo+width],
                                        args.retention, args.max_new, verify and lo == 0))
            verified += int(verify)
            result[col] = dict(index=index, spans=spans, answers=answers,
                               outcomes=[grade(z, gold) for z in answers], verified=verify)
        dump(path, result)
        print(i+1, "/", len(plan), flush=True)
    dump(args.out/"complete.json", dict(n=len(plan), groups=len({r["sid"] for r in plan}),
                                       manifest_sha=tag, verified=verified))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    model_args(p)
    p.set_defaults(max_new=96)
    for name in ("cache", "scores", "test"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--groups", type=int, default=0, help="0 uses all rows; positive uses one per selected family")
    p.add_argument("--skip-groups", type=int, default=0, help="Exclude this many initial sampled families")
    p.add_argument("--verify", type=int, default=2)
    run(p.parse_args())
