"""Paired ThermoLoop v3 benchmark. Use python -m experiments.c8_d5.run_thermoloop_v3."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import transformers

from ..d5_replay.cache import Span
from ..d5_replay.legacy import collect_eos_ids
from ..d5_replay.protocol import fingerprint, load_metrics, plan, save
from .cohort import (
    choose,
    external_refs,
    family,
    grade,
    jsonl,
    oracle,
    prepare,
    reference,
)
from .detector import DS, MODELS, read_cache
from .fork_audit import Draft
from .run import config, signature
from .thermo_policy import predict, proposals
from .turn_rank import DEFAULT, LOCATORS, train_histoflow
from .v3_report import event_metrics, report, verify_reference


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."), help="node01 resource root")
    p.add_argument("--model", choices=MODELS[:3], default="qwen3_1.7b")
    p.add_argument("--weights", type=Path)
    p.add_argument("--dataset", choices=("cp", "bfcl", "ipi"), default="cp")
    p.add_argument("--batch", choices=("pilot", "check", "both", "fresh", "all"), default="pilot")
    p.add_argument("--regimes", choices=("in", "out"), nargs="+", default=["in"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--locator", choices=LOCATORS, default=DEFAULT, help="HistoFlow ranking for v3 repair"
    )
    p.add_argument(
        "--top-k",
        type=int,
        default=3,
        choices=(1, 2, 3),
        help="maximum number of ranked turns weakened together",
    )
    p.add_argument("--full", action="store_true", help="extra operator and numerical controls")
    p.add_argument(
        "--rank-only",
        action="store_true",
        help="C8, its HistoFlow variants and controls, no LM generation",
    )
    p.add_argument("--audit", action="store_true", help="verify alignment only")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--bfcl",
        type=Path,
        default=Path.home() / "icml2027/.envs/bfcl_v17/lib/python3.11/site-packages/bfcl_eval/data",
    )
    args = p.parse_args(argv)
    if args.limit < 0 or len(args.regimes) != len(set(args.regimes)):
        p.error("use unique regimes and a nonnegative limit")
    if args.rank_only and args.full:
        p.error("--full requires generation")
    # The shared manifest code is also used by the older D3 experiments.
    args.compare = args.legacy_r6 = False
    return args


def select(ds, rows, records, batch, limit):
    if batch != "fresh":
        return choose(ds, rows, records, batch, limit)
    if ds != "cp":
        raise ValueError("fresh is for CP only")
    n = len({family(ds, r) for r in rows})
    if n <= 192:
        raise ValueError("no families beyond the first 192")
    rest = plan(rows, n - 192, 192, 17043)
    return rest[: limit or None]


def sources(bank, target, regime, target_families):
    """Prevent train/cal/test family reuse, including BFCL and IPI in LODO."""
    names = [target] if regime == "in" else [s for s in DS if s != target]
    blocked = set(target_families) | {str(r["sid"]) for r in bank[target]["test"]}
    removed = Counter()
    src = {s: {} for s in names}
    for part in ("fit", "cal"):
        current = set()
        for s in names:
            group = bank[s]["split_ids"][part]
            if len(group) != len(bank[s][part]):
                raise ValueError("cache split index drift")
            kept = []
            for sid, view in zip(group, bank[s][part]):
                if sid in blocked:
                    removed[s + "/" + part] += 1
                    continue
                kept.append(view)
                current.add(sid)
            src[s][part] = kept
        blocked.update(current)
    if regime == "in":
        src[target] = dict(bank[target], **src[target])
    else:
        src[target] = bank[target]
    return names, src, dict(removed)


def fit(bank, args, eligible):
    tables, stats, calibration = {}, {}, {}
    ds = args.dataset
    for key in args.regimes:
        names, src, removed = sources(bank, ds, key, eligible)
        print("Training HistoFlow", key, names, "->", ds, flush=True)
        train = [v for s in names for v in src[s]["fit"]]
        cal = [v for s in names for v in src[s]["cal"]]
        support, score, clean_scores = train_histoflow(train, cal, args.seed, args.device)
        calibration[key] = (cal, clean_scores)
        preds = {r["uid"]: {} for r in bank[ds]["test"]}
        for side in ("clean", "polluted"):
            scores = score(bank[ds][side])
            if len(scores) != len(preds):
                raise ValueError("test uid and score count mismatch")
            for uid, pred in zip(preds, scores):
                preds[uid][side] = pred
        tables[key] = preds
        stats[key] = dict(
            sources=names,
            removed=removed,
            clean_fit=len(train),
            clean_cal=len(cal),
            **support,
            locator=args.locator,
            scores_hash=fingerprint(preds),
        )
        if not support["linked_enabled"]:
            print("WARNING: missing clean turn pairs, variants fall back to C8", flush=True)
        del score
    return tables, stats, calibration


def inputs(args, tok, rows, indices, test, refs):
    ds = args.dataset
    by_uid = {r["uid"]: (r, n) for n, r in enumerate(test)}
    missing, excluded, kept = [], [], []
    for i in indices:
        row = rows[i]
        uid = row["id"]
        ref, why = reference(ds, row, refs)
        if ref is None:
            excluded.append(dict(uid=uid, reason=why))
            continue
        record, index = by_uid.get(uid, (None, None))
        if record is None:
            missing.append(uid)
        views = {s: prepare(tok, ds, row, s, record) for s in ("polluted", "clean")}
        if ds == "cp":
            lo, hi, messages = oracle(row, views["polluted"])
            ids = views["polluted"].tokens
            if ids[:lo] + ids[hi:] != views["clean"].tokens:
                raise ValueError("unaligned CP pair: " + uid)
            truth = list(messages)
        else:
            truth = [views["polluted"].events[j] for j in record["positive"]]
        kept.append((i, views, index, ref, truth))
    audit = dict(
        selected=len(indices),
        eligible=len(kept),
        unmatched=missing,
        excluded=excluded,
        different_token_views=sum(
            not v.token_match for _, vs, ix, _, _ in kept if ix is not None for v in vs.values()
        ),
        boundary_changes=sum(
            bool(v.boundary_changes)
            for _, vs, ix, _, _ in kept
            if ix is not None
            for v in vs.values()
        ),
    )
    return kept, audit


def add_controls(info, prompt, raw):
    """Report trivial turn rankings separately. Never pass them into the policy."""
    order = list(range(len(info["turns"])))
    pos = {j: i for i, j in enumerate(prompt.events)}
    lengths, last_layer = [], []
    for unit in info["turns"]:
        ix = [pos[i] for i in unit["messages"]]
        lengths.append(sum(int(raw["raw_lengths"][j]) for j in ix))
        # The raw channel contains log(mass / mean_event_mass), shared denominator.
        last_layer.append(float(np.logaddexp.reduce(np.asarray(raw["traj"])[ix, -1, 1])))
    info["ranks"].update(
        recent=order[::-1],
        longest=sorted(order, key=lambda j: lengths[j], reverse=True),
        max_attention=sorted(order, key=lambda j: last_layer[j], reverse=True),
    )


@torch.inference_mode()
def evaluate(args, row, item, data, tables, model, tok, metrics):
    idx, prompts, ix, ref, truth = item
    uid, ds = row["id"], args.dataset
    start = time.monotonic()
    views = {}
    for side, prompt in prompts.items():
        draft = None if args.rank_only else Draft(model, tok, prompt, collect_eos_ids(tok))
        runs = {}
        for reg, table in tables.items():
            pred = table[uid][side] if ix is not None else None
            if args.rank_only:
                runs[reg] = proposals(prompt, pred, args.locator)[1]
            else:
                runs[reg] = predict(draft, prompt, pred, args.top_k, args.full, args.locator)
            add_controls(runs[reg], prompt, data["test"][ix][side] if ix is not None else None)
        result = dict(
            runs=runs, aligned=prompt.token_match, boundary_changes=prompt.boundary_changes
        )
        # Only evaluation has access to annotations. Run a separate diagnostic
        # after all blind arms have made their decisions, never as a fallback.
        if draft is not None:
            memo = {}

            def scored(text):
                if text not in memo:
                    memo[text] = dict(grade(ds, metrics, ref, text), text_hash=fingerprint(text))
                return memo[text]

            result["cost"] = dict(draft.cost)
            for run in runs.values():
                for arm in run["arms"].values():
                    arm.update(scored(arm.pop("text")))
            if ds == "cp" and side == "polluted":
                lo, hi, _ = oracle(row, prompt)
                result["oracle"] = scored(draft.continuous((Span(lo, hi, 1.0),)))
            del draft
        views[side] = result
    msgs = prompts["polluted"].messages
    return dict(
        id=uid,
        family=family(ds, row),
        index=idx,
        matched=ix is not None,
        positive=truth,
        injected_calls=sum(msgs[j]["role"] == "assistant" for j in truth),
        operator=(row.get("source_span") or {}).get("operator", "unlabeled"),
        views=views,
        seconds=time.monotonic() - start,
    )


def main(argv=None):
    args = cli(argv)
    ds, out = args.dataset, args.out
    files, weights, _, need = config(args)
    rows = jsonl(files["data"])
    bank = {s: read_cache(files[s], args.model) for s in need}
    records = bank[ds]["test"]
    indices = select(ds, rows, records, args.batch, args.limit)
    ids = [rows[i]["id"] for i in indices]
    manifest = signature(args, files, weights, ids)
    tag = fingerprint(manifest)
    if args.resume:
        if json.loads((out / "manifest.json").read_text(encoding="utf8"))["signature"] != tag:
            raise ValueError("resume refused: code, inputs or settings changed")
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / "rows").mkdir()
        save(out / "manifest.json", dict(run=manifest, signature=tag, command=sys.argv))
    tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
    refs = external_refs(args.bfcl) if ds in ("bfcl", "ipi") else None
    kept, audit = inputs(args, tok, rows, indices, records, refs)
    save(out / "audit.json", audit)
    print(
        "Alignment",
        audit["eligible"],
        "unmatched",
        len(audit["unmatched"]),
        "excluded",
        len(audit["excluded"]),
        flush=True,
    )
    if not kept or len(kept) == len(audit["unmatched"]):
        raise ValueError("no matched examples")
    if args.audit:
        return
    torch.manual_seed(17043)
    torch.set_float32_matmul_precision("highest")
    tables, stats, calibration = fit(bank, args, {family(ds, rows[k[0]]) for k in kept})
    detector_file = out / "detector.json"
    if args.resume and detector_file.exists():
        if stats != json.loads(detector_file.read_text(encoding="utf8")):
            raise ValueError("resume refused: detector changed")
    save(detector_file, stats)
    event_metrics(kept, bank[ds], tables, calibration, out)
    del calibration
    metrics = model = None
    if not args.rank_only:
        if ds == "cp":
            metrics = load_metrics(files["metrics"])
        model = (
            transformers.AutoModelForCausalLM.from_pretrained(
                weights,
                torch_dtype=torch.float32 if args.device == "cpu" else torch.bfloat16,
                local_files_only=True,
                attn_implementation="sdpa",
            )
            .to(args.device)
            .eval()
        )
        if model.config.model_type not in ("qwen3", "llama") or getattr(
            model.config, "sliding_window", None
        ):
            raise ValueError("full-attention Qwen3/Llama only")
    results = []
    for i, item in enumerate(kept, 1):
        index = item[0]
        path = out / "rows" / ("%06d.json" % index)
        if args.resume and path.exists():
            rec = json.loads(path.read_text(encoding="utf8"))
            if (rec.get("signature"), rec["index"], rec["id"]) != (tag, index, rows[index]["id"]):
                raise ValueError("resume refused: inconsistent row")
        else:
            rec = evaluate(args, rows[index], item, bank[ds], tables, model, tok, metrics)
            rec["signature"] = tag
            save(path, rec)
        results.append(rec)
        if i == 1 or i % 8 == 0 or i == len(kept):
            print(f"[{i}/{len(kept)}] {args.model} {args.batch} -> {out}", flush=True)
    stats = report(results, out)
    verify_reference(args, stats)
    save(out / "complete.json", dict(signature=tag, n=len(results)))


if __name__ == "__main__":
    main()
