"""Paired R4-C8 / D5-v2 replay. Run from repository root with python -m."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers

from ..d5_gt.run_d5_opt_v2 import compute_agenttraj_gates
from ..d5_replay.engine import Detector
from ..d5_replay.protocol import digest, fingerprint, load_metrics, save
from .cohort import (
    PATHS,
    choose,
    external_refs,
    family,
    grade,
    jsonl,
    oracle,
    prepare,
    reference,
)
from .detector import (
    DS,
    MODELS,
    REFERENCE,
    WEIGHTS,
    avg_metrics,
    decisions,
    fit_c8,
    read_cache,
    summarize,
)
from .engine import Decode
from .report import legacy_grid, qk_check, report

CODE = Path(__file__).resolve().parents[2]
ALIAS = {"qwen3_1.7b": "qwen1.7b", "qwen3_4b": "qwen4b"}
OLD = {"qwen3_1.7b": "17b", "qwen3_4b": "4b"}


def cli():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."), help="existing node01 resource tree")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", choices=MODELS[:3], required=True)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--dataset", choices=DS, default="cp")
    ap.add_argument("--batch", choices=("pilot", "check", "both", "all"), default="pilot")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--limit", type=int, default=0, help="smoke only")
    ap.add_argument("--regimes", choices=("in", "out"), nargs="+", default=["in"])
    ap.add_argument("--legacy-r6", action="store_true", help="add R6-D3 legacy gate reference")
    ap.add_argument(
        "--compare", action="store_true", help="also replay historical baselines and controls"
    )
    ap.add_argument(
        "--full", action="store_true", help="also all original D3 arms and extra C8 ablations"
    )
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--audit", action="store_true", help="check cache joins and tokenizer without model generation"
    )
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--bfcl",
        type=Path,
        default=Path.home() / ("icml2027/.envs/bfcl_v17/lib/python3.11/site-packages/bfcl_eval/data"),
    )
    args = ap.parse_args()
    args.compare = args.compare or args.full or args.legacy_r6
    if (
        args.limit < 0
        or len(set(args.seeds)) != len(args.seeds)
        or len(set(args.regimes)) != len(args.regimes)
    ):
        ap.error("require unique seeds/regimes and a nonnegative limit")
    if args.legacy_r6 and (args.model not in ALIAS or args.dataset != "cp"):
        ap.error("legacy gate needs a Qwen D3 bundle on CP")
    return args


def config(args):
    ds = args.dataset
    root = args.root.resolve()
    model = args.model
    weights = args.weights or (
        root / "models" / WEIGHTS[model]
        if model in ALIAS
        else Path.home() / "icml2027/models" / WEIGHTS[model]
    )
    cache = root / "results/agentflow_traj/caches" / model
    files = dict(
        data=root / PATHS[ds],
        config=weights / "config.json",
        tokenizer=weights / "tokenizer.json",
        template=weights / "tokenizer_config.json",
    )
    if (weights / "chat_template.jinja").exists():
        files["jinja"] = weights / "chat_template.jinja"
    if ds == "cp":
        files["metrics"] = root / "third_party/Contextpollute/training/eval/lib_pollute_metrics.py"
        if model in ALIAS and args.compare:
            files["gate"] = root / f"results/contextpollute_v4_{ALIAS[model]}/v4_method_bundle.pt"
            files["rank"] = (
                root / f"results/contextpollute_v7_elegant_{ALIAS[model]}/d3_listwise_gate.pt"
            )
    if ds in ("bfcl", "ipi"):
        for p in sorted(args.bfcl.glob("**/BFCL_v4_multi_turn_*.json")):
            files[str(p.relative_to(args.bfcl))] = p
    need = DS if args.legacy_r6 or "out" in args.regimes else [ds]
    files.update({s: cache / (s + ".pt") for s in need})
    return files, weights, cache, need


def signature(args, files, weights, ids):
    opts = {k: str(v) for k, v in vars(args).items() if k not in ("out", "resume")}
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=CODE, capture_output=True, text=True)
    sources = {
        str(p.relative_to(CODE)): digest(p)
        for d in ("agentflow_traj", "c8_d5", "d5_replay", "d5_gt")
        for p in (CODE / "experiments" / d).glob("*.py")
    }
    return dict(
        options=opts,
        weights=str(weights.resolve()),
        shards={p.name: p.stat().st_size for p in sorted(weights.glob("*.safetensors"))},
        code_hash=fingerprint(sources),
        versions=[str(torch.__version__), transformers.__version__, np.__version__],
        files={k: digest(v) for k, v in files.items()},
        ids=ids,
        git=git.stdout.strip(),
    )


def gates(args, bank, cache, ids):
    ds = args.dataset
    tables, scores = {}, {}
    for regime in args.regimes:
        src = [ds] if regime == "in" else [s for s in DS if s != ds]
        metrics = {k: [] for k in ("raw_max", "log_ratio_q20")}
        for seed in args.seeds:
            print(f"Fitting C8 {src} -> {ds} seed={seed}", flush=True)
            pack = fit_c8(bank, src, [ds], seed, args.device)
            tables[f"{regime}_{seed}"] = (seed, decisions(bank, ds, pack))
            for k in metrics:
                metrics[k].append(summarize(bank, ds, pack, k))
        reference_r4 = json.loads((REFERENCE / "c8_r4.json").read_text())[args.model]
        for k, values in metrics.items():
            key = f"{ds if regime == 'in' else 'LODO'}/{ds}/{k}"
            old = reference_r4[key]
            mean = avg_metrics(values)
            scores[key] = dict(
                per_seed=values,
                mean=mean,
                old_three_seed=old,
                n=len(bank[ds]["test"]),
                delta={m: round(mean[m] - old[m], 6) for m in old}
                if args.seeds == [42, 43, 44]
                else None,
            )
    legacy, raw = {}, {}
    if args.legacy_r6:
        raw = compute_agenttraj_gates(cache, ids, device=args.device)
        for mode in ("log_ratio", "stream_affine", "raw_max"):
            key = f"AgentTraj_InDom_{mode}_a30"
            legacy["r6_" + mode + "_a30_d3_early"] = raw[key]
    return tables, legacy, scores, raw


def evaluate(ds, row, idx, prompts, cached, decoder, configs, legacy, ref, metrics, full, compare=True):
    uid = row["id"]
    gt = oracle(row, prompts["polluted"]) if ds == "cp" else None
    if gt:
        a, b, _ = gt
        ids = prompts["polluted"].tokens
        if ids[:a] + ids[b:] != prompts["clean"].tokens:
            raise ValueError("CP token deletion invariant failed")
    views = {}
    for side in ("polluted", "clean"):
        chosen = {
            name: (seed, table[uid][side] if cached is not None else None)
            for name, (seed, table) in configs.items()
        }
        # Only the legacy R6 reference duplicates its historical missing-UID fallback.
        flags = {
            name: bool(mp.get(uid, (1, 1))[int(side == "polluted")]) for name, mp in legacy.items()
        }
        p = prompts[side]
        out = decoder.view(
            p,
            cached[side] if cached else None,
            chosen,
            flags,
            gt if compare and side == "polluted" else None,
            full,
            compare,
        )
        memo = {}
        for run in out["runs"].values():
            for k, text in run["arms"].items():
                if text not in memo:
                    memo[text] = dict(grade(ds, metrics, ref, text), text_hash=fingerprint(text))
                run["arms"][k] = memo[text]
        views[side] = out
    pos = [prompts["polluted"].events[i] for i in cached["positive"]] if cached else []
    return dict(
        id=uid,
        index=idx,
        family=family(ds, row),
        kind=row.get("pollution_type"),
        matched=cached is not None,
        positive=pos,
        gt_messages=gt[2] if gt else None,
        views=views,
    )


def main():
    args = cli()
    ds, out = args.dataset, args.out
    files, weights, cache, need = config(args)
    rows = jsonl(files["data"])
    bank = {s: read_cache(files[s], args.model) for s in need}
    records = bank[ds]["test"]
    lookup = {r["uid"]: r for r in records}
    indices = choose(ds, rows, records, args.batch, args.limit)
    ids = [rows[i]["id"] for i in indices]
    manifest = signature(args, files, weights, ids)
    tag = fingerprint(manifest)
    if args.resume:
        if json.loads((out / "manifest.json").read_text(encoding="utf8"))["signature"] != tag:
            raise ValueError("resume refused: inputs, commit, versions, settings or selection changed")
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / "rows").mkdir()
        save(out / "manifest.json", dict(signature=tag, run=manifest, command=sys.argv))
    tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
    refs = external_refs(args.bfcl) if ds in ("bfcl", "ipi") else None
    kept, excluded, missing, different, shifted = [], [], [], 0, 0
    for idx in indices:
        r = rows[idx]
        uid = r["id"]
        ref, reason = reference(ds, r, refs)
        if ref is None:
            excluded.append(dict(id=uid, reason=reason))
            continue
        hit = lookup.get(uid)
        if hit is None:
            missing.append(uid)
        prompts = {k: prepare(tok, ds, r, k, hit) for k in ("polluted", "clean")}
        if hit:
            different += sum(not p.token_match for p in prompts.values())
            shifted += sum(p.boundary_changes > 0 for p in prompts.values())
        if ds == "cp":
            a, b, _ = oracle(r, prompts["polluted"])
            seq = prompts["polluted"].tokens
            if seq[:a] + seq[b:] != prompts["clean"].tokens:
                raise ValueError("invalid CP token deletion")
        kept.append((idx, prompts, ref))
    audit = dict(
        selected=len(indices),
        eligible=len(kept),
        unmatched=missing,
        excluded=excluded,
        matched_views_different_tokens=different,
        matched_views_boundary_changes=shifted,
        legacy_lodo_sid_overlap=len(
            {r["sid"] for r in records}
            & set().union(*(v["train_ids"] for s, v in bank.items() if s != ds))
        )
        if "out" in args.regimes
        else None,
    )
    save(out / "audit.json", audit)
    print(
        "Alignment",
        len(kept),
        "missing",
        len(missing),
        "excluded",
        len(excluded),
        "different token sequences",
        different,
        "boundary shifts",
        shifted,
        flush=True,
    )
    if not kept or len(kept) == len(missing):
        raise ValueError("no matched test rows")
    if args.audit:
        return
    torch.manual_seed(17043)
    torch.set_float32_matmul_precision("highest")
    configs, legacy, stats, raw = gates(args, bank, cache, ids)
    predictions = fingerprint([configs, legacy, raw])
    if args.resume and (out / "detection.json").exists():
        old = json.loads((out / "detection.json").read_text(encoding="utf8"))
        if old["predictions"] != predictions:
            raise ValueError("retrained scores changed; use a fresh output directory")
    save(out / "detection.json", dict(scores=stats, predictions=predictions))
    d3 = Detector(files["gate"], files["rank"]) if "gate" in files else None
    metrics = load_metrics(files["metrics"]) if ds == "cp" else None
    model = (
        transformers.AutoModelForCausalLM.from_pretrained(
            weights, torch_dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
        )
        .to(args.device)
        .eval()
    )
    decoder = Decode(model, tok, args.device, d3)
    results = []
    start = time.monotonic()
    for num, (idx, prompts, ref) in enumerate(kept, 1):
        row = rows[idx]
        p = out / "rows" / f"{idx:06d}.json"
        if p.exists():
            rec = json.loads(p.read_text(encoding="utf8"))
            if not args.resume or rec["signature"] != tag or rec["id"] != row["id"]:
                raise ValueError("stale or duplicate output")
        else:
            rec = evaluate(
                ds,
                row,
                idx,
                prompts,
                lookup.get(row["id"]),
                decoder,
                configs,
                legacy,
                ref,
                metrics,
                args.full,
                args.compare,
            )
            rec["signature"] = tag
            save(p, rec)
        results.append(rec)
        if num == 1 or num % 5 == 0 or num == len(kept):
            print(f"{num}/{len(kept)} elapsed={time.monotonic() - start:.0f}s", flush=True)
    old = None
    if args.compare and ds == "cp" and args.model in OLD and args.batch in ("pilot", "both", "all"):
        archive = args.root / f"outputs/d5-opt-v2-{OLD[args.model]}-paired96/rows.json"
        if archive.exists():
            old = json.loads(archive.read_text(encoding="utf8"))
    report(results, ds, out, old)
    if raw:
        previous = None
        if old and {r["id"] for r in old} == {r["id"] for r in results}:
            summary_path = archive.with_name("summary.json")
            if summary_path.exists():
                previous = json.loads(summary_path.read_text(encoding="utf8"))["gated_closed_loop"]
        legacy_grid(results, raw, out, previous)
    if args.compare and ds == "cp" and args.model == "qwen3_1.7b":
        save(out / "qk_check.json", qk_check(results, args.root))
    save(
        out / "complete.json",
        dict(signature=tag, n=len(results), families=len(set(r["family"] for r in results))),
    )


if __name__ == "__main__":
    main()
