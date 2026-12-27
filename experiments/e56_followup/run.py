"""Qwen3-1.7B follow-up. Read-only use of a completed E56 pilot."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import time
import torch
import transformers

from ..c8_d5.cohort import jsonl, family
from ..c8_d5.detector import read_cache, NativeTrajExtractor
from ..c8_d5.run import config, signature
from ..c8_d5.run_thermoloop_v3 import inputs, select
from ..d5_replay.protocol import load_metrics
from ..d5_replay.legacy import collect_eos_ids
from ..e56.sources import sha, stable, read
from ..e56.run import verify_cache
from .io import write, bind, cached
from .length import extra_cases, reformat, extract, Unsupported
from .repair import evaluate
from .report import report, crossover
from .scores import restore, frozen_scores, FROZEN

STAGES = ("smoke", "smoke-shift", "check", "fresh", "shift", "stress", "extra", "pilot")
MODEL = "qwen3_1.7b"


def initialize(a):
    a.model, a.dataset, a.device = MODEL, "cp", "cuda:0"
    a.regimes, a.weights, a.compare, a.legacy_r6 = ["in"], None, False, False
    a.work = a.work.resolve()
    old = a.work / "results" / (MODEL + "-pilot-s42")
    anchor = read(old / "manifest.json")
    prev = anchor["run"]
    if (
        stable(prev) != anchor["signature"]
        or prev["smoke"]
        or anchor["signature"] != read(old / "complete.json")["signature"]
    ):
        raise ValueError("Need an intact completed E56 pilot")
    files, weights, _, _ = config(a)
    files["val"] = files["data"].with_name("val.jsonl")
    files["pool"] = a.work / "pool" / "manifest.json"
    meta = signature(a, files, weights, prev["ids"])
    meta["weight_hashes"] = {p.name: sha(p) for p in weights.glob("*.safetensors")}
    for key in ("shards", "weight_hashes", "versions", "files", "code_hash"):
        if meta[key] != prev[key]:
            raise ValueError("Pilot inputs changed: " + key)
    index = files["pool"].with_name("index.json")
    if sha(index) != read(files["pool"])["files"][index.name]:
        raise ValueError("Pool index changed")
    pool = read(index)
    rows = jsonl(files["data"])
    verify_cache(files["cp"], jsonl(files["val"]), rows, pool)
    bank = read_cache(files["cp"], MODEL)
    lookup = {r["uid"]: i for i, r in enumerate(bank["test"])}
    splits = {
        s: select("cp", rows, bank["test"], s, 0) for s in ("pilot", "check", "fresh")
    }
    flat = sum(splits.values(), [])
    fam = [family("cp", rows[i]) for i in flat]
    if (
        len(set(fam)) != len(flat)
        or set(fam) & set(map(str, bank["train_ids"]))
        or list(map(len, splits.values())) != [96, 96, 136]
        or [rows[i]["id"] for i in splits["pilot"]] != prev["ids"]
    ):
        raise ValueError("Source plan drift")
    splits["extra"] = extra_cases(
        rows,
        set(fam[:96]),
        {rows[i]["id"] for i in flat},
        {r["uid"]: r for r in bank["test"]},
    )
    fits, stored, hashes = restore(a.work, old, bank, a.device)
    identity = {
        k: v for k, v in prev.items() if k not in ("ids", "options", "smoke", "git")
    }
    feature_key = stable([identity, a.device, a.model])
    train = read(old / "training.json")
    if stable([feature_key, train, 42, 90]) != read(old / "complete.json")["train_key"]:
        raise ValueError("Training manifest changed")
    paths = Path(__file__).parent
    source = {
        str(p.relative_to(paths.parent)): sha(p)
        for d in (paths, paths.parent / "e56")
        for p in d.glob("*.py")
    }
    run = dict(
        anchor=anchor["signature"],
        checkpoints=hashes,
        code=source,
        model=a.model,
        inputs=prev["files"],
        shards=prev["weight_hashes"],
        device=a.device,
        versions=meta["versions"],
        plan={s: [rows[i]["id"] for i in v] for s, v in splits.items()},
    )
    tag = bind(a.out, run)
    print("validated", tag, "cohorts", {s: len(v) for s, v in splits.items()})
    return dict(
        files=files,
        weights=weights,
        bank=bank,
        lookup=lookup,
        rows=rows,
        splits=splits,
        fits=fits,
        stored=stored,
        tag=tag,
        old=old,
        pool=pool,
        train=train["ids"],
        cache=a.work / "features" / feature_key[:32],
    )


def components(a, c, stage, indices):
    key = [
        c["lookup"][c["rows"][i]["id"]]
        for i in indices
        if c["rows"][i]["id"] in c["lookup"]
    ]
    obj = cached(
        a.out / stage / "scores.json",
        stable([c["tag"], stage, key]),
        lambda: frozen_scores(c["fits"], c["bank"], key, c["stored"]),
    )
    print(stage, "component replay", obj["checks"])
    return obj["values"]


def anchor_comparison(row, old):
    path = old / "rows" / ("%06d.json" % row["index"])
    ref = read(path)
    if (
        ref["uid"] != row["uid"]
        or ref["signature"] != read(old / "complete.json")["signature"]
    ):
        raise ValueError("Invalid archived row")
    drift = []
    for side in ("clean", "polluted"):
        for name in FROZEN:
            if ref[side]["loc"][name]["selected"] != row[side]["loc"][name]["selected"]:
                raise ValueError("Fused selector disagrees with original row")
        for arm in ["vanilla"] + [
            n + "_" + p for n in FROZEN for p in ("strict", "fork")
        ]:
            if ref[side]["arms"][arm] != row[side]["arms"][arm]:
                drift.append([side, arm])
    return drift


def natural(a, c, stage, indices):
    dest = a.out / stage
    if not indices:
        write(dest / "summary.json", dict(n=0))
        return
    scores = components(a, c, stage, indices)
    rows, bank, finished = c["rows"], c["bank"], []
    for j, i in enumerate(indices, 1):

        def run():
            kept, audit = inputs(a, c["tok"], rows, [i], bank["test"], None)
            if len(kept) != 1:
                raise ValueError(str(audit))
            item = kept[0]
            ix = item[2]
            lengths = {
                s: bank["test"][ix][s]["raw_lengths"]
                if ix is not None
                else [p.bounds[k][1] - p.bounds[k][0] for k in p.events]
                for s, p in item[1].items()
            }
            result = evaluate(
                item,
                c["model"],
                c["tok"],
                c["eos"],
                scores[str(ix)] if ix is not None else None,
                lengths,
                c["metrics"],
            )
            if stage in ("pilot", "smoke"):
                result["archived_drift"] = anchor_comparison(result, c["old"])
            return result

        row = cached(
            dest / "rows" / ("%06d.json" % i),
            stable([c["tag"], stage, rows[i]["id"]]),
            run,
        )
        finished.append(row)
        if j == 1 or j % 4 == 0 or j == len(indices):
            print(
                stage,
                "generated pairs",
                j,
                "/",
                len(indices),
                "elapsed",
                round(time.monotonic() - c["start"]),
            )
    report(finished, dest, stage)
    if stage in ("pilot", "smoke"):
        write(
            dest / "drift.json",
            {r["uid"]: r["archived_drift"] for r in finished if r["archived_drift"]},
        )


def stress(a, c, smoke):
    dest = a.out / ("smoke/stress" if smoke else "stress")
    ids = c["splits"]["pilot"] if smoke else c["splits"]["check"] + c["splits"]["fresh"]
    rows = c["rows"]
    quota = 1 if smoke else 64

    def enroll():
        keep, failures = [], Counter()
        for i in sorted(ids, key=lambda i: stable(["crossover", 17043, rows[i]["id"]])):
            try:
                reformat(rows[i], c["tok"])
            except Unsupported as exc:
                failures[str(exc)] += 1
                continue
            keep.append(i)
            if len(keep) == quota:
                break
        if not keep:
            raise ValueError(f"No eligible crossover: {failures}")
        return dict(
            enrolled=keep, rejected=dict(failures), population=len(ids), quota=quota
        )

    plan = cached(dest / "enrollment.json", stable([c["tag"], "stress", smoke]), enroll)
    print("crossover enrollment", plan)
    blocks = {}
    for i in plan["enrolled"]:
        variants = reformat(rows[i], c["tok"])
        group = {}
        for fmt, (row, views, truth, diag) in variants.items():

            def run():
                stream = extract(views, c["ext"], row["current_tools"], c["fits"])
                item = i, {k: v[0] for k, v in views.items()}, i, row, list(truth)
                result = evaluate(
                    item,
                    c["model"],
                    c["tok"],
                    c["eos"],
                    stream,
                    {k: v[1] for k, v in views.items()},
                    c["metrics"],
                )
                result.update(intervention=diag, scores=stream)
                return result

            group[fmt] = cached(
                dest / fmt / "rows" / ("%06d.json" % i),
                stable([c["tag"], smoke, fmt, rows[i]["id"], diag]),
                run,
            )
            print("crossover", len(blocks) + 1, "/", len(plan["enrolled"]), fmt)
        blocks[family("cp", rows[i])] = group
    crossover(blocks, dest)


def main():
    p = argparse.ArgumentParser()
    for name in ("work", "root", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--stage", choices=STAGES, required=True)
    a = p.parse_args()
    if a.work.resolve() in (a.out.resolve(), *a.out.resolve().parents):
        raise ValueError("Results must be isolated from the E56 input tree")
    start = time.monotonic()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(17043)
    if torch.cuda.device_count() != 1:
        raise ValueError("Select a single available GPU")
    torch.cuda.set_per_process_memory_fraction(0.32, 0)
    print("initializing", a.stage, torch.cuda.get_device_name(0))
    c = initialize(a)
    stage, smoke = a.stage, a.stage == "smoke"
    c["start"] = start
    c["tok"] = transformers.AutoTokenizer.from_pretrained(
        c["weights"], local_files_only=True, use_fast=True
    )
    if torch.cuda.mem_get_info()[0] < 8750 * 1024**2:
        print("GPU is now occupied, retrying later")
        raise SystemExit(75)
    c["model"] = (
        transformers.AutoModelForCausalLM.from_pretrained(
            c["weights"],
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to(a.device)
        .eval()
    )
    c["ext"] = NativeTrajExtractor(c["model"], c["tok"], n_depth=8, max_length=8192)
    if list(c["ext"].checkpoints) != list(c["bank"]["meta"]["checkpoints"]):
        raise ValueError("Backbone depth mismatch")
    c["eos"] = collect_eos_ids(c["tok"])
    c["metrics"] = load_metrics(c["files"]["metrics"])
    if smoke:
        natural(a, c, stage, c["splits"]["pilot"][:1])
    elif stage in c["splits"]:
        natural(a, c, stage, c["splits"][stage])
    if smoke or stage == "stress":
        stress(a, c, smoke)
    if stage in ("smoke-shift", "shift"):
        from .shift import run_shift

        smoke = stage == "smoke-shift"
        splits = ["smoke"] if smoke else ["check", "fresh"]
        groups = {
            s: (c["splits"]["pilot"][:10] if smoke else c["splits"][s]) for s in splits
        }
        scores = {
            s: components(a, c, "smoke/diag" if smoke else s, v)
            for s, v in groups.items()
        }
        run_shift(a, c, groups, scores, smoke)
    info = dict(
        stage=stage,
        signature=c["tag"],
        seconds=round(time.monotonic() - start),
        peak_mib=round(torch.cuda.max_memory_allocated() / 1024**2),
    )
    write(a.out / stage / "complete.json", info)
    print("completed", info)


if __name__ == "__main__":
    try:
        main()
    except torch.cuda.OutOfMemoryError:
        import traceback

        traceback.print_exc()
        raise SystemExit(75)
