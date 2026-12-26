"""Immutable extraction config, per-pair checkpoints and split inspection."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from .data import canonical, controlled, digest, plan, read_jsonl


def dump(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(canonical(obj) + "\n", encoding="utf-8")
    temp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def version():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def checksums(files):
    return {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files}


def make_plan(args):
    if min(args.train_groups, args.test_groups) < 0:
        raise ValueError("Group limits must be nonnegative")
    if args.controlled:
        if args.train or args.test:
            raise ValueError("Use either --controlled or a JSONL pair")
        train = controlled(args.train_groups or 64, "train", args.split_seed)
        test = controlled(args.test_groups or 32, "test", args.split_seed)
    elif args.train and args.test:
        train, test = read_jsonl(args.train), read_jsonl(args.test)
    else:
        raise ValueError("Supply --train and --test JSONL or --controlled")
    rows = plan(train, test, args.split_seed, args.train_groups, args.test_groups, args.strip_templates)
    stats = {"train_rows_raw": len(train), "test_pairs_raw": len(test),
             "rows": Counter(r["split"] for r in rows),
             "families": {s: len({r["sid"] for r in rows if r["split"] == s})
                          for s in ("fit", "cal", "test")},
             "test_positives_per_pair": dict(sorted(Counter(
                 str(len(r["positive"])) for r in rows if r["split"] == "test").items()))}
    return rows, stats


def extract(args):
    from .probe import Probe, Unusable
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows, stats = make_plan(args)
    print(canonical(stats), flush=True)
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    path = args.model.resolve(strict=True)
    dtype = getattr(torch, args.dtype) if args.dtype != "auto" else (
        torch.bfloat16 if args.device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    if not tok.is_fast:
        raise ValueError("Use a fast tokenizer for exact event offsets")
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=dtype, attn_implementation="eager", local_files_only=True,
        trust_remote_code=False).to(args.device)
    probe = Probe(model, tok, max_length=args.max_length, chunk=args.chunk, delta=args.delta,
                  prefill=args.prefill, layers=args.layers)
    signature = dict(schema=1, source=checksums(Path(__file__).with_name(name)
                                              for name in ("data.py", "probe.py", "cache.py")),
                     model=str(path), model_revision=args.revision,
                     files=checksums(path / name for name in ("config.json", "tokenizer.json",
                                     "tokenizer_config.json", "chat_template.jinja") if (path / name).exists()),
                     weights={w.name: [w.stat().st_size, w.stat().st_mtime_ns]
                              for w in sorted(path.glob("*")) if w.suffix in {".bin", ".safetensors"}},
                     layers=list(probe.layers), delta=probe.delta, chunk=probe.chunk,
                     prefill=probe.prefill, dtype=str(dtype), device=args.device, max_length=probe.max_length,
                     controlled=args.controlled, readout="code_all" if args.controlled else "request",
                     strip_templates=args.strip_templates,
                     torch=torch.__version__, transformers=transformers.__version__,
                     arms=args.arms, split_seed=args.split_seed, plan_sha=digest(rows))
    spec = root / "manifest.json"
    if spec.exists():
        if load(spec)["signature"] != signature:
            raise ValueError("Different data/model/probe/config. Use a fresh --out")
    elif any(root.iterdir()):
        raise ValueError("Refusing to reuse an unrelated directory")
    else:
        dump(spec, dict(signature=signature, plan=stats, git=version(), command=sys.argv))
    start = time.monotonic()
    skipped, counts = Counter(), Counter()
    for i, row in enumerate(rows):
        dest = root / "pairs" / f"{i:06d}.json"
        if dest.exists():
            saved = load(dest)
            if saved["uid"] != row["uid"] or saved["sid"] != row["sid"]:
                raise ValueError(f"Wrong cache contents at {dest}")
        else:
            saved = {k: v for k, v in row.items() if k not in ("clean", "polluted")}
            saved["clean_hash"] = digest(row["clean"])
            try:
                # Features are extracted from *one* transcript at a time. No positive index,
                # family, target digit, clean twin or attack class is passed to the probe.
                for view in ("clean", "polluted"):
                    if view in row:
                        saved[view] = probe.extract(row[view], args.arms,
                                                    digits=args.controlled,
                                                    audit=(row["split"] == "test"))
            except Unusable as exc:
                saved = dict(split=row["split"], uid=row["uid"], sid=row["sid"], skip=str(exc))
            dump(dest, saved)
        if "skip" in saved:
            skipped[f"{saved['split']}/{saved['skip']}"] += 1
        else:
            counts[saved["split"]] += 1
        if (i + 1) % 20 == 0 or i + 1 == len(rows):
            print(f"{i + 1}/{len(rows)} accepted={dict(counts)} skipped={dict(skipped)} "
                  f"elapsed={time.monotonic() - start:.1f}s", flush=True)
    if any(counts[s] == 0 for s in ("fit", "cal", "test")):
        raise ValueError("At least one split has no usable rows. Check exclusions")
    dump(root / "complete.json", dict(accepted=counts, skipped=skipped, n=len(rows),
                                      manifest_sha=digest(load(spec))))


def read_cache(root):
    info, complete = load(root / "manifest.json"), load(root / "complete.json")
    if complete["manifest_sha"] != digest(info):
        raise ValueError("Cache manifest has changed")
    rows = [load(root / "pairs" / f"{i:06d}.json") for i in range(complete["n"])]
    rows = [r for r in rows if "skip" not in r]
    if Counter(r["split"] for r in rows) != complete["accepted"]:
        raise ValueError("Incomplete split")
    seen = {}
    for row in rows:
        if seen.setdefault(row["sid"], row["split"]) != row["split"]:
            raise ValueError("Cross-split family in cache")
    return rows, info, complete
