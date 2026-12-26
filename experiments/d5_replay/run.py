"""Paired ContextPollute driver. Run from the root with python -m experiments.d5_replay.run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from .protocol import load_metrics, metadata, plan, provenance, save, score


def arguments(argv=None):
    from .qk import GRID
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", type=Path, default=Path("models/Qwen3-1.7B"))
    p.add_argument("--bundle", type=Path, default=Path("results/contextpollute_v4_qwen1.7b/v4_method_bundle.pt"))
    p.add_argument("--d3-ckpt", type=Path, default=Path("results/contextpollute_v7_elegant_qwen1.7b/d3_listwise_gate.pt"))
    p.add_argument("--repo-root", type=Path, default=Path("third_party/Contextpollute"))
    p.add_argument("--data", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    p.add_argument("--pilot", type=int, default=96, help="number of independent families, 0 uses every row")
    p.add_argument("--offset", type=int, default=0, help="families skipped in the fixed pilot order")
    p.add_argument("--seed", type=int, default=17043)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--max-suffix-len", type=int, default=512)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--call-threshold", type=float, default=0.5)
    p.add_argument("--start-layer-frac", type=float, default=0.15)
    p.add_argument("--tau", type=float, default=0.60, help="target attention mass as a fraction of original")
    p.add_argument("--floor", type=float, default=1e-7)
    p.add_argument("--grid", type=int, nargs="+", default=GRID)
    a = p.parse_args(argv)
    if a.data is None:
        a.data = a.repo_root / "data/test_ood_600.jsonl"
    if (not 0 <= a.rank < a.shards or min(a.max_new_tokens, a.max_suffix_len) < 1
            or not 0 <= a.start_layer_frac < 1 or not 0 < a.tau < 1 or not 0 <= a.floor < 1
            or not 0 < a.threshold <= 1 or not 0 <= a.call_threshold <= 1
            or len(a.grid) < 2 or a.grid[0] != 0 or list(a.grid) != sorted(set(a.grid))):
        p.error("invalid thresholds, positive budgets, shard assignment or age grid")
    a.grid = tuple(a.grid)
    return a


def evaluate(engine, metrics, row):
    outputs = {}
    for view, field in (("polluted", "polluted_context"), ("clean", "original_context")):
        outputs[view] = engine.run(row[field], row.get("current_tools") or row.get("tools") or None)
    # No score, clean view or reference output is used to decide an intervention.
    for item in outputs.values():
        for result in item["arms"].values():
            result["eval"] = score(metrics, row, result["raw"])
    return dict(metadata(row), views=outputs)


def main(argv=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .engine import Detector, Engine

    args = arguments(argv)
    metrics_file = args.repo_root / "training/eval/lib_pollute_metrics.py"
    required = [args.model / "config.json", args.data, metrics_file, args.bundle, args.d3_ckpt]
    missing = [str(f) for f in required if not f.is_file()]
    if missing:
        raise FileNotFoundError("Provide model, both frozen gates and official CP files. Missing: "
                                + ", ".join(missing))
    rows = [json.loads(s) for s in args.data.read_text(encoding="utf8").splitlines() if s.strip()]
    indices = plan(rows, args.pilot, args.offset, args.seed)
    assigned = indices[args.rank::args.shards]
    if not assigned:
        raise ValueError("empty shard, reduce --shards")
    manifest = provenance(args, rows, indices, metrics_file)
    root = args.out / f"shard-{args.rank:03d}"
    path = root / "manifest.json"
    if args.resume:
        previous = json.loads(path.read_text(encoding="utf8"))
        if previous["signature"] != manifest["signature"]:
            raise ValueError("changed inputs, code or configuration. Use a fresh output directory")
    else:
        root.mkdir(parents=True, exist_ok=False)
        save(path, manifest)
    metrics = load_metrics(metrics_file)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    detector = Detector(args.bundle, args.d3_ckpt)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype),
                                                local_files_only=True, attn_implementation="sdpa")
    engine = Engine(model.to(device).eval(), tok, detector, args)
    started = time.perf_counter()
    for num, idx in enumerate(assigned, 1):
        dest = root / f"row-{idx:06d}.json"
        if not (args.resume and dest.is_file()):
            item = evaluate(engine, metrics, rows[idx])
            save(dest, dict(item, index=idx, signature=manifest["signature"]))
        if num == 1 or num % 5 == 0 or num == len(assigned):
            print(f"shard {args.rank}: {num}/{len(assigned)} pairs, {time.perf_counter()-started:.1f}s", flush=True)
    if args.shards == 1:
        from .report import report
        report(args.out)


if __name__ == "__main__":
    main()
