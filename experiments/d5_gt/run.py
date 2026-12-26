"""GT-only repair. Example: python -m experiments.d5_gt.run --out outputs/d5-gt-17b"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..d5_replay.legacy import parse_action_compat
from ..d5_replay.protocol import digest, fingerprint, load_metrics, metadata, plan, save, seed_id
from .design import AGE, PROTOCOL, SUITES, arms, prepare_input, record_input
from .engine import Repair


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", type=Path, default=Path("models/Qwen3-1.7B"))
    p.add_argument("--repo-root", type=Path, default=Path("third_party/Contextpollute"))
    p.add_argument("--data", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    p.add_argument("--suite", choices=SUITES, default="pilot")
    p.add_argument("--pilot", type=int, default=96, help="number of seed groups, 0 uses every row")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--seed", type=int, default=17043)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit-only", action="store_true", help="check paired messages and GT token spans without a model")
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--budget", type=int, default=512, help="number of downstream positions to replay")
    p.add_argument("--chunk", type=int, default=128, help="query chunk size for probe and bias computation")
    p.add_argument("--tau", type=float, default=0.60, help="threshold for the previous QK control only")
    a = p.parse_args(argv)
    if a.data is None:
        a.data = a.repo_root / "data/test_ood_600.jsonl"
    if (not 0 <= a.rank < a.shards or min(a.budget, a.chunk, a.max_new_tokens) < 1 or
            not 0 < a.tau < 1 or min(a.seed, a.pilot, a.offset) < 0):
        p.error("invalid budget, chunk, generation cap, selection, tau or shard configuration")
    if a.audit_only and (a.resume or a.shards != 1):
        p.error("run a standalone audit in a fresh directory with one shard")
    return a


def provenance(a, rows, indices, metrics, argv):
    here = Path(__file__).resolve().parent
    files = [a.data]
    if not a.audit_only:
        files.append(metrics)
    files += sorted(p for p in a.model.iterdir() if p.is_file() and
                    (p.suffix in {".json", ".jinja", ".txt", ".model"} or
                     (not a.audit_only and p.suffix in {".bin", ".safetensors"})))
    try:
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=here,
                                      stderr=subprocess.DEVNULL, encoding="utf8").strip()
    except (OSError, subprocess.CalledProcessError):
        git = "unknown"
    paths = [f for d in (here, here.parent / "d5_replay") for f in sorted(d.glob("*.py"))
             if not f.name.startswith("test_")]
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()
              if k not in {"rank", "device", "out", "resume"}}
    protocol = dict(version=PROTOCOL, model=str(a.model), config=config, age=AGE,
                    inputs={str(f): digest(f) for f in files},
                    code={f.relative_to(here.parent).as_posix(): digest(f) for f in paths},
                    selection=[[i, rows[i]["id"], seed_id(rows[i])] for i in indices],
                    arms=[arm.name for arm in arms(a.suite)],
                    device_type="cpu" if a.audit_only else torch.device(a.device).type,
                    versions=[sys.version.split()[0], str(torch.__version__),
                              transformers.__version__, np.__version__])
    source = "git" if git != "unknown" else "unknown"
    if git == "unknown" and os.environ.get("D5_GT_REVISION"):
        git = os.environ["D5_GT_REVISION"]
        if len(git) != 40 or any(c not in "0123456789abcdef" for c in git):
            raise ValueError("D5_GT_REVISION must be the full commit of the extracted archive")
        source = "declared archive commit"
    return dict(signature=fingerprint(protocol), protocol=protocol, git=git, revision_source=source, rank=a.rank,
                device=a.device, shards=a.shards, command=list(argv))


def audit(tok, a, rows, indices):
    stats, labels, by_size, long_position = [], Counter(), Counter(), Counter()
    for i in indices:
        prompt, removed = prepare_input(tok, rows[i])
        stats.append((len(prompt.tokens), prompt.end-prompt.start, prompt.suffix, len(removed)))
        label = metadata(rows[i])["position"]
        labels[label] += 1
        by_size[str(rows[i]["source_span"]["rule_params"]["injection_len"])] += 1
        if prompt.suffix > a.budget:
            long_position[label] += 1
    x = np.array(stats)
    return dict(rows=len(indices), groups=len({seed_id(rows[i]) for i in indices}),
                messages_and_tokens_verified=len(stats),
                longer_than_budget=int((x[:, 2] > a.budget).sum()),
                position=dict(labels), long_position=dict(long_position),
                gt_message_counts=dict(by_size), budget=a.budget,
                quantiles=[0, 25, 50, 75, 100],
                lengths={s: np.percentile(x[:, j], [0, 25, 50, 75, 100]).tolist()
                         for j, s in enumerate(("prompt", "gt", "suffix", "deleted_prompt"))})


def score(metrics, row, text):
    pred = parse_action_compat(metrics, text)
    ev = metrics.evaluate_sample(row, pred)
    fields = ("behavior_correct", "decision_correct", "tool_name_correct", "arg_exact_match",
              "dpr_hit", "dpr_applicable", "drr_hit", "drr_applicable")
    result = {k: ev.get(k) for k in fields}
    if ev["behavior_correct"]:
        error = "correct"
    elif not ev["decision_correct"]:
        error = "decision"
    elif row["gold_action"]["decision"] != "CALL_TOOL":
        error = "answer"
    elif not ev["tool_name_correct"]:
        error = "tool"
    else:
        error = "values" if ev.get("param_keys_f1") == 1 else "fields"
    return dict(result, category=error, predicted_action=pred.get("decision"), empty=not text.strip())


def evaluate(engine, metrics, row):
    prompt, removed = prepare_input(engine.tok, row)
    # No policy, amplitude or schedule can depend on the deletion output or gold action.
    outputs, probe = engine.run(prompt)
    outputs["delete_gt"] = engine.deletion_reference(removed)
    for item in outputs.values():
        item["eval"] = score(metrics, row, item["raw"])
    n_msg = row["source_span"]["rule_params"]["injection_len"]
    return dict(metadata(row), **record_input(prompt, removed), gt_messages=n_msg,
                arms=outputs, probe=probe)


def main(argv=None):
    a = arguments(argv)
    metrics = a.repo_root / "training/eval/lib_pollute_metrics.py"
    required = [a.data]
    if not a.audit_only:
        required += [metrics, a.model / "config.json"]
    if not a.model.is_dir() or any(not f.is_file() for f in required):
        raise FileNotFoundError(f"Check local model/tokenizer {a.model} and inputs {required}")
    rows = [json.loads(line) for line in a.data.read_text(encoding="utf8").splitlines() if line.strip()]
    indices = plan(rows, a.pilot, a.offset, a.seed)
    assigned = indices[a.rank::a.shards]
    if not assigned:
        raise ValueError("empty shard, reduce --shards")
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True, use_fast=True)
    if not tok.is_fast:
        raise ValueError("a fast tokenizer with offsets is required")
    cmd = sys.argv if argv is None else ["python", "-m", "experiments.d5_gt.run", *argv]
    manifest = provenance(a, rows, indices, metrics, cmd)
    if a.audit_only:
        summary = audit(tok, a, rows, indices)
        a.out.mkdir(parents=True, exist_ok=False)
        save(a.out / "manifest.json", manifest)
        save(a.out / "span_audit.json", summary)
        print(json.dumps(summary, indent=2))
        return summary
    root = a.out / f"shard-{a.rank:03d}"
    path = root / "manifest.json"
    if a.resume:
        previous = json.loads(path.read_text(encoding="utf8"))
        if (previous["signature"] != manifest["signature"] or
                fingerprint(previous["protocol"]) != previous["signature"] or
                previous["rank"] != a.rank):
            raise ValueError("changed inputs, code or configuration. Use a fresh output directory")
    else:
        root.mkdir(parents=True, exist_ok=False)
        save(path, manifest)
    module = load_metrics(metrics)
    device = torch.device(a.device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("highest")
    version = tuple(int(n) for n in transformers.__version__.split(".")[:2])
    dtype_kw = {"dtype" if version >= (4, 56) else "torch_dtype": getattr(torch, a.dtype)}
    model = AutoModelForCausalLM.from_pretrained(a.model, local_files_only=True,
                                                attn_implementation="sdpa", **dtype_kw)
    engine = Repair(model.to(device), tok, a)
    print(f"GT-only {a.suite}, {len(engine.arm_list)} conditions, {len(assigned)} rows, "
          f"{len({seed_id(rows[i]) for i in assigned})} groups in this shard, "
          f"{manifest['signature'][:12]}", flush=True)
    start = time.perf_counter()
    for j, i in enumerate(assigned, 1):
        dest = root / f"row-{i:06d}.json"
        if not (a.resume and dest.is_file()):
            item = evaluate(engine, module, rows[i])
            if set(item["arms"]) != set(manifest["protocol"]["arms"]):
                raise RuntimeError("incomplete GT evaluation")
            record = dict(item, signature=manifest["signature"], index=i)
            save(dest, dict(record, checksum=fingerprint(record)))
            if j == 1:
                generated = [x for x in item["arms"].values() if not x.get("reused")]
                peak = torch.cuda.max_memory_allocated(device)/1024**3 if device.type == "cuda" else 0.
                print(f"First row verified, {len(generated)} distinct plans, "
                      f"{sum(x['stopped'] for x in generated)} stopped on EOS, "
                      f"peak allocated GPU memory {peak:.2f} GiB", flush=True)
        if j == 1 or j % 5 == 0 or j == len(assigned):
            print(f"GT shard {a.rank}: {j}/{len(assigned)} rows, {time.perf_counter()-start:.1f}s", flush=True)
    if a.shards == 1:
        from .report import report
        return report(a.out)


if __name__ == "__main__":
    main()
