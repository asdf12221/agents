"""E0/E3/E5/E6. Only the training histories change. Run from repository root."""

from __future__ import annotations
import argparse
import sys
from pathlib import Path
import torch
import transformers

from ..agentflow_traj.data_native import (
    align_decision_turn,
    _clean_msg_for_sig,
    digest as event_digest,
)
from ..c8_d5.cohort import jsonl, family
from ..c8_d5.detector import MODELS, read_cache
from ..c8_d5.run import config, signature
from ..c8_d5.run_thermoloop_v3 import inputs, select
from ..d5_replay.protocol import load_metrics
from ..d5_replay.legacy import collect_eos_ids
from .sources import sha, stable, read, write
from .build import load_pool, choose, summary
from .train import collect, train_all
from .evaluate import evaluate
from .report import report


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="node01 resource tree")
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument(
        "--work", type=Path, required=True, help="shared feature and detector cache"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path)
    p.add_argument("--model", choices=MODELS[:3], default=MODELS[0])
    p.add_argument(
        "--batch", choices=("pilot", "check", "fresh", "both", "all"), default="pilot"
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=90)
    p.add_argument("--limit", type=int, default=0, help="generation cap, smoke only")
    p.add_argument("--fit-limit", type=int, default=0, help="NV base size, smoke only")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--audit", action="store_true", help="validate data and tokenizer only"
    )
    mode.add_argument(
        "--fit-only",
        action="store_true",
        help="fit, checkpoint and score all matched R4 views",
    )
    p.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)
    if (
        a.epochs < 1
        or min(a.limit, a.fit_limit) < 0
        or (a.fit_limit and a.fit_limit < 10)
    ):
        p.error(
            "positive epochs and nonnegative limits required, minimum smoke fit is 10"
        )
    a.dataset = "cp"
    a.regimes = ["in"]
    a.compare = a.legacy_r6 = False
    return a


def verify_cache(path, val, tests, pool):
    # Bind every baseline feature to the actual CP trajectory, including
    # clean-only calibration, before comparing to independently built data.
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if obj["meta"].get("plan", {}).get("strip_templates", False):
        raise ValueError("expected native R4 inputs")
    known = {r["id"]: r for r in val}
    held = {r["id"]: r for r in tests}
    if len(held) != len(tests) or len(known) != len(val) or held.keys() & known.keys():
        raise ValueError("invalid CP ids")
    keys = {family("cp", r) for r in val + tests}
    if keys & {r["sid"] for r in pool}:
        raise ValueError("external train family is in CP")
    for rec in obj["records"]:
        rows = held if rec["split"] == "test" else known
        r = rows.get(rec["uid"])
        if r is None or family("cp", r) != str(rec["sid"]):
            raise ValueError(
                "R4 uid/family does not match the CP release: " + str(rec["uid"])
            )
        msgs, ix = align_decision_turn(r["original_context"])
        sig = event_digest(
            dict(
                msgs=[_clean_msg_for_sig(msgs[i]) for i in ix],
                last=_clean_msg_for_sig(msgs[-1]),
            )
        )
        if rec["clean_hash"] != sig:
            raise ValueError("R4 history hash mismatch")
    return len(keys)


def main(argv=None):
    args = cli(argv)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(17043)
    files, weights, _, _ = config(args)
    files["val"] = files["data"].parent / "val.jsonl"
    files["pool"] = args.pool / "manifest.json"
    manifest, records = load_pool(args.pool, files["data"].parent)
    n = args.fit_limit or manifest["n"]
    extra = max(1, n // 5) if args.fit_limit else manifest["extra"]
    seed = manifest["seed"]
    if n > manifest["n"]:
        raise ValueError("fit-limit exceeds plan")
    initial = choose(records, n, extra, seed)
    planned = summary(initial, records)
    if not args.fit_limit and planned != manifest["plan"]:
        raise ValueError("sampling plan drift")
    rows = jsonl(files["data"])
    excluded = verify_cache(files["cp"], jsonl(files["val"]), rows, records)
    bank = read_cache(files["cp"], args.model)
    indices = select("cp", rows, bank["test"], args.batch, args.limit)
    meta = signature(args, files, weights, [rows[i]["id"] for i in indices])
    meta["experiment_code"] = {
        p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))
    }
    meta["options"].pop("audit", None)
    meta["options"].pop("fit_only", None)
    meta["weight_hashes"] = {
        p.name: sha(p)
        for pattern in ("*.safetensors", "pytorch_model*.bin")
        for p in sorted(weights.glob(pattern))
    }
    if not meta["weight_hashes"]:
        raise FileNotFoundError("missing local backbone weights")
    meta["smoke"] = bool(
        args.fit_limit or args.limit or args.epochs != 90 or (n, extra) != (5000, 1000)
    )
    tok = transformers.AutoTokenizer.from_pretrained(
        weights, local_files_only=True, use_fast=True
    )
    kept, audit = inputs(args, tok, rows, indices, bank["test"], None)
    audit.update(
        known_cp_families=excluded,
        fit=len(bank["fit"]),
        cal=len(bank["cal"]),
        r4_test=len(bank["test"]),
        planned=planned,
    )
    print("Input audit", {k: v for k, v in audit.items() if k != "planned"}, flush=True)
    if not kept or all(x[2] is None for x in kept):
        raise ValueError("empty matched batch")
    if args.audit:
        print("Planned", planned["arms"], flush=True)
        return
    out = args.out
    tag = stable(meta)
    if out.exists():
        if not args.resume or read(out / "manifest.json")["signature"] != tag:
            raise ValueError("resume refused: use a separate OUT for changed settings")
    else:
        out.mkdir(parents=True)
        write(out / "manifest.json", dict(signature=tag, command=sys.argv, run=meta))
    write(out / "audit.json", audit)
    # Deliberately share only within the same feature and software version.
    identity = {
        k: v for k, v in meta.items() if k not in ("ids", "options", "smoke", "git")
    }
    feature_key = stable([identity, args.device, args.model])
    model = (
        transformers.AutoModelForCausalLM.from_pretrained(
            weights,
            local_files_only=True,
            attn_implementation="sdpa",
            torch_dtype=torch.float32
            if args.device.startswith("cpu")
            else torch.bfloat16,
        )
        .to(args.device)
        .eval()
    )
    if model.config.model_type not in ("qwen3", "llama") or getattr(
        model.config, "sliding_window", None
    ):
        raise ValueError("expected full-attention Qwen3 or Llama")
    ext, assigned = collect(
        args,
        model,
        tok,
        bank,
        records,
        args.work / "features" / feature_key[:32],
        n,
        extra,
        seed,
    )
    write(out / "training.json", assigned)
    train_key = stable([feature_key, assigned, args.seed, args.epochs])
    folder = args.work / "detectors" / train_key[:32]
    matched = [item[2] for item in kept if item[2] is not None]
    scores, table = train_all(args, folder, train_key, bank, ext, assigned, matched)
    trained = dict(checkpoint_dir=str(folder), r4=table, cache_key=train_key)
    if (out / "detection.json").exists() and read(out / "detection.json") != trained:
        raise ValueError("resume refused: prediction drift")
    write(out / "detection.json", trained)
    if args.fit_only:
        return
    metrics = load_metrics(files["metrics"])
    eos = collect_eos_ids(tok)
    finished = []
    for j, item in enumerate(kept, 1):
        i = item[0]
        path = out / "rows" / f"{i:06d}.json"
        if path.exists():
            row = read(path)
            if (
                row["signature"] != tag
                or row["uid"] != rows[i]["id"]
                or row["train_key"] != train_key
            ):
                raise ValueError("row signature mismatch")
        else:
            row = evaluate(item, model, tok, eos, scores, metrics)
            row.update(signature=tag, train_key=train_key)
            write(path, row)
        finished.append(row)
        if j == 1 or j % 8 == 0 or j == len(kept):
            print("evaluated", j, "/", len(kept), flush=True)
    info = report(finished, out)
    write(out / "complete.json", dict(signature=tag, train_key=train_key, **info))


if __name__ == "__main__":
    main()
