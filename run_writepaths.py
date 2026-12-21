"""Held-out recovery directions, factorial write replay and reversal. Local weights only."""

import argparse
from collections import defaultdict
from copy import copy
import hashlib
from pathlib import Path
import subprocess
import sys
from run_recovery import ROOT, hashes as previous, tasks
from itertools import combinations
from retention.plan import windows
from recovery.plan import primary
from writepaths.plan import STAGES, validate
from recovery.storage import read_batch, write_batch


def hashes():
    files = [Path(__file__).resolve(), *sorted((ROOT / "writepaths").glob("*.py"))]
    return {
        **previous(),
        **{
            p.relative_to(ROOT).as_posix(): hashlib.sha256(
                p.read_text(encoding="utf8").encode()
            ).hexdigest()
            for p in files
            if not p.name.startswith("test_")
        },
    }


def evaluate(ctx, sections, p, bases, discovery=False, smoke=False):
    from recovery.intervene import observe, eligible
    from writepaths.basis import collect, group
    from writepaths.reversal import reversal
    from writepaths.writes import writes

    result = []
    samples = defaultdict(list)
    for prefixes, items in sections.items():
        contexts = [ctx, copy(ctx)]
        started = False
        for bundle in items:
            if not primary(bundle[0][0][0]):
                continue
            for local, ids, rows in zip(contexts, prefixes, bundle):
                if local is not None and not started:
                    local.start(rows[0][1], len(ids))
            started = True
            row = dict(
                meta=bundle[0][0][0],
                signature=[
                    [x[0][k] for k in ("semantic", "gold", "foil", "history")]
                    + ([bundle[1][j][0]["rendered"]] if len(bundle) == 2 else [])
                    for j, x in enumerate(bundle[0])
                ],
            )
            if ctx is not None:
                if len(bundle) == 2:
                    row.update(reversal(*contexts, *bundle, p))
                else:
                    pair = observe(ctx, bundle[0], p)
                    if discovery:
                        row.update(base=[x.r for x in pair], eligible=eligible(pair))
                        if eligible(pair):
                            row.update(group(pair))
                            collect(pair, samples, smoke)
                    else:
                        row.update(writes(pair, bases))
            result.append(row)
    return result, samples


def dest(a, model):
    return (
        a.out
        / Path(model).resolve().name
        / (a.stage + "-" + a.study + ("-audit" if a.audit else ""))
    )


def run(a):
    import torch
    import transformers as hf
    from binding_screen import model_for, freeze
    from design import digest, file_hash
    from pollution_run import Context
    from writepaths.report import report

    cfg = hf.AutoConfig.from_pretrained(a.model, local_files_only=True)
    tok = hf.AutoTokenizer.from_pretrained(
        a.model, local_files_only=True, use_fast=True
    )
    n = cfg.num_hidden_layers
    if (
        n < 6
        or cfg.model_type not in ("qwen3", "llama")
        or getattr(cfg, "use_sliding_window", False)
        or "sliding_attention" in (getattr(cfg, "layer_types", None) or [])
    ):
        raise ValueError("Need a full-attention Qwen3 or Llama model")
    p = min(n - 4, max(1, round(n * 2 / 3)))
    path = Path(a.model).resolve()
    files = sorted(path.glob("model*.safetensors")) or sorted(
        path.glob("pytorch_model*.bin")
    )
    if not files and not a.audit:
        raise ValueError("Missing weights")
    try:
        git = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        git = "unknown"
    a.train, a.n, a.fit_seed, a.seed = STAGES[a.stage]
    a.part, a.gap, a.protocol = "track", 6, "native"
    settings = {
        k: v
        for k, v in vars(a).items()
        if k not in ("model", "out", "report", "compare", "models")
    }
    meta = dict(
        settings=settings,
        model=str(path),
        hashes=hashes(),
        git=git,
        torch=str(torch.__version__),
        hf=hf.__version__,
        arch=cfg.model_type,
        layers=n,
        pivot=p,
        windows={k: list(v) for k, v in windows(p, n).items()},
        configs={f.name: file_hash(f) for f in path.glob("*.json")},
        weights={} if a.audit else {f.name: file_hash(f) for f in files},
        vocab=digest(sorted(tok.get_vocab().items())),
        template=digest(tok.chat_template),
    )
    folder = dest(a, a.model)
    freeze(folder, meta)
    import numpy as np
    from writepaths.basis import fit, readout
    from mechanisms.stats import write, read
    from types import SimpleNamespace

    ctx = None
    train = []
    histories = set()
    bases = {}
    fitdir = folder / "discovery"
    fitdir.mkdir(exist_ok=True)
    with torch.inference_mode():
        for discovery in (True, False):
            if discovery and a.study != "writes":
                continue
            target = fitdir if discovery else folder
            args = SimpleNamespace(
                **{
                    **vars(a),
                    "study": "bridge" if a.study == "reversal" else "natural",
                    "seed": a.fit_seed if discovery else a.seed,
                }
            )
            for i in range(a.train if discovery else a.n):
                f = target / f"{i:05d}.json.gz"
                data = target / f"{i:05d}.npz"
                if f.exists():
                    batch = read_batch(f)
                else:
                    if not a.audit and ctx is None:
                        ctx = Context(model_for(a.model, a.device), tok, a)
                        eos = ctx.model.generation_config.eos_token_id
                        ctx.eos.update(eos if isinstance(eos, list) else [eos])
                        if "<|eot_id|>" in tok.get_vocab():
                            ctx.eos.add(tok.convert_tokens_to_ids("<|eot_id|>"))
                    sections = tasks(tok, args, i, cfg.max_position_embeddings)
                    batch, samples = evaluate(
                        ctx, sections, p, bases, discovery, a.stage == "smoke"
                    )
                    if discovery and ctx is not None:
                        np.savez_compressed(data, read=readout(ctx), **samples)
                        batch[0]["data_hash"] = file_hash(data)
                    validate(batch, i, a.study, a.audit or discovery, bool(bases))
                    write_batch(f, batch)
                    print(target, i + 1, flush=True)
                validate(batch, i, a.study, a.audit or discovery, bool(bases))
                seen = {r["meta"]["history"] for r in batch}
                if seen & histories:
                    raise ValueError("Repeated task history across task splits")
                histories.update(seen)
                if discovery and not a.audit:
                    if batch[0]["data_hash"] != file_hash(data):
                        raise ValueError("Discovery data changed")
                    with np.load(data, allow_pickle=False) as d:
                        read_matrix = d["read"]
                        train.append({k: d[k] for k in d if k != "read"})
            if discovery and not a.audit:
                descriptor = folder / "fit.json"
                artifact = folder / "basis.npz"
                sources = [
                    file_hash(fitdir / f"{i:05d}.json.gz") for i in range(a.train)
                ]
                if descriptor.exists():
                    info = read(descriptor)
                    if info["sources"] != sources or info["sha256"] != file_hash(
                        artifact
                    ):
                        raise ValueError("Frozen fit changed")
                else:
                    arrays, info = fit(train, read_matrix, a.stage == "smoke")
                    np.savez(artifact, **arrays)
                    info.update(sha256=file_hash(artifact), sources=sources)
                    write(descriptor, info)
                with np.load(artifact, allow_pickle=False) as b:
                    bases = {k: torch.as_tensor(b[k], device=a.device) for k in b}
                print(
                    "Discovery",
                    info["used"],
                    "families per group, available",
                    bool(bases),
                    flush=True,
                )
                train.clear()
    if not a.audit:
        report(folder, hashes())


def main():
    from writepaths.report import report, compare

    ap = argparse.ArgumentParser(description=__doc__)
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--model")
    action.add_argument("--models", nargs="+")
    action.add_argument("--report", type=Path)
    action.add_argument("--compare", nargs=2, type=Path, metavar=("LEFT", "RIGHT"))
    ap.add_argument("--study", choices=("writes", "reversal"), default="writes")
    ap.add_argument("--stage", choices=STAGES, default="smoke")
    ap.add_argument("--out", type=Path, default=Path("outputs/writepaths"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=80)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--audit", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report(a.report, hashes())
    if a.compare:
        return compare(*a.compare, a.out, hashes())
    if min(a.chunk, a.limit) < 1:
        ap.error("Invalid chunk or limit")
    if not a.models:
        return run(a)
    if len(set(dest(a, m) for m in a.models)) != len(a.models):
        ap.error("Need distinct model folder names")
    for m in a.models:
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--model",
                m,
                "--stage",
                a.stage,
                "--study",
                a.study,
                "--device",
                a.device,
                "--out",
                str(a.out),
                "--limit",
                str(a.limit),
                "--chunk",
                str(a.chunk),
            ]
            + (["--audit"] if a.audit else []),
            check=True,
        )
    for left, m in combinations(a.models, 2):
        compare(dest(a, left), dest(a, m), a.out, hashes())


if __name__ == "__main__":
    main()
