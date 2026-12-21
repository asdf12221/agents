"""Paired recovery and reversal studies. Local weights only."""

import argparse
from collections import defaultdict
from copy import copy
import hashlib
from pathlib import Path
import subprocess
import sys
from run_retention import ROOT, hashes as previous
from mechanisms.keys import key, pairs, check
from retention.plan import windows
from recovery.plan import STAGES, include, validate
from recovery.storage import read_batch, write_batch


def hashes():
    files = [Path(__file__).resolve(), *sorted((ROOT / "recovery").glob("*.py"))]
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


def tasks(tok, a, i, max_len):
    from pollution_run import groups
    from mechanisms.design import grid
    from retention.observe import prepare

    sections = defaultdict(list)
    variants = []
    for style in ["native", "plain"] if a.study == "bridge" else ["native"]:
        cfg = copy(a)
        cfg.style = style
        batch = grid(tok, cfg, i)
        check([r[0] for r in batch], i, "track")
        cut, _ = groups(batch)
        index = {key(r[0]): r for r in batch}
        variants.append((cut, index))
    for x, y in pairs([r[0] for r in batch]):
        if not include(x, a.study):
            continue
        bundle = []
        prefixes = []
        for cut, index in variants:
            ab = [index[key(m)] for m in (x, y)]
            for row, m in zip(ab, (x, y)):
                if any(row[0][k] != m[k] for k in ("semantic", "history", "gold", "foil")):
                    raise ValueError("Different task across interfaces")
                prepare(tok, row, "native" if not bundle else "shared")
                if len(row[1]) + max(a.limit, len(row[0]["fixed"])) > max_len:
                    raise ValueError("Context overflow")
            prefix = tuple(ab[0][1][:cut])
            if prefix != tuple(ab[1][1][:cut]):
                raise ValueError("Cache prefix mismatch")
            prefixes.append(prefix)
            bundle.append(ab)
        sections[tuple(prefixes)].append(bundle)
    return sections


def evaluate(ctx, sections, p):
    from recovery.intervene import natural
    from recovery.bridge import bridge

    result = []
    for prefixes, group in sections.items():
        if ctx is not None:
            contexts = [ctx, copy(ctx)]
            for local, ids, rows in zip(contexts, prefixes, group[0]):
                local.start(rows[0][1], len(ids))
        for bundle in group:
            r = {
                "meta": bundle[0][0][0],
                "signature": [
                    [x[0][k] for k in ("semantic", "gold", "foil", "history")]
                    + ([bundle[1][j][0]["rendered"]] if len(bundle) == 2 else [])
                    for j, x in enumerate(bundle[0])
                ],
            }
            if ctx is not None:
                if len(bundle) == 2:
                    r.update(bridge(*contexts, *bundle, p))
                else:
                    r.update(natural(ctx, bundle[0], p))
            result.append(r)
    return result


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
    from recovery.report import report

    cfg = hf.AutoConfig.from_pretrained(a.model, local_files_only=True)
    tok = hf.AutoTokenizer.from_pretrained(a.model, local_files_only=True, use_fast=True)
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
    files = sorted(path.glob("model*.safetensors")) or sorted(path.glob("pytorch_model*.bin"))
    if not files and not a.audit:
        raise ValueError("Missing weights")
    try:
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        git = "unknown"
    a.n, a.seed = STAGES[a.stage]
    a.part, a.gap, a.protocol = "track", 6, "native"
    settings = {
        k: v for k, v in vars(a).items() if k not in ("model", "out", "report", "compare", "models")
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
    ctx = None
    with torch.inference_mode():
        for i in range(a.n):
            f = folder / f"{i:05d}.json.gz"
            if f.exists():
                validate(read_batch(f), i, a.study, a.audit)
                continue
            sections = tasks(tok, a, i, cfg.max_position_embeddings)
            if not a.audit and ctx is None:
                ctx = Context(model_for(a.model, a.device), tok, a)
                eos = ctx.model.generation_config.eos_token_id
                ctx.eos.update(eos if isinstance(eos, list) else [eos])
                if "<|eot_id|>" in tok.get_vocab():
                    ctx.eos.add(tok.convert_tokens_to_ids("<|eot_id|>"))
            batch = evaluate(ctx, sections, p)
            validate(batch, i, a.study, a.audit)
            write_batch(f, batch)
            print(folder, i + 1, "/", a.n, flush=True)
    if not a.audit:
        report(folder, hashes())


def main():
    from recovery.report import report, compare

    ap = argparse.ArgumentParser(description=__doc__)
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--model")
    action.add_argument("--models", nargs="+")
    action.add_argument("--report", type=Path)
    action.add_argument("--compare", nargs=2, type=Path, metavar=("LEFT", "RIGHT"))
    ap.add_argument("--study", choices=("natural", "bridge"), default="natural")
    ap.add_argument("--stage", choices=STAGES, default="smoke")
    ap.add_argument("--out", type=Path, default=Path("outputs/recovery"))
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
    for m in a.models[1:]:
        compare(dest(a, a.models[0]), dest(a, m), a.out, hashes())


if __name__ == "__main__":
    main()
