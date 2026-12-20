"""Request control experiments. Run from the root. No online model downloads."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from explore import ROOT, hashes

STAGES = {"smoke": (1, 843100), "pilot": (32, 843101), "validate": (128, 843102)}


def fingerprint():
    files = [
        Path(__file__).resolve(),
        ROOT / "explore.py",
        *sorted((ROOT / "dynamics").glob("*.py")),
    ]
    return dict(
        hashes("layout"),
        **{
            p.relative_to(ROOT).as_posix(): hashlib.sha256(
                p.read_text(encoding="utf8").encode()
            ).hexdigest()
            for p in files
        },
    )


def run(a):
    import numpy as np
    import torch
    import transformers
    from binding_screen import freeze, model_for
    from design import digest, file_hash
    from dynamics.collect import inputs, measure, edit
    from dynamics.report import check, report
    from pollution_run import Context, checkpoint, groups

    tok = transformers.AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    cfg = transformers.AutoConfig.from_pretrained(a.model, local_files_only=True)
    if cfg.model_type not in ("qwen3", "llama", "qwen2", "mistral"):
        raise ValueError("Inspect architecture and hooks before extending support")
    n_layers = cfg.num_hidden_layers
    if n_layers < 5:
        raise ValueError("Need at least five blocks")
    pivot = min(n_layers - 3, max(2, round(n_layers * 2 / 3)))
    late = min(n_layers - 1, max(pivot + 2, round(n_layers * 5 / 6)))
    layers = [pivot - 1, pivot, pivot + 1, late]
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "unknown"
    meta = dict(
        git=revision,
        hashes=fingerprint(),
        torch=str(torch.__version__),
        hf=transformers.__version__,
        numpy=np.__version__,
        config=file_hash(Path(a.model) / "config.json"),
        vocab=digest(sorted(tok.get_vocab().items())),
        template=digest(tok.chat_template),
        layers=n_layers,
        pivot=pivot,
        edits=layers,
    )
    tag = f"{a.stage}-{a.style}-g{a.gap}-s{a.seed}-n{a.n}" + ("-audit" if a.audit else "")
    model = None
    with torch.inference_mode():
        for part in dict.fromkeys(a.parts):
            opts = {k: v for k, v in vars(a).items() if k not in ("out", "report", "parts")}
            args = argparse.Namespace(**opts, part=part)
            folder = a.out / Path(a.model).resolve().name / tag / part
            freeze(folder, dict(meta, settings=vars(args)))
            ctx = None
            for i in range(a.n):
                path = folder / f"{i:05d}.json"
                array = path.with_suffix(".npz")
                if path.exists():
                    check(json.loads(path.read_text(encoding="utf8")), i, part)
                    if part != "trace" or a.audit or array.is_file():
                        continue
                rows = inputs(tok, args, i)
                cut, blocks = groups(rows)
                if (
                    max(len(row[1]) for row in rows) + max(a.limit, 64)
                    > cfg.max_position_embeddings
                ):
                    raise ValueError("Prompt too long")
                records, features = [], []
                for block in blocks:
                    if not a.audit:
                        if model is None:
                            model = model_for(a.model, a.device)
                        if ctx is None:
                            ctx = Context(model, tok, args)
                        ctx.start(block[0][1], cut)
                    for row in block:
                        if a.audit:
                            rec = row[0]
                        elif part == "trace":
                            rec, h = measure(ctx, row)
                            features.append(h)
                        else:
                            rec = edit(ctx, row, layers, a.dose)
                        records.append(rec)
                check(records, i, part)
                if features:
                    temp = array.with_suffix(".tmp.npz")
                    np.savez(temp, x=np.stack(features), ids=[r["prompt_sha"] for r in records])
                    os.replace(temp, array)
                checkpoint(path, records)
                print(part, i + 1, "/", a.n, flush=True)
            report(folder, fingerprint())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model")
    p.add_argument("--revision", default="unspecified")
    p.add_argument("--parts", nargs="+", choices=["trace", "edit"], default=["trace", "edit"])
    p.add_argument("--stage", choices=STAGES, default="smoke")
    p.add_argument("--out", type=Path, default=Path("outputs/dynamics"))
    p.add_argument("--n", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--gap", type=int, default=6)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--limit", type=int, default=80)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--dose", type=float, default=0.01)
    p.add_argument("--style", choices=["native", "plain"], default="native")
    p.add_argument("--device", default="cuda")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    if a.report:
        from dynamics.report import report

        report(a.report, fingerprint())
        return
    n, seed = STAGES[a.stage]
    a.n = n if a.n is None else a.n
    a.seed = seed if a.seed is None else a.seed
    if (
        not a.model
        or min(a.n, a.limit, a.chunk, a.width) < 1
        or not 0 < a.dose <= 0.1
        or not 2 <= a.gap <= 58
        or a.gap % 2
    ):
        p.error("Need --model, positive sizes, even gap 2..58 and dose in (0, .1]")
    run(a)


if __name__ == "__main__":
    main()
