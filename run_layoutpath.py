"""Layout formation and reversible errors. Frozen single-model runs, paired cross-model comparisons."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
from run_control import ROOT, hashes as previous
from itertools import combinations
from layoutpath import study
from layoutpath.study import STAGES, prepare
from layoutpath.report import validate, report, compare
from recovery.storage import read_batch, write_batch


def hashes():
    files = [
        Path(__file__).resolve(),
        *sorted((ROOT / "layoutpath").glob("*.py")),
    ]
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


def dest(a, model):
    return (
        a.out
        / Path(model).resolve().name
        / (a.stage + "-" + a.study + ("-audit" if a.audit else ""))
    )


def run(a, code):
    import torch
    import transformers as hf
    from binding_screen import model_for, freeze
    from design import digest, file_hash
    from pollution_run import Context

    cfg = hf.AutoConfig.from_pretrained(a.model, local_files_only=True)
    tok = hf.AutoTokenizer.from_pretrained(
        a.model, local_files_only=True, use_fast=True
    )
    n = cfg.num_hidden_layers
    if (
        n < 7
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
    a.n, a.seed = STAGES[a.stage]
    a.part, a.gap, a.protocol = "track", 6, "native"
    settings = {
        k: v
        for k, v in vars(a).items()
        if k not in ("model", "out", "report", "compare", "models")
    }
    meta = dict(
        settings=settings,
        model=str(path),
        hashes=code,
        primary_model=path.name == "Qwen3-8B" and cfg.model_type == "qwen3",
        heads=cfg.num_attention_heads,
        kvheads=cfg.num_key_value_heads,
        protocol_info=study.info(cfg) if hasattr(study, "info") else {},
        git=git,
        torch=str(torch.__version__),
        hf=hf.__version__,
        arch=cfg.model_type,
        layers=n,
        pivot=p,
        implementation="eager",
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
                validate(read_batch(f), i, meta)
                continue
            prepared = prepare(tok, a, i, cfg.max_position_embeddings)
            if not a.audit and ctx is None:
                ctx = Context(model_for(a.model, a.device), tok, a)
                eos = ctx.model.generation_config.eos_token_id
                ctx.eos.update(eos if isinstance(eos, list) else [eos])
                if "<|eot_id|>" in tok.get_vocab():
                    ctx.eos.add(tok.convert_tokens_to_ids("<|eot_id|>"))
            batch = study.evaluate(ctx, prepared, p)
            validate(batch, i, meta)
            write_batch(f, batch)
            print(folder, i + 1, "/", a.n, flush=True)
    if not a.audit:
        report(folder, code)


def main():
    script = Path(__file__).resolve()
    code = hashes()
    ap = argparse.ArgumentParser(description=__doc__)
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--model")
    action.add_argument("--models", nargs="+")
    action.add_argument("--report", type=Path)
    action.add_argument("--compare", nargs=2, type=Path, metavar=("LEFT", "RIGHT"))
    ap.set_defaults(study="path")
    ap.add_argument("--stage", choices=STAGES, default="smoke")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/layoutpath"),
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=80)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--audit", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report(a.report, code)
    if a.compare:
        return compare(*a.compare, a.out, code)
    if min(a.chunk, a.limit) < 1:
        ap.error("Invalid chunk or limit")
    if not a.models:
        return run(a, code)
    if len(set(dest(a, m) for m in a.models)) != len(a.models):
        ap.error("Need distinct model folder names")
    for m in a.models:
        subprocess.run(
            [
                sys.executable,
                str(script),
                "--model",
                m,
                "--stage",
                a.stage,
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
        compare(dest(a, left), dest(a, m), a.out, code)


if __name__ == "__main__":
    main()
