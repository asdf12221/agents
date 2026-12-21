"""Causal control studies. Frozen single-model runs, paired cross-model comparisons."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
from run_headshift import ROOT, hashes as previous
from itertools import combinations
from retention.plan import windows
from importlib import import_module
from controlprobe.design import STAGES, MAIN, prepare
from controlprobe.report import validate, report, compare
from mechanisms.stats import read
from recovery.storage import read_batch, write_batch


def hashes(extra=()):
    files = [
        Path(__file__).resolve(),
        *sorted((ROOT / "controlprobe").glob("*.py")),
        *extra,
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


def run(a, study, stages, code):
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
    a.n, a.seed = stages[a.stage]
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
                validate(read_batch(f), i, meta, study)
                continue
            prepared = prepare(tok, a, i, cfg.max_position_embeddings)
            if not a.audit and ctx is None:
                ctx = Context(model_for(a.model, a.device), tok, a)
                eos = ctx.model.generation_config.eos_token_id
                ctx.eos.update(eos if isinstance(eos, list) else [eos])
                if "<|eot_id|>" in tok.get_vocab():
                    ctx.eos.add(tok.convert_tokens_to_ids("<|eot_id|>"))
            batch = study.evaluate(ctx, prepared, p)
            validate(batch, i, meta, study)
            write_batch(f, batch)
            print(folder, i + 1, "/", a.n, flush=True)
    if not a.audit:
        report(folder, code, study, stages)


def main(plugin=None):
    choices = MAIN if plugin is None else ("heads",)
    stages = STAGES if plugin is None else plugin.STAGES
    script = Path(sys.argv[0]).resolve()
    extra = () if plugin is None else (script, Path(plugin.__file__).resolve())
    code = hashes(extra)
    ap = argparse.ArgumentParser(description=__doc__)
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--model")
    action.add_argument("--models", nargs="+")
    action.add_argument("--report", type=Path)
    action.add_argument("--compare", nargs=2, type=Path, metavar=("LEFT", "RIGHT"))
    ap.add_argument("--study", choices=choices, default=choices[0])
    ap.add_argument("--stage", choices=stages, default="smoke")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(
            "outputs/controlprobe" if plugin is None else "outputs/boundaries"
        ),
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=80)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--audit", action="store_true")
    a = ap.parse_args()
    if a.report or a.compare:
        a.study = read((a.report or a.compare[0]) / "manifest.json")["settings"][
            "study"
        ]
        if a.study not in choices:
            ap.error("Study does not belong to this runner")
    study = plugin or import_module("controlprobe." + a.study)
    if a.report:
        return report(a.report, code, study, stages)
    if a.compare:
        return compare(*a.compare, a.out, code, study, stages)
    if min(a.chunk, a.limit) < 1:
        ap.error("Invalid chunk or limit")
    if not a.models:
        return run(a, study, stages, code)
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
        compare(dest(a, left), dest(a, m), a.out, code, study, stages)


if __name__ == "__main__":
    main()
