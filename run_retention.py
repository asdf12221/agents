"""Control after the pivot. Run each model separately, then compare the same tasks."""

import argparse
import hashlib
import subprocess
from pathlib import Path
from run_mechanisms import ROOT, hashes as prior
from mechanisms.keys import key, pairs, check
from mechanisms.stats import read, write
from retention.plan import validate, windows

STAGES = {
    "smoke": (1, 1064101),
    "pilot": (32, 1064102),
    "validate": (128, 1064103),
    "replay": (24, 957202),
}


def hashes():
    files = [Path(__file__).resolve(), *sorted((ROOT / "retention").glob("*.py"))]
    return {
        **prior(),
        **{
            p.relative_to(ROOT).as_posix(): hashlib.sha256(
                p.read_text(encoding="utf8").encode()
            ).hexdigest()
            for p in files
            if not p.name.startswith("test_")
        },
    }


def evaluate(ctx, rows, p):
    from pollution_run import groups
    from retention.edit import run_pair

    result = []
    cut, blocks = groups(rows)
    for block in blocks:
        ctx.start(block[0][1], cut)
        index = {key(row[0]): row for row in block}
        for a, b in pairs([row[0] for row in block]):
            result.extend(run_pair(ctx, [index[key(a)], index[key(b)]], p))
    return result


def run(a):
    import torch
    import transformers as hf
    from binding_screen import model_for, freeze
    from design import digest, file_hash
    from pollution_run import Context
    from mechanisms.design import grid
    from retention.observe import prepare
    from retention.report import report

    cfg = hf.AutoConfig.from_pretrained(a.model, local_files_only=True)
    tok = hf.AutoTokenizer.from_pretrained(a.model, local_files_only=True, use_fast=True)
    n = cfg.num_hidden_layers
    if (
        n < 5
        or cfg.model_type not in ("qwen3", "llama")
        or getattr(cfg, "use_sliding_window", False)
        or "sliding_attention" in (getattr(cfg, "layer_types", None) or [])
    ):
        raise ValueError("Need a full attention Qwen3 or Llama decoder")
    p = min(n - 3, max(2, round(n * 2 / 3)))
    folder = Path(a.model).resolve()
    files = sorted(folder.glob("model*.safetensors")) or sorted(folder.glob("pytorch_model*.bin"))
    if not files and not a.audit:
        raise ValueError("Missing weights")
    try:
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        git = "unknown"
    a.n, a.seed = STAGES[a.stage]
    a.gap, a.part = 6, "track"
    a.style = "native" if a.protocol == "native" else "plain"
    settings = {k: v for k, v in vars(a).items() if k not in ("out", "report", "compare", "model")}
    dest = a.out / folder.name / (a.stage + "-" + a.protocol + ("-audit" if a.audit else ""))
    meta = dict(
        settings=settings,
        model=str(folder),
        hashes=hashes(),
        git=git,
        torch=str(torch.__version__),
        hf=hf.__version__,
        arch=cfg.model_type,
        layers=n,
        pivot=p,
        windows={k: list(v) for k, v in windows(p, n).items()},
        configs={f.name: file_hash(f) for f in folder.glob("*.json")},
        weights={} if a.audit else {f.name: file_hash(f) for f in files},
        vocab=digest(sorted(tok.get_vocab().items())),
        template=digest(tok.chat_template),
    )
    freeze(dest, meta)
    ctx = None
    with torch.inference_mode():
        for i in range(a.n):
            path = dest / f"{i:05d}.json"
            if path.exists():
                validate(read(path), i, settings)
                continue
            rows = grid(tok, a, i)
            check([r[0] for r in rows], i, "track")
            for row in rows:
                prepare(tok, row, a.protocol)
                if len(row[1]) + max(a.limit, len(row[0]["fixed"])) > cfg.max_position_embeddings:
                    raise ValueError("Context overflow")
            if not a.audit and ctx is None:
                ctx = Context(model_for(a.model, a.device), tok, a)
                eos = ctx.model.generation_config.eos_token_id
                ctx.eos.update(eos if isinstance(eos, list) else [eos])
                if "<|eot_id|>" in tok.get_vocab():
                    ctx.eos.add(tok.convert_tokens_to_ids("<|eot_id|>"))
            result = [r[0] for r in rows] if a.audit else evaluate(ctx, rows, p)
            validate(result, i, settings)
            write(path, result)
            print(dest, i + 1, "/", a.n, flush=True)
    if not a.audit:
        report(dest, hashes())


def main():
    from retention.report import report, compare

    ap = argparse.ArgumentParser(description=__doc__)
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--model")
    action.add_argument("--report", type=Path)
    action.add_argument("--compare", nargs=2, type=Path, metavar=("LEFT", "RIGHT"))
    ap.add_argument("--protocol", choices=("native", "legacy", "shared"), default="native")
    ap.add_argument("--stage", choices=STAGES, default="smoke")
    ap.add_argument("--out", type=Path, default=Path("outputs/retention"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=80)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--audit", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report(a.report, hashes())
    if a.compare:
        return compare(*a.compare, a.out, hashes())
    if a.stage == "replay" and a.protocol != "legacy":
        ap.error("replay is reserved for legacy plain diagnostics")
    if min(a.chunk, a.limit) < 1:
        ap.error("Need positive chunk and limit")
    run(a)


if __name__ == "__main__":
    main()
