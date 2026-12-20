"""Natural-prefix mechanisms and paired cross-model replication."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import subprocess
from run_dynamics import ROOT, fingerprint
from mechanisms.keys import key, check, recipient
from mechanisms.stats import report, compare, write, read

STAGES = {"smoke": (1, 957201), "pilot": (24, 957202), "validate": (128, 957203)}
PARTS = ("track", "bridge", "joint")


def hashes():
    files = [Path(__file__).resolve(), *sorted((ROOT / "mechanisms").glob("*.py"))]
    return dict(
        {k: v for k, v in fingerprint().items() if not Path(k).name.startswith("test_")},
        **{
            f.relative_to(ROOT).as_posix(): hashlib.sha256(
                f.read_text(encoding="utf8").encode()
            ).hexdigest()
            for f in files
            if not f.name.startswith("test_")
        },
    )


def evaluate(ctx, rows, args, i, p):
    from mechanisms.design import donor_keys
    from mechanisms.measure import Trial, donor_bank
    from pollution_run import groups

    cut, blocks = groups(rows)
    index = {key(r[0]): r[0] for r in rows}
    selected = [r for r in rows if args.part == "track" or recipient(r[0], i)]
    check([r[0] for r in selected], i, args.part)
    if args.part == "bridge":
        for r in selected:
            list(donor_keys(r[0], index))
    if args.audit:
        return [r[0] for r in selected]
    # Only cache donor states needed at prefixes that were actually generated.
    if args.part == "bridge":
        requested = defaultdict(set)
        for block in blocks:
            subset = [r for r in block if recipient(r[0], i)]
            if not subset:
                continue
            ctx.start(block[0][1], cut)
            for m, ids, _, _, task in subset:
                pred = ctx.generate(ids[cut:], task)
                if pred["before"]:
                    for _, k in donor_keys(m, index):
                        requested[k].add(tuple(pred["tokens"][: pred["before"]]))
        bank = donor_bank(ctx, blocks, cut, requested, p)
    result = []
    for block in blocks:
        subset = [r for r in block if args.part == "track" or recipient(r[0], i)]
        if not subset:
            continue
        ctx.start(block[0][1], cut)
        for row in subset:
            trial = Trial(ctx, row, p)
            if trial.r["ok"]:
                if args.part == "bridge":
                    trial.bridge(index, bank)
                if args.part == "joint":
                    trial.joint(args.doses)
            result.append(trial.r)
            del trial
    check(result, i, args.part)
    return result


def run(a):
    import torch
    import transformers
    from binding_screen import model_for, freeze
    from design import digest, file_hash
    from pollution_run import Context
    from mechanisms.design import grid

    cfg = transformers.AutoConfig.from_pretrained(a.model, local_files_only=True)
    tok = transformers.AutoTokenizer.from_pretrained(a.model, local_files_only=True, use_fast=True)
    n = cfg.num_hidden_layers
    if (
        n < 5
        or cfg.model_type not in ("qwen3", "llama", "qwen2", "mistral")
        or getattr(cfg, "use_sliding_window", False)
        or "sliding_attention" in (getattr(cfg, "layer_types", None) or [])
        or (cfg.model_type == "mistral" and getattr(cfg, "sliding_window", None))
    ):
        raise ValueError("This protocol requires a tested full-attention decoder")
    p = min(n - 3, max(2, round(n * 2 / 3))) if a.pivot is None else a.pivot
    if not 2 <= p <= n - 3:
        raise ValueError("choose 2 <= pivot <= layers-3")
    try:
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        git = "unknown"
    path = Path(a.model)
    files = sorted(path.glob("model*.safetensors")) or sorted(path.glob("pytorch_model*.bin"))
    if not files and not a.audit:
        raise ValueError("Need local checkpoint weights")
    meta = dict(
        hashes=hashes(),
        git=git,
        torch=str(torch.__version__),
        hf=transformers.__version__,
        arch=cfg.model_type,
        layers=n,
        pivot=p,
        config=file_hash(path / "config.json"),
        weights=None if a.audit else {f.name: file_hash(f) for f in files},
        vocab=digest(sorted(tok.get_vocab().items())),
        template=digest(tok.chat_template),
    )
    tag = f"{a.stage}-{a.style}-g{a.gap}-s{a.seed}-n{a.n}" + ("-audit" if a.audit else "")
    dest = a.out / path.resolve().name / tag
    model = None
    with torch.inference_mode():
        for part in dict.fromkeys(a.parts):
            args = argparse.Namespace(
                **{
                    k: v
                    for k, v in vars(a).items()
                    if k not in ("out", "report", "parts", "compare")
                },
                part=part,
            )
            folder = dest / part
            freeze(folder, dict(meta, settings=vars(args)))
            ctx = None
            for i in range(args.n):
                f = folder / f"{i:05d}.json"
                if f.exists():
                    check(read(f), i, part)
                    continue
                rows = grid(tok, args, i)
                if max(len(r[1]) for r in rows) + max(64, a.limit) > cfg.max_position_embeddings:
                    raise ValueError("Context overflow")
                if not a.audit and ctx is None:
                    if model is None:
                        model = model_for(a.model, a.device)
                    ctx = Context(model, tok, args)
                result = evaluate(ctx, rows, args, i, p)
                write(f, result)
                print(part, i + 1, "/", a.n, flush=True)
            report(folder, meta["hashes"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--model")
    action.add_argument("--report", type=Path)
    action.add_argument(
        "--compare", nargs=2, type=Path, metavar=("LEFT", "RIGHT"), help="Two part directories"
    )
    ap.add_argument("--out", type=Path, default=Path("outputs/mechanisms"))
    ap.add_argument("--stage", choices=STAGES, default="smoke")
    ap.add_argument("--parts", choices=PARTS, nargs="+", default=list(PARTS))
    ap.add_argument("--style", choices=("native", "plain"), default="native")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--revision", default="local")
    ap.add_argument("--gap", type=int, default=6)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--n", type=int)
    ap.add_argument("--pivot", type=int)
    ap.add_argument("--limit", type=int, default=80)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--doses", type=float, nargs="+", default=[0.02, 0.01])
    ap.add_argument("--audit", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report(a.report, hashes())
    if a.compare:
        return compare(*a.compare, a.out, hashes())
    n, seed = STAGES[a.stage]
    if a.n is None:
        a.n = n
    if a.seed is None:
        a.seed = seed
    if (
        min(a.n, a.chunk, a.limit) < 1
        or not 2 <= a.gap <= 58
        or a.gap % 2
        or len(set(a.doses)) != len(a.doses)
        or not all(0 < x <= 0.1 for x in a.doses)
    ):
        ap.error("Need positive sizes, even gap 2..58, unique doses in (0,.1]")
    run(a)


if __name__ == "__main__":
    main()
