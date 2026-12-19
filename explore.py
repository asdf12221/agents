"""Run only the paired exploratory studies present in this checkout."""

import argparse
import csv
import hashlib
import importlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LAB = ROOT / "experiments/histoflow_h123"
sys.path.insert(0, str(LAB))
PARTS = {
    k: module
    for module, names in [
        ("layout", ("layout", "anchor")),
        ("phase", ("phase", "matrix")),
        ("cue", ("cue",)),
    ]
    if (ROOT / "explorations" / (module + ".py")).exists()
    for k in names
}
STAGES = {"smoke": (1, 230510), "pilot": (24, 230511), "validate": (96, 230512)}


def write_table(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: json.dumps(v, separators=(",", ":")) if isinstance(v, (dict, list)) else v
                    for k, v in row.items()
                }
            )


def report(folder):
    from explorations.metrics import check, summarize
    from pollution_report import estimates
    from pollution_run import checkpoint

    meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    cfg = meta["settings"]
    part = cfg["part"]
    if meta["hashes"] != hashes(part):
        raise ValueError("Analysis or inference code changed. Use the producing revision.")
    mod = importlib.import_module("explorations." + PARTS[part])
    primary = mod.PRIMARY[part]
    all_rows, items = [], []
    for i in range(cfg["n"]):
        rows = json.loads((folder / f"{i:05d}.json").read_text(encoding="utf8"))
        check(rows, part, i)
        all_rows.extend(rows)
        if not cfg["audit"]:
            items.append(summarize(rows, part, mod.metrics))
    write_table(folder / "paired.csv", all_rows)
    files = ["manifest.json", "paired.csv"]
    if items:
        if primary not in items[0] or any(r.keys() != items[0].keys() for r in items):
            raise ValueError("Missing primary or inconsistent endpoints")
        stats = estimates(items)
        write_table(folder / "family_stats.csv", [dict(family=i, **r) for i, r in enumerate(items)])
        checkpoint(
            folder / "summary.json",
            dict(part=part, rows=len(all_rows), primary=primary, estimates=stats),
        )
        files += ["family_stats.csv", "summary.json"]
        print(part, primary, stats[primary])
    dest = folder.parent / f"{part}.zip"
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for file in files:
            z.write(folder / file, arcname=part + "/" + file)
        for i in range(cfg["n"]):
            name = f"{i:05d}.json"
            z.write(folder / name, arcname=part + "/" + name)
    print(len(all_rows), "rows", dest, flush=True)


def hashes(part):
    files = [
        Path(__file__).resolve(),
        *(ROOT / "explorations" / (s + ".py") for s in ("design_pairs", "metrics", PARTS[part])),
        *sorted(LAB.glob("*.py")),
    ]
    return {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(
            p.read_text(encoding="utf8").encode("utf8")
        ).hexdigest()
        for p in files
    }


def run(a):
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoConfig
    from binding_screen import model_for, freeze
    from design import digest, file_hash
    from pollution_run import checkpoint, groups, Context
    from explorations.design_pairs import batch
    from explorations.metrics import check

    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True, use_fast=True)
    cfg = AutoConfig.from_pretrained(a.model, local_files_only=True)
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        revision = git.stdout.strip() or "unknown"
    except FileNotFoundError:
        revision = "unknown"
    model_dir = Path(a.model)
    meta = dict(
        torch=str(torch.__version__),
        hf=transformers.__version__,
        git=revision,
        config=file_hash(model_dir / "config.json"),
        vocab=digest(sorted(tok.get_vocab().items())),
        template=digest(tok.chat_template),
    )
    tag = f"{a.stage}-{a.style}-g{a.gap}-s{a.seed}-n{a.n}" + ("-audit" if a.audit else "")
    out = a.out / model_dir.resolve().name / tag
    model = None
    with torch.inference_mode():
        for part in dict.fromkeys(a.parts):
            context = None
            mod = importlib.import_module("explorations." + PARTS[part])
            folder = out / part
            settings = {k: v for k, v in vars(a).items() if k not in ("out", "parts", "report")}
            freeze(folder, dict(meta, settings=dict(settings, part=part), hashes=hashes(part)))
            for i in range(a.n):
                path = folder / f"{i:05d}.json"
                if path.exists():
                    check(json.loads(path.read_text(encoding="utf8")), part, i)
                    continue
                rows = batch(tok, part, a.seed, i, a.gap, a.style)
                cut, chunks = groups(rows)
                if len(rows[0][1]) + max(a.limit, 64) > cfg.max_position_embeddings:
                    raise ValueError("Context length exceeded")
                records = []
                for chunk in chunks:
                    if not a.audit:
                        if context is None:
                            if model is None:
                                model = model_for(a.model, a.device)
                            context = Context(model, tok, argparse.Namespace(**settings, part=part))
                        context.start(chunk[0][1], cut)
                    for row in chunk:
                        records.append(row[0] if a.audit else mod.collect(context, row))
                check(records, part, i)
                checkpoint(path, records)
                print(part, i + 1, "/", a.n, flush=True)
            report(folder)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, help="Rebuild the report from a complete part directory")
    p.add_argument("--model", help="Local model directory")
    p.add_argument("--revision", default="unspecified", help="Model revision for the run manifest")
    p.add_argument("--parts", choices=list(PARTS), nargs="+")
    p.add_argument("--stage", choices=STAGES, default="smoke")
    p.add_argument("--seed", type=int)
    p.add_argument("--n", type=int)
    p.add_argument("--out", type=Path, default=Path("outputs/explorations"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=80)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--gap", type=int, default=6)
    p.add_argument("--style", choices=("native", "plain"), default="native")
    p.add_argument("--audit", action="store_true", help="Verify token pairings without inference")
    a = p.parse_args()
    if a.report:
        report(a.report)
        return
    if not a.model or not a.parts:
        p.error("select --model and --parts, or use --report")
    n, seed = STAGES[a.stage]
    a.n = n if a.n is None else a.n
    a.seed = seed if a.seed is None else a.seed
    if min(a.n, a.chunk, a.limit) < 1 or a.gap % 2 or not 2 <= a.gap <= 58:
        p.error("n, chunk and limit must be positive. Use an even gap from 2 through 58.")
    run(a)


if __name__ == "__main__":
    main()
