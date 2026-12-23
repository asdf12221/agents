"""Feasibility studies 3/4/5 on held-out pairs of complete agent calls."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from run_control import ROOT, hashes
from action_control import learn, study
from action_control.tasks import STAGES
from action_control.report import report, combine
from recovery.storage import read_batch, write_batch
from design import digest, dump, file_hash


def dest(a, model):
    tag = a.stage + "-" + "".join(a.studies) + ("-audit" if a.audit else "")
    return a.out / Path(model).resolve().name / tag


def load_students(folder, paths, a):
    import torch
    fingerprint = digest([file_hash(p) for p in paths])
    checkpoint = folder / "students.pt"
    if not checkpoint.exists():
        data = [row for p in paths for row in torch.load(p, map_location="cpu", weights_only=True)]
        states, info = learn.fit(data, a.fit_seed, a.epochs)
        info.update(methods=list(states), fingerprint=fingerprint)
        learn.save(checkpoint, dict(states=states, info=info))
    obj = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if obj["info"]["fingerprint"] != fingerprint:
        raise ValueError("Training data changed. Use a fresh output directory")
    dump(folder / "training.json", dict(obj["info"], checkpoint=file_hash(checkpoint)))
    print("training", obj["info"], flush=True)
    return {name: learn.Student(state) for name, state in obj["states"].items()}


def run(a, code):
    import torch
    import transformers as hf
    from binding_screen import model_for, freeze
    from pollution_run import Context

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    path = Path(a.model).resolve()
    tok = hf.AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    cfg = hf.AutoConfig.from_pretrained(path, local_files_only=True)
    n = cfg.num_hidden_layers
    if (cfg.model_type not in ("qwen3", "llama") or n < 7
            or getattr(cfg, "use_sliding_window", False)
            or "sliding_attention" in (getattr(cfg, "layer_types", None) or [])):
        raise ValueError("Full attention Qwen3 or Llama required")
    if "5" in a.studies and (getattr(cfg, "rope_scaling", None) or {}).get(
            "rope_type", "default") not in ("default", "linear", "llama3"):
        raise ValueError("Study 5 requires static RoPE")
    p = min(n - 4, max(1, round(2*n/3)))
    files = sorted(path.glob("model*.safetensors")) or sorted(path.glob("pytorch_model*.bin"))
    if not files and not a.audit:
        raise ValueError("No local weights found")
    try:
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        git = "unknown"
    a.maxlen, a.part, a.fit_seed = cfg.max_position_embeddings, "track", 2578199
    settings = {k: v for k, v in vars(a).items() if k not in
                ("model", "out", "report", "models", "collect")}
    manifest = dict(settings=settings, hashes=code, git=git, command=sys.argv,
                    model=str(path), arch=cfg.model_type, layers=n, pivot=p,
                    schedule=list(STAGES[a.stage]), torch=str(torch.__version__),
                    threads=torch.get_num_threads(), hf=hf.__version__, implementation="eager",
                    configs={f.name: file_hash(f) for f in sorted(path.glob("*.json"))},
                    weights={} if a.audit else {f.name: file_hash(f) for f in files},
                    vocab=digest(sorted(tok.get_vocab().items())), template=digest(tok.chat_template))
    folder = dest(a, a.model)
    if (folder / "manifest.json").exists():
        # Preserve the first invocation even if resuming from the single-model CLI.
        manifest["command"] = json.loads((folder / "manifest.json").read_text("utf8"))["command"]
    freeze(folder, manifest)
    ctx, students = None, {}
    train_n, _, test_n, _ = STAGES[a.stage]
    for split, size in (("train", train_n), ("test", test_n)):
        if split == "train" and "4" not in a.studies:
            continue
        root = folder / split
        root.mkdir(exist_ok=True)
        features = []
        for i in range(size):
            batch_file = root / f"{i:05d}.json.gz"
            xy_file = root / f"{i:05d}.pt"
            save_xy = split == "train" and not a.audit
            if save_xy:
                features.append(xy_file)
            if batch_file.exists():
                study.validate(read_batch(batch_file), settings, split, i, students)
                if save_xy and not xy_file.exists():
                    raise ValueError(f"Missing training features {xy_file}")
                continue
            if not a.audit and ctx is None:
                ctx = Context(model_for(path, a.device), tok, a)
                ctx.p = p
                eos = ctx.model.generation_config.eos_token_id
                ctx.eos.update(eos if isinstance(eos, list) else [eos])
                if "<|eot_id|>" in tok.get_vocab():
                    ctx.eos.add(tok.convert_tokens_to_ids("<|eot_id|>"))
            with torch.inference_mode():
                batch, xy = study.collect_family(ctx, tok, settings, split, i, students)
            if save_xy:
                learn.save(xy_file, xy)
            write_batch(batch_file, batch)
            print(folder, split, i+1, "/", size, flush=True)
        if features:
            students = load_students(folder, features, a)
    report(folder, code)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--model")
    group.add_argument("--models", nargs="+")
    group.add_argument("--report", type=Path)
    group.add_argument("--collect", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("outputs/action_control"))
    ap.add_argument("--stage", choices=STAGES, default="smoke")
    ap.add_argument("--studies", choices=("3", "4", "5"), nargs="+", default=["3", "4", "5"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--audit", action="store_true")
    for k, v in dict(limit=80, chunk=512, epochs=32, step=32, eps=4).items():
        ap.add_argument("--" + k, type=int, default=v)
    a = ap.parse_args()
    a.studies = sorted(set(a.studies))
    if min(a.limit, a.chunk, a.epochs, a.eps) <= 0 or a.step <= 2*a.eps:
        ap.error("Need positive settings, step must exceed 2*eps")
    script = Path(__file__).resolve()
    code = hashes([script, *sorted((ROOT / "action_control").glob("*.py"))])
    if a.report:
        return report(a.report, code)
    if a.collect:
        return combine(a.collect, a.out, code)
    if a.model:
        return run(a, code)
    folders = [dest(a, m) for m in a.models]
    if len(set(folders)) != len(folders):
        ap.error("Use unique model directory names")
    for model in a.models:
        args = [sys.executable, str(script), "--model", model, "--out", str(a.out),
                "--stage", a.stage, "--device", a.device, "--studies", *a.studies]
        for k in ("limit", "chunk", "step", "eps", "epochs"):
            args.extend(["--"+k, str(getattr(a, k))])
        subprocess.run(args + (["--audit"] if a.audit else []), check=True)
    combine(folders, a.out, code)


if __name__ == "__main__":
    main()
