"""CLI runner for mechanism-driven source-control methods (M1, M2, M3, M3b, M6, M7)."""

import argparse
from pathlib import Path
import subprocess
import sys

from action_control import learn
from action_control.tasks import STAGES, examples
from action_methods import ALL_METHODS, TRAINED_METHODS, ZERO_TRAIN_METHODS
from action_methods.runner import (
    arm_names,
    collect_train_features_one,
    evaluate_one,
    fit_all_models,
    load_models,
    write_report,
)
from design import digest, dump, file_hash
from recovery.storage import read_batch, write_batch
from run_control import ROOT, hashes


def resolve_methods(raw: list) -> list:
    out = []
    for item in raw:
        if item == "all":
            out.extend(ALL_METHODS)
        elif item == "zero_train":
            out.extend(ZERO_TRAIN_METHODS)
        elif item == "trained":
            out.extend(TRAINED_METHODS)
        elif item in ALL_METHODS:
            out.append(item)
        else:
            raise ValueError(f"Unknown method selector: {item}")
    # Preserve canonical order without duplicates.
    seen = set()
    return [m for m in ALL_METHODS if m in out and not (m in seen or seen.add(m))]


def dest(a, model: str) -> Path:
    tag = f"{a.stage}-{'_'.join(m.split('_')[0] for m in a.methods)}"
    if a.audit:
        tag += "-audit"
    return a.out / Path(model).resolve().name / tag


def run_model(a, code: dict):
    import torch
    import transformers as hf
    from binding_screen import freeze, model_for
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
    if (getattr(cfg, "rope_scaling", None) or {}).get("rope_type", "default") not in (
            "default", "linear", "llama3"):
        raise ValueError("Static RoPE required")
    files = sorted(path.glob("model*.safetensors")) or sorted(path.glob("pytorch_model*.bin"))
    if not files and not a.audit:
        raise ValueError("No local weights found")
    p = min(n - 4, max(1, round(2 * n / 3)))

    try:
        git_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        git_rev = "unknown"

    a.maxlen, a.part, a.fit_seed = cfg.max_position_embeddings, "track", 2578201
    folder = dest(a, a.model)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        stage=a.stage,
        methods=a.methods,
        git=git_rev,
        hashes=code,
        model=str(path),
        arch=cfg.model_type,
        layers=n,
        pivot=p,
        settings={k: v for k, v in vars(a).items() if k not in ("out", "model", "models")},
        torch=str(torch.__version__), hf=str(hf.__version__),
        configs={f.name: file_hash(f) for f in sorted(path.glob("*.json"))},
        vocab=digest(sorted(tok.get_vocab().items())), template=digest(tok.chat_template),
        weights={} if a.audit else {f.name: file_hash(f) for f in files},
        schedule=list(STAGES[a.stage]),
    )
    freeze(folder, manifest)

    need_train = any(m in TRAINED_METHODS for m in a.methods) and not a.audit
    train_n, train_seed, test_n, test_seed = STAGES[a.stage]
    ctx = None

    def ensure_ctx():
        nonlocal ctx
        if ctx is None and not a.audit:
            ctx = Context(model_for(path, a.device), tok, a)
            ctx.p = p
            eos = ctx.model.generation_config.eos_token_id
            ctx.eos.update(eos if isinstance(eos, list) else [eos])
            if "<|eot_id|>" in tok.get_vocab():
                ctx.eos.add(tok.convert_tokens_to_ids("<|eot_id|>"))
        return ctx

    models = {}
    train_info = {}
    if need_train:
        train_dir = folder / "train"
        train_dir.mkdir(exist_ok=True)
        bag_files = []
        for i in range(train_n):
            bf = train_dir / f"{i:05d}.pt"
            bag_files.append(bf)
            if bf.exists():
                continue
            ensure_ctx()
            fam_bags = []
            with torch.inference_mode():
                for sample in examples(tok, train_seed, i, a.stage, True, a.limit, a.maxlen):
                    fam_bags.append(
                        collect_train_features_one(ctx, sample, a.methods, a.step, a.eps)
                    )
            learn.save(bf, fam_bags)
            print(folder, "train", i + 1, "/", train_n, flush=True)

        ckpt = folder / "models.pt"
        fp = digest([file_hash(bf) for bf in bag_files])
        if not ckpt.exists():
            all_bags = [
                b for bf in bag_files
                for b in torch.load(bf, map_location="cpu", weights_only=True)
            ]
            states, train_info = fit_all_models(all_bags, a.methods, a.fit_seed, a.epochs)
            train_info["fingerprint"] = fp
            learn.save(ckpt, dict(states=states, info=train_info))
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        train_info = saved["info"]
        if train_info["fingerprint"] != fp:
            raise ValueError("Training features changed. Choose a new output directory.")
        train_info["checkpoint"] = file_hash(ckpt)
        freeze(folder / "evaluation", dict(checkpoint=train_info["checkpoint"], fingerprint=fp))
        dump(folder / "training.json", train_info)
        models = load_models(saved["states"])

    unavailable = [] if a.audit else [m for m in a.methods if m in TRAINED_METHODS and m not in models]
    active = [m for m in a.methods if m not in unavailable]
    if unavailable:
        print("UNFITTED, excluded from evaluation:", unavailable, flush=True)
    test_dir = folder / "test"
    test_dir.mkdir(exist_ok=True)
    all_rows = []
    for i in range(test_n):
        bf = test_dir / f"{i:05d}.json.gz"
        if bf.exists():
            batch = read_batch(bf)
            all_rows.extend(batch)
            continue
        ensure_ctx()
        batch = []
        with torch.inference_mode():
            for sample in examples(tok, test_seed, i, a.stage, False, a.limit, a.maxlen):
                batch.append(evaluate_one(ctx, sample, active, models, a.step, a.eps))
        write_batch(bf, batch)
        all_rows.extend(batch)
        print(folder, "test", i + 1, "/", test_n, flush=True)

    if not a.audit:
        arms = arm_names(active)
        summary = write_report(
            folder,
            all_rows,
            arms,
            test_n,
            dict(
                stage=a.stage,
                methods=active, requested=a.methods, unavailable=unavailable,
                model=Path(a.model).resolve().name,
                training=train_info,
            ),
        )
        print("back counts:", summary["views"].get("back", {}).get("counts", {}), flush=True)
        print("cross_order_back:", summary["cross_order_back"], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--model")
    group.add_argument("--models", nargs="+")
    ap.add_argument("--out", type=Path, default=Path("outputs/action_methods"))
    ap.add_argument("--stage", choices=STAGES, default="smoke")
    ap.add_argument(
        "--methods",
        nargs="+",
        default=["all"],
        help="Subset of methods or groups: all, zero_train, trained, or individual method IDs.",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--audit", action="store_true")
    for k, v in dict(limit=80, chunk=512, epochs=32, step=32, eps=4).items():
        ap.add_argument("--" + k, type=int, default=v)
    a = ap.parse_args()
    if min(a.limit, a.chunk, a.epochs, a.step, a.eps) <= 0:
        ap.error("limit, chunk, epochs, step and eps must be positive")
    a.methods = resolve_methods(a.methods)
    script = Path(__file__).resolve()
    code = hashes([script, *sorted((ROOT / "action_control").glob("*.py")), *sorted((ROOT / "action_methods").glob("*.py"))])

    if a.model:
        return run_model(a, code)

    for m in a.models:
        cmd = [
            sys.executable,
            str(script),
            "--model",
            m,
            "--out",
            str(a.out),
            "--stage",
            a.stage,
            "--device",
            a.device,
            "--methods",
            *a.methods,
        ]
        for k in ("limit", "chunk", "step", "eps", "epochs"):
            cmd.extend(["--" + k, str(getattr(a, k))])
        if a.audit:
            cmd.append("--audit")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
