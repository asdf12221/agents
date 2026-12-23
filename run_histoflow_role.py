"""CLI runner for counterfactual role-conditioned HistoFlow localization (docs/HISTOFLOW_ROLE.md).

Small-model-first default: Qwen3-4B and Qwen3-1.7B.
"""

import argparse
from pathlib import Path
import subprocess
import sys

from action_control import learn
from action_control.tasks import STAGES, VIEWS, cells, examples
from design import digest, dump, file_hash
from histoflow_role.eval_role import (
    collect_role_records_one,
    evaluate_role_localization,
    fit_role_flow_and_calibrator,
    write_events_csv,
)
from histoflow_role.features import probe_layers
from run_control import ROOT, hashes


def dest_role(a, model: str) -> Path:
    tag = f"{a.stage}-roleflow"
    if a.wide_only:
        tag += "-wideonly"
    if a.with_pos_control:
        tag += "-posctrl"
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
    if (
        cfg.model_type not in ("qwen3", "llama")
        or n < 7
        or getattr(cfg, "use_sliding_window", False)
        or "sliding_attention" in (getattr(cfg, "layer_types", None) or [])
    ):
        raise ValueError("Full attention Qwen3 or Llama required")
    files = sorted(path.glob("model*.safetensors")) or sorted(path.glob("pytorch_model*.bin"))
    if not files and not a.audit:
        raise ValueError("No local weights found")
    p = min(n - 4, max(1, round(2 * n / 3)))
    layers = probe_layers(n, count=a.num_layers)

    try:
        git_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        git_rev = "unknown"

    a.maxlen, a.part, a.fit_seed = cfg.max_position_embeddings, "track", 2578401
    folder = dest_role(a, a.model)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        stage=a.stage,
        git=git_rev,
        hashes=code,
        model=str(path),
        arch=cfg.model_type,
        layers=n,
        probed_layers=layers,
        pivot=p,
        settings={k: v for k, v in vars(a).items() if k not in ("out", "model", "models")},
        torch=str(torch.__version__),
        hf=str(hf.__version__),
        configs={f.name: file_hash(f) for f in sorted(path.glob("*.json"))},
        vocab=digest(sorted(tok.get_vocab().items())),
        template=digest(tok.chat_template),
        weights={} if a.audit else {f.name: file_hash(f) for f in files},
        schedule=list(STAGES[a.stage]),
    )
    freeze(folder, manifest)
    if a.audit:
        for train, count, seed in [(True, *STAGES[a.stage][:2]), (False, *STAGES[a.stage][2:])]:
            for i in range(count):
                list(examples(tok, seed, i, a.stage, train, a.limit, a.maxlen))
        print("Validated tokenizer and task grid", folder)
        return

    train_n, train_seed, test_n, test_seed = STAGES[a.stage]
    ctx = None

    def ensure_ctx():
        nonlocal ctx
        if ctx is None:
            ctx = Context(model_for(path, a.device), tok, a)
            ctx.p = p
            eos = ctx.model.generation_config.eos_token_id
            ctx.eos.update(eos if isinstance(eos, list) else [eos])
            if "<|eot_id|>" in tok.get_vocab():
                ctx.eos.add(tok.convert_tokens_to_ids("<|eot_id|>"))
        return ctx

    def collect(train, count, seed):
        split = "train" if train else "test"
        root = folder / split
        root.mkdir(exist_ok=True)
        rows = []
        for i in range(count):
            bf = root / f"{i:05d}.pt"
            samples = list(examples(tok, seed, i, a.stage, train, a.limit, a.maxlen))
            if bf.exists():
                batch = torch.load(bf, map_location="cpu", weights_only=True)
            else:
                ensure_ctx()
                with torch.inference_mode():
                    batch = [collect_role_records_one(ctx, x, layers=layers) for x in samples]
                learn.save(bf, batch)
                print(folder, split, i+1, "/", count, flush=True)
            if ([r["meta"] for r in batch] != [sample[0] for sample in samples]
                    or len(batch) != len(cells(a.stage)) * (2 if train else len(VIEWS))):
                raise ValueError(f"Wrong family or incomplete shard: {bf}")
            rows.extend(batch)
        return rows

    train_records = collect(True, train_n, train_seed)
    test_records = collect(False, test_n, test_seed)
    # Fit both configurations on exactly the same task families.
    model, calibrator, fit_info = fit_role_flow_and_calibrator(
        train_records,
        dir_dim=a.dir_dim,
        hidden=a.hidden,
        epochs=a.epochs,
        cnf_steps=a.cnf_steps,
        seed=a.fit_seed,
        use_pos_control=False, wide_only=a.wide_only,
    )
    if model is None:
        dump(folder / "summary.json", dict(status="insufficient_train_support", fit_info=fit_info))
        print("Insufficient normal training support:", fit_info, flush=True)
        return

    eval_out, event_table = evaluate_role_localization(
        test_records, model, calibrator, cnf_steps=a.cnf_steps
    )
    summary = dict(
        model=Path(a.model).resolve().name,
        stage=a.stage,
        probed_layers=layers,
        primary=dict(fit=fit_info, eval=eval_out),
    )

    # 4. Optional explicit position-conditioned control (Section 3 ablation)
    if a.with_pos_control:
        p_model, p_cal, p_info = fit_role_flow_and_calibrator(
            train_records,
            dir_dim=a.dir_dim,
            hidden=a.hidden,
            epochs=a.epochs,
            cnf_steps=a.cnf_steps,
            seed=a.fit_seed,
            use_pos_control=True, wide_only=a.wide_only,
        )
        if p_model is not None:
            p_eval, p_events = evaluate_role_localization(
                test_records, p_model, p_cal, cnf_steps=a.cnf_steps
            )
            write_events_csv(folder / "events_pos.csv", p_events)
            summary["pos_control"] = dict(fit=p_info, eval=p_eval)

    dump(folder / "summary.json", summary)
    write_events_csv(folder / "events.csv", event_table)
    for vname in ("wide", "back"):
        if vname in eval_out["views"]:
            vm = eval_out["views"][vname]["scorers"]["vel_mid"]
            cn = eval_out["views"][vname]["scorers"]["cnf_nll"]
            print(
                f"[{vname}] vel_mid harm_auc={vm['role_known_harm_auroc']} "
                f"persist_auc={vm['role_free_persist_auroc']} | "
                f"cnf_nll harm_auc={cn['role_known_harm_auroc']} "
                f"persist_auc={cn['role_free_persist_auroc']}",
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--model")
    group.add_argument("--models", nargs="+")
    ap.add_argument("--out", type=Path, default=Path("outputs/histoflow_role"))
    ap.add_argument("--stage", choices=STAGES, default="pilot")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--with-pos-control", action="store_true", help="Also run explicit position-conditioned ablation.")
    ap.add_argument("--wide-only", action="store_true", help="Restrict reference and calibration to Wide")
    ap.add_argument("--audit", action="store_true")
    for k, v in dict(limit=80, chunk=512, epochs=60, dir_dim=8, hidden=128, num_layers=6, cnf_steps=12).items():
        ap.add_argument("--" + k.replace("_", "-"), dest=k, type=int, default=v)
    a = ap.parse_args()
    if min(a.limit,a.chunk,a.epochs,a.dir_dim,a.hidden,a.num_layers,a.cnf_steps) < 1:
        ap.error("All numeric arguments must be positive")
    script = Path(__file__).resolve()
    code = hashes(
        [
            script, ROOT / "action_methods" / "common.py",
            *sorted((ROOT / "action_control").glob("*.py")),
            *sorted((ROOT / "histoflow_role").glob("*.py")),
        ]
    )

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
        ]
        for k in ("limit", "chunk", "epochs", "dir_dim", "hidden", "num_layers", "cnf_steps"):
            cmd.extend(["--" + k.replace("_", "-"), str(getattr(a, k))])
        if a.with_pos_control:
            cmd.append("--with-pos-control")
        if a.wide_only:
            cmd.append("--wide-only")
        if a.audit:
            cmd.append("--audit")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
