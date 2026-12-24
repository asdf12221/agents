"""Main CLI for Attention-MLP Feedback Dynamics (Study 1 & 2) and Flow Matching Transfer (Study 3)."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys
from typing import List

from feedback_dynamics import LAYOUTS, STAGES
from feedback_dynamics.flow_transfer import (
    run_transfer_a_cross_layout,
    run_transfer_b_causal_sensitivity,
    run_transfer_c_flow_gated_steering,
)
from feedback_dynamics.hypotheses import (
    evaluate_head_ablation_control,
    evaluate_hypotheses_batch,
    rank_suppression_heads,
)
from feedback_dynamics.report import (
    summarize_study1_trajectory,
    summarize_study2_hypotheses,
    write_markdown_report,
)
from feedback_dynamics.trajectory import evaluate_trajectory_batch
from retention.plan import windows

ROOT = Path(__file__).resolve().parent


def _write_gz_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf8") as f:
        json.dump(obj, f, allow_nan=False)
    temp.replace(path)


def _read_gz_json(path: Path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return json.load(f)


def run_for_model(args: argparse.Namespace, model_path_str: str) -> dict:
    import torch
    import transformers as hf
    from binding_screen import model_for
    from controlprobe.design import prepare
    from pollution_run import Context

    cfg = hf.AutoConfig.from_pretrained(model_path_str, local_files_only=True)
    tok = hf.AutoTokenizer.from_pretrained(model_path_str, local_files_only=True, use_fast=True)
    n_layers = int(cfg.num_hidden_layers)
    if n_layers < 6 or cfg.model_type not in ("qwen3", "llama"):
        raise ValueError(f"Unsupported architecture: {cfg.model_type} with {n_layers} layers")
    pivot = min(n_layers - 4, max(1, round(n_layers * 2 / 3)))
    win = windows(pivot, n_layers)

    n_seeds, base_seed = STAGES[args.stage]
    model_name = Path(model_path_str).resolve().name
    out_dir = Path(args.out) / model_name / (args.stage + ("-audit" if args.audit else ""))
    out_dir.mkdir(parents=True, exist_ok=True)

    a_ns = argparse.Namespace(
        n=n_seeds,
        seed=base_seed,
        part="track", study="gain", limit=96, chunk=512,
        gap=6,
        protocol="native",
    )

    try:
        git_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        git_rev = "unknown"

    manifest = dict(model=str(Path(model_path_str).resolve()), seed=base_seed, n=n_seeds,
                    git=git_rev, device=args.device, audit=args.audit, config=cfg.to_dict(),
                    torch=str(torch.__version__), transformers=hf.__version__)
    stamp = out_dir / "manifest.json"
    encoded = json.dumps(manifest, sort_keys=True, indent=2)
    if stamp.exists() and stamp.read_text(encoding="utf8") != encoded:
        raise ValueError("Run metadata changed. Use a fresh --out directory.")
    stamp.write_text(encoded, encoding="utf8")
    ctx = None
    if not args.audit:
        ctx = Context(model_for(model_path_str, args.device), tok, a_ns)
        eos = ctx.model.generation_config.eos_token_id
        ctx.eos.update(eos if isinstance(eos, list) else [eos])
        if "<|eot_id|>" in tok.get_vocab():
            ctx.eos.add(tok.convert_tokens_to_ids("<|eot_id|>"))

    want_s1 = args.study in ("all", "trajectory", "flow_transfer")
    want_s2 = args.study in ("all", "hypotheses", "flow_transfer")
    want_s3 = args.study in ("all", "flow_transfer")

    prepared_list = []
    traj_records: List[dict] = []
    hyp_records: List[dict] = []

    with torch.inference_mode():
        for i in range(n_seeds):
            prepared = prepare(tok, a_ns, i, cfg.max_position_embeddings)
            prepared_list.append(prepared)

            if want_s1:
                f_traj = out_dir / "study1_trajectory" / f"{i:05d}.json.gz"
                if f_traj.exists():
                    batch = _read_gz_json(f_traj)
                else:
                    batch = evaluate_trajectory_batch(ctx, prepared, pivot, layouts=LAYOUTS)
                    _write_gz_json(f_traj, batch)
                traj_records.extend(batch)

            if want_s2:
                f_hyp = out_dir / "study2_hypotheses" / f"{i:05d}.json.gz"
                if f_hyp.exists():
                    hbatch = _read_gz_json(f_hyp)
                else:
                    hbatch = evaluate_hypotheses_batch(ctx, prepared, pivot, layouts=LAYOUTS)
                    _write_gz_json(f_hyp, hbatch)
                hyp_records.extend(hbatch)

    summary = {
        "model": str(Path(model_path_str).resolve()),
        "model_name": model_name,
        "arch": cfg.model_type,
        "layers": n_layers,
        "pivot": pivot,
        "far_layers": list(win["far"]),
        "stage": args.stage,
        "n_seeds": n_seeds,
        "git": git_rev,
    }

    summary["args"] = vars(args)
    summary["audit"] = args.audit
    split = n_seeds // 2
    summary["discovery_families"] = list(range(split))
    summary["heldout_families"] = list(range(split, n_seeds))
    summary["coverage"] = {}
    for tag, rows in (("trajectory",traj_records), ("hypotheses",hyp_records)):
        if rows:
            summary["coverage"][tag] = {
                layout: dict(planned=sum(r["layout"]==layout for r in rows),
                             eligible=None if args.audit else sum(r["eligible"] for r in rows if r["layout"]==layout))
                for layout in LAYOUTS}
    if want_s1:
        summary["study1_trajectory"] = summarize_study1_trajectory(traj_records)

    if want_s2:
        head_ranking = rank_suppression_heads([r for r in hyp_records if r["meta"]["family"] < split], top_k=args.top_k_heads)
        top_map = {int(k): v for k, v in head_ranking.get("top_head_map", {}).items()}
        with torch.inference_mode():
            head_ablation = evaluate_head_ablation_control(
                ctx,
                prepared_list[split:],
                pivot,
                top_map,
                layout="back",
                max_pairs=args.max_control_pairs,
            )
        summary["study2_hypotheses"] = summarize_study2_hypotheses(
            hyp_records, head_ranking, head_ablation
        )

    if want_s3 and not args.audit:
        transfer_a, flow_model = run_transfer_a_cross_layout(traj_records, seed=base_seed + 100)
        transfer_b = run_transfer_b_causal_sensitivity([r for r in hyp_records if r["meta"]["family"] >= split], flow_model)
        tau = transfer_a.get("healthy_cond_tau_p90") or transfer_a.get("healthy_tau_p90")
        with torch.inference_mode():
            transfer_c = run_transfer_c_flow_gated_steering(
                ctx,
                prepared_list[split:],
                pivot,
                flow_model,
                tau=tau,
                mlp_damp_gamma=args.mlp_damp_gamma,
                max_pairs_per_layout=args.max_control_pairs,
            )
        summary["study3_flow_transfer"] = {
            "transfer_a_cross_layout": transfer_a,
            "transfer_b_causal_sensitivity": transfer_b,
            "transfer_c_flow_gated_steering": transfer_c,
        }

    import math
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k,v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        return None if isinstance(x, float) and not math.isfinite(x) else x
    (out_dir / "summary.json").write_text(json.dumps(clean(summary), indent=2, allow_nan=False), encoding="utf8")
    write_markdown_report(summary, out_dir / "REPORT.md")
    print(f"[feedback_dynamics] Done {model_name} -> {out_dir / 'summary.json'}")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True, help="Local model directories (small-model-first: Qwen3-4B, Qwen3-1.7B)")
    parser.add_argument("--stage", choices=sorted(STAGES.keys()), default="pilot")
    parser.add_argument("--study", choices=("all", "trajectory", "hypotheses", "flow_transfer"), default="all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="outputs/feedback_dynamics")
    parser.add_argument("--top-k-heads", type=int, default=8)
    parser.add_argument("--mlp-damp-gamma", type=float, default=0.25)
    parser.add_argument("--max-control-pairs", type=int, default=128)
    parser.add_argument("--audit", action="store_true", help="Dry-run data construction without loading weights")
    args = parser.parse_args(argv)

    if min(args.top_k_heads, args.max_control_pairs) < 1 or not 0 <= args.mlp_damp_gamma <= 1:
        parser.error("Require positive head/pair counts and gamma in [0,1]")
    for m in args.models:
        run_for_model(args, m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
