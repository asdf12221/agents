"""Direction 4 CLI: HistoFlow Harm Prediction (HarmFlow) + Value-Only + Logit-Margin Baselines.

Usage:
  # 1) Offline post-hoc audit on existing events.json (no GPU needed):
  python run_histoflow_harm.py --offline-events results/histoflow_t/Qwen3-4B/pilot-action-action-four-snapshot-gain/action/events.json

  # 2) Full GPU run on local Qwen3-1.7B / Qwen3-4B checkpoints:
  python run_histoflow_harm.py --model models/Qwen3-4B --stage pilot --datasets action four_hard snapshot
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

_H123 = str(Path(__file__).resolve().parent / "experiments" / "histoflow_h123")
if _H123 not in sys.path:
    sys.path.insert(0, _H123)

import numpy as np
import torch

from histoflow_role.harm_flow import (
    ConditionalHarmFlowModel,
    HarmGatedDetector,
    build_event_harm_context,
    evaluate_harm_and_baselines,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline-events", type=Path, help="Run post-hoc Clean FPR & Value-Only audit on existing events.json")
    p.add_argument("--model", type=Path, help="Local model directory (required unless --offline-events)")
    p.add_argument("--datasets", nargs="+", choices=["action", "four", "four_hard", "snapshot"],
                   default=["action", "four_hard", "snapshot"])
    p.add_argument("--out", type=Path, default=Path("outputs/histoflow_harm"))
    p.add_argument("--stage", choices=["smoke", "pilot", "main"], default="pilot")
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=96)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--delta", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--target-clean-fpr", type=float, default=0.05)
    p.add_argument("--harm-target", choices=["obs", "gold"], default="obs",
                   help="obs = label-free [margin_drop, p_top1_drop, kl_shift]; gold = oracle H_i = D_att - D_orig")
    p.add_argument("--cap", type=int, help="Cap families per split for fast debugging")
    p.add_argument("--audit", action="store_true")
    return p.parse_args(argv)


def run_offline_audit(events_path: Path) -> dict:
    rows = json.loads(events_path.read_text(encoding="utf8"))
    report = evaluate_harm_and_baselines(rows, snapshot=False)
    print(f"=== Offline Audit: {events_path} ===")
    for view, v in report.items():
        vo = v["methods"].get("value_only", {})
        if v["is_clean_view"]:
            print(
                f"  {view:8s} (CLEAN, n={v['binary']:4d}): "
                f"VO_clean_fpr={vo.get('clean_fpr'):.4f} ({vo.get('clean_alarms')}/{vo.get('clean_total')})"
            )
        else:
            cls = vo.get("cls", {})
            print(
                f"  {view:8s} (n={v['binary']:4d}, rivals={v['rivals']:3d}): "
                f"VO_acc={cls.get('accuracy', float('nan')):.4f} "
                f"AUROC={vo.get('known_auc', float('nan')):.4f} "
                f"Prec={cls.get('precision', float('nan')):.4f} "
                f"Rec={cls.get('recall', float('nan')):.4f} "
                f"BlindAUC={vo.get('blind_auc', float('nan')):.4f}"
            )
    return report


def run_gpu_pipeline(a) -> dict:
    import transformers as hf
    from action_control.learn import save
    from binding_screen import model_for
    from design import dump
    from histoflow_role.features import probe_layers
    from histoflow_role.trajectory_data import families
    from histoflow_role.trajectory_flow import references, score, train
    from histoflow_role.trajectory_probe import collect, measure_event_harm
    from pollution_run import Context

    model = a.model.resolve()
    tok = hf.AutoTokenizer.from_pretrained(model, local_files_only=True, use_fast=True)
    cfg = hf.AutoConfig.from_pretrained(model, local_files_only=True)
    n_layers = cfg.num_hidden_layers
    layers = probe_layers(n_layers, a.layers)
    late_layers = layers[len(layers) // 2 :]

    out_dir = a.out / model.name / f"{a.stage}-harm-{a.harm_target}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.audit:
        counts = Counter()
        for ds in a.datasets:
            for split, _, cases in families(tok, a.stage, ds, a.limit, cfg.max_position_embeddings, a.cap):
                counts[f"{ds}_{split}"] += len(cases)
        summary = {"status": "audit_only", "counts": dict(counts), "layers": layers, "late_layers": late_layers}
        dump(out_dir / "summary.json", summary)
        return summary

    ctx = Context(model_for(model, a.device), tok, argparse.Namespace(part="track", **vars(a)))
    ctx.p = min(n_layers - 4, max(1, round(2 * n_layers / 3)))
    eos = ctx.model.generation_config.eos_token_id
    ctx.eos.update(eos if isinstance(eos, list) else [eos])
    if "<|eot_id|>" in tok.get_vocab():
        ctx.eos.add(tok.convert_tokens_to_ids("<|eot_id|>"))

    train_rows, train_cases, tests = [], [], {}
    for ds in list(dict.fromkeys(["action", *a.datasets])):
        for split, i, cases in families(tok, a.stage, ds, a.limit, cfg.max_position_embeddings, a.cap):
            if split == "train" and ds != "action":
                continue
            if split == "test" and ds not in a.datasets:
                continue
            shard = out_dir / ds / split / f"{i:05d}.pt"
            shard.parent.mkdir(parents=True, exist_ok=True)
            if shard.exists():
                rows = torch.load(shard, map_location="cpu", weights_only=True)
            else:
                rows = [collect(ctx, c, layers, a.delta, a.limit, a.chunk) for c in cases]
                # Measure causal event harm H_i on training split (both Conflict & Clean)
                if split == "train":
                    for r, c in zip(rows, cases):
                        if not r.get("stops"):
                            continue
                        r["harm_gt"] = [
                            measure_event_harm(ctx, c, r, ev, stage=4, layers=late_layers, delta=a.delta)
                            for ev in range(len(c["spans"]))
                        ]
                save(shard, rows)
            if split == "train":
                train_rows.extend(rows)
                train_cases.extend(cases)
            else:
                tests.setdefault(ds, []).extend(rows)

    # 1) Fit Value-Only usage flow strictly on normal train families (no test leakage)
    fit_norm, cal_norm = references(train_rows)
    cal_ids = {r["meta"]["family"] for r in cal_norm}
    fit_all_train = [r for r in train_rows if r["meta"]["family"] not in cal_ids and r.get("stops")]
    cal_all_train = [r for r in train_rows if r["meta"]["family"] in cal_ids and r.get("stops")]

    vo_net, vo_info = train(fit_norm, "value_only", gain=False, epochs=a.epochs, seed=2578401)
    all_test = [r for rows in tests.values() for r in rows]
    score(vo_net, fit_all_train + cal_all_train + all_test, "value_only", gain=False, cnf_steps=0)

    # 2) Fit ConditionalHarmFlowModel on train-split intervention harm H_i (both Conflict + Clean)
    harm_ctxs, harm_y = [], []
    for r in fit_all_train:
        if "harm_gt" not in r:
            continue
        for ev, h_rec in enumerate(r["harm_gt"]):
            att = h_rec["attenuate"]
            harm_ctxs.append(build_event_harm_context(r, ev, stage=4))
            if a.harm_target == "gold":
                harm_y.append([att["harm_gold"]])
            else:
                harm_y.append([att["margin_drop"], att["p_top1_drop"], att["kl_shift"]])

    harm_model = ConditionalHarmFlowModel(
        h_dim=len(harm_y[0]),
        dir_dim=8,
        hidden=96,
        seed=2579001,
    )
    harm_info = harm_model.fit(harm_ctxs, np.asarray(harm_y, dtype=np.float32), epochs=a.epochs)

    # 3) Calibrate HarmGatedDetector on held-out calibration families (including Clean)
    detector = HarmGatedDetector(harm_model, tau_usage=0.0, stage=4)
    cal_info = detector.calibrate(cal_all_train, target_clean_fpr=a.target_clean_fpr)
    detector.score_rows(all_test, n_flow_samples=16)

    # 4) Evaluate all views (Back, Wide, Clean0/1, Four_Hard, Snapshot) + Logit-Margin Baselines
    summary = {
        "status": "complete",
        "layers": layers,
        "late_layers": late_layers,
        "value_only_train": vo_info,
        "harm_flow_train": harm_info,
        "calibration": cal_info,
        "datasets": {},
    }
    import math
    def _clean(x):
        if isinstance(x, dict):
            return {k: _clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_clean(v) for v in x]
        return None if isinstance(x, float) and not math.isfinite(x) else x

    for ds, rows in tests.items():
        summary["datasets"][ds] = evaluate_harm_and_baselines(rows, snapshot=(ds == "snapshot"))
        for r in rows:
            r.pop("states", None)
            r.pop("request", None)
        dump(out_dir / ds / "events_harm.json", _clean(rows))

    dump(out_dir / "summary.json", _clean(summary))
    print(f"[histoflow_harm] Done -> {out_dir / 'summary.json'}")
    return summary


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.offline_events:
        run_offline_audit(a.offline_events)
        return 0
    if not a.model:
        print("Error: specify either --offline-events or --model", file=sys.stderr)
        return 2
    run_gpu_pipeline(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
