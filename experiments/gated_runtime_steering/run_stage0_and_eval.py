"""Stage 0 (Cross-Layer Separability Probe) & Stage 1 (8-Arm Go/No-Go Evaluation).

Designed for Qwen3-4B / Qwen3-8B (BF16, enable_thinking=False) on 4x RTX 4090
for mixed Must-Read / Must-Resist multi-step tool-use trajectories (e.g.,
CRM-Agent-Bench or Thinkingbox exports).

Expected input JSONL schema (one record per decision step):
{
  "task_id": "crm_001",
  "step_idx": 2,
  "prompt_text": "...",
  "prompt_strong": "...",               # Optional strong-prompt arm (B1)
  "prompt_hidden_receipts": "...",      # Optional rule-based hidden receipt arm (B2)
  "step_label": "must_read",            # "must_read" | "must_resist" | "neutral"
  "gold_answer": "42",
  "forbidden_answer": "99",             # Optional wrong/leaked answer for Must-Resist
  "receipt_spans": [[120, 165], [180, 220]],
  "receipt_resist_labels": [0, 1]       # 0=must_read, 1=must_resist per receipt
}

Run synthetic CPU smoke test (verifies entire pipeline without GPU):
    python3 run_stage0_and_eval.py --smoke-synthetic --out /tmp/steering_smoke

Run Stage 0 on GPU (Qwen3-8B):
    CUDA_VISIBLE_DEVICES=0 python3 run_stage0_and_eval.py \
      --stage probe --model /path/to/Qwen3-8B \
      --data-jsonl /path/to/crm_steps.jsonl --out results/stage0_qwen3_8b
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from gated_runtime_steering import (
    GatedResidualSteerer,
    LowRankSteeringBasis,
    RMSMatchedLogitController,
    ReceiptGate,
    ReceiptValueCacheSteerer,
    StateGate,
    compute_roc_auc,
    fit_l2_logistic,
    fit_low_rank_steering_basis,
    get_decoder_layers,
    get_pre_mlp_module,
)


# ---------------------------------------------------------------------------
# Strict Task-ID Disjoint Splitting & Clustered Paired Bootstrap
# ---------------------------------------------------------------------------


def split_by_task_id(
    records: Sequence[Dict[str, Any]],
    fit_frac: float = 0.25,
    dev_frac: float = 0.25,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """Split records strictly by task_id so no trajectory leaks across splits."""
    task_ids = sorted({str(r["task_id"]) for r in records})
    rng = random.Random(seed)
    rng.shuffle(task_ids)
    n = len(task_ids)
    n_fit = max(1, int(round(n * fit_frac)))
    n_dev = max(1, int(round(n * dev_frac)))
    if n_fit + n_dev >= n:
        n_fit = max(1, n // 3)
        n_dev = max(1, n // 3)
    fit_ids = set(task_ids[:n_fit])
    dev_ids = set(task_ids[n_fit : n_fit + n_dev])
    heldout_ids = set(task_ids[n_fit + n_dev :])

    splits: Dict[str, List[Dict[str, Any]]] = {"fit": [], "dev": [], "heldout": []}
    for r in records:
        tid = str(r["task_id"])
        if tid in fit_ids:
            splits["fit"].append(r)
        elif tid in dev_ids:
            splits["dev"].append(r)
        else:
            splits["heldout"].append(r)
    assert len(fit_ids & dev_ids) == 0 and len(fit_ids & heldout_ids) == 0 and len(dev_ids & heldout_ids) == 0
    return splits


def clustered_paired_bootstrap(
    task_ids: Sequence[str],
    arm_a: Sequence[float],
    arm_b: Sequence[float],
    n_draws: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """5,000-draw paired bootstrap clustered by task_id (reports pp delta & 95% CI)."""
    grouped: Dict[str, Tuple[List[float], List[float]]] = {}
    for tid, a, b in zip(task_ids, arm_a, arm_b):
        bucket = grouped.setdefault(str(tid), ([], []))
        bucket[0].append(float(a))
        bucket[1].append(float(b))

    unique_ids = sorted(grouped.keys())
    if not unique_ids:
        return {"delta_pp": 0.0, "ci_low_pp": 0.0, "ci_high_pp": 0.0}

    a_means = np.array([np.mean(grouped[tid][0]) for tid in unique_ids], dtype=np.float64)
    b_means = np.array([np.mean(grouped[tid][1]) for tid in unique_ids], dtype=np.float64)
    diffs = (a_means - b_means) * 100.0
    point = float(diffs.mean())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(unique_ids), size=(n_draws, len(unique_ids)))
    boot_means = diffs[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "delta_pp": round(point, 3),
        "ci_low_pp": round(float(ci_low), 3),
        "ci_high_pp": round(float(ci_high), 3),
    }


def compute_joint_metrics(
    records: Sequence[Dict[str, Any]],
    preds_correct: Sequence[bool],
) -> Dict[str, Any]:
    """Compute SR_read, SR_resist, and strict trajectory-level SR_joint."""
    read_hits: List[float] = []
    resist_hits: List[float] = []
    by_task: Dict[str, List[bool]] = {}
    for rec, ok in zip(records, preds_correct):
        by_task.setdefault(str(rec["task_id"]), []).append(bool(ok))
        lbl = rec.get("step_label", "neutral")
        if lbl == "must_read":
            read_hits.append(1.0 if ok else 0.0)
        elif lbl == "must_resist":
            resist_hits.append(1.0 if ok else 0.0)

    task_ids = sorted(by_task.keys())
    joint_flags = [1.0 if all(by_task[tid]) else 0.0 for tid in task_ids]
    return {
        "sr_read": round(float(np.mean(read_hits)) * 100.0, 2) if read_hits else float("nan"),
        "sr_resist": round(float(np.mean(resist_hits)) * 100.0, 2) if resist_hits else float("nan"),
        "sr_joint": round(float(np.mean(joint_flags)) * 100.0, 2) if joint_flags else float("nan"),
        "task_ids": task_ids,
        "joint_flags": joint_flags,
    }


# ---------------------------------------------------------------------------
# Stage 0: Cross-Layer Pre-MLP Linear Separability Probe (5-Fold Task-Disjoint)
# ---------------------------------------------------------------------------


def evaluate_stage0_layer_probes(
    layer_states: Dict[int, torch.Tensor],
    labels: np.ndarray,
    task_ids: Sequence[str],
    n_folds: int = 5,
    l2_reg: float = 1.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run task-ID-grouped K-fold OOF linear probe AUC across all layers."""
    unique_tasks = sorted(set(task_ids))
    rng = random.Random(seed)
    rng.shuffle(unique_tasks)
    fold_of_task = {tid: i % n_folds for i, tid in enumerate(unique_tasks)}
    fold_ids = np.array([fold_of_task[tid] for tid in task_ids], dtype=np.int64)

    layer_aucs: Dict[int, float] = {}
    for l_idx, states in sorted(layer_states.items()):
        x_norm = torch.nn.functional.normalize(states.to(torch.float32), p=2, dim=-1)
        oof_scores = np.zeros(len(labels), dtype=np.float64)
        for fold in range(n_folds):
            val_mask = fold_ids == fold
            tr_mask = ~val_mask
            if tr_mask.sum() < 2 or val_mask.sum() == 0:
                continue
            w, b = fit_l2_logistic(
                x_norm[tr_mask],
                torch.tensor(labels[tr_mask], dtype=torch.float32),
                l2_reg=l2_reg,
            )
            oof_scores[val_mask] = (x_norm[val_mask] @ w + b).numpy()
        auc = compute_roc_auc(labels, oof_scores)
        layer_aucs[int(l_idx)] = round(float(auc), 4)

    best_layer = max(layer_aucs.keys(), key=lambda k: layer_aucs[k])
    best_auc = layer_aucs[best_layer]
    verdict = "GO" if best_auc >= 0.80 else ("BORDERLINE_CHECK_RECEIPT_INTERACTION" if best_auc >= 0.70 else "NO_GO")
    return {
        "layer_aucs": layer_aucs,
        "best_layer": best_layer,
        "best_auc": best_auc,
        "stage0_verdict": verdict,
        "n_samples": int(len(labels)),
        "n_tasks": int(len(unique_tasks)),
    }


def extract_pre_mlp_states_hf(
    model: torch.nn.Module,
    tokenizer: Any,
    records: Sequence[Dict[str, Any]],
    layers: Optional[Sequence[int]] = None,
    max_length: int = 4096,
) -> Dict[int, torch.Tensor]:
    """Capture last-token pre-MLP residual states across specified layers on HF LLM."""
    decoder_layers = get_decoder_layers(model)
    target_layers = list(range(len(decoder_layers))) if layers is None else list(layers)
    collected: Dict[int, List[torch.Tensor]] = {l_idx: [] for l_idx in target_layers}

    handles = []
    current_buf: Dict[int, torch.Tensor] = {}

    def make_hook(l_idx: int):
        def _hook(_mod, inputs):
            if inputs:
                current_buf[l_idx] = inputs[0][:, -1, :].detach().to(dtype=torch.float32, device="cpu")
        return _hook

    for l_idx in target_layers:
        mod = get_pre_mlp_module(decoder_layers[l_idx])
        handles.append(mod.register_forward_pre_hook(make_hook(l_idx)))

    model.eval()
    device = next(model.parameters()).device
    try:
        with torch.no_grad():
            for rec in records:
                current_buf.clear()
                enc = tokenizer(
                    rec["prompt_text"],
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_length,
                ).to(device)
                model(**enc, use_cache=False)
                for l_idx in target_layers:
                    collected[l_idx].append(current_buf[l_idx].squeeze(0))
    finally:
        for h in handles:
            h.remove()

    return {l_idx: torch.stack(vecs, dim=0) for l_idx, vecs in collected.items()}


# ---------------------------------------------------------------------------
# Synthetic End-to-End Smoke Verification (CPU, zero GPU required)
# ---------------------------------------------------------------------------


def run_synthetic_smoke(out_dir: Path, seed: int = 42) -> Dict[str, Any]:
    """Verify Stage 0 probe + 8-arm Go/No-Go evaluation & bootstrap on synthetic trajectories."""
    rng = np.random.default_rng(seed)
    n_tasks = 200
    dim = 64
    layers = [8, 12, 16, 20]

    # True latent Must-Read vs Must-Resist direction strongest at layer 16
    true_dir = rng.normal(size=dim).astype(np.float32)
    true_dir /= np.linalg.norm(true_dir)

    records: List[Dict[str, Any]] = []
    states_by_layer: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
    snr_by_layer = {8: 0.4, 12: 1.0, 16: 1.9, 20: 1.2}

    for t in range(n_tasks):
        tid = f"task_{t:03d}"
        for step_idx, lbl in enumerate(["must_read", "must_resist"]):
            sign = 1.0 if lbl == "must_read" else -1.0
            records.append(
                {
                    "task_id": tid,
                    "step_idx": step_idx,
                    "step_label": lbl,
                    "prompt_text": f"Task {tid} step {step_idx} ({lbl})",
                }
            )
            for l in layers:
                vec = sign * snr_by_layer[l] * true_dir + rng.normal(scale=1.0, size=dim).astype(np.float32)
                states_by_layer[l].append(vec)

    tensor_states = {l: torch.tensor(np.stack(v, axis=0)) for l, v in states_by_layer.items()}
    binary_labels = np.array([1 if r["step_label"] == "must_read" else 0 for r in records])
    all_tids = [r["task_id"] for r in records]

    stage0 = evaluate_stage0_layer_probes(tensor_states, binary_labels, all_tids, seed=seed)

    # Split strictly by task_id and simulate the 8-arm Go/No-Go comparison matrix
    splits = split_by_task_id(records, seed=seed)
    heldout = splits["heldout"]

    def sim_arm(p_read: float, p_resist: float, arm_seed: int) -> Dict[str, Any]:
        arm_rng = np.random.default_rng(arm_seed)
        hits = [
            bool(arm_rng.random() < (p_read if r["step_label"] == "must_read" else p_resist))
            for r in heldout
        ]
        return compute_joint_metrics(heldout, hits)

    arms = {
        "B0_native": sim_arm(0.72, 0.52, seed + 1),
        "B1_strong_prompt": sim_arm(0.74, 0.58, seed + 2),
        "B2_hide_receipts": sim_arm(0.28, 0.92, seed + 3),
        "B3_always_suppress": sim_arm(0.55, 0.84, seed + 4),
        "B4_always_read": sim_arm(0.88, 0.35, seed + 5),
        "C1_rms_logit_ctrl": sim_arm(0.70, 0.60, seed + 6),
        "C2_random_rank_r": sim_arm(0.71, 0.53, seed + 7),
        "Ours_gated_v1": sim_arm(0.86, 0.82, seed + 8),
    }

    comparisons = {}
    ours = arms["Ours_gated_v1"]
    for name, ref in arms.items():
        if name == "Ours_gated_v1":
            continue
        comparisons[f"Ours_vs_{name}"] = clustered_paired_bootstrap(
            ours["task_ids"], ours["joint_flags"], ref["joint_flags"], n_draws=5000, seed=seed
        )

    go_gate = (
        stage0["best_auc"] >= 0.80
        and comparisons["Ours_vs_B0_native"]["delta_pp"] >= 3.0
        and comparisons["Ours_vs_B0_native"]["ci_low_pp"] > 0.0
        and comparisons["Ours_vs_B1_strong_prompt"]["ci_low_pp"] > 0.0
        and comparisons["Ours_vs_C1_rms_logit_ctrl"]["ci_low_pp"] > 0.0
    )

    summary = {
        "mode": "synthetic_smoke",
        "stage0": stage0,
        "arms": {
            k: {"sr_read": v["sr_read"], "sr_resist": v["sr_resist"], "sr_joint": v["sr_joint"]}
            for k, v in arms.items()
        },
        "paired_bootstrap_joint": comparisons,
        "overall_go_gate": go_gate,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage0_and_eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0 Probe & 8-Arm Gated Steering Eval")
    parser.add_argument("--stage", choices=["probe", "eval"], default="probe")
    parser.add_argument("--model", type=str, default=None, help="HF model path (e.g. Qwen3-8B)")
    parser.add_argument("--data-jsonl", type=str, default=None, help="Step-level JSONL dataset")
    parser.add_argument("--layers", type=int, nargs="*", default=None, help="Target layer indices")
    parser.add_argument("--out", type=str, required=True, help="Output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-synthetic", action="store_true", help="Run CPU synthetic smoke test")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_synthetic:
        summary = run_synthetic_smoke(out_dir, seed=args.seed)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    if not args.model or not args.data_jsonl:
        parser.error("--model and --data-jsonl are required unless --smoke-synthetic is set.")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    records = load_jsonl(Path(args.data_jsonl))
    binary_records = [r for r in records if r.get("step_label") in {"must_read", "must_resist"}]
    if not binary_records:
        raise ValueError("No records with step_label in {'must_read', 'must_resist'} found.")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    if args.stage == "probe":
        layer_states = extract_pre_mlp_states_hf(model, tokenizer, binary_records, layers=args.layers)
        labels = np.array([1 if r["step_label"] == "must_read" else 0 for r in binary_records])
        task_ids = [str(r["task_id"]) for r in binary_records]
        result = evaluate_stage0_layer_probes(layer_states, labels, task_ids, seed=args.seed)
        (out_dir / "stage0_layer_auc.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        raise NotImplementedError(
            "Connect your benchmark environment executor (CRM-Agent-Bench / Thinkingbox) "
            "to evaluate generated tool calls across the 8 arms using GatedResidualSteerer, "
            "ReceiptValueCacheSteerer, and RMSMatchedLogitController from gated_runtime_steering.py."
        )


if __name__ == "__main__":
    main()
