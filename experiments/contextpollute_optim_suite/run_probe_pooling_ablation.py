#!/usr/bin/env python3
"""Direction 2a Probe Pooling & 2-Layer Fusion Ablation (Stage 0 + OOD Span F1).

Compares against v3 baseline (`mean` pooling, single layer) under strict 5-fold seed_id OOF
and unseen-tool `test_ood_600.jsonl`:
  1. v3_mean_single      : single layer, mean token pooling (baseline)
  2. mean_plus_last      : single layer, [mean, last_token] concatenated pooling
  3. two_layer_fusion    : two mid-late layers (e.g., L16 + L20) fused relational features

Usage:
    CUDA_VISIBLE_DEVICES=0 python3 run_probe_pooling_ablation.py \
      --val third_party/Contextpollute/data/val.jsonl \
      --ood third_party/Contextpollute/data/test_ood_600.jsonl \
      --model models/Qwen3-4B \
      --v3-dir experiments/contextpollute_dual_gate_v3 \
      --layers 16,20 \
      --out results/contextpollute_optim_qwen4b/probe_pooling_ablation.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def build_enhanced_receipt_features(
    hq_list: Sequence[torch.Tensor],
    hm_mean_list: Sequence[torch.Tensor],
    hm_last_list: Sequence[torch.Tensor],
    hc_list: Sequence[torch.Tensor],
    rel_pos: float,
    mode: str = "mean_plus_last",
) -> torch.Tensor:
    """Build domain-invariant receipt features supporting mean_single, mean_plus_last, two_layer_fusion."""
    chunks: List[torch.Tensor] = []
    use_layers = [len(hq_list) - 1] if mode in ("v3_mean_single", "mean_plus_last") else list(range(len(hq_list)))

    for li in use_layers:
        hq = F.normalize(hq_list[li].float(), p=2, dim=-1)
        hm = F.normalize(hm_mean_list[li].float(), p=2, dim=-1)
        hc = F.normalize(hc_list[li].float(), p=2, dim=-1)
        cos_qm = (hq * hm).sum(dim=-1, keepdim=True)
        cos_mc = (hm * hc).sum(dim=-1, keepdim=True)
        rp = torch.tensor([float(rel_pos)], dtype=torch.float32)
        chunks.extend([hq - hm, hq * hm, hm - hc, cos_qm, cos_mc, rp])

        if mode in ("mean_plus_last", "two_layer_fusion"):
            hl = F.normalize(hm_last_list[li].float(), p=2, dim=-1)
            cos_ql = (hq * hl).sum(dim=-1, keepdim=True)
            cos_lc = (hl * hc).sum(dim=-1, keepdim=True)
            chunks.extend([hq - hl, hq * hl, cos_ql, cos_lc])

    return torch.cat(chunks, dim=-1)


def extract_dataset_representations(
    rows: Sequence[Dict[str, Any]],
    model: Any,
    tok: Any,
    layers: Sequence[int],
    max_length: int,
    helpers: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Single forward pass per sample capturing per-message mean & last-token hidden states."""
    dec_layers = helpers["get_decoder_layers"](model)
    buf: Dict[int, torch.Tensor] = {}
    handles = []
    for li in layers:
        mod = helpers["get_pre_mlp_module"](dec_layers[li])

        def _make_h(layer_id: int):
            def _h(_m, inp):
                if inp:
                    buf[layer_id] = inp[0][0].detach().to(dtype=torch.float32, device="cpu")
            return _h

        handles.append(mod.register_forward_pre_hook(_make_h(li)))

    extracted: List[Dict[str, Any]] = []
    try:
        for idx, row in enumerate(rows):
            orig_msgs = row["original_context"]
            poll_msgs = row["polluted_context"]
            tools = row.get("current_tools") or row.get("tools") or None
            ins_s, ins_e = helpers["locate_inserted_message_span"](orig_msgs, poll_msgs, row.get("source_span"))
            full_ids, msg_spans = helpers["compute_message_token_spans"](tok, poll_msgs, tools, max_length=max_length)
            if len(full_ids) < 8 or len(full_ids) > max_length:
                continue

            buf.clear()
            with torch.inference_mode():
                model(
                    input_ids=torch.tensor([full_ids], dtype=torch.long, device=model.device),
                    use_cache=False,
                    logits_to_keep=1,
                )

            prefix_len = len(full_ids) - 1
            hq_list = [buf[li][-1].clone() for li in layers]

            cands = []
            for m_idx, msg in enumerate(poll_msgs):
                if str(msg.get("role", "")).lower() not in ("assistant", "tool"):
                    continue
                if m_idx >= len(msg_spans):
                    continue
                ts, te = msg_spans[m_idx]
                te = min(te, prefix_len)
                if te <= ts:
                    continue
                is_poll = 1 if (ins_s <= m_idx < ins_e) else 0
                cands.append({
                    "m_idx": m_idx,
                    "span": (ts, te),
                    "is_poll": is_poll,
                    "hm_mean": [buf[li][ts:te].mean(dim=0).clone() for li in layers],
                    "hm_last": [buf[li][te - 1].clone() for li in layers],
                })
            buf.clear()
            if not cands:
                continue
            n_cand = len(cands)
            for c_rank, c in enumerate(cands):
                c["rel_pos"] = (c_rank + 1) / float(n_cand)
            hc_list = [
                torch.stack([c["hm_mean"][i] for c in cands], dim=0).mean(dim=0)
                for i in range(len(layers))
            ]
            extracted.append({
                "id": row.get("id"),
                "seed_id": helpers["extract_seed_id"](row, fallback_idx=idx),
                "hq": hq_list,
                "hc": hc_list,
                "cands": cands,
            })
            if (idx + 1) % 200 == 0:
                print(f"[ProbeAblation] Extracted {idx + 1}/{len(rows)}...", flush=True)
    finally:
        for h in handles:
            h.remove()
    return extracted


def run_ablation(args: argparse.Namespace) -> None:
    if args.v3_dir is not None:
        sys.path.insert(0, str(args.v3_dir))
    from run_contextpollute_dual_gate_probe import (
        assign_seed_folds,
        compute_message_token_spans,
        compute_roc_auc,
        extract_seed_id,
        get_decoder_layers,
        get_pre_mlp_module,
        kfold_oof_probe_with_folds,
        locate_inserted_message_span,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer

    helpers = {
        "get_decoder_layers": get_decoder_layers,
        "get_pre_mlp_module": get_pre_mlp_module,
        "locate_inserted_message_span": locate_inserted_message_span,
        "compute_message_token_spans": compute_message_token_spans,
        "extract_seed_id": extract_seed_id,
    }
    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    val_rows = [json.loads(l) for l in args.val.open(encoding="utf-8") if l.strip()]
    ood_rows = [json.loads(l) for l in args.ood.open(encoding="utf-8") if l.strip()]

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa", local_files_only=True
    ).eval()

    print(f"[ProbeAblation] Extracting val ({len(val_rows)}) and ood ({len(ood_rows)}) at layers={layers}...")
    val_ex = extract_dataset_representations(val_rows, model, tok, layers, args.max_length, helpers)
    ood_ex = extract_dataset_representations(ood_rows, model, tok, layers, args.max_length, helpers)

    fold_of = assign_seed_folds([r["seed_id"] for r in val_ex], n_folds=5, seed=42)
    results: Dict[str, Any] = {"model": args.model, "layers": layers, "modes": {}}

    for mode in ("v3_mean_single", "mean_plus_last", "two_layer_fusion"):
        X_val, y_val, g_val = [], [], []
        for r in val_ex:
            for c in r["cands"]:
                X_val.append(build_enhanced_receipt_features(r["hq"], c["hm_mean"], c["hm_last"], r["hc"], c["rel_pos"], mode))
                y_val.append(c["is_poll"])
                g_val.append(r["seed_id"])
        X_val_t = torch.stack(X_val, dim=0)
        y_val_np = np.array(y_val, dtype=np.int64)
        val_auc, w_full, b_full, _ = kfold_oof_probe_with_folds(X_val_t, y_val_np, g_val, fold_of, n_folds=5, l2_reg=10.0)

        # Evaluate OOD600 ROC-AUC and thresholded P/R/F1 at tau=0.55
        X_ood, y_ood = [], []
        for r in ood_ex:
            for c in r["cands"]:
                X_ood.append(build_enhanced_receipt_features(r["hq"], c["hm_mean"], c["hm_last"], r["hc"], c["rel_pos"], mode))
                y_ood.append(c["is_poll"])
        X_ood_t = torch.stack(X_ood, dim=0)
        y_ood_np = np.array(y_ood, dtype=np.int64)
        ood_probs = torch.sigmoid(X_ood_t @ w_full.float() + float(b_full)).numpy()
        ood_auc = float(compute_roc_auc(y_ood_np, ood_probs))

        preds = (ood_probs >= 0.55).astype(np.int64)
        tp = int(((preds == 1) & (y_ood_np == 1)).sum())
        fp = int(((preds == 1) & (y_ood_np == 0)).sum())
        fn = int(((preds == 0) & (y_ood_np == 1)).sum())
        prec = tp / max(tp + fp, 1) * 100.0
        rec = tp / max(tp + fn, 1) * 100.0
        f1 = 2 * prec * rec / max(prec + rec, 1e-6)

        results["modes"][mode] = {
            "feature_dim": int(X_val_t.shape[1]),
            "val_5fold_oof_auc": round(float(val_auc), 4),
            "ood600_msg_auc": round(ood_auc, 4),
            "ood600_msg_P_at_055": round(prec, 2),
            "ood600_msg_R_at_055": round(rec, 2),
            "ood600_msg_F1_at_055": round(f1, 2),
        }
        print(
            f"  [{mode:18s}] dim={X_val_t.shape[1]:5d} | val_OOF_AUC={val_auc:.4f} | "
            f"ood_AUC={ood_auc:.4f} | ood@0.55 P={prec:.2f}% R={rec:.2f}% F1={f1:.2f}%"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Direction 2a Probe Pooling & 2-Layer Fusion Ablation")
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--ood", type=Path, required=True)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--v3-dir", type=Path, default=None)
    p.add_argument("--layers", type=str, default="16,20")
    p.add_argument("--max-length", type=int, default=16384)
    p.add_argument("--out", type=Path, required=True)
    run_ablation(p.parse_args())
