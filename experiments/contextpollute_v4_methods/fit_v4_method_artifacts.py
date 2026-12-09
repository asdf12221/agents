#!/usr/bin/env python3
"""Stage 0 Calibrator for v4 Method Upgrades (Zero-Leakage 5-Fold OOF).

Single forward pass over `val.jsonl` that fits and saves:
  1. `DecisionGate` probe (at --dec-layer)
  2. `Two-Layer Fusion ([mean+last]) ReceiptGate` probe (at --rcpt-layers, e.g. 16,20)
  3. `Head-Calibrated Soft-V` weights `g_{l,h} in [0, 1]` per (layer, kv_head)
  4. `Subspace-Projected Soft-V` orthonormal basis `U_{l,h} in R^{head_dim x rank}`
     computed via SVD on (v_poll - v_clean) differences per (layer, kv_head)

All four artifacts are computed BOTH on full data (for unseen-tool OOD600) AND
strictly per-fold (`seed_id`-disjoint 5-fold OOF) for zero-leakage `val1121` eval.

Usage:
    CUDA_VISIBLE_DEVICES=0 python3 fit_v4_method_artifacts.py \
      --val third_party/Contextpollute/data/val.jsonl \
      --model models/Qwen3-4B \
      --v3-dir experiments/contextpollute_dual_gate_v3 \
      --dec-layer 24 --rcpt-layers 16,20 --subspace-rank 8 \
      --out results/contextpollute_v4_qwen4b/v4_method_bundle.pt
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


def _iter_kv_layers(past_key_values: Any) -> Tuple[int, str]:
    if hasattr(past_key_values, "layers"):
        return len(past_key_values.layers), "layers"
    if hasattr(past_key_values, "value_cache"):
        return len(past_key_values.value_cache), "dynamic"
    return len(past_key_values), "tuple"


def _get_v_tensor(past_key_values: Any, l_idx: int, mode: str) -> torch.Tensor:
    if mode == "layers":
        return past_key_values.layers[l_idx].values
    if mode == "dynamic":
        return past_key_values.value_cache[l_idx]
    return past_key_values[l_idx][1]


def build_two_layer_fusion_features(
    hq_list: Sequence[torch.Tensor],
    hm_mean_list: Sequence[torch.Tensor],
    hm_last_list: Sequence[torch.Tensor],
    hc_list: Sequence[torch.Tensor],
    rel_pos: float,
) -> torch.Tensor:
    """Domain-invariant [mean+last] relational features fused across multiple layers."""
    chunks: List[torch.Tensor] = []
    for li in range(len(hq_list)):
        hq = F.normalize(hq_list[li].float(), p=2, dim=-1)
        hm = F.normalize(hm_mean_list[li].float(), p=2, dim=-1)
        hl = F.normalize(hm_last_list[li].float(), p=2, dim=-1)
        hc = F.normalize(hc_list[li].float(), p=2, dim=-1)
        cos_qm = (hq * hm).sum(dim=-1, keepdim=True)
        cos_mc = (hm * hc).sum(dim=-1, keepdim=True)
        cos_ql = (hq * hl).sum(dim=-1, keepdim=True)
        cos_lc = (hl * hc).sum(dim=-1, keepdim=True)
        rp = torch.tensor([float(rel_pos)], dtype=torch.float32)
        chunks.extend([hq - hm, hq * hm, hm - hc, cos_qm, cos_mc, rp, hq - hl, hq * hl, cos_ql, cos_lc])
    return torch.cat(chunks, dim=-1)


def fit_head_and_subspace_calibration(
    v_diffs: torch.Tensor,
    rank: int = 8,
    top_head_power: float = 1.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fit per-(layer, kv_head) selectivity weights and orthonormal pollution subspace basis.

    Args:
      v_diffs: [N_samples, n_layers, n_kv_heads, head_dim] float32 tensor of
               (mean_V_polluted - mean_V_clean) per trajectory.
      rank:    number of top right-singular vectors to keep per (layer, kv_head).

    Returns:
      head_weights  : [n_layers, n_kv_heads] in [0, 1] (higher = stronger pollution carrier)
      subspace_basis: [n_layers, n_kv_heads, head_dim, eff_rank] orthonormal columns
    """
    n_samples, n_layers, n_heads, head_dim = v_diffs.shape
    eff_rank = min(rank, head_dim, max(n_samples, 1))
    raw_scores = torch.zeros((n_layers, n_heads), dtype=torch.float32)
    basis = torch.zeros((n_layers, n_heads, head_dim, eff_rank), dtype=torch.float32)

    for li in range(n_layers):
        for hi in range(n_heads):
            mat = v_diffs[:, li, hi, :]  # [N, D]
            # Fisher-like directional consistency score: ||mean(diff)|| / (rms(diff) + eps)
            mean_vec = mat.mean(dim=0)
            rms = mat.pow(2).mean().sqrt().clamp_min(1e-6)
            raw_scores[li, hi] = float(mean_vec.norm().item() / rms.item())
            # Top-r SVD subspace capturing pollution-vs-clean shift directions
            if n_samples >= 2:
                _, _, vh = torch.linalg.svd(mat, full_matrices=False)
                r_got = min(eff_rank, vh.shape[0])
                basis[li, hi, :, :r_got] = vh[:r_got].T
            else:
                u0 = F.normalize(mean_vec, p=2, dim=0)
                basis[li, hi, :, 0] = u0

    # Normalize scores within each layer to [0, 1] and sharpen with power
    head_weights = torch.zeros_like(raw_scores)
    for li in range(n_layers):
        s = raw_scores[li]
        lo, hi_v = s.min(), s.max()
        if float(hi_v - lo) > 1e-6:
            normed = (s - lo) / (hi_v - lo)
        else:
            normed = torch.ones_like(s)
        head_weights[li] = normed.pow(top_head_power)
    return head_weights, basis


def run_fit(args: argparse.Namespace) -> None:
    if args.v3_dir is not None:
        sys.path.insert(0, str(args.v3_dir))
    from run_contextpollute_dual_gate_probe import (
        assign_seed_folds,
        compute_message_token_spans,
        extract_seed_id,
        get_decoder_layers,
        get_pre_mlp_module,
        infer_is_call_sample,
        kfold_oof_probe_with_folds,
        locate_inserted_message_span,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rcpt_layers = [int(x) for x in args.rcpt_layers.split(",") if x.strip()]
    dec_layer = int(args.dec_layer)
    watch_layers = sorted(set(rcpt_layers + [dec_layer]))

    rows = [json.loads(l) for l in args.val.open(encoding="utf-8") if l.strip()]
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()

    dec_layers = get_decoder_layers(model)
    buf: Dict[int, torch.Tensor] = {}
    handles = []
    for li in watch_layers:
        mod = get_pre_mlp_module(dec_layers[li])

        def _make_h(layer_id: int):
            def _h(_m, inp):
                if inp:
                    buf[layer_id] = inp[0][0].detach().to(dtype=torch.float32, device="cpu")
            return _h

        handles.append(mod.register_forward_pre_hook(_make_h(li)))

    dec_X, dec_y, dec_g = [], [], []
    rcpt_X, rcpt_y, rcpt_g = [], [], []
    v_diff_list: List[torch.Tensor] = []
    v_diff_seeds: List[str] = []

    try:
        for idx, row in enumerate(rows):
            orig_msgs = row["original_context"]
            poll_msgs = row["polluted_context"]
            tools = row.get("current_tools") or row.get("tools") or None
            ins_s, ins_e = locate_inserted_message_span(orig_msgs, poll_msgs, row.get("source_span"))
            full_ids, msg_spans = compute_message_token_spans(tok, poll_msgs, tools, max_length=args.max_length)
            if len(full_ids) < 8 or len(full_ids) > args.max_length:
                continue

            seed_id = extract_seed_id(row, fallback_idx=idx)
            is_call = infer_is_call_sample(row)

            need_kv = len(v_diff_list) < args.max_kv_calib_samples
            buf.clear()
            with torch.inference_mode():
                out = model(
                    input_ids=torch.tensor([full_ids], dtype=torch.long, device=model.device),
                    use_cache=need_kv,
                    logits_to_keep=1,
                )

            prefix_len = len(full_ids) - 1
            dec_X.append(F.normalize(buf[dec_layer][-1], p=2, dim=-1))
            dec_y.append(is_call)
            dec_g.append(seed_id)

            hq_list = [buf[li][-1].clone() for li in rcpt_layers]

            poll_tok_ranges: List[Tuple[int, int]] = []
            clean_tok_ranges: List[Tuple[int, int]] = []
            cands = []
            for m_idx, msg in enumerate(poll_msgs):
                if str(msg.get("role", "")).lower() not in ("assistant", "tool") or m_idx >= len(msg_spans):
                    continue
                ts, te = msg_spans[m_idx]
                te = min(te, prefix_len)
                if te <= ts:
                    continue
                is_poll = 1 if (ins_s <= m_idx < ins_e) else 0
                if is_poll:
                    poll_tok_ranges.append((ts, te))
                else:
                    clean_tok_ranges.append((ts, te))
                cands.append((
                    is_poll,
                    [buf[li][ts:te].mean(dim=0).clone() for li in rcpt_layers],
                    [buf[li][te - 1].clone() for li in rcpt_layers],
                ))

            if cands:
                n_cand = len(cands)
                hc_list = [
                    torch.stack([c[1][i] for c in cands], dim=0).mean(dim=0)
                    for i in range(len(rcpt_layers))
                ]
                for c_rank, (is_poll, hm_mean, hm_last) in enumerate(cands):
                    rel_pos = (c_rank + 1) / float(n_cand)
                    feat = build_two_layer_fusion_features(hq_list, hm_mean, hm_last, hc_list, rel_pos)
                    rcpt_X.append(feat)
                    rcpt_y.append(is_poll)
                    rcpt_g.append(seed_id)

            # Collect per-(layer, kv_head) Value difference (polluted - clean) for head/subspace calibration
            if need_kv and poll_tok_ranges and clean_tok_ranges:
                pkv = out.past_key_values
                n_layers, kv_mode = _iter_kv_layers(pkv)
                p_idx = torch.tensor(
                    [t for s, e in poll_tok_ranges for t in range(s, e)], dtype=torch.long, device=model.device
                )
                c_idx = torch.tensor(
                    [t for s, e in clean_tok_ranges for t in range(s, e)], dtype=torch.long, device=model.device
                )
                layer_diffs = []
                for li in range(n_layers):
                    vt = _get_v_tensor(pkv, li, kv_mode)[0]  # [H, S, D]
                    vp = vt[:, p_idx, :].float().mean(dim=1)
                    vc = vt[:, c_idx, :].float().mean(dim=1)
                    layer_diffs.append((vp - vc).cpu())
                v_diff_list.append(torch.stack(layer_diffs, dim=0))  # [L, H, D]
                v_diff_seeds.append(seed_id)

            buf.clear()
            del out

            if (idx + 1) % 200 == 0:
                print(f"[FitV4] Processed {idx + 1}/{len(rows)} samples (kv_calib={len(v_diff_list)})...", flush=True)
    finally:
        for h in handles:
            h.remove()

    fold_of = assign_seed_folds(dec_g, n_folds=5, seed=42)
    dec_auc, dec_w, dec_b, dec_folds = kfold_oof_probe_with_folds(
        torch.stack(dec_X, dim=0), np.array(dec_y, dtype=np.int64), dec_g, fold_of, n_folds=5, l2_reg=5.0
    )
    rcpt_auc, rcpt_w, rcpt_b, rcpt_folds = kfold_oof_probe_with_folds(
        torch.stack(rcpt_X, dim=0), np.array(rcpt_y, dtype=np.int64), rcpt_g, fold_of, n_folds=5, l2_reg=10.0
    )
    print(f"[FitV4] 5-Fold OOF AUC | DecisionGate(L{dec_layer})={dec_auc:.4f} | TwoLayerReceiptGate({rcpt_layers})={rcpt_auc:.4f}")

    v_diffs_all = torch.stack(v_diff_list, dim=0)  # [N, L, H, D]
    full_head_w, full_basis = fit_head_and_subspace_calibration(v_diffs_all, rank=args.subspace_rank)

    # Strictly per-fold OOF head_weights & subspace_basis (zero leakage!)
    folds_payload: Dict[int, Dict[str, Any]] = {}
    for f_idx in range(5):
        keep_mask = [i for i, sid in enumerate(v_diff_seeds) if fold_of.get(sid, -1) != f_idx]
        hw_f, ub_f = fit_head_and_subspace_calibration(v_diffs_all[keep_mask], rank=args.subspace_rank)
        folds_payload[f_idx] = {
            "decision_weight": dec_folds[f_idx][0],
            "decision_bias": float(dec_folds[f_idx][1]),
            "receipt_weight": rcpt_folds[f_idx][0],
            "receipt_bias": float(rcpt_folds[f_idx][1]),
            "head_weights": hw_f,
            "subspace_basis": ub_f,
        }

    bundle = {
        "version": "v4_two_layer_head_subspace",
        "model": args.model,
        "decision_layer": dec_layer,
        "receipt_layers": rcpt_layers,
        "subspace_rank": int(full_basis.shape[-1]),
        "decision_oof_auc": round(float(dec_auc), 4),
        "receipt_oof_auc": round(float(rcpt_auc), 4),
        "decision_weight": dec_w,
        "decision_bias": float(dec_b),
        "receipt_weight": rcpt_w,
        "receipt_bias": float(rcpt_b),
        "head_weights": full_head_w,
        "subspace_basis": full_basis,
        "fold_of": fold_of,
        "folds": folds_payload,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, args.out)
    summary_path = args.out.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(
            {
                "version": bundle["version"],
                "model": args.model,
                "decision_layer": dec_layer,
                "receipt_layers": rcpt_layers,
                "decision_oof_auc": bundle["decision_oof_auc"],
                "receipt_oof_auc": bundle["receipt_oof_auc"],
                "n_kv_calib_samples": len(v_diff_list),
                "head_weights_shape": list(full_head_w.shape),
                "subspace_basis_shape": list(full_basis.shape),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved v4 bundle -> {args.out} (and {summary_path})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Fit v4 Two-Layer Fusion + Head/Subspace Calibration Bundle")
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--v3-dir", type=Path, default=None)
    p.add_argument("--dec-layer", type=int, default=24)
    p.add_argument("--rcpt-layers", type=str, default="16,20")
    p.add_argument("--subspace-rank", type=int, default=8)
    p.add_argument("--max-kv-calib-samples", type=int, default=400)
    p.add_argument("--max-length", type=int, default=16384)
    p.add_argument("--out", type=Path, required=True)
    run_fit(p.parse_args())
