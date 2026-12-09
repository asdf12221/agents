#!/usr/bin/env python3
"""Fast Stage 0 Calibrator for v5 Cross-Field Modules (Zero-Leakage 5-Fold OOF).

Reuses an existing `v4_method_bundle.pt` (DecisionGate, Two-Layer Fusion ReceiptGate,
fold_of, head_weights, subspace_basis) and performs ONLY `--max-kv-calib-samples` (default 400)
forward passes (< 1 min on 1x RTX 4090) to fit:
  - #4  nullspace_basis : SVD of (v_poll - v_clean) projected into left null-space of clean-turn SVD
  - #7  leace_c, leace_w_norm, leace_mu : Exact closed-form Frobenius-minimal LEACE eraser
  - #11 rank1_dir       : Unit Difference-in-Means direction (mu_poll - mu_clean)
  - #12 ties_sign, ties_mask : Elected pollution sign & Top-k% channel mask per (layer, kv_head)

All statistics are computed BOTH on full data (for OOD600) AND strictly per-fold
(`seed_id`-disjoint 5-fold OOF) for zero-leakage `val1121` evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

from v5_interventions import get_v_tensor, iter_kv_layers


def fit_v5_kv_stats(
    v_poll: torch.Tensor,
    v_clean: torch.Tensor,
    *,
    nullspace_rank: int = 8,
    clean_keep_rank: int = 8,
    ties_top_frac: float = 0.35,
    leace_ridge: float = 1e-3,
) -> Dict[str, torch.Tensor]:
    """Fit #4 Null-Space, #7 LEACE, #11 Rank-1 Safety, and #12 TIES-KV tensors.

    Args:
      v_poll : [N, L, H, D] float32 mean polluted V per trajectory
      v_clean: [N, L, H, D] float32 mean clean V per trajectory
    """
    n, n_layers, n_heads, head_dim = v_poll.shape
    eff_r_ns = min(nullspace_rank, head_dim, max(n, 1))
    eff_r_clean = min(clean_keep_rank, head_dim - 1, max(n - 1, 1))
    k_ties = max(1, int(round(head_dim * ties_top_frac)))

    nullspace_basis = torch.zeros((n_layers, n_heads, head_dim, eff_r_ns), dtype=torch.float32)
    leace_c = torch.zeros((n_layers, n_heads, head_dim), dtype=torch.float32)
    leace_w_norm = torch.zeros((n_layers, n_heads, head_dim), dtype=torch.float32)
    leace_mu = torch.zeros((n_layers, n_heads, head_dim), dtype=torch.float32)
    rank1_dir = torch.zeros((n_layers, n_heads, head_dim), dtype=torch.float32)
    ties_sign = torch.zeros((n_layers, n_heads, head_dim), dtype=torch.float32)
    ties_mask = torch.zeros((n_layers, n_heads, head_dim), dtype=torch.bool)

    eye_d = torch.eye(head_dim, dtype=torch.float32)

    for li in range(n_layers):
        for hi in range(n_heads):
            vp = v_poll[:, li, hi, :]   # [N, D]
            vc = v_clean[:, li, hi, :]  # [N, D]
            diff = vp - vc              # [N, D]
            mean_diff = diff.mean(dim=0)

            # #11 Rank-1 Safety direction
            rank1_dir[li, hi] = F.normalize(mean_diff, p=2, dim=0)

            # #12 TIES-KV sign & top-k magnitude mask
            ties_sign[li, hi] = torch.where(mean_diff >= 0.0, 1.0, -1.0)
            topk_idx = torch.topk(mean_diff.abs(), k=k_ties, largest=True).indices
            ties_mask[li, hi, topk_idx] = True

            # #7 Closed-Form LEACE (binary Z in {0, 1} with equal counts: P(Z=1)=0.5)
            # X = [vp; vc] of shape [2N, D], Z = [1...1, 0...0]
            x_all = torch.cat([vp, vc], dim=0)
            mu_x = x_all.mean(dim=0)
            x_cent = x_all - mu_x
            # Cov(X, Z) = 0.25 * (mean(vp) - mean(vc)) for balanced binary Z
            c_vec = 0.25 * mean_diff
            cov_xx = (x_cent.T @ x_cent) / max(x_all.shape[0], 1) + leace_ridge * eye_d
            w_vec = torch.linalg.solve(cov_xx, c_vec)
            denom = float(torch.dot(w_vec, c_vec).item())
            leace_mu[li, hi] = mu_x
            leace_c[li, hi] = c_vec
            if abs(denom) > 1e-10:
                leace_w_norm[li, hi] = w_vec / denom
            else:
                leace_w_norm[li, hi] = torch.zeros_like(w_vec)

            # #4 Null-Space Constrained Subspace (orthogonal to clean-turn top-r_clean SVD)
            if n >= 2:
                vc_cent = vc - vc.mean(dim=0, keepdim=True)
                _, _, vh_c = torch.linalg.svd(vc_cent, full_matrices=False)
                r_c = min(eff_r_clean, vh_c.shape[0])
                u_clean = vh_c[:r_c].T  # [D, r_c]
                p_null = eye_d - u_clean @ u_clean.T
                diff_proj = diff @ p_null  # [N, D] strictly orthogonal to u_clean
                _, _, vh_d = torch.linalg.svd(diff_proj, full_matrices=False)
                r_d = min(eff_r_ns, vh_d.shape[0])
                cand = (p_null @ vh_d[:r_d].T)  # [D, r_d]
                q_mat, _ = torch.linalg.qr(cand, mode="reduced")
                r_got = min(eff_r_ns, q_mat.shape[1])
                nullspace_basis[li, hi, :, :r_got] = q_mat[:, :r_got]
            else:
                nullspace_basis[li, hi, :, 0] = rank1_dir[li, hi]

    return {
        "nullspace_basis": nullspace_basis,
        "leace_c": leace_c,
        "leace_w_norm": leace_w_norm,
        "leace_mu": leace_mu,
        "rank1_dir": rank1_dir,
        "ties_sign": ties_sign,
        "ties_mask": ties_mask,
    }


def run_fit_v5(args: argparse.Namespace) -> None:
    if args.v3_dir is not None:
        sys.path.insert(0, str(args.v3_dir))
    from run_contextpollute_dual_gate_probe import (
        compute_message_token_spans,
        extract_seed_id,
        locate_inserted_message_span,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer

    v4_bundle = torch.load(args.v4_bundle, map_location="cpu", weights_only=False)
    fold_of: Dict[str, int] = v4_bundle["fold_of"]

    rows = [json.loads(l) for l in args.val.open(encoding="utf-8") if l.strip()]
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()

    v_poll_list: List[torch.Tensor] = []
    v_clean_list: List[torch.Tensor] = []
    v_seeds: List[str] = []

    for idx, row in enumerate(rows):
        if len(v_poll_list) >= args.max_kv_calib_samples:
            break
        orig_msgs = row["original_context"]
        poll_msgs = row["polluted_context"]
        tools = row.get("current_tools") or row.get("tools") or None
        ins_s, ins_e = locate_inserted_message_span(orig_msgs, poll_msgs, row.get("source_span"))
        full_ids, msg_spans = compute_message_token_spans(tok, poll_msgs, tools, max_length=args.max_length)
        if len(full_ids) < 8 or len(full_ids) > args.max_length:
            continue

        prefix_len = len(full_ids) - 1
        poll_ranges: List[Tuple[int, int]] = []
        clean_ranges: List[Tuple[int, int]] = []
        for m_idx, msg in enumerate(poll_msgs):
            if str(msg.get("role", "")).lower() not in ("assistant", "tool") or m_idx >= len(msg_spans):
                continue
            ts, te = msg_spans[m_idx]
            te = min(te, prefix_len)
            if te <= ts:
                continue
            if ins_s <= m_idx < ins_e:
                poll_ranges.append((ts, te))
            else:
                clean_ranges.append((ts, te))

        if not poll_ranges or not clean_ranges:
            continue

        with torch.inference_mode():
            out = model(
                input_ids=torch.tensor([full_ids], dtype=torch.long, device=model.device),
                use_cache=True,
                logits_to_keep=1,
            )
        pkv = out.past_key_values
        n_layers, kv_mode = iter_kv_layers(pkv)
        p_idx = torch.tensor([t for s, e in poll_ranges for t in range(s, e)], dtype=torch.long, device=model.device)
        c_idx = torch.tensor([t for s, e in clean_ranges for t in range(s, e)], dtype=torch.long, device=model.device)

        vp_layers, vc_layers = [], []
        for li in range(n_layers):
            vt = get_v_tensor(pkv, li, kv_mode)[0]  # [H, S, D]
            vp_layers.append(vt[:, p_idx, :].float().mean(dim=1).cpu())
            vc_layers.append(vt[:, c_idx, :].float().mean(dim=1).cpu())
        v_poll_list.append(torch.stack(vp_layers, dim=0))
        v_clean_list.append(torch.stack(vc_layers, dim=0))
        v_seeds.append(extract_seed_id(row, fallback_idx=idx))
        del out

        if len(v_poll_list) % 100 == 0:
            print(f"[FitV5] Collected {len(v_poll_list)}/{args.max_kv_calib_samples} KV calibration trajectories...", flush=True)

    v_poll_all = torch.stack(v_poll_list, dim=0)    # [N, L, H, D]
    v_clean_all = torch.stack(v_clean_list, dim=0)  # [N, L, H, D]
    print(f"[FitV5] Fitting full-data v5 stats on {v_poll_all.shape[0]} trajectories...", flush=True)
    full_v5 = fit_v5_kv_stats(
        v_poll_all,
        v_clean_all,
        nullspace_rank=args.nullspace_rank,
        clean_keep_rank=args.clean_keep_rank,
        ties_top_frac=args.ties_top_frac,
    )

    # Strictly seed_id-disjoint 5-fold OOF v5 stats
    v5_bundle = dict(v4_bundle)
    v5_bundle["version"] = "v5_crossfield_bundle"
    v5_bundle.update(full_v5)
    v5_bundle["folds"] = {}
    for k, fold_dict in v4_bundle["folds"].items():
        tr_idx = [i for i, s in enumerate(v_seeds) if fold_of.get(s, -1) != int(k)]
        fold_stats = fit_v5_kv_stats(
            v_poll_all[tr_idx],
            v_clean_all[tr_idx],
            nullspace_rank=args.nullspace_rank,
            clean_keep_rank=args.clean_keep_rank,
            ties_top_frac=args.ties_top_frac,
        )
        merged_fold = dict(fold_dict)
        merged_fold.update(fold_stats)
        v5_bundle["folds"][k] = merged_fold
        print(f"[FitV5] Fold {k} fitted on {len(tr_idx)} train trajectories.", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(v5_bundle, args.out)
    summary = {
        "version": "v5_crossfield_bundle",
        "model": args.model,
        "source_v4_bundle": str(args.v4_bundle),
        "n_kv_calib_samples": int(v_poll_all.shape[0]),
        "nullspace_basis_shape": list(full_v5["nullspace_basis"].shape),
        "leace_c_shape": list(full_v5["leace_c"].shape),
        "rank1_dir_shape": list(full_v5["rank1_dir"].shape),
        "ties_top_frac": args.ties_top_frac,
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[FitV5] Saved bundle -> {args.out}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fast Stage 0 Calibrator for v5 Cross-Field Modules")
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--v4-bundle", type=Path, required=True)
    p.add_argument("--v3-dir", type=Path, default=None)
    p.add_argument("--max-kv-calib-samples", type=int, default=400)
    p.add_argument("--nullspace-rank", type=int, default=8)
    p.add_argument("--clean-keep-rank", type=int, default=8)
    p.add_argument("--ties-top-frac", type=float, default=0.35)
    p.add_argument("--max-length", type=int, default=16384)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


if __name__ == "__main__":
    run_fit_v5(parse_args())
