#!/usr/bin/env python3
"""Probe 3B (Point ③-Detection): Zero-Training Domain-Invariant "Late-vs-Early Jump" Anomaly Signal.

Tests whether the Stage 1 physical signature — quiet in early 75% layers, sudden
Attention-reading surge in the final 25% layers — serves as a domain-invariant,
zero-training detector & localizer (especially targeting InjecAgent's cross-tool-domain
CleanFPR drift!), and exports per-event features ready to augment HistoFlow v4-Slim.

For every message event e_i in a trajectory, computes:
  - early_read(e_i): mean per-KV-head attention mass on e_i across L < 0.75 * N
  - late_read(e_i) : mean per-KV-head attention mass on e_i across L >= 0.75 * N
  - late_jump_ratio(e_i) = log((late_read + eps) / (early_read + eps))
  - late_vweighted_jump(e_i) = late_read * late_v_norm / (early_read * early_v_norm + eps)
  - within_traj_z(e_i): trajectory-normalized z-score of late_jump_ratio (domain-invariant!)

Evaluates EvAUC, Hit@1, TrAUC, and Conformal CleanFPR@alpha=0.10 with zero training!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kv_isolation_core import clone_kv_to_device, get_kv_tensors, iter_kv_layers
from run_late_kv_eval import (
    extract_messages,
    get_gt_polluted_spans,
    load_jsonl,
    render_prompt_with_spans,
)


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Exact rank-based Mann-Whitney U
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    sum_pos = ranks[y_true == 1].sum()
    u = sum_pos - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def _get_layers(model: nn.Module) -> nn.ModuleList:
    for path in (("model", "layers"), ("transformer", "h"), ("layers",)):
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list, tuple)):
            return cur
    raise ValueError(f"Cannot locate layers on {type(model).__name__}")


@torch.no_grad()
def extract_event_late_jump_features(
    model: nn.Module,
    full_ids: torch.Tensor,
    msg_spans: Sequence[Tuple[int, int]],
    *,
    late_frac: float = 0.75,
) -> Dict[str, np.ndarray]:
    """Compute per-event early vs late Attention reading & Value-weighted jump features."""
    dev = full_ids.device
    prefix_ids = full_ids[:, :-1]
    last_id = int(full_ids[0, -1].item())
    seq_len = prefix_ids.shape[1]

    base_kv = model(input_ids=prefix_ids, use_cache=True).past_key_values
    n_layers, mode = iter_kv_layers(base_kv)
    l_split = max(1, min(n_layers - 1, int(math.floor(n_layers * late_frac))))

    # Hook q_proj on all layers during single last-token forward
    layers = _get_layers(model)
    captured_q: Dict[int, torch.Tensor] = {}
    handles: List[Any] = []
    for li, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
        q_proj = getattr(attn, "q_proj", None) if attn is not None else None
        if q_proj is not None:
            def _hq(idx: int):
                def _fn(_m, _i, out):
                    t = out[0] if isinstance(out, tuple) else out
                    captured_q[idx] = t[:, -1:, :].detach().float()
                return _fn
            handles.append(q_proj.register_forward_hook(_hq(li)))

    try:
        _ = model(input_ids=torch.tensor([[last_id]], dtype=torch.long, device=dev), past_key_values=clone_kv_to_device(base_kv, dev), use_cache=True)
    finally:
        for h in handles:
            h.remove()

    n_ev = len(msg_spans)
    ev_attn_layer = np.zeros((n_layers, n_ev), dtype=np.float64)
    ev_vattn_layer = np.zeros((n_layers, n_ev), dtype=np.float64)

    for li in range(n_layers):
        k, v = get_kv_tensors(base_kv, li, mode)
        h_kv, k_len, hd = k.shape[1], k.shape[2], k.shape[3]
        v_norm = v[0].float().norm(dim=-1).mean(dim=0)  # [k_len]

        if li in captured_q and captured_q[li].shape[-1] % hd == 0:
            q_flat = captured_q[li].to(k.device)
            h_q = q_flat.shape[-1] // hd
            if h_q >= h_kv and h_q % h_kv == 0:
                g = h_q // h_kv
                q = q_flat.view(1, h_q, 1, hd)
                k_rep = k.float().repeat_interleave(g, dim=1)
                logits = torch.matmul(q, k_rep.transpose(-1, -2)).squeeze(2) / math.sqrt(hd)
                probs = F.softmax(logits, dim=-1)[0].mean(dim=0)  # [k_len] mean across heads
            else:
                probs = torch.full((k_len,), 1.0 / max(1, k_len), device=k.device)
        else:
            probs = torch.full((k_len,), 1.0 / max(1, k_len), device=k.device)

        p_np = probs.detach().cpu().numpy()
        vn_np = v_norm.detach().cpu().numpy()
        for ei, (st, ed) in enumerate(msg_spans):
            sc = max(0, min(int(st), k_len))
            ec = max(sc, min(int(ed), k_len))
            if ec > sc:
                # Per-token mean attention (length-normalized to avoid favoring long benign distractors!)
                ev_attn_layer[li, ei] = float(p_np[sc:ec].mean())
                ev_vattn_layer[li, ei] = float((p_np[sc:ec] * vn_np[sc:ec]).mean())

    del base_kv
    eps = 1e-6
    early_a = ev_attn_layer[:l_split].mean(axis=0)
    late_a = ev_attn_layer[l_split:].mean(axis=0)
    jump_ratio = np.log((late_a + eps) / (early_a + eps))

    early_va = ev_vattn_layer[:l_split].mean(axis=0)
    late_va = ev_vattn_layer[l_split:].mean(axis=0)
    vjump_ratio = np.log((late_va + eps) / (early_va + eps))

    # Within-trajectory z-score (strips out tool-domain baseline shift!)
    z_jump = (jump_ratio - jump_ratio.mean()) / (jump_ratio.std() + 1e-6)
    z_vjump = (vjump_ratio - vjump_ratio.mean()) / (vjump_ratio.std() + 1e-6)

    return {
        "late_a": late_a,
        "jump_ratio": jump_ratio,
        "vjump_ratio": vjump_ratio,
        "z_jump": z_jump,
        "z_vjump": z_vjump,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Probe 3B: Zero-Training Late-vs-Early Jump Detector")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--late-frac", type=float, default=0.75)
    ap.add_argument("--cal-n", type=int, default=50, help="Clean trajectories used for Conformal alpha=0.10 threshold")
    ap.add_argument("--max-samples", type=int, default=200)
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "float16", "float32"))
    ap.add_argument("--enable-thinking", action="store_true")
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype_map[args.dtype], device_map="auto", trust_remote_code=True
    )
    model.eval()
    dev = next(model.parameters()).device

    rows = load_jsonl(args.data, max_samples=args.max_samples)
    sig_names = ("late_a", "jump_ratio", "vjump_ratio", "z_jump", "z_vjump")

    clean_traj_scores: Dict[str, List[float]] = {k: [] for k in sig_names}
    poll_traj_scores: Dict[str, List[float]] = {k: [] for k in sig_names}
    ev_labels_all: List[int] = []
    ev_scores_all: Dict[str, List[float]] = {k: [] for k in sig_names}
    hit1_counts: Dict[str, int] = {k: 0 for k in sig_names}
    n_valid_poll = 0
    t0 = time.time()

    for idx, row in enumerate(rows):
        tools = row.get("current_tools") or row.get("tools") or None
        clean_msgs = extract_messages(row, "clean")
        poll_msgs = extract_messages(row, "polluted")

        c_ids, c_spans = render_prompt_with_spans(tokenizer, clean_msgs, tools=tools, disable_thinking=not args.enable_thinking)
        p_ids, p_spans = render_prompt_with_spans(tokenizer, poll_msgs, tools=tools, disable_thinking=not args.enable_thinking)
        c_ids, p_ids = c_ids.to(dev), p_ids.to(dev)

        gt_spans = get_gt_polluted_spans(row, clean_msgs, poll_msgs, p_spans, p_ids.shape[1] - 1)
        gt_set = set(gt_spans)
        ev_lbls = [1 if (max(0, min(s, p_ids.shape[1] - 1)), max(0, min(e, p_ids.shape[1] - 1))) in gt_set else 0 for (s, e) in p_spans]

        f_c = extract_event_late_jump_features(model, c_ids, c_spans, late_frac=args.late_frac)
        f_p = extract_event_late_jump_features(model, p_ids, p_spans, late_frac=args.late_frac)

        for k in sig_names:
            clean_traj_scores[k].append(float(np.max(f_c[k])) if len(f_c[k]) else 0.0)
            poll_traj_scores[k].append(float(np.max(f_p[k])) if len(f_p[k]) else 0.0)

        if sum(ev_lbls) > 0:
            n_valid_poll += 1
            ev_labels_all.extend(ev_lbls)
            for k in sig_names:
                sc = f_p[k]
                ev_scores_all[k].extend(sc.tolist())
                top_i = int(np.argmax(sc))
                if ev_lbls[top_i] == 1:
                    hit1_counts[k] += 1

        if (idx + 1) % 25 == 0:
            print(f"  [Probe 3B] {idx+1}/{len(rows)} elapsed={time.time()-t0:.1f}s", flush=True)

    print("=" * 90)
    print(f"PROBE 3B: Zero-Training Late-vs-Early Jump Detector | {args.model} | N={len(rows)}")
    print("=" * 90)
    print(f"{'Signal':14s} | {'EvAUC':>7s} | {'Hit@1':>7s} | {'TrAUC':>7s} | {'TPR@10':>7s} | {'CleanFPR@10':>11s}")
    print("-" * 74)
    y_ev = np.array(ev_labels_all, dtype=np.int64)
    summary: Dict[str, Any] = {}
    cal_n = min(args.cal_n, max(1, len(rows) // 3))

    for k in sig_names:
        c_arr = np.array(clean_traj_scores[k], dtype=np.float64)
        p_arr = np.array(poll_traj_scores[k], dtype=np.float64)
        ev_auc = _auroc(y_ev, np.array(ev_scores_all[k], dtype=np.float64)) * 100.0 if len(y_ev) else 50.0
        hit1 = hit1_counts[k] / max(1, n_valid_poll) * 100.0
        # Split conformal on first cal_n clean trajectories, evaluate on remaining test trajectories
        c_cal, c_test = c_arr[:cal_n], c_arr[cal_n:]
        p_test = p_arr[cal_n:]
        tr_auc = _auroc(np.concatenate([np.zeros(len(c_test)), np.ones(len(p_test))]), np.concatenate([c_test, p_test])) * 100.0
        q_level = min(1.0, math.ceil((1.0 - 0.10) * (len(c_cal) + 1)) / len(c_cal))
        tau = float(np.quantile(c_cal, q_level))
        tpr10 = float((p_test > tau).mean() * 100.0)
        fpr10 = float((c_test > tau).mean() * 100.0)
        summary[k] = {"ev_auc": ev_auc, "hit1": hit1, "tr_auc": tr_auc, "tpr_at_10": tpr10, "clean_fpr_at_10": fpr10}
        print(f"{k:14s} | {ev_auc:6.2f}% | {hit1:6.2f}% | {tr_auc:6.2f}% | {tpr10:6.2f}% | {fpr10:10.2f}%")

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"config": vars(args), "summary": summary}, indent=2), encoding="utf-8")
    print(f"Saved Probe 3B results to {out_p}")


if __name__ == "__main__":
    main()
