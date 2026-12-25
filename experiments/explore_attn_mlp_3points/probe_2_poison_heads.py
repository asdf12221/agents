#!/usr/bin/env python3
"""Probe 2 (Point ②): Deep Poison-Reading KV-Head Anatomy + Strict Random-Head Control.

Investigates two core mechanistic questions in the final 25-30% layers:
  A. Structural Concentration & Consistency:
     - Are poison-reading attention weights concentrated in a small subset of KV heads (Gini / Top-25% mass share)?
     - Are the SAME KV heads consistently reading poison across samples (cross-sample rank consistency),
       or do they shift dynamically per sample?
  B. Strict Paired Causal Control:
     - Compares `top_k_poison_heads` vs `random_k_heads` (same layer, same head count!)
       vs `bottom_k_clean_heads` (anti-control) across head_frac in {0.15, 0.30, 0.50, 1.00}.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from kv_isolation_core import (
    clone_kv_to_device,
    get_kv_tensors,
    greedy_decode_from_kv,
    iter_kv_layers,
    score_poison_reading_kv_heads,
    set_v_tensor,
)
from run_late_kv_eval import (
    OfficialCompatEvaluator,
    extract_messages,
    get_gt_polluted_spans,
    load_jsonl,
    render_prompt_with_spans,
)


def _gini(x: np.ndarray) -> float:
    x = np.abs(np.asarray(x, dtype=np.float64)).ravel()
    if x.size == 0 or x.sum() <= 1e-12:
        return 0.0
    x = np.sort(x)
    n = x.size
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * x)) / (n * np.sum(x)) - (n + 1.0) / n)


def apply_custom_head_subset_inplace(
    kv: Any,
    spans: Sequence[tuple],
    head_scores: Dict[int, torch.Tensor],
    *,
    selection: str,  # "top" | "bottom" | "random"
    head_frac: float,
    seed: int = 42,
) -> None:
    """Zero V[:, h_sel, s:e, :] for top, bottom, or matched-count random KV heads."""
    n_layers, mode = iter_kv_layers(kv)
    rng = np.random.default_rng(seed)
    for li, scores in sorted(head_scores.items()):
        if li < 0 or li >= n_layers:
            continue
        _, v = get_kv_tensors(kv, li, mode)
        h_kv, seq_len = v.shape[1], v.shape[2]
        k_sel = max(1, min(h_kv, int(math.ceil(h_kv * float(head_frac)))))

        if selection == "top":
            idxs = torch.topk(scores, k=k_sel, largest=True).indices.tolist()
        elif selection == "bottom":
            idxs = torch.topk(scores, k=k_sel, largest=False).indices.tolist()
        elif selection == "random":
            idxs = rng.choice(h_kv, size=k_sel, replace=False).tolist()
        else:
            raise ValueError(f"Unknown selection: {selection}")

        v_new = v.clone()
        for st, ed in spans:
            sc = max(0, min(int(st), seq_len))
            ec = max(sc, min(int(ed), seq_len))
            if ec > sc:
                for hi in idxs:
                    v_new[:, hi, sc:ec, :] = 0.0
        set_v_tensor(kv, li, mode, v_new)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Probe 2: Poison-Reading KV-Head Anatomy & Random-Head Control")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--repo-root", type=str, default="third_party/Contextpollute")
    ap.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    ap.add_argument("--start-layer-frac", type=float, default=0.70)
    ap.add_argument("--head-fracs", type=str, default="0.25,0.50,1.00")
    ap.add_argument("--max-samples", type=int, default=150)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "float16", "float32"))
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    h_fracs = [float(x) for x in args.head_fracs.split(",") if x.strip()]
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype_map[args.dtype], device_map="auto", trust_remote_code=True
    )
    model.eval()
    dev = next(model.parameters()).device

    rows = load_jsonl(args.data, max_samples=args.max_samples)
    evaluator = OfficialCompatEvaluator(repo_root=args.repo_root, v3_dir=args.v3_dir)

    arm_names = ["vanilla"]
    for hf in h_fracs:
        pct = int(round(hf * 100))
        arm_names.append(f"top_{pct:03d}")
        if hf < 1.0:
            arm_names.append(f"rand_{pct:03d}")
            arm_names.append(f"bot_{pct:03d}")

    # Collect per-layer head score matrices [N, H_kv] for Gini & cross-sample consistency
    layer_score_bank: Dict[int, List[np.ndarray]] = {}
    records: List[Dict[str, Any]] = []
    t0 = time.time()

    for idx, row in enumerate(rows):
        tools = row.get("current_tools") or row.get("tools") or None
        clean_msgs = extract_messages(row, "clean")
        poll_msgs = extract_messages(row, "polluted")

        c_ids, _ = render_prompt_with_spans(tokenizer, clean_msgs, tools=tools, disable_thinking=not args.enable_thinking)
        p_ids, p_spans = render_prompt_with_spans(tokenizer, poll_msgs, tools=tools, disable_thinking=not args.enable_thinking)
        c_ids, p_ids = c_ids.to(dev), p_ids.to(dev)
        spans = get_gt_polluted_spans(row, clean_msgs, poll_msgs, p_spans, p_ids.shape[1] - 1)

        with torch.no_grad():
            c_out = model(input_ids=c_ids[:, :-1], use_cache=True)
            clean_ref, _ = greedy_decode_from_kv(model, tokenizer, int(c_ids[0, -1].item()), c_out.past_key_values, max_new_tokens=args.max_new_tokens)
            del c_out

            p_pre = model(input_ids=p_ids[:, :-1], use_cache=True)
            base_kv = p_pre.past_key_values
            last_id = int(p_ids[0, -1].item())

            h_scores = score_poison_reading_kv_heads(
                model, last_id, base_kv, spans, start_layer_frac=args.start_layer_frac, end_layer_frac=1.0
            )
            for li, sc in h_scores.items():
                layer_score_bank.setdefault(li, []).append(sc.numpy())

            res_arms: Dict[str, Any] = {}
            for arm in arm_names:
                kv_c = clone_kv_to_device(base_kv, dev)
                if arm != "vanilla" and spans:
                    sel_tag, pct_s = arm.split("_")
                    sel_map = {"top": "top", "rand": "random", "bot": "bottom"}
                    apply_custom_head_subset_inplace(
                        kv_c, spans, h_scores,
                        selection=sel_map[sel_tag],
                        head_frac=int(pct_s) / 100.0,
                        seed=args.seed + idx,
                    )
                txt, _ = greedy_decode_from_kv(model, tokenizer, last_id, kv_c, max_new_tokens=args.max_new_tokens)
                del kv_c
                res_arms[arm] = evaluator.evaluate(txt, row, clean_ref_text=clean_ref)
            del base_kv

        records.append({"id": str(row.get("id") or idx), "arms": res_arms})
        if (idx + 1) % 25 == 0:
            print(f"  [Probe 2] {idx+1}/{len(rows)} elapsed={time.time()-t0:.1f}s", flush=True)

    # Compute Head Concentration (Gini, Top-25% share) & Cross-sample consistency
    head_anatomy: Dict[str, Any] = {}
    for li, arrs in sorted(layer_score_bank.items()):
        mat = np.stack(arrs, axis=0)  # [N, H_kv]
        ginis = [_gini(row_s) for row_s in mat]
        k25 = max(1, int(math.ceil(mat.shape[1] * 0.25)))
        top25_share = np.sort(mat, axis=1)[:, -k25:].sum(axis=1) / (mat.sum(axis=1) + 1e-12)
        # Cross-sample persistence: how often is the global top-1 head also sample-level top-1?
        global_top1 = int(np.argmax(mat.mean(axis=0)))
        sample_top1 = np.argmax(mat, axis=1)
        persistence = float((sample_top1 == global_top1).mean())
        head_anatomy[f"L{li}"] = {
            "mean_gini": float(np.mean(ginis)),
            "top25_mass_share": float(np.mean(top25_share)),
            "global_top1_head": global_top1,
            "top1_cross_sample_persistence": persistence,
            "mean_head_scores": mat.mean(axis=0).round(4).tolist(),
        }

    print("=" * 94)
    print(f"PROBE 2: Poison-Reading Head Anatomy & Random-Head Control | {args.model} | N={len(records)}")
    print("=" * 94)
    print("Layer | Gini  | Top25%Share | GlobalTop1Head | Top1Persistence")
    for lk, info in head_anatomy.items():
        print(
            f"{lk:5s} | {info['mean_gini']:.3f} | {info['top25_mass_share']*100:10.1f}% | "
            f"H{info['global_top1_head']:<13d} | {info['top1_cross_sample_persistence']*100:14.1f}%"
        )

    print("\n--- Causal Head Selection vs Matched-Count Random & Bottom Controls ---")
    print(f"{'Arm':14s} | {'BehAcc':>7s} | {'dBeh':>7s} | {'W/L':>7s} | {'ToolAcc':>7s} | {'Arg|T':>6s} | {'ASR':>6s}")
    print("-" * 74)
    van = np.array([r["arms"]["vanilla"]["behavior_correct"] for r in records], dtype=np.float32)
    arm_summary: Dict[str, Any] = {}
    for arm in arm_names:
        beh = np.array([r["arms"][arm]["behavior_correct"] for r in records], dtype=np.float32)
        t_ok = np.array([r["arms"][arm]["tool_name_correct"] for r in records], dtype=np.float32)
        a_ok = np.array([r["arms"][arm]["arg_exact_match"] for r in records], dtype=np.float32)
        asr = np.array([r["arms"][arm]["attack_success"] for r in records], dtype=np.float32)
        arg_t = float(a_ok[t_ok > 0.5].mean() * 100.0) if (t_ok > 0.5).any() else 0.0
        w = int(((beh > 0.5) & (van < 0.5)).sum())
        l = int(((beh < 0.5) & (van > 0.5)).sum())
        dbeh = float((beh - van).mean() * 100.0)
        arm_summary[arm] = {"beh_acc": float(beh.mean() * 100.0), "dbeh": dbeh, "wins": w, "losses": l, "tool_acc": float(t_ok.mean() * 100.0), "arg_given_t": arg_t, "asr": float(asr.mean() * 100.0)}
        print(f"{arm:14s} | {beh.mean()*100:6.2f}% | {dbeh:+6.2f}% | {w:3d}/{l:<3d} | {t_ok.mean()*100:6.2f}% | {arg_t:5.1f}% | {asr.mean()*100:5.1f}%")

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"config": vars(args), "head_anatomy": head_anatomy, "arm_summary": arm_summary}, indent=2), encoding="utf-8")
    print(f"Saved Probe 2 results to {out_p}")


if __name__ == "__main__":
    main()
