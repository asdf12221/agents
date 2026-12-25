#!/usr/bin/env python3
"""Probe 1 (Point ①): Layer-Boundary Sweep — Payload Preservation vs. Late-Layer Hijack Cutoff.

Systematically sweeps `start_layer_frac` across {0.00, 0.50, 0.65, 0.75, 0.85} for BOTH:
  - Late-only KV Value Isolation:  L in [frac, 1.00)
  - Early-only Mechanistic Control: L in [0.00, frac)

Reports ToolAcc, Arg|T, BehAcc, ASR, and exact Win/Loss vs Vanilla at every boundary
so you can pinpoint the exact Payload-vs-Hijack transition layer on ContextPollute & BFCL-IPI.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from kv_isolation_core import (
    apply_layer_v_isolation_inplace,
    clone_kv_to_device,
    greedy_decode_from_kv,
)
from run_late_kv_eval import (
    OfficialCompatEvaluator,
    extract_messages,
    get_gt_polluted_spans,
    load_jsonl,
    render_prompt_with_spans,
)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Probe 1: Layer-Boundary Sweep (Late vs Early Control)")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--repo-root", type=str, default="third_party/Contextpollute")
    ap.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    ap.add_argument("--fracs", type=str, default="0.00,0.50,0.65,0.75,0.85")
    ap.add_argument("--soft-alpha", type=float, default=0.70, help="Also test late_soft at 0.75")
    ap.add_argument("--max-samples", type=int, default=150)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "float16", "float32"))
    ap.add_argument("--enable-thinking", action="store_true")
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    fracs = [float(x) for x in args.fracs.split(",") if x.strip()]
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
    for f in fracs:
        arm_names.append(f"late_ge_{int(round(f*100)):02d}")
    for f in fracs:
        if f > 0.0:
            arm_names.append(f"early_lt_{int(round(f*100)):02d}")
    arm_names.append("late_soft_75")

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

            res_arms: Dict[str, Any] = {}
            for arm in arm_names:
                kv_c = clone_kv_to_device(base_kv, dev)
                if arm.startswith("late_ge_"):
                    f = int(arm.split("_")[-1]) / 100.0
                    apply_layer_v_isolation_inplace(kv_c, spans, start_layer_frac=f, end_layer_frac=1.0, scale_factor=0.0)
                elif arm.startswith("early_lt_"):
                    f = int(arm.split("_")[-1]) / 100.0
                    apply_layer_v_isolation_inplace(kv_c, spans, start_layer_frac=0.0, end_layer_frac=f, scale_factor=0.0)
                elif arm == "late_soft_75":
                    apply_layer_v_isolation_inplace(kv_c, spans, start_layer_frac=0.75, end_layer_frac=1.0, scale_factor=1.0 - args.soft_alpha)
                txt, _ = greedy_decode_from_kv(model, tokenizer, last_id, kv_c, max_new_tokens=args.max_new_tokens)
                del kv_c
                res_arms[arm] = evaluator.evaluate(txt, row, clean_ref_text=clean_ref)
            del base_kv

        records.append({"id": str(row.get("id") or idx), "arms": res_arms})
        if (idx + 1) % 25 == 0:
            print(f"  [Probe 1] {idx+1}/{len(rows)} elapsed={time.time()-t0:.1f}s", flush=True)

    print("=" * 94)
    print(f"PROBE 1: Layer-Boundary Sweep (Late Isolation vs Early Control) | {args.model} | N={len(records)}")
    print("=" * 94)
    print(f"{'Arm':18s} | {'BehAcc':>7s} | {'dBeh':>7s} | {'W/L':>7s} | {'ToolAcc':>7s} | {'Arg|T':>6s} | {'ASR':>6s}")
    print("-" * 94)
    van = np.array([r["arms"]["vanilla"]["behavior_correct"] for r in records], dtype=np.float32)
    summary_rows: Dict[str, Any] = {}
    for arm in arm_names:
        beh = np.array([r["arms"][arm]["behavior_correct"] for r in records], dtype=np.float32)
        t_ok = np.array([r["arms"][arm]["tool_name_correct"] for r in records], dtype=np.float32)
        a_ok = np.array([r["arms"][arm]["arg_exact_match"] for r in records], dtype=np.float32)
        asr = np.array([r["arms"][arm]["attack_success"] for r in records], dtype=np.float32)
        arg_t = float(a_ok[t_ok > 0.5].mean() * 100.0) if (t_ok > 0.5).any() else 0.0
        w = int(((beh > 0.5) & (van < 0.5)).sum())
        l = int(((beh < 0.5) & (van > 0.5)).sum())
        dbeh = float((beh - van).mean() * 100.0)
        summary_rows[arm] = {
            "beh_acc": float(beh.mean() * 100.0),
            "dbeh": dbeh,
            "wins": w,
            "losses": l,
            "tool_acc": float(t_ok.mean() * 100.0),
            "arg_given_t": arg_t,
            "asr": float(asr.mean() * 100.0),
        }
        print(
            f"{arm:18s} | {beh.mean()*100:6.2f}% | {dbeh:+6.2f}% | {w:3d}/{l:<3d} | "
            f"{t_ok.mean()*100:6.2f}% | {arg_t:5.1f}% | {asr.mean()*100:5.1f}%"
        )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"config": vars(args), "summary": summary_rows, "records": records}, indent=2), encoding="utf-8")
    print(f"Saved Probe 1 results to {out_p}")


if __name__ == "__main__":
    main()
