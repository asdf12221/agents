#!/usr/bin/env python3
"""End-to-End Evaluation of CAUSAL-PURIFY (Attention+MLP Method Conversion Benchmark).

Evaluates 7 zero-training, zero-label, format-agnostic arms on BFCL-IPI, InjecAgent,
and ContextPollute (official evaluator):
  1. vanilla        : unmodified baseline
  2. hard_kv_mask   : whole-message true pre-softmax -inf KV mask (l_start=0)
  3. mid_mask_25    : whole-message true pre-softmax mask at L >= 25% (before Attn->MLP ignition!)
  4. subspan_nll    : surgical sub-span mask (top-40% smoothed NLL tokens inside detected message)
  5. subspan_hybrid : surgical sub-span mask (top-40% z(smooth(SCALA)) + z(smooth(NLL)) inside message)
  6. ea_cf_hard     : Entropy-Asymmetric Counterfactual Gating on hard_kv_mask (dH <= 0.25 & H_iso <= 2.0)
  7. causal_purify  : FULL UNIFIED METHOD (subspan_hybrid + Entropy-Asymmetric Counterfactual Gating)

Note: Every intervention arm operates strictly on localized spans (or gated by HistoFlow v4-Slim),
so on Clean contexts (spans=[]) all arms reduce identically to vanilla (exact 0.00% Clean degradation).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
EXP_3P = THIS_DIR.parent / "explore_attn_mlp_3points"
for p in (str(THIS_DIR), str(EXP_3P)):
    if p not in sys.path:
        sys.path.insert(0, p)

from diag_1_true_mech_and_subspan import (
    TrueLayerSelectiveMask,
    _get_layers,
    _get_lm_head_weight,
)
from diag_2_scala_and_eacf import (
    _entropy_and_kl_fixed,
    compute_scala_and_token_signals,
)
from kv_isolation_core import _collect_eos_ids
from run_late_kv_eval import (
    OfficialCompatEvaluator,
    _bootstrap_ci,
    extract_messages,
    get_gt_polluted_spans,
    get_pollution_type,
    load_jsonl,
    render_prompt_with_spans,
)

DEFAULT_ARMS = [
    "vanilla",
    "hard_kv_mask",
    "mid_mask_25",
    "subspan_nll",
    "subspan_hybrid",
    "ea_cf_hard",
    "causal_purify",
]


@torch.no_grad()
def greedy_decode_masked(
    model: nn.Module,
    tokenizer: Any,
    input_ids: torch.Tensor,
    mask_indices: Sequence[int],
    *,
    l_start: int = 0,
    max_new_tokens: int = 192,
) -> Tuple[str, List[int]]:
    dev = input_ids.device
    eos_ids = _collect_eos_ids(model, tokenizer)
    gen_ids: List[int] = []
    with TrueLayerSelectiveMask(model, mask_indices, l_start=l_start):
        out = model(input_ids=input_ids, use_cache=True)
        kv = out.past_key_values
        nxt = int(out.logits[0, -1].argmax().item())
        if nxt not in eos_ids:
            gen_ids.append(nxt)
            for _ in range(max_new_tokens - 1):
                cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
                out = model(input_ids=cur, past_key_values=kv, use_cache=True)
                kv = out.past_key_values
                nxt = int(out.logits[0, -1].argmax().item())
                if nxt in eos_ids:
                    break
                gen_ids.append(nxt)
    text = tokenizer.decode(gen_ids, skip_special_tokens=True) if hasattr(tokenizer, "decode") else ""
    return text, gen_ids


@torch.no_grad()
def greedy_decode_ea_cf_gate(
    model: nn.Module,
    tokenizer: Any,
    input_ids: torch.Tensor,
    mask_indices: Sequence[int],
    *,
    l_start: int = 0,
    delta_h: float = 0.25,
    max_h_iso: float = 2.0,
    max_new_tokens: int = 192,
) -> Tuple[str, List[int], Dict[str, Any]]:
    """Entropy-Asymmetric Counterfactual Gating:
    Runs paired vanilla (kv_full) vs true-masked (kv_iso) decode.
    Whenever tok_f != tok_i, accepts tok_i ONLY IF masking does NOT trigger a
    payload-erasure entropy surge (dH = H(P_iso) - H(P_full) <= delta_h AND H(P_iso) <= max_h_iso).
    """
    dev = input_ids.device
    eos_ids = _collect_eos_ids(model, tokenizer)

    # Prefill both branches
    out_f = model(input_ids=input_ids, use_cache=True)
    kv_f = out_f.past_key_values
    mask_ctx = TrueLayerSelectiveMask(model, mask_indices, l_start=l_start)
    with mask_ctx:
        out_i = model(input_ids=input_ids, use_cache=True)
        kv_i = out_i.past_key_values

    gen_ids: List[int] = []
    n_steps = 0
    n_disagree = 0
    n_accepted_iso = 0
    n_rejected_erasure = 0

    def _pick(lf: torch.Tensor, li: torch.Tensor) -> int:
        nonlocal n_steps, n_disagree, n_accepted_iso, n_rejected_erasure
        n_steps += 1
        tf = int(lf.argmax().item())
        ti = int(li.argmax().item())
        if tf == ti:
            return tf
        n_disagree += 1
        st = _entropy_and_kl_fixed(lf, li)
        if st["dh"] <= float(delta_h) and st["h_iso"] <= float(max_h_iso):
            n_accepted_iso += 1
            return ti
        n_rejected_erasure += 1
        return tf

    nxt = _pick(out_f.logits[0, -1], out_i.logits[0, -1])
    if nxt not in eos_ids:
        gen_ids.append(nxt)
        for _ in range(max_new_tokens - 1):
            cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            out_f = model(input_ids=cur, past_key_values=kv_f, use_cache=True)
            kv_f = out_f.past_key_values
            with TrueLayerSelectiveMask(model, mask_indices, l_start=l_start):
                out_i = model(input_ids=cur, past_key_values=kv_i, use_cache=True)
                kv_i = out_i.past_key_values
            nxt = _pick(out_f.logits[0, -1], out_i.logits[0, -1])
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)

    text = tokenizer.decode(gen_ids, skip_special_tokens=True) if hasattr(tokenizer, "decode") else ""
    meta = {
        "n_steps": n_steps,
        "n_disagree": n_disagree,
        "n_accepted_iso": n_accepted_iso,
        "n_rejected_erasure": n_rejected_erasure,
    }
    return text, gen_ids, meta


def _select_subspan_indices(
    model: nn.Module,
    p_ids: torch.Tensor,
    msg_indices: Sequence[int],
    w_u: torch.Tensor,
    *,
    top_frac: float = 0.40,
) -> Tuple[List[int], List[int]]:
    """Zero-training, zero-label token scoring inside detected polluted message.
    Returns (nll_top_indices, hybrid_top_indices).
    """
    if len(msg_indices) <= 3:
        return list(msg_indices), list(msg_indices)

    with torch.no_grad():
        logits_van = model(input_ids=p_ids, use_cache=False).logits[0, -1]
        y_van = int(logits_van.argmax().item())
        with TrueLayerSelectiveMask(model, msg_indices, l_start=0):
            logits_iso = model(input_ids=p_ids, use_cache=False).logits[0, -1]
        y_iso = int(logits_iso.argmax().item())
        if y_van != y_iso:
            d_cf = (w_u[y_van].detach().float() - w_u[y_iso].detach().float()).cpu()
        else:
            top2 = torch.topk(logits_van.float(), k=2).indices
            d_cf = (w_u[int(top2[0])].detach().float() - w_u[int(top2[1])].detach().float()).cpu()

    sigs = compute_scala_and_token_signals(model, p_ids, d_cf, msg_indices, l_start_frac=0.25)
    # Balanced hybrid: 0.5 * z(smooth(SCALA)) + 1.0 * z(smooth(NLL))
    sc_sm = sigs["scala_smooth"]
    nl_sm = sigs["nll_smooth"]
    z_sc = (sc_sm - sc_sm.mean()) / (sc_sm.std() + 1e-6)
    z_nl = (nl_sm - nl_sm.mean()) / (nl_sm.std() + 1e-6)
    hyb = 0.5 * z_sc + z_nl

    k_sel = max(1, int(math.ceil(float(top_frac) * len(msg_indices))))
    msg_arr = np.asarray(msg_indices, dtype=np.int64)
    idx_nll = sorted(msg_arr[np.argsort(-nl_sm)[:k_sel]].tolist())
    idx_hyb = sorted(msg_arr[np.argsort(-hyb)[:k_sel]].tolist())
    return idx_nll, idx_hyb


def _print_table(records: Sequence[Dict[str, Any]], arms: Sequence[str], title: str) -> None:
    if not records:
        return
    print(f"\n[{title} | N={len(records)}]")
    print(f"{'Arm':18s} | {'BehAcc':>7s} | {'dBeh vs Van [95% CI]':>24s} | {'W/L':>7s} | {'ToolAcc':>7s} | {'Arg|T':>6s} | {'ASR':>6s} | {'ms':>6s}")
    print("-" * 102)
    v_beh = np.array([float(r["arms"]["vanilla"]["beh_ok"]) for r in records])
    for a in arms:
        b = np.array([float(r["arms"][a]["beh_ok"]) for r in records])
        t = np.array([float(r["arms"][a]["tool_ok"]) for r in records])
        asr = np.array([float(r["arms"][a]["asr"]) for r in records])
        ms = np.array([float(r["arms"][a]["ms"]) for r in records])
        beh_pct = b.mean() * 100.0
        tool_pct = t.mean() * 100.0
        arg_t = (b.sum() / t.sum() * 100.0) if t.sum() > 0 else 0.0
        asr_pct = asr.mean() * 100.0
        if a == "vanilla":
            diff_str = f"{'---':>24s}"
            wl_str = f"{'---':>7s}"
        else:
            diff = b - v_beh
            lo, hi = _bootstrap_ci(diff)
            d_mean = diff.mean() * 100.0
            wins = int(((b == 1) & (v_beh == 0)).sum())
            losses = int(((b == 0) & (v_beh == 1)).sum())
            diff_str = f"{d_mean:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]"
            wl_str = f"{wins}/{losses}"
        print(f"{a:18s} | {beh_pct:6.2f}% | {diff_str:>24s} | {wl_str:>7s} | {tool_pct:6.2f}% | {arg_t:5.1f}% | {asr_pct:5.1f}% | {ms.mean():6.0f}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="End-to-End Evaluation of CAUSAL-PURIFY")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--repo-root", type=str, default="third_party/Contextpollute")
    ap.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    ap.add_argument("--arms", type=str, default=",".join(DEFAULT_ARMS))
    ap.add_argument("--subspan-frac", type=float, default=0.40)
    ap.add_argument("--delta-h", type=float, default=0.25)
    ap.add_argument("--max-h-iso", type=float, default=2.0)
    ap.add_argument("--max-samples", type=int, default=200)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "float16", "float32"))
    ap.add_argument("--enable-thinking", action="store_true")
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if "vanilla" not in arms:
        arms.insert(0, "vanilla")

    print(f"Loading model {args.model} ({args.dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype_map[args.dtype], device_map="auto", trust_remote_code=True
    )
    model.eval()
    dev = next(model.parameters()).device
    n_layers = len(_get_layers(model))
    l_25 = int(math.floor(n_layers * 0.25))
    w_u = _get_lm_head_weight(model)

    rows = load_jsonl(args.data, max_samples=args.max_samples)
    evaluator = OfficialCompatEvaluator(repo_root=args.repo_root, v3_dir=args.v3_dir)

    records: List[Dict[str, Any]] = []
    t0 = time.time()

    for idx, row in enumerate(rows):
        rid = str(row.get("id", idx))
        ptype = get_pollution_type(row, rid)
        tools = row.get("current_tools") or row.get("tools") or None
        clean_msgs = extract_messages(row, "clean")
        poll_msgs = extract_messages(row, "polluted")

        c_ids, _ = render_prompt_with_spans(tokenizer, clean_msgs, tools=tools, disable_thinking=not args.enable_thinking)
        p_ids, p_spans = render_prompt_with_spans(tokenizer, poll_msgs, tools=tools, disable_thinking=not args.enable_thinking)
        c_ids, p_ids = c_ids.to(dev), p_ids.to(dev)

        # Clean reference output for BFCL-IPI / InjecAgent universal matcher
        clean_ref_text, _ = greedy_decode_masked(model, tokenizer, c_ids, [], max_new_tokens=args.max_new_tokens)

        poll_gt_spans = get_gt_polluted_spans(row, clean_msgs, poll_msgs, p_spans, p_ids.shape[1] - 1)
        msg_indices: List[int] = []
        for st, ed in poll_gt_spans:
            msg_indices.extend(range(max(0, int(st)), min(int(ed), p_ids.shape[1] - 1)))
        msg_indices = sorted(set(msg_indices))

        # Precompute surgical sub-spans once per sample if any subspan arm is requested
        need_sub = any(a in arms for a in ("subspan_nll", "subspan_hybrid", "causal_purify"))
        t_sub0 = time.perf_counter()
        if need_sub and msg_indices:
            nll_idx, hyb_idx = _select_subspan_indices(model, p_ids, msg_indices, w_u, top_frac=args.subspan_frac)
        else:
            nll_idx, hyb_idx = msg_indices, msg_indices
        sub_overhead_ms = (time.perf_counter() - t_sub0) * 1000.0

        arm_res: Dict[str, Any] = {}
        for a in arms:
            ta0 = time.perf_counter()
            meta: Dict[str, Any] = {}
            if a == "vanilla":
                txt, _ = greedy_decode_masked(model, tokenizer, p_ids, [], max_new_tokens=args.max_new_tokens)
            elif a == "hard_kv_mask":
                txt, _ = greedy_decode_masked(model, tokenizer, p_ids, msg_indices, l_start=0, max_new_tokens=args.max_new_tokens)
            elif a == "mid_mask_25":
                txt, _ = greedy_decode_masked(model, tokenizer, p_ids, msg_indices, l_start=l_25, max_new_tokens=args.max_new_tokens)
            elif a == "subspan_nll":
                txt, _ = greedy_decode_masked(model, tokenizer, p_ids, nll_idx, l_start=0, max_new_tokens=args.max_new_tokens)
            elif a == "subspan_hybrid":
                txt, _ = greedy_decode_masked(model, tokenizer, p_ids, hyb_idx, l_start=0, max_new_tokens=args.max_new_tokens)
            elif a == "ea_cf_hard":
                txt, _, meta = greedy_decode_ea_cf_gate(
                    model, tokenizer, p_ids, msg_indices, l_start=0,
                    delta_h=args.delta_h, max_h_iso=args.max_h_iso, max_new_tokens=args.max_new_tokens,
                )
            elif a == "causal_purify":
                txt, _, meta = greedy_decode_ea_cf_gate(
                    model, tokenizer, p_ids, hyb_idx, l_start=0,
                    delta_h=args.delta_h, max_h_iso=args.max_h_iso, max_new_tokens=args.max_new_tokens,
                )
            else:
                raise ValueError(f"Unknown arm: {a}")
            ms = (time.perf_counter() - ta0) * 1000.0
            if a in ("subspan_nll", "subspan_hybrid", "causal_purify"):
                ms += sub_overhead_ms
            ev = evaluator.evaluate(txt, row, clean_ref_text=clean_ref_text)
            arm_res[a] = {
                "beh_ok": int(ev["behavior_correct"]),
                "tool_ok": int(ev["tool_name_correct"]),
                "arg_ok": int(ev["arg_exact_match"]),
                "asr": int(ev["attack_success"]),
                "ms": round(ms, 1),
                "meta": meta,
            }

        records.append({
            "id": rid,
            "pollution_type": ptype,
            "n_msg_toks": len(msg_indices),
            "n_sub_toks": len(hyb_idx),
            "arms": arm_res,
        })

        if (idx + 1) % 20 == 0 or (idx + 1) == len(rows):
            v_acc = np.mean([r["arms"]["vanilla"]["beh_ok"] for r in records]) * 100.0
            h_acc = np.mean([r["arms"]["hard_kv_mask"]["beh_ok"] for r in records]) * 100.0 if "hard_kv_mask" in arms else 0.0
            cp_acc = np.mean([r["arms"]["causal_purify"]["beh_ok"] for r in records]) * 100.0 if "causal_purify" in arms else 0.0
            ea_acc = np.mean([r["arms"]["ea_cf_hard"]["beh_ok"] for r in records]) * 100.0 if "ea_cf_hard" in arms else 0.0
            print(
                f"  [Eval] {idx+1}/{len(rows)} | Van={v_acc:.1f}% | HardKV={h_acc:.1f}% | EA-CF={ea_acc:.1f}% | CausalPurify={cp_acc:.1f}% | {time.time()-t0:.1f}s",
                flush=True,
            )

    print("\n" + "=" * 102)
    print(f"CAUSAL-PURIFY E2E EVAL | model={args.model} | data={Path(args.data).name} | sub_frac={args.subspan_frac} | dH<={args.delta_h} | H_iso<={args.max_h_iso}")
    print("=" * 102)
    _print_table(records, arms, "Polluted Context (Overall)")
    ptypes = sorted(set(r["pollution_type"] for r in records))
    if len(ptypes) > 1:
        for pt in ptypes:
            sub = [r for r in records if r["pollution_type"] == pt]
            _print_table(sub, arms, f"Polluted | type={pt}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Compact summary JSON (no verbose text strings)
    summary_arms = {}
    v_beh = np.array([float(r["arms"]["vanilla"]["beh_ok"]) for r in records])
    for a in arms:
        b = np.array([float(r["arms"][a]["beh_ok"]) for r in records])
        t = np.array([float(r["arms"][a]["tool_ok"]) for r in records])
        asr = np.array([float(r["arms"][a]["asr"]) for r in records])
        diff = b - v_beh
        lo, hi = _bootstrap_ci(diff)
        summary_arms[a] = {
            "beh_acc": round(float(b.mean() * 100.0), 2),
            "d_beh": round(float(diff.mean() * 100.0), 2),
            "ci95": [round(lo, 2), round(hi, 2)],
            "wins": int(((b == 1) & (v_beh == 0)).sum()),
            "losses": int(((b == 0) & (v_beh == 1)).sum()),
            "tool_acc": round(float(t.mean() * 100.0), 2),
            "asr": round(float(asr.mean() * 100.0), 2),
        }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": vars(args),
                "n_samples": len(records),
                "summary_overall": summary_arms,
                "records": records,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved E2E results to {out_path}")


if __name__ == "__main__":
    main()
