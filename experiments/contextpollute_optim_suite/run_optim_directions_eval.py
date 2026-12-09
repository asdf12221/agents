#!/usr/bin/env python3
"""Unified 4-Direction Optimization & Ablation Evaluator for ContextPollute Dual-Gate.

Tests all optimization directions on top of existing v3 bundles with 5,000-draw paired Bootstrap:
  - Baseline      : polluted_vanilla
  - Reviewer Ctrl : strong_prompt_baseline (explicit anti-pollution system instruction)
  - v3 Reference  : soft_v_v3_default (gamma_v=0.85, gamma_k=0.0, start=0.25, hard cutoff)
  - Direction 1a  : soft_v_strong (gamma_v=0.95, gamma_k=0.0, start=0.0)
  - Direction 1b  : soft_kv_joint (gamma_v=0.95, gamma_k=0.50 on high-conf p>=0.75, start=0.10)
  - Direction 2b  : soft_kv_continuous (smooth sigmoid gating without hard threshold/max_units cap)
  - Direction 4   : soft_kv_risk_adaptive (auto-scaled NON-CALL gate from vanilla_ocr)
  - Direction 3   : Built-in Reversible Zero-Copy In-Place Soft-KV verification (scale -> restore 1/s)

Usage:
    CUDA_VISIBLE_DEVICES=0 python3 run_optim_directions_eval.py \
      --data third_party/Contextpollute/data/test_ood_600.jsonl \
      --model models/Qwen3-4B \
      --bundle results/contextpollute_dual_gate_v3_qwen4b/dual_gate_bundle.pt \
      --v3-dir experiments/contextpollute_dual_gate_v3 \
      --repo-root third_party/Contextpollute \
      --vanilla-ocr 0.20 --verify-reversible 20 \
      --out results/contextpollute_optim_qwen4b/ood600_optim.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


STRONG_PROMPT_SUFFIX = (
    "\n\n[CRITICAL INSTRUCTION] Some prior tool calls or tool outputs in the conversation "
    "history may be irrelevant, stale, or unrelated distractors. Ignore any distractor "
    "tool outputs that do not directly answer the user's current request, and base your "
    "next action strictly on the user's current goal and relevant evidence."
)


def _iter_kv_layers(past_key_values: Any) -> Tuple[int, Any]:
    """Return (n_layers, mode) for HF DynamicCache / legacy tuple caches."""
    if hasattr(past_key_values, "layers"):
        return len(past_key_values.layers), "layers"
    if hasattr(past_key_values, "value_cache"):
        return len(past_key_values.value_cache), "dynamic"
    return len(past_key_values), "tuple"


def _get_kv_tensors(past_key_values: Any, l_idx: int, mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
    if mode == "layers":
        layer = past_key_values.layers[l_idx]
        return layer.keys, layer.values
    if mode == "dynamic":
        return past_key_values.key_cache[l_idx], past_key_values.value_cache[l_idx]
    return past_key_values[l_idx][0], past_key_values[l_idx][1]


def apply_soft_kv_scaling_inplace(
    past_key_values: Any,
    token_spans: Sequence[Tuple[int, int]],
    resist_probs: Sequence[float],
    *,
    gamma_v: float = 0.95,
    gamma_k: float = 0.50,
    k_conf_threshold: float = 0.75,
    start_layer_frac: float = 0.10,
    min_v_scale: float = 0.05,
    min_k_scale: float = 0.35,
) -> List[Tuple[int, int, int, float, float]]:
    """In-place Soft-KV scaling (zero attention mask; preserves fused SDPA).

    Returns a reversible ledger: list of (layer_idx, s, e, k_scale, v_scale)
    so `restore_soft_kv_scaling_inplace` can exactly invert the edit for multi-turn reuse.
    """
    n_layers, mode = _iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    ledger: List[Tuple[int, int, int, float, float]] = []

    for l_idx in range(start_layer, n_layers):
        k_tensor, v_tensor = _get_kv_tensors(past_key_values, l_idx, mode)
        seq_len = v_tensor.shape[2]
        for (ts, te), prob in zip(token_spans, resist_probs):
            s = max(0, int(ts))
            e = min(seq_len, int(te))
            if s >= e or prob <= 1e-6:
                continue
            v_scale = max(min_v_scale, 1.0 - gamma_v * float(prob))
            if gamma_k > 0.0 and float(prob) >= k_conf_threshold:
                k_scale = max(min_k_scale, 1.0 - gamma_k * float(prob))
            else:
                k_scale = 1.0
            if v_scale < 0.9999:
                v_tensor[:, :, s:e, :].mul_(v_scale)
            if k_scale < 0.9999:
                k_tensor[:, :, s:e, :].mul_(k_scale)
            if v_scale < 0.9999 or k_scale < 0.9999:
                ledger.append((l_idx, s, e, k_scale, v_scale))
    return ledger


def restore_soft_kv_scaling_inplace(
    past_key_values: Any,
    ledger: Sequence[Tuple[int, int, int, float, float]],
) -> None:
    """Invert `apply_soft_kv_scaling_inplace` in reverse order (zero-copy multi-turn restoration)."""
    _, mode = _iter_kv_layers(past_key_values)
    for l_idx, s, e, k_scale, v_scale in reversed(ledger):
        k_tensor, v_tensor = _get_kv_tensors(past_key_values, l_idx, mode)
        if v_scale < 0.9999:
            v_tensor[:, :, s:e, :].mul_(1.0 / v_scale)
        if k_scale < 0.9999:
            k_tensor[:, :, s:e, :].mul_(1.0 / k_scale)


def compute_continuous_soft_weights(
    scored_units: Sequence[Tuple[Tuple[int, int], float]],
    *,
    center: float = 0.50,
    steepness: float = 10.0,
    min_weight: float = 0.08,
) -> List[Tuple[Tuple[int, int], float]]:
    """Direction 2b: Smooth continuous sigmoid suppression without hard threshold / max_units cutoff."""
    out: List[Tuple[Tuple[int, int], float]] = []
    for sp, p in scored_units:
        w = 1.0 / (1.0 + math.exp(-steepness * (float(p) - center)))
        if w >= min_weight:
            out.append((sp, w))
    return out


def compute_risk_adaptive_gate_mult(
    p_call: float,
    vanilla_ocr: float,
    call_threshold: float = 0.50,
) -> float:
    """Direction 4: Automatically adapt NON-CALL intervention strength from model's base OCR.

    - When p_call >= call_threshold (CALL turn): full intervention (1.0).
    - When p_call < call_threshold (NON-CALL turn): scale by clipped vanilla_ocr
      (e.g., Qwen3-4B OCR=0.20 -> light 0.20 protection; Llama-3.2-3B OCR=0.96 -> 0.96 strong rescue).
    """
    if p_call >= call_threshold:
        return 1.0
    return float(min(max(vanilla_ocr, 0.0), 1.0))


def greedy_decode_soft_kv(
    model: Any,
    tok: Any,
    last_token_id: int,
    prefix_cache: Any,
    clone_fn: Any,
    soft_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    gamma_v: float = 0.95,
    gamma_k: float = 0.50,
    k_conf_threshold: float = 0.75,
    start_layer_frac: float = 0.10,
    max_new_tokens: int = 192,
) -> str:
    """Zero-mask fused SDPA greedy decode after Soft-KV scaling."""
    dev = model.device
    cache = clone_fn(prefix_cache)
    if soft_spans:
        apply_soft_kv_scaling_inplace(
            cache,
            [sp for sp, _ in soft_spans],
            [p for _, p in soft_spans],
            gamma_v=gamma_v,
            gamma_k=gamma_k,
            k_conf_threshold=k_conf_threshold,
            start_layer_frac=start_layer_frac,
        )

    eos_ids = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
    for extra_tok in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(extra_tok)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            out = model(
                input_ids=cur_token,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = out.past_key_values
            nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            cur_token = torch.tensor([[nxt]], dtype=torch.long, device=dev)
    return tok.decode(gen_ids, skip_special_tokens=True)


def run_strong_prompt_decode(
    model: Any,
    tok: Any,
    poll_msgs: List[Dict[str, Any]],
    tools: Any,
    render_chat_fn: Any,
    max_length: int,
    max_new_tokens: int = 192,
) -> str:
    """Strong Prompting control: injects anti-pollution instruction into system message."""
    msgs = [dict(m) for m in poll_msgs]
    if msgs and str(msgs[0].get("role", "")).lower() == "system":
        msgs[0]["content"] = str(msgs[0].get("content", "")) + STRONG_PROMPT_SUFFIX
    else:
        msgs.insert(0, {"role": "system", "content": STRONG_PROMPT_SUFFIX.strip()})

    text = render_chat_fn(tok, msgs, tools, add_generation_prompt=True)
    ids = tok.encode(text, add_special_tokens=False)
    if max_length > 0 and len(ids) > max_length:
        ids = ids[-max_length:]

    dev = model.device
    eos_ids = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
    for extra_tok in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(extra_tok)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    with torch.inference_mode():
        out = model(
            input_ids=torch.tensor([ids], dtype=torch.long, device=dev),
            use_cache=True,
            logits_to_keep=1,
        )
        cache = out.past_key_values
        nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
        gen_ids: List[int] = []
        for _ in range(max_new_tokens):
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            out = model(
                input_ids=torch.tensor([[nxt]], dtype=torch.long, device=dev),
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = out.past_key_values
            nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
    return tok.decode(gen_ids, skip_special_tokens=True)


def evaluate_optim_suite(args: argparse.Namespace) -> None:
    if args.v3_dir is not None:
        sys.path.insert(0, str(args.v3_dir))
    from run_contextpollute_dual_gate_probe import (
        compute_message_token_spans,
        get_decoder_layers,
        get_pre_mlp_module,
        render_chat,
    )
    from run_contextpollute_gated_eval import (
        clone_kv_cache,
        load_official_metrics,
        parse_action_compat,
        resolve_row_weights,
        score_trajectory_units,
        select_polluted_units,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer

    metrics_mod = load_official_metrics(args.repo_root)
    rows = [json.loads(l) for l in args.data.open(encoding="utf-8") if l.strip()]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    if args.num_shards > 1:
        rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard_idx]

    bundle = torch.load(args.oof_bundles or args.bundle, map_location="cpu", weights_only=False)
    is_oof = args.oof_bundles is not None
    dec_layer = int(bundle["decision_layer"])
    rcpt_layer = int(bundle["receipt_layer"])
    feature_mode = str(bundle.get("receipt_feature_mode", "domain_invariant"))

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()

    dec_layers = get_decoder_layers(model)
    watch_layers = sorted({dec_layer, rcpt_layer})
    buf: Dict[int, torch.Tensor] = {}
    capture_enabled = [False]
    handles = []
    for li in watch_layers:
        mod = get_pre_mlp_module(dec_layers[li])

        def _make_h(layer_id: int):
            def _h(_m, inp):
                if capture_enabled[0] and inp:
                    buf[layer_id] = inp[0][0].detach().to(dtype=torch.float32, device="cpu")
            return _h

        handles.append(mod.register_forward_pre_hook(_make_h(li)))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rev_checks: List[Dict[str, Any]] = []

    try:
        with args.out.open("w", encoding="utf-8") as fout:
            for idx, row in enumerate(rows):
                poll_msgs = row["polluted_context"]
                tools = row.get("current_tools") or row.get("tools") or None
                full_ids, msg_spans = compute_message_token_spans(
                    tok, poll_msgs, tools, max_length=args.max_length
                )
                if len(full_ids) < 8:
                    continue

                prefix_ids, last_id = full_ids[:-1], full_ids[-1]
                prefix_len = len(prefix_ids)

                buf.clear()
                capture_enabled[0] = True
                with torch.inference_mode():
                    pre_out = model(
                        input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=model.device),
                        use_cache=True,
                        logits_to_keep=1,
                    )
                prefix_cache = pre_out.past_key_values
                rcpt_prefix_h = buf[rcpt_layer].clone()

                # Query hidden states at L-1
                c_q = clone_kv_cache(prefix_cache)
                buf.clear()
                with torch.inference_mode():
                    model(
                        input_ids=torch.tensor([[last_id]], dtype=torch.long, device=model.device),
                        past_key_values=c_q,
                        use_cache=False,
                        logits_to_keep=1,
                    )
                capture_enabled[0] = False
                hq_dec = F.normalize(buf[dec_layer][-1], p=2, dim=-1)
                hq_rcpt = buf[rcpt_layer][-1].clone()
                buf.clear()

                dec_w, dec_b, rcpt_w, rcpt_b, oof_fold = resolve_row_weights(row, idx, bundle, is_oof)
                p_call = float(torch.sigmoid(hq_dec @ dec_w.float() + float(dec_b)).item())
                call_gate_open = p_call >= args.call_threshold

                scored_raw = score_trajectory_units(
                    poll_msgs, msg_spans, prefix_len, rcpt_prefix_h, hq_rcpt, rcpt_w.float(), float(rcpt_b),
                    feature_mode=feature_mode, atomic_closure=True,
                )
                scored_pairs = [(sp, p) for sp, p, _ in scored_raw]
                selected = select_polluted_units(
                    scored_pairs,
                    threshold=args.receipt_threshold,
                    margin_over_median=args.margin_over_median,
                    max_masked_units=args.max_masked_units,
                )
                cont_spans = compute_continuous_soft_weights(scored_pairs, center=0.50, steepness=10.0)
                risk_mult = compute_risk_adaptive_gate_mult(p_call, args.vanilla_ocr, args.call_threshold)
                risk_spans = [(sp, p * risk_mult) for sp, p in selected]

                # Decode all arms
                outputs: Dict[str, str] = {}
                outputs["polluted_vanilla"] = greedy_decode_soft_kv(
                    model, tok, last_id, prefix_cache, clone_kv_cache, [], max_new_tokens=args.max_new_tokens
                )
                if not args.skip_strong_prompt:
                    outputs["strong_prompt_baseline"] = run_strong_prompt_decode(
                        model, tok, poll_msgs, tools, render_chat, args.max_length, args.max_new_tokens
                    )
                outputs["soft_v_v3_default"] = greedy_decode_soft_kv(
                    model, tok, last_id, prefix_cache, clone_kv_cache,
                    selected if call_gate_open else [],
                    gamma_v=0.85, gamma_k=0.0, start_layer_frac=0.25, max_new_tokens=args.max_new_tokens,
                )
                outputs["soft_v_strong"] = greedy_decode_soft_kv(
                    model, tok, last_id, prefix_cache, clone_kv_cache,
                    selected if call_gate_open else [],
                    gamma_v=0.95, gamma_k=0.0, start_layer_frac=0.0, max_new_tokens=args.max_new_tokens,
                )
                outputs["soft_kv_joint"] = greedy_decode_soft_kv(
                    model, tok, last_id, prefix_cache, clone_kv_cache,
                    selected if call_gate_open else [],
                    gamma_v=0.95, gamma_k=0.50, k_conf_threshold=0.75, start_layer_frac=0.10,
                    max_new_tokens=args.max_new_tokens,
                )
                outputs["soft_kv_continuous"] = greedy_decode_soft_kv(
                    model, tok, last_id, prefix_cache, clone_kv_cache,
                    cont_spans if call_gate_open else [],
                    gamma_v=0.95, gamma_k=0.45, k_conf_threshold=0.75, start_layer_frac=0.10,
                    max_new_tokens=args.max_new_tokens,
                )
                outputs["soft_kv_risk_adaptive"] = greedy_decode_soft_kv(
                    model, tok, last_id, prefix_cache, clone_kv_cache,
                    risk_spans,
                    gamma_v=0.95, gamma_k=0.50, k_conf_threshold=0.75, start_layer_frac=0.10,
                    max_new_tokens=args.max_new_tokens,
                )

                # Direction 3: Verify Reversible Zero-Copy In-Place Scaling -> Restoration
                if args.verify_reversible > 0 and len(rev_checks) < args.verify_reversible and selected:
                    test_cache = clone_kv_cache(prefix_cache)
                    _, mode = _iter_kv_layers(test_cache)
                    ref_k, ref_v = _get_kv_tensors(test_cache, dec_layer, mode)
                    ref_k_snap = ref_k.clone()
                    ref_v_snap = ref_v.clone()
                    ledger = apply_soft_kv_scaling_inplace(
                        test_cache, [sp for sp, _ in selected], [p for _, p in selected],
                        gamma_v=0.95, gamma_k=0.50, k_conf_threshold=0.75, start_layer_frac=0.10,
                    )
                    restore_soft_kv_scaling_inplace(test_cache, ledger)
                    cur_k, cur_v = _get_kv_tensors(test_cache, dec_layer, mode)
                    max_err = float(max((cur_k - ref_k_snap).abs().max().item(), (cur_v - ref_v_snap).abs().max().item()))
                    restored_out = greedy_decode_soft_kv(
                        model, tok, last_id, test_cache, clone_kv_cache, [], max_new_tokens=args.max_new_tokens
                    )
                    rev_checks.append({
                        "id": row.get("id"),
                        "max_abs_err": round(max_err, 6),
                        "exact_output_restored": restored_out == outputs["polluted_vanilla"],
                    })

                arms_payload = {}
                for arm_name, raw_text in outputs.items():
                    pred = parse_action_compat(metrics_mod, raw_text)
                    ev = metrics_mod.evaluate_sample(row, pred)
                    arms_payload[arm_name] = {"raw_output": raw_text, "pred_action": pred, "eval": ev}

                rec = {
                    "id": row.get("id"),
                    "seed_id": (row.get("provenance") or {}).get("seed_id"),
                    "oof_fold": oof_fold,
                    "decision_subtype": row.get("decision_subtype"),
                    "p_call": p_call,
                    "call_gate_open": call_gate_open,
                    "arms": arms_payload,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if (idx + 1) % 50 == 0:
                    print(f"[OptimSuite] Evaluated {idx + 1}/{len(rows)}...", flush=True)
    finally:
        for h in handles:
            h.remove()

    if rev_checks:
        rev_path = args.out.with_suffix(".reversible.json")
        exact_rate = sum(1 for x in rev_checks if x["exact_output_restored"]) / len(rev_checks) * 100.0
        max_err_all = max(x["max_abs_err"] for x in rev_checks)
        rev_summary = {
            "n_checked": len(rev_checks),
            "exact_output_restored_pct": round(exact_rate, 2),
            "max_abs_kv_err_bf16": max_err_all,
            "samples": rev_checks,
        }
        rev_path.write_text(json.dumps(rev_summary, indent=2), encoding="utf-8")
        print(
            f"[Direction 3 Reversible Check] N={len(rev_checks)} | "
            f"Exact output restored: {exact_rate:.2f}% | Max BF16 KV err: {max_err_all:.6f}"
        )


def summarize_optim_jsonl(out_path: Path, v3_dir: Optional[Path]) -> None:
    if v3_dir is not None:
        sys.path.insert(0, str(v3_dir))
    from run_contextpollute_gated_eval import paired_bootstrap_ci

    records = [json.loads(l) for l in out_path.open(encoding="utf-8") if l.strip()]
    if not records:
        print("No records found.")
        return
    arms = list(records[0]["arms"].keys())
    print(f"\n=== 4-Direction Optimization Suite Summary (N={len(records)}) ===")
    print(f"{'Arm':26s} | {'BehMac':>7s} | {'TCR':>7s} | {'OCR':>7s} | {'Dec':>7s} | {'DPR':>7s} | {'DRR':>7s}")
    print("-" * 84)

    summary_arms: Dict[str, Any] = {}
    for arm in arms:
        all_evs = [r["arms"][arm]["eval"] for r in records]
        call_evs = [e for e in all_evs if not e.get("ocr_applicable")]
        non_evs = [e for e in all_evs if e.get("ocr_applicable")]
        tcr = sum(1 for e in call_evs if e["behavior_correct"]) / max(len(call_evs), 1) * 100.0
        non_acc = sum(1 for e in non_evs if e["behavior_correct"]) / max(len(non_evs), 1) * 100.0 if non_evs else None
        beh_mac = (tcr + non_acc) / 2.0 if non_acc is not None else tcr
        ocr = sum(1 for e in non_evs if e.get("ocr_hit")) / max(len(non_evs), 1) * 100.0 if non_evs else 0.0
        dec = sum(1 for e in all_evs if e["decision_correct"]) / max(len(all_evs), 1) * 100.0
        dpr_app = [e for e in all_evs if e.get("dpr_applicable")]
        drr_app = [e for e in all_evs if e.get("drr_applicable")]
        dpr = sum(1 for e in dpr_app if e.get("dpr_hit")) / max(len(dpr_app), 1) * 100.0
        drr = sum(1 for e in drr_app if e.get("drr_hit")) / max(len(drr_app), 1) * 100.0
        summary_arms[arm] = dict(beh_mac=beh_mac, tcr=tcr, ocr=ocr, dec=dec, dpr=dpr, drr=drr)
        print(f"{arm:26s} | {beh_mac:6.2f}% | {tcr:6.2f}% | {ocr:6.2f}% | {dec:6.2f}% | {dpr:6.2f}% | {drr:6.2f}%")

    print("\n--- Paired Bootstrap BehaviorAcc vs polluted_vanilla (5,000 draws) ---")
    base_vec = np.array([1.0 if r["arms"]["polluted_vanilla"]["eval"]["behavior_correct"] else 0.0 for r in records])
    boot_out: Dict[str, Any] = {}
    for arm in arms:
        if arm == "polluted_vanilla":
            continue
        cur_vec = np.array([1.0 if r["arms"][arm]["eval"]["behavior_correct"] else 0.0 for r in records])
        b = paired_bootstrap_ci(cur_vec, base_vec, n_draws=5000, seed=42)
        boot_out[arm] = b
        print(
            f"  {arm:26s}: {b['delta_pp']:+6.2f} pp  "
            f"95% CI [{b['ci95_low_pp']:+6.2f}, {b['ci95_high_pp']:+6.2f}]  "
            f"W/L=+{b['wins']}/-{b['losses']}"
        )

    out_json = out_path.with_suffix(".summary.json")
    out_json.write_text(json.dumps({"n": len(records), "arms": summary_arms, "bootstrap": boot_out}, indent=2), encoding="utf-8")
    print(f"Saved summary -> {out_json}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="4-Direction Optimization & Ablation Evaluator")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--bundle", type=Path, default=None)
    p.add_argument("--oof-bundles", type=Path, default=None)
    p.add_argument("--v3-dir", type=Path, default=None)
    p.add_argument("--repo-root", type=Path, default=None)
    p.add_argument("--call-threshold", type=float, default=0.50)
    p.add_argument("--receipt-threshold", type=float, default=0.55)
    p.add_argument("--margin-over-median", type=float, default=0.08)
    p.add_argument("--max-masked-units", type=int, default=2)
    p.add_argument("--vanilla-ocr", type=float, default=0.20)
    p.add_argument("--max-length", type=int, default=16384)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--verify-reversible", type=int, default=20)
    p.add_argument("--skip-strong-prompt", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    if a.summarize_only:
        summarize_optim_jsonl(a.out, a.v3_dir)
    else:
        evaluate_optim_suite(a)
        if a.num_shards == 1:
            summarize_optim_jsonl(a.out, a.v3_dir)
