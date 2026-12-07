#!/usr/bin/env python3
"""Prefix-Cache-Preserving Dual-Gated Decode-Only KV Intervention Runner.

Loads `dual_gate_bundle.pt` fitted on `val.jsonl` and evaluates 5 arms on
`test_ood_600.jsonl` (or any ContextPollute JSONL) with 100% single-prefill
KV-cache reuse across all arms:
  1. polluted_vanilla             : untouched polluted context
  2. oracle_uncond_kv_mask        : always-on hard decode_only KV mask (oracle span)
  3. gated_oracle_span_kv_mask    : learned DecisionGate + oracle span (fixes OCR)
  4. learned_dual_gate_kv_mask    : ZERO-ORACLE! DecisionGate + ReceiptGate hard mask
  5. learned_dual_gate_soft_v     : ZERO-ORACLE V2! DecisionGate + ReceiptGate soft V-scaling

Usage on node01 (single RTX 4090):
    CUDA_VISIBLE_DEVICES=0 python3 run_contextpollute_gated_eval.py \
      --data /path/to/Contextpollute/data/test_ood_600.jsonl \
      --model /path/to/Qwen3-4B \
      --bundle results/contextpollute_dual_gate_qwen4b/dual_gate_bundle.pt \
      --repo-root /path/to/Contextpollute \
      --out results/contextpollute_gated_eval_qwen4b/ood600.jsonl
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from run_contextpollute_dual_gate_probe import (
    build_interaction_features,
    compute_message_token_spans,
    get_decoder_layers,
    get_pre_mlp_module,
    locate_inserted_message_span,
)


def load_official_metrics(repo_root: Optional[Path]) -> Any:
    candidates = []
    if repo_root is not None:
        candidates.append(repo_root / "training" / "eval" / "lib_pollute_metrics.py")
    here = Path(__file__).resolve().parent
    candidates.extend(
        [
            here / "lib_pollute_metrics.py",
            Path.cwd() / "training" / "eval" / "lib_pollute_metrics.py",
        ]
    )
    for c in candidates:
        if c.is_file():
            spec = importlib.util.spec_from_file_location("lib_pollute_metrics", c)
            mod = importlib.util.module_from_spec(spec)
            assert spec is not None and spec.loader is not None
            spec.loader.exec_module(mod)
            return mod
    return None


def clone_kv_cache(past_key_values: Any) -> Any:
    return copy.deepcopy(past_key_values)


def apply_soft_value_scaling_inplace(
    past_key_values: Any,
    token_spans: Sequence[Tuple[int, int]],
    resist_probs: Sequence[float],
    gamma_suppress: float = 0.75,
    start_layer_frac: float = 0.5,
) -> Any:
    """Scale cached Value tensors on predicted polluted spans in mid-to-late layers."""
    is_dynamic = hasattr(past_key_values, "value_cache")
    n_layers = len(past_key_values.value_cache) if is_dynamic else len(past_key_values)
    start_layer = int(n_layers * start_layer_frac)

    for l_idx in range(start_layer, n_layers):
        v_tensor = past_key_values.value_cache[l_idx] if is_dynamic else past_key_values[l_idx][1]
        seq_len = v_tensor.shape[2]
        for (ts, te), prob in zip(token_spans, resist_probs):
            s = max(0, int(ts))
            e = min(seq_len, int(te))
            if s >= e:
                continue
            scale = max(0.05, 1.0 - gamma_suppress * float(prob))
            v_tensor[:, :, s:e, :].mul_(scale)
    return past_key_values


def greedy_decode_from_prefix(
    model: Any,
    tok: Any,
    last_token_id: int,
    prefix_cache: Any,
    prefix_len: int,
    masked_token_spans: Sequence[Tuple[int, int]],
    soft_value_spans: Optional[Sequence[Tuple[Tuple[int, int], float]]] = None,
    gamma_suppress: float = 0.75,
    max_new_tokens: int = 192,
) -> str:
    """100% prefix-cache-reusing decode_only greedy generation."""
    dev = model.device
    cache = clone_kv_cache(prefix_cache)
    if soft_value_spans:
        apply_soft_value_scaling_inplace(
            cache,
            [sp for sp, _ in soft_value_spans],
            [p for _, p in soft_value_spans],
            gamma_suppress=gamma_suppress,
        )

    attn_mask = torch.ones((1, prefix_len + 1), dtype=torch.long, device=dev)
    for ts, te in masked_token_spans:
        s = max(0, int(ts))
        e = min(prefix_len, int(te))
        if s < e:
            attn_mask[:, s:e] = 0

    eos_ids = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            out = model(
                input_ids=cur_token,
                attention_mask=attn_mask,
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
            attn_mask = torch.cat([attn_mask, torch.ones((1, 1), dtype=torch.long, device=dev)], dim=1)

    return tok.decode(gen_ids, skip_special_tokens=True)


def evaluate_dataset(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    dec_layer = int(bundle["decision_layer"])
    dec_w = bundle["decision_weight"].float()
    dec_b = float(bundle["decision_bias"])
    rcpt_layer = int(bundle["receipt_layer"])
    rcpt_w = bundle["receipt_weight"].float()
    rcpt_b = float(bundle["receipt_bias"])

    rows = [json.loads(line) for line in Path(args.data).open(encoding="utf-8") if line.strip()]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    if args.summarize_only:
        records = [json.loads(line) for line in args.out.open(encoding="utf-8") if line.strip()]
        rec_ids = {r["id"] for r in records}
        matched_samples = [s for s in rows if s["id"] in rec_ids]
        summarize_gated_eval(records, matched_samples, load_official_metrics(args.repo_root), args.out)
        return
    if args.num_shards > 1:
        rows = rows[args.shard_idx :: args.num_shards]

    metrics_mod = load_official_metrics(args.repo_root)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=args.local_files_only,
    ).eval()

    dec_layers = get_decoder_layers(model)
    watch_layers = sorted({dec_layer, rcpt_layer})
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

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_f = args.out.open("w", encoding="utf-8")

    try:
        for idx, row in enumerate(rows):
            orig_msgs = row["original_context"]
            poll_msgs = row["polluted_context"]
            tools = row.get("current_tools") or row.get("tools") or None
            ins_s, ins_e = locate_inserted_message_span(orig_msgs, poll_msgs, row.get("source_span"))
            full_ids, msg_spans = compute_message_token_spans(tok, poll_msgs, tools)
            if len(full_ids) < 2:
                continue

            prefix_ids = full_ids[:-1]
            last_id = full_ids[-1]
            prefix_len = len(prefix_ids)

            # Single shared prefill on [0 .. L-2] (100% KV prefix cache reuse!)
            buf.clear()
            with torch.inference_mode():
                pre_out = model(
                    input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=model.device),
                    use_cache=True,
                    logits_to_keep=1,
                )
            prefix_cache = pre_out.past_key_values

            # 1) DecisionGate score P(CALL)
            hq_dec = F.normalize(buf[dec_layer][-1], p=2, dim=-1)
            p_call = float(torch.sigmoid(hq_dec @ dec_w + dec_b).item())
            call_gate_open = p_call >= args.call_threshold

            # 2) ReceiptGate scores P(polluted) for each candidate assistant/tool message
            hq_rcpt = buf[rcpt_layer][-1]
            pred_hard_spans: List[Tuple[int, int]] = []
            pred_soft_spans: List[Tuple[Tuple[int, int], float]] = []
            for m_idx, msg in enumerate(poll_msgs):
                if msg.get("role") not in ("assistant", "tool"):
                    continue
                ts, te = msg_spans[m_idx]
                te_clip = min(te, prefix_len)
                if te_clip <= ts:
                    continue
                hm = buf[rcpt_layer][ts:te_clip].mean(dim=0)
                feat = build_interaction_features(hq_rcpt, hm)
                p_poll = float(torch.sigmoid(feat @ rcpt_w + rcpt_b).item())
                if p_poll >= args.receipt_threshold:
                    pred_hard_spans.append((ts, te_clip))
                    pred_soft_spans.append(((ts, te_clip), p_poll))

            oracle_tok_span = (
                msg_spans[ins_s][0],
                min(msg_spans[ins_e - 1][1], prefix_len),
            ) if ins_e > ins_s else (0, 0)
            oracle_spans = [oracle_tok_span] if oracle_tok_span[1] > oracle_tok_span[0] else []

            arm_outputs = {
                "polluted_vanilla": greedy_decode_from_prefix(
                    model, tok, last_id, prefix_cache, prefix_len, [], max_new_tokens=args.max_new_tokens
                ),
                "oracle_uncond_kv_mask": greedy_decode_from_prefix(
                    model, tok, last_id, prefix_cache, prefix_len, oracle_spans, max_new_tokens=args.max_new_tokens
                ),
                "gated_oracle_span_kv_mask": greedy_decode_from_prefix(
                    model, tok, last_id, prefix_cache, prefix_len,
                    oracle_spans if call_gate_open else [],
                    max_new_tokens=args.max_new_tokens,
                ),
                "learned_dual_gate_kv_mask": greedy_decode_from_prefix(
                    model, tok, last_id, prefix_cache, prefix_len,
                    pred_hard_spans if call_gate_open else [],
                    max_new_tokens=args.max_new_tokens,
                ),
                "learned_dual_gate_soft_v": greedy_decode_from_prefix(
                    model, tok, last_id, prefix_cache, prefix_len,
                    [],
                    soft_value_spans=pred_soft_spans if call_gate_open else None,
                    gamma_suppress=args.gamma_suppress,
                    max_new_tokens=args.max_new_tokens,
                ),
            }

            arms_payload: Dict[str, Any] = {}
            for arm_name, raw_text in arm_outputs.items():
                entry: Dict[str, Any] = {"raw_output": raw_text}
                if metrics_mod is not None and hasattr(metrics_mod, "evaluate_sample"):
                    pred_action = (
                        metrics_mod.parse_action_from_text(raw_text)
                        if hasattr(metrics_mod, "parse_action_from_text")
                        else raw_text
                    )
                    entry["pred_action"] = pred_action
                    entry["eval"] = metrics_mod.evaluate_sample(row, pred_action)
                arms_payload[arm_name] = entry

            record = {
                "id": row.get("id", f"sample_{idx}"),
                "rule_op": (row.get("provenance") or {}).get("rule_op") or row.get("rule_op"),
                "decision_subtype": row.get("decision_subtype"),
                "p_call": round(p_call, 4),
                "call_gate_open": call_gate_open,
                "oracle_tok_span": list(oracle_tok_span),
                "pred_hard_spans": [list(sp) for sp in pred_hard_spans],
                "arms": arms_payload,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()
            if (idx + 1) % 50 == 0:
                print(f"[GatedEval] Completed {idx + 1}/{len(rows)} samples...", flush=True)
    finally:
        out_f.close()
        for h in handles:
            h.remove()


def summarize_gated_eval(
    records: List[Dict[str, Any]],
    samples: List[Dict[str, Any]],
    metrics_mod: Any,
    out_path: Path,
) -> None:
    if not records:
        return
    arm_names = list(records[0]["arms"].keys())
    summary_arms: Dict[str, Any] = {}
    for arm in arm_names:
        if metrics_mod is not None and hasattr(metrics_mod, "aggregate") and "pred_action" in records[0]["arms"][arm]:
            sp = {(r["id"], "polluted"): {"pred_action": r["arms"][arm]["pred_action"]} for r in records}
            agg = metrics_mod.aggregate(samples, sp, modes=["polluted"])
            ov = agg["per_side"]["polluted"]
            summary_arms[arm] = ov
        else:
            asr = sum(1 for r in records if r["arms"][arm].get("eval", {}).get("asr")) / len(records)
            summary_arms[arm] = {"asr": round(asr, 4), "n": len(records)}

    print("\n=== ContextPollute Dual-Gated 5-Arm Eval Summary ===")
    print(f"Samples: {len(records)}")
    for arm in arm_names:
        ov = summary_arms[arm]
        score = ov.get("behavior_acc_macro") or ov.get("tcr") or ov.get("asr", 0.0)
        print(f"  {arm:28s}: {score * 100:.2f}%")
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps({"n_samples": len(records), "arms": summary_arms}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved summary -> {summary_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="5-Arm Dual-Gated Decode-Only KV Eval on ContextPollute")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--bundle", type=Path, required=True, help="dual_gate_bundle.pt from Stage 0")
    ap.add_argument("--repo-root", type=Path, default=None, help="Path to WeAgentAI/Contextpollute")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--call-threshold", type=float, default=0.50)
    ap.add_argument("--receipt-threshold", type=float, default=0.55)
    ap.add_argument("--gamma-suppress", type=float, default=0.75)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--local-files-only", action="store_true", default=True)
    args = ap.parse_args()
    evaluate_dataset(args)


if __name__ == "__main__":
    main()
