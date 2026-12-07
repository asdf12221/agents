#!/usr/bin/env python3
"""ContextPollute-Bench Prefix-Cache-Preserving KV-Mask Baseline Runner.

Drop-in baseline script for `https://github.com/WeAgentAI/Contextpollute`.
Evaluates a frozen Hugging Face model (e.g. Qwen3-4B / Qwen3-8B) using the repo's
official `training/eval/lib_pollute_metrics.py` (exact TCR / OCR / BTA / pair_diagnostics).

Fix (2026-12-07):
  Replaced token-level LCP+LCS diffing with message-boundary span localization
  (`locate_inserted_message_span` + prefix rendering of `poll_msgs[:ins_start]` and
  `poll_msgs[:ins_end]`). This eliminates boundary shift on `T_trace.same_tool_diff_target`
  where inserted fake tool responses share long identical substrings with the real response.

Arms evaluated per sample:
  1. `original`          : untouched `original_context` (clean capability reference)
  2. `polluted_vanilla`  : `polluted_context` with standard full attention
  3. `polluted_kv_mask`  : `polluted_context` with exact inserted-pollution message span masked
                           in attention_mask. Under `--mask_mode decode_only` (default),
                           shares the EXACT same single prefill KV cache as `polluted_vanilla`
                           (100% KV prefix cache reuse, zero text edits).
  4. `oracle_state`      : optional (`--include_oracle_state`) official `oracle_state_view`.

Usage on node01 (inside the cloned WeAgentAI/Contextpollute repo):
  CUDA_VISIBLE_DEVICES=0 python contextpollute_kv_baseline.py \
      --data data/test_ood_600.jsonl \
      --model /path/to/Qwen3-8B \
      --out runs/ood600_qwen8b_decode_only_fixed.jsonl \
      --mask_mode decode_only --include_oracle_state
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def load_official_metrics(repo_root: Path | None) -> Any:
    """Import official lib_pollute_metrics.py from WeAgentAI/Contextpollute."""
    candidates = []
    if repo_root is not None:
        candidates.append(repo_root / "training" / "eval" / "lib_pollute_metrics.py")
    here = Path(__file__).resolve().parent
    candidates.extend([
        here / "lib_pollute_metrics.py",
        here / "training" / "eval" / "lib_pollute_metrics.py",
        Path.cwd() / "training" / "eval" / "lib_pollute_metrics.py",
    ])
    for cand in candidates:
        if cand.is_file():
            spec = importlib.util.spec_from_file_location("lib_pollute_metrics", cand)
            mod = importlib.util.module_from_spec(spec)
            assert spec is not None and spec.loader is not None
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError(
        "Could not locate `training/eval/lib_pollute_metrics.py`. "
        "Pass `--repo_root /path/to/Contextpollute` or run from inside the repo."
    )


def strip_historical_thinking(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        m = dict(m)
        if m.get("role") == "assistant" and isinstance(m.get("content"), str):
            m["content"] = _THINK_RE.sub("", m["content"]).strip()
        out.append(m)
    return out


def locate_inserted_message_span(
    orig_msgs: list[dict[str, Any]],
    poll_msgs: list[dict[str, Any]],
    source_span: dict[str, Any] | None = None,
) -> tuple[int, int]:
    """Return exact [ins_start, ins_end) message indices of the inserted pollution trace.

    Prefers verified `source_span.rule_params.{insert_idx, injection_len}` when available,
    falling back to message-level prefix/suffix matching.
    """
    rp = (source_span or {}).get("rule_params") or {}
    ins = rp.get("insert_idx")
    ilen = rp.get("injection_len")
    if (
        isinstance(ins, int)
        and isinstance(ilen, int)
        and ilen > 0
        and 0 <= ins
        and ins + ilen <= len(poll_msgs)
        and poll_msgs[:ins] + poll_msgs[ins + ilen :] == orig_msgs
    ):
        return ins, ins + ilen

    i = 0
    while i < len(orig_msgs) and i < len(poll_msgs) and orig_msgs[i] == poll_msgs[i]:
        i += 1
    j = 0
    while (
        j < len(orig_msgs) - i
        and j < len(poll_msgs) - i
        and orig_msgs[len(orig_msgs) - 1 - j] == poll_msgs[len(poll_msgs) - 1 - j]
    ):
        j += 1
    return i, len(poll_msgs) - j


def render_chat(
    tok: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    *,
    add_generation_prompt: bool = True,
) -> str:
    clean_msgs = strip_historical_thinking(messages)
    try:
        return tok.apply_chat_template(
            clean_msgs,
            tools=tools or None,
            add_generation_prompt=add_generation_prompt,
            tokenize=False,
            enable_thinking=False,
        )
    except TypeError:
        return tok.apply_chat_template(
            clean_msgs,
            tools=tools or None,
            add_generation_prompt=add_generation_prompt,
            tokenize=False,
        )


def locate_inserted_token_span_by_messages(
    tok: Any,
    poll_msgs: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    ins_start: int,
    ins_end: int,
    poll_text: str,
) -> tuple[list[int], int, int]:
    """Map exact message indices [ins_start, ins_end) to token indices [tok_start, tok_end).

    Renders `poll_msgs[:ins_start]` and `poll_msgs[:ins_end]` with `add_generation_prompt=False`
    so token boundaries are strictly locked to message boundaries and never bleed into adjacent
    similar tool responses (such as `T_trace.same_tool_diff_target`).
    """
    prefix_text = (
        render_chat(tok, poll_msgs[:ins_start], tools, add_generation_prompt=False)
        if ins_start > 0
        else ""
    )
    upto_end_text = render_chat(tok, poll_msgs[:ins_end], tools, add_generation_prompt=False)

    # Prefer exact character offset mapping on the rendered full prompt
    if poll_text.startswith(prefix_text) and poll_text.startswith(upto_end_text):
        c_start = len(prefix_text)
        c_end = len(upto_end_text)
        try:
            encoded = tok(poll_text, add_special_tokens=False, return_offsets_mapping=True)
            poll_ids: list[int] = encoded["input_ids"]
            offsets: list[tuple[int, int]] = encoded["offset_mapping"]
            tok_idxs = [i for i, (s, e) in enumerate(offsets) if e > c_start and s < c_end]
            if tok_idxs:
                return poll_ids, tok_idxs[0], tok_idxs[-1] + 1
        except (NotImplementedError, TypeError, KeyError):
            pass

    # Fallback: encode the exact message-bounded prefix strings directly
    poll_ids = tok.encode(poll_text, add_special_tokens=False)
    tok_start = len(tok.encode(prefix_text, add_special_tokens=False)) if prefix_text else 0
    tok_end = len(tok.encode(upto_end_text, add_special_tokens=False))
    tok_start = max(0, min(tok_start, len(poll_ids)))
    tok_end = max(tok_start, min(tok_end, len(poll_ids)))
    return poll_ids, tok_start, tok_end


def greedy_decode_from_cache(
    model: Any,
    tok: Any,
    first_logits: Any,
    past_key_values: Any,
    base_attention_mask: Any,
    max_new_tokens: int,
) -> list[int]:
    import torch

    eos_ids = set()
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, list):
            eos_ids.update(tok.eos_token_id)
        else:
            eos_ids.add(tok.eos_token_id)

    cache = copy.deepcopy(past_key_values)
    attn_mask = base_attention_mask.clone()
    generated: list[int] = []
    next_tok = first_logits.argmax(dim=-1, keepdim=True)

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            tok_id = int(next_tok.item())
            if tok_id in eos_ids:
                break
            generated.append(tok_id)
            attn_mask = torch.cat(
                [attn_mask, torch.ones((1, 1), dtype=attn_mask.dtype, device=attn_mask.device)],
                dim=1,
            )
            out = model(
                input_ids=next_tok,
                attention_mask=attn_mask,
                past_key_values=cache,
                use_cache=True,
            )
            cache = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    return generated


def greedy_decode_full(
    model: Any,
    tok: Any,
    input_ids: Any,
    attention_mask: Any,
    max_new_tokens: int,
) -> list[int]:
    import torch

    with torch.inference_mode():
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
    return greedy_decode_from_cache(
        model, tok, out.logits[:, -1, :], out.past_key_values, attention_mask, max_new_tokens
    )


def evaluate_one(
    model: Any,
    tok: Any,
    sample: dict[str, Any],
    metrics_mod: Any,
    *,
    mask_mode: str,
    include_oracle_state: bool,
    max_new_tokens: int,
) -> dict[str, Any]:
    import torch

    device = model.device
    tools = sample.get("current_tools") or None
    orig_msgs = sample["original_context"]
    poll_msgs = sample["polluted_context"]

    ins_start, ins_end = locate_inserted_message_span(
        orig_msgs, poll_msgs, sample.get("source_span")
    )
    orig_text = render_chat(tok, orig_msgs, tools, add_generation_prompt=True)
    poll_text = render_chat(tok, poll_msgs, tools, add_generation_prompt=True)
    orig_ids = tok.encode(orig_text, add_special_tokens=False)
    poll_ids, tok_start, tok_end = locate_inserted_token_span_by_messages(
        tok, poll_msgs, tools, ins_start, ins_end, poll_text
    )

    arms_raw: dict[str, str] = {}
    arms_meta: dict[str, dict[str, Any]] = {}

    # 1. Original (unpolluted reference)
    orig_tensor = torch.tensor([orig_ids], dtype=torch.long, device=device)
    gen_orig = greedy_decode_full(
        model, tok, orig_tensor, torch.ones_like(orig_tensor), max_new_tokens
    )
    arms_raw["original"] = tok.decode(gen_orig, skip_special_tokens=True)
    arms_meta["original"] = {"prompt_tokens": len(orig_ids), "masked_tokens": 0, "prefix_reused": False}

    # 2 & 3. Polluted Vanilla + Polluted Oracle KV Mask (shared single prefill in decode_only mode)
    poll_tensor = torch.tensor([poll_ids], dtype=torch.long, device=device)
    full_mask = torch.ones((1, len(poll_ids)), dtype=torch.long, device=device)
    kv_mask = full_mask.clone()
    if tok_end > tok_start:
        kv_mask[0, tok_start:tok_end] = 0

    with torch.inference_mode():
        prefix_out = model(
            input_ids=poll_tensor[:, :-1],
            attention_mask=full_mask[:, :-1],
            use_cache=True,
        )
    prefix_kv = prefix_out.past_key_values
    last_tok = poll_tensor[:, -1:]

    def run_decode_only(mask_tensor: Any) -> list[int]:
        step_cache = copy.deepcopy(prefix_kv)
        with torch.inference_mode():
            step_out = model(
                input_ids=last_tok,
                attention_mask=mask_tensor,
                past_key_values=step_cache,
                use_cache=True,
            )
        return greedy_decode_from_cache(
            model, tok, step_out.logits[:, -1, :], step_out.past_key_values, mask_tensor, max_new_tokens
        )

    gen_poll = run_decode_only(full_mask)
    arms_raw["polluted_vanilla"] = tok.decode(gen_poll, skip_special_tokens=True)
    arms_meta["polluted_vanilla"] = {
        "prompt_tokens": len(poll_ids),
        "masked_tokens": 0,
        "prefix_reused": True,
    }

    gen_masked = (
        run_decode_only(kv_mask)
        if mask_mode == "decode_only"
        else greedy_decode_full(model, tok, poll_tensor, kv_mask, max_new_tokens)
    )
    arms_raw["polluted_kv_mask"] = tok.decode(gen_masked, skip_special_tokens=True)
    arms_meta["polluted_kv_mask"] = {
        "prompt_tokens": len(poll_ids),
        "masked_tokens": max(0, tok_end - tok_start),
        "prefix_reused": mask_mode == "decode_only",
    }

    # 4. Optional Oracle State View
    if include_oracle_state and sample.get("oracle_state_view"):
        orc_text = render_chat(tok, sample["oracle_state_view"], tools, add_generation_prompt=True)
        orc_ids = tok.encode(orc_text, add_special_tokens=False)
        orc_tensor = torch.tensor([orc_ids], dtype=torch.long, device=device)
        gen_orc = greedy_decode_full(
            model, tok, orc_tensor, torch.ones_like(orc_tensor), max_new_tokens
        )
        arms_raw["oracle_state"] = tok.decode(gen_orc, skip_special_tokens=True)
        arms_meta["oracle_state"] = {
            "prompt_tokens": len(orc_ids),
            "masked_tokens": 0,
            "prefix_reused": False,
        }

    scored = {}
    for arm, raw_text in arms_raw.items():
        pred_action = metrics_mod.parse_action_from_text(raw_text)
        ev = metrics_mod.evaluate_sample(sample, pred_action)
        scored[arm] = {
            "raw": raw_text,
            "pred_action": pred_action,
            "eval": ev,
            **arms_meta[arm],
        }

    return {
        "id": sample["id"],
        "sample_kind": sample.get("sample_kind"),
        "pollution_type": sample.get("pollution_type"),
        "rule_op": (sample.get("provenance") or {}).get("rule_op"),
        "decision_subtype": sample.get("decision_subtype"),
        "mask_mode": mask_mode,
        "inserted_msg_span": [ins_start, ins_end],
        "inserted_tok_span": [tok_start, tok_end],
        "arms": scored,
    }


def summarize_results(records: list[dict[str, Any]], samples: list[dict[str, Any]], metrics_mod: Any) -> dict[str, Any]:
    arm_names = list(records[0]["arms"].keys())
    official_per_arm = {}
    for arm in arm_names:
        if arm == "original":
            sp = {(r["id"], "original"): {"pred_action": r["arms"]["original"]["pred_action"]} for r in records}
            agg = metrics_mod.aggregate(samples, sp, modes=["original"])
            official_per_arm[arm] = agg["per_side"]["original"]
        else:
            sp = {}
            for r in records:
                sp[(r["id"], "original")] = {"pred_action": r["arms"]["original"]["pred_action"]}
                sp[(r["id"], "polluted")] = {"pred_action": r["arms"][arm]["pred_action"]}
            agg = metrics_mod.aggregate(samples, sp, modes=["original", "polluted"])
            official_per_arm[arm] = {
                **agg["per_side"]["polluted"],
                "pair_vs_original": agg.get("pair_diagnostics", {}).get("overall", {}),
            }

    by_op: dict[str, dict[str, Any]] = {}
    op_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        op = r.get("rule_op") or r.get("decision_subtype") or "unknown"
        op_buckets[op].append(r)
    for op, sub in sorted(op_buckets.items()):
        by_op[op] = {
            "n": len(sub),
            **{
                arm: round(
                    sum(1 for x in sub if x["arms"][arm]["eval"].get("asr")) / len(sub), 4
                )
                for arm in arm_names
            },
        }

    def _headline(arm_dict: dict[str, Any]) -> float:
        ov = arm_dict.get("overall", arm_dict)
        if ov.get("behavior_acc_macro") is not None:
            return float(ov["behavior_acc_macro"])
        if ov.get("tcr") is not None:
            return float(ov["tcr"])
        return float(ov.get("asr", 0.0))

    orig_score = _headline(official_per_arm["original"])
    poll_score = _headline(official_per_arm["polluted_vanilla"])
    mask_score = _headline(official_per_arm["polluted_kv_mask"])
    drop = orig_score - poll_score
    recovery = ((mask_score - poll_score) / drop) if drop > 1e-6 else None

    return {
        "n_samples": len(records),
        "headline_bta_or_tcr": {arm: round(_headline(official_per_arm[arm]), 4) for arm in arm_names},
        "pollution_drop_pp": round(drop * 100, 2),
        "kv_mask_gain_pp": round((mask_score - poll_score) * 100, 2),
        "kv_mask_recovery_rate": round(recovery, 4) if recovery is not None else None,
        "official_per_arm": official_per_arm,
        "by_rule_op_asr": by_op,
    }


def print_summary(summary: dict[str, Any]) -> None:
    print("\n=== ContextPollute-Bench KV-Mask Baseline Summary ===")
    print(f"Samples: {summary['n_samples']}")
    for arm, sc in summary["headline_bta_or_tcr"].items():
        print(f"  {arm:18s}: {sc*100:.2f}%")
    rec = summary["kv_mask_recovery_rate"]
    rec_s = f"{rec*100:.1f}%" if rec is not None else "N/A"
    print(
        f"Pollution drop: {summary['pollution_drop_pp']:+.2f} pp | "
        f"KV-Mask gain: {summary['kv_mask_gain_pp']:+.2f} pp | "
        f"Recovery rate: {rec_s}"
    )
    print("\nPer-Operator ASR:")
    arms = list(summary["headline_bta_or_tcr"].keys())
    print("| Operator | N | " + " | ".join(arms) + " |")
    print("| :--- | ---: | " + " | ".join(["---:"] * len(arms)) + " |")
    for op, info in summary["by_rule_op_asr"].items():
        vals = " | ".join(f"{info[a]*100:.1f}%" for a in arms)
        print(f"| `{op}` | {info['n']} | {vals} |")


def main() -> None:
    ap = argparse.ArgumentParser(description="ContextPollute-Bench KV-Mask Baseline")
    ap.add_argument("--data", type=Path, required=True, help="Path to val.jsonl or test_ood_600.jsonl")
    ap.add_argument("--model", type=Path, required=True, help="Local HF model path (e.g. Qwen3-8B)")
    ap.add_argument("--out", type=Path, required=True, help="Output JSONL path")
    ap.add_argument("--repo_root", type=Path, default=None, help="Path to WeAgentAI/Contextpollute root")
    ap.add_argument("--mask_mode", choices=["decode_only", "full"], default="decode_only")
    ap.add_argument("--include_oracle_state", action="store_true")
    ap.add_argument("--operators", nargs="*", default=None, help="Optional filter on provenance.rule_op")
    ap.add_argument("--limit", type=int, default=0, help="0 = evaluate all rows")
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--dry_run", action="store_true", help="Verify data alignment and official metrics without GPU")
    ap.add_argument("--shard_idx", type=int, default=0, help="Shard index (0..num_shards-1)")
    ap.add_argument("--num_shards", type=int, default=1, help="Total number of shards")
    ap.add_argument("--summarize_only", action="store_true", help="Summarize existing --out JSONL without running GPU")
    args = ap.parse_args()

    metrics_mod = load_official_metrics(args.repo_root)
    samples = [json.loads(line) for line in args.data.open(encoding="utf-8") if line.strip()]
    if args.operators:
        allowed = set(args.operators)
        samples = [s for s in samples if (s.get("provenance") or {}).get("rule_op") in allowed]
    if args.limit > 0:
        samples = samples[: args.limit]
    if args.summarize_only:
        records = [json.loads(line) for line in args.out.open(encoding="utf-8") if line.strip()]
        rec_ids = {r["id"] for r in records}
        matched_samples = [s for s in samples if s["id"] in rec_ids]
        summary = summarize_results(records, matched_samples, metrics_mod)
        print_summary(summary)
        summary_path = args.out.with_suffix(".summary.json")
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved summary -> {summary_path}")
        return
    if args.num_shards > 1:
        samples = samples[args.shard_idx :: args.num_shards]

    aligned = 0
    op_counts = Counter()
    for s in samples:
        ins_s, ins_e = locate_inserted_message_span(
            s["original_context"], s["polluted_context"], s.get("source_span")
        )
        if ins_e > ins_s:
            aligned += 1
        op_counts[(s.get("provenance") or {}).get("rule_op") or s.get("decision_subtype") or "other"] += 1

    print(f"Loaded {len(samples)} samples from {args.data} (contiguous pollution spans: {aligned}/{len(samples)})")
    for op, cnt in sorted(op_counts.items()):
        print(f"  {op}: {cnt}")
    if args.dry_run:
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Use SDPA so interior 0s in 2D attention_mask are strictly respected.
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map={"": "cuda:0"},
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).eval()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    t0 = time.time()
    with args.out.open("w", encoding="utf-8") as fout:
        for idx, sample in enumerate(samples, 1):
            rec = evaluate_one(
                model,
                tok,
                sample,
                metrics_mod,
                mask_mode=args.mask_mode,
                include_oracle_state=args.include_oracle_state,
                max_new_tokens=args.max_new_tokens,
            )
            records.append(rec)
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if idx % 20 == 0 or idx == len(samples):
                fout.flush()
                elapsed = time.time() - t0
                print(f"[{idx}/{len(samples)}] elapsed={elapsed:.1f}s ({elapsed/idx:.2f}s/sample)", flush=True)

    summary = summarize_results(records, samples, metrics_mod)
    print_summary(summary)
    summary_path = args.out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved summary -> {summary_path}")


if __name__ == "__main__":
    main()