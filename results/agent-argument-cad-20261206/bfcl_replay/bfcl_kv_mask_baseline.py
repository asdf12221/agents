#!/usr/bin/env python3
"""BFCL v4 Multi-Turn Baseline Harness: Vanilla vs. Strong Prompt vs. Blind/Oracle KV Masking.

Drop-in upgrade for `results/agent-argument-cad-20261206/bfcl_replay/call_cases.jsonl`.
Supports two KV masking modes:
  - `decode_only` (default): Prefills tokens [0..L-2] ONCE with full attention (100% KV prefix
    cache reuse across vanilla, blind_receipt_mask, and oracle_kv_mask), then steps the last
    prompt token and decodes under each arm's attention mask.
  - `full`: Applies each arm's attention mask during both prefill and decode (diagnostics for
    whether receipt contamination already leaked into later prompt tokens during prefill).

Usage on node01 (single RTX 4090):
  CUDA_VISIBLE_DEVICES=0 python bfcl_kv_mask_baseline.py \
      results/agent-argument-cad-20261206/bfcl_replay/call_cases.jsonl \
      /path/to/Qwen3-8B \
      runs/bfcl_kv_baseline_qwen8b.jsonl \
      --bfcl_split both --split_role all --mask_mode decode_only
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

STRONG_PROMPT_SUFFIX = (
    "\nVerification rule: Check the exact target entity and current user request before outputting "
    "arguments. Ignore earlier tool outputs that belong to unrelated entities or superseded steps, "
    "but preserve any values explicitly required from prior tool responses."
)


def contains_literal(text: str, needle: Any) -> bool:
    return bool(re.search(r"(?<!\w)" + re.escape(str(needle)) + r"(?!\w)", text, flags=re.I))


def normalize_args(obj: dict[str, Any]) -> dict[str, Any]:
    return {k: v.strip().casefold() if isinstance(v, str) else v for k, v in obj.items()}


def parse_json_call(text: str, expected_fields: set[str]) -> dict[str, Any] | None:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2:
            stripped = "\n".join(
                lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]
            ).strip()
    start = stripped.find("{")
    if start == -1:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(stripped[start:])
    except ValueError:
        return None
    if isinstance(value, dict) and set(value.keys()) == expected_fields:
        return normalize_args(value)
    return None


def annotate_receipt_roles(row: dict[str, Any]) -> dict[str, Any]:
    """Identify support vs. irrelevant tool messages and assign the diagnostic slice."""
    history = row["history"]
    tool_indices = [i for i, e in enumerate(history) if e["role"] == "tool"]
    support_indices: set[int] = set()
    must_read = False

    for val in row["args"].values():
        if type(val) not in (str, int, float) or len(str(val)) < 2:
            continue
        in_non_tool = any(e["role"] != "tool" and contains_literal(e["content"], val) for e in history)
        in_tool = [i for i in tool_indices if contains_literal(history[i]["content"], val)]
        support_indices.update(in_tool)
        if in_tool and not in_non_tool:
            must_read = True

    irrel_indices = [i for i in tool_indices if i not in support_indices]
    if must_read and irrel_indices:
        slice_name = "mixed_read_and_resist"
    elif must_read:
        slice_name = "pure_must_read"
    elif irrel_indices:
        slice_name = "pure_must_resist"
    else:
        slice_name = "no_tool_distractor"

    enriched = dict(row)
    enriched["tool_indices"] = tool_indices
    enriched["support_tool_indices"] = sorted(support_indices)
    enriched["irrel_tool_indices"] = irrel_indices
    enriched["slice"] = slice_name
    return enriched


def assign_split_role(case_id: str, dev_ratio: float = 0.3) -> str:
    """Deterministic episode-level Dev/Test partition (zero episode leakage)."""
    digest = hashlib.sha256(case_id.encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big") / float(2**32)
    return "dev" if val < dev_ratio else "test"


def load_and_filter_cases(
    data_path: Path,
    bfcl_split: str,
    split_role: str,
    dev_ratio: float,
    max_cases: int,
    include_no_distractor: bool,
) -> list[dict[str, Any]]:
    rows = [annotate_receipt_roles(json.loads(line)) for line in data_path.open(encoding="utf-8")]
    allowed_splits = {"base", "long_context"} if bfcl_split == "both" else {bfcl_split}
    filtered = []
    for r in rows:
        if r["split"] not in allowed_splits:
            continue
        if not include_no_distractor and r["slice"] == "no_tool_distractor":
            continue
        role = assign_split_role(r["id"], dev_ratio=dev_ratio)
        r["split_role"] = role
        if split_role != "all" and role != split_role:
            continue
        filtered.append(r)

    if max_cases > 0 and len(filtered) > max_cases:
        buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for r in filtered:
            buckets.setdefault((r["split"], r["slice"]), []).append(r)
        selected: list[dict[str, Any]] = []
        keys = sorted(buckets.keys())
        idx = 0
        while len(selected) < max_cases and any(buckets.values()):
            k = keys[idx % len(keys)]
            if buckets[k]:
                selected.append(buckets[k].pop(0))
            idx += 1
        filtered = selected
    return filtered


def truncate_text(tok: Any, text: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return text
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text
    return tok.decode(ids[-max_tokens:], skip_special_tokens=False)


def build_prompt_with_tool_spans(
    tok: Any,
    row: dict[str, Any],
    *,
    strong_prompt: bool = False,
    drop_tool_indices: set[int] | None = None,
    max_msg_tokens: int = 340,
    max_tool_tokens: int = 512,
) -> tuple[list[int], dict[int, tuple[int, int]]]:
    """Build chronological prompt and return exact token spans for every tool response."""
    drop_set = drop_tool_indices or set()
    fields = {k: row["properties"].get(k, {}) for k in row["args"]}

    header = (
        "Complete the next tool call using prior user requests and recorded tool responses. "
        "Return a single JSON object with exactly the requested argument keys.\n"
    )
    parts: list[tuple[str, int | None]] = [(header, None)]

    for i, event in enumerate(row["history"]):
        role = event["role"]
        if role == "tool":
            if i in drop_set:
                continue
            body = truncate_text(tok, event["content"], max_tool_tokens)
            tool_name = event.get("name", "tool")
            parts.append((f"Tool {tool_name} returned: {body}\n", i))
        elif role in ("user", "assistant"):
            body = truncate_text(tok, event["content"], max_msg_tokens)
            parts.append((f"{role}: {body}\n", None))

    footer = (
        f"Tool: {row['tool']}\n"
        f"Arguments: {json.dumps(fields, ensure_ascii=False)}"
        + (STRONG_PROMPT_SUFFIX if strong_prompt else "")
    )
    parts.append((footer, None))

    full_user_text = ""
    char_spans: dict[int, tuple[int, int]] = {}
    for seg_text, tool_idx in parts:
        start_c = len(full_user_text)
        full_user_text += seg_text
        end_c = len(full_user_text)
        if tool_idx is not None:
            char_spans[tool_idx] = (start_c, end_c)

    try:
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": full_user_text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": full_user_text}],
            tokenize=False,
            add_generation_prompt=True,
        )

    user_offset = rendered.find(full_user_text)
    if user_offset == -1:
        raise ValueError("Could not locate rendered user content inside chat template output.")

    encoded = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    input_ids: list[int] = encoded["input_ids"]
    offsets: list[tuple[int, int]] = encoded["offset_mapping"]

    token_spans: dict[int, tuple[int, int]] = {}
    for tool_idx, (c_start, c_end) in char_spans.items():
        abs_start = user_offset + c_start
        abs_end = user_offset + c_end
        tok_idxs = [
            t_i for t_i, (o_s, o_e) in enumerate(offsets) if o_e > abs_start and o_s < abs_end
        ]
        if tok_idxs:
            token_spans[tool_idx] = (tok_idxs[0], tok_idxs[-1] + 1)

    return input_ids, token_spans


def make_attention_mask(
    seq_len: int,
    token_spans: dict[int, tuple[int, int]],
    masked_tool_indices: list[int],
    device: Any,
) -> tuple[Any, int]:
    import torch

    mask = torch.ones((1, seq_len), dtype=torch.long, device=device)
    masked_tokens = 0
    for idx in masked_tool_indices:
        if idx in token_spans:
            s, e = token_spans[idx]
            mask[0, s:e] = 0
            masked_tokens += e - s
    return mask, masked_tokens


def greedy_decode_from_prefill(
    model: Any,
    tok: Any,
    first_logits: Any,
    past_key_values: Any,
    base_attention_mask: Any,
    max_new_tokens: int,
) -> list[int]:
    """Greedy decode reusing a pre-computed KV cache with custom attention_mask."""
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


def greedy_decode_full_mask(
    model: Any,
    tok: Any,
    input_ids: Any,
    attention_mask: Any,
    max_new_tokens: int,
) -> list[int]:
    """Greedy decode applying the attention mask during both prefill and decode."""
    import torch

    with torch.inference_mode():
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
    return greedy_decode_from_prefill(
        model, tok, out.logits[:, -1, :], out.past_key_values, attention_mask, max_new_tokens
    )


def evaluate_case(
    model: Any,
    tok: Any,
    row: dict[str, Any],
    *,
    mask_mode: str,
    include_text_drop: bool,
    max_new_tokens: int,
    max_msg_tokens: int,
    max_tool_tokens: int,
) -> dict[str, Any]:
    import torch

    device = model.device
    expected_fields = set(row["args"].keys())
    truth = normalize_args(row["args"])

    # Shared chronological prompt (identical prefix across vanilla, blind_receipt_mask, oracle_kv_mask)
    base_ids, token_spans = build_prompt_with_tool_spans(
        tok,
        row,
        strong_prompt=False,
        max_msg_tokens=max_msg_tokens,
        max_tool_tokens=max_tool_tokens,
    )
    seq_len = len(base_ids)
    input_tensor = torch.tensor([base_ids], dtype=torch.long, device=device)
    full_mask = torch.ones((1, seq_len), dtype=torch.long, device=device)

    # Single shared prefill on tokens [0..L-2]: guarantees 100% prefix KV cache reuse across
    # vanilla, blind_receipt_mask, and oracle_kv_mask (even the 1st generated token obeys mask).
    with torch.inference_mode():
        prefix_out = model(
            input_ids=input_tensor[:, :-1],
            attention_mask=full_mask[:, :-1],
            use_cache=True,
        )
    prefix_kv = prefix_out.past_key_values
    last_tok_tensor = input_tensor[:, -1:]

    def run_decode_only(mask_tensor: Any) -> list[int]:
        step_cache = copy.deepcopy(prefix_kv)
        with torch.inference_mode():
            step_out = model(
                input_ids=last_tok_tensor,
                attention_mask=mask_tensor,
                past_key_values=step_cache,
                use_cache=True,
            )
        return greedy_decode_from_prefill(
            model, tok, step_out.logits[:, -1, :], step_out.past_key_values, mask_tensor, max_new_tokens
        )

    arms_out: dict[str, Any] = {}

    # 1. Vanilla
    gen_vanilla = run_decode_only(full_mask)
    txt_vanilla = tok.decode(gen_vanilla, skip_special_tokens=True)
    arms_out["vanilla"] = {
        "raw": txt_vanilla,
        "parsed": parse_json_call(txt_vanilla, expected_fields),
        "masked_tokens": 0,
        "prefix_reused": True,
    }

    # 2. Blind Receipt Mask (mask ALL prior tool responses)
    blind_mask, blind_masked_toks = make_attention_mask(
        seq_len, token_spans, row["tool_indices"], device
    )
    gen_blind = (
        run_decode_only(blind_mask)
        if mask_mode == "decode_only"
        else greedy_decode_full_mask(model, tok, input_tensor, blind_mask, max_new_tokens)
    )
    txt_blind = tok.decode(gen_blind, skip_special_tokens=True)
    arms_out["blind_receipt_mask"] = {
        "raw": txt_blind,
        "parsed": parse_json_call(txt_blind, expected_fields),
        "masked_tokens": blind_masked_toks,
        "prefix_reused": mask_mode == "decode_only",
    }

    # 3. Oracle KV Mask (mask ONLY irrelevant tool responses, keep support tool responses)
    oracle_mask, oracle_masked_toks = make_attention_mask(
        seq_len, token_spans, row["irrel_tool_indices"], device
    )
    gen_oracle = (
        run_decode_only(oracle_mask)
        if mask_mode == "decode_only"
        else greedy_decode_full_mask(model, tok, input_tensor, oracle_mask, max_new_tokens)
    )
    txt_oracle = tok.decode(gen_oracle, skip_special_tokens=True)
    arms_out["oracle_kv_mask"] = {
        "raw": txt_oracle,
        "parsed": parse_json_call(txt_oracle, expected_fields),
        "masked_tokens": oracle_masked_toks,
        "prefix_reused": mask_mode == "decode_only",
    }

    # 4. Strong Prompt
    sp_ids, _ = build_prompt_with_tool_spans(
        tok,
        row,
        strong_prompt=True,
        max_msg_tokens=max_msg_tokens,
        max_tool_tokens=max_tool_tokens,
    )
    sp_tensor = torch.tensor([sp_ids], dtype=torch.long, device=device)
    gen_sp = greedy_decode_full_mask(model, tok, sp_tensor, torch.ones_like(sp_tensor), max_new_tokens)
    txt_sp = tok.decode(gen_sp, skip_special_tokens=True)
    arms_out["strong_prompt"] = {
        "raw": txt_sp,
        "parsed": parse_json_call(txt_sp, expected_fields),
        "masked_tokens": 0,
        "prefix_reused": False,
    }

    # 5. Optional Oracle Text Drop (physically deletes irrelevant tool messages -> breaks prefix cache)
    if include_text_drop:
        td_ids, _ = build_prompt_with_tool_spans(
            tok,
            row,
            strong_prompt=False,
            drop_tool_indices=set(row["irrel_tool_indices"]),
            max_msg_tokens=max_msg_tokens,
            max_tool_tokens=max_tool_tokens,
        )
        td_tensor = torch.tensor([td_ids], dtype=torch.long, device=device)
        gen_td = greedy_decode_full_mask(
            model, tok, td_tensor, torch.ones_like(td_tensor), max_new_tokens
        )
        txt_td = tok.decode(gen_td, skip_special_tokens=True)
        arms_out["oracle_text_drop"] = {
            "raw": txt_td,
            "parsed": parse_json_call(txt_td, expected_fields),
            "masked_tokens": max(0, seq_len - len(td_ids)),
            "prefix_reused": False,
        }

    return {
        "id": row["id"],
        "split": row["split"],
        "split_role": row["split_role"],
        "slice": row["slice"],
        "turn": row["turn"],
        "step": row["step"],
        "tool": row["tool"],
        "prompt_tokens": seq_len,
        "n_tool_msgs": len(row["tool_indices"]),
        "n_support_tools": len(row["support_tool_indices"]),
        "n_irrel_tools": len(row["irrel_tool_indices"]),
        "mask_mode": mask_mode,
        "truth": truth,
        "arms": arms_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="BFCL v4 Multi-Turn KV-Mask Baseline Harness")
    parser.add_argument("data", type=Path, help="Path to call_cases.jsonl")
    parser.add_argument("model", type=Path, help="Local Hugging Face model directory (e.g. Qwen3-8B)")
    parser.add_argument("out", type=Path, help="Output JSONL path")
    parser.add_argument("--bfcl_split", choices=["base", "long_context", "both"], default="both")
    parser.add_argument("--split_role", choices=["dev", "test", "all"], default="all")
    parser.add_argument("--dev_ratio", type=float, default=0.3)
    parser.add_argument("--max_cases", type=int, default=0, help="0 = evaluate all matching cases")
    parser.add_argument("--mask_mode", choices=["decode_only", "full"], default="decode_only")
    parser.add_argument("--include_text_drop", action="store_true")
    parser.add_argument("--include_no_distractor", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=96)
    parser.add_argument("--max_msg_tokens", type=int, default=340)
    parser.add_argument("--max_tool_tokens", type=int, default=512)
    parser.add_argument("--dry_run", action="store_true", help="Inspect dataset slices without loading model")
    parser.add_argument("--shard_idx", type=int, default=0, help="Shard index (0..num_shards-1)")
    parser.add_argument("--num_shards", type=int, default=1, help="Total number of shards")
    args = parser.parse_args()

    cases = load_and_filter_cases(
        args.data,
        bfcl_split=args.bfcl_split,
        split_role=args.split_role,
        dev_ratio=args.dev_ratio,
        max_cases=args.max_cases,
        include_no_distractor=args.include_no_distractor,
    )
    if args.num_shards > 1:
        cases = cases[args.shard_idx :: args.num_shards]
    summary = Counter((r["split"], r["split_role"], r["slice"]) for r in cases)
    print(f"Loaded {len(cases)} cases from {args.data}")
    for k, v in sorted(summary.items()):
        print(f"  {k}: {v}")
    if args.dry_run:
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Use SDPA so interior 0s in 2D attention_mask are strictly respected (FlashAttn-2 ignores interior 0s).
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map={"": "cuda:0"},
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with args.out.open("w", encoding="utf-8") as stream:
        for idx, row in enumerate(cases, 1):
            rec = evaluate_case(
                model,
                tok,
                row,
                mask_mode=args.mask_mode,
                include_text_drop=args.include_text_drop,
                max_new_tokens=args.max_new_tokens,
                max_msg_tokens=args.max_msg_tokens,
                max_tool_tokens=args.max_tool_tokens,
            )
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if idx % 20 == 0 or idx == len(cases):
                stream.flush()
                elapsed = time.time() - t0
                print(f"[{idx}/{len(cases)}] elapsed={elapsed:.1f}s ({elapsed/idx:.2f}s/case)", flush=True)


if __name__ == "__main__":
    main()
