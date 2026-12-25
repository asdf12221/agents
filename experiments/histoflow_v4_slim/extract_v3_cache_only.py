#!/usr/bin/env python3
"""Extract ONLY v3_features_cache_<tag>.npz for any HF model (supports Qwen3, Llama-3.2, Gemma-2)."""
from __future__ import annotations

import argparse
import bisect
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path("/home/jingyue/icml2027/projects/steering-agent")
V3_ABL = ROOT / "experiments" / "contextpollute_detector_v3_ablation"
V3_DG = ROOT / "experiments" / "contextpollute_dual_gate_v3"
for p in (V3_ABL, V3_DG, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_master_ablation as rma
import run_contextpollute_dual_gate_probe as dg


def _msg_text(m: Dict[str, Any]) -> str:
    c = m.get("content")
    if isinstance(c, str):
        txt = c
    elif c is None:
        txt = ""
    else:
        txt = json.dumps(c, ensure_ascii=False)
    tc = m.get("tool_calls")
    if tc:
        txt = (txt + "\n" if txt else "") + json.dumps(tc, ensure_ascii=False)
    return txt


def _gemma_native_spans(
    tok: Any,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]],
    max_length: int = 0,
) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Render per-message turns with Gemma-2 native control tokens and exact token spans."""
    parts: List[str] = []
    if getattr(tok, "bos_token", None):
        parts.append(tok.bos_token)
    msg_char_spans: List[Tuple[int, int]] = []
    cur_len = sum(len(p) for p in parts)
    for m in messages:
        role = str(m.get("role", "user")).lower()
        text = _msg_text(m)
        if role == "assistant":
            block = f"<start_of_turn>model\n{text}<end_of_turn>\n"
        elif role == "system":
            block = f"<start_of_turn>user\n[system] {text}<end_of_turn>\n"
        elif role == "tool":
            name = m.get("name", "tool")
            block = f"<start_of_turn>user\n[tool:{name}] {text}<end_of_turn>\n"
        else:
            block = f"<start_of_turn>user\n{text}<end_of_turn>\n"
        st = cur_len
        parts.append(block)
        cur_len += len(block)
        msg_char_spans.append((st, cur_len))
    parts.append("<start_of_turn>model\n")
    full_text = "".join(parts)

    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    full_ids: List[int] = enc["input_ids"]
    offsets = enc.get("offset_mapping")
    if max_length > 0 and len(full_ids) > max_length:
        full_ids = full_ids[:max_length]
        if offsets is not None:
            offsets = offsets[:max_length]
    if not offsets:
        spans = []
        n = max(1, len(messages))
        for i in range(n):
            a = int(i * len(full_ids) / n)
            b = int((i + 1) * len(full_ids) / n)
            spans.append((a, max(a + 1, b)))
        return full_ids, spans

    end_chars = [e for _, e in offsets]
    spans: List[Tuple[int, int]] = []
    for cs, ce in msg_char_spans:
        ts = bisect.bisect_left(end_chars, cs + 1) if cs < end_chars[-1] else len(full_ids) - 1
        te = bisect.bisect_left(end_chars, ce)
        if te < len(offsets) and offsets[te][0] < ce:
            te += 1
        ts = max(0, min(ts, len(full_ids) - 1))
        te = max(ts + 1, min(te, len(full_ids)))
        spans.append((ts, te))
    return full_ids, spans


_ORIG_SPAN_FN = dg.compute_message_token_spans


def _safe_compute_message_token_spans(
    tok: Any,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]],
    max_length: int = 0,
) -> Tuple[List[int], List[Tuple[int, int]]]:
    try:
        ids, spans = _ORIG_SPAN_FN(tok, messages, tools, max_length=max_length)
        if max_length > 0 and len(ids) > max_length:
            # Truncate cleanly instead of returning all-(0,0) spans
            ids = ids[:max_length]
            spans = [(min(s, max_length - 1), min(max(e, s + 1), max_length)) for s, e in spans]
        return ids, spans
    except Exception:
        return _gemma_native_spans(tok, messages, tools, max_length=max_length)


dg.compute_message_token_spans = _safe_compute_message_token_spans

import gc
import torch
import feature_extractor_v3 as fe3

_ORIG_COMPUTE = fe3.HistoFlowV3FeatureExtractor._compute_raw_signals


def _oom_safe_compute(self, traj, raw_msgs=None, raw_tools=None):
    orig_max = self.max_length
    oom = False
    try:
        res = _ORIG_COMPUTE(self, traj, raw_msgs, raw_tools)
        return res
    except torch.cuda.OutOfMemoryError:
        oom = True
    finally:
        if oom:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    # Retry OUTSIDE except block so traceback frames & GPU tensors are fully released
    self.max_length = max(1024, orig_max // 2)
    try:
        return _ORIG_COMPUTE(self, traj, raw_msgs, raw_tools)
    finally:
        self.max_length = orig_max
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


fe3.HistoFlowV3FeatureExtractor._compute_raw_signals = _oom_safe_compute


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-data", type=Path, required=True)
    ap.add_argument("--test-data", type=Path, required=True)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--v3-dir", type=str, default=str(V3_DG))
    args = ap.parse_args()

    rma.extract_or_load_v3_cache(
        train_path=args.train_data,
        test_path=args.test_data,
        cache_path=args.cache,
        backend="hf_attn_dynamics",
        model_path=args.model,
        v3_dir=args.v3_dir,
        max_length=args.max_length,
        seed=args.seed,
    )
    print(f"DONE_CACHE: {args.cache}")


if __name__ == "__main__":
    main()
