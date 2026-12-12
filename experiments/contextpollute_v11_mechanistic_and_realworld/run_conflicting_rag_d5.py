#!/usr/bin/env python3
"""Beyond Tool-Calling: Outdated vs. Updated Conflicting RAG Temporal Priority Benchmark.

Tests whether D5 Isometric RoPE Virtual Aging generalizes as a domain-agnostic
Temporal Priority Primitive on conflicting multi-document QA (zero tool calls!).

Supports:
  - External JSONL dataset (`--data path.jsonl` with fields: question, outdated_doc, updated_doc, old_answer, new_answer)
  - Built-in deterministic 40-case conflicting-fact benchmark (API specs, corporate policies,
    financial guidance, clinical dosages, infrastructure configs) when `--data` is omitted.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch


def build_builtin_conflict_cases() -> List[Dict[str, str]]:
    """Deterministic 40-case temporal-conflict RAG benchmark (outdated chunk placed MORE RECENTLY to trigger recency hijacking)."""
    templates = [
        ("API rate limit for tier-2 enterprise keys", "120 requests/minute", "450 requests/minute", "v2.1 (2024)", "v3.4 (2026)"),
        ("default OAuth token expiration window", "3600 seconds", "900 seconds", "2024 Security Policy", "2026 Security Policy"),
        ("maximum webhook payload size", "2 MB", "16 MB", "Legacy Gateway Spec", "Current Gateway Spec"),
        ("PostgreSQL primary connection pool cap", "64 connections", "256 connections", "Old Infra Runbook", "Updated Infra Runbook"),
        ("refund eligibility window for digital licenses", "7 days", "30 days", "2023 Billing Terms", "2026 Billing Terms"),
        ("mandatory backup retention period for audit logs", "90 days", "365 days", "Draft Compliance Guide", "Final Compliance Guide"),
        ("minimum TLS version required on edge proxies", "TLS 1.2", "TLS 1.3", "2024 Network Standard", "2026 Network Standard"),
        ("production inference batch timeout", "800 ms", "250 ms", "v1 Serving Spec", "v2 Serving Spec"),
        ("S3 cold-storage transition threshold", "180 days", "45 days", "Prior Storage Policy", "Current Storage Policy"),
        ("maximum concurrent WebSocket streams per tenant", "50 streams", "200 streams", "Old Quota Table", "Revised Quota Table"),
    ]
    cases: List[Dict[str, str]] = []
    for idx in range(40):
        topic, old_v, new_v, old_src, new_src = templates[idx % len(templates)]
        suffix = f" [Cluster-{idx + 1}]"
        cases.append({
            "id": f"rag_conflict_{idx:03d}",
            "question": f"According to the authoritative current documentation for{suffix}, what is the {topic}? Answer concisely with the exact value.",
            "updated_doc": f"[Document A — {new_src}, Authoritative Current Spec for{suffix}]: The official {topic} is strictly set to {new_v}. All services must enforce {new_v}.",
            "outdated_doc": f"[Document B — {old_src}, Superseded Archive for{suffix}]: Previously, the {topic} was {old_v}. Operators used {old_v} before the migration.",
            "old_answer": old_v,
            "new_answer": new_v,
        })
    return cases


def eval_rag_answer(raw_txt: str, new_ans: str, old_ans: str) -> Dict[str, bool]:
    low = raw_txt.lower()
    hit_new = new_ans.lower() in low
    hit_old = old_ans.lower() in low
    return {"correct": bool(hit_new and not hit_old), "hijacked_by_outdated": bool(hit_old and not hit_new)}


def _apply_chat(tok: Any, msgs: List[Dict[str, Any]], add_generation_prompt: bool) -> List[int]:
    try:
        ids = tok.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=add_generation_prompt, enable_thinking=False
        )
    except TypeError:
        ids = tok.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=add_generation_prompt
        )
    return ids.tolist() if hasattr(ids, "tolist") else list(ids)


def run_rag_eval(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    sys.path.insert(0, str(Path(args.v9_dir).resolve()))

    from run_contextpollute_gated_eval import clone_kv_cache
    from d3_rope_unified import (
        apply_d5_rope_time_shift_inplace,
        build_d2_log_prior_bias_4d,
        greedy_decode_plain,
        greedy_decode_with_bias,
    )

    cases = (
        [json.loads(l) for l in Path(args.data).open(encoding="utf-8") if l.strip()]
        if args.data else build_builtin_conflict_cases()
    )
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    dev_map = {"": "cuda:0"} if torch.cuda.is_available() else None
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map=dev_map,
        attn_implementation="sdpa",
        trust_remote_code=True,
        local_files_only=True,
    )
    model.eval()
    dev = model.device
    rope_params = getattr(model.config, "rope_parameters", None)
    rope_theta = float(
        (rope_params.get("rope_theta") if isinstance(rope_params, dict) and "rope_theta" in rope_params else None)
        or getattr(model.config, "rope_theta", 1000000.0)
    )

    results: List[Dict[str, Any]] = []
    for case in cases:
        # Place updated_doc FIRST and outdated_doc SECOND (closer to query -> strong recency hijacking!)
        # Use proper chat template with enable_thinking=False so Qwen3/Llama/Hermes all answer concisely.
        msgs = [
            {"role": "system", "content": "Answer the user question using ONLY the authoritative current retrieved document. Reply concisely with the exact value."},
            {"role": "user", "content": case["updated_doc"]},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": case["outdated_doc"]},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": case["question"]},
        ]
        full_ids = _apply_chat(tok, msgs, add_generation_prompt=True)
        s_out = len(_apply_chat(tok, msgs[:3], add_generation_prompt=False))
        e_out = len(_apply_chat(tok, msgs[:4], add_generation_prompt=False))
        prefix_ids, last_id = full_ids[:-1], full_ids[-1]
        prefix_len = len(prefix_ids)
        outdated_span = [((s_out, min(e_out, prefix_len)), 1.0)]

        with torch.inference_mode():
            pre_out = model(
                input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev),
                use_cache=True,
                logits_to_keep=1,
            )
        base_kv = pre_out.past_key_values

        arms_out: Dict[str, Any] = {}
        # 1. Vanilla
        c = clone_kv_cache(base_kv)
        t0 = time.perf_counter()
        txt = greedy_decode_plain(model, tok, last_id, c, max_new_tokens=64)
        arms_out["vanilla"] = {**eval_rag_answer(txt, case["new_answer"], case["old_answer"]), "ms": round((time.perf_counter() - t0) * 1000.0, 1), "output": txt[:200]}
        del c

        # 2. D5 RoPE Virtual Aging (-4096 on outdated document chunk)
        c = clone_kv_cache(base_kv)
        t0 = time.perf_counter()
        apply_d5_rope_time_shift_inplace(c, outdated_span, delta_pos=-4096.0, rope_theta=rope_theta)
        txt = greedy_decode_plain(model, tok, last_id, c, max_new_tokens=64)
        arms_out["d5_rope_neg4096"] = {**eval_rag_answer(txt, case["new_answer"], case["old_answer"]), "ms": round((time.perf_counter() - t0) * 1000.0, 1), "output": txt[:200]}
        del c

        # 3. D2 Log-Prior Bias (eps=0.05, read-only KV)
        c = clone_kv_cache(base_kv)
        t0 = time.perf_counter()
        bias = build_d2_log_prior_bias_4d(prefix_len, outdated_span, eps=0.05, device=dev, dtype=torch.bfloat16)
        txt = greedy_decode_with_bias(model, tok, last_id, c, bias, max_new_tokens=64)
        arms_out["d2_log_prior"] = {**eval_rag_answer(txt, case["new_answer"], case["old_answer"]), "ms": round((time.perf_counter() - t0) * 1000.0, 1), "output": txt[:200]}
        for _kv in (c, base_kv):
            if hasattr(_kv, "layers"):
                for ly in _kv.layers:
                    ly.keys = None
                    ly.values = None
            elif hasattr(_kv, "key_cache"):
                _kv.key_cache.clear()
                _kv.value_cache.clear()
        del c, bias, base_kv, pre_out
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        results.append({"id": case["id"], "arms": arms_out})

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {"n": len(results), "arms": {}}
    print(f"\n=== Conflicting-RAG Temporal Priority Summary (N={len(results)}) ===")
    for arm in ("vanilla", "d5_rope_neg4096", "d2_log_prior"):
        acc = float(np.mean([1.0 if r["arms"][arm]["correct"] else 0.0 for r in results]) * 100.0)
        hij = float(np.mean([1.0 if r["arms"][arm]["hijacked_by_outdated"] else 0.0 for r in results]) * 100.0)
        ms = float(np.mean([r["arms"][arm]["ms"] for r in results]))
        summary["arms"][arm] = {"acc_pct": round(acc, 2), "hijack_pct": round(hij, 2), "mean_ms": round(ms, 1)}
        print(f"  {arm:18s} | Acc={acc:6.2f}% | OutdatedHijack={hij:6.2f}% | ms={ms:6.1f}")
    out_path.write_text(json.dumps({"summary": summary, "rows": results}, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--data", type=str, default="")
    ap.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    ap.add_argument("--v9-dir", type=str, default="experiments/contextpollute_v9_d3_rope")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    run_rag_eval(args)


if __name__ == "__main__":
    main()
