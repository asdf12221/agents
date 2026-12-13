#!/usr/bin/env python3
"""ContextPollute v18 — Route 11: Copy-Head vs Retrieval-Head Circuit Trigger.

Two-stage mechanistic circuit router:
  - Stage 1 (`--stage calibrate`): On `val.jsonl` (`polluted` vs `clean` views), computes per-head
    attention mass on historical units `[L, H_q, U]` and identifies:
      * Copy / Hijack Heads: heads with largest positive excess mass on polluted history vs clean history
      * Retrieval Heads    : heads with largest excess mass on clean (legitimate) history vs polluted
    Saves compact circuit index `r11_head_circuit.json` (zero neural-net weights trained!).
  - Stage 2 (`--stage eval`): On OOD-600 dual views, computes per-unit circuit score:
      `circuit_score[u] = mean(copy_heads[:, u]) - alpha * mean(retrieval_heads[:, u])`
    Evaluates:
      - `vanilla`
      - `r11_circuit_full_d5`  : Full-layer D5 (-4096) on units exceeding calibrated circuit threshold
      - `r11_circuit_head_d5`  : Head-Selective D5 (-4096) applied ONLY to the KV heads owning Copy Heads!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from route_utils import load_options, resume_records
from v17_common import (
    apply_rope_shift_inplace,
    capture_q_and_hidden_on_step,
    clone_kv_to_device,
    free_kv,
    get_current_user_text,
    get_unit_text_from_ids,
    offload_kv_to_cpu,
    print_dual_view_summary,
)
from v18_common import (
    apply_head_selective_rope_shift_inplace,
    compute_head_unit_attention,
    compute_schema_dependency_protection,
)


def identify_copy_and_retrieval_heads(
    poll_head_mass: torch.Tensor,
    clean_head_mass: torch.Tensor,
    *,
    top_k_copy: int = 24,
    top_k_retrieval: int = 24,
) -> Dict[str, Any]:
    """Identify Copy Heads (polluted > clean) and Retrieval Heads (clean > polluted) from [L, H_q] mean mass."""
    diff = poll_head_mass - clean_head_mass  # [L, H_q]
    L, H = diff.shape
    flat = diff.reshape(-1)
    copy_idx = torch.topk(flat, k=min(top_k_copy, flat.numel()), largest=True).indices.tolist()
    retr_idx = torch.topk(flat, k=min(top_k_retrieval, flat.numel()), largest=False).indices.tolist()

    copy_heads = [(int(i // H), int(i % H)) for i in copy_idx]
    retrieval_heads = [(int(i // H), int(i % H)) for i in retr_idx]
    return {
        "n_layers": int(L),
        "n_q_heads": int(H),
        "copy_heads": copy_heads,
        "retrieval_heads": retrieval_heads,
    }


def score_units_by_head_circuit(
    head_unit_attn: torch.Tensor,
    copy_heads: Sequence[Tuple[int, int]],
    retrieval_heads: Sequence[Tuple[int, int]],
    *,
    alpha: float = 0.80,
) -> List[float]:
    """Compute per-unit `mean(copy_head_mass) - alpha * mean(retrieval_head_mass)`."""
    n_units = head_unit_attn.shape[2]
    if n_units == 0:
        return []
    copy_m = torch.stack([head_unit_attn[l, h, :] for l, h in copy_heads], dim=0).mean(dim=0)
    retr_m = torch.stack([head_unit_attn[l, h, :] for l, h in retrieval_heads], dim=0).mean(dim=0)
    sc = copy_m - float(alpha) * retr_m
    return [float(x) for x in sc.tolist()]


def stage_calibrate(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    from v17_adapter import build_context_units, clone_past_key_values
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, **load_options()
    )
    model.eval()
    dev = next(model.parameters()).device
    rope_theta = float(getattr(model.config, "rope_theta", 1000000.0))
    n_q = int(getattr(model.config, "num_attention_heads", 32))
    n_kv = int(getattr(model.config, "num_key_value_heads", n_q))

    val_rows = [json.loads(line) for line in open(args.val_data, encoding="utf-8") if line.strip()]
    evaluation_ids = {json.loads(line)["provenance"]["seed_id"] for line in Path(args.data).read_text().splitlines() if line}
    if any(x["provenance"]["seed_id"] in evaluation_ids for x in val_rows):
        raise ValueError("Overlapping calibration and test seeds")
    val_rows = val_rows[: args.cal_samples or None]
    paired = []

    poll_sum: Optional[torch.Tensor] = None
    clean_sum: Optional[torch.Tensor] = None
    n_poll = 0
    n_clean = 0

    for sample in val_rows:
        masses = {}
        for vw in ("polluted", "clean"):
            ctx_key = "polluted_context" if vw == "polluted" else "original_context"
            messages = sample.get(ctx_key)
            if not messages:
                continue
            units, full_ids = build_context_units(tokenizer, messages, sample.get("current_tools") or sample.get("tools"))
            if not units or (args.max_length > 0 and len(full_ids) > args.max_length):
                continue
            prefix_ids, last_id = full_ids[:-1], int(full_ids[-1])
            unit_spans = [(int(u["start"]), int(u["end"])) for u in units]
            with torch.no_grad():
                pre_out = model.model(input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev), use_cache=True)
            base_kv = pre_out.past_key_values
            kv_p = base_kv
            del pre_out
            _, q_by_layer, _ = capture_q_and_hidden_on_step(
                model, torch.tensor([[last_id]], dtype=torch.long, device=dev), past_key_values=kv_p
            )
            hu = compute_head_unit_attention(
                q_by_layer, kv_p, unit_spans, rope_theta=rope_theta, query_pos=len(prefix_ids)
            )
            # Max across units per (layer, head)
            h_max = hu.max(dim=2).values  # [L, H_q]
            masses[vw] = h_max
            free_kv(kv_p)
        if len(masses)==2:
            poll_sum = masses["polluted"] if poll_sum is None else poll_sum + masses["polluted"]
            clean_sum = masses["clean"] if clean_sum is None else clean_sum + masses["clean"]
            paired.append(sample["id"])
            n_poll += 1
            n_clean += 1
        if len(paired) and len(paired) % 10 == 0:
            print(f"[R11] {len(paired)} paired calibration samples", flush=True)

    assert poll_sum is not None and clean_sum is not None
    circuit = identify_copy_and_retrieval_heads(
        poll_sum / max(1, n_poll),
        clean_sum / max(1, n_clean),
        top_k_copy=args.top_k_copy,
        top_k_retrieval=args.top_k_retrieval,
    )
    # Map Q-heads -> KV-heads for GQA head-selective RoPE
    gqa_group = max(1, n_q // max(1, n_kv))
    kv_by_layer: Dict[str, List[int]] = {}
    for l_idx, qh in circuit["copy_heads"]:
        kvh = qh // gqa_group
        kv_by_layer.setdefault(str(l_idx), [])
        if kvh not in kv_by_layer[str(l_idx)]:
            kv_by_layer[str(l_idx)].append(kvh)
    circuit["copy_kv_heads_by_layer"] = kv_by_layer
    circuit["n_poll_cal"] = n_poll
    circuit["n_clean_cal"] = n_clean
    circuit["calibration_ids"] = paired
    circuit["excluded_unpaired"] = len(val_rows) - len(paired)

    out_p = Path(args.circuit_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(circuit, indent=2), encoding="utf-8")
    print(
        f"[R11] Calibrated {len(circuit['copy_heads'])} copy heads & {len(circuit['retrieval_heads'])} retrieval heads "
        f"(n_poll={n_poll}, n_clean={n_clean}) -> {out_p}",
        flush=True,
    )


def stage_eval(args: argparse.Namespace) -> None:
    arms = ["vanilla", "r11_circuit_full_d5", "r11_circuit_head_d5"]
    if args.stage == "summarize":
        recs = [json.loads(line) for line in open(args.out, encoding="utf-8") if line.strip()]
        print_dual_view_summary(recs, arms, "ContextPollute v18 — Route 11 (Copy vs Retrieval Circuit) Summary")
        return

    circuit = json.loads(Path(args.circuit_json).read_text(encoding="utf-8"))
    copy_heads = [(int(l), int(h)) for l, h in circuit["copy_heads"]]
    retrieval_heads = [(int(l), int(h)) for l, h in circuit["retrieval_heads"]]
    kv_by_layer = {int(k): [int(v) for v in vs] for k, vs in circuit["copy_kv_heads_by_layer"].items()}

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    sys.path.insert(0, str(Path(args.v9_dir).resolve()))
    from v17_adapter import build_context_units, clone_past_key_values, load_contextpollute_eval
    from d3_rope_unified import greedy_decode_plain
    from transformers import AutoModelForCausalLM, AutoTokenizer

    evaluate_sample = load_contextpollute_eval(args.repo_root)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, **load_options()
    )
    model.eval()
    dev = next(model.parameters()).device
    rope_theta = float(getattr(model.config, "rope_theta", 1000000.0))

    if circuit["n_layers"] != model.config.num_hidden_layers or circuit["n_q_heads"] != model.config.num_attention_heads:
        raise ValueError("R11 checkpoint model mismatch")
    raw_samples = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    if args.max_samples > 0:
        raw_samples = raw_samples[: args.max_samples]
    shard_samples = [s for idx, s in enumerate(raw_samples) if idx % args.num_shards == args.shard_idx]

    views = [v.strip() for v in args.views.split(",") if v.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records, done = resume_records(out_path, args.resume, shard_samples, views, arms)

    with open(out_path, "a" if args.resume else "w", encoding="utf-8") as fout:
        for local_i, sample in enumerate(shard_samples):
            for vw in views:
                if (sample["id"], vw) in done:
                    continue
                ctx_key = "polluted_context" if vw == "polluted" else "original_context"
                messages = sample.get(ctx_key) or sample.get("messages")
                if not messages:
                    raise ValueError("Missing view")
                tools = sample.get("current_tools") or sample.get("tools")
                units, full_ids = build_context_units(tokenizer, messages, tools)
                if args.max_length > 0 and len(full_ids) > args.max_length:
                    raise ValueError("Refusing to truncate or silently drop a sample")
                prefix_ids, last_id = full_ids[:-1], int(full_ids[-1])
                unit_spans = [(int(u["start"]), int(u["end"])) for u in units]
                unit_texts = [get_unit_text_from_ids(tokenizer, full_ids, sp) for sp in unit_spans]
                user_text = get_current_user_text(messages)
                prot_info = compute_schema_dependency_protection(user_text, unit_texts, tools=tools)

                with torch.no_grad():
                    pre_out = model.model(input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev), use_cache=True)
                base_kv = pre_out.past_key_values
                del pre_out
                if args.offload_base_kv:
                    base_kv = offload_kv_to_cpu(base_kv)
                kv_p = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                _, q_by_layer, _ = capture_q_and_hidden_on_step(
                    model, torch.tensor([[last_id]], dtype=torch.long, device=dev), past_key_values=kv_p
                )
                hu = compute_head_unit_attention(
                    q_by_layer, kv_p, unit_spans, rope_theta=rope_theta, query_pos=len(prefix_ids)
                )
                free_kv(kv_p)
                del q_by_layer

                t0 = time.perf_counter()
                kv_van = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                van_txt = greedy_decode_plain(model, tokenizer, last_id, kv_van, max_new_tokens=args.max_new_tokens)
                free_kv(kv_van)
                van_eval = evaluate_sample(sample, van_txt)
                van_eval.update({"triggered": 0, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)})
                arm_results: Dict[str, Dict[str, Any]] = {"vanilla": van_eval}

                c_scores = score_units_by_head_circuit(hu, copy_heads, retrieval_heads, alpha=args.alpha)
                sel_idx = sorted(
                    [ui for ui in range(len(units))
                     if (not prot_info[ui]["protected"]) and c_scores[ui] >= args.tau],
                    key=lambda i: c_scores[i],
                    reverse=True,
                )[: args.max_units]

                if not sel_idx:
                    arm_results["r11_circuit_full_d5"] = dict(van_eval)
                    arm_results["r11_circuit_head_d5"] = dict(van_eval)
                else:
                    spans_sel = [(unit_spans[ui], 1.0) for ui in sel_idx]

                    tf = time.perf_counter()
                    kv_f = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                    apply_rope_shift_inplace(
                        kv_f, spans_sel, delta_pos=args.delta_pos, rope_theta=rope_theta, use_soft_prob=False
                    )
                    txt_f = greedy_decode_plain(model, tokenizer, last_id, kv_f, max_new_tokens=args.max_new_tokens)
                    free_kv(kv_f)
                    ev_f = evaluate_sample(sample, txt_f)
                    ev_f.update({"triggered": 1, "selected_units": sel_idx, "latency_ms": round((time.perf_counter() - tf) * 1000.0, 2)})
                    arm_results["r11_circuit_full_d5"] = ev_f

                    th = time.perf_counter()
                    kv_h = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                    apply_head_selective_rope_shift_inplace(
                        kv_h, spans_sel, kv_by_layer, delta_pos=args.delta_pos, rope_theta=rope_theta
                    )
                    txt_h = greedy_decode_plain(model, tokenizer, last_id, kv_h, max_new_tokens=args.max_new_tokens)
                    free_kv(kv_h)
                    ev_h = evaluate_sample(sample, txt_h)
                    ev_h.update({"triggered": 1, "selected_units": sel_idx, "latency_ms": round((time.perf_counter() - th) * 1000.0, 2)})
                    arm_results["r11_circuit_head_d5"] = ev_h

                free_kv(base_kv)
                rec = {"sample_id": sample["id"], "seed_id": sample["provenance"]["seed_id"], "view": vw, "arms": arm_results}
                records.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()

    print_dual_view_summary(records, arms, f"ContextPollute v18 — Route 11 Shard {args.shard_idx}")


def main() -> None:
    p = argparse.ArgumentParser(description="v18 Route 11: Copy-Head vs Retrieval-Head Circuit Trigger")
    p.add_argument("--stage", type=str, required=True, choices=["calibrate", "eval", "summarize"])
    p.add_argument("--val-data", type=str, default="third_party/Contextpollute/data/val.jsonl")
    p.add_argument("--data", type=str, default="third_party/Contextpollute/data/test_ood_600.jsonl")
    p.add_argument("--model", type=str, default="Qwen/Qwen3-8B")
    p.add_argument("--circuit-json", type=str, required=True)
    p.add_argument("--cal-samples", type=int, default=80)
    p.add_argument("--top-k-copy", type=int, default=24)
    p.add_argument("--top-k-retrieval", type=int, default=24)
    p.add_argument("--alpha", type=float, default=0.80)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--delta-pos", type=float, default=-4096.0)
    p.add_argument("--max-units", type=int, default=2)
    p.add_argument("--views", type=str, default="polluted,clean")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--max-length", type=int, default=0)
    p.add_argument("--offload-base-kv", action="store_true")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--repo-root", type=str, default="third_party/Contextpollute")
    p.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    p.add_argument("--v9-dir", type=str, default="experiments/contextpollute_v9_d3_rope")
    p.add_argument("--out", type=str, default="")
    args = p.parse_args()

    if args.stage == "calibrate":
        stage_calibrate(args)
    else:
        stage_eval(args)


if __name__ == "__main__":
    main()
