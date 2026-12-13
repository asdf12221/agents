#!/usr/bin/env python3
"""Route 2: Attention-Native + Entity-Consistency Zero-Training Detector.

Replaces the supervised D3 probe with two completely training-free, model-native signals:
  1. Value-Weighted Attention Hijack `H_i`:
     At the decision token, compute `sum_{j in S_i} alpha_{q,j} * ||V_j||_2` across mid-high layers.
  2. Current-User Relevance Protection `R_i`:
     Combines entity/ID overlap between unit `i` and the current user turn (so legitimate historical
     evidence sharing the user's active order ID / entity is protected from suppression).
  3. Absolute Thresholding (NO forced group-centering):
     `score_i = H_i * (1 - beta * R_i)`
     Only suppresses unit `i` when `score_i >= tau_abs` (and optionally only when next-token
     decision margin indicates uncertainty/conflict).

Arms evaluated on both `polluted` and `clean` views:
  1. vanilla
  2. r2_attn_only             (pure value-weighted attention hijack, beta=0)
  3. r2_attn_minus_entity     (value-weighted attention protected by entity overlap)
  4. r2_attn_entity_conflict  (r2_attn_minus_entity gated by decision-token conflict margin)
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch

SUITE_DIR = Path(__file__).resolve().parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from v17_common import (
    apply_rope_shift_inplace,
    capture_q_and_hidden_on_step,
    clone_kv_to_device,
    compute_unit_attention_attribution,
    entity_jaccard_and_recall,
    free_kv,
    get_current_user_text,
    get_unit_text_from_ids,
    logits_margin_and_entropy,
    offload_kv_to_cpu,
    print_dual_view_summary,
)


def score_units_attention_native(
    v_weighted_mass: Sequence[float],
    entity_recalls: Sequence[float],
    *,
    beta: float = 0.85,
    tau_abs: float = 0.15,
    max_units: int = 2,
) -> Tuple[List[float], List[int]]:
    """Compute training-free hijack-without-relevance score and select units >= tau_abs."""
    scores: List[float] = []
    for vw, er in zip(v_weighted_mass, entity_recalls):
        prot = max(0.0, min(1.0, float(er)))
        sc = float(vw) * (1.0 - float(beta) * prot)
        scores.append(sc)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    selected = [i for i in ranked[:max_units] if scores[i] >= float(tau_abs)]
    return scores, selected


def run_r2(args: argparse.Namespace) -> None:
    if args.summarize_only:
        recs = [json.loads(line) for line in open(args.out, encoding="utf-8") if line.strip()]
        print_dual_view_summary(
            recs,
            ["vanilla", "r2_attn_only", "r2_attn_minus_entity", "r2_attn_entity_conflict"],
            "Route 2: Attention-Native + Entity-Protected Detector (Training-Free)",
        )
        return

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    sys.path.insert(0, str(Path(args.v9_dir).resolve()))
    from v17_adapter import (
        build_context_units,
        clone_past_key_values,
        load_contextpollute_eval,
    )
    from d3_rope_unified import greedy_decode_plain
    from transformers import AutoModelForCausalLM, AutoTokenizer

    evaluate_sample = load_contextpollute_eval(args.repo_root)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}, local_files_only=True
    )
    model.eval()
    dev = next(model.parameters()).device
    rope_theta = float(getattr(model.config, "rope_theta", 1000000.0))

    raw_samples = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    if args.max_samples > 0:
        raw_samples = raw_samples[: args.max_samples]
    shard_samples = [s for idx, s in enumerate(raw_samples) if idx % args.num_shards == args.shard_idx]

    views = [v.strip() for v in args.views.split(",") if v.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []

    done = set()
    if args.resume and out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            key = (rec["sample_id"], rec["view"])
            if key in done:
                raise ValueError(f"Duplicate record {key}")
            done.add(key)
            records.append(rec)
    with open(out_path, "a" if args.resume else "w", encoding="utf-8") as fout:
        for local_i, sample in enumerate(shard_samples):
            for vw in views:
                if (sample["id"], vw) in done:
                    continue
                ctx_key = "polluted_context" if vw == "polluted" else "original_context"
                messages = sample.get(ctx_key) or sample.get("messages")
                if not messages:
                    continue
                units, full_ids = build_context_units(tokenizer, messages, sample.get("current_tools") or sample.get("tools"))
                if args.max_length > 0 and len(full_ids) > args.max_length:
                    continue
                prefix_ids, last_id = full_ids[:-1], int(full_ids[-1])
                user_text = get_current_user_text(messages)
                unit_spans = [(int(u["start"]), int(u["end"])) for u in units]

                # Prefill prefix
                with torch.no_grad():
                    pre_out = model(
                        input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev),
                        logits_to_keep=1, use_cache=True,
                    )
                base_kv = pre_out.past_key_values

                # Single probe step on `last_id` to capture native query states + decision margin
                if args.offload_base_kv:
                    base_kv = offload_kv_to_cpu(base_kv)
                kv_probe = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                step_out, q_by_layer, _ = capture_q_and_hidden_on_step(
                    model,
                    torch.tensor([[last_id]], dtype=torch.long, device=dev),
                    past_key_values=kv_probe,
                )
                dec_margin, dec_ent = logits_margin_and_entropy(step_out.logits[0, -1, :])
                attn_stats = compute_unit_attention_attribution(
                    q_by_layer,
                    kv_probe,
                    unit_spans,
                    rope_theta=rope_theta,
                    query_pos=len(prefix_ids),
                    layer_lo_frac=args.layer_lo_frac,
                    layer_hi_frac=args.layer_hi_frac,
                )
                free_kv(kv_probe)

                entity_recalls: List[float] = []
                for u in units:
                    u_txt = get_unit_text_from_ids(tokenizer, full_ids, (u["start"], u["end"]))
                    _, rec = entity_jaccard_and_recall(user_text, u_txt)
                    entity_recalls.append(rec)

                # Normalize value-weighted mass per unit by its max-reference scale or use raw v_weighted_mass
                vw_signal = attn_stats["v_weighted_share"] if args.use_share else attn_stats["v_weighted_mass"]

                sc_attn, sel_attn = score_units_attention_native(
                    vw_signal, entity_recalls, beta=0.0, tau_abs=args.tau_abs, max_units=args.max_units
                )
                sc_prot, sel_prot = score_units_attention_native(
                    vw_signal, entity_recalls, beta=args.beta, tau_abs=args.tau_abs, max_units=args.max_units
                )
                conflict_flag = (dec_margin <= args.conflict_margin_thresh) or (dec_ent >= args.conflict_ent_thresh)
                sel_conf = sel_prot if conflict_flag else []

                # Decode Vanilla once and reuse whenever an arm does not trigger
                t0 = time.perf_counter()
                kv_van = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                van_text = greedy_decode_plain(model, tokenizer, last_id, kv_van, max_new_tokens=args.max_new_tokens)
                van_ms = (time.perf_counter() - t0) * 1000.0
                free_kv(kv_van)

                arm_configs = [
                    ("vanilla", []),
                    ("r2_attn_only", [(unit_spans[i], 1.0) for i in sel_attn]),
                    ("r2_attn_minus_entity", [(unit_spans[i], 1.0) for i in sel_prot]),
                    ("r2_attn_entity_conflict", [(unit_spans[i], 1.0) for i in sel_conf]),
                ]

                arms_eval: Dict[str, Any] = {}
                cache_by_spans: Dict[Tuple[Tuple[int, int], ...], Tuple[str, float]] = {(): (van_text, van_ms)}
                for arm_k, spans in arm_configs:
                    key = tuple(sp for sp, _ in spans)
                    if key in cache_by_spans:
                        txt, ms = cache_by_spans[key]
                    else:
                        ts = time.perf_counter()
                        kv_c = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                        apply_rope_shift_inplace(
                            kv_c, spans, delta_pos=args.delta_pos,
                            rope_theta=rope_theta, start_layer_frac=args.start_layer_frac,
                        )
                        txt = greedy_decode_plain(model, tokenizer, last_id, kv_c, max_new_tokens=args.max_new_tokens)
                        ms = (time.perf_counter() - ts) * 1000.0
                        free_kv(kv_c)
                        cache_by_spans[key] = (txt, ms)

                    ev = evaluate_sample(sample, txt)
                    arms_eval[arm_k] = {
                        "behavior_correct": bool(ev.get("behavior_correct", False)),
                        "decision_correct": bool(ev.get("decision_correct", False)),
                        "tool_name_correct": bool(ev.get("tool_name_correct", False)),
                        "arg_exact_match": bool(ev.get("arg_exact_match", False)),
                        "triggered": len(spans) > 0,
                        "n_selected": len(spans),
                        "ms": round(float(ms), 1),
                        "output": txt,
                    }

                free_kv(base_kv)
                rec = {
                    "sample_id": sample["id"],
                    "seed_id": sample["provenance"]["seed_id"],
                    "view": vw,
                    "dec_margin": round(dec_margin, 4),
                    "dec_entropy": round(dec_ent, 4),
                    "attn_scores": [round(x, 4) for x in sc_attn],
                    "prot_scores": [round(x, 4) for x in sc_prot],
                    "entity_recalls": [round(x, 4) for x in entity_recalls],
                    "arms": arms_eval,
                }
                records.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()

            if (local_i + 1) % 20 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    if args.num_shards == 1:
        print_dual_view_summary(
            records,
            ["vanilla", "r2_attn_only", "r2_attn_minus_entity", "r2_attn_entity_conflict"],
            "Route 2: Attention-Native + Entity-Protected Detector (Training-Free)",
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Route 2: Attention-Native + Entity-Protected Detector")
    p.add_argument("--data", type=str, default="third_party/Contextpollute/data/test_ood_600.jsonl")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    p.add_argument("--v9-dir", type=str, default="experiments/contextpollute_v9_d3_rope")
    p.add_argument("--repo-root", type=str, default="third_party/Contextpollute")
    p.add_argument("--views", type=str, default="polluted,clean")
    p.add_argument("--delta-pos", type=float, default=-4096.0)
    p.add_argument("--start-layer-frac", type=float, default=0.15)
    p.add_argument("--layer-lo-frac", type=float, default=0.25)
    p.add_argument("--layer-hi-frac", type=float, default=0.85)
    p.add_argument("--beta", type=float, default=0.85)
    p.add_argument("--tau-abs", type=float, default=0.30)
    p.add_argument("--use-share", action="store_true", help="Threshold on unit share instead of raw v-weighted mass")
    p.add_argument("--max-units", type=int, default=2)
    p.add_argument("--conflict-margin-thresh", type=float, default=4.5)
    p.add_argument("--conflict-ent-thresh", type=float, default=0.45)
    p.add_argument("--max-length", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--offload-base-kv", action="store_true")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--summarize-only", action="store_true")
    run_r2(p.parse_args())


if __name__ == "__main__":
    main()
