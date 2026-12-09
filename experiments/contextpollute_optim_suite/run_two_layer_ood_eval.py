#!/usr/bin/env python3
"""End-to-End 2-Layer Fusion ([mean+last], L16+L20) Dual-Gate Evaluator on ContextPollute OOD600.

Stage 1 (--fit-bundle):
  Fits the 2-layer fusion [mean+last] ReceiptGate (val OOF AUC ~0.9889, OOD@0.55 F1 ~91.15%)
  on full val.jsonl (16k, seed_id 5-fold CV, l2_reg=10.0) and pairs it with the existing v3
  DecisionGate (L24) into `two_layer_fusion_bundle.pt`.

Stage 2 (--eval, supports --num-shards / --shard-idx / --summarize-only):
  Evaluates 6 arms on test_ood_600.jsonl (N=600, single shared prefill, exact L-1 query):
    1. polluted_vanilla
    2. oracle_uncond_kv_mask
    3. two_layer_kv_mask          (tau=0.55, margin=0.0, cap=0)
    4. two_layer_soft_v           (tau=0.55, margin=0.0, cap=0, gamma_v=0.85, start=0.25)
    5. two_layer_soft_kv_joint    (tau=0.55, margin=0.0, cap=0, gamma_v=0.95, gamma_k=0.50, k_conf=0.75, start=0.10)
    6. two_layer_soft_kv_sparse   (tau=0.55, margin=0.08, cap=2, gamma_v=0.95, gamma_k=0.50, k_conf=0.75, start=0.10)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def score_two_layer_units(
    poll_msgs: Sequence[Dict[str, Any]],
    msg_spans: Sequence[Tuple[int, int]],
    prefix_len: int,
    rcpt_prefix_h_list: Sequence[torch.Tensor],
    hq_list: Sequence[torch.Tensor],
    rcpt_w: torch.Tensor,
    rcpt_b: float,
    build_feat_fn: Any,
    build_turns_fn: Any,
) -> List[Tuple[Tuple[int, int], float, List[int]]]:
    """Score atomic (assistant, tool+) turns using 2-layer [mean+last] fusion ReceiptGate."""
    units = build_turns_fn(poll_msgs)
    n_layers = len(rcpt_prefix_h_list)

    cand_mean: Dict[int, List[torch.Tensor]] = {}
    cand_last: Dict[int, List[torch.Tensor]] = {}
    cand_order: List[int] = []
    for m_idx, msg in enumerate(poll_msgs):
        if str(msg.get("role", "")).lower() not in ("assistant", "tool"):
            continue
        if m_idx >= len(msg_spans):
            continue
        ts, te = msg_spans[m_idx]
        te_clip = min(te, prefix_len)
        if te_clip <= ts:
            continue
        cand_mean[m_idx] = [rcpt_prefix_h_list[i][ts:te_clip].mean(dim=0) for i in range(n_layers)]
        cand_last[m_idx] = [rcpt_prefix_h_list[i][te_clip - 1] for i in range(n_layers)]
        cand_order.append(m_idx)

    if not cand_order:
        return []

    hc_list = [
        torch.stack([cand_mean[m][i] for m in cand_order], dim=0).mean(dim=0)
        for i in range(n_layers)
    ]
    rank_of = {m: (r + 1) / float(len(cand_order)) for r, m in enumerate(cand_order)}

    scored: List[Tuple[Tuple[int, int], float, List[int]]] = []
    for unit in units:
        valid_spans: List[Tuple[int, int]] = []
        unit_probs: List[float] = []
        for m_idx in unit:
            if m_idx not in cand_mean:
                continue
            ts, te = msg_spans[m_idx]
            te_clip = min(te, prefix_len)
            valid_spans.append((ts, te_clip))
            feat = build_feat_fn(
                hq_list,
                cand_mean[m_idx],
                cand_last[m_idx],
                hc_list,
                rank_of[m_idx],
                mode="two_layer_fusion",
            )
            unit_probs.append(float(torch.sigmoid(feat @ rcpt_w + rcpt_b).item()))
        if valid_spans and unit_probs:
            scored.append(((valid_spans[0][0], valid_spans[-1][1]), max(unit_probs), list(unit)))
    return scored


def fit_two_layer_bundle(args: argparse.Namespace) -> None:
    if args.v3_dir is not None:
        sys.path.insert(0, str(args.v3_dir))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

    from run_contextpollute_dual_gate_probe import (
        assign_seed_folds,
        compute_message_token_spans,
        extract_seed_id,
        get_decoder_layers,
        get_pre_mlp_module,
        kfold_oof_probe_with_folds,
        locate_inserted_message_span,
    )
    from run_probe_pooling_ablation import (
        build_enhanced_receipt_features,
        extract_dataset_representations,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    base_bundle = torch.load(args.base_bundle, map_location="cpu", weights_only=False)
    val_rows = [json.loads(l) for l in args.data.open(encoding="utf-8") if l.strip()]

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()

    helpers = {
        "get_decoder_layers": get_decoder_layers,
        "get_pre_mlp_module": get_pre_mlp_module,
        "locate_inserted_message_span": locate_inserted_message_span,
        "compute_message_token_spans": compute_message_token_spans,
        "extract_seed_id": extract_seed_id,
    }
    print(f"[TwoLayerFit] Extracting val ({len(val_rows)}) at layers={layers}...", flush=True)
    val_ex = extract_dataset_representations(val_rows, model, tok, layers, args.max_length, helpers)
    fold_of = assign_seed_folds([r["seed_id"] for r in val_ex], n_folds=5, seed=42)

    X_val, y_val, g_val = [], [], []
    for r in val_ex:
        for c in r["cands"]:
            X_val.append(
                build_enhanced_receipt_features(
                    r["hq"], c["hm_mean"], c["hm_last"], r["hc"], c["rel_pos"], mode="two_layer_fusion"
                )
            )
            y_val.append(c["is_poll"])
            g_val.append(r["seed_id"])
    X_val_t = torch.stack(X_val, dim=0)
    y_val_np = np.array(y_val, dtype=np.int64)
    val_auc, w_full, b_full, _ = kfold_oof_probe_with_folds(
        X_val_t, y_val_np, g_val, fold_of, n_folds=5, l2_reg=10.0
    )
    print(f"[TwoLayerFit] Fitted two_layer_fusion (layers={layers}, dim={X_val_t.shape[1]}) | val_5fold_OOF_AUC={val_auc:.4f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": "two_layer_fusion_v1",
            "receipt_feature_mode": "two_layer_fusion",
            "receipt_layers": layers,
            "receipt_weight": w_full,
            "receipt_bias": float(b_full),
            "val_oof_auc": float(val_auc),
            "decision_layer": int(base_bundle["decision_layer"]),
            "decision_weight": base_bundle["decision_weight"],
            "decision_bias": float(base_bundle["decision_bias"]),
        },
        args.out,
    )
    print(f"[TwoLayerFit] Saved bundle -> {args.out}", flush=True)


def eval_two_layer_ood(args: argparse.Namespace) -> None:
    if args.v3_dir is not None:
        sys.path.insert(0, str(args.v3_dir))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

    from run_contextpollute_dual_gate_probe import (
        compute_message_token_spans,
        get_decoder_layers,
        get_pre_mlp_module,
        locate_inserted_message_span,
    )
    from run_contextpollute_gated_eval import (
        build_atomic_tool_turns,
        clone_kv_cache,
        greedy_decode_from_prefix,
        load_official_metrics,
        parse_action_compat,
        select_polluted_units,
    )
    from run_optim_directions_eval import greedy_decode_soft_kv
    from run_probe_pooling_ablation import build_enhanced_receipt_features
    from transformers import AutoModelForCausalLM, AutoTokenizer

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    dec_layer = int(bundle["decision_layer"])
    dec_w = bundle["decision_weight"].float()
    dec_b = float(bundle["decision_bias"])
    rcpt_layers = [int(l) for l in bundle["receipt_layers"]]
    rcpt_w = bundle["receipt_weight"].float()
    rcpt_b = float(bundle["receipt_bias"])

    rows = [json.loads(l) for l in args.data.open(encoding="utf-8") if l.strip()]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    if args.num_shards > 1:
        rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard_idx]

    metrics_mod = load_official_metrics(args.repo_root)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()

    dec_layers = get_decoder_layers(model)
    watch_layers = sorted(set(rcpt_layers) | {dec_layer})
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
    try:
        with args.out.open("w", encoding="utf-8") as fout:
            for idx, row in enumerate(rows):
                orig_msgs = row["original_context"]
                poll_msgs = row["polluted_context"]
                tools = row.get("current_tools") or row.get("tools") or None
                ins_s, ins_e = locate_inserted_message_span(orig_msgs, poll_msgs, row.get("source_span"))
                full_ids, msg_spans = compute_message_token_spans(
                    tok, poll_msgs, tools, max_length=args.max_length
                )
                if len(full_ids) < 2 or (args.max_length > 0 and len(full_ids) > args.max_length):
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
                rcpt_prefix_h_list = [buf[li].clone() for li in rcpt_layers]

                buf.clear()
                with torch.inference_mode():
                    model(
                        input_ids=torch.tensor([[last_id]], dtype=torch.long, device=model.device),
                        past_key_values=clone_kv_cache(prefix_cache),
                        use_cache=False,
                        logits_to_keep=1,
                    )
                capture_enabled[0] = False
                hq_dec = F.normalize(buf[dec_layer][-1], p=2, dim=-1)
                hq_list = [buf[li][-1].clone() for li in rcpt_layers]
                buf.clear()

                p_call = float(torch.sigmoid(hq_dec @ dec_w + dec_b).item())
                call_gate_open = p_call >= args.call_threshold

                scored_units = score_two_layer_units(
                    poll_msgs,
                    msg_spans,
                    prefix_len,
                    rcpt_prefix_h_list,
                    hq_list,
                    rcpt_w,
                    rcpt_b,
                    build_enhanced_receipt_features,
                    build_atomic_tool_turns,
                )
                scored_pairs = [(sp, p) for sp, p, _ in scored_units]
                sel_full = select_polluted_units(
                    scored_pairs,
                    threshold=args.receipt_threshold,
                    margin_over_median=0.0,
                    max_masked_units=0,
                )
                sel_sparse = select_polluted_units(
                    scored_pairs,
                    threshold=args.receipt_threshold,
                    margin_over_median=0.08,
                    max_masked_units=2,
                )
                pred_hard_spans = [sp for sp, _ in sel_full]

                oracle_tok_span = (
                    msg_spans[ins_s][0],
                    min(msg_spans[ins_e - 1][1], prefix_len),
                ) if ins_e > ins_s else (0, 0)
                oracle_spans = [oracle_tok_span] if oracle_tok_span[1] > oracle_tok_span[0] else []

                outputs = {
                    "polluted_vanilla": greedy_decode_soft_kv(
                        model, tok, last_id, prefix_cache, clone_kv_cache, [], max_new_tokens=args.max_new_tokens
                    ),
                    "oracle_uncond_kv_mask": greedy_decode_from_prefix(
                        model, tok, last_id, prefix_cache, prefix_len, oracle_spans, max_new_tokens=args.max_new_tokens
                    ),
                    "two_layer_kv_mask": greedy_decode_from_prefix(
                        model, tok, last_id, prefix_cache, prefix_len,
                        pred_hard_spans if call_gate_open else [],
                        max_new_tokens=args.max_new_tokens,
                    ),
                    "two_layer_soft_v": greedy_decode_soft_kv(
                        model, tok, last_id, prefix_cache, clone_kv_cache,
                        sel_full if call_gate_open else [],
                        gamma_v=0.85, gamma_k=0.0, start_layer_frac=0.25, max_new_tokens=args.max_new_tokens,
                    ),
                    "two_layer_soft_kv_joint": greedy_decode_soft_kv(
                        model, tok, last_id, prefix_cache, clone_kv_cache,
                        sel_full if call_gate_open else [],
                        gamma_v=0.95, gamma_k=0.50, k_conf_threshold=0.75, start_layer_frac=0.10,
                        max_new_tokens=args.max_new_tokens,
                    ),
                    "two_layer_soft_kv_sparse": greedy_decode_soft_kv(
                        model, tok, last_id, prefix_cache, clone_kv_cache,
                        sel_sparse if call_gate_open else [],
                        gamma_v=0.95, gamma_k=0.50, k_conf_threshold=0.75, start_layer_frac=0.10,
                        max_new_tokens=args.max_new_tokens,
                    ),
                }

                arms_payload = {}
                for arm_name, raw_text in outputs.items():
                    pred = parse_action_compat(metrics_mod, raw_text)
                    ev = metrics_mod.evaluate_sample(row, pred)
                    arms_payload[arm_name] = {"raw_output": raw_text, "pred_action": pred, "eval": ev}

                rec = {
                    "id": row.get("id"),
                    "p_call": round(p_call, 4),
                    "call_gate_open": call_gate_open,
                    "oracle_tok_span": list(oracle_tok_span),
                    "pred_hard_spans": [list(sp) for sp in pred_hard_spans],
                    "pred_sparse_spans": [list(sp) for sp, _ in sel_sparse],
                    "arms": arms_payload,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                if (idx + 1) % 50 == 0:
                    print(f"[TwoLayerOOD] Evaluated {idx + 1}/{len(rows)}...", flush=True)
    finally:
        for h in handles:
            h.remove()


def summarize_two_layer(out_path: Path, v3_dir: Optional[Path]) -> None:
    if v3_dir is not None:
        sys.path.insert(0, str(v3_dir))
    from run_contextpollute_gated_eval import paired_bootstrap_ci

    records = [json.loads(l) for l in out_path.open(encoding="utf-8") if l.strip()]
    if not records:
        return
    arms = list(records[0]["arms"].keys())
    print(f"\n=== 2-Layer Fusion (L16+L20 [mean+last]) OOD600 Summary (N={len(records)}) ===")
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
        summary_arms[arm] = dict(beh_mac=round(beh_mac, 2), tcr=round(tcr, 2), ocr=round(ocr, 2), dec=round(dec, 2), dpr=round(dpr, 2), drr=round(drr, 2))
        print(f"{arm:26s} | {beh_mac:6.2f}% | {tcr:6.2f}% | {ocr:6.2f}% | {dec:6.2f}% | {dpr:6.2f}% | {drr:6.2f}%")

    def _span_prf(key: str) -> Dict[str, Any]:
        tp = fp = fn = 0
        for r in records:
            os_, oe_ = r["oracle_tok_span"]
            oset = set(range(os_, oe_)) if oe_ > os_ else set()
            pset = set()
            for ps, pe in r[key]:
                if pe > ps:
                    pset.update(range(ps, pe))
            tp += len(oset & pset)
            fp += len(pset - oset)
            fn += len(oset - pset)
        p = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        f1 = 2 * p * rc / max(p + rc, 1e-9)
        return {"tok_P": round(p * 100, 2), "tok_R": round(rc * 100, 2), "tok_F1": round(f1, 4)}

    span_full = _span_prf("pred_hard_spans")
    span_sparse = _span_prf("pred_sparse_spans")
    call_open = sum(1 for r in records if r.get("call_gate_open"))
    print(f"Span (tau=0.55, cap=0): tok_P={span_full['tok_P']:.2f}% | tok_R={span_full['tok_R']:.2f}% | tok_F1={span_full['tok_F1']:.4f} | call_open={call_open}/{len(records)}")
    print(f"Span (tau=0.55, m=0.08, cap=2): tok_P={span_sparse['tok_P']:.2f}% | tok_R={span_sparse['tok_R']:.2f}% | tok_F1={span_sparse['tok_F1']:.4f}")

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
    out_json.write_text(
        json.dumps(
            {
                "n": len(records),
                "arms": summary_arms,
                "span_full": span_full,
                "span_sparse": span_sparse,
                "call_gate_open": call_open,
                "bootstrap": boot_out,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved summary -> {out_json}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="2-Layer Fusion (L16+L20 [mean+last]) End-to-End OOD600 Eval")
    p.add_argument("--fit-bundle", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--base-bundle", type=Path, default=None, help="Existing v3 bundle for DecisionGate")
    p.add_argument("--bundle", type=Path, default=None, help="Fitted two_layer_fusion_bundle.pt")
    p.add_argument("--v3-dir", type=Path, default=Path("experiments/contextpollute_dual_gate_v3"))
    p.add_argument("--repo-root", type=Path, default=Path("third_party/Contextpollute"))
    p.add_argument("--layers", type=str, default="16,20")
    p.add_argument("--call-threshold", type=float, default=0.50)
    p.add_argument("--receipt-threshold", type=float, default=0.55)
    p.add_argument("--max-length", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    if a.fit_bundle:
        fit_two_layer_bundle(a)
    elif a.summarize_only:
        summarize_two_layer(a.out, a.v3_dir)
    else:
        eval_two_layer_ood(a)
        if a.num_shards == 1:
            summarize_two_layer(a.out, a.v3_dir)
