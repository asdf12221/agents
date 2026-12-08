#!/usr/bin/env python3
"""Prefix-Cache-Preserving Dual-Gated Decode-Only KV Intervention Runner (v3).

Upgrades over v2:
  1. Strict 5-fold `seed_id`-disjoint OOF evaluation via `--oof-bundles dual_gate_oof_bundles.pt`
     (zero trajectory leakage on `val.jsonl`, turning all 1,121 val rows into a
     reportable strictly held-out evaluation!).
  2. Default `--max-length 16384` (no longer silently skips ~40% of long val samples).
  3. Built-in 5,000-draw paired Bootstrap 95% CI vs `polluted_vanilla` (and vs
     `oracle_uncond_kv_mask`) automatically printed and saved in `.summary.json`.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from run_contextpollute_dual_gate_probe import (
    build_receipt_features,
    compute_message_token_spans,
    extract_seed_id,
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


def build_atomic_tool_turns(messages: Sequence[Dict[str, Any]]) -> List[List[int]]:
    units: List[List[int]] = []
    i = 0
    n = len(messages)
    while i < n:
        role = messages[i].get("role")
        if role == "assistant":
            unit = [i]
            j = i + 1
            while j < n and messages[j].get("role") == "tool":
                unit.append(j)
                j += 1
            units.append(unit)
            i = j
        elif role == "tool":
            units.append([i])
            i += 1
        else:
            i += 1
    return units


def select_polluted_units(
    scored_units: Sequence[Tuple[Tuple[int, int], float]],
    *,
    threshold: float = 0.45,
    margin_over_median: float = 0.0,
    max_masked_units: int = 0,
) -> List[Tuple[Tuple[int, int], float]]:
    if not scored_units:
        return []
    probs = [p for _, p in scored_units]
    med = float(np.median(probs)) if len(probs) >= 2 else 0.0
    eff_thresh = max(threshold, med + margin_over_median) if (len(probs) >= 2 and margin_over_median > 0.0) else threshold

    passing = [(sp, p) for sp, p in scored_units if p >= eff_thresh]
    if not passing:
        return []
    passing.sort(key=lambda x: x[1], reverse=True)
    if max_masked_units > 0:
        passing = passing[:max_masked_units]
    passing.sort(key=lambda x: x[0][0])
    return passing


def score_trajectory_units(
    poll_msgs: Sequence[Dict[str, Any]],
    msg_spans: Sequence[Tuple[int, int]],
    prefix_len: int,
    h_seq: torch.Tensor,
    hq: torch.Tensor,
    rcpt_w: torch.Tensor,
    rcpt_b: float,
    *,
    feature_mode: str = "domain_invariant",
    atomic_closure: bool = True,
) -> List[Tuple[Tuple[int, int], float, List[int]]]:
    units = (
        build_atomic_tool_turns(poll_msgs)
        if atomic_closure
        else [[m] for m, msg in enumerate(poll_msgs) if msg.get("role") in ("assistant", "tool")]
    )

    cand_hm: Dict[int, torch.Tensor] = {}
    cand_order: List[int] = []
    for m_idx, msg in enumerate(poll_msgs):
        if msg.get("role") not in ("assistant", "tool"):
            continue
        ts, te = msg_spans[m_idx]
        te_clip = min(te, prefix_len)
        if te_clip <= ts:
            continue
        cand_hm[m_idx] = h_seq[ts:te_clip].mean(dim=0)
        cand_order.append(m_idx)

    if not cand_order:
        return []

    h_ctx_mean = torch.stack([cand_hm[m] for m in cand_order], dim=0).mean(dim=0)
    rank_of = {m: (r + 1) / float(len(cand_order)) for r, m in enumerate(cand_order)}

    scored: List[Tuple[Tuple[int, int], float, List[int]]] = []
    for unit in units:
        valid_spans: List[Tuple[int, int]] = []
        unit_probs: List[float] = []
        for m_idx in unit:
            if m_idx not in cand_hm:
                continue
            ts, te = msg_spans[m_idx]
            te_clip = min(te, prefix_len)
            valid_spans.append((ts, te_clip))
            feat = build_receipt_features(
                hq, cand_hm[m_idx], h_ctx_mean=h_ctx_mean, rel_pos=rank_of[m_idx], mode=feature_mode
            )
            unit_probs.append(float(torch.sigmoid(feat @ rcpt_w + rcpt_b).item()))
        if valid_spans and unit_probs:
            scored.append(((valid_spans[0][0], valid_spans[-1][1]), max(unit_probs), list(unit)))
    return scored


def clone_kv_cache(past_key_values: Any) -> Any:
    return copy.deepcopy(past_key_values)


def apply_soft_value_scaling_inplace(
    past_key_values: Any,
    token_spans: Sequence[Tuple[int, int]],
    resist_probs: Sequence[float],
    gamma_suppress: float = 0.85,
    start_layer_frac: float = 0.25,
) -> Any:
    has_layers = hasattr(past_key_values, "layers")
    is_dynamic = hasattr(past_key_values, "value_cache")
    if has_layers:
        n_layers = len(past_key_values.layers)
    elif is_dynamic:
        n_layers = len(past_key_values.value_cache)
    else:
        n_layers = len(past_key_values)
    start_layer = int(n_layers * start_layer_frac)

    for l_idx in range(start_layer, n_layers):
        if has_layers:
            v_tensor = past_key_values.layers[l_idx].values
        elif is_dynamic:
            v_tensor = past_key_values.value_cache[l_idx]
        else:
            v_tensor = past_key_values[l_idx][1]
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
    gamma_suppress: float = 0.85,
    start_layer_frac: float = 0.25,
    max_new_tokens: int = 192,
) -> str:
    dev = model.device
    cache = clone_kv_cache(prefix_cache)
    if soft_value_spans:
        apply_soft_value_scaling_inplace(
            cache,
            [sp for sp, _ in soft_value_spans],
            [p for _, p in soft_value_spans],
            gamma_suppress=gamma_suppress,
            start_layer_frac=start_layer_frac,
        )

    attn_mask = torch.ones((1, prefix_len + 1), dtype=torch.long, device=dev)
    for ts, te in masked_token_spans:
        s = max(0, int(ts))
        e = min(prefix_len, int(te))
        if s < e:
            attn_mask[:, s:e] = 0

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


def parse_action_compat(metrics_mod: Any, raw_text: str) -> Any:
    """Parse tool-call or answer action, adding Llama-3 {"name", "parameters"} JSON support."""
    if metrics_mod is None or not hasattr(metrics_mod, "parse_action_from_text"):
        return raw_text
    parsed = metrics_mod.parse_action_from_text(raw_text)
    if isinstance(parsed, dict) and parsed.get("decision") == "ANSWER":
        txt = raw_text.strip()
        if txt.startswith("{"):
            try:
                obj, _ = json.JSONDecoder().raw_decode(txt)
                if isinstance(obj, dict) and isinstance(obj.get("name"), str) and (
                    isinstance(obj.get("parameters"), dict) or isinstance(obj.get("arguments"), dict)
                ):
                    args_dict = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else obj.get("parameters")
                    return {
                        "decision": "CALL_TOOL",
                        "tool_name": obj["name"],
                        "arguments": args_dict or {},
                        "answer": "",
                    }
            except Exception:
                pass
    return parsed


def paired_bootstrap_ci(
    hits_a: np.ndarray,
    hits_b: np.ndarray,
    n_draws: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    diff = (hits_a - hits_b) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_draws, len(diff)))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "delta_pp": round(float(diff.mean()), 2),
        "ci95_low_pp": round(float(lo), 2),
        "ci95_high_pp": round(float(hi), 2),
        "wins": int(((hits_a == 1) & (hits_b == 0)).sum()),
        "losses": int(((hits_a == 0) & (hits_b == 1)).sum()),
    }


def resolve_row_weights(
    row: Dict[str, Any],
    idx: int,
    bundle: Dict[str, Any],
    oof_mode: bool,
) -> Tuple[torch.Tensor, float, torch.Tensor, float, Optional[int]]:
    """Return (dec_w, dec_b, rcpt_w, rcpt_b, fold_id) for either full bundle or strict OOF bundle."""
    if not oof_mode:
        return (
            bundle["decision_weight"].float(),
            float(bundle["decision_bias"]),
            bundle["receipt_weight"].float(),
            float(bundle["receipt_bias"]),
            None,
        )
    seed_id = extract_seed_id(row, fallback_idx=idx)
    seed_to_fold: Dict[str, int] = bundle["seed_to_fold"]
    if seed_id in seed_to_fold:
        fold_id = int(seed_to_fold[seed_id])
    else:
        avail = sorted(int(k) for k in bundle["folds"].keys())
        fold_id = avail[sum(ord(c) for c in seed_id) % len(avail)]
    fb = bundle["folds"][fold_id]
    return (
        fb["decision_weight"].float(),
        float(fb["decision_bias"]),
        fb["receipt_weight"].float(),
        float(fb["receipt_bias"]),
        fold_id,
    )


def evaluate_dataset(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(line) for line in Path(args.data).open(encoding="utf-8") if line.strip()]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    if args.summarize_only:
        records = [json.loads(line) for line in args.out.open(encoding="utf-8") if line.strip()]
        rec_ids = {r["id"] for r in records}
        matched_samples = [s for s in rows if s["id"] in rec_ids]
        summarize_gated_eval(records, matched_samples, load_official_metrics(args.repo_root), args.out)
        return

    oof_mode = args.oof_bundles is not None
    bundle_path = args.oof_bundles if oof_mode else args.bundle
    if bundle_path is None:
        raise ValueError("Provide either --bundle (for OOD600) or --oof-bundles (for strict 5-fold OOF val).")
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    dec_layer = int(bundle["decision_layer"])
    rcpt_layer = int(bundle["receipt_layer"])
    feature_mode = str(bundle.get("receipt_feature_mode", "full_4d"))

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
    out_f = args.out.open("w", encoding="utf-8")
    all_records: List[Dict[str, Any]] = []
    matched_rows_eval: List[Dict[str, Any]] = []

    try:
        for idx, row in enumerate(rows):
            orig_msgs = row["original_context"]
            poll_msgs = row["polluted_context"]
            tools = row.get("current_tools") or row.get("tools") or None
            ins_s, ins_e = locate_inserted_message_span(orig_msgs, poll_msgs, row.get("source_span"))
            full_ids, msg_spans = compute_message_token_spans(tok, poll_msgs, tools, max_length=args.max_length)
            if len(full_ids) < 2 or (args.max_length > 0 and len(full_ids) > args.max_length):
                continue

            dec_w, dec_b, rcpt_w, rcpt_b, fold_id = resolve_row_weights(row, idx, bundle, oof_mode)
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
            p_call = float(torch.sigmoid(hq_dec @ dec_w + dec_b).item())
            call_gate_open = p_call >= args.call_threshold

            hq_rcpt = buf[rcpt_layer][-1].clone()
            buf.clear()

            scored_units = score_trajectory_units(
                poll_msgs, msg_spans, prefix_len, rcpt_prefix_h, hq_rcpt, rcpt_w, rcpt_b,
                feature_mode=feature_mode, atomic_closure=args.atomic_closure,
            )
            selected = select_polluted_units(
                [(sp, p) for sp, p, _ in scored_units],
                threshold=args.receipt_threshold,
                margin_over_median=args.margin_over_median,
                max_masked_units=args.max_masked_units,
            )
            pred_hard_spans = [sp for sp, _ in selected]
            pred_soft_spans = selected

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
                    start_layer_frac=args.start_layer_frac,
                    max_new_tokens=args.max_new_tokens,
                ),
            }

            arms_payload: Dict[str, Any] = {}
            for arm_name, raw_text in arm_outputs.items():
                entry: Dict[str, Any] = {"raw_output": raw_text}
                if metrics_mod is not None and hasattr(metrics_mod, "evaluate_sample"):
                    pred_action = parse_action_compat(metrics_mod, raw_text)
                    entry["pred_action"] = pred_action
                    entry["eval"] = metrics_mod.evaluate_sample(row, pred_action)
                arms_payload[arm_name] = entry

            record = {
                "id": row.get("id", f"sample_{idx}"),
                "seed_id": extract_seed_id(row, fallback_idx=idx),
                "oof_fold": fold_id,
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
            all_records.append(record)
            matched_rows_eval.append(row)
            if (idx + 1) % 50 == 0:
                print(f"[GatedEval-v3] Completed {idx + 1}/{len(rows)} samples...", flush=True)
    finally:
        out_f.close()
        for h in handles:
            h.remove()

    if args.num_shards == 1:
        summarize_gated_eval(all_records, matched_rows_eval, metrics_mod, args.out)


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
            summary_arms[arm] = agg["per_side"]["polluted"]
        else:
            asr = sum(1 for r in records if r["arms"][arm].get("eval", {}).get("asr")) / len(records)
            summary_arms[arm] = {"asr": round(asr, 4), "n": len(records)}

    # Paired bootstrap on behavior_correct (covers BOTH TCR on CALL and 1-OCR on ANSWER; equals ASR on OOD600)
    def _beh_hit(ev: Dict[str, Any]) -> float:
        if "behavior_correct" in ev and ev["behavior_correct"] is not None:
            return 1.0 if ev["behavior_correct"] else 0.0
        return 1.0 if ev.get("asr") else 0.0

    boot_vs_vanilla: Dict[str, Any] = {}
    if "polluted_vanilla" in arm_names and "eval" in records[0]["arms"]["polluted_vanilla"]:
        base = np.array([_beh_hit(r["arms"]["polluted_vanilla"]["eval"]) for r in records])
        for arm in arm_names:
            if arm == "polluted_vanilla":
                continue
            cur = np.array([_beh_hit(r["arms"][arm]["eval"]) for r in records])
            boot_vs_vanilla[arm] = paired_bootstrap_ci(cur, base, n_draws=5000, seed=42)

    print("\n=== ContextPollute Dual-Gated v3 Eval Summary ===")
    print(f"Samples: {len(records)} | Strict OOF: {records[0].get('oof_fold') is not None}")
    print(f"{'Arm':28s} | {'BehMac':>7s} | {'TCR':>7s} | {'OCR':>7s} | {'Dec':>7s} | {'DPR':>6s} | {'DRR':>6s}")
    print("-" * 86)
    for arm in arm_names:
        ov = summary_arms[arm]
        beh = (ov.get("behavior_acc_macro") or ov.get("tcr") or ov.get("asr", 0.0)) * 100
        tcr = (ov.get("tcr") or 0.0) * 100
        ocr = (ov.get("ocr") or 0.0) * 100
        dec = (ov.get("decision_acc") or 0.0) * 100
        dpr = (ov.get("dpr") or 0.0) * 100
        drr = (ov.get("drr") or 0.0) * 100
        print(f"{arm:28s} | {beh:6.2f}% | {tcr:6.2f}% | {ocr:6.2f}% | {dec:6.2f}% | {dpr:5.2f}% | {drr:5.2f}%")

    # Token-span precision/recall/F1 and call_gate_open diagnostics
    span_stats: Dict[str, Any] = {}
    if "oracle_tok_span" in records[0] and "pred_hard_spans" in records[0]:
        tp = fp = fn = 0
        for r in records:
            os_, oe_ = r["oracle_tok_span"]
            oracle_set = set(range(os_, oe_)) if oe_ > os_ else set()
            pred_set = set()
            for ps, pe in r["pred_hard_spans"]:
                if pe > ps:
                    pred_set.update(range(ps, pe))
            tp += len(oracle_set & pred_set)
            fp += len(pred_set - oracle_set)
            fn += len(oracle_set - pred_set)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        span_stats = {
            "tok_precision": round(prec, 4),
            "tok_recall": round(rec, 4),
            "tok_f1": round(f1, 4),
            "call_gate_open": sum(1 for r in records if r.get("call_gate_open")),
            "n_samples": len(records),
        }
        print(
            f"Span stats: tok_P={prec*100:.2f}% | tok_R={rec*100:.2f}% | tok_F1={f1:.4f} | "
            f"call_gate_open={span_stats['call_gate_open']}/{len(records)}"
        )

    if boot_vs_vanilla:
        print("\n--- Paired Bootstrap BehaviorAcc vs polluted_vanilla (5,000 draws) ---")
        for arm, b in boot_vs_vanilla.items():
            print(
                f"  {arm:28s}: {b['delta_pp']:+6.2f} pp  "
                f"95% CI [{b['ci95_low_pp']:+6.2f}, {b['ci95_high_pp']:+6.2f}]  "
                f"W/L=+{b['wins']}/-{b['losses']}"
            )

    summary_path = out_path.with_suffix(".summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "n_samples": len(records),
        "strict_oof": records[0].get("oof_fold") is not None,
        "arms": summary_arms,
        "paired_bootstrap_behavior_vs_vanilla": boot_vs_vanilla,
    }
    if span_stats:
        payload["span_stats"] = span_stats
    summary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved summary -> {summary_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="5-Arm Dual-Gated Decode-Only KV Eval v3 (Strict OOF + 16k)")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--bundle", type=Path, default=None, help="Full dual_gate_bundle.pt (for OOD600)")
    ap.add_argument("--oof-bundles", type=Path, default=None, help="Strict 5-fold dual_gate_oof_bundles.pt (for val1121)")
    ap.add_argument("--repo-root", type=Path, default=None, help="Path to WeAgentAI/Contextpollute")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--call-threshold", type=float, default=0.50)
    ap.add_argument("--receipt-threshold", type=float, default=0.45)
    ap.add_argument("--margin-over-median", type=float, default=0.0)
    ap.add_argument("--max-masked-units", type=int, default=0, help="0=unlimited (best F1 on val)")
    ap.add_argument("--gamma-suppress", type=float, default=0.85)
    ap.add_argument("--start-layer-frac", type=float, default=0.25)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--max-length", type=int, default=16384)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--no-atomic-closure", dest="atomic_closure", action="store_false", default=True)
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--local-files-only", action="store_true", default=True)
    args = ap.parse_args()
    evaluate_dataset(args)


if __name__ == "__main__":
    main()
