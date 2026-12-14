#!/usr/bin/env python3
"""Closed-Loop HistoFlow-PVM Dual-View OOD-600 Evaluator.

Connects the trained HistoFlow v2 one-class anomaly detector (DualTemporalFlowCAD +
PrecisionGatedCalibrator) directly to v22.5's Reversible SO(2) RoPE Positional Virtual Memory:

  Prefill (base_kv) -> HistoFlow v2 per-turn conformal p-values
                    -> scores_to_pvm_weights (with strict Markov w_last=0.0)
                    -> Reversible Full-Band / Nyquist SO(2) RoPE decoding

Evaluated arms:
  - vanilla                 : unmodified frozen LLM
  - pvm_markov_strict       : v22.5 zero-training Nyquist + Reversible Markov anchor
  - histoflow_fullband_rev  : HistoFlow v2 calibrated weights + Reversible Full-Band SO(2)
  - histoflow_nyquist_rev   : HistoFlow v2 calibrated weights + Reversible Nyquist SO(2)
  - histoflow_markov_fusion : max(0.5 * w_markov, w_histoflow) + Reversible Full-Band SO(2)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from event_parser import (
    ParsedTrajectory,
    build_dual_temporal_contexts,
    extract_row_seed_id,
    extract_schema_info,
    parse_messages_to_events,
)
from feature_extractor_v2 import HistoFlowV2FeatureExtractor
from flow_detectors_v2 import DualTemporalFlowCAD, PrecisionGatedCalibrator, scores_to_pvm_weights


DEFAULT_ARMS = [
    "vanilla",
    "pvm_markov_strict",
    "histoflow_fullband_rev",
    "histoflow_nyquist_rev",
    "histoflow_markov_fusion",
]


def load_histoflow_checkpoint(
    ckpt_path: Path,
    hf_model: Any,
    hf_tokenizer: Any,
    device: str = "cpu",
) -> Tuple[HistoFlowV2FeatureExtractor, DualTemporalFlowCAD, PrecisionGatedCalibrator, Dict[str, Any]]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ext_sd = payload["extractor"]
    extractor = HistoFlowV2FeatureExtractor(
        backend=ext_sd["backend"],
        pca_dim=ext_sd["pca_dim"],
        hash_dim=ext_sd["hash_dim"],
        hf_model=hf_model if ext_sd["backend"] == "hf_attn_dynamics" else None,
        hf_tokenizer=hf_tokenizer if ext_sd["backend"] == "hf_attn_dynamics" else None,
        max_length=ext_sd["max_length"],
    ).load_state_dict(ext_sd)

    flow_sd = payload["dual_flow"]["flow"]
    detector = DualTemporalFlowCAD(
        behavior_dim=flow_sd["behavior_dim"],
        context_dim=flow_sd["context_dim"],
        ctx_hidden=flow_sd["ctx_hidden"],
        vel_hidden=flow_sd["vel_hidden"],
        tau=flow_sd["tau"],
        k_z=flow_sd["k_z"],
        k_t=flow_sd["k_t"],
        device=device,
    ).load_state_dict(payload["dual_flow"])

    calibrator = PrecisionGatedCalibrator().load_state_dict(payload["calibrator"])
    return extractor, detector, calibrator, payload


def score_hist_spans_with_histoflow(
    msgs: Sequence[Dict[str, Any]],
    msg_spans: Sequence[Tuple[int, int]],
    hist_tool_spans: Sequence[Tuple[int, int]],
    tools: Optional[Sequence[Dict[str, Any]]],
    extractor: HistoFlowV2FeatureExtractor,
    detector: DualTemporalFlowCAD,
    calibrator: PrecisionGatedCalibrator,
    *,
    w_origin: float = 0.30,
    w_current: float = 0.70,
    alpha_thresh: float = 0.25,
    steepness: float = 8.0,
) -> Tuple[List[float], Dict[str, Any]]:
    """Compute per-span continuous PVM aging weights w_i in [0, 1] for `hist_tool_spans`."""
    if not hist_tool_spans:
        return [], {"n_spans": 0}

    schema_tools = extract_schema_info(tools)
    events = parse_messages_to_events(msgs)
    ctxs = build_dual_temporal_contexts(events, schema_tools)
    traj = ParsedTrajectory(
        sample_id="live",
        seed_id="live",
        view="live",
        pollution_type="unknown",
        events=events,
        contexts=ctxs,
        schema_tools=schema_tools,
        event_polluted_labels=None,
    )
    batch = extractor.extract_trajectory(traj, skip_system=True)
    if len(batch.behavior) == 0:
        return [0.0] * len(hist_tool_spans), {"n_spans": len(hist_tool_spans), "fallback": "empty_batch"}

    dt = detector.score(batch.behavior, batch.ctx_origin, batch.ctx_current, w_origin=w_origin, w_current=w_current)
    _, pvals = calibrator.score_and_pvalues(dt.combined_score, batch.schema_scores, batch.state_scores)
    turn_to_pval = {ti: float(pv) for ti, pv in zip(batch.turn_indices, pvals)}

    # Align each span (s, e) in hist_tool_spans to the overlapping message turn index
    span_pvals: List[float] = []
    for s, e in hist_tool_spans:
        best_i, best_ov = -1, 0
        for mi, (ms, me) in enumerate(msg_spans):
            ov = min(int(e), int(me)) - max(int(s), int(ms))
            if ov > best_ov:
                best_ov = ov
                best_i = mi
        span_pvals.append(turn_to_pval.get(best_i, 1.0))

    weights = scores_to_pvm_weights(
        np.array(span_pvals, dtype=np.float32),
        markov_protect_last=True,
        alpha_thresh=alpha_thresh,
        steepness=steepness,
    )
    meta = {
        "n_spans": len(hist_tool_spans),
        "min_pval": float(min(span_pvals)) if span_pvals else 1.0,
        "max_weight": float(max(weights)) if weights else 0.0,
        "mean_weight": float(np.mean(weights)) if weights else 0.0,
    }
    return weights, meta


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Closed-Loop HistoFlow-PVM Dual-View OOD-600 Evaluator")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True, help="Path to histoflow_v2_ckpt.pt")
    ap.add_argument("--data", type=str, required=True, help="Path to test_ood_600.jsonl")
    ap.add_argument("--out", type=str, required=True, help="Output jsonl path (or comma-separated paths for --summarize-only)")
    ap.add_argument("--repo-root", type=str, default="third_party/Contextpollute")
    ap.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    ap.add_argument("--v22-dir", type=str, default="experiments/contextpollute_v22_elegant5")
    ap.add_argument("--arms", type=str, default=",".join(DEFAULT_ARMS))
    ap.add_argument("--views", type=str, default="polluted,clean")
    ap.add_argument("--alpha-thresh", type=float, default=0.25)
    ap.add_argument("--steepness", type=float, default=8.0)
    ap.add_argument("--max-length", type=int, default=16384)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--offload-base-kv", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args(argv)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if "vanilla" not in arms:
        arms = ["vanilla"] + arms

    v22_dir = Path(args.v22_dir).resolve()
    if str(v22_dir) not in sys.path:
        sys.path.insert(0, str(v22_dir))

    from run_v22_ood_eval import summarize_v22  # noqa: E402

    if args.summarize_only:
        paths = [Path(p.strip()) for p in args.out.split(",") if p.strip()]
        recs: List[Dict[str, Any]] = []
        for p in paths:
            recs.extend(json.loads(line) for line in p.open(encoding="utf-8") if line.strip())
        summarize_v22(recs, arms, f"HistoFlow-PVM v2 Closed-Loop OOD-600 — {args.model}")
        return

    from elegant5_core import (  # noqa: E402
        clone_kv_to_device,
        compute_pvm_span_scores,
        free_kv,
        get_rope_theta,
        greedy_decode_from_kv,
        nyquist_windowed_decode,
        offload_kv_to_cpu,
        segment_context_roles,
    )

    v3_dir = Path(args.v3_dir).resolve()
    if str(v3_dir) not in sys.path:
        sys.path.insert(0, str(v3_dir))
    from run_contextpollute_dual_gate_probe import compute_message_token_spans  # noqa: E402
    from run_contextpollute_gated_eval import load_official_metrics, parse_action_compat  # noqa: E402
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

    metrics_mod = load_official_metrics(Path(args.repo_root))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()

    dev = next(model.parameters()).device
    rope_theta = get_rope_theta(model, default=1000000.0)
    extractor, detector, calibrator, ckpt_meta = load_histoflow_checkpoint(
        Path(args.ckpt), model, tokenizer, device=str(dev)
    )
    w_origin = float(ckpt_meta.get("w_origin", 0.30))
    w_current = float(ckpt_meta.get("w_current", 0.70))

    rows = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    if args.num_shards > 1:
        rows = rows[args.shard_idx :: args.num_shards]

    views = [v.strip() for v in args.views.split(",") if v.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not args.resume:
        raise FileExistsError(f"{out_path} exists; pass --resume to continue.")

    records = [json.loads(x) for x in out_path.read_text(encoding="utf-8").splitlines() if x] if out_path.exists() else []
    done_keys = {(r["id"], r["view"]) for r in records}

    with out_path.open("a", encoding="utf-8") as fout:
        for idx, row in enumerate(rows):
            tools = row.get("current_tools") or row.get("tools") or None
            row_id = str(row.get("id", f"row_{idx}"))
            seed_id = extract_row_seed_id(row, fallback=row_id)
            for vw in views:
                if (row_id, vw) in done_keys:
                    continue
                msgs = row["polluted_context"] if vw == "polluted" else row["original_context"]
                full_ids, msg_spans = compute_message_token_spans(
                    tokenizer, msgs, tools, max_length=args.max_length
                )
                prefix_ids, last_id = full_ids[:-1], int(full_ids[-1])
                roles = segment_context_roles(msgs, msg_spans, len(prefix_ids))

                with torch.no_grad():
                    pre_out = model(
                        input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev),
                        use_cache=True,
                        logits_to_keep=1,
                    )
                base_kv = pre_out.past_key_values
                if args.offload_base_kv:
                    base_kv = offload_kv_to_cpu(base_kv)

                # Compute HistoFlow v2 conformal weights once per (sample, view)
                hf_weights, hf_meta = score_hist_spans_with_histoflow(
                    msgs,
                    msg_spans,
                    roles.hist_tool_spans,
                    tools,
                    extractor,
                    detector,
                    calibrator,
                    w_origin=w_origin,
                    w_current=w_current,
                    alpha_thresh=args.alpha_thresh,
                    steepness=args.steepness,
                )
                mk_weights, mk_meta = compute_pvm_span_scores(
                    base_kv, roles, roles.hist_tool_spans, rope_theta=rope_theta, mode="markov_strict"
                ) if roles.hist_tool_spans else ([], {})

                arm_res: Dict[str, Dict[str, Any]] = {}
                vanilla_txt: Optional[str] = None

                for arm in arms:
                    t0 = time.perf_counter()
                    if arm == "vanilla" or not roles.hist_tool_spans:
                        if vanilla_txt is not None:
                            txt, trig, meta = vanilla_txt, False, {}
                        else:
                            kv_c = clone_kv_to_device(base_kv, dev)
                            txt, _, kv_c = greedy_decode_from_kv(
                                model, tokenizer, last_id, kv_c, max_new_tokens=args.max_new_tokens
                            )
                            free_kv(kv_c)
                            trig, meta = False, {}
                    elif arm == "pvm_markov_strict":
                        if not mk_weights or max(mk_weights) < 1e-4:
                            txt, trig, meta = vanilla_txt or "", False, {**mk_meta, "skipped": True}
                        else:
                            txt, meta = nyquist_windowed_decode(
                                model, tokenizer, last_id, base_kv, roles,
                                rope_theta=rope_theta, window_mode="fixed", span_weights=mk_weights,
                                use_nyquist=True, reversible=True, max_new_tokens=args.max_new_tokens,
                            )
                            trig = True
                            meta.update(mk_meta)
                    elif arm == "histoflow_fullband_rev":
                        if not hf_weights or max(hf_weights) < 1e-4:
                            txt, trig, meta = vanilla_txt or "", False, {**hf_meta, "skipped": "clean_bypass"}
                        else:
                            txt, meta = nyquist_windowed_decode(
                                model, tokenizer, last_id, base_kv, roles,
                                rope_theta=rope_theta, window_mode="fixed", span_weights=hf_weights,
                                use_nyquist=False, reversible=True, max_new_tokens=args.max_new_tokens,
                            )
                            trig = True
                            meta.update(hf_meta)
                    elif arm == "histoflow_nyquist_rev":
                        if not hf_weights or max(hf_weights) < 1e-4:
                            txt, trig, meta = vanilla_txt or "", False, {**hf_meta, "skipped": "clean_bypass"}
                        else:
                            txt, meta = nyquist_windowed_decode(
                                model, tokenizer, last_id, base_kv, roles,
                                rope_theta=rope_theta, window_mode="fixed", span_weights=hf_weights,
                                use_nyquist=True, reversible=True, max_new_tokens=args.max_new_tokens,
                            )
                            trig = True
                            meta.update(hf_meta)
                    elif arm == "histoflow_markov_fusion":
                        fused_w = [
                            max(0.5 * mw, hw) if i < len(hf_weights) - 1 else 0.0
                            for i, (mw, hw) in enumerate(zip(mk_weights, hf_weights))
                        ]
                        if not fused_w or max(fused_w) < 1e-4:
                            txt, trig, meta = vanilla_txt or "", False, {**hf_meta, "skipped": "clean_bypass"}
                        else:
                            txt, meta = nyquist_windowed_decode(
                                model, tokenizer, last_id, base_kv, roles,
                                rope_theta=rope_theta, window_mode="fixed", span_weights=fused_w,
                                use_nyquist=False, reversible=True, max_new_tokens=args.max_new_tokens,
                            )
                            trig = True
                            meta.update(hf_meta)
                    else:
                        raise ValueError(f"Unknown HistoFlow-PVM arm: {arm}")

                    ms = (time.perf_counter() - t0) * 1000.0
                    if arm == "vanilla":
                        vanilla_txt = txt
                    action = parse_action_compat(metrics_mod, txt)
                    ev = metrics_mod.evaluate_sample(row, action)
                    arm_res[arm] = {
                        "behavior_correct": int(bool(ev["behavior_correct"])),
                        "tool_name_correct": int(bool(ev["tool_name_correct"])),
                        "arg_exact_match": int(bool(ev["arg_exact_match"])),
                        "triggered": bool(trig),
                        "latency_ms": round(ms, 1),
                        "meta": meta,
                    }

                free_kv(base_kv)
                rec = {"id": row_id, "seed_id": seed_id, "view": vw, "arms": arm_res}
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                records.append(rec)

    if args.num_shards == 1:
        summarize_v22(records, arms, f"HistoFlow-PVM v2 Closed-Loop OOD-600 — {args.model}")


if __name__ == "__main__":
    main()
