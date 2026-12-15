#!/usr/bin/env python3
"""HistoFlow + Original D5 RoPE (-4096 Isometric Time-Shift) Dual-View OOD-600 Evaluator.

Uses the EXACT original v9/v10 D5 RoPE operator (`apply_d5_rope_time_shift_inplace`,
permanent full-band R(delta_pos * prob) with delta_pos=-4096.0, start_layer_frac=0.15;
NO Nyquist filter, NO step-12 reversal, NO PVM Markov decay) — replacing supervised D3
with our One-Class HistoFlow v2.1 detector.

Evaluated arms (all sharing 1 prefill + 1 HistoFlow pass per sample/view):
  - vanilla         : unmodified frozen LLM
  - hf_d5_p05       : Original D5 (-4096, prob=1.0) on spans with conformal p < 0.05
  - hf_d5_p10       : Original D5 (-4096, prob=1.0) on spans with conformal p < 0.10
  - hf_d5_p20       : Original D5 (-4096, prob=1.0) on spans with conformal p < 0.20
  - hf_d5_p35_soft  : Original D5 (-4096 * w_i) with smooth sigmoid weight w_i(p_i; alpha=0.35)
  - hf_d5_top1_p10  : Original D5 (-4096, prob=1.0) on at most Top-1 span if min(p) < 0.10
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
from flow_detectors_v2 import DualTemporalFlowCAD, PrecisionGatedCalibrator


DEFAULT_ARMS = [
    "vanilla",
    "hf_d5_p05",
    "hf_d5_p10",
    "hf_d5_p20",
    "hf_d5_p35_soft",
    "hf_d5_top1_p10",
]


def _iter_kv_layers(past_key_values: Any) -> Tuple[int, str]:
    if hasattr(past_key_values, "layers"):
        return len(past_key_values.layers), "layers"
    if hasattr(past_key_values, "key_cache"):
        return len(past_key_values.key_cache), "dynamic"
    return len(past_key_values), "tuple"


def _get_k_tensor(past_key_values: Any, l_idx: int, mode: str) -> torch.Tensor:
    if mode == "layers":
        return past_key_values.layers[l_idx].keys
    if mode == "dynamic":
        return past_key_values.key_cache[l_idx]
    return past_key_values[l_idx][0]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


@torch.no_grad()
def apply_d5_rope_time_shift_inplace(
    past_key_values: Any,
    polluted_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    delta_pos: float = -4096.0,
    rope_theta: float = 1000000.0,
    start_layer_frac: float = 0.15,
) -> None:
    """Exact original v9/v10 D5 isometric RoPE time-shift: R(delta_pos * prob) in-place."""
    if not polluted_spans:
        return
    n_layers, mode = _iter_kv_layers(past_key_values)
    start_layer = int(n_layers * start_layer_frac)
    head_dim = _get_k_tensor(past_key_values, start_layer, mode).shape[-1]
    inv_freq = (
        rope_theta.float()
        if torch.is_tensor(rope_theta)
        else 1.0 / (float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
    )

    for li in range(start_layer, n_layers):
        kt = _get_k_tensor(past_key_values, li, mode)
        seq_len = kt.shape[2]
        freqs_dev = inv_freq.to(device=kt.device)
        for (ts, te), prob in polluted_spans:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e and abs(float(prob)) > 1e-6:
                shift = float(delta_pos) * float(prob)
                angles = shift * freqs_dev
                emb = torch.cat([angles, angles], dim=-1).view(1, 1, 1, head_dim)
                cos_v, sin_v = torch.cos(emb), torch.sin(emb)
                k_seg = kt[:, :, s:e, :].float()
                k_rot = k_seg * cos_v + _rotate_half(k_seg) * sin_v
                kt[:, :, s:e, :].copy_(k_rot.to(kt.dtype))


def select_d5_spans_from_pvals(
    hist_spans: Sequence[Tuple[int, int]],
    span_pvals: np.ndarray,
    arm: str,
    steepness: float = 8.0,
) -> List[Tuple[Tuple[int, int], float]]:
    """Convert HistoFlow conformal p-values into original D5 ((start, end), prob) pairs."""
    if not hist_spans or len(span_pvals) == 0:
        return []

    if arm in ("hf_d5_p05", "hf_d5_p10", "hf_d5_p20"):
        alpha = {"hf_d5_p05": 0.05, "hf_d5_p10": 0.10, "hf_d5_p20": 0.20}[arm]
        return [(sp, 1.0) for sp, pv in zip(hist_spans, span_pvals) if float(pv) < alpha]

    if arm == "hf_d5_top1_p10":
        best_i = int(np.argmin(span_pvals))
        if float(span_pvals[best_i]) < 0.10:
            return [(hist_spans[best_i], 1.0)]
        return []

    if arm == "hf_d5_p35_soft":
        out: List[Tuple[Tuple[int, int], float]] = []
        for sp, pv in zip(hist_spans, span_pvals):
            logit = steepness * (0.35 - float(pv))
            w = 1.0 / (1.0 + float(np.exp(-np.clip(logit, -20.0, 20.0))))
            if w >= 0.05:
                out.append((sp, float(np.clip(w, 0.0, 1.0))))
        return out

    raise ValueError(f"Unknown HistoFlow-D5 arm: {arm}")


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


def compute_hist_span_pvals(
    msgs: Sequence[Dict[str, Any]],
    msg_spans: Sequence[Tuple[int, int]],
    hist_tool_spans: Sequence[Tuple[int, int]],
    tools: Optional[Sequence[Dict[str, Any]]],
    extractor: HistoFlowV2FeatureExtractor,
    detector: DualTemporalFlowCAD,
    calibrator: PrecisionGatedCalibrator,
    *,
    w_origin: float = 0.20,
    w_current: float = 0.80,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    if not hist_tool_spans:
        return np.zeros((0,), dtype=np.float32), {"n_spans": 0}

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
        return np.ones((len(hist_tool_spans),), dtype=np.float32), {"n_spans": len(hist_tool_spans), "fallback": "empty"}

    dt = detector.score(batch.behavior, batch.ctx_origin, batch.ctx_current, w_origin=w_origin, w_current=w_current)
    _, pvals = calibrator.score_and_pvalues(dt.combined_score, batch.schema_scores, batch.state_scores)
    turn_to_pval = {ti: float(pv) for ti, pv in zip(batch.turn_indices, pvals)}

    span_pvals: List[float] = []
    for s, e in hist_tool_spans:
        best_i, best_ov = -1, 0
        for mi, (ms, me) in enumerate(msg_spans):
            ov = min(int(e), int(me)) - max(int(s), int(ms))
            if ov > best_ov:
                best_ov = ov
                best_i = mi
        span_pvals.append(turn_to_pval.get(best_i, 1.0))

    p_arr = np.array(span_pvals, dtype=np.float32)
    return p_arr, {"n_spans": len(hist_tool_spans), "min_pval": float(p_arr.min()) if len(p_arr) else 1.0}


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="HistoFlow + Original D5 RoPE (-4096) Dual-View OOD-600 Evaluator")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True, help="Path to HistoFlow v2.1+ checkpoint (.pt)")
    ap.add_argument("--data", type=str, required=True, help="Path to test_ood_600.jsonl")
    ap.add_argument("--out", type=str, required=True, help="Output jsonl path (or comma-separated paths for --summarize-only)")
    ap.add_argument("--repo-root", type=str, default="third_party/Contextpollute")
    ap.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    ap.add_argument("--v20-dir", type=str, default="experiments/contextpollute_v20_nod3_19routes")
    ap.add_argument("--v22-dir", type=str, default="experiments/contextpollute_v22_elegant5")
    ap.add_argument("--arms", type=str, default=",".join(DEFAULT_ARMS))
    ap.add_argument("--views", type=str, default="polluted,clean")
    ap.add_argument("--delta-pos", type=float, default=-4096.0)
    ap.add_argument("--start-layer-frac", type=float, default=0.15)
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
        summarize_v22(recs, arms, f"HistoFlow + Original D5 RoPE ({args.delta_pos:.0f}) OOD-600 — {args.model}")
        return

    v20_dir = Path(args.v20_dir).resolve()
    if str(v20_dir) not in sys.path:
        sys.path.insert(0, str(v20_dir))
    from kv_geometry_core import (  # noqa: E402
        clone_kv_to_device,
        free_kv,
        get_rope_theta,
        greedy_decode_from_kv,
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
    w_origin = float(ckpt_meta.get("w_origin", 0.20))
    w_current = float(ckpt_meta.get("w_current", 0.80))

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

                span_pvals, hf_meta = compute_hist_span_pvals(
                    msgs,
                    msg_spans,
                    roles.hist_tool_spans,
                    tools,
                    extractor,
                    detector,
                    calibrator,
                    w_origin=w_origin,
                    w_current=w_current,
                )

                arm_res: Dict[str, Dict[str, Any]] = {}
                vanilla_txt: Optional[str] = None
                span_decode_cache: Dict[Tuple[Tuple[int, int, float], ...], str] = {}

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
                    else:
                        d5_spans = select_d5_spans_from_pvals(roles.hist_tool_spans, span_pvals, arm)
                        if not d5_spans:
                            txt, trig, meta = vanilla_txt or "", False, {**hf_meta, "n_shifted": 0, "skipped": "clean_bypass"}
                        else:
                            span_key = tuple((int(s), int(e), round(float(p), 6)) for (s, e), p in d5_spans)
                            if span_key in span_decode_cache:
                                txt = span_decode_cache[span_key]
                                trig = True
                                meta = {**hf_meta, "n_shifted": len(d5_spans), "cached_span": True}
                            else:
                                kv_c = clone_kv_to_device(base_kv, dev)
                                apply_d5_rope_time_shift_inplace(
                                    kv_c,
                                    d5_spans,
                                    delta_pos=args.delta_pos,
                                    rope_theta=rope_theta,
                                    start_layer_frac=args.start_layer_frac,
                                )
                                txt, _, kv_c = greedy_decode_from_kv(
                                    model, tokenizer, last_id, kv_c, max_new_tokens=args.max_new_tokens
                                )
                                free_kv(kv_c)
                                span_decode_cache[span_key] = txt
                                trig = True
                                meta = {**hf_meta, "n_shifted": len(d5_spans)}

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
        summarize_v22(records, arms, f"HistoFlow + Original D5 RoPE ({args.delta_pos:.0f}) OOD-600 — {args.model}")


if __name__ == "__main__":
    main()
