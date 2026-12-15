#!/usr/bin/env python3
"""HistoFlow + Minimal Nyquist-Adaptive RoPE (Modules #2 & #5 ONLY) OOD-600 Evaluator.

Retains ONLY:
  - Module #2: Nyquist low-pass non-aliasing gate g_k = sigmoid(3 * ln(lambda_k / (2 * |delta|)))
  - Module #5: Adaptive shift magnitude delta = -clip(2.0 * query_pos, 4096.0, 16384.0)

Strictly REMOVES:
  - Module #1: No 12-step window, no inverse rotation (one-shot permanent prefill KV rotation)
  - Module #3: No Markov last-turn lock or conditional unlock
  - Module #4: No sigmoid soft weighting (clean hard threshold p_i < alpha -> shift = 1.0)

Arms:
  - vanilla                 : unmodified frozen LLM
  - hf_nyq_adapt_p05        : hard threshold p < 0.05 (all historical spans)
  - hf_nyq_adapt_p10        : hard threshold p < 0.10 (all historical spans)
  - hf_nyq_adapt_p20        : hard threshold p < 0.20 (all historical spans)
  - hf_nyq_adapt_p35        : hard threshold p < 0.35 (all historical spans)
  - hf_nyq_adapt_top1_p10   : top-1 most anomalous historical span only if min_p < 0.10
"""
from __future__ import annotations

import argparse
import json
import math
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
    "hf_nyq_adapt_p05",
    "hf_nyq_adapt_p10",
    "hf_nyq_adapt_p20",
    "hf_nyq_adapt_p35",
    "hf_nyq_adapt_top1_p10",
]

# Arm -> (alpha_thresh, top1_only)
ARM_SPECS: Dict[str, Tuple[float, bool]] = {
    "hf_nyq_adapt_p05": (0.05, False),
    "hf_nyq_adapt_p10": (0.10, False),
    "hf_nyq_adapt_p20": (0.20, False),
    "hf_nyq_adapt_p35": (0.35, False),
    "hf_nyq_adapt_top1_p10": (0.10, True),
}


# ---------------------------------------------------------------------------
# KV Cache Helpers (Compatible with HF DynamicCache & Legacy Tuple KV)
# ---------------------------------------------------------------------------
def _iter_kv_layers(kv: Any) -> Tuple[int, str]:
    if hasattr(kv, "layers"):
        return len(kv.layers), "layers"
    if hasattr(kv, "key_cache"):
        return len(kv.key_cache), "key_cache"
    return len(kv), "tuple"


def _get_k_tensor(kv: Any, li: int, mode: str) -> torch.Tensor:
    if mode == "layers":
        return kv.layers[li].keys
    if mode == "key_cache":
        return kv.key_cache[li]
    return kv[li][0]


def _set_k_tensor(kv: Any, li: int, mode: str, new_k: torch.Tensor) -> None:
    if mode == "layers":
        kv.layers[li].keys = new_k
    elif mode == "key_cache":
        kv.key_cache[li] = new_k
    else:
        kv[li] = (new_k, kv[li][1])


def get_rope_theta(model: Any, default: float = 1000000.0) -> Any:
    # Hermes-3 / Llama-3.1 use wavelength scaling, so prefer exact rotary_emb.inv_freq tensor when present.
    inv = getattr(getattr(getattr(model, "model", None), "rotary_emb", None), "inv_freq", None)
    if inv is not None:
        return inv.detach().cpu().float()
    cfg = getattr(model, "config", None)
    if cfg is None:
        return float(default)
    if getattr(cfg, "rope_theta", None) is not None:
        return float(cfg.rope_theta)
    rp = getattr(cfg, "rope_parameters", None)
    if isinstance(rp, dict) and rp.get("rope_theta") is not None:
        return float(rp["rope_theta"])
    return float(default)


def clone_kv_to_device(base_kv: Any, device: torch.device) -> Any:
    from transformers.cache_utils import DynamicCache

    n_layers, mode = _iter_kv_layers(base_kv)
    cache = DynamicCache()
    for li in range(n_layers):
        if mode == "layers":
            k, v = base_kv.layers[li].keys, base_kv.layers[li].values
        elif mode == "key_cache":
            k, v = base_kv.key_cache[li], base_kv.value_cache[li]
        else:
            k, v = base_kv[li][0], base_kv[li][1]
        cache.update(k.to(device, copy=True), v.to(device, copy=True), li)
    return cache


def offload_kv_to_cpu(base_kv: Any) -> Any:
    return clone_kv_to_device(base_kv, torch.device("cpu"))


def free_kv(kv: Any) -> None:
    if kv is None:
        return
    del kv


# ---------------------------------------------------------------------------
# Minimal RoPE Core: Module #2 (Nyquist Low-Pass) + Module #5 (Adaptive Delta)
# ---------------------------------------------------------------------------
def compute_adaptive_delta(
    query_pos: int,
    *,
    scale_mult: float = 2.0,
    min_delta: float = 4096.0,
    max_delta: float = 16384.0,
) -> float:
    """Module #5: Adaptive shift magnitude proportional to prefix length."""
    mag = max(float(min_delta), min(float(max_delta), float(scale_mult) * float(query_pos)))
    return -mag


def compute_nyquist_weights(
    inv_freq: torch.Tensor,
    delta_magnitude: float,
    *,
    sharpness: float = 3.0,
) -> torch.Tensor:
    """Module #2: Smooth Nyquist non-aliasing low-pass gate g_k in (0, 1)."""
    d_mag = max(256.0, float(delta_magnitude))
    wavelengths = (2.0 * math.pi) / inv_freq.float().clamp(min=1e-12)
    nyquist_wl = 2.0 * d_mag
    log_ratio = torch.log(wavelengths) - math.log(nyquist_wl)
    return torch.sigmoid(float(sharpness) * log_ratio)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_nyquist_adaptive_rope_inplace(
    kv: Any,
    selected_spans: Sequence[Tuple[int, int]],
    query_pos: int,
    *,
    rope_theta: float = 1000000.0,
    start_layer_frac: float = 0.15,
    scale_mult: float = 2.0,
    min_delta: float = 4096.0,
    max_delta: float = 16384.0,
    sharpness: float = 3.0,
) -> Dict[str, float]:
    """One-shot permanent in-place KV rotation using ONLY Module #2 (Nyquist) + Module #5 (Adaptive Delta).

    Norm-preserving SO(2) rotation per frequency pair on layers >= start_layer_frac:
      phi_k = delta * g_k * inv_freq_k
      K' = K * cos(phi) + rotate_half(K) * sin(phi)
    """
    if not selected_spans:
        return {"delta": 0.0, "n_shifted": 0, "tokens_shifted": 0}

    delta = compute_adaptive_delta(
        query_pos, scale_mult=scale_mult, min_delta=min_delta, max_delta=max_delta
    )
    n_layers, mode = _iter_kv_layers(kv)
    l0 = int(n_layers * start_layer_frac)
    k_ref = _get_k_tensor(kv, min(l0, n_layers - 1), mode)
    head_dim = k_ref.shape[-1]
    half_dim = head_dim // 2

    inv_freq = (
        rope_theta.float()
        if torch.is_tensor(rope_theta)
        else 1.0 / (float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
    )
    g_nyq = compute_nyquist_weights(inv_freq, abs(delta), sharpness=sharpness)
    angles = float(delta) * g_nyq * inv_freq  # [half_dim]
    cos_full = torch.cos(torch.cat([angles, angles], dim=-1)).view(1, 1, 1, head_dim)
    sin_full = torch.sin(torch.cat([angles, angles], dim=-1)).view(1, 1, 1, head_dim)

    tokens_shifted = 0
    for li in range(l0, n_layers):
        k = _get_k_tensor(kv, li, mode)
        seq_len = k.shape[2]
        dev = k.device
        dtype = k.dtype
        c = cos_full.to(device=dev, dtype=torch.float32)
        s_sin = sin_full.to(device=dev, dtype=torch.float32)

        k_new = k.clone()
        layer_toks = 0
        for st, ed in selected_spans:
            sc = max(0, min(int(st), seq_len))
            ec = max(sc, min(int(ed), seq_len))
            if ec <= sc:
                continue
            seg = k_new[:, :, sc:ec, :].float()
            rot = seg * c + _rotate_half(seg) * s_sin
            k_new[:, :, sc:ec, :] = rot.to(dtype)
            layer_toks += ec - sc
        _set_k_tensor(kv, li, mode, k_new)
        if li == l0:
            tokens_shifted = layer_toks

    return {
        "delta": float(delta),
        "n_shifted": len(selected_spans),
        "tokens_shifted": int(tokens_shifted),
        "nyq_mean_g": float(g_nyq.mean().item()),
        "nyq_low_g": float(g_nyq[-1].item()) if half_dim > 0 else 0.0,
        "nyq_high_g": float(g_nyq[0].item()) if half_dim > 0 else 0.0,
    }


def select_hard_threshold_spans(
    hist_tool_spans: Sequence[Tuple[int, int]],
    span_pvals: np.ndarray,
    *,
    alpha_thresh: float,
    top1_only: bool = False,
) -> List[Tuple[int, int]]:
    """Pure hard-threshold selection on Conformal p-values (NO Markov lock, NO sigmoid)."""
    if not hist_tool_spans or len(span_pvals) == 0:
        return []
    if top1_only:
        idx = int(np.argmin(span_pvals))
        if float(span_pvals[idx]) < float(alpha_thresh):
            return [tuple(hist_tool_spans[idx])]
        return []
    return [
        tuple(sp)
        for sp, pv in zip(hist_tool_spans, span_pvals)
        if float(pv) < float(alpha_thresh)
    ]


def extract_hist_tool_spans(
    msgs: Sequence[Dict[str, Any]],
    msg_spans: Sequence[Tuple[int, int]],
    prefix_len: int,
) -> List[Tuple[int, int]]:
    """Extract historical tool-call / tool-response spans strictly before the final user turn."""
    last_user_idx = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1)
    spans: List[Tuple[int, int]] = []
    for i, (m, sp) in enumerate(zip(msgs, msg_spans)):
        if last_user_idx >= 0 and i >= last_user_idx:
            continue
        role = m.get("role")
        if role in ("system", "user"):
            continue
        s = max(0, min(int(sp[0]), prefix_len))
        e = max(s, min(int(sp[1]), prefix_len))
        if e > s:
            spans.append((s, e))
    return spans


@torch.no_grad()
def greedy_decode_from_kv(
    model: Any,
    tokenizer: Any,
    last_id: int,
    kv: Any,
    *,
    max_new_tokens: int = 256,
) -> str:
    dev = next(model.parameters()).device
    eos_ids = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, (list, tuple)):
            eos_ids.update(int(x) for x in tokenizer.eos_token_id)
        else:
            eos_ids.add(int(tokenizer.eos_token_id))
    cfg_eos = getattr(model.config, "eos_token_id", None)
    if cfg_eos is not None:
        if isinstance(cfg_eos, (list, tuple)):
            eos_ids.update(int(x) for x in cfg_eos)
        else:
            eos_ids.add(int(cfg_eos))
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    for tok_s in ("<|im_end|>", "<|eot_id|>"):
        if tok_s in vocab:
            eos_ids.add(int(vocab[tok_s]))

    cur = torch.tensor([[int(last_id)]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []
    for _ in range(max_new_tokens):
        out = model(input_ids=cur, past_key_values=kv, use_cache=True, logits_to_keep=1)
        kv = out.past_key_values
        nxt = int(out.logits[0, -1, :].argmax().item())
        if nxt in eos_ids:
            break
        gen_ids.append(nxt)
        cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
    return tokenizer.decode(gen_ids, skip_special_tokens=False)


# ---------------------------------------------------------------------------
# HistoFlow v2.1 Checkpoint Loader & Live Scorer
# ---------------------------------------------------------------------------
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
    return p_arr, {
        "n_spans": len(hist_tool_spans),
        "min_pval": float(p_arr.min()) if len(p_arr) else 1.0,
        "last_pval": float(p_arr[-1]) if len(p_arr) else 1.0,
    }


# ---------------------------------------------------------------------------
# Summary with Bootstrap 95% CI, Pareto Score, and Arg-Only Loss Diagnostics
# ---------------------------------------------------------------------------
def _bootstrap_ci(diff: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    if n == 0:
        return 0.0, 0.0
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1) * 100.0
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize_results(records: Sequence[Dict[str, Any]], arms: Sequence[str], title: str) -> None:
    print("=" * 124)
    print(title)
    print("=" * 124)
    view_deltas: Dict[str, Dict[str, float]] = {}

    for vw in ("polluted", "clean"):
        vrows = [r for r in records if r.get("view") == vw]
        if not vrows:
            continue
        view_deltas[vw] = {}
        print(f"\n[View: {vw} | N={len(vrows)}]")
        print(
            f"{'Arm':24s} | {'BehAcc':>7s} | {'dBeh vs Van [95% CI]':>24s} | {'W/L':>7s} | "
            f"{'ArgLoss':>7s} | {'ToolAcc':>7s} | {'Arg|T':>6s} | {'Trig%':>6s} | {'ms':>6s}"
        )
        print("-" * 124)
        van_beh = np.array([r["arms"]["vanilla"]["behavior_correct"] for r in vrows], dtype=np.float32)
        for arm in arms:
            if any(arm not in r["arms"] for r in vrows):
                continue
            beh = np.array([r["arms"][arm]["behavior_correct"] for r in vrows], dtype=np.float32)
            t_ok = np.array([r["arms"][arm]["tool_name_correct"] for r in vrows], dtype=np.float32)
            a_ok = np.array([r["arms"][arm]["arg_exact_match"] for r in vrows], dtype=np.float32)
            trig = np.mean([1.0 if r["arms"][arm]["triggered"] else 0.0 for r in vrows]) * 100.0
            ms = np.mean([float(r["arms"][arm]["latency_ms"]) for r in vrows])
            arg_given_t = (a_ok[t_ok > 0.5].mean() * 100.0) if (t_ok > 0.5).any() else 0.0
            if arm == "vanilla":
                print(
                    f"{arm:24s} | {beh.mean()*100:6.2f}% | {'---':>24s} | {'---':>7s} | "
                    f"{'---':>7s} | {t_ok.mean()*100:6.2f}% | {arg_given_t:5.1f}% | {trig:5.1f}% | {ms:6.0f}"
                )
            else:
                diff = beh - van_beh
                d_pp = float(diff.mean() * 100.0)
                lo, hi = _bootstrap_ci(diff)
                wins = int(((beh > 0.5) & (van_beh < 0.5)).sum())
                losses = int(((beh < 0.5) & (van_beh > 0.5)).sum())
                arg_only_loss = int(((beh < 0.5) & (van_beh > 0.5) & (t_ok > 0.5) & (a_ok < 0.5)).sum())
                view_deltas[vw][arm] = d_pp
                print(
                    f"{arm:24s} | {beh.mean()*100:6.2f}% | {d_pp:+7.2f} [{lo:+6.2f}, {hi:+6.2f}] | "
                    f"{wins:3d}/{losses:<3d} | {arg_only_loss:7d} | {t_ok.mean()*100:6.2f}% | "
                    f"{arg_given_t:5.1f}% | {trig:5.1f}% | {ms:6.0f}"
                )

    if "polluted" in view_deltas and "clean" in view_deltas:
        print("\n[Clean-Safe Pareto Ranking (Score = Polluted_dBeh + 2 * min(0, Clean_dBeh))]")
        print(f"{'Rank':>4s} | {'Arm':24s} | {'Polluted dBeh':>13s} | {'Clean dBeh':>10s} | {'Clean-Safe Score':>16s}")
        print("-" * 80)
        scored = []
        for arm in arms:
            if arm == "vanilla" or arm not in view_deltas["polluted"] or arm not in view_deltas["clean"]:
                continue
            pd = view_deltas["polluted"][arm]
            cd = view_deltas["clean"][arm]
            scored.append((pd + 2.0 * min(0.0, cd), arm, pd, cd))
        scored.sort(key=lambda x: x[0], reverse=True)
        for rk, (sc, arm, pd, cd) in enumerate(scored, 1):
            print(f"{rk:4d} | {arm:24s} | {pd:+12.2f}% | {cd:+9.2f}% | {sc:+16.2f}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="HistoFlow + Minimal Nyquist-Adaptive RoPE (Modules #2 & #5 ONLY)")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--repo-root", type=str, default="third_party/Contextpollute")
    ap.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    ap.add_argument("--arms", type=str, default=",".join(DEFAULT_ARMS))
    ap.add_argument("--views", type=str, default="polluted,clean")
    ap.add_argument("--start-layer-frac", type=float, default=0.15)
    ap.add_argument("--scale-mult", type=float, default=2.0)
    ap.add_argument("--min-delta", type=float, default=4096.0)
    ap.add_argument("--max-delta", type=float, default=16384.0)
    ap.add_argument("--nyquist-sharpness", type=float, default=3.0)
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

    if args.summarize_only:
        paths = [Path(p.strip()) for p in args.out.split(",") if p.strip()]
        recs: List[Dict[str, Any]] = []
        for p in paths:
            recs.extend(json.loads(line) for line in p.open(encoding="utf-8") if line.strip())
        summarize_results(
            recs,
            arms,
            f"HistoFlow + Nyquist-Adaptive RoPE (Modules #2 & #5 ONLY) OOD-600 — {args.model}",
        )
        return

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
                hist_tool_spans = extract_hist_tool_spans(msgs, msg_spans, len(prefix_ids))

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
                    hist_tool_spans,
                    tools,
                    extractor,
                    detector,
                    calibrator,
                    w_origin=w_origin,
                    w_current=w_current,
                )

                arm_res: Dict[str, Dict[str, Any]] = {}
                vanilla_txt: Optional[str] = None
                span_decode_cache: Dict[Tuple[Tuple[int, int], ...], Tuple[str, Dict[str, float]]] = {}

                for arm in arms:
                    t0 = time.perf_counter()
                    if arm == "vanilla" or not hist_tool_spans:
                        if vanilla_txt is not None:
                            txt, trig, meta = vanilla_txt, False, {}
                        else:
                            kv_c = clone_kv_to_device(base_kv, dev)
                            txt = greedy_decode_from_kv(
                                model, tokenizer, last_id, kv_c, max_new_tokens=args.max_new_tokens
                            )
                            free_kv(kv_c)
                            trig, meta = False, {}
                    elif arm in ARM_SPECS:
                        alpha_t, top1_only = ARM_SPECS[arm]
                        selected = select_hard_threshold_spans(
                            hist_tool_spans, span_pvals, alpha_thresh=alpha_t, top1_only=top1_only
                        )
                        if not selected:
                            txt = vanilla_txt or ""
                            trig = False
                            meta = {**hf_meta, "alpha": alpha_t, "n_shifted": 0, "skipped": "clean_bypass"}
                        else:
                            sel_key = tuple((int(s), int(e)) for s, e in selected)
                            if sel_key in span_decode_cache:
                                txt, rot_meta = span_decode_cache[sel_key]
                                trig = True
                                meta = {**hf_meta, **rot_meta, "alpha": alpha_t, "cached_span": True}
                            else:
                                kv_c = clone_kv_to_device(base_kv, dev)
                                rot_meta = apply_nyquist_adaptive_rope_inplace(
                                    kv_c,
                                    selected,
                                    query_pos=len(prefix_ids),
                                    rope_theta=rope_theta,
                                    start_layer_frac=args.start_layer_frac,
                                    scale_mult=args.scale_mult,
                                    min_delta=args.min_delta,
                                    max_delta=args.max_delta,
                                    sharpness=args.nyquist_sharpness,
                                )
                                txt = greedy_decode_from_kv(
                                    model, tokenizer, last_id, kv_c, max_new_tokens=args.max_new_tokens
                                )
                                free_kv(kv_c)
                                span_decode_cache[sel_key] = (txt, rot_meta)
                                trig = True
                                meta = {**hf_meta, **rot_meta, "alpha": alpha_t}
                    else:
                        raise ValueError(f"Unknown arm: {arm}")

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
        summarize_results(
            records,
            arms,
            f"HistoFlow + Nyquist-Adaptive RoPE (Modules #2 & #5 ONLY) OOD-600 — {args.model}",
        )


if __name__ == "__main__":
    main()
