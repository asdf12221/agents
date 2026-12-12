#!/usr/bin/env python3
"""V15: Phase-Adaptive Reversible RoPE Access Control (Arms A–F + E2) on Polluted & Clean Views.

Implements decoding-time dynamic reversible RoPE access control:
  K'_i(t) = R(-4096 * p_i * g(t)) K_i
where transitions happen IN-PLACE via exact algebraic differential rotation:
  K'' = R((g_new - g_old) * (-4096) * p_i) K'   (~4 ms, zero re-prefill, zero extra KV copy).

Arms evaluated on BOTH `polluted_context` and `original_context` (Clean View):
  - A_vanilla:            Unintervened baseline (g = 0 throughout)
  - B_d5_full:            Static D5 (g = 1.0 throughout)
  - C_fixed_step8:        g = 1.0 for first 8 generated tokens -> g = 0.0 (fixed-step baseline)
  - D_v15_full_restore:   g = 1.0 during tool selection -> g = 0.0 right after `"arguments": {`
  - E_v15_half_restore:   g = 1.0 during tool selection -> g = 0.5 right after `"arguments": {`
  - E2_v15_conf_adaptive: g = 1.0 during tool selection -> g_arg(p_i) = 0.5 * p_i^2 at `"arguments": {`
  - F_reverse_arg_only:   Reverse causal control: g = 0.0 during tool selection -> g = 1.0 ONLY at `"arguments": {`

Supports BOTH legacy `d3_listwise_gate.pt` AND new `d3_v2_clean_calibrated.pt` (with PresenceGate).
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from d3_v2_clean_calibrated import load_d3_v2_bundle, score_units_d3_v2

ALL_V15_ARMS: Tuple[str, ...] = (
    "A_vanilla",
    "B_d5_full",
    "C_fixed_step8",
    "D_v15_full_restore",
    "E_v15_half_restore",
    "E2_v15_conf_adaptive",
    "F_reverse_arg_only",
)

# Matches Qwen3/Hermes `"arguments": {` or Llama `"parameters": {` (also tolerant of spaces/newlines)
_ARG_PHASE_RE = re.compile(
    r'\{\s*"name"\s*:\s*"(?:[^"\\]|\\.)+"\s*,\s*"(?:arguments|parameters)"\s*:\s*\{',
    re.IGNORECASE,
)


class ToolCallPhaseDetector:
    """Streaming detector firing on the exact decoding step where Tool-Name ends and Arguments begin."""

    def __init__(self) -> None:
        self.buffer: str = ""
        self.triggered: bool = False
        self.trigger_step: int = -1

    def feed(self, token_text: str, step: int) -> bool:
        """Return True ONLY on the single transition step entering the Argument-Generation phase."""
        if self.triggered:
            return False
        self.buffer += token_text
        if _ARG_PHASE_RE.search(self.buffer) is not None:
            self.triggered = True
            self.trigger_step = int(step)
            return True
        return False


# =============================================================================
# KV-Cache Helpers & Exact Differential Reversible RoPE Operator
# =============================================================================
def _iter_kv(kv: Any) -> Tuple[int, str]:
    if hasattr(kv, "layers"):
        return len(kv.layers), "layers"
    if hasattr(kv, "key_cache"):
        return len(kv.key_cache), "dynamic"
    return len(kv), "tuple"


def _get_k(kv: Any, li: int, mode: str) -> torch.Tensor:
    if mode == "layers":
        return kv.layers[li].keys
    if mode == "dynamic":
        return kv.key_cache[li]
    return kv[li][0]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _free_kv(cache_obj: Any) -> None:
    if cache_obj is not None:
        if hasattr(cache_obj, "layers"):
            for ly in cache_obj.layers:
                ly.keys = None
                ly.values = None
        elif hasattr(cache_obj, "key_cache"):
            cache_obj.key_cache.clear()
            cache_obj.value_cache.clear()
    del cache_obj
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _offload_kv_to_cpu(cache_obj: Any) -> Any:
    if hasattr(cache_obj, "layers"):
        for ly in cache_obj.layers:
            if ly.keys is not None:
                ly.keys = ly.keys.detach().cpu()
                ly.values = ly.values.detach().cpu()
    elif hasattr(cache_obj, "key_cache"):
        for i in range(len(cache_obj.key_cache)):
            cache_obj.key_cache[i] = cache_obj.key_cache[i].detach().cpu()
            cache_obj.value_cache[i] = cache_obj.value_cache[i].detach().cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cache_obj


def _clone_kv_to_device(src: Any, device: torch.device, clone_fn: Any) -> Any:
    dst = clone_fn(src)
    if hasattr(dst, "layers"):
        for ly in dst.layers:
            if ly.keys is not None and ly.keys.device != device:
                ly.keys = ly.keys.to(device)
                ly.values = ly.values.to(device)
    elif hasattr(dst, "key_cache"):
        for i in range(len(dst.key_cache)):
            if dst.key_cache[i].device != device:
                dst.key_cache[i] = dst.key_cache[i].to(device)
                dst.value_cache[i] = dst.value_cache[i].to(device)
    return dst


@torch.no_grad()
def apply_differential_rope_inplace(
    past_key_values: Any,
    span_deltas: Sequence[Tuple[Tuple[int, int], float]],
    *,
    rope_theta: float = 1000000.0,
    start_layer_frac: float = 0.15,
    inv_freq: Optional[torch.Tensor] = None,
) -> None:
    """Apply exact in-place fp32-computed RoPE rotation `R(delta_i)` to each span `[s, e)`."""
    if not span_deltas:
        return
    n_layers, mode = _iter_kv(past_key_values)
    l0 = int(n_layers * start_layer_frac)
    head_dim = _get_k(past_key_values, l0, mode).shape[-1]
    freqs_cpu = (
        inv_freq.detach().float().cpu()
        if inv_freq is not None
        else 1.0 / (float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
    )

    rotations = {}
    for li in range(l0, n_layers):
        kt = _get_k(past_key_values, li, mode)
        seq_len = kt.shape[2]
        if kt.device not in rotations:
            freqs_dev = freqs_cpu.to(device=kt.device)
            angles_for_spans = []
            for span, delta_val in span_deltas:
                if abs(float(delta_val)) < 1e-6:
                    continue
                angles = float(delta_val) * freqs_dev
                emb = torch.cat([angles, angles]).view(1, 1, 1, head_dim)
                angles_for_spans.append((span, emb.cos(), emb.sin()))
            rotations[kt.device] = angles_for_spans
        for (ts, te), cos_v, sin_v in rotations[kt.device]:
            s, e = max(0, int(ts)), min(seq_len, int(te))
            if s < e:
                k_seg = kt[:, :, s:e, :].float()
                k_rot = k_seg * cos_v + _rotate_half(k_seg) * sin_v
                kt[:, :, s:e, :].copy_(k_rot.to(kt.dtype))


@torch.inference_mode()
def decode_v15_arm(
    model: Any,
    tok: Any,
    last_token_id: int,
    cache: Any,
    active_spans: Sequence[Tuple[Tuple[int, int], float]],
    *,
    arm_name: str,
    base_delta: float = -4096.0,
    rope_theta: float = 1000000.0,
    start_layer_frac: float = 0.15,
    fixed_revert_step: int = 8,
    max_new_tokens: int = 192,
    inv_freq: Optional[torch.Tensor] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Run greedy decoding for any V15 arm (A–F + E2) with exact in-place phase transitions."""
    dev = model.device
    eos_ids = set(tok.eos_token_id if isinstance(tok.eos_token_id, list) else [tok.eos_token_id])
    for extra in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(extra)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    # Track current applied shift per span so transitions are exact differential rotations
    cur_shifts = [0.0 for _ in active_spans]

    def _transition_to(target_g_fn: Any) -> float:
        if not active_spans:
            return 0.0
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        diffs: List[Tuple[Tuple[int, int], float]] = []
        for idx, (sp, prob) in enumerate(active_spans):
            target_shift = float(base_delta) * float(prob) * float(target_g_fn(prob))
            diff = target_shift - cur_shifts[idx]
            if abs(diff) > 1e-6:
                diffs.append((sp, diff))
                cur_shifts[idx] = target_shift
        if diffs:
            apply_differential_rope_inplace(
                cache, diffs, rope_theta=rope_theta, start_layer_frac=start_layer_frac, inv_freq=inv_freq
            )
        if diffs and dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return (time.perf_counter() - t0) * 1000.0

    rot_ms = 0.0
    # Initial Phase-0 (Decision & Tool Name) rotation
    if arm_name in ("B_d5_full", "C_fixed_step8", "D_v15_full_restore", "E_v15_half_restore", "E2_v15_conf_adaptive"):
        rot_ms += _transition_to(lambda _p: 1.0)

    detector = ToolCallPhaseDetector()
    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []
    phase_triggered = False
    trigger_step = -1

    with torch.no_grad():
        for step in range(max_new_tokens):
            # Fixed-step transition (Arm C)
            if arm_name == "C_fixed_step8" and step == fixed_revert_step and not phase_triggered:
                rot_ms += _transition_to(lambda _p: 0.0)
                phase_triggered = True
                trigger_step = step

            out = model(input_ids=cur_token, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            cur_token = torch.tensor([[nxt]], dtype=torch.long, device=dev)

            # Semantic Phase-1 transition right after `"arguments": {` (Arms D, E, E2, F)
            if arm_name in ("D_v15_full_restore", "E_v15_half_restore", "E2_v15_conf_adaptive", "F_reverse_arg_only"):
                tok_piece = tok.decode([nxt], skip_special_tokens=False)
                if detector.feed(tok_piece, step):
                    phase_triggered = True
                    trigger_step = step
                    if arm_name == "D_v15_full_restore":
                        rot_ms += _transition_to(lambda _p: 0.0)
                    elif arm_name == "E_v15_half_restore":
                        rot_ms += _transition_to(lambda _p: 0.5)
                    elif arm_name == "E2_v15_conf_adaptive":
                        rot_ms += _transition_to(lambda p: 0.5 * (float(p) ** 2))
                    elif arm_name == "F_reverse_arg_only":
                        rot_ms += _transition_to(lambda _p: 1.0)

    return tok.decode(gen_ids, skip_special_tokens=True), {
        "rot_ms": round(rot_ms, 2),
        "n_tokens": len(gen_ids),
        "phase_triggered": bool(phase_triggered),
        "trigger_step": int(trigger_step),
    }


def _paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(a)
    diff = a.astype(np.float64) - b.astype(np.float64)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1) * 100.0
    return {
        "delta_pp": round(float(diff.mean() * 100.0), 2),
        "ci95_low_pp": round(float(np.percentile(means, 2.5)), 2),
        "ci95_high_pp": round(float(np.percentile(means, 97.5)), 2),
        "wins": int(((a == 1) & (b == 0)).sum()),
        "losses": int(((a == 0) & (b == 1)).sum()),
    }


def run_v15(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    sys.path.insert(0, str(Path(args.v9_dir).resolve()))

    from run_contextpollute_dual_gate_probe import compute_message_token_spans, get_decoder_layers, get_pre_mlp_module
    from run_contextpollute_gated_eval import build_atomic_tool_turns, clone_kv_cache, load_official_metrics, parse_action_compat
    from d3_rope_unified import load_d3_gate_bundle, score_units_d3, select_d3_units

    active_arms = list(ALL_V15_ARMS) if args.arms.lower() == "all" else [a.strip() for a in args.arms.split(",") if a.strip()]
    active_views = [v.strip() for v in args.views.split(",") if v.strip()]
    if not active_arms or len(set(active_arms)) != len(active_arms) or set(active_arms) - set(ALL_V15_ARMS):
        raise ValueError(f"Invalid intervention arms: {active_arms}")
    if not active_views or len(set(active_views)) != len(active_views) or set(active_views) - {"clean", "polluted"}:
        raise ValueError(f"Invalid views: {active_views}")
    if not 0 <= args.shard_idx < args.num_shards:
        raise ValueError("Invalid shard index")
    metrics_mod = load_official_metrics(Path(args.repo_root))
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    dec_layer = int(bundle.get("decision_layer", bundle.get("dec_layer")))

    use_v2 = bool(args.d3_v2_ckpt)
    if use_v2:
        d3_bundle = load_d3_v2_bundle(args.d3_v2_ckpt)
        pres_thresh = float(args.presence_threshold if args.presence_threshold >= 0 else d3_bundle["recommended_presence_threshold"])
    else:
        d3_bundle = load_d3_gate_bundle(args.d3_ckpt)
        pres_thresh = 0.0

    d3_rcpt_layers = [int(x) for x in d3_bundle["rcpt_layers"]]
    hook_layers = sorted(set([dec_layer] + d3_rcpt_layers))

    rows = [json.loads(l) for l in Path(args.data).open(encoding="utf-8") if l.strip()]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    shard_rows = [r for i, r in enumerate(rows) if (i % args.num_shards) == args.shard_idx]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": args.device},
        attn_implementation="sdpa",
        trust_remote_code=True,
        local_files_only=True,
    )
    model.eval()
    dev = model.device
    dec_layers = get_decoder_layers(model)
    rope_params = getattr(model.config, "rope_parameters", None)
    rope_theta = float(
        (rope_params.get("rope_theta") if isinstance(rope_params, dict) and "rope_theta" in rope_params else None)
        or getattr(model.config, "rope_theta", 1000000.0)
    )
    base_m = getattr(model, "model", model)
    rot_emb = getattr(base_m, "rotary_emb", None)
    inv_freq = rot_emb.inv_freq.detach().float().cpu().clone() if (rot_emb is not None and hasattr(rot_emb, "inv_freq")) else None

    probe_buf: Dict[int, torch.Tensor] = {}
    cap_probe = [False]
    handles = []
    for li in hook_layers:
        def _mk(idx: int):
            def _h(_m, inp):
                if cap_probe[0] and inp:
                    probe_buf[idx] = inp[0][0].detach().to(torch.float32).cpu()
            return _h
        handles.append(get_pre_mlp_module(dec_layers[li]).register_forward_pre_hook(_mk(li)))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    def _prefill_and_detect(msgs: Sequence[Dict[str, Any]], tools: Any):
        full_ids, msg_spans = compute_message_token_spans(tok, msgs, tools, max_length=args.max_length)
        if len(full_ids) < 2 or (args.max_length > 0 and len(full_ids) > args.max_length):
            raise ValueError(f"Unsupported prompt length: {len(full_ids)}")
        prefix_ids, last_id = full_ids[:-1], full_ids[-1]
        prefix_len = len(prefix_ids)
        probe_buf.clear()
        cap_probe[0] = True
        with torch.inference_mode():
            pre_out = model(input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev), use_cache=True, logits_to_keep=1)
        kv = pre_out.past_key_values
        d3_h = [probe_buf[li].clone() for li in d3_rcpt_layers]

        c_q = clone_kv_cache(kv)
        probe_buf.clear()
        with torch.inference_mode():
            model(input_ids=torch.tensor([[last_id]], dtype=torch.long, device=dev), past_key_values=c_q, use_cache=False, logits_to_keep=1)
        _free_kv(c_q)
        cap_probe[0] = False
        hq_dec = F.normalize(probe_buf[dec_layer][-1], p=2, dim=-1)
        hq_d3 = [probe_buf[li][-1].clone() for li in d3_rcpt_layers]
        probe_buf.clear()
        if args.offload_base_kv:
            kv = _offload_kv_to_cpu(kv)

        p_call = float(torch.sigmoid(hq_dec @ bundle["decision_weight"].float() + float(bundle["decision_bias"])).item())
        if use_v2:
            scored, p_pres = score_units_d3_v2(
                msgs, msg_spans, prefix_len, d3_h, d3_bundle["full_gate"], d3_bundle["full_presence"],
                build_atomic_tool_turns, hq_list=hq_d3,
            )
            sel = select_d3_units(scored, threshold=float(args.d3_threshold), max_units=0)
            active = sel if (p_call >= args.call_threshold and p_pres >= pres_thresh) else []
        else:
            scored = score_units_d3(msgs, msg_spans, prefix_len, d3_h, d3_bundle["full_gate"], build_atomic_tool_turns, hq_list=hq_d3)
            p_pres = 1.0
            sel = select_d3_units(scored, threshold=float(args.d3_threshold), max_units=0)
            active = sel if (p_call >= args.call_threshold) else []
        return kv, last_id, p_call, p_pres, active

    try:
        with out_path.open("x", encoding="utf-8") as fout:
            for local_i, row in enumerate(shard_rows):
                tools = row.get("current_tools") or row.get("tools") or None
                rec: Dict[str, Any] = {
                    "sample_id": row["id"],
                    "seed_id": row["provenance"]["seed_id"],
                    "detector": "d3_v2" if use_v2 else "d3_legacy",
                    "presence_threshold": pres_thresh,
                    "views": {},
                }

                for view_name, ctx_key in (("polluted", "polluted_context"), ("clean", "original_context")):
                    if view_name not in active_views:
                        continue
                    res = _prefill_and_detect(row[ctx_key], tools)
                    kv_base, last_id, p_call, p_pres, active_spans = res
                    view_arms: Dict[str, Any] = {}
                    for arm in active_arms:
                        t0 = time.perf_counter()
                        c = _clone_kv_to_device(kv_base, dev, clone_kv_cache)
                        raw_txt, dmeta = decode_v15_arm(
                            model, tok, last_id, c, active_spans,
                            arm_name=arm, base_delta=float(args.delta_pos),
                            rope_theta=rope_theta, start_layer_frac=args.start_layer_frac,
                            fixed_revert_step=int(args.fixed_step), max_new_tokens=args.max_new_tokens,
                            inv_freq=inv_freq,
                        )
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        _free_kv(c)
                        parsed = parse_action_compat(metrics_mod, raw_txt)
                        ev = metrics_mod.evaluate_sample(row, parsed)
                        view_arms[arm] = {
                            "raw": raw_txt,
                            "latency_ms": round(dt_ms, 2),
                            "meta": dmeta,
                            "eval": ev,
                        }
                    _free_kv(kv_base)
                    rec["views"][view_name] = {
                        "p_call": round(p_call, 4),
                        "p_presence": round(p_pres, 4),
                        "n_triggered_spans": len(active_spans),
                        "arms": view_arms,
                    }

                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                if (local_i + 1) % 20 == 0 or (local_i + 1) == len(shard_rows):
                    gc.collect()
                    print(f"[V15 shard {args.shard_idx}] {local_i + 1}/{len(shard_rows)} ({time.perf_counter() - t_start:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()


def summarize_v15(path, args):
    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    from run_contextpollute_gated_eval import load_official_metrics
    metrics = load_official_metrics(Path(args.repo_root))
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    data = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    expected = [r["id"] for r in (data[:args.max_samples] if args.max_samples else data)]
    by_id = {r["sample_id"]: r for r in rows}
    if not expected or len(set(expected)) != len(expected) or len(by_id) != len(rows) or set(expected) != set(by_id):
        raise ValueError("Merged predictions must contain every expected ID exactly once")
    rows = [by_id[i] for i in expected]
    views = [v.strip() for v in args.views.split(",")]
    arms = list(ALL_V15_ARMS) if args.arms == "all" else [a.strip() for a in args.arms.split(",")]
    if any(set(r["views"]) != set(views) or any(set(v["arms"]) != set(arms) for v in r["views"].values()) for r in rows):
        raise ValueError("Incomplete or mismatched arms/views")
    if len({(r["detector"], r["presence_threshold"]) for r in rows}) != 1:
        raise ValueError("Mixed detectors or thresholds")
    report = {"n": len(rows), "detector": rows[0]["detector"],
              "presence_threshold": rows[0]["presence_threshold"], "views": {}}
    for view in views:
        vs = [r["views"][view] for r in rows]
        trig = sum(v["n_triggered_spans"] > 0 for v in vs)
        section = {"triggered_n": trig, "arms": {}}
        report["views"][view] = section
        print(f"\n{view} | {trig}/{len(vs)} triggered")
        for arm in arms:
            records = [v["arms"][arm] for v in vs]
            evs = [r["eval"] for r in records]
            m = metrics._metrics_for_subset(evs)
            exact = m.get("arg_exact_match_on_correct_name")
            steps = [r["meta"]["trigger_step"] for r in records if r["meta"]["phase_triggered"]]
            arm_report = {k: m.get(k) for k in ("behavior_acc_macro", "behavior_acc_micro", "tool_name_acc_on_call",
                          "call_n", "correct_name_n", "arg_exact_match_on_correct_name", "decision_acc",
                          "arg_f1_on_call_correct_name")}
            call_f1 = [e["arg_f1"] for e in evs if e["arg_f1"] is not None]
            arm_report.update(arg_f1_on_gold_call=float(np.mean(call_f1)) if call_f1 else None,
                              mean_latency_ms=float(np.mean([r["latency_ms"] for r in records])),
                              phase_trigger_n=len(steps), mean_trigger_step=float(np.mean(steps)) if steps else None,
                              mean_rotation_ms=float(np.mean([r["meta"]["rot_ms"] for r in records])))
            if "A_vanilla" in arms and arm != "A_vanilla":
                base = [v["arms"]["A_vanilla"]["eval"] for v in vs]
                hits = lambda es: np.asarray([e["behavior_correct"] for e in es], dtype=int)
                paired = _paired_bootstrap(hits(evs), hits(base))
                counts = {f"{k}_{d}": 0 for k in ("tool", "arg", "answer") for d in ("fix", "harm")}
                for e, b in zip(evs, base):
                    if e["behavior_correct"] == b["behavior_correct"]:
                        continue
                    direction, err = ("fix", b) if e["behavior_correct"] else ("harm", e)
                    kind = "answer" if err["tool_name_correct"] is None else ("arg" if err["tool_name_correct"] else "tool")
                    counts[f"{kind}_{direction}"] += 1
                arm_report["paired_micro_vs_vanilla"] = {**paired, **counts}
            section["arms"][arm] = arm_report
            print(f"{arm:23s} BehMac={m['behavior_acc_macro']:.2%}  Arg|Tool={exact}  PhaseN={len(steps)}")
    path.with_suffix(".summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, default="third_party/Contextpollute/data/test_ood_600.jsonl")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--bundle", type=str, default="")
    p.add_argument("--d3-ckpt", type=str, default="", help="Legacy d3_listwise_gate.pt")
    p.add_argument("--d3-v2-ckpt", type=str, default="", help="New d3_v2_clean_calibrated.pt (overrides --d3-ckpt)")
    p.add_argument("--presence-threshold", type=float, default=-1.0, help="Override Stage-0.5 PresenceGate threshold (-1 uses ckpt default)")
    p.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    p.add_argument("--v9-dir", type=str, default="experiments/contextpollute_v9_d3_rope")
    p.add_argument("--repo-root", type=str, default="third_party/Contextpollute")
    p.add_argument("--arms", type=str, default="all")
    p.add_argument("--views", type=str, default="polluted,clean")
    p.add_argument("--delta-pos", type=float, default=-4096.0)
    p.add_argument("--fixed-step", type=int, default=8)
    p.add_argument("--start-layer-frac", type=float, default=0.15)
    p.add_argument("--d3-threshold", type=float, default=0.50)
    p.add_argument("--call-threshold", type=float, default=0.50)
    p.add_argument("--max-length", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--offload-base-kv", action="store_true")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    if args.summarize_only:
        summarize_v15(Path(args.out), args)
    else:
        run_v15(args)


if __name__ == "__main__":
    main()
