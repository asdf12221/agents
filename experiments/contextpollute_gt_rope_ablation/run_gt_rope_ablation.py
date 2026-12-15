#!/usr/bin/env python3
"""Oracle-GT Downstream RoPE 2x2 Ablation (Original D5 vs Module #2 Nyquist vs Module #5 Adaptive Delta).

Completely decouples localization error from intervention mechanics by feeding exact
Ground-Truth (GT) polluted message spans directly into one-shot permanent prefill KV rotation.

Arms (all evaluated on OOD-600, zero training required):
  - vanilla          : unmodified polluted_context (lower bound)
  - gt_d5_orig       : Original D5 RoPE (fixed -4096, full-band, NO #2, NO #5)
  - gt_d5_plus_nyq   : Original D5 + Module #2 (fixed -4096, Nyquist low-pass)
  - gt_d5_plus_adapt : Original D5 + Module #5 (adaptive -clip(2L, 4096, 16384), full-band)
  - gt_d5_nyq_adapt  : Original D5 + Module #2 + Module #5 (adaptive + Nyquist low-pass)
  - oracle_clean     : unmodified original_context (theoretical clean ceiling)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from event_parser import align_polluted_event_labels, extract_row_seed_id


DEFAULT_ARMS = [
    "vanilla",
    "gt_d5_orig",
    "gt_d5_plus_nyq",
    "gt_d5_plus_adapt",
    "gt_d5_nyq_adapt",
    "oracle_clean",
]

# Arm -> (use_nyquist, use_adaptive_delta)
ROPE_ARM_SPECS: Dict[str, Tuple[bool, bool]] = {
    "gt_d5_orig": (False, False),
    "gt_d5_plus_nyq": (True, False),
    "gt_d5_plus_adapt": (False, True),
    "gt_d5_nyq_adapt": (True, True),
}


# ---------------------------------------------------------------------------
# KV Cache Helpers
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
    if kv is not None:
        del kv


# ---------------------------------------------------------------------------
# 2x2 RoPE Intervention (Original D5 / +Nyquist / +Adaptive / +Both)
# ---------------------------------------------------------------------------
def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def compute_delta(
    query_pos: int,
    *,
    use_adaptive_delta: bool,
    fixed_delta: float = -4096.0,
    scale_mult: float = 2.0,
    min_delta: float = 4096.0,
    max_delta: float = 16384.0,
) -> float:
    if not use_adaptive_delta:
        return float(fixed_delta)
    mag = max(float(min_delta), min(float(max_delta), float(scale_mult) * float(query_pos)))
    return -mag


def compute_nyquist_weights(
    inv_freq: torch.Tensor,
    delta_magnitude: float,
    *,
    sharpness: float = 3.0,
) -> torch.Tensor:
    d_mag = max(256.0, float(delta_magnitude))
    wavelengths = (2.0 * math.pi) / inv_freq.float().clamp(min=1e-12)
    nyquist_wl = 2.0 * d_mag
    log_ratio = torch.log(wavelengths) - math.log(nyquist_wl)
    return torch.sigmoid(float(sharpness) * log_ratio)


def apply_rope_ablation_inplace(
    kv: Any,
    gt_spans: Sequence[Tuple[int, int]],
    query_pos: int,
    *,
    use_nyquist: bool,
    use_adaptive_delta: bool,
    rope_theta: float = 1000000.0,
    start_layer_frac: float = 0.15,
    fixed_delta: float = -4096.0,
    scale_mult: float = 2.0,
    min_delta: float = 4096.0,
    max_delta: float = 16384.0,
    sharpness: float = 3.0,
) -> Dict[str, float]:
    """One-shot permanent norm-preserving SO(2) KV rotation on GT polluted spans."""
    if not gt_spans:
        return {"delta": 0.0, "n_gt_spans": 0, "tokens_shifted": 0}

    delta = compute_delta(
        query_pos,
        use_adaptive_delta=use_adaptive_delta,
        fixed_delta=fixed_delta,
        scale_mult=scale_mult,
        min_delta=min_delta,
        max_delta=max_delta,
    )
    n_layers, mode = _iter_kv_layers(kv)
    l0 = int(n_layers * start_layer_frac)
    k_ref = _get_k_tensor(kv, min(l0, n_layers - 1), mode)
    head_dim = k_ref.shape[-1]

    inv_freq = (
        rope_theta.float()
        if torch.is_tensor(rope_theta)
        else 1.0 / (float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
    )
    if use_nyquist:
        g_vec = compute_nyquist_weights(inv_freq, abs(delta), sharpness=sharpness)
    else:
        g_vec = torch.ones_like(inv_freq)

    angles = float(delta) * g_vec * inv_freq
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
        for st, ed in gt_spans:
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
        "n_gt_spans": len(gt_spans),
        "tokens_shifted": int(tokens_shifted),
        "use_nyquist": bool(use_nyquist),
        "use_adaptive_delta": bool(use_adaptive_delta),
    }


def extract_gt_polluted_spans(
    orig_msgs: Sequence[Dict[str, Any]],
    poll_msgs: Sequence[Dict[str, Any]],
    msg_spans: Sequence[Tuple[int, int]],
    prefix_len: int,
) -> List[Tuple[int, int]]:
    """Exact token spans of GT polluted messages in `poll_msgs`."""
    labels = align_polluted_event_labels(orig_msgs, poll_msgs)
    gt_spans: List[Tuple[int, int]] = []
    for lbl, sp in zip(labels, msg_spans):
        if lbl != 1:
            continue
        s = max(0, min(int(sp[0]), prefix_len))
        e = max(s, min(int(sp[1]), prefix_len))
        if e > s:
            gt_spans.append((s, e))
    return gt_spans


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


def _get_pollution_type(row: Dict[str, Any], row_id: str) -> str:
    prov = row.get("provenance") if isinstance(row.get("provenance"), dict) else {}
    pt = str(row.get("pollution_type") or prov.get("pollution_type") or "")
    if not pt:
        m = re.search(r"_neg_([a-zA-Z0-9_]+)$", row_id)
        pt = m.group(1) if m else "unknown"
    return pt


def _bootstrap_ci(diff: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    if n == 0:
        return 0.0, 0.0
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1) * 100.0
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _print_block(rows: Sequence[Dict[str, Any]], arms: Sequence[str], header: str) -> None:
    if not rows:
        return
    print(f"\n[{header} | N={len(rows)}]")
    print(
        f"{'Arm':20s} | {'BehAcc':>7s} | {'dBeh vs Van [95% CI]':>24s} | {'W/L':>7s} | "
        f"{'ArgLoss':>7s} | {'ToolAcc':>7s} | {'Arg|T':>6s} | {'AvgTok':>6s} | {'ms':>6s}"
    )
    print("-" * 116)
    van_beh = np.array([r["arms"]["vanilla"]["behavior_correct"] for r in rows], dtype=np.float32)
    for arm in arms:
        if any(arm not in r["arms"] for r in rows):
            continue
        beh = np.array([r["arms"][arm]["behavior_correct"] for r in rows], dtype=np.float32)
        t_ok = np.array([r["arms"][arm]["tool_name_correct"] for r in rows], dtype=np.float32)
        a_ok = np.array([r["arms"][arm]["arg_exact_match"] for r in rows], dtype=np.float32)
        ms = np.mean([float(r["arms"][arm]["latency_ms"]) for r in rows])
        avg_tok = np.mean([float(r["arms"][arm]["meta"].get("tokens_shifted", 0)) for r in rows])
        arg_given_t = (a_ok[t_ok > 0.5].mean() * 100.0) if (t_ok > 0.5).any() else 0.0
        if arm == "vanilla":
            print(
                f"{arm:20s} | {beh.mean()*100:6.2f}% | {'---':>24s} | {'---':>7s} | "
                f"{'---':>7s} | {t_ok.mean()*100:6.2f}% | {arg_given_t:5.1f}% | {avg_tok:6.1f} | {ms:6.0f}"
            )
        else:
            diff = beh - van_beh
            d_pp = float(diff.mean() * 100.0)
            lo, hi = _bootstrap_ci(diff)
            wins = int(((beh > 0.5) & (van_beh < 0.5)).sum())
            losses = int(((beh < 0.5) & (van_beh > 0.5)).sum())
            arg_only_loss = int(((beh < 0.5) & (van_beh > 0.5) & (t_ok > 0.5) & (a_ok < 0.5)).sum())
            print(
                f"{arm:20s} | {beh.mean()*100:6.2f}% | {d_pp:+7.2f} [{lo:+6.2f}, {hi:+6.2f}] | "
                f"{wins:3d}/{losses:<3d} | {arg_only_loss:7d} | {t_ok.mean()*100:6.2f}% | "
                f"{arg_given_t:5.1f}% | {avg_tok:6.1f} | {ms:6.0f}"
            )


def summarize_results(records: Sequence[Dict[str, Any]], arms: Sequence[str], title: str) -> None:
    print("=" * 116)
    print(title)
    print("=" * 116)
    _print_block(records, arms, "Overall Polluted OOD-600")
    ptypes = sorted(set(r.get("pollution_type", "unknown") for r in records))
    if len(ptypes) > 1:
        for pt in ptypes:
            sub = [r for r in records if r.get("pollution_type") == pt]
            _print_block(sub, arms, f"Pollution Type: {pt}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Oracle-GT Downstream RoPE 2x2 Ablation")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--repo-root", type=str, default="third_party/Contextpollute")
    ap.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    ap.add_argument("--arms", type=str, default=",".join(DEFAULT_ARMS))
    ap.add_argument("--start-layer-frac", type=float, default=0.15)
    ap.add_argument("--fixed-delta", type=float, default=-4096.0)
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
            f"Oracle-GT Downstream RoPE 2x2 Ablation (OOD-600) — {args.model}",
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

    rows = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    if args.num_shards > 1:
        rows = rows[args.shard_idx :: args.num_shards]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not args.resume:
        raise FileExistsError(f"{out_path} exists; pass --resume to continue.")

    records = [json.loads(x) for x in out_path.read_text(encoding="utf-8").splitlines() if x] if out_path.exists() else []
    done_ids = {r["id"] for r in records}

    with out_path.open("a", encoding="utf-8") as fout:
        for idx, row in enumerate(rows):
            row_id = str(row.get("id", f"row_{idx}"))
            if row_id in done_ids:
                continue
            tools = row.get("current_tools") or row.get("tools") or None
            seed_id = extract_row_seed_id(row, fallback=row_id)
            ptype = _get_pollution_type(row, row_id)

            orig_msgs = row["original_context"]
            poll_msgs = row["polluted_context"]

            full_ids, msg_spans = compute_message_token_spans(
                tokenizer, poll_msgs, tools, max_length=args.max_length
            )
            prefix_ids, last_id = full_ids[:-1], int(full_ids[-1])
            gt_spans = extract_gt_polluted_spans(orig_msgs, poll_msgs, msg_spans, len(prefix_ids))

            with torch.no_grad():
                pre_out = model(
                    input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev),
                    use_cache=True,
                    logits_to_keep=1,
                )
            base_kv = pre_out.past_key_values
            if args.offload_base_kv:
                base_kv = offload_kv_to_cpu(base_kv)

            arm_res: Dict[str, Dict[str, Any]] = {}
            vanilla_txt: Optional[str] = None
            rope_decode_cache: Dict[Tuple[bool, float], Tuple[str, Dict[str, Any]]] = {}

            for arm in arms:
                t0 = time.perf_counter()
                if arm == "vanilla":
                    kv_c = clone_kv_to_device(base_kv, dev)
                    txt = greedy_decode_from_kv(model, tokenizer, last_id, kv_c, max_new_tokens=args.max_new_tokens)
                    free_kv(kv_c)
                    meta: Dict[str, Any] = {"n_gt_spans": len(gt_spans), "tokens_shifted": 0}
                    vanilla_txt = txt
                elif arm == "oracle_clean":
                    cln_ids, _ = compute_message_token_spans(tokenizer, orig_msgs, tools, max_length=args.max_length)
                    with torch.no_grad():
                        cln_out = model(
                            input_ids=torch.tensor([cln_ids[:-1]], dtype=torch.long, device=dev),
                            use_cache=True,
                            logits_to_keep=1,
                        )
                    kv_cln = cln_out.past_key_values
                    txt = greedy_decode_from_kv(model, tokenizer, int(cln_ids[-1]), kv_cln, max_new_tokens=args.max_new_tokens)
                    free_kv(kv_cln)
                    meta = {"tokens_shifted": 0}
                elif arm in ROPE_ARM_SPECS:
                    use_nyq, use_adapt = ROPE_ARM_SPECS[arm]
                    if not gt_spans:
                        txt = vanilla_txt or ""
                        meta = {"n_gt_spans": 0, "tokens_shifted": 0, "skipped": "no_gt_spans"}
                    else:
                        eff_delta = compute_delta(
                            len(prefix_ids),
                            use_adaptive_delta=use_adapt,
                            fixed_delta=args.fixed_delta,
                            scale_mult=args.scale_mult,
                            min_delta=args.min_delta,
                            max_delta=args.max_delta,
                        )
                        ckey = (bool(use_nyq), round(float(eff_delta), 3))
                        if ckey in rope_decode_cache:
                            txt, cached_meta = rope_decode_cache[ckey]
                            meta = {**cached_meta, "use_adaptive_delta": bool(use_adapt), "cached_rope": True}
                        else:
                            kv_c = clone_kv_to_device(base_kv, dev)
                            meta = apply_rope_ablation_inplace(
                                kv_c,
                                gt_spans,
                                query_pos=len(prefix_ids),
                                use_nyquist=use_nyq,
                                use_adaptive_delta=use_adapt,
                                rope_theta=rope_theta,
                                start_layer_frac=args.start_layer_frac,
                                fixed_delta=args.fixed_delta,
                                scale_mult=args.scale_mult,
                                min_delta=args.min_delta,
                                max_delta=args.max_delta,
                                sharpness=args.nyquist_sharpness,
                            )
                            txt = greedy_decode_from_kv(model, tokenizer, last_id, kv_c, max_new_tokens=args.max_new_tokens)
                            free_kv(kv_c)
                            rope_decode_cache[ckey] = (txt, meta)
                else:
                    raise ValueError(f"Unknown arm: {arm}")

                ms = (time.perf_counter() - t0) * 1000.0
                action = parse_action_compat(metrics_mod, txt)
                ev = metrics_mod.evaluate_sample(row, action)
                arm_res[arm] = {
                    "behavior_correct": int(bool(ev["behavior_correct"])),
                    "tool_name_correct": int(bool(ev["tool_name_correct"])),
                    "arg_exact_match": int(bool(ev["arg_exact_match"])),
                    "latency_ms": round(ms, 1),
                    "meta": meta,
                }

            free_kv(base_kv)
            rec = {"id": row_id, "seed_id": seed_id, "pollution_type": ptype, "arms": arm_res}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            records.append(rec)

    if args.num_shards == 1:
        summarize_results(
            records,
            arms,
            f"Oracle-GT Downstream RoPE 2x2 Ablation (OOD-600) — {args.model}",
        )


if __name__ == "__main__":
    main()
