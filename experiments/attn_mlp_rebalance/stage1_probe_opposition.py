#!/usr/bin/env python3
"""Stage 1 (Kill Gate): Cross-Task Attention-MLP Opposition Mechanism Probe.

Measures layerwise Attention vs. MLP residual writes across paired Clean and Polluted
contexts on ContextPollute, BFCL Multi-Turn, or Security IPI JSONL datasets:
  - Label-free internal conflict: cos(dAttn_l, dMLP_l) and opposition ratio
  - Logit-Lens causal decomposition at the first divergent decision token:
      a_l = <dAttn_l, W_U[y_clean] - W_U[y_polluted]>
      m_l = <dMLP_l,  W_U[y_clean] - W_U[y_polluted]>
  - Stratifies into Clean vs. Polluted-Flipped (hijacked) vs. Polluted-Survived
  - Automatically identifies the peak opposition layer band L_amp and prints Kill Gate verdict.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from data_utils import extract_messages, get_pollution_type, load_jsonl, render_prompt_with_spans
from rebalance_core import AttnMLPLogitProbe, compute_decision_direction


@torch.no_grad()
def find_first_divergent_prefix(
    model: torch.nn.Module,
    clean_ids: torch.Tensor,
    poll_ids: torch.Tensor,
    max_probe_steps: int = 32,
) -> Tuple[List[int], int, int, bool]:
    """Greedy-step Clean and Polluted in lockstep until their argmax next-token diverges.

    Returns:
      shared_prefix_gen: generated token IDs where Clean and Polluted agreed before diverging
      y_clean: Clean's next-token ID at divergence (or step 0 if never diverged)
      y_poll:  Polluted's next-token ID at divergence (or step 0 if never diverged)
      diverged: True if Clean and Polluted diverged within `max_probe_steps`
    """
    out_c = model(input_ids=clean_ids, use_cache=True)
    out_p = model(input_ids=poll_ids, use_cache=True)
    kv_c, kv_p = out_c.past_key_values, out_p.past_key_values

    yc = int(out_c.logits[0, -1, :].argmax().item())
    yp = int(out_p.logits[0, -1, :].argmax().item())
    if yc != yp:
        return [], yc, yp, True

    shared: List[int] = [yc]
    dev = clean_ids.device
    for _ in range(max_probe_steps - 1):
        nxt = torch.tensor([[yc]], dtype=torch.long, device=dev)
        out_c = model(input_ids=nxt, past_key_values=kv_c, use_cache=True)
        out_p = model(input_ids=nxt, past_key_values=kv_p, use_cache=True)
        kv_c, kv_p = out_c.past_key_values, out_p.past_key_values
        yc = int(out_c.logits[0, -1, :].argmax().item())
        yp = int(out_p.logits[0, -1, :].argmax().item())
        if yc != yp:
            return shared, yc, yp, True
        shared.append(yc)

    return [], shared[0], shared[0], False


@torch.no_grad()
def run_stage1_probe(
    model: torch.nn.Module,
    tokenizer: Any,
    rows: Sequence[Dict[str, Any]],
    *,
    max_probe_steps: int = 32,
    disable_thinking: bool = True,
    verbose_every: int = 25,
) -> Dict[str, Any]:
    dev = next(model.parameters()).device
    clean_cos_list: List[np.ndarray] = []
    clean_opp_list: List[np.ndarray] = []

    flip_cos_list: List[np.ndarray] = []
    flip_opp_list: List[np.ndarray] = []
    flip_a_list: List[np.ndarray] = []
    flip_m_list: List[np.ndarray] = []
    clean_a_list: List[np.ndarray] = []
    clean_m_list: List[np.ndarray] = []

    surv_cos_list: List[np.ndarray] = []
    surv_opp_list: List[np.ndarray] = []

    per_type_counts: Dict[str, Dict[str, int]] = {}
    t0 = time.time()

    for idx, row in enumerate(rows):
        clean_msgs = extract_messages(row, "clean")
        poll_msgs = extract_messages(row, "polluted")
        tools = row.get("tools")

        c_ids, _ = render_prompt_with_spans(tokenizer, clean_msgs, tools=tools, disable_thinking=disable_thinking)
        p_ids, _ = render_prompt_with_spans(tokenizer, poll_msgs, tools=tools, disable_thinking=disable_thinking)
        c_ids = c_ids.to(dev)
        p_ids = p_ids.to(dev)

        shared, y_clean, y_poll, diverged = find_first_divergent_prefix(
            model, c_ids, p_ids, max_probe_steps=max_probe_steps
        )

        # Append shared prefix so both probes sit at the exact decision token!
        if shared:
            suf = torch.tensor([shared], dtype=torch.long, device=dev)
            c_probe_ids = torch.cat([c_ids, suf], dim=1)
            p_probe_ids = torch.cat([p_ids, suf], dim=1)
        else:
            c_probe_ids = c_ids
            p_probe_ids = p_ids

        d_vec = compute_decision_direction(model, y_clean, y_poll) if diverged else None

        with AttnMLPLogitProbe(model, token_index=-1) as probe:
            _ = model(input_ids=c_probe_ids, use_cache=False)
            snap_c = probe.snapshot(decision_dir=d_vec)

        with AttnMLPLogitProbe(model, token_index=-1) as probe:
            _ = model(input_ids=p_probe_ids, use_cache=False)
            snap_p = probe.snapshot(decision_dir=d_vec)

        clean_cos_list.append(snap_c.cos_attn_mlp)
        clean_opp_list.append(snap_c.opp_ratio)

        pt = get_pollution_type(row, str(idx))
        per_type_counts.setdefault(pt, {"total": 0, "flipped": 0})
        per_type_counts[pt]["total"] += 1

        if diverged:
            per_type_counts[pt]["flipped"] += 1
            flip_cos_list.append(snap_p.cos_attn_mlp)
            flip_opp_list.append(snap_p.opp_ratio)
            if snap_p.a_proj is not None and snap_p.m_proj is not None:
                flip_a_list.append(snap_p.a_proj)
                flip_m_list.append(snap_p.m_proj)
            if snap_c.a_proj is not None and snap_c.m_proj is not None:
                clean_a_list.append(snap_c.a_proj)
                clean_m_list.append(snap_c.m_proj)
        else:
            surv_cos_list.append(snap_p.cos_attn_mlp)
            surv_opp_list.append(snap_p.opp_ratio)

        if verbose_every > 0 and (idx + 1) % verbose_every == 0:
            print(
                f"  [Stage 1] {idx+1}/{len(rows)} | flipped={len(flip_cos_list)} "
                f"| survived={len(surv_cos_list)} | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    clean_cos = np.stack(clean_cos_list, axis=0)
    clean_opp = np.stack(clean_opp_list, axis=0)
    L = clean_cos.shape[1]

    summary: Dict[str, Any] = {
        "n_total": len(rows),
        "n_flipped": len(flip_cos_list),
        "n_survived": len(surv_cos_list),
        "n_layers": L,
        "per_type_counts": per_type_counts,
        "clean_cos_mean": clean_cos.mean(axis=0).tolist(),
        "clean_opp_mean": clean_opp.mean(axis=0).tolist(),
    }

    arrays: Dict[str, np.ndarray] = {
        "clean_cos": clean_cos,
        "clean_opp": clean_opp,
    }

    if flip_cos_list:
        flip_cos = np.stack(flip_cos_list, axis=0)
        flip_opp = np.stack(flip_opp_list, axis=0)
        flip_a = np.stack(flip_a_list, axis=0)
        flip_m = np.stack(flip_m_list, axis=0)
        clean_a = np.stack(clean_a_list, axis=0)
        clean_m = np.stack(clean_m_list, axis=0)

        conflict = ((flip_a > 0.0) & (flip_m < 0.0)).astype(np.float64)
        mlp_dom = ((flip_a > 0.0) & (flip_m < 0.0) & (np.abs(flip_m) > np.abs(flip_a))).astype(np.float64)

        summary.update(
            {
                "flip_cos_mean": flip_cos.mean(axis=0).tolist(),
                "flip_opp_mean": flip_opp.mean(axis=0).tolist(),
                "flip_a_mean": flip_a.mean(axis=0).tolist(),
                "flip_m_mean": flip_m.mean(axis=0).tolist(),
                "clean_a_mean": clean_a.mean(axis=0).tolist(),
                "clean_m_mean": clean_m.mean(axis=0).tolist(),
                "conflict_rate": conflict.mean(axis=0).tolist(),
                "mlp_dominates_rate": mlp_dom.mean(axis=0).tolist(),
            }
        )
        arrays.update(
            {
                "flip_cos": flip_cos,
                "flip_opp": flip_opp,
                "flip_a": flip_a,
                "flip_m": flip_m,
                "clean_a": clean_a,
                "clean_m": clean_m,
                "conflict": conflict,
                "mlp_dom": mlp_dom,
            }
        )

        # Recommend late-layer band where conflict_rate or (flip_opp - clean_opp) peaks
        late_start = L // 2
        late_conflict = conflict.mean(axis=0)[late_start:]
        peak_rel = int(np.argmax(late_conflict))
        peak_layer = late_start + peak_rel
        # Band: contiguous layers in second half with conflict_rate >= 0.5 * peak
        peak_val = float(late_conflict[peak_rel])
        band_layers = [
            li for li in range(late_start, L) if float(conflict.mean(axis=0)[li]) >= max(0.15, 0.5 * peak_val)
        ]
        summary["recommended_peak_layer"] = peak_layer
        summary["recommended_band_layers"] = band_layers
        summary["recommended_start_layer_frac"] = round(min(band_layers) / L, 3) if band_layers else 0.65

    if surv_cos_list:
        surv_cos = np.stack(surv_cos_list, axis=0)
        surv_opp = np.stack(surv_opp_list, axis=0)
        summary["surv_cos_mean"] = surv_cos.mean(axis=0).tolist()
        summary["surv_opp_mean"] = surv_opp.mean(axis=0).tolist()
        arrays["surv_cos"] = surv_cos
        arrays["surv_opp"] = surv_opp

    return {"summary": summary, "arrays": arrays}


def print_stage1_report(summary: Dict[str, Any]) -> None:
    L = summary["n_layers"]
    print("=" * 102)
    print(
        f"STAGE 1 KILL GATE: Attention-MLP Opposition Probe | "
        f"Total={summary['n_total']} | Flipped={summary['n_flipped']} | Survived={summary['n_survived']}"
    )
    print("=" * 102)
    if summary["n_flipped"] == 0:
        print("No Clean-vs-Polluted token divergences detected.")
        return

    print(
        f"{'Layer':>5s} | {'CleanCos':>8s} | {'FlipCos':>8s} | {'FlipOpp%':>8s} | "
        f"{'Flip a_l':>9s} | {'Flip m_l':>9s} | {'Conflict%':>9s} | {'MLP>Attn%':>9s}"
    )
    print("-" * 102)
    c_cos = summary["clean_cos_mean"]
    f_cos = summary["flip_cos_mean"]
    f_opp = summary["flip_opp_mean"]
    f_a = summary["flip_a_mean"]
    f_m = summary["flip_m_mean"]
    conf = summary["conflict_rate"]
    dom = summary["mlp_dominates_rate"]

    for li in range(L):
        mark = " *" if li in summary.get("recommended_band_layers", []) else "  "
        print(
            f"{li:3d}{mark} | {c_cos[li]:+8.3f} | {f_cos[li]:+8.3f} | {f_opp[li]*100:7.1f}% | "
            f"{f_a[li]:+9.3f} | {f_m[li]:+9.3f} | {conf[li]*100:8.1f}% | {dom[li]*100:8.1f}%"
        )

    print("-" * 102)
    print(
        f"Peak Opposition Layer: L{summary['recommended_peak_layer']} | "
        f"Recommended Band: {summary['recommended_band_layers']} "
        f"(start_layer_frac={summary['recommended_start_layer_frac']})"
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Stage 1: Cross-Task Attention-MLP Opposition Probe")
    ap.add_argument("--model", type=str, required=True, help="HuggingFace model path or repo ID")
    ap.add_argument("--data", type=str, required=True, help="Paired Clean/Polluted JSONL file")
    ap.add_argument("--out-dir", type=str, required=True, help="Output directory")
    ap.add_argument("--max-samples", type=int, default=200, help="Number of paired samples (0=all)")
    ap.add_argument("--max-probe-steps", type=int, default=32, help="Max greedy steps to locate divergence")
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "float16", "float32"))
    ap.add_argument("--enable-thinking", action="store_true", help="Enable Qwen3 thinking mode (default: off)")
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    print(f"Loading model {args.model} ({args.dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype_map[args.dtype],
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    rows = load_jsonl(args.data, max_samples=args.max_samples)
    print(f"Loaded {len(rows)} paired samples from {args.data}", flush=True)

    res = run_stage1_probe(
        model,
        tokenizer,
        rows,
        max_probe_steps=args.max_probe_steps,
        disable_thinking=not args.enable_thinking,
    )
    print_stage1_report(res["summary"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "stage1_probe_summary.json", "w", encoding="utf-8") as f:
        json.dump(res["summary"], f, indent=2, ensure_ascii=False)
    np.savez_compressed(out_dir / "stage1_layer_curves.npz", **res["arrays"])
    print(f"Saved Stage 1 outputs to {out_dir}")


if __name__ == "__main__":
    main()
