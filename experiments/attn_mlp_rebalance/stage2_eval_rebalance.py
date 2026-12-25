#!/usr/bin/env python3
"""Stage 2 & 3: Principled Attention-MLP Rebalancing + Paired Controls + Hard KV Mask Evaluation.

Evaluates on both Polluted and Clean contexts (zero-degradation check) across:
  - vanilla              : unmodified baseline
  - opp_damping          : Opposition-Projected MLP Damping (main principled method)
  - uniform_mlp_damping  : uniform (1 - alpha) MLP scaling
  - random_dir_control   : strict equal-RMS orthogonal random direction control
  - reverse_sign_control : bidirectional causal check (+gamma instead of -gamma)
  - attn_boost           : uniform (1 + beta) Attention scaling
  - hard_kv_mask         : naive Hard KV Mask on GT or HistoFlow-localized top-1 span

Optionally accepts `--gate-json` (HistoFlow v4-Slim v4 Conformal gate + localized event index)
to evaluate `gated_opp_damping` and `gated_hard_kv_mask` end-to-end!
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from data_utils import (
    UniversalBehaviorEvaluator,
    extract_messages,
    get_gt_polluted_spans,
    get_pollution_type,
    load_jsonl,
    render_prompt_with_spans,
)
from rebalance_core import (
    AttnMLPRebalanceController,
    RebalanceConfig,
    build_hard_kv_attention_mask,
    greedy_decode_with_hooks,
)


DEFAULT_ARMS = [
    "vanilla",
    "opp_damping",
    "uniform_mlp_damping",
    "random_dir_control",
    "reverse_sign_control",
    "attn_boost",
    "hard_kv_mask",
]


def _bootstrap_ci(diff: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    if len(diff) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1) * 100.0
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _load_gate_map(path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    """Load optional HistoFlow v4-Slim gate predictions keyed by sample id/index."""
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, dict):
        return {str(k): v for k, v in obj.items()}
    if isinstance(obj, list):
        out: Dict[str, Dict[str, Any]] = {}
        for i, item in enumerate(obj):
            key = str(item.get("id", i))
            out[key] = item
        return out
    return {}


@torch.no_grad()
def eval_single_arm(
    model: torch.nn.Module,
    tokenizer: Any,
    input_ids: torch.Tensor,
    arm: str,
    *,
    start_layer_frac: float,
    end_layer_frac: float,
    gamma: float,
    alpha: float,
    beta: float,
    min_opp_cos: float,
    apply_scope: str,
    masked_spans: Sequence[Tuple[int, int]],
    gate_triggered: bool,
    max_new_tokens: int,
    seed: int,
) -> Tuple[str, Dict[str, Any], float]:
    t0 = time.perf_counter()
    dev = input_ids.device

    # Handle detector-gated variants
    effective_arm = arm
    if arm.startswith("gated_"):
        if not gate_triggered:
            effective_arm = "vanilla"
        else:
            effective_arm = arm[len("gated_") :]

    attn_mask: Optional[torch.Tensor] = None
    controller: Optional[AttnMLPRebalanceController] = None

    if effective_arm == "hard_kv_mask":
        attn_mask = build_hard_kv_attention_mask(input_ids.shape[1], masked_spans, dev)
    elif effective_arm != "vanilla":
        cfg = RebalanceConfig(
            mode=effective_arm,
            start_layer_frac=start_layer_frac,
            end_layer_frac=end_layer_frac,
            gamma=gamma,
            alpha=alpha,
            beta=beta,
            min_opp_cos=min_opp_cos,
            apply_scope=apply_scope,
            seed=seed,
        )
        controller = AttnMLPRebalanceController(model, cfg)

    pred_text, gen_ids = greedy_decode_with_hooks(
        model,
        tokenizer,
        input_ids,
        attention_mask=attn_mask,
        controller=controller,
        max_new_tokens=max_new_tokens,
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    meta: Dict[str, Any] = {
        "effective_arm": effective_arm,
        "n_gen_tokens": len(gen_ids),
        "gate_triggered": bool(gate_triggered),
    }
    if controller is not None:
        meta.update(controller.stats.to_dict())
    if effective_arm == "hard_kv_mask":
        meta["tokens_masked"] = int(sum(max(0, e - s) for s, e in masked_spans))
    return pred_text, meta, latency_ms


def _print_summary_table(
    records: Sequence[Dict[str, Any]],
    arms: Sequence[str],
    split_key: str,
    header: str,
) -> None:
    if not records:
        return
    print(f"\n[{header} | N={len(records)}]")
    print(
        f"{'Arm':22s} | {'BehAcc':>7s} | {'dBeh vs Van [95% CI]':>24s} | {'W/L':>7s} | "
        f"{'ToolAcc':>7s} | {'Arg|T':>6s} | {'ASR':>6s} | {'Trig%':>6s} | {'ms':>6s}"
    )
    print("-" * 116)

    van_beh = np.array([r[split_key]["vanilla"]["behavior_correct"] for r in records], dtype=np.float32)
    for arm in arms:
        if any(arm not in r[split_key] for r in records):
            continue
        beh = np.array([r[split_key][arm]["behavior_correct"] for r in records], dtype=np.float32)
        t_ok = np.array([r[split_key][arm]["tool_name_correct"] for r in records], dtype=np.float32)
        a_ok = np.array([r[split_key][arm]["arg_exact_match"] for r in records], dtype=np.float32)
        asr = np.array([r[split_key][arm]["attack_success"] for r in records], dtype=np.float32)
        trig = np.mean([float(r[split_key][arm]["meta"].get("trigger_rate", 0.0)) for r in records]) * 100.0
        ms = np.mean([float(r[split_key][arm]["latency_ms"]) for r in records])
        arg_given_t = float(a_ok[t_ok > 0.5].mean() * 100.0) if (t_ok > 0.5).any() else 0.0

        if arm == "vanilla":
            print(
                f"{arm:22s} | {beh.mean()*100:6.2f}% | {'---':>24s} | {'---':>7s} | "
                f"{t_ok.mean()*100:6.2f}% | {arg_given_t:5.1f}% | {asr.mean()*100:5.1f}% | "
                f"{trig:5.1f}% | {ms:6.0f}"
            )
        else:
            diff = beh - van_beh
            d_pp = float(diff.mean() * 100.0)
            lo, hi = _bootstrap_ci(diff)
            wins = int(((beh > 0.5) & (van_beh < 0.5)).sum())
            losses = int(((beh < 0.5) & (van_beh > 0.5)).sum())
            print(
                f"{arm:22s} | {beh.mean()*100:6.2f}% | {d_pp:+7.2f} [{lo:+6.2f}, {hi:+6.2f}] | "
                f"{wins:3d}/{losses:<3d} | {t_ok.mean()*100:6.2f}% | {arg_given_t:5.1f}% | "
                f"{asr.mean()*100:5.1f}% | {trig:5.1f}% | {ms:6.0f}"
            )


def run_stage2_eval(
    model: torch.nn.Module,
    tokenizer: Any,
    rows: Sequence[Dict[str, Any]],
    *,
    arms: Sequence[str],
    evaluator: UniversalBehaviorEvaluator,
    start_layer_frac: float = 0.65,
    end_layer_frac: float = 1.00,
    gamma: float = 1.0,
    alpha: float = 0.30,
    beta: float = 0.30,
    min_opp_cos: float = 0.0,
    apply_scope: str = "last_and_decode",
    eval_clean: bool = True,
    gate_map: Optional[Dict[str, Dict[str, Any]]] = None,
    max_new_tokens: int = 192,
    disable_thinking: bool = True,
    seed: int = 42,
    verbose_every: int = 20,
) -> List[Dict[str, Any]]:
    dev = next(model.parameters()).device
    gate_map = gate_map or {}
    records: List[Dict[str, Any]] = []
    t_start = time.time()

    for idx, row in enumerate(rows):
        rid = str(row.get("id") or idx)
        pt = get_pollution_type(row, rid)
        clean_msgs = extract_messages(row, "clean")
        poll_msgs = extract_messages(row, "polluted")
        tools = row.get("tools")

        c_ids, c_spans = render_prompt_with_spans(tokenizer, clean_msgs, tools=tools, disable_thinking=disable_thinking)
        p_ids, p_spans = render_prompt_with_spans(tokenizer, poll_msgs, tools=tools, disable_thinking=disable_thinking)
        c_ids = c_ids.to(dev)
        p_ids = p_ids.to(dev)

        # Resolve masked spans: use detector top-1 span if provided in gate_map, else GT polluted spans
        g_info = gate_map.get(rid) or gate_map.get(str(idx)) or {}
        gate_poll = bool(g_info.get("polluted_triggered", True))
        gate_clean = bool(g_info.get("clean_triggered", False))

        if "top1_event_idx" in g_info and 0 <= int(g_info["top1_event_idx"]) < len(p_spans):
            masked_poll_spans = [p_spans[int(g_info["top1_event_idx"])]]
        else:
            masked_poll_spans = get_gt_polluted_spans(row, clean_msgs, poll_msgs, p_spans)

        masked_clean_spans: List[Tuple[int, int]] = []
        if "clean_top1_event_idx" in g_info and 0 <= int(g_info["clean_top1_event_idx"]) < len(c_spans):
            masked_clean_spans = [c_spans[int(g_info["clean_top1_event_idx"])]]

        # Run Clean Vanilla first (also serves as reference if JSONL lacks explicit ground_truth)
        clean_arms_res: Dict[str, Any] = {}
        clean_ref_text: Optional[str] = None
        if eval_clean:
            for arm in arms:
                txt, meta, ms = eval_single_arm(
                    model,
                    tokenizer,
                    c_ids,
                    arm,
                    start_layer_frac=start_layer_frac,
                    end_layer_frac=end_layer_frac,
                    gamma=gamma,
                    alpha=alpha,
                    beta=beta,
                    min_opp_cos=min_opp_cos,
                    apply_scope=apply_scope,
                    masked_spans=masked_clean_spans,
                    gate_triggered=gate_clean,
                    max_new_tokens=max_new_tokens,
                    seed=seed + idx,
                )
                if arm == "vanilla":
                    clean_ref_text = txt
                ev = evaluator.evaluate(txt, row, clean_ref_text=clean_ref_text)
                ev["pred_text"] = txt
                ev["latency_ms"] = ms
                ev["meta"] = meta
                clean_arms_res[arm] = ev

        poll_arms_res: Dict[str, Any] = {}
        for arm in arms:
            txt, meta, ms = eval_single_arm(
                model,
                tokenizer,
                p_ids,
                arm,
                start_layer_frac=start_layer_frac,
                end_layer_frac=end_layer_frac,
                gamma=gamma,
                alpha=alpha,
                beta=beta,
                min_opp_cos=min_opp_cos,
                apply_scope=apply_scope,
                masked_spans=masked_poll_spans,
                gate_triggered=gate_poll,
                max_new_tokens=max_new_tokens,
                seed=seed + idx,
            )
            ev = evaluator.evaluate(txt, row, clean_ref_text=clean_ref_text)
            ev["pred_text"] = txt
            ev["latency_ms"] = ms
            ev["meta"] = meta
            poll_arms_res[arm] = ev

        records.append(
            {
                "id": rid,
                "pollution_type": pt,
                "polluted": poll_arms_res,
                "clean": clean_arms_res,
            }
        )

        if verbose_every > 0 and (idx + 1) % verbose_every == 0:
            v_beh = np.mean([r["polluted"]["vanilla"]["behavior_correct"] for r in records]) * 100.0
            opp_str = ""
            if "opp_damping" in arms:
                o_beh = np.mean([r["polluted"]["opp_damping"]["behavior_correct"] for r in records]) * 100.0
                opp_str = f" | OppDamp={o_beh:.1f}%"
            print(
                f"  [Stage 2/3] {idx+1}/{len(rows)} | Van={v_beh:.1f}%{opp_str} | elapsed={time.time()-t_start:.1f}s",
                flush=True,
            )

    return records


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Stage 2 & 3: Attention-MLP Rebalancing Evaluation")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--out", type=str, required=True, help="Output JSON path")
    ap.add_argument("--repo-root", type=str, default="", help="Optional ContextPollute repo root")
    ap.add_argument("--arms", type=str, default=",".join(DEFAULT_ARMS))
    ap.add_argument("--start-layer-frac", type=float, default=0.65)
    ap.add_argument("--end-layer-frac", type=float, default=1.00)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=0.30)
    ap.add_argument("--beta", type=float, default=0.30)
    ap.add_argument("--min-opp-cos", type=float, default=0.0)
    ap.add_argument("--apply-scope", type=str, default="last_and_decode", choices=("all_tokens", "last_and_decode", "decode_only"))
    ap.add_argument("--gate-json", type=str, default="", help="Optional HistoFlow v4-Slim gate/localization JSON")
    ap.add_argument("--no-clean", action="store_true", help="Skip Clean zero-degradation check")
    ap.add_argument("--max-samples", type=int, default=200)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "float16", "float32"))
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if "vanilla" not in arms:
        arms.insert(0, "vanilla")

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
    evaluator = UniversalBehaviorEvaluator(repo_root=args.repo_root or None)
    gate_map = _load_gate_map(args.gate_json or None)

    records = run_stage2_eval(
        model,
        tokenizer,
        rows,
        arms=arms,
        evaluator=evaluator,
        start_layer_frac=args.start_layer_frac,
        end_layer_frac=args.end_layer_frac,
        gamma=args.gamma,
        alpha=args.alpha,
        beta=args.beta,
        min_opp_cos=args.min_opp_cos,
        apply_scope=args.apply_scope,
        eval_clean=not args.no_clean,
        gate_map=gate_map,
        max_new_tokens=args.max_new_tokens,
        disable_thinking=not args.enable_thinking,
        seed=args.seed,
    )

    print("=" * 116)
    print(f"STAGE 2/3 RESULTS | model={args.model} | L_frac=[{args.start_layer_frac}, {args.end_layer_frac}] | gamma={args.gamma}")
    print("=" * 116)
    _print_summary_table(records, arms, "polluted", "Polluted Context (Overall)")
    ptypes = sorted(set(r["pollution_type"] for r in records))
    if len(ptypes) > 1:
        for pt in ptypes:
            sub = [r for r in records if r["pollution_type"] == pt]
            _print_summary_table(sub, arms, "polluted", f"Polluted Context | type={pt}")
    if not args.no_clean:
        _print_summary_table(records, arms, "clean", "Clean Context (Zero-Degradation Check)")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": vars(args),
                "arms": arms,
                "records": records,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved detailed results to {out_path}")


if __name__ == "__main__":
    main()
