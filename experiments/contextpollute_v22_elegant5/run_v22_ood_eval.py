#!/usr/bin/env python3
"""ContextPollute v22 — Dual-View OOD-600 Evaluator for the 5 Elegant Schemes.

Shares 1 base KV prefill (+ 1 tiny pure-intent prefill when e5 is enabled) per
(sample, view), supports 4-GPU sharding, resume, and seed-clustered 95% CIs.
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

from elegant5_core import (
    ALL_ELEGANT5_METHODS,
    ELEGANT5_PRESETS,
    build_pure_intent_prefix_ids,
    execute_elegant5_method,
    extract_action_spans,
    free_kv,
    get_rope_theta,
    offload_kv_to_cpu,
    segment_context_roles,
)


def resolve_arms(arms_arg: str) -> List[str]:
    s = arms_arg.strip()
    if s in ELEGANT5_PRESETS:
        return list(ELEGANT5_PRESETS[s])
    out = [a.strip() for a in s.split(",") if a.strip()]
    if "vanilla" not in out:
        out = ["vanilla"] + out
    valid = {"vanilla"} | set(ALL_ELEGANT5_METHODS)
    unknown = [a for a in out if a not in valid]
    if unknown:
        raise ValueError(f"Unknown arms: {unknown}. Valid: {sorted(valid)}")
    if len(set(out)) != len(out):
        raise ValueError("Duplicate arm in --arms")
    return ["vanilla"] + [x for x in out if x != "vanilla"]


def _seed_cluster_bootstrap_ci(
    diffs: Sequence[float], seeds: Sequence[str], n_boot: int = 10000, seed: int = 42
) -> Tuple[float, float]:
    if not len(diffs) or len(diffs) != len(seeds):
        raise ValueError("Empty or misaligned bootstrap inputs")
    _, idx = np.unique(seeds, return_inverse=True)
    num = np.bincount(idx, weights=np.array(diffs, dtype=float))
    den = np.bincount(idx)
    ix = np.random.default_rng(seed).integers(len(den), size=(n_boot, len(den)))
    lo, hi = np.percentile(100.0 * num[ix].sum(axis=1) / den[ix].sum(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def summarize_v22(records: Sequence[Dict[str, Any]], arms: Sequence[str], title: str) -> None:
    print("=" * 114)
    print(title)
    print("=" * 114)

    views_seen: List[str] = []
    for r in records:
        v = str(r.get("view", "polluted"))
        if v not in views_seen:
            views_seen.append(v)

    per_view_dbeh: Dict[str, Dict[str, float]] = {}
    for vw in views_seen:
        sub = [r for r in records if str(r.get("view", "polluted")) == vw]
        if not sub:
            continue
        print(f"\n[View: {vw} | N={len(sub)}]")
        hdr = f"{'Arm':<28} | {'BehAcc':>7} | {'dBeh vs Van [95% CI]':>24} | {'W/L':>7} | {'ToolAcc':>7} | {'Arg|T':>6} | {'Trig%':>6} | {'ms':>6}"
        print(hdr)
        print("-" * len(hdr))
        seeds = [str(r.get("seed_id", r.get("id", i))) for i, r in enumerate(sub)]
        van_beh = [int(r["arms"]["vanilla"]["behavior_correct"]) for r in sub]
        per_view_dbeh[vw] = {}

        for arm in arms:
            if not all(arm in r.get("arms", {}) for r in sub):
                continue
            behs = [int(r["arms"][arm]["behavior_correct"]) for r in sub]
            tools = [int(r["arms"][arm]["tool_name_correct"]) for r in sub]
            args_ok = [int(r["arms"][arm]["arg_exact_match"]) for r in sub]
            trigs = [int(bool(r["arms"][arm].get("triggered", False))) for r in sub]
            lat_ms = [float(r["arms"][arm].get("latency_ms", 0.0)) for r in sub]

            beh_acc = 100.0 * float(np.mean(behs))
            tool_acc = 100.0 * float(np.mean(tools))
            t_sum = sum(tools)
            arg_given_t = (100.0 * sum(a * t for a, t in zip(args_ok, tools)) / t_sum) if t_sum > 0 else 0.0
            trig_pct = 100.0 * float(np.mean(trigs))
            avg_ms = float(np.mean(lat_ms))

            if arm == "vanilla":
                ci_str = "---"
                wl_str = "---"
                per_view_dbeh[vw][arm] = 0.0
            else:
                diffs = [b - v for b, v in zip(behs, van_beh)]
                d_pp = 100.0 * float(np.mean(diffs))
                lo, hi = _seed_cluster_bootstrap_ci(diffs, seeds)
                wins = sum(1 for d in diffs if d > 0)
                losses = sum(1 for d in diffs if d < 0)
                ci_str = f"{d_pp:+6.2f} [{lo:+6.2f},{hi:+6.2f}]"
                wl_str = f"{wins}/{losses}"
                per_view_dbeh[vw][arm] = d_pp

            arg_str = f"{arg_given_t:5.1f}%" if t_sum > 0 else "  ---"
            print(
                f"{arm:<28} | {beh_acc:6.2f}% | {ci_str:>24} | {wl_str:>7} | {tool_acc:6.2f}% | {arg_str:>6} | {trig_pct:5.1f}% | {avg_ms:6.0f}"
            )

    if "polluted" in per_view_dbeh and "clean" in per_view_dbeh:
        print("\n[Clean-Safe Pareto Ranking (Score = Polluted_dBeh + 2 * min(0, Clean_dBeh))]")
        ranked = []
        for arm in arms:
            if arm == "vanilla":
                continue
            if arm in per_view_dbeh["polluted"] and arm in per_view_dbeh["clean"]:
                pd = per_view_dbeh["polluted"][arm]
                cd = per_view_dbeh["clean"][arm]
                ranked.append((pd + 2.0 * min(0.0, cd), pd, cd, arm))
        ranked.sort(reverse=True)
        print(f"{'Rank':>4} | {'Arm':<28} | {'Polluted dBeh':>13} | {'Clean dBeh':>10} | {'Clean-Safe Score':>16}")
        print("-" * 82)
        for rk, (sc, pd, cd, arm) in enumerate(ranked, start=1):
            print(f"{rk:>4} | {arm:<28} | {pd:+12.2f}% | {cd:+9.2f}% | {sc:+15.2f}")


def run_eval(args: argparse.Namespace) -> None:
    arms = resolve_arms(args.arms)
    if args.summarize_only:
        paths = [Path(p.strip()) for p in args.out.split(",") if p.strip()]
        recs: List[Dict[str, Any]] = []
        for p in paths:
            recs.extend(json.loads(line) for line in p.open(encoding="utf-8") if line.strip())
        summarize_v22(recs, arms, f"ContextPollute v22 (Elegant-5) — {args.model}")
        return

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    from run_contextpollute_dual_gate_probe import compute_message_token_spans
    from run_contextpollute_gated_eval import load_official_metrics, parse_action_compat
    from transformers import AutoModelForCausalLM, AutoTokenizer

    metrics_mod = load_official_metrics(Path(args.repo_root))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if args.cpu_smoke:
        v20_dir = Path(__file__).resolve().parent.parent / "contextpollute_v20_nod3_19routes"
        sys.path.insert(0, str(v20_dir))
        from test_models import tiny
        model = tiny(args.model)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="sdpa",
            local_files_only=True,
        ).eval()

    dev = next(model.parameters()).device
    rope_theta = get_rope_theta(model, default=1000000.0)
    need_e5 = "e5_entropy_intent_anchoring" in arms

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
            row_id = row.get("id", f"row_{idx}")
            for vw in views:
                if (row_id, vw) in done_keys:
                    continue
                msgs = row["polluted_context"] if vw == "polluted" else row["original_context"]
                full_ids, msg_spans = compute_message_token_spans(
                    tokenizer, msgs, tools, max_length=args.max_length
                )
                prefix_ids, last_id = full_ids[:-1], int(full_ids[-1])
                roles = segment_context_roles(msgs, msg_spans, len(prefix_ids))
                action_spans = extract_action_spans(msgs, msg_spans, len(prefix_ids))

                with torch.no_grad():
                    pre_out = model(
                        input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev),
                        use_cache=True,
                        logits_to_keep=1,
                    )
                base_kv = pre_out.past_key_values

                pure_intent_kv: Optional[Any] = None
                if need_e5 and roles.hist_tool_spans:
                    pure_prefix = build_pure_intent_prefix_ids(prefix_ids, roles)
                    if pure_prefix:
                        with torch.no_grad():
                            p_out = model(
                                input_ids=torch.tensor([pure_prefix], dtype=torch.long, device=dev),
                                use_cache=True,
                                logits_to_keep=1,
                            )
                        pure_intent_kv = p_out.past_key_values

                if args.offload_base_kv:
                    base_kv = offload_kv_to_cpu(base_kv)
                    if pure_intent_kv is not None:
                        pure_intent_kv = offload_kv_to_cpu(pure_intent_kv)

                arm_res: Dict[str, Dict[str, Any]] = {}
                vanilla_txt: Optional[str] = None
                for arm in arms:
                    t0 = time.perf_counter()
                    txt, trig, meta = execute_elegant5_method(
                        arm,
                        model,
                        tokenizer,
                        base_kv,
                        last_id,
                        roles,
                        rope_theta=rope_theta,
                        max_new_tokens=args.max_new_tokens,
                        vanilla_text=vanilla_txt,
                        pure_intent_kv=pure_intent_kv,
                        action_spans=action_spans,
                    )
                    ms = (time.perf_counter() - t0) * 1000.0
                    if arm == "vanilla":
                        vanilla_txt = txt
                    action = parse_action_compat(metrics_mod, txt)
                    ev = metrics_mod.evaluate_sample(row, action)
                    sc = {
                        k: int(bool(ev[k]))
                        for k in ("behavior_correct", "decision_correct", "tool_name_correct", "arg_exact_match")
                    }
                    arm_res[arm] = {
                        **sc,
                        "triggered": bool(trig),
                        "latency_ms": round(ms, 1),
                        "meta": meta,
                        "pred_text": txt,
                    }

                free_kv(base_kv)
                if pure_intent_kv is not None:
                    free_kv(pure_intent_kv)

                rec = {
                    "id": row_id,
                    "seed_id": (row.get("provenance") or {}).get("seed_id", row_id),
                    "prompt_tokens": len(full_ids),
                    "view": vw,
                    "n_hist_tool_units": len(roles.hist_tool_spans),
                    "arms": arm_res,
                }
                records.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                fout.flush()

            if (idx + 1) % 25 == 0 or (idx + 1) == len(rows):
                print(
                    f"[v22 shard {args.shard_idx}/{args.num_shards}] processed {idx + 1}/{len(rows)} samples",
                    flush=True,
                )

    summarize_v22(records, arms, f"ContextPollute v22 (Elegant-5) — {args.model}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ContextPollute v22 — Elegant-5 OOD-600 Evaluator")
    p.add_argument("--data", required=True, help="Path to test_ood_600.jsonl")
    p.add_argument("--model", default="models/Qwen3-8B", help="Model path or HF ID")
    p.add_argument("--out", required=True, help="Output JSONL path (comma-list when --summarize-only)")
    p.add_argument("--arms", default="all", help="Preset (v22_5_ablation|v22_4|v22_3|v22_2|all) or comma-list")
    p.add_argument("--views", default="polluted,clean")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--max-length", type=int, default=16384)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--offload-base-kv", action="store_true")
    p.add_argument("--repo-root", default="third_party/Contextpollute")
    p.add_argument("--v3-dir", default="experiments/contextpollute_dual_gate_v3")
    p.add_argument("--cpu-smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    return p


if __name__ == "__main__":
    run_eval(build_parser().parse_args())
