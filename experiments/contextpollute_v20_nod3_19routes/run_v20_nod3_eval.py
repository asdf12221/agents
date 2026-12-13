#!/usr/bin/env python3
"""ContextPollute v20 — 19-Route Detector-Free (No-D3) Benchmark Evaluator.

Evaluates Vanilla + up to all 19 detector-free / reframed schemes (M1–M19) on
BOTH `polluted` and `clean` views of ContextPollute OOD-600, sharing 1 base KV
prefill per (sample, view) for high throughput on 4x RTX 4090.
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

from kv_geometry_core import (
    ALL_METHODS,
    ARM_PRESETS,
    clone_kv_to_device,
    compute_attention_diagnostics,
    execute_v20_method,
    free_kv,
    get_decoder_layers,
    get_rope_theta,
    greedy_decode_from_kv,
    offload_kv_to_cpu,
    segment_context_roles,
)


def resolve_arms(arms_arg: str) -> List[str]:
    s = arms_arg.strip()
    if s in ARM_PRESETS:
        return list(ARM_PRESETS[s])
    out = [a.strip() for a in s.split(",") if a.strip()]
    if "vanilla" not in out:
        out = ["vanilla"] + out
    valid = {"vanilla"} | set(ALL_METHODS)
    unknown = [a for a in out if a not in valid]
    if unknown:
        raise ValueError(f"Unknown arms: {unknown}. Valid presets: {list(ARM_PRESETS.keys())}")
    if len(set(out))!=len(out): raise ValueError("Duplicate arm")
    return ["vanilla"]+[x for x in out if x!="vanilla"]


def score_prediction(
    metrics_mod: Any, parse_action_compat: Any, pred_text: str, row: Dict[str, Any]
) -> Dict[str, int]:
    if metrics_mod is None:
        raise RuntimeError("Official evaluator unavailable")
    action=parse_action_compat(metrics_mod,pred_text)
    ev=metrics_mod.evaluate_sample(row,action)
    return {k:int(bool(ev[k])) for k in ("behavior_correct","decision_correct","tool_name_correct","arg_exact_match")}


def _seed_cluster_bootstrap_ci(
    diffs: Sequence[float], seeds: Sequence[str], n_boot: int = 10000, seed: int = 42
) -> Tuple[float, float]:
    if not len(diffs) or len(diffs)!=len(seeds):
        raise ValueError("Empty or misaligned bootstrap")
    _,idx=np.unique(seeds,return_inverse=True)
    num=np.bincount(idx,weights=np.array(diffs,dtype=float))
    den=np.bincount(idx)
    ix=np.random.default_rng(seed).integers(len(den),size=(n_boot,len(den)))
    lo,hi=np.percentile(100*num[ix].sum(axis=1)/den[ix].sum(axis=1),[2.5,97.5])
    return float(lo),float(hi)


def summarize_v20(records: Sequence[Dict[str, Any]], arms: Sequence[str], title: str) -> None:
    print("=" * 114)
    print(title)
    print("=" * 114)

    views_seen = []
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
            arg_given_t = (100.0 * sum(a*t for a,t in zip(args_ok, tools)) / t_sum) if t_sum > 0 else 0.0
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

    # Clean-Safe Pareto Ranking when both polluted and clean views are present
    if "polluted" in per_view_dbeh and "clean" in per_view_dbeh:
        print("\n[Clean-Safe Pareto Ranking (Score = Polluted_dBeh + 2 * min(0, Clean_dBeh))]")
        ranked = []
        for arm in arms:
            if arm == "vanilla":
                continue
            if arm in per_view_dbeh["polluted"] and arm in per_view_dbeh["clean"]:
                pd = per_view_dbeh["polluted"][arm]
                cd = per_view_dbeh["clean"][arm]
                score = pd + 2.0 * min(0.0, cd)
                ranked.append((score, pd, cd, arm))
        ranked.sort(reverse=True)
        print(f"{'Rank':>4} | {'Arm':<28} | {'Polluted dBeh':>13} | {'Clean dBeh':>10} | {'Clean-Safe Score':>16}")
        print("-" * 82)
        for rk, (sc, pd, cd, arm) in enumerate(ranked, start=1):
            print(f"{rk:>4} | {arm:<28} | {pd:+12.2f}% | {cd:+9.2f}% | {sc:+15.2f}")


def run_eval(args: argparse.Namespace) -> None:
    arms = resolve_arms(args.arms)
    if args.summarize_only:
        recs = [json.loads(line) for line in open(args.out, encoding="utf-8") if line.strip()]
        summarize_v20(recs, arms, f"ContextPollute v20 (No-D3 19-Route Suite) — {args.model}")
        return

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    from run_contextpollute_dual_gate_probe import compute_message_token_spans
    from run_contextpollute_gated_eval import load_official_metrics, parse_action_compat
    from transformers import AutoModelForCausalLM, AutoTokenizer

    metrics_mod = load_official_metrics(Path(args.repo_root))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if args.cpu_smoke:
        from test_models import tiny
        model=tiny(args.model)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,device_map={"":0},
                    attn_implementation="sdpa",local_files_only=True).eval()
    dev = next(model.parameters()).device
    rope_theta = get_rope_theta(model, default=1000000.0)

    dec_layers = get_decoder_layers(model)
    n_layers = len(dec_layers)
    shallow_li = max(0, min(n_layers - 1, int(round(0.25 * (n_layers - 1)))))
    mid_li = max(0, min(n_layers - 1, int(round(0.55 * (n_layers - 1)))))
    deep_li = max(0, min(n_layers - 1, int(round(0.75 * (n_layers - 1)))))

    need_diag = bool(
        set(arms)
        & {
            "m4_mass_budgeted_rope",
            "m6_highfreq_guided_rope",
            "m14_layer_disagreement_gate",
            "m18_online_induction_heads",
        }
    )
    need_m18 = "m18_online_induction_heads" in arms
    need_m10 = "m10_counterfactual_q_align" in arms

    watch_layers = {shallow_li, mid_li, deep_li} if need_diag else set()
    if need_m18:
        watch_layers.update(range(int(n_layers * 0.25), n_layers))
    m10_layers = sorted({mid_li, deep_li}) if need_m10 else []
    watch_layers.update(m10_layers)

    capture_buf: Dict[int, torch.Tensor] = {}
    capture_on = [False]
    handles = []
    for li in sorted(watch_layers):
        def _make_h(layer_id: int):
            def _h(_m, inp):
                if capture_on[0] and inp:
                    capture_buf[layer_id] = inp[0][0, -1].detach().float().cpu()
            return _h
        handles.append(dec_layers[li].register_forward_pre_hook(_make_h(li)))

    rows = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    if args.num_shards > 1:
        rows = rows[args.shard_idx :: args.num_shards]

    views = [v.strip() for v in args.views.split(",") if v.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if views!=["polluted","clean"] or args.shard_idx not in range(args.num_shards):
        raise ValueError("Invalid shard or views")
    from suite_config import signature
    config=signature(args.model,args.data,arms,args.num_shards,args.max_new_tokens)
    config["smoke"]=args.cpu_smoke
    expected=[(r["id"],v,r["provenance"]["seed_id"]) for r in rows for v in views]
    if out_path.exists() and not args.resume:
        raise FileExistsError(out_path)
    records=[json.loads(x) for x in out_path.read_text().splitlines() if x] if out_path.exists() else []
    if ([(r["id"],r["view"],r["seed_id"]) for r in records]!=expected[:len(records)]
        or any(r.get("config")!=config or list(r["arms"])!=arms for r in records)):
        raise ValueError("Incompatible resume data")
    completed=len(records)

    try:
        with open(out_path, "a", encoding="utf-8") as fout:
            for idx, row in enumerate(rows):
                tools = row.get("current_tools") or row.get("tools") or None
                for j,vw in enumerate(views):
                    if idx*2+j<completed: continue
                    msgs = row["polluted_context"] if vw == "polluted" else row["original_context"]
                    full_ids, msg_spans = compute_message_token_spans(
                        tokenizer, msgs, tools, max_length=args.max_length
                    )
                    if len(full_ids) < 2 or (args.max_length > 0 and len(full_ids) > args.max_length):
                        raise ValueError("Invalid length: "+str(len(full_ids)))
                    if len(full_ids)+args.max_new_tokens+256>model.config.max_position_embeddings: raise ValueError("Model context limit")
                    prefix_ids, last_id = full_ids[:-1], int(full_ids[-1])
                    roles = segment_context_roles(msgs, msg_spans, len(prefix_ids))

                    # 1. Single shared base KV prefill under torch.no_grad()
                    capture_on[0] = False
                    with torch.no_grad():
                        pre_out = model(
                            input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev),
                            use_cache=True,
                            logits_to_keep=1,
                        )
                    base_kv = pre_out.past_key_values

                    # 2. Single 1-token decision probe to compute lightweight diagnostics
                    diag: Dict[str, Any] = {}
                    if need_diag and roles.hist_tool_spans:
                        capture_buf.clear()
                        capture_on[0] = True
                        kv_probe = clone_kv_to_device(base_kv, dev)
                        with torch.no_grad():
                            model(
                                input_ids=torch.tensor([[last_id]], dtype=torch.long, device=dev),
                                past_key_values=kv_probe,
                                use_cache=True,
                                logits_to_keep=1,
                            )
                        capture_on[0] = False
                        diag = compute_attention_diagnostics(
                            model, kv_probe, capture_buf, roles, rope_theta=rope_theta
                        )
                        free_kv(kv_probe)

                    # 3. Optional mini-prefill for M10 (standalone last user turn, <50 tokens)
                    pure_q_states: Optional[Dict[int, torch.Tensor]] = None
                    if need_m10 and roles.last_user_span is not None and roles.hist_tool_spans:
                        us, ue = roles.last_user_span
                        u_ids = prefix_ids[us:ue] + [last_id]
                        if len(u_ids) >= 2:
                            capture_buf.clear()
                            capture_on[0] = True
                            with torch.no_grad():
                                model(
                                    input_ids=torch.tensor([u_ids], dtype=torch.long, device=dev),
                                    use_cache=False,
                                    logits_to_keep=1,
                                )
                            capture_on[0] = False
                            pure_q_states = {li: capture_buf[li].clone() for li in m10_layers if li in capture_buf}

                    if args.offload_base_kv:
                        base_kv = offload_kv_to_cpu(base_kv)

                    arm_res: Dict[str, Dict[str, Any]] = {}
                    vanilla_txt: Optional[str] = None

                    for arm in arms:
                        t0 = time.perf_counter()
                        txt, trig = execute_v20_method(
                            arm,
                            model,
                            tokenizer,
                            base_kv,
                            last_id,
                            roles,
                            diag,
                            rope_theta=rope_theta,
                            max_new_tokens=args.max_new_tokens,
                            vanilla_text=vanilla_txt,
                            pure_q_states=pure_q_states,
                        )
                        ms = (time.perf_counter() - t0) * 1000.0
                        if arm == "vanilla":
                            vanilla_txt = txt
                        sc = score_prediction(metrics_mod, parse_action_compat, txt, row)
                        arm_res[arm] = {
                            **sc,
                            "triggered": bool(trig),
                            "latency_ms": round(ms, 1),
                            "pred_text": txt,
                        }

                    free_kv(base_kv)
                    rec = {
                        "id": row.get("id", f"row_{idx}"),
                        "seed_id": row["provenance"]["seed_id"], "config":config, "prompt_tokens":len(full_ids),
                        "view": vw,
                        "n_hist_tool_units": len(roles.hist_tool_spans),
                        "arms": arm_res,
                    }
                    records.append(rec)
                    fout.write(json.dumps(rec, ensure_ascii=False,allow_nan=False) + "\n")
                    fout.flush()
                    if len(records)==1 or len(records)%10==0: print("completed views",len(records),"/",len(expected),flush=True)

                if (idx + 1) % 25 == 0 or (idx + 1) == len(rows):
                    print(
                        f"[v20 shard {args.shard_idx}/{args.num_shards}] processed {idx + 1}/{len(rows)} samples",
                        flush=True,
                    )
    finally:
        for h in handles:
            h.remove()

    summarize_v20(records, arms, f"ContextPollute v20 (No-D3 19-Route Suite) — {args.model}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ContextPollute v20 — 19-Route Detector-Free Evaluator")
    p.add_argument("--data", required=True, help="Path to test_ood_600.jsonl")
    p.add_argument("--model", default="models/Qwen3-4B", help="Model path or HF ID")
    p.add_argument("--out", required=True, help="Output JSONL path")
    p.add_argument("--arms", default="all", help="Preset (all|top_fast|round_a|round_b|round_c|round_d) or comma-list")
    p.add_argument("--views", default="polluted,clean", help="Comma-separated views: polluted,clean")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--max-length", type=int, default=16384)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--offload-base-kv", action="store_true")
    p.add_argument("--repo-root", default="third_party/Contextpollute")
    p.add_argument("--v3-dir", default="experiments/contextpollute_dual_gate_v3")
    p.add_argument("--cpu-smoke",action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    return p


if __name__ == "__main__":
    run_eval(build_parser().parse_args())
