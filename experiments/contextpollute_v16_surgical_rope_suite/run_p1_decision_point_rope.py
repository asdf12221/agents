#!/usr/bin/env python3
"""Plan 1: Decision-Point RoPE Intervention (Token Trie Branching-Only Rotation).

Core hypothesis:
  Context pollution impacts tool selection primarily at the 1-2 branching tokens where
  multiple legal candidate tool names diverge in the Token Trie (|C_t| > 1):
    Delta_t = -4096 * p_i  if |C_t| > 1  else  0

Arms evaluated on BOTH Polluted and Clean views (OOD-600):
  1. vanilla:                       Standard unconstrained Vanilla
  2. vanilla_trie_constrained:      Same Token Trie constraint, zero RoPE intervention
  3. d5_full_horizon:               Full-horizon D5 (-4096 * p_i throughout)
  4. p1_decision_point_only:        Rotate ONLY at Trie branching steps |C_t| > 1 (no logit masking)
  5. p1_decision_point_trie:        Rotate ONLY at Trie branching steps |C_t| > 1 + Trie masking
  6. p1_random_k_steps_control:     Rotate at K randomly chosen steps (matched to sample's branch count K)
"""
from __future__ import annotations

import argparse
import hashlib
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from surgical_rope_common import (
    ToolNameEntryDetector,
    ToolNameTokenTrie,
    apply_head_weighted_rope_inplace,
    clone_kv_to_device,
    collect_eos_ids,
    free_kv,
    get_inv_freq,
    offload_kv_to_cpu,
    print_dual_view_summary,
)


def decode_decision_point(
    model: Any,
    tok: Any,
    last_token_id: int,
    cache: Any,
    active_spans: Sequence[Tuple[Tuple[int, int], float]],
    trie: ToolNameTokenTrie,
    *,
    mode: str,
    delta_pos: float = -4096.0,
    inv_freq: Optional[torch.Tensor] = None,
    rope_theta: float = 1000000.0,
    start_layer_frac: float = 0.15,
    random_steps: Optional[Set[int]] = None,
    max_new_tokens: int = 192,
) -> Tuple[str, Dict[str, Any]]:
    """Decode a single arm for Plan 1 with exact toggle-on / toggle-off RoPE at branching points."""
    dev = model.device
    eos_ids = collect_eos_ids(tok)
    cur_token = torch.tensor([[last_token_id]], dtype=torch.long, device=dev)
    gen_ids: List[int] = []

    use_trie_mask = mode in ("vanilla_trie_constrained", "p1_decision_point_trie")
    use_branch_rot = mode in ("p1_decision_point_only", "p1_decision_point_trie")
    use_rand_rot = (mode == "p1_random_k_steps_control") and bool(random_steps)

    rotated_now = False
    if mode == "d5_full_horizon" and active_spans:
        apply_head_weighted_rope_inplace(cache, active_spans, delta_pos=delta_pos, inv_freq=inv_freq, rope_theta=rope_theta, start_layer_frac=start_layer_frac)
        rotated_now = True

    entry_det = ToolNameEntryDetector()
    in_trie = False
    trie_node = None
    branch_steps: List[int] = []

    def _set_rot(want_on: bool) -> None:
        nonlocal rotated_now
        if not active_spans or want_on == rotated_now:
            return
        d = float(delta_pos) if want_on else -float(delta_pos)
        apply_head_weighted_rope_inplace(cache, active_spans, delta_pos=d, inv_freq=inv_freq, rope_theta=rope_theta, start_layer_frac=start_layer_frac)
        rotated_now = want_on

    with torch.no_grad():
        for step in range(max_new_tokens):
            is_branch = in_trie and trie.is_branching(trie_node)
            if is_branch:
                branch_steps.append(step)

            if use_branch_rot:
                _set_rot(is_branch)
            elif use_rand_rot:
                _set_rot(step in random_steps)

            out = model(input_ids=cur_token, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            logits = out.logits[0, -1, :]

            if use_trie_mask and in_trie and trie_node is not None:
                allowed = trie.allowed_next(trie_node)
                if allowed:
                    masked = torch.full_like(logits, float("-inf"))
                    masked[allowed] = logits[allowed]
                    nxt = int(masked.argmax(dim=-1).item())
                else:
                    nxt = int(logits.argmax(dim=-1).item())
            else:
                nxt = int(logits.argmax(dim=-1).item())

            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            cur_token = torch.tensor([[nxt]], dtype=torch.long, device=dev)

            # Update Trie state machine
            piece = tok.decode([nxt], skip_special_tokens=False)
            if not in_trie:
                if entry_det.feed(piece) and trie.n_tools > 0:
                    trie_node = trie.prefix_nodes.get(entry_det.name_prefix)
                    in_trie = trie_node is not None
            else:
                if '"' in piece and (trie_node is None or trie_node.is_end):
                    in_trie = False
                    trie_node = None
                else:
                    nxt_node = trie.step(trie_node, nxt)
                    if nxt_node is None:
                        in_trie = False
                        trie_node = None
                    else:
                        trie_node = nxt_node

        # Always leave cache clean if temporary rotation was active
        if use_branch_rot or use_rand_rot:
            _set_rot(False)

    return tok.decode(gen_ids, skip_special_tokens=True), {
        "n_tokens": len(gen_ids),
        "n_branch_steps": len(branch_steps),
        "branch_steps": branch_steps,
        "random_steps": sorted(random_steps or ()),
        "executed_random_steps": sum(t < len(gen_ids) for t in random_steps or ()),
    }


@torch.inference_mode()
def run_p1(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    sys.path.insert(0, str(Path(args.v9_dir).resolve()))
    from run_contextpollute_dual_gate_probe import compute_message_token_spans, get_decoder_layers, get_pre_mlp_module
    from run_contextpollute_gated_eval import build_atomic_tool_turns, clone_kv_cache, load_official_metrics, parse_action_compat
    from d3_rope_unified import load_d3_gate_bundle, score_units_d3, select_d3_units

    metrics_mod = load_official_metrics(Path(args.repo_root))
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    d3_bundle = load_d3_gate_bundle(args.d3_ckpt)
    dec_layer = int(bundle.get("decision_layer", bundle.get("dec_layer")))
    d3_rcpt_layers = [int(x) for x in d3_bundle["rcpt_layers"]]
    hook_layers = sorted(set([dec_layer] + d3_rcpt_layers))

    rows = [json.loads(l) for l in Path(args.data).open(encoding="utf-8") if l.strip()]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    shard_rows = [r for i, r in enumerate(rows) if (i % args.num_shards) == args.shard_idx]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": args.device}, attn_implementation="sdpa",
        trust_remote_code=True, local_files_only=True,
    )
    model.eval()
    dev = model.device
    dec_layers = get_decoder_layers(model)
    rope_params = getattr(model.config, "rope_parameters", None)
    rope_theta = float((rope_params.get("rope_theta") if isinstance(rope_params, dict) and "rope_theta" in rope_params else None) or getattr(model.config, "rope_theta", 1000000.0))
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads))
    inv_freq = get_inv_freq(head_dim, rope_theta, model=model)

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

    active_views = [v.strip() for v in args.views.split(",") if v.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    try:
        with out_path.open("x", encoding="utf-8") as fout:
            for local_i, row in enumerate(shard_rows):
                tools = row.get("current_tools") or row.get("tools") or None
                trie = ToolNameTokenTrie.from_tools_and_tokenizer(tools, tok)
                rec: Dict[str, Any] = {"sample_id": row["id"], "seed_id": row["provenance"]["seed_id"], "n_tools": trie.n_tools, "views": {}}

                for view_name, ctx_key in (("polluted", "polluted_context"), ("clean", "original_context")):
                    if view_name not in active_views:
                        continue
                    msgs = row[ctx_key]
                    full_ids, msg_spans = compute_message_token_spans(tok, msgs, tools, max_length=args.max_length)
                    if len(full_ids) < 2 or (args.max_length > 0 and len(full_ids) > args.max_length):
                        raise ValueError(f"Unsupported prompt length for {row['id']}")
                    prefix_ids, last_id = full_ids[:-1], full_ids[-1]
                    prefix_len = len(prefix_ids)

                    probe_buf.clear(); cap_probe[0] = True
                    with torch.inference_mode():
                        pre_out = model(input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev), use_cache=True, logits_to_keep=1)
                    kv_base = pre_out.past_key_values
                    d3_h = [probe_buf[li].clone() for li in d3_rcpt_layers]

                    c_q = clone_kv_cache(kv_base); probe_buf.clear()
                    with torch.inference_mode():
                        model(input_ids=torch.tensor([[last_id]], dtype=torch.long, device=dev), past_key_values=c_q, use_cache=False, logits_to_keep=1)
                    free_kv(c_q); cap_probe[0] = False
                    hq_dec = F.normalize(probe_buf[dec_layer][-1], p=2, dim=-1)
                    hq_d3 = [probe_buf[li][-1].clone() for li in d3_rcpt_layers]
                    probe_buf.clear()
                    if args.offload_base_kv:
                        kv_base = offload_kv_to_cpu(kv_base)

                    p_call = float(torch.sigmoid(hq_dec @ bundle["decision_weight"].float() + float(bundle["decision_bias"])).item())
                    scored = score_units_d3(msgs, msg_spans, prefix_len, d3_h, d3_bundle["full_gate"], build_atomic_tool_turns, hq_list=hq_d3)
                    sel = select_d3_units(scored, threshold=float(args.d3_threshold), max_units=0)
                    active_spans = sel if (p_call >= args.call_threshold) else []

                    arms_out: Dict[str, Any] = {}
                    matched_k = ref_len = 0
                    for arm in ("vanilla", "vanilla_trie_constrained", "d5_full_horizon", "p1_decision_point_only", "p1_decision_point_trie", "p1_random_k_steps_control"):
                        rand_set = None
                        if arm == "p1_random_k_steps_control":
                            key = f"42|{row['id']}|{view_name}".encode("utf-8")
                            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
                            rand_set = set(int(x) for x in rng.choice(ref_len, size=matched_k, replace=False))
                        t0 = time.perf_counter()
                        c = clone_kv_to_device(kv_base, dev, clone_kv_cache)
                        raw, meta = decode_decision_point(
                            model, tok, last_id, c, active_spans, trie, mode=arm,
                            delta_pos=float(args.delta_pos), inv_freq=inv_freq, rope_theta=rope_theta,
                            start_layer_frac=args.start_layer_frac, random_steps=rand_set, max_new_tokens=args.max_new_tokens,
                        )
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        free_kv(c)
                        if arm == "p1_decision_point_only":
                            matched_k = sum(i < meta["n_tokens"] for i in meta["branch_steps"])
                            ref_len = meta["n_tokens"]
                        ev = metrics_mod.evaluate_sample(row, parse_action_compat(metrics_mod, raw))
                        arms_out[arm] = {"raw": raw, "latency_ms": round(dt_ms, 2), "meta": meta, "eval": ev}

                    free_kv(kv_base)
                    rec["views"][view_name] = {"n_spans": len(active_spans), "arms": arms_out}

                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                if (local_i + 1) % 20 == 0 or (local_i + 1) == len(shard_rows):
                    gc.collect()
                    print(f"[Plan1 shard {args.shard_idx}] {local_i + 1}/{len(shard_rows)} ({time.perf_counter() - t_start:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, default="third_party/Contextpollute/data/test_ood_600.jsonl")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--bundle", type=str, default="")
    p.add_argument("--d3-ckpt", type=str, default="")
    p.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    p.add_argument("--v9-dir", type=str, default="experiments/contextpollute_v9_d3_rope")
    p.add_argument("--repo-root", type=str, default="third_party/Contextpollute")
    p.add_argument("--views", type=str, default="polluted,clean")
    p.add_argument("--delta-pos", type=float, default=-4096.0)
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
        rows = [json.loads(l) for l in Path(args.out).open(encoding="utf-8") if l.strip()]
        print_dual_view_summary("p1", rows, args)
        # Also report average number of rotated branching tokens
        for v in ("polluted", "clean"):
            bs = [r["views"][v]["arms"]["p1_decision_point_only"]["meta"]["n_branch_steps"] for r in rows if v in r.get("views", {})]
            if bs:
                print(f"  [{v.upper()}] Mean rotated branching tokens per call: {np.mean(bs):.2f} (median {np.median(bs):.1f})")
    else:
        run_p1(args)


if __name__ == "__main__":
    main()
