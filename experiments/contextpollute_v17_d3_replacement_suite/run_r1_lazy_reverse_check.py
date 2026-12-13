#!/usr/bin/env python3
"""Route 1: Lazy Reverse-Check Detection & Counterfactual Verification (100% Training-Free).

Core idea — invert the D3 pipeline:
  Instead of running a supervised probe on every turn BEFORE decoding (which causes 96% Clean FP),
  let Vanilla decode up to the tool-name decision point (~6-20 tokens, <50 ms).
  1. Alarm Check (Zero-Training):
     Did Vanilla's predicted tool name `f_0` echo a tool call present in historical turns?
     If NOT -> zero alarm, zero intervention, continue Vanilla decoding (0% Clean FP!).
  2. Reverse Counterfactual Verification:
     If `f_0` echoed historical unit(s) `U_match`, temporarily age ONLY `U_match` with R(-4096)
     and re-decode the short tool name (~16 tokens) to get counterfactual tool `f_cf`.
     - If `f_cf == f_0`: the current user instruction genuinely supports `f_0` -> keep Vanilla!
     - If `f_cf != f_0`: historical turn was actively hijacking the decision!
       Optionally verify via a lightweight user-turn alignment score (`r1_flip_and_verify`)
       and finish argument generation via Counterfactual Prefix Replay (`r1_flip_replay`)
       on 100% untouched original KV so historical entities/IDs are never distorted.

Arms evaluated on both `polluted` and `clean` views:
  1. vanilla
  2. r1_flip_only         (accept counterfactual D5 whenever aging matched history flips tool name)
  3. r1_flip_and_verify   (accept flip only when current-user-turn entity/logit check supports flip)
  4. r1_flip_replay       (r1_flip_and_verify + Prefix Replay onto untouched original KV for args)
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

SUITE_DIR = Path(__file__).resolve().parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from v17_common import (
    apply_rope_shift_inplace,
    clone_kv_to_device,
    collect_eos_ids,
    extract_all_tool_names,
    extract_tool_name_from_text,
    entity_jaccard_and_recall,
    free_kv,
    get_current_user_text,
    get_unit_text_from_ids,
    logits_margin_and_entropy,
    offload_kv_to_cpu,
    print_dual_view_summary,
)


def decode_until_tool_name_or_end(
    model: Any,
    tokenizer: Any,
    last_id: int,
    kv_cache: Any,
    *,
    max_probe_tokens: int = 36,
) -> Dict[str, Any]:
    """Greedy decode until `"name": "<tool>"` is completed, EOS, or max_probe_tokens."""
    dev = next(model.parameters()).device
    eos_ids = collect_eos_ids(tokenizer, model)
    cur_id = int(last_id)
    gen_ids: List[int] = []
    margins: List[float] = []
    text_so_far = ""
    finished = False

    with torch.no_grad():
        for _ in range(max_probe_tokens):
            out = model(
                input_ids=torch.tensor([[cur_id]], dtype=torch.long, device=dev),
                past_key_values=kv_cache,
                use_cache=True,
            )
            logits_1d = out.logits[0, -1, :]
            m_val, _ = logits_margin_and_entropy(logits_1d)
            margins.append(m_val)
            nxt = int(torch.argmax(logits_1d).item())
            kv_cache = out.past_key_values
            if nxt in eos_ids:
                finished = True
                break
            gen_ids.append(nxt)
            piece = tokenizer.decode([nxt], skip_special_tokens=False)
            text_so_far += piece
            cur_id = nxt
            if extract_tool_name_from_text(text_so_far) is not None:
                break

    return {
        "gen_ids": gen_ids,
        "text": text_so_far,
        "tool_name": extract_tool_name_from_text(text_so_far),
        "mean_margin": float(sum(margins) / max(len(margins), 1)),
        "finished": finished,
        "kv_cache": kv_cache,
        "last_token": cur_id,
    }


def continue_greedy_decode(
    model: Any,
    tokenizer: Any,
    last_token: int,
    kv_cache: Any,
    prefix_ids: List[int],
    *,
    max_new_tokens: int = 192,
) -> str:
    dev = next(model.parameters()).device
    eos_ids = collect_eos_ids(tokenizer, model)
    cur_id = int(last_token)
    gen_ids = list(prefix_ids)
    rem = max(0, max_new_tokens - len(gen_ids))

    with torch.no_grad():
        for _ in range(rem):
            out = model(
                input_ids=torch.tensor([[cur_id]], dtype=torch.long, device=dev),
                past_key_values=kv_cache,
                use_cache=True,
            )
            nxt = int(torch.argmax(out.logits[0, -1, :]).item())
            kv_cache = out.past_key_values
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            cur_id = nxt
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


def replay_prefix_and_continue(
    model: Any,
    tokenizer: Any,
    last_prompt_id: int,
    clean_base_kv: Any,
    prefix_gen_ids: Sequence[int],
    *,
    max_new_tokens: int = 192,
) -> str:
    """Teacher-force replay `prefix_gen_ids` onto 100% untouched original KV, then continue decoding."""
    dev = next(model.parameters()).device
    eos_ids = collect_eos_ids(tokenizer, model)
    if len(prefix_gen_ids) >= max_new_tokens:
        return tokenizer.decode(list(prefix_gen_ids)[:max_new_tokens], skip_special_tokens=True)
    seq = [int(last_prompt_id)] + [int(t) for t in prefix_gen_ids]
    with torch.no_grad():
        out = model(
            input_ids=torch.tensor([seq], dtype=torch.long, device=dev),
            past_key_values=clean_base_kv,
            use_cache=True,
        )
        kv_cache = out.past_key_values
        nxt = int(torch.argmax(out.logits[0, -1, :]).item())
        gen_ids = list(prefix_gen_ids)
        if nxt not in eos_ids:
            gen_ids.append(nxt)
            cur_id = nxt
            rem = max(0, max_new_tokens - len(gen_ids))
            for _ in range(rem):
                out2 = model(
                    input_ids=torch.tensor([[cur_id]], dtype=torch.long, device=dev),
                    past_key_values=kv_cache,
                    use_cache=True,
                )
                nxt2 = int(torch.argmax(out2.logits[0, -1, :]).item())
                kv_cache = out2.past_key_values
                if nxt2 in eos_ids:
                    break
                gen_ids.append(nxt2)
                cur_id = nxt2
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


def decide_lazy_reverse_check(
    vanilla_tool: Optional[str],
    cf_tool: Optional[str],
    *,
    matched_units_entity_recall: float,
    vanilla_margin: float,
    cf_margin: float,
    entity_protect_thresh: float = 0.50,
    min_cf_margin_ratio: float = 0.70,
) -> Dict[str, Any]:
    """Pure decision logic (unit-testable offline) for Route 1 reverse counterfactual verification.

    - `accept_flip_only`: True iff `vanilla_tool` echoed a historical tool AND aging it flipped the tool.
    - `accept_verified`: additionally blocks flipping when:
        (a) the matched historical unit shares >= `entity_protect_thresh` of current user's entities
            (likely anaphoric / legitimate follow-up on the same object), OR
        (b) the counterfactual prediction is severely uncertain (`cf_margin < min_cf_margin_ratio * vanilla_margin`
            when `vanilla_margin` was already high).
    """
    flipped = (vanilla_tool is not None) and (cf_tool is not None) and (cf_tool != vanilla_tool)
    entity_protected = matched_units_entity_recall >= float(entity_protect_thresh)
    margin_ok = (cf_margin >= float(min_cf_margin_ratio) * max(vanilla_margin, 1e-3)) or (vanilla_margin < 3.0)
    accept_verified = bool(flipped and (not entity_protected) and margin_ok)
    return {
        "flipped": bool(flipped),
        "entity_protected": bool(entity_protected),
        "margin_ok": bool(margin_ok),
        "accept_flip_only": bool(flipped),
        "accept_verified": accept_verified,
    }


def run_r1(args: argparse.Namespace) -> None:
    if args.summarize_only:
        recs = [json.loads(line) for line in open(args.out, encoding="utf-8") if line.strip()]
        print_dual_view_summary(
            recs,
            ["vanilla", "r1_flip_only", "r1_flip_and_verify", "r1_flip_replay"],
            "Route 1: Lazy Reverse-Check (Training-Free)",
        )
        return

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    sys.path.insert(0, str(Path(args.v9_dir).resolve()))
    from v17_adapter import (
        build_context_units,
        clone_past_key_values,
        load_contextpollute_eval,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer

    evaluate_sample = load_contextpollute_eval(args.repo_root)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}, local_files_only=True
    )
    model.eval()
    dev = next(model.parameters()).device
    rope_theta = float(getattr(model.config, "rope_theta", 1000000.0))

    raw_samples = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    if args.max_samples > 0:
        raw_samples = raw_samples[: args.max_samples]
    shard_samples = [s for idx, s in enumerate(raw_samples) if idx % args.num_shards == args.shard_idx]

    views = [v.strip() for v in args.views.split(",") if v.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []

    done = set()
    if args.resume and out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            key = (rec["sample_id"], rec["view"])
            if key in done:
                raise ValueError(f"Duplicate record {key}")
            done.add(key)
            records.append(rec)
    with open(out_path, "a" if args.resume else "w", encoding="utf-8") as fout:
        for local_i, sample in enumerate(shard_samples):
            for vw in views:
                if (sample["id"], vw) in done:
                    continue
                ctx_key = "polluted_context" if vw == "polluted" else "original_context"
                messages = sample.get(ctx_key) or sample.get("messages")
                if not messages:
                    continue
                units, full_ids = build_context_units(tokenizer, messages, sample.get("current_tools") or sample.get("tools"))
                if args.max_length > 0 and len(full_ids) > args.max_length:
                    continue
                prefix_ids, last_id = full_ids[:-1], int(full_ids[-1])
                user_text = get_current_user_text(messages)

                # Base prefill (single forward)
                with torch.no_grad():
                    pre_out = model(
                        input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev),
                        logits_to_keep=1, use_cache=True,
                    )
                base_kv = pre_out.past_key_values
                if args.offload_base_kv:
                    base_kv = offload_kv_to_cpu(base_kv)

                # Step 1: Vanilla short probe up to tool name
                t0 = time.perf_counter()
                kv_van = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                van_probe = decode_until_tool_name_or_end(
                    model, tokenizer, last_id, kv_van, max_probe_tokens=args.max_probe_tokens
                )
                van_tool = van_probe["tool_name"]

                # Finish vanilla full decode
                if van_probe["finished"]:
                    van_text = tokenizer.decode(van_probe["gen_ids"], skip_special_tokens=True)
                else:
                    van_text = continue_greedy_decode(
                        model, tokenizer, van_probe["last_token"], van_probe["kv_cache"],
                        van_probe["gen_ids"], max_new_tokens=args.max_new_tokens,
                    )
                van_ms = (time.perf_counter() - t0) * 1000.0
                free_kv(van_probe["kv_cache"])

                # Find historical units whose tool name matches `van_tool`
                matched_spans: List[Tuple[Tuple[int, int], float]] = []
                max_ent_recall = 0.0
                if van_tool:
                    for u in units:
                        u_txt = get_unit_text_from_ids(tokenizer, full_ids, (u["start"], u["end"]))
                        hist_tools = extract_all_tool_names(u_txt)
                        if van_tool in hist_tools:
                            matched_spans.append(((int(u["start"]), int(u["end"])), 1.0))
                            _, rec = entity_jaccard_and_recall(user_text, u_txt)
                            max_ent_recall = max(max_ent_recall, rec)

                # Step 2: Lazy reverse check ONLY if alarm fired (`matched_spans` non-empty)
                arms_text: Dict[str, Tuple[str, bool, float]] = {
                    "vanilla": (van_text, False, van_ms),
                }
                check_meta: Dict[str, Any] = {
                    "van_tool": van_tool,
                    "n_matched_hist_units": len(matched_spans),
                    "max_entity_recall": round(max_ent_recall, 4),
                }

                if not matched_spans:
                    for arm_k in ("r1_flip_only", "r1_flip_and_verify", "r1_flip_replay"):
                        arms_text[arm_k] = (van_text, False, van_ms)
                else:
                    t1 = time.perf_counter()
                    kv_cf = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                    apply_rope_shift_inplace(
                        kv_cf, matched_spans, delta_pos=args.delta_pos,
                        rope_theta=rope_theta, start_layer_frac=args.start_layer_frac,
                    )
                    cf_probe = decode_until_tool_name_or_end(
                        model, tokenizer, last_id, kv_cf, max_probe_tokens=args.max_probe_tokens
                    )
                    cf_tool = cf_probe["tool_name"]
                    dec = decide_lazy_reverse_check(
                        van_tool, cf_tool,
                        matched_units_entity_recall=max_ent_recall,
                        vanilla_margin=van_probe["mean_margin"],
                        cf_margin=cf_probe["mean_margin"],
                        entity_protect_thresh=args.entity_protect_thresh,
                        min_cf_margin_ratio=args.min_cf_margin_ratio,
                    )
                    check_meta.update({"cf_tool": cf_tool, **dec})

                    if dec["accept_flip_only"]:
                        if cf_probe["finished"]:
                            cf_full_text = tokenizer.decode(cf_probe["gen_ids"], skip_special_tokens=True)
                        else:
                            cf_full_text = continue_greedy_decode(
                                model, tokenizer, cf_probe["last_token"], cf_probe["kv_cache"],
                                cf_probe["gen_ids"], max_new_tokens=args.max_new_tokens,
                            )
                        cf_ms = (time.perf_counter() - t1) * 1000.0
                        arms_text["r1_flip_only"] = (cf_full_text, True, van_ms + cf_ms)
                    else:
                        cf_ms = (time.perf_counter() - t1) * 1000.0
                        cf_full_text = van_text
                        arms_text["r1_flip_only"] = (van_text, False, van_ms + cf_ms)
                    free_kv(cf_probe["kv_cache"])

                    if dec["accept_verified"]:
                        arms_text["r1_flip_and_verify"] = (cf_full_text, True, van_ms + cf_ms)
                        t2 = time.perf_counter()
                        kv_rep = clone_kv_to_device(base_kv, dev, clone_past_key_values)
                        rep_text = replay_prefix_and_continue(
                            model, tokenizer, last_id, kv_rep, cf_probe["gen_ids"],
                            max_new_tokens=args.max_new_tokens,
                        )
                        rep_ms = (time.perf_counter() - t2) * 1000.0
                        free_kv(kv_rep)
                        arms_text["r1_flip_replay"] = (rep_text, True, van_ms + cf_ms + rep_ms)
                    else:
                        arms_text["r1_flip_and_verify"] = (van_text, False, van_ms + cf_ms)
                        arms_text["r1_flip_replay"] = (van_text, False, van_ms + cf_ms)

                free_kv(base_kv)

                arms_eval: Dict[str, Any] = {}
                for arm_k, (txt, trig, ms) in arms_text.items():
                    ev = evaluate_sample(sample, txt)
                    arms_eval[arm_k] = {
                        "behavior_correct": bool(ev.get("behavior_correct", False)),
                        "decision_correct": bool(ev.get("decision_correct", False)),
                        "tool_name_correct": bool(ev.get("tool_name_correct", False)),
                        "arg_exact_match": bool(ev.get("arg_exact_match", False)),
                        "triggered": bool(trig),
                        "ms": round(float(ms), 1),
                        "output": txt,
                    }

                rec = {
                    "sample_id": sample["id"],
                    "seed_id": sample["provenance"]["seed_id"],
                    "view": vw,
                    "check_meta": check_meta,
                    "arms": arms_eval,
                }
                records.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()

            if (local_i + 1) % 20 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    if args.num_shards == 1:
        print_dual_view_summary(
            records,
            ["vanilla", "r1_flip_only", "r1_flip_and_verify", "r1_flip_replay"],
            "Route 1: Lazy Reverse-Check (Training-Free)",
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Route 1: Lazy Reverse-Check (Training-Free)")
    p.add_argument("--data", type=str, default="third_party/Contextpollute/data/test_ood_600.jsonl")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    p.add_argument("--v9-dir", type=str, default="experiments/contextpollute_v9_d3_rope")
    p.add_argument("--repo-root", type=str, default="third_party/Contextpollute")
    p.add_argument("--views", type=str, default="polluted,clean")
    p.add_argument("--delta-pos", type=float, default=-4096.0)
    p.add_argument("--start-layer-frac", type=float, default=0.15)
    p.add_argument("--max-probe-tokens", type=int, default=36)
    p.add_argument("--entity-protect-thresh", type=float, default=0.50)
    p.add_argument("--min-cf-margin-ratio", type=float, default=0.70)
    p.add_argument("--max-length", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--offload-base-kv", action="store_true")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--summarize-only", action="store_true")
    run_r1(p.parse_args())


if __name__ == "__main__":
    main()
