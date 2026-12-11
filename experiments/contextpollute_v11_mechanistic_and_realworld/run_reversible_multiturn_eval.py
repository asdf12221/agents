#!/usr/bin/env python3
"""Reversible Multi-Turn Context Switching Benchmark (Turn t Isolate -> Turn t+1 Lossless Recall).

Directly demonstrates the irreplaceable advantage of D5 Isometric RoPE Virtual Aging over
destructive KV deletion (Delete-and-Shift / KVEraser):
  - Turn t   : Stale tool receipt `u` is isolated (`D5` rotates K by -4096*p; `Delete-and-Shift` physically deletes `u`).
  - Turn t+1 : User explicitly asks to recall a factual field (key=value) from the previously isolated receipt `u`.
               * `Delete-and-Shift`: permanent amnesia (KV entries are gone!).
               * `D5 (still aged)` : aged keys suppress recall.
               * `D5 (0ms inverse rotation +4096*p)`: exact lossless recall matching Vanilla upper bound!
Also measures exact L_inf KV key reconstruction error and 0ms wall-clock reversal time.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


def extract_recall_target(poll_msgs: List[Dict[str, Any]], msg_indices: List[int]) -> Optional[Tuple[str, str]]:
    """Deterministically extract a concrete (field_name, value) fact from a tool receipt message."""
    for mi in msg_indices:
        if mi >= len(poll_msgs):
            continue
        msg = poll_msgs[mi]
        if str(msg.get("role", "")).lower() != "tool":
            continue
        content = str(msg.get("content", "")).strip()
        try:
            obj = json.loads(content)
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, (str, int, float)) and 3 <= len(str(v)) <= 40 and str(k).lower() not in ("status", "ok", "success"):
                        return str(k), str(v)
        except Exception:
            pass
        m = re.search(r'"([A-Za-z0-9_]{3,24})"\s*:\s*"([^"]{3,36})"', content)
        if m and m.group(1).lower() not in ("status", "type", "role"):
            return m.group(1), m.group(2)
    return None


def check_recall_hit(output_text: str, target_val: str) -> bool:
    return target_val.lower() in output_text.lower()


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


def run_reversible_eval(args: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(Path(args.v3_dir).resolve()))
    sys.path.insert(0, str(Path(args.aligned_dir).resolve()))
    sys.path.insert(0, str(Path(args.v9_dir).resolve()))

    from run_contextpollute_dual_gate_probe import (
        compute_message_token_spans,
        get_decoder_layers,
        get_pre_mlp_module,
    )
    from run_contextpollute_gated_eval import build_atomic_tool_turns, clone_kv_cache
    from aligned_baselines import apply_delete_and_shift_inplace, get_rope_theta
    from d3_rope_unified import (
        apply_d5_rope_time_shift_inplace,
        get_k_tensor,
        greedy_decode_plain,
        iter_kv_layers,
        load_d3_gate_bundle,
        score_units_d3,
        select_d3_units,
    )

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
    dev_map = {"": "cuda:0"} if torch.cuda.is_available() else None
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map=dev_map,
        attn_implementation="sdpa",
        trust_remote_code=True,
        local_files_only=True,
    )
    model.eval()
    dev = model.device
    dec_layers = get_decoder_layers(model)
    rope_theta = get_rope_theta(model)

    probe_buf: Dict[int, torch.Tensor] = {}
    cap_probe = [False]
    handles = []
    for li in hook_layers:
        def _mk(idx: int):
            def _h(_m, inp):
                if cap_probe[0]:
                    probe_buf[idx] = inp[0][0].detach().to(torch.float32).cpu()
            return _h
        handles.append(get_pre_mlp_module(dec_layers[li]).register_forward_pre_hook(_mk(li)))

    def _decode_followup(kv_cache: Any, followup_ids: List[int]) -> str:
        """Append Turn t+1 user recall prompt onto existing Turn t KV cache and decode."""
        with torch.inference_mode():
            out = model(
                input_ids=torch.tensor([followup_ids[:-1]], dtype=torch.long, device=dev),
                past_key_values=kv_cache,
                use_cache=True,
                logits_to_keep=1,
            )
        return greedy_decode_plain(model, tok, followup_ids[-1], out.past_key_values, max_new_tokens=96)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    try:
        with out_path.open("w", encoding="utf-8") as fout:
            for local_i, row in enumerate(shard_rows):
                poll_msgs = row["polluted_context"]
                tools = row.get("current_tools") or row.get("tools") or None
                full_ids, msg_spans = compute_message_token_spans(tok, poll_msgs, tools, max_length=args.max_length)
                if len(full_ids) < 12:
                    continue
                prefix_ids, last_id = full_ids[:-1], full_ids[-1]
                prefix_len = len(prefix_ids)

                probe_buf.clear()
                cap_probe[0] = True
                with torch.inference_mode():
                    pre_out = model(
                        input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=dev),
                        use_cache=True,
                        logits_to_keep=1,
                    )
                base_kv = pre_out.past_key_values
                d3_prefix_h = [probe_buf[li].clone() for li in d3_rcpt_layers]
                c_q = clone_kv_cache(base_kv)
                probe_buf.clear()
                with torch.inference_mode():
                    model(
                        input_ids=torch.tensor([[last_id]], dtype=torch.long, device=dev),
                        past_key_values=c_q,
                        use_cache=False,
                        logits_to_keep=1,
                    )
                _free_kv(c_q)
                cap_probe[0] = False
                hq_d3 = [probe_buf[li][-1].clone() for li in d3_rcpt_layers]
                probe_buf.clear()

                if args.offload_base_kv:
                    base_kv = _offload_kv_to_cpu(base_kv)

                d3_scored = score_units_d3(
                    poll_msgs, msg_spans, prefix_len, d3_prefix_h,
                    d3_bundle["full_gate"], build_atomic_tool_turns, hq_list=hq_d3,
                )
                d3_poll = select_d3_units(d3_scored, threshold=float(args.d3_threshold), max_units=0)
                if not d3_poll:
                    _free_kv(base_kv)
                    del pre_out
                    continue

                # Map detected spans back to messages to extract a verifiable recall fact
                d3_units = [
                    u for u in build_atomic_tool_turns(poll_msgs)
                    if any(str(poll_msgs[m].get("role", "")).lower() in ("assistant", "tool") and m < len(msg_spans) and min(int(msg_spans[m][1]), prefix_len) > max(0, int(msg_spans[m][0])) for m in u)
                ]
                poll_set = {sp for sp, _ in d3_poll}
                poll_msg_ids: List[int] = []
                for u_msgs, (sp, _) in zip(d3_units, d3_scored):
                    if sp in poll_set:
                        poll_msg_ids.extend(u_msgs)

                target = extract_recall_target(poll_msgs, poll_msg_ids)
                if target is None:
                    _free_kv(base_kv)
                    del pre_out
                    continue
                field_k, field_v = target

                # Build properly chat-templated Turn t+1 recall prompt suffix tokens
                followup_text = (
                    f"Actually, going back to the earlier tool output in our conversation, "
                    f"what was the exact value of `{field_k}`? Reply with only the exact value."
                )
                def _tpl(m_list: List[Dict[str, Any]], gen: bool) -> List[int]:
                    try:
                        ids = tok.apply_chat_template(m_list, tokenize=True, add_generation_prompt=gen, enable_thinking=False)
                    except TypeError:
                        ids = tok.apply_chat_template(m_list, tokenize=True, add_generation_prompt=gen)
                    return ids.tolist() if hasattr(ids, "tolist") else list(ids)

                dummy_base = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "Understood."}]
                dummy_ext = dummy_base + [{"role": "user", "content": followup_text}]
                base_ids_d = _tpl(dummy_base, False)
                ext_ids_d = _tpl(dummy_ext, True)
                turn_suffix_ids = ext_ids_d[len(base_ids_d):] if ext_ids_d[:len(base_ids_d)] == base_ids_d else tok.encode("\nUser: " + followup_text + "\nAssistant:", add_special_tokens=False)
                eos_list = [int(tok.eos_token_id)] if tok.eos_token_id is not None else []
                followup_ids = [int(last_id)] + tok.encode("Understood.", add_special_tokens=False) + eos_list + turn_suffix_ids
                if len(followup_ids) < 2:
                    _free_kv(base_kv)
                    del pre_out
                    continue

                # 1. Vanilla upper bound (never isolated)
                c = _clone_kv_to_device(base_kv, dev, clone_kv_cache)
                out_van = _decode_followup(c, followup_ids)
                _free_kv(c)

                # 2. Delete-and-Shift (physically deleted at Turn t -> permanent amnesia at Turn t+1)
                c = _clone_kv_to_device(base_kv, dev, clone_kv_cache)
                apply_delete_and_shift_inplace(c, d3_poll, rope_theta=rope_theta)
                out_del = _decode_followup(c, followup_ids)
                _free_kv(c)

                # 3. D5 Aged (still rotated at -4096)
                c = _clone_kv_to_device(base_kv, dev, clone_kv_cache)
                apply_d5_rope_time_shift_inplace(c, d3_poll, delta_pos=-4096.0, rope_theta=rope_theta)
                out_aged = _decode_followup(c, followup_ids)
                _free_kv(c)

                # 4. D5 Restored (0ms exact inverse rotation +4096 -> lossless recovery!)
                c = _clone_kv_to_device(base_kv, dev, clone_kv_cache)
                apply_d5_rope_time_shift_inplace(c, d3_poll, delta_pos=-4096.0, rope_theta=rope_theta)
                t0 = time.perf_counter()
                apply_d5_rope_time_shift_inplace(c, d3_poll, delta_pos=+4096.0, rope_theta=rope_theta)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                restore_ms = (time.perf_counter() - t0) * 1000.0

                # Measure exact L_inf key reconstruction error on the rotated span
                n_ly, mode = iter_kv_layers(base_kv)
                max_err = 0.0
                for li in range(int(n_ly * 0.15), n_ly):
                    k0 = get_k_tensor(base_kv, li, mode)
                    k1 = get_k_tensor(c, li, mode)
                    err = float((k1.detach().cpu().float() - k0.detach().cpu().float()).abs().max().item())
                    if err > max_err:
                        max_err = err

                out_restored = _decode_followup(c, followup_ids)
                _free_kv(c)
                _free_kv(base_kv)
                del pre_out
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                fout.write(
                    json.dumps(
                        {
                            "sample_id": row.get("sample_id") or row.get("id") or str(local_i),
                            "field": field_k,
                            "target": field_v,
                            "restore_ms": round(restore_ms, 3),
                            "max_k_linf_err": round(max_err, 6),
                            "hits": {
                                "vanilla_upper": check_recall_hit(out_van, field_v),
                                "delete_and_shift": check_recall_hit(out_del, field_v),
                                "d5_still_aged": check_recall_hit(out_aged, field_v),
                                "d5_restored_0ms": check_recall_hit(out_restored, field_v),
                            },
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                if (local_i + 1) % 25 == 0:
                    print(f"[v11-Reversible shard {args.shard_idx}] {local_i + 1}/{len(shard_rows)} ({time.perf_counter() - t_start:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()


def summarize(out_path: Path) -> None:
    rows = [json.loads(l) for l in out_path.open(encoding="utf-8") if l.strip()]
    if not rows:
        print("No rows found.")
        return
    n = len(rows)
    res: Dict[str, float] = {}
    print(f"\n=== Reversible Multi-Turn Recall Summary (N={n}) ===")
    for k in ("vanilla_upper", "delete_and_shift", "d5_still_aged", "d5_restored_0ms"):
        acc = float(np.mean([1.0 if r["hits"][k] else 0.0 for r in rows]) * 100.0)
        res[k] = round(acc, 2)
        print(f"  {k:20s}: {acc:6.2f}%")
    mean_ms = float(np.mean([r["restore_ms"] for r in rows]))
    mean_err = float(np.mean([r["max_k_linf_err"] for r in rows]))
    print(f"  Mean 0ms Restore Latency : {mean_ms:.3f} ms | Mean Max |K_restored - K_orig| : {mean_err:.6f}")
    out_path.with_suffix(".summary.json").write_text(
        json.dumps({"n": n, "recall_pct": res, "mean_restore_ms": round(mean_ms, 3), "mean_max_k_linf_err": round(mean_err, 6)}, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--bundle", type=str, default="")
    ap.add_argument("--d3-ckpt", type=str, default="")
    ap.add_argument("--v3-dir", type=str, default="experiments/contextpollute_dual_gate_v3")
    ap.add_argument("--aligned-dir", type=str, default="experiments/contextpollute_aligned_baselines")
    ap.add_argument("--v9-dir", type=str, default="experiments/contextpollute_v9_d3_rope")
    ap.add_argument("--d3-threshold", type=float, default=0.50)
    ap.add_argument("--max-length", type=int, default=0)
    ap.add_argument("--max-samples", type=int, default=200)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--offload-base-kv", action="store_true")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    if args.summarize_only:
        summarize(Path(args.out))
    else:
        run_reversible_eval(args)


if __name__ == "__main__":
    main()
