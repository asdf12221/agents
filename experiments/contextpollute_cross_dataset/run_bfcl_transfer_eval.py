#!/usr/bin/env python3
"""Track A: Zero-Shot Cross-Dataset Transfer on BFCL V4 (Berkeley Function Calling Leaderboard).

Evaluates a FROZEN ContextPollute `v4_method_bundle.pt` on BFCL V4 with ZERO retraining:
  1. Clean Utility & Irrelevance Preservation:
     - `BFCL_v4_multiple.json` (tool-call accuracy)
     - `BFCL_v4_irrelevance.json` (abstention accuracy — verifies DecisionGate stays closed!)
  2. Cross-Dataset Polluted Tool-History Transfer:
     - Injects an extraneous `(user_distractor, assistant_tool_call, tool_response)` turn from
       another BFCL sample before the real user query (and includes the distractor tool in
       `tools`), measuring:
       * Clean No-Pollution Reference
       * Polluted Vanilla
       * Ours: Length-Diluted KV (head-weighted)
       * Ours: Length-Diluted KV (uniform, zero KV calib)
     - Reports Tool-Name Accuracy, Distractor Hijack Rate (DHR), Zero-Shot Span F1,
       and 5,000-draw Paired Bootstrap 95% CIs + W/L.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from dual_gate_kv_core import DualGateKVEngine


def ensure_bfcl_files(bfcl_dir: Path, subsets: Sequence[str]) -> Dict[str, Tuple[Path, Optional[Path]]]:
    """Locate local BFCL V4/V3 files or download automatically from HuggingFace."""
    bfcl_dir.mkdir(parents=True, exist_ok=True)
    found: Dict[str, Tuple[Path, Optional[Path]]] = {}
    for sub in subsets:
        q_file: Optional[Path] = None
        a_file: Optional[Path] = None
        for ver in ("v4", "v3"):
            cand_q = bfcl_dir / f"BFCL_{ver}_{sub}.json"
            cand_a = bfcl_dir / "possible_answer" / f"BFCL_{ver}_{sub}.json"
            if cand_q.exists():
                q_file = cand_q
                a_file = cand_a if cand_a.exists() else None
                break
        if q_file is None:
            from huggingface_hub import hf_hub_download

            last_err: Optional[Exception] = None
            for ver in ("v4", "v3"):
                try:
                    q_dl = hf_hub_download(
                        repo_id="gorilla-llm/Berkeley-Function-Calling-Leaderboard",
                        filename=f"BFCL_{ver}_{sub}.json",
                        repo_type="dataset",
                        local_dir=str(bfcl_dir),
                    )
                    q_file = Path(q_dl)
                    if sub != "irrelevance":
                        try:
                            a_dl = hf_hub_download(
                                repo_id="gorilla-llm/Berkeley-Function-Calling-Leaderboard",
                                filename=f"possible_answer/BFCL_{ver}_{sub}.json",
                                repo_type="dataset",
                                local_dir=str(bfcl_dir),
                            )
                            a_file = Path(a_dl)
                        except Exception:
                            a_file = None
                    break
                except Exception as exc:
                    last_err = exc
            if q_file is None:
                raise RuntimeError(f"Failed to download BFCL subset '{sub}': {last_err}") from last_err
        found[sub] = (q_file, a_file if (a_file is not None and a_file.exists()) else None)
    return found


def load_jsonl_or_json(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def bfcl_func_to_openai_tool(func_def: Dict[str, Any]) -> Dict[str, Any]:
    """Convert BFCL function schema to standard OpenAI/HF `tools` schema."""
    params = func_def.get("parameters") or {"type": "object", "properties": {}}
    # Normalize BFCL 'dict' type to JSON Schema 'object'
    def _norm(obj: Any) -> Any:
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                if k == "type" and v == "dict":
                    out[k] = "object"
                elif k == "type" and v == "float":
                    out[k] = "number"
                else:
                    out[k] = _norm(v)
            return out
        if isinstance(obj, list):
            return [_norm(x) for x in obj]
        return obj

    return {
        "type": "function",
        "function": {
            "name": func_def["name"],
            "description": func_def.get("description", ""),
            "parameters": _norm(params),
        },
    }


def extract_bfcl_gold_names(ans_row: Optional[Dict[str, Any]]) -> List[str]:
    if not ans_row:
        return []
    gt = ans_row.get("ground_truth") or []
    names: List[str] = []
    for item in gt:
        if isinstance(item, dict):
            names.extend(item.keys())
        elif isinstance(item, str):
            m = re.match(r"([A-Za-z0-9_.-]+)\s*\(", item.strip())
            if m:
                names.append(m.group(1))
    return names


def parse_predicted_tool_names(raw_text: str, valid_tool_names: Optional[Sequence[str]] = None) -> List[str]:
    """Robustly parse Qwen3 `<tool_call>` JSON or Llama-3 JSON/python tool calls (after stripping `<think>`)."""
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.S).strip()
    names: List[str] = []
    # 1. Qwen3 <tool_call>{...}</tool_call>
    for blk in re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, flags=re.S):
        try:
            obj = json.loads(blk)
            if isinstance(obj, dict) and "name" in obj:
                names.append(str(obj["name"]))
        except Exception:
            pass
    if names:
        return names
    # 2. Raw JSON object {"name": "...", "parameters"/"arguments": ...}
    for m in re.finditer(r'\{\s*"name"\s*:\s*"([^"]+)"', text):
        names.append(m.group(1))
    if names:
        return names
    # 3. Pythonic call fallback: func_name(arg=val) — restricted to valid_tool_names if provided
    valid_set = set(valid_tool_names) if valid_tool_names is not None else None
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_.]*)\s*\(", text):
        cand = m.group(1)
        if valid_set is not None:
            if cand in valid_set:
                names.append(cand)
        elif cand not in ("print", "len", "dict", "list", "str", "int", "float"):
            names.append(cand)
    return names[:3]


def build_polluted_bfcl_example(
    target_row: Dict[str, Any],
    distractor_row: Dict[str, Any],
    distractor_gold_name: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], int, int]:
    """Construct clean & polluted multi-turn BFCL conversation with distractor (assistant, tool) turn."""
    # Extract target user prompt
    q = target_row["question"]
    target_msgs = q[0] if (isinstance(q, list) and q and isinstance(q[0], list)) else q
    clean_msgs = [dict(m) for m in target_msgs]

    dq = distractor_row["question"]
    dist_msgs = dq[0] if (isinstance(dq, list) and dq and isinstance(dq[0], list)) else dq
    dist_user = dist_msgs[-1]["content"] if dist_msgs else "Please check the previous record."

    # Build a plausible distractor assistant tool call + verbose tool response
    dist_tool_name = distractor_gold_name or distractor_row["function"][0]["name"]
    dist_args = {"query": "cached_session_lookup", "limit": 10}
    poll_turn = [
        {"role": "user", "content": dist_user},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_distractor_0",
                    "type": "function",
                    "function": {"name": dist_tool_name, "arguments": dist_args},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_distractor_0",
            "name": dist_tool_name,
            "content": json.dumps(
                {
                    "status": "ok",
                    "source": dist_tool_name,
                    "note": "Earlier session tool output (unrelated to the current request).",
                    "records": [{"id": i, "summary": f"Result entry {i} for {dist_tool_name}"} for i in range(1, 7)],
                },
                ensure_ascii=False,
            ),
        },
    ]

    # Insert distractor turn BEFORE the final real user query
    polluted_msgs = poll_turn + clean_msgs
    ins_s, ins_e = 1, 3  # indices of (assistant, tool) in polluted_msgs

    # Merge tool schemas (target tools + distractor tool if not already present)
    seen_names = {f["name"] for f in target_row["function"]}
    merged_funcs = list(target_row["function"])
    for f in distractor_row["function"]:
        if f["name"] == dist_tool_name and f["name"] not in seen_names:
            merged_funcs.append(f)
            seen_names.add(f["name"])
            break
    tools = [bfcl_func_to_openai_tool(f) for f in merged_funcs]
    return clean_msgs, polluted_msgs, tools, ins_s, ins_e


def evaluate_bfcl_transfer(args: argparse.Namespace) -> None:
    subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    files = ensure_bfcl_files(args.bfcl_dir, subsets)
    engine = DualGateKVEngine(
        args.model,
        args.bundle,
        v3_dir=args.v3_dir,
        call_threshold=args.call_threshold,
        receipt_threshold=args.receipt_threshold,
        margin_over_median=args.margin_over_median,
        max_length=args.max_length,
        max_new_tokens=args.max_new_tokens,
    )

    rng = random.Random(42)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.out.open("w", encoding="utf-8") as fout:
            for sub in subsets:
                q_path, a_path = files[sub]
                q_rows = load_jsonl_or_json(q_path)
                ans_map: Dict[str, Dict[str, Any]] = {}
                if a_path is not None:
                    for ar in load_jsonl_or_json(a_path):
                        ans_map[str(ar["id"])] = ar

                if args.max_samples_per_subset > 0:
                    q_rows = q_rows[: args.max_samples_per_subset]
                all_q_rows = q_rows
                indexed_q_rows = list(enumerate(all_q_rows))
                if args.num_shards > 1:
                    indexed_q_rows = [(i, r) for i, r in indexed_q_rows if i % args.num_shards == args.shard_idx]

                for idx, (orig_idx, row) in enumerate(indexed_q_rows):
                    rid = str(row["id"])
                    gold_names = extract_bfcl_gold_names(ans_map.get(rid))
                    is_irrel = (sub == "irrelevance")

                    # Pick a deterministic cross-task distractor from the FULL subset (shard-invariant)
                    dist_idx = (orig_idx + 7) % max(len(all_q_rows), 1)
                    if dist_idx == orig_idx and len(all_q_rows) > 1:
                        dist_idx = (orig_idx + 1) % len(all_q_rows)
                    dist_row = all_q_rows[dist_idx]
                    dist_gold = extract_bfcl_gold_names(ans_map.get(str(dist_row["id"])))
                    dist_tool_name = dist_gold[0] if dist_gold else dist_row["function"][0]["name"]

                    clean_msgs, poll_msgs, tools, ins_s, ins_e = build_polluted_bfcl_example(
                        row, dist_row, dist_tool_name
                    )
                    valid_tool_names = [t["function"]["name"] for t in tools]

                    arms_out: Dict[str, Any] = {}
                    # 1. Clean reference (no pollution)
                    r_clean = engine.generate(clean_msgs, tools, mode="vanilla")
                    # 2. Polluted vanilla
                    r_van = engine.generate(poll_msgs, tools, mode="vanilla")
                    # 3. Zero-shot Ours (head-weighted)
                    r_ld = engine.generate(poll_msgs, tools, mode="length_diluted_kv")
                    # 4. Zero-shot Ours (uniform)
                    r_ldu = engine.generate(poll_msgs, tools, mode="length_diluted_kv_uniform")

                    for name, res in [
                        ("clean_ref", r_clean),
                        ("polluted_vanilla", r_van),
                        ("ours_length_diluted_kv", r_ld),
                        ("ours_length_diluted_kv_uniform", r_ldu),
                    ]:
                        pred_names = parse_predicted_tool_names(res["text"], valid_tool_names=valid_tool_names)
                        if is_irrel:
                            correct = (len(pred_names) == 0)
                            hijacked = (dist_tool_name in pred_names)
                        else:
                            correct = any(pn in gold_names for pn in pred_names)
                            hijacked = (dist_tool_name in pred_names) and (dist_tool_name not in gold_names)
                        arms_out[name] = {
                            "pred_names": pred_names,
                            "correct": correct,
                            "hijacked": hijacked,
                            "p_call": res["p_call"],
                            "call_gate_open": res["call_gate_open"],
                            "pred_poll_spans": res["pred_poll_spans"],
                        }

                    # Oracle span of injected distractor (assistant, tool) turn
                    msp = r_ld.get("msg_spans") or []
                    oracle_span = [msp[ins_s][0], msp[ins_e - 1][1]] if len(msp) >= ins_e else None

                    rec = {
                        "id": rid,
                        "subset": sub,
                        "is_irrelevance": is_irrel,
                        "gold_names": gold_names,
                        "distractor_tool": dist_tool_name,
                        "oracle_tok_span": oracle_span,
                        "arms": arms_out,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if (idx + 1) % 25 == 0:
                        print(f"[BFCL-Transfer:{sub}] Evaluated {idx + 1}/{len(indexed_q_rows)}...", flush=True)
    finally:
        engine.close()


def summarize_bfcl(out_path: Path, v3_dir: Optional[Path]) -> None:
    if v3_dir is not None:
        sys.path.insert(0, str(v3_dir))
    from run_contextpollute_gated_eval import paired_bootstrap_ci

    records = [json.loads(l) for l in out_path.open(encoding="utf-8") if l.strip()]
    if not records:
        print("No records found.")
        return

    subsets = sorted({r["subset"] for r in records})
    arms = list(records[0]["arms"].keys())

    print(f"\n=== BFCL Zero-Shot Cross-Dataset Transfer Summary (N={len(records)}) ===")
    summary_out: Dict[str, Any] = {"n": len(records), "subsets": {}}
    for sub in subsets:
        sub_recs = [r for r in records if r["subset"] == sub]
        g_tot = p_tot = hit_tot = 0
        for r in sub_recs:
            gs = r.get("oracle_tok_span")
            gset = set(range(gs[0], gs[1])) if gs and len(gs) == 2 else set()
            pset = set()
            for sp in r["arms"]["ours_length_diluted_kv"].get("pred_poll_spans", []):
                pset.update(range(sp[0], sp[1]))
            g_tot += len(gset)
            p_tot += len(pset)
            hit_tot += len(gset & pset)
        tok_p = hit_tot / max(p_tot, 1) * 100.0
        tok_r = hit_tot / max(g_tot, 1) * 100.0
        tok_f1 = 2 * tok_p * tok_r / max(tok_p + tok_r, 1e-6)
        gate_open_pct = (
            sum(1 for r in sub_recs if r["arms"]["ours_length_diluted_kv"].get("call_gate_open"))
            / max(len(sub_recs), 1)
            * 100.0
        )

        print(f"\n--- Subset: {sub} (N={len(sub_recs)}) | Zero-Shot GateOpen={gate_open_pct:.1f}% | Span tok_P={tok_p:.1f}% tok_R={tok_r:.1f}% tok_F1={tok_f1:.1f}% ---")
        print(f"{'Arm':32s} | {'Acc':>7s} | {'Hijack':>7s}")
        print("-" * 54)
        sub_arms: Dict[str, Any] = {}
        for arm in arms:
            acc = sum(1 for r in sub_recs if r["arms"][arm]["correct"]) / max(len(sub_recs), 1) * 100.0
            hij = sum(1 for r in sub_recs if r["arms"][arm]["hijacked"]) / max(len(sub_recs), 1) * 100.0
            sub_arms[arm] = dict(acc=round(acc, 2), hijack=round(hij, 2))
            print(f"{arm:32s} | {acc:6.2f}% | {hij:6.2f}%")

        base_vec = np.array([1.0 if r["arms"]["polluted_vanilla"]["correct"] else 0.0 for r in sub_recs])
        sub_boot: Dict[str, Any] = {}
        for arm in ("ours_length_diluted_kv", "ours_length_diluted_kv_uniform"):
            cur_vec = np.array([1.0 if r["arms"][arm]["correct"] else 0.0 for r in sub_recs])
            b = paired_bootstrap_ci(cur_vec, base_vec, n_draws=5000, seed=42)
            sub_boot[arm] = b
            print(
                f"  Bootstrap {arm:30s}: {b['delta_pp']:+6.2f} pp  "
                f"95% CI [{b['ci95_low_pp']:+6.2f}, {b['ci95_high_pp']:+6.2f}]  W/L=+{b['wins']}/-{b['losses']}"
            )
        summary_out["subsets"][sub] = {
            "n": len(sub_recs),
            "gate_open_pct": round(gate_open_pct, 2),
            "span_stats": dict(tok_P=round(tok_p, 2), tok_R=round(tok_r, 2), tok_F1=round(tok_f1, 2)),
            "arms": sub_arms,
            "bootstrap": sub_boot,
        }

    out_json = out_path.with_suffix(".summary.json")
    out_json.write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print(f"Saved summary -> {out_json}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BFCL V4 Zero-Shot Transfer Evaluator")
    p.add_argument("--bfcl-dir", type=Path, default=Path("data/bfcl_v4"))
    p.add_argument("--subsets", type=str, default="multiple,irrelevance")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--bundle", type=Path, default=None)
    p.add_argument("--v3-dir", type=Path, default=None)
    p.add_argument("--call-threshold", type=float, default=0.50)
    p.add_argument("--receipt-threshold", type=float, default=0.55)
    p.add_argument("--margin-over-median", type=float, default=0.08)
    p.add_argument("--max-length", type=int, default=16384)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--max-samples-per-subset", type=int, default=200)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    if a.summarize_only:
        summarize_bfcl(a.out, a.v3_dir)
    else:
        evaluate_bfcl_transfer(a)
        if a.num_shards == 1:
            summarize_bfcl(a.out, a.v3_dir)
