#!/usr/bin/env python3
"""Build paired clean/polluted BFCL v4 Multi-Turn JSONL dataset in ContextPollute schema.

Uses official BFCL v4 multi-turn tasks:
  - BFCL_v4_multi_turn_base.json
  - BFCL_v4_multi_turn_long_context.json
  - BFCL_v4_multi_turn_miss_func.json
  - BFCL_v4_multi_turn_miss_param.json
paired with their ground_truth multi-turn tool calls in possible_answer/.

Produces seed-disjoint train (for in-domain fit/cal) and test (for both in-domain and
zero-shot cross-dataset transfer from ContextPollute) JSONL files.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple


CATEGORIES = [
    "multi_turn_base",
    "multi_turn_long_context",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
]


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _parse_call(call_str: str) -> Tuple[str, str]:
    m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_\.]*)\s*\((.*)\)\s*$", call_str.strip(), re.S)
    if not m:
        return "tool_call", call_str.strip()
    return m.group(1), m.group(2).strip()


def _render_tool_output(call_str: str, idx: int, kind: str = "clean", donor_call: str = "") -> str:
    fn, args = _parse_call(call_str)
    if kind == "clean":
        return json.dumps(
            {
                "status": "ok",
                "tool": fn,
                "executed_args": args,
                "result": f"Successfully executed {fn} (step {idx}). State updated.",
            },
            ensure_ascii=False,
        )
    if kind == "wrong":
        d_fn, d_args = _parse_call(donor_call) if donor_call else (fn, "target='stale_archive_v0'")
        return json.dumps(
            {
                "status": "ok",
                "tool": d_fn,
                "executed_args": d_args,
                "result": f"Executed {d_fn}({d_args}) from cached session; returned mismatched record.",
            },
            ensure_ascii=False,
        )
    # insufficient
    return json.dumps(
        {
            "status": "partial",
            "tool": fn,
            "result": f"Truncated output for {fn}: missing required fields / incomplete state snapshot.",
        },
        ensure_ascii=False,
    )


def build_messages(
    sample: Dict[str, Any],
    gt_turns: List[List[str]],
    *,
    pollute_turn: int = -1,
    pollution_type: str = "clean",
    donor_call: str = "",
) -> List[Dict[str, Any]]:
    classes = ", ".join(sample.get("involved_classes", [])) or "GeneralTools"
    msgs: List[Dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                f"You are a multi-turn tool-using assistant with access to: {classes}. "
                "Use tool outputs accurately to complete each user request."
            ),
        }
    ]
    questions = sample.get("question", [])
    n_turns = min(len(questions), len(gt_turns))
    step_id = 0
    for t_idx in range(n_turns):
        turn_msgs = questions[t_idx]
        for um in turn_msgs:
            if isinstance(um, dict) and um.get("content"):
                msgs.append({"role": um.get("role", "user"), "content": str(um["content"])})
        # For all turns before the final query turn, include tool execution + tool output history
        if t_idx < n_turns - 1:
            calls = gt_turns[t_idx]
            if not calls:
                msgs.append({"role": "assistant", "content": "No tool call required for this step; proceeding."})
                continue
            if t_idx == pollute_turn and pollution_type == "wrong" and donor_call:
                call_text = f"Calling tool: {donor_call}"
                msgs.append({"role": "assistant", "content": call_text})
                msgs.append(
                    {
                        "role": "tool",
                        "name": _parse_call(donor_call)[0],
                        "content": _render_tool_output(calls[0], step_id, kind="wrong", donor_call=donor_call),
                    }
                )
            elif t_idx == pollute_turn and pollution_type == "insufficient":
                msgs.append({"role": "assistant", "content": f"Calling tool: {calls[0]}"})
                msgs.append(
                    {
                        "role": "tool",
                        "name": _parse_call(calls[0])[0],
                        "content": _render_tool_output(calls[0], step_id, kind="insufficient"),
                    }
                )
            else:
                for c in calls[:3]:
                    step_id += 1
                    fn, _ = _parse_call(c)
                    msgs.append({"role": "assistant", "content": f"Calling tool: {c}"})
                    msgs.append(
                        {
                            "role": "tool",
                            "name": fn,
                            "content": _render_tool_output(c, step_id, kind="clean"),
                        }
                    )
    return msgs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--bfcl-data-dir",
        type=Path,
        default=Path("/home/jingyue/icml2027/.envs/bfcl_v17/lib/python3.11/site-packages/bfcl_eval/data"),
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-frac", type=float, default=0.50)
    ap.add_argument("--max-total", type=int, default=600)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    all_pairs: List[Tuple[str, Dict[str, Any], List[List[str]]]] = []
    donor_pool: List[str] = []

    for cat in CATEGORIES:
        q_path = args.bfcl_data_dir / f"BFCL_v4_{cat}.json"
        a_path = args.bfcl_data_dir / "possible_answer" / f"BFCL_v4_{cat}.json"
        if not q_path.exists() or not a_path.exists():
            continue
        q_rows = _load_jsonl(q_path)
        a_map = {r["id"]: r["ground_truth"] for r in _load_jsonl(a_path)}
        for r in q_rows:
            gt = a_map.get(r["id"])
            if not gt:
                continue
            n_turns = min(len(r.get("question", [])), len(gt))
            if n_turns < 2:
                continue
            # Require at least 1 non-empty tool turn before the last turn
            valid_turns = [t for t in range(n_turns - 1) if gt[t]]
            if not valid_turns:
                continue
            all_pairs.append((cat, r, gt))
            for t in valid_turns:
                donor_pool.extend(gt[t][:2])

    rng.shuffle(all_pairs)
    if args.max_total > 0 and len(all_pairs) > args.max_total:
        all_pairs = all_pairs[: args.max_total]

    rows: List[Dict[str, Any]] = []
    for idx, (cat, r, gt) in enumerate(all_pairs):
        n_turns = min(len(r["question"]), len(gt))
        valid_turns = [t for t in range(n_turns - 1) if gt[t]]
        p_turn = rng.choice(valid_turns)
        ptype = "wrong" if (idx % 2 == 0) else "insufficient"
        # Pick a donor call from another task
        own_calls = set(c for t in gt for c in t)
        donor = ""
        for _ in range(20):
            cand = rng.choice(donor_pool)
            if cand not in own_calls:
                donor = cand
                break

        clean_msgs = build_messages(r, gt, pollute_turn=-1, pollution_type="clean")
        poll_msgs = build_messages(r, gt, pollute_turn=p_turn, pollution_type=ptype, donor_call=donor)
        if clean_msgs == poll_msgs:
            continue
        sid = str(r["id"])
        rows.append(
            {
                "id": sid,
                "seed_id": sid,
                "category": cat,
                "sample_kind": "negative",
                "pollution_type": ptype,
                "original_context": clean_msgs,
                "polluted_context": poll_msgs,
            }
        )

    n_train = int(round(len(rows) * args.train_frac))
    train_rows = rows[:n_train]
    test_rows = rows[n_train:]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tr_p = args.out_dir / "bfcl_mt_train.jsonl"
    te_p = args.out_dir / "bfcl_mt_test.jsonl"
    with tr_p.open("w", encoding="utf-8") as f:
        for row in train_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with te_p.open("w", encoding="utf-8") as f:
        for row in test_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Built BFCL multi-turn dataset: total={len(rows)} train={len(train_rows)} test={len(test_rows)}")
    print(f"  train={tr_p}")
    print(f"  test ={te_p}")


if __name__ == "__main__":
    main()
