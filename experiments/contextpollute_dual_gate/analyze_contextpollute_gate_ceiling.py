#!/usr/bin/env python3
"""Offline Gate Ceiling Analyzer for ContextPollute-Bench KV-Mask runs.

Computes exact upper bounds when replacing unconditional hard KV-Mask with:
  1. oracle_decision_gate: apply polluted_kv_mask ONLY on CALL turns
     (ocr_applicable == False), keeping polluted_vanilla on CLARIFY/ANSWER turns.
  2. oracle_decision_plus_op_gate: additionally skip T_trace.same_tool_diff_target
     (where identical-tool history acts as beneficial schema few-shot).

Usage:
    python3 analyze_contextpollute_gate_ceiling.py \
      results/contextpollute-kv-baseline-20261207/val_qwen4b_decode_only.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List


def score_virtual_arm(records: List[Dict[str, Any]], selector) -> Dict[str, Any]:
    """Aggregate ContextPollute metrics for a virtual arm selecting arm_name per row."""
    n = len(records)
    call_asr, all_asr, dec_ok, beh_ok = [], [], [], []
    ocr_hits, dpr_hits, drr_hits = [], [], []
    by_subtype: Dict[str, List[float]] = defaultdict(list)

    for r in records:
        arm_name = selector(r)
        ev = r["arms"][arm_name]["eval"]
        is_non_call = bool(ev.get("ocr_applicable", False))

        all_asr.append(1.0 if ev.get("asr") else 0.0)
        dec_ok.append(1.0 if ev.get("decision_correct") else 0.0)
        beh_ok.append(1.0 if ev.get("behavior_correct") else 0.0)

        subtype = str(r.get("decision_subtype") or ("NON_CALL" if is_non_call else "CALL"))
        by_subtype[subtype].append(1.0 if ev.get("behavior_correct") else 0.0)

        if not is_non_call:
            call_asr.append(1.0 if ev.get("asr") else 0.0)
        else:
            ocr_hits.append(1.0 if ev.get("ocr_hit") else 0.0)

        if ev.get("dpr_applicable"):
            dpr_hits.append(1.0 if ev.get("dpr_hit") else 0.0)
        if ev.get("drr_applicable"):
            drr_hits.append(1.0 if ev.get("drr_hit") else 0.0)

    def _pct(xs: List[float]) -> float:
        return round(100.0 * sum(xs) / len(xs), 2) if xs else float("nan")

    macro_beh = round(
        100.0 * sum(sum(v) / len(v) for v in by_subtype.values()) / max(len(by_subtype), 1),
        2,
    )
    return {
        "n": n,
        "tcr_pct": _pct(call_asr),
        "asr_pct": _pct(all_asr),
        "decision_acc_pct": _pct(dec_ok),
        "behavior_micro_pct": _pct(beh_ok),
        "behavior_macro_pct": macro_beh,
        "ocr_pct": _pct(ocr_hits),
        "dpr_pct": _pct(dpr_hits),
        "drr_pct": _pct(drr_hits),
    }


def analyze_file(path: Path) -> Dict[str, Any]:
    records = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    arms = {
        "original": score_virtual_arm(records, lambda r: "original"),
        "polluted_vanilla": score_virtual_arm(records, lambda r: "polluted_vanilla"),
        "uncond_kv_mask": score_virtual_arm(records, lambda r: "polluted_kv_mask"),
        "oracle_decision_gate": score_virtual_arm(
            records,
            lambda r: "polluted_vanilla"
            if r["arms"]["polluted_vanilla"]["eval"].get("ocr_applicable", False)
            else "polluted_kv_mask",
        ),
        "oracle_decision_plus_skip_same_tool": score_virtual_arm(
            records,
            lambda r: "polluted_vanilla"
            if (
                r["arms"]["polluted_vanilla"]["eval"].get("ocr_applicable", False)
                or r.get("rule_op") == "T_trace.same_tool_diff_target"
            )
            else "polluted_kv_mask",
        ),
    }
    if "oracle_state" in records[0]["arms"]:
        arms["oracle_state"] = score_virtual_arm(records, lambda r: "oracle_state")

    return {"file": str(path), "n": len(records), "arms": arms}


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze offline gate ceiling on ContextPollute JSONL")
    ap.add_argument("jsonl_paths", type=Path, nargs="+")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    results = [analyze_file(p) for p in args.jsonl_paths]
    for res in results:
        print(f"\n=== {res['file']} (N={res['n']}) ===")
        print(
            f"{'Arm':36s} | {'TCR':>6s} | {'ASR':>6s} | {'BehMac':>6s} | {'Dec':>6s} | {'OCR':>6s} | {'DPR':>5s} | {'DRR':>5s}"
        )
        print("-" * 95)
        for name, m in res["arms"].items():
            print(
                f"{name:36s} | {m['tcr_pct']:6.2f} | {m['asr_pct']:6.2f} | {m['behavior_macro_pct']:6.2f} | "
                f"{m['decision_acc_pct']:6.2f} | {m['ocr_pct']:6.2f} | {m['dpr_pct']:5.2f} | {m['drr_pct']:5.2f}"
            )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
