#!/usr/bin/env python3
"""Aggregate v9_d3_rope summaries and compare side-by-side against ContextPollute-Bench paper (arXiv:2608.06057).

Reads:
  results/contextpollute_v9_d3_rope_<tag>/{ood600,val1121,test_indist}_v9.summary.json

Outputs:
  Clean Markdown table + LaTeX rows comparing Polluted Vanilla, Original Paper (Gold-SFT / Oracle-OPD),
  and our inference-time zero-recompute methods (D3+D5, D3+D2, D3+D5+D2).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# Reference numbers reported in ContextPollute-Bench paper (arXiv:2608.06057v1, Tables 2 & 7)
PAPER_REF_OOD600: List[Tuple[str, str, float, float]] = [
    # (model_label, method_label, base_polluted_pct, post_pct)
    ("Qwen3-1.7B", "Paper: Gold-SFT (8xH20, 3ep)", 62.33, 24.67),
    ("Qwen3-1.7B", "Paper: Oracle-OPD (1.7B T, 8xH20)", 62.33, 74.33),
    ("Qwen3-1.7B", "Paper: Oracle-OPD (8B T, 8xH20)", 62.33, 75.00),
    ("Qwen3-8B", "Paper: Gold-SFT (8xH20, 3ep)", 81.67, 79.67),
    ("Qwen3-8B", "Paper: Oracle-OPD (8B base T, 8xH20)", 81.67, 82.00),
    ("Qwen3-8B", "Paper: Oracle-OPD (O-SFT T, 8xH20)", 81.67, 82.17),
]

PAPER_REF_INDIST: List[Tuple[str, str, float, float]] = [
    ("Qwen3-1.7B", "Paper: Gold-SFT (8xH20, 3ep)", 47.20, 66.28),
    ("Qwen3-1.7B", "Paper: Oracle-OPD (1.7B T, 8xH20)", 47.20, 87.03),
    ("Qwen3-1.7B", "Paper: Oracle-OPD (8B T, 8xH20)", 47.20, 91.93),
    ("Qwen3-8B", "Paper: Gold-SFT (8xH20, 3ep)", 68.88, 92.21),
    ("Qwen3-8B", "Paper: Oracle-OPD (8B base T, 8xH20)", 68.88, 90.77),
    ("Qwen3-8B", "Paper: Oracle-OPD (O-SFT T, 8xH20)", 68.88, 93.01),
]

MODEL_TAGS: List[Tuple[str, str]] = [
    ("qwen1.7b", "Qwen3-1.7B"),
    ("qwen4b", "Qwen3-4B"),
    ("qwen8b", "Qwen3-8B"),
    ("hermes3_8b", "Hermes-3-8B"),
    ("llama31_8b", "Llama-3.1-8B"),
]

CORE_ARMS: List[Tuple[str, str]] = [
    ("d3_d5_rope4096", "Ours: D3+D5 (RoPE -4096)"),
    ("d3_d2_log_prior", "Ours: D3+D2 (Log-Prior)"),
    ("d3_d5_plus_d2", "Ours: D3+D5+D2"),
]


def load_summary(results_dir: Path, tag: str, split: str) -> Optional[Dict[str, Any]]:
    path = results_dir / f"contextpollute_v9_d3_rope_{tag}" / f"{split}_v9.summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_delta(val: float, base: float) -> str:
    d = val - base
    return f"{d:+.2f} pp"


def build_split_markdown(results_dir: Path, split: str, title: str, paper_refs: List[Tuple[str, str, float, float]]) -> str:
    lines: List[str] = [f"## {title}", ""]
    lines.append("| Model | Method | Base (Polluted) | Score (BehMac/TCR) | Gain vs Base | 95% CI / W-L | DRR |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")

    # Paper reference rows first
    for m_label, method, base, score in paper_refs:
        lines.append(f"| {m_label} | {method} | {base:.2f}% | {score:.2f}% | **{fmt_delta(score, base)}** | Paper Ref | — |")

    # Our empirical rows
    found_any = False
    for tag, m_label in MODEL_TAGS:
        data = load_summary(results_dir, tag, split)
        if not data:
            continue
        arms = data.get("arms", {})
        if "polluted_vanilla" not in arms:
            continue
        found_any = True
        base = float(arms["polluted_vanilla"]["beh_mac"])
        boots = data.get("bootstrap_vs_vanilla", {})
        for arm_key, arm_label in CORE_ARMS:
            if arm_key not in arms:
                continue
            a = arms[arm_key]
            score = float(a["beh_mac"])
            drr = float(a.get("drr", 0.0))
            b = boots.get(arm_key)
            if b:
                ci_str = f"[{b['ci95_low_pp']:+.2f}, {b['ci95_high_pp']:+.2f}] (+{b['wins']}/-{b['losses']})"
            else:
                ci_str = "—"
            lines.append(
                f"| {m_label} | **{arm_label}** | {base:.2f}% | **{score:.2f}%** | **{fmt_delta(score, base)}** | {ci_str} | {drr:.2f}% |"
            )

    if not found_any:
        lines.append("| — | *(No local v9 summaries found for this split yet)* | — | — | — | — | — |")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize v9 results vs ContextPollute-Bench paper (arXiv:2608.06057).")
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--out-md", type=Path, default=Path("results/paper_compare_table.md"))
    args = ap.parse_args()

    sections = [
        "# ContextPollute v9 vs. Original Paper (arXiv:2608.06057)",
        "",
        build_split_markdown(args.results_dir, "ood600", "1. OOD-600 (Unseen Tools, TCR = BehMac)", PAPER_REF_OOD600),
        build_split_markdown(args.results_dir, "val1121", "2. val1121 (5-Fold OOF, BTA = BehMac)", []),
        build_split_markdown(args.results_dir, "test_indist", "3. Test-Indist (In-Distribution, BTA = BehMac)", PAPER_REF_INDIST),
    ]
    report = "\n".join(sections)
    print(report)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(report, encoding="utf-8")
    print(f"\nSaved Markdown comparison table -> {args.out_md}")


if __name__ == "__main__":
    main()
