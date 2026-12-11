#!/usr/bin/env python3
"""Unit tests for contextpollute_v9_paper_compare_kit."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
LAUNCHER = KIT_DIR / "launch_v9_paper_compare_4gpu.sh"
SUMMARIZER = KIT_DIR / "summarize_paper_compare.py"


def test_bash_syntax() -> None:
    res = subprocess.run(["bash", "-n", str(LAUNCHER)], capture_output=True, text=True)
    assert res.returncode == 0, f"Bash syntax error: {res.stderr}"
    print("[PASS] test_bash_syntax")


def test_default_arms_valid() -> None:
    valid_v9_arms = {
        "polluted_vanilla", "v4_d5_rope4096", "d3_v5_kv", "d3_d2_log_prior",
        "d3_d5_rope4096", "d3_d5_rope16384", "d3_d5_plus_d2",
        "d3_d5_plus_e1", "d3_d5_d2_e1", "d3_d5_e1_e2_guard",
    }
    txt = LAUNCHER.read_text(encoding="utf-8")
    for line in txt.splitlines():
        if line.startswith("ARMS="):
            default_arms = line.split(":-", 1)[1].rstrip('}"')
            for a in default_arms.split(","):
                assert a in valid_v9_arms, f"Invalid arm in launcher: {a}"
    print("[PASS] test_default_arms_valid")


def test_summarizer_runs_cleanly() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        res_dir = Path(tmp) / "results"
        q_dir = res_dir / "contextpollute_v9_d3_rope_qwen1.7b"
        q_dir.mkdir(parents=True)
        fake_summary = {
            "n": 600,
            "arms": {
                "polluted_vanilla": {"beh_mac": 62.33, "drr": 1.2},
                "d3_d5_rope4096": {"beh_mac": 70.50, "drr": 0.0},
                "d3_d2_log_prior": {"beh_mac": 69.83, "drr": 0.0},
            },
            "bootstrap_vs_vanilla": {
                "d3_d5_rope4096": {"delta_pp": 8.17, "ci95_low_pp": 5.5, "ci95_high_pp": 10.8, "wins": 55, "losses": 6},
                "d3_d2_log_prior": {"delta_pp": 7.50, "ci95_low_pp": 4.8, "ci95_high_pp": 10.1, "wins": 52, "losses": 7},
            },
        }
        (q_dir / "ood600_v9.summary.json").write_text(json.dumps(fake_summary), encoding="utf-8")
        out_md = Path(tmp) / "compare.md"
        res = subprocess.run(
            [sys.executable, str(SUMMARIZER), "--results-dir", str(res_dir), "--out-md", str(out_md)],
            capture_output=True, text=True,
        )
        assert res.returncode == 0, f"Summarizer failed: {res.stderr}"
        md = out_md.read_text(encoding="utf-8")
        assert "Qwen3-1.7B" in md and "+8.17 pp" in md and "Oracle-OPD" in md
    print("[PASS] test_summarizer_runs_cleanly")


if __name__ == "__main__":
    test_bash_syntax()
    test_default_arms_valid()
    test_summarizer_runs_cleanly()
    print("ALL 3 TESTS PASSED.")
