"""Unit & end-to-end mock tests for runtime_steering_stage1."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT))

from runtime_steering.alfworld_collect import detect_step_flags, parse_thought_and_action


class TestStage1Autopsy(unittest.TestCase):
    def test_thought_action_parser_and_loop_detectors(self) -> None:
        t, a = parse_thought_and_action("Thought: I should open the fridge.\nAction: open fridge 1")
        self.assertEqual(t, "I should open the fridge.")
        self.assertEqual(a, "open fridge 1")

        f1 = detect_step_flags("open fridge 1", "Nothing happens.", ["go to fridge 1"])
        self.assertTrue(f1["is_invalid"])
        self.assertFalse(f1["is_pingpong"])

        f2 = detect_step_flags("go to desk 1", "You see a desk.", ["go to desk 1", "go to shelf 2"])
        self.assertTrue(f2["is_pingpong"])

    def test_end_to_end_mock_collection_and_autopsy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "mock_run"
            subprocess.check_call(
                [
                    sys.executable,
                    str(PKG_ROOT / "runtime_steering" / "alfworld_collect.py"),
                    "--mock",
                    "--num_episodes",
                    "24",
                    "--max_steps",
                    "16",
                    "--out",
                    str(out_dir),
                ]
            )
            subprocess.check_call(
                [
                    sys.executable,
                    str(PKG_ROOT / "runtime_steering" / "analyze_painpoints.py"),
                    "--run_dir",
                    str(out_dir),
                ]
            )
            summary = json.loads((out_dir / "autopsy_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["num_episodes"], 24)
            self.assertAlmostEqual(summary["overall_sr"], 0.5, places=2)
            # Layer 16 injected strong orthogonal drift signals -> high AUC & low cos(invalid, loop)
            l16 = summary["layer_whitebox_metrics"]["16"]
            self.assertGreater(l16["auc_drift_t"], 0.90)
            self.assertGreater(l16["auc_lead1_t_minus_1"], 0.85)
            self.assertLess(abs(l16["cos_invalid_vs_loop"]), 0.25)
            self.assertTrue((out_dir / "AUTOPSY_REPORT.md").exists())


if __name__ == "__main__":
    unittest.main()
