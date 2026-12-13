"""CPU-only regression tests. No official results or model required."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mt_protocol import CATS
from mt_recovery import align, reconcile


class TestRecovery(unittest.TestCase):
    def test_partial_dialog_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mode = "wed_gate_soft_v"
            cat = CATS[0]
            (root/"result").mkdir()
            result = root/"result"/("BFCL_v4_"+cat+"_result.json")
            data = [{"id": cat+"_"+str(i), "result": [[]], "input_token_count": [counts]}
                    for i, counts in enumerate(([12, 13], [18, 19]))]
            result.write_text("".join(json.dumps(r)+"\n" for r in data))
            before = result.read_bytes()
            trace = root/"trace.jsonl"
            raw = "".join(json.dumps(dict(mode=mode, prompt_tokens=p, triggered=0))+"\n"
                          for p in (12, 13, 18, 19, 38)).encode()
            trace.write_bytes(raw)
            audit = reconcile(root, mode)
            self.assertEqual(audit, dict(dialogs=2, requests=4, excluded=1))
            self.assertEqual(trace.read_bytes(), raw)
            with patch("mt_recovery.check_idle", side_effect=RuntimeError("busy")):
                with self.assertRaises(RuntimeError):
                    reconcile(root, mode, apply=True)
            self.assertEqual(trace.read_bytes(), raw)
            with patch("mt_recovery.check_idle"):
                self.assertEqual(reconcile(root, mode, apply=True), audit)
                self.assertEqual(reconcile(root, mode, apply=True)["excluded"], 0)
            self.assertEqual(result.read_bytes(), before)
            backups = list(root.glob("logs/recovery/*/trace.before.jsonl"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_bytes(), raw)
            self.assertEqual(trace.read_bytes(), b"".join(raw.splitlines(keepends=True)[:4]))

    def test_category_resume_trace(self):
        from mt_recovery import plan_categories
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"result").mkdir()
            mode = "vanilla"
            def append(i, j, value):
                cat = CATS[i]
                row = dict(id=cat+"_"+str(j), result=[[]], input_token_count=[[value]])
                with (root/"result"/("BFCL_v4_"+cat+"_result.json")).open("a") as f:
                    f.write(json.dumps(row)+"\n")
                with (root/"trace.jsonl").open("a") as f:
                    f.write(json.dumps(dict(mode=mode, triggered=0, prompt_tokens=value))+"\n")
            for i in range(4):
                append(i, 0, 100+i)
            append(0, 1, 12)
            append(1, 1, 13)
            self.assertEqual(plan_categories(root), [CATS[i] for i in [0, 2, 3, 1]])
            marker = root/"generation_order.json"
            before = marker.read_bytes()
            for i, j, value in [(0, 2, 14), (2, 1, 15), (3, 1, 16), (1, 2, 17)]:
                append(i, j, value)
                self.assertEqual(reconcile(root, mode)["excluded"], 0)
            self.assertEqual(reconcile(root, mode)["requests"], 10)
            plan_categories(root)
            self.assertEqual(marker.read_bytes(), before)
            data = json.loads(before)
            data["order"].pop()
            marker.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                reconcile(root, mode)

    def test_known_restart_only(self):
        first = list(range(661))
        counts = [5104, 5200, 5339, 5389]
        rows = [{"id": "multi_turn_base_0", "input_token_count": [first]},
                {"id": "multi_turn_base_82", "input_token_count": [counts]}]
        t = first + counts[:2] + counts
        kept = align("vanilla", [rows], t)
        self.assertEqual(kept, first + list(range(663, 667)))
        with self.assertRaises(ValueError):
            align("wed_gate_soft_v", [rows], t)
        with self.assertRaises(ValueError):
            align("vanilla", [rows], first + [7, 8] + counts)
        self.assertEqual(align("vanilla", [rows], first+counts), list(range(665)))


if __name__ == "__main__":
    unittest.main()
