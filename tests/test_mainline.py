"""Offline checks for the working tree. Python 3.11+ standard library only."""

import ast
import csv
import io
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "experiments" / "histoflow_h123"


def python(*args):
    # Ignore optional packages when exercising the user-facing offline commands.
    return subprocess.check_output([sys.executable, "-S", *args], cwd=ROOT, encoding="utf-8")


class Mainline(unittest.TestCase):
    def test_local_document_links(self):
        docs = [
            *ROOT.glob("*.md"),
            *LAB.glob("*.md"),
            *(ROOT / "results").glob("*.md"),
            *(ROOT / "explorations").rglob("*.md"),
        ]
        for page in docs:
            for ref in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf8")):
                link = urlsplit(ref)
                if link.scheme or not link.path:
                    continue
                dest = (page.parent / unquote(link.path)).resolve()
                with self.subTest(page=page.name, ref=ref):
                    self.assertTrue(dest.is_relative_to(ROOT) and dest.exists())

    def test_study_entry_points(self):
        help_text = python("run.py", "--help")
        self.assertEqual(
            help_text.split("--model", 1)[1].split(),
            python(LAB / "pollution_suite.py", "--help").split("--model", 1)[1].split(),
        )
        for name in ("s1", "s2", "s3", "s4", "external"):
            self.assertIn(name, help_text)
        for part in ("run", "probe", "transfer", "external", "report"):
            self.assertTrue((LAB / f"pollution_{part}.py").is_file())

    def test_experiment_imports(self):
        # Inspect nested imports too, without installing torch or loading weights.
        local = {p.stem for p in LAB.glob("*.py")}
        allowed = sys.stdlib_module_names | local | {"numpy", "torch", "transformers"}
        for src in LAB.glob("*.py"):
            tree = ast.parse(src.read_text(encoding="utf8"), filename=str(src))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                elif isinstance(node, ast.Import):
                    names = [item.name for item in node.names]
                else:
                    continue
                for name in names:
                    self.assertIn(name.split(".")[0], allowed, f"{src.name}:{node.lineno}")

    def test_historical_pairs(self):
        text = python(LAB / "pollution_history.py")
        table = list(csv.DictReader(io.StringIO(text)))
        data = {(row["model"], int(row["depth"])): row for row in table}
        self.assertEqual(len(table), 12)
        self.assertEqual(len(data), 12)
        self.assertTrue(all(int(row["families"]) == 96 for row in table))
        # These are regression fixtures for a fixed, historical dataset.
        # Do not apply the expected values to fresh model runs.
        cols = ("fixed_late", "moving_in_fixed", "strict_moving")
        self.assertEqual([int(data["qwen4b", 0][k]) for k in cols], [92, 91, 86])
        self.assertEqual(int(data["qwen8b", 0]["both"]), 23)
        self.assertEqual(int(data["qwen8b", 3]["d0_both_to_d_late"]), 16)
        for name in ("qwen1_7b", "qwen4b", "qwen8b"):
            self.assertGreater(
                float(data[name, 0]["factor_binding"]), float(data[name, 3]["factor_binding"])
            )

    def test_evidence_pairs(self):
        base = ROOT / "results/discovery"
        effects = {p.parent for p in base.rglob("effects.json")}
        self.assertTrue(effects)
        self.assertEqual(effects, {p.parent for p in base.rglob("manifest.json")})
        for path in base.rglob("*.json"):
            self.assertTrue(json.loads(path.read_text(encoding="utf8")), path)


if __name__ == "__main__":
    unittest.main()
