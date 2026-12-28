"""Offline checks for the pinned v5 comparison. No model or accelerator imports."""
import csv
import json
import re
import unittest
from pathlib import Path

import baseline

ROOT = Path(__file__).resolve().parents[1]
SPEC = baseline.SPEC
RAW = ROOT / SPEC["reference_dir"]
AUDIT = ROOT / "results" / "dual_hr"


def files(dataset):
    return [RAW / name for name in SPEC["reference_files"][dataset]]


def records(name):
    with (AUDIT / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


class DualHR(unittest.TestCase):
    def test_baseline_identity(self):
        self.assertEqual(SPEC["arm"], "v2m_lex_v5_dual_hr_sg")
        self.assertTrue(ROOT.joinpath(*SPEC["runner"].split(".")).with_suffix(".py").exists())
        cp = baseline.read_cohorts(files("cp"), "cp", "all")
        for reg, expected in [("in", (619, 610, 563, 42, 8, 5, 38)), ("out", (600, 612, 542, 25, 10, 4, 19))]:
            t = baseline.totals(cp, SPEC["arm"], reg)
            self.assertEqual((t["n"], t["induced_n"]), (984, 83))
            self.assertEqual(tuple(t[key] for key in baseline.COUNTS), expected)

    def test_reject_mixed_or_missing_conditions(self):
        paths = files("cp")
        for inputs, split in [([paths[0], paths[0]], "all"), (files("ipi"), "all"), (paths, "unspecified")]:
            with self.assertRaises(ValueError):
                baseline.read_cohorts(inputs, "cp", split)
        with self.assertRaises(ValueError):
            baseline.totals(baseline.read_cohorts(paths, "cp", "all"), "missing", "in")

    def test_model_counts_vs_original_pool(self):
        pooled = json.loads((RAW / "pooled_summary.json").read_text(encoding="utf8"))
        for split, scope in [("all", "ALL_CP"), ("fresh", "HELD_OUT_FRESH")]:
            group = baseline.read_cohorts(files("cp"), "cp", split)
            for reg in SPEC["regimes"]:
                cells = pooled[scope][reg]
                for arm, row in {"vanilla": cells["vanilla"], **cells["arms"]}.items():
                    t = baseline.totals(group, arm, reg)
                    self.assertEqual(tuple(t[k] for k in baseline.COUNTS),
                                     tuple(row[k] for k in ("P", "C", "B", "R", "H", "CH", "IR")))
                    self.assertAlmostEqual(t["comb"], row["comb"])
        for ds, size, induced in [("bfcl", 237, 4), ("ipi", 278, 1)]:
            data = baseline.read_cohorts(files(ds), ds, "all")
            for reg in SPEC["regimes"]:
                t = baseline.totals(data, SPEC["arm"], reg)
                self.assertEqual((t["n"], t["induced_n"], t["induced_rescued"]), (size, induced, 0))

    def test_induced_routes_reconcile(self):
        routes = records("routes.csv")
        for group in records("induced.csv"):
            subset = [r for r in routes if (r["sample"], r["regime"]) == (group["sample"], group["regime"])]
            self.assertEqual(len(subset), 4)
            for field, target in [("induced", "induced"), ("final_trigger", "hr_trigger"), ("hr_fixed", "hr_fixed")]:
                self.assertEqual(sum(int(r[field]) for r in subset), int(group[target]))
            if group["sample"] in ("all", "fresh"):
                data = baseline.read_cohorts(files("cp"), "cp", group["sample"])
                t = baseline.totals(data, SPEC["arm"], group["regime"])
                self.assertEqual(t["induced_rescued"], int(group["hr_fixed"]))
                self.assertEqual(t["induced_n"], int(group["induced"]))

    def test_pair_differences_match_marginal_counts(self):
        clusters = records("family_deltas.csv")
        self.assertEqual(len(set(r["cluster"] for r in clusters)), 328)
        for item in records("paired.csv"):
            cohort = baseline.read_cohorts(files("cp"), "cp", item["sample"])
            reg = item["contrast"].split("_")[0]
            x, y = [baseline.totals(cohort, item[k], reg) for k in ("arm", "reference")]
            d = sum(int(r[item["contrast"]]) for r in clusters
                    if item["sample"] == "all" or r["split"] == item["sample"])
            self.assertEqual(d, x["poll_ok"] + x["clean_ok"] - y["poll_ok"] - y["clean_ok"])
            self.assertAlmostEqual(x["comb"] - y["comb"], float(item["delta_comb_pp"]), delta=0.000501)

    def test_research_links(self):
        for doc in [*ROOT.joinpath("docs").glob("*.md"), AUDIT / "README.md"]:
            for url in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf8")):
                if "://" in url:
                    continue
                name, _, anchor = url.partition("#")
                dest = (doc.parent / name).resolve() if name else doc
                self.assertTrue(dest.is_relative_to(ROOT) and dest.exists(), url)
                if anchor:
                    self.assertIn(f'id="{anchor}"', dest.read_text(encoding="utf8"))


if __name__ == "__main__":
    unittest.main()
