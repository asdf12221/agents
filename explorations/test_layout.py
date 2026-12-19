import unittest

import explore
from explorations.design_pairs import family
from explorations.layout import metrics
from explorations.metrics import check, summarize


class Layout(unittest.TestCase):
    def test_repeated_histories_and_distinct_estimands(self):
        self.assertIn("anchor", explore.PARTS)
        for part in ("layout", "anchor"):
            data = []
            positions = {}
            history = {}
            for m, t in family(part, 230511, 0, 6):
                k = (m["o"], m["v"], m["q"], m["d"])
                if part == "anchor":
                    pair = (t["trusted"], t["events"][0])
                    self.assertEqual(positions.setdefault(k, pair), pair)
                h = k + (m["xslot"],)
                self.assertEqual(history.setdefault(h, m["history"]), m["history"])
                strength = (5 if m["slot"] == 1 else 1) if m["d"] == 0 else 0
                margin = strength - 3 * m["q"] * m["o"]
                data.append(dict(m, margin=margin, choice="correct" if margin > 0 else "foil"))
            check(data, part, 0)
            with self.assertRaises(ValueError):
                check(data[:-1], part, 0)
            stats = summarize(data, part, metrics)
            self.assertEqual(stats["depth_by_slot/B"], 4)
            self.assertEqual(stats["depth_by_slot/R"], 0)
            self.assertEqual(stats["d0/s1_minus_s2/both"], 1)
            self.assertEqual(stats["d3/mean/fixed_late"], 1)
            if part == "layout":
                self.assertEqual(stats["d0/fixed_history_xslot2/s1_minus_s2/B"], 4)
