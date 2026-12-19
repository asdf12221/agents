import unittest
import explore
from explorations.design_pairs import family
from explorations.cue import metrics
from explorations.metrics import summarize


class Cue(unittest.TestCase):
    def test_joint_not_marginal(self):
        self.assertIn("cue", explore.PARTS)
        rows = []
        for m, _ in family("cue", 230511, 1, 6):
            # Both layouts have identical success rates under each cue.
            # Only slot 1 changes choices when the cue changes.
            chosen = m["v"] * (-1 if m["slot"] == 1 and m["cue"] == "wrong" else 1)
            rows.append(dict(m, choice="correct" if chosen > 0 else "foil", margin=chosen))
        s = summarize(rows, "cue", metrics)
        self.assertEqual(s["d3/s1_minus_s2/truth/correct"], 0)
        self.assertEqual(s["d3/s1_minus_s2/wrong/correct"], 0)
        self.assertEqual(s["d3/s1_minus_s2/follows_both"], 0.5)
        self.assertEqual(s["d3/s1/opposite_both"], 0.5)
        self.assertEqual(s["d3/s2/correct_both"], 0.5)
        self.assertEqual(s["d3/s1/wrong/damage"], 0.5)
