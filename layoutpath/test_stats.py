"""Regression tests for directional contrasts, assignment and the predeclared screens."""

import unittest
import numpy as np
import run_control  # noqa: F401
from retention.report import Estimates
from .contrasts import factorial, directions, split
from .metrics import onset, responses
from .report import PRIMARY, screens
from .window import BRIDGE, NAMES, LINK, depths


def ends(ok):
    return [
        {"choice": x, "margin": 1 if x == "correct" else -1, "mass": 1.0}
        for x in (("correct", "correct") if ok else ("foil", "correct"))
    ]


class Tests(unittest.TestCase):
    def test_factorial(self):
        f = factorial(3, 5, 9, 20)
        self.assertEqual(f["interaction"], 9)
        self.assertEqual(f["interaction"], f["history_at_B"] - f["history_at_W"])
        self.assertEqual(
            directions(4, 4), dict(into_W=4, into_B=4, transfer=0, common=4)
        )
        self.assertEqual(split(10, 3, 5, 1), 3)

    def test_sustained(self):
        self.assertEqual(onset([True, False, True, True, True]), 2)
        self.assertIsNone(onset([False, True, True]))
        self.assertEqual(list(depths(36).values()), [18, 24, 30, 35])
        self.assertEqual(len(set(NAMES + LINK + BRIDGE)), 70)

    def test_paired_endpoint(self):
        # A marginal gain on W cannot masquerade as transfer closure.
        from competition.metrics import signed

        def make(ok):
            return dict(
                matched=True,
                base=ends(ok),
                arms={k: ends(ok) for k in NAMES + BRIDGE + LINK},
            )

        w, b = make(True), make(False)
        z = {"W_actual": 1, "B_actual": 0}
        for lab, r in (("W", w), ("B", b)):
            z.update({lab + "_" + k: v for k, v in signed(r["base"]).items()})
        for k in ("two_pulse_w", "early", "send", "cutNoise"):
            b["arms"][k] = ends(True)
        for k in ("two_pulse_b", "early", "send", "cutNoise"):
            w["arms"][k] = ends(False)
        responses(z, w, b)
        for f in (
            "early_reciprocal",
            "two_reciprocal",
            "before_last",
            "two_only",
            "chain_excess",
            "safe_closure",
            "remove_reciprocal",
            "replay_reciprocal",
        ):
            self.assertEqual(z[f], 1, f)
        b["arms"]["two_pulse_w"] = ends(False)
        w["arms"]["two_pulse_w"] = ends(False)
        responses(z, w, b)
        self.assertEqual(z["two_raw_closure"], 1)
        self.assertEqual(z["safe_closure"], 0)
        self.assertEqual(z["two_reciprocal"], 0)
        for r in (w, b):
            r.update(matched=False, arms={})
        responses(z, w, b)
        self.assertEqual(z["two_repair"], 0)
        self.assertEqual(z["early_induce"], 0)

    def test_preregistered(self):
        self.assertEqual(len(set(PRIMARY)), 36)
        est = Estimates(32)
        q = {
            s + g + label: 1
            for s in ("code", "flag")
            for g in ("/", "/target/")
            for label in (
                "matched",
                "supported",
                "link_ok",
                "delivery_ok",
                "fixed_W_candidate",
                "fixed_B_candidate",
            )
        }
        for i in range(32):
            for k in PRIMARY:
                y = 0 if "upto1" in k or "upto3" in k else 1
                est.add(i, k, y)
        m = dict(primary_model=True, settings=dict(stage="validate", n=32))
        stats = est.finish()
        result = screens(est, stats, m, q)
        self.assertEqual(result["first_supported_prefix"], 4)
        self.assertEqual(stats["all/loss"]["families"], 32)
        np.testing.assert_allclose(result["tests"]["all/loss"]["ci_familywise"], [1, 1])
        q["flag/target/delivery_ok"] = 0.90
        result = screens(est, stats, m, q)
        self.assertEqual(
            result["tests"]["target/before_last"]["screen"], "not_evaluable"
        )
        m["settings"]["stage"] = "pilot"
        self.assertIsNone(screens(est, stats, m, q)["first_supported_prefix"])


if __name__ == "__main__":
    unittest.main()
