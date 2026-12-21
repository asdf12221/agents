"""Fast, offline tests of denominators, support, counterbalancing, and interactions."""

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from .plan import expected, validate, include
from .metrics import decomposition, match, record
from .storage import write_batch, read_batch
from .support import overlap
from .report import quality, accumulate, Estimates


def case(i, schema="code"):
    return dict(
        family=i,
        schema=schema,
        d=0,
        slot=1,
        alt=0,
        q=1,
        o=1,
        v=1,
        cue="none",
        history="h",
        eligible=1,
        side="late",
        end="late",
        actual=0,
        mid=-1,
        C1=-3,
        prior=1,
        ever=1,
    )


class Study(unittest.TestCase):
    def test_symmetric_factorial(self):
        cube = {(a, b, c): 3 * a + b - 2 * c + 6 * a * b for a, b, c in product((0, 1), repeat=3)}
        r = decomposition(cube)
        self.assertAlmostEqual(r["prompt"], -6)
        self.assertAlmostEqual(r["prefix"], -4)
        self.assertAlmostEqual(r["donor"], 2)
        self.assertEqual(r["prompt_at_N"], -3)
        self.assertEqual(r["prompt_at_S"], -9)

    def test_matching(self):
        a = case(0)
        controls = [
            dict(a, prior=0, ever=0, **changes)
            for changes in (
                dict(mid=-0.8, C1=-8),
                dict(side="early", end="early"),
                dict(family=1),
                dict(schema="flag"),
                dict(mid=-2, C1=-3.2),
                dict(d=3),
            )
        ]
        rows = [a, *controls, dict(a, alt=1)]
        natural = list(match(rows))
        rescue = list(match(rows, True))
        self.assertEqual(len(natural), 1)
        self.assertEqual(len(rescue), 1)
        self.assertIs(natural[0][1], controls[0])
        self.assertIs(rescue[0][1], controls[4])
        self.assertFalse(list(match(rows, False, 0.1)))

    def test_missing(self):
        meta = case(0)
        r = dict(ok=False, pre=[], arms={}, choice="invalid")
        flat = record(
            dict(meta=meta, base=[r, r], eligible=False), dict(settings=dict(study="natural"))
        )
        self.assertEqual(flat["center_net"], 0)
        self.assertNotIn("mid", flat)
        est = Estimates(1)
        accumulate(est, flat, "natural")
        self.assertIn("main/center_net", est.d)
        self.assertNotIn("off/far_need_call", est.d)
        self.assertFalse(quality([flat, dict(flat, schema="flag")], "natural")["native_ok"])

    def test_grid(self):
        for i in range(4):
            self.assertEqual(len(expected(i, "bridge")), 8)
            self.assertEqual(len(expected(i, "natural")), 28)
            self.assertTrue(include(case(i), "natural"))
            self.assertEqual(include(case(i), "bridge"), i % 2 == 0)
            with self.assertRaises(ValueError):
                validate([], i, "bridge", True)

    def test_overlap(self):
        rows = [dict(case(i), actual=i % 2, prior=i % 2) for i in range(40)]
        z = overlap(rows, 40)
        self.assertEqual(z["tasks"], [20, 20])
        self.assertEqual(z["ci95"], [1.0, 1.0])
        self.assertEqual(overlap(rows[::2], 40)["common_bins"], 0)

    def test_atomic(self):
        with TemporaryDirectory() as d:
            f = Path(d) / "x.json.gz"
            write_batch(f, [case(1)])
            with self.assertRaises(ValueError):
                write_batch(f, [float("nan")])
            self.assertEqual(read_batch(f), [case(1)])


if __name__ == "__main__":
    unittest.main()
