"""Offline checks of stimulus balance, estimands and missingness."""

import unittest
import numpy as np
import run_competition  # noqa: F401
from .design import assignment
from .metrics import source_groups, contrasts, readouts
from .report import screens, Estimates, validate
from .natural import contrasts as write_contrasts
from types import SimpleNamespace
import torch


class TestCompetition(unittest.TestCase):
    def test_grid(self):
        for i in range(4):
            self.assertEqual(len(assignment(i, "source")), 24)
            self.assertEqual(len(assignment(i, "natural")), 20)
        with self.assertRaises(ValueError):
            validate([], 0, dict(settings=dict(study="natural", audit=True)))

    def test_sources(self):
        data = []
        for loc, shift in (("wide", 4), ("back", 3), ("front", 1)):
            for o in (1, -1):
                for v in (1, -1):
                    data.append(
                        dict(
                            family=1,
                            alt=0,
                            schema="flag",
                            layout=loc,
                            o=o,
                            v=v,
                            eligible=1,
                            prefix="7",
                            source="B" if o > 0 else "A",
                            gold="1" if o * v > 0 else "2",
                            foil="2" if o * v > 0 else "1",
                            R=shift + o * 2 + v * o * 3 + v * 6,
                            B=1,
                            C=2,
                            actual=1,
                            to_query=10,
                        )
                    )
        z = source_groups(data)[0]
        self.assertEqual(
            [
                z["wide_" + k]
                for k in ("late", "letter_A", "higher_digit", "interaction")
            ],
            [4, 2, 3, 6],
        )
        self.assertEqual(z["spacing_late"], 2)
        self.assertEqual(z["distance_late"], 2)
        data[0]["prefix"] = "9"
        self.assertNotIn("spacing_late", source_groups(data)[0])

    def test_effects(self):
        z = dict(treated=0)
        for tag in "ams":
            for direction in ("up", "down", "noise_plus", "noise_minus"):
                k = tag + "_" + direction
                for end in (
                    "rescue",
                    "harm",
                    "fix_early",
                    "fix_late",
                    "induce_early",
                    "induce_late",
                ):
                    z[k + "_" + end] = 0
        z.update(a_down_fix_early=1, s_down_harm=1)
        contrasts(z)
        self.assertEqual(z["a_excess_fix_early"], 1)
        self.assertEqual(z["s_excess_harm"], 1)

    def test_order_reversal(self):
        def obs(u):
            w = {j: torch.tensor(float(u)) for j in range(3, 7)}
            return SimpleNamespace(
                ctx=SimpleNamespace(blocks=range(7)), p=2, attn=w, mlp=w
            )

        x, y = (obs(4), obs(2)), (obs(1), obs(-1))
        a, b = write_contrasts(x, y), write_contrasts(y, x)
        for j in a["a"]:
            self.assertEqual(a["a"][j], -b["a"][j])
            self.assertEqual(a["s"][j], 1)

    def test_readout(self):
        z = dict(x=0, y=1)
        row = dict(
            base=[dict(trajectory=[1, 1, 1, 1, 2]), dict(trajectory=[1, 1, 1, 1, 0])],
            trace=[
                dict(direct=[[0, 0], [0, 0], [-2, 3]], read_error=0),
                dict(direct=[[0, 0], [0, 0], [2, -1]], read_error=0),
            ],
        )
        readouts(z, row, dict(pivot=0, layers=3, windows={"near": [1], "far": [2]}))
        self.assertEqual(
            [z["far_a_R"], z["far_m_R"], z["far_m_B"], z["opposed"]], [2, -2, 1, 1]
        )

    def test_gates(self):
        est = Estimates(64)
        for i in range(64):
            est.add(i, "base/far_a_R", 1.0)
            est.add(i, "base/far_m_R", -1.0)
        rates = dict(code=1, flag=1)
        for stage in ("pilot", "validate"):
            s = screens(
                est, dict(n=64, study="natural", stage=stage), rates, est.finish()
            )
            self.assertEqual(
                s["base/far_m_R"]["screen"],
                "aligned" if stage == "validate" else "not_evaluable",
            )
            self.assertTrue(np.allclose(s["base/far_a_R"]["ci_familywise"], 1))
        rates["flag"] = 0.9
        self.assertEqual(
            screens(
                est, dict(n=64, study="natural", stage="validate"), rates, est.finish()
            )["base/far_a_R"]["screen"],
            "not_evaluable",
        )
