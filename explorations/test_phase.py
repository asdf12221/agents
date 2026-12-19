import unittest
from types import SimpleNamespace

import torch
import explore
from explorations.design_pairs import family
from explorations.metrics import summarize
from explorations.phase import BASIC, MATRIX, metrics, move


class Phase(unittest.TestCase):
    def test_early_late_physical_order_and_restoration(self):
        self.assertIn("phase", explore.PARTS)
        key = torch.tensor([1.0, 0.0]).reshape(1, 1, 1, 2).repeat(1, 1, 8, 1)
        ctx = SimpleNamespace(
            model=SimpleNamespace(
                model=SimpleNamespace(rotary_emb=SimpleNamespace(inv_freq=torch.tensor([1.0])))
            ),
            device="cpu",
            cut=8,
            blocks=[None],
            cache=SimpleNamespace(key_cache=[key], value_cache=[key.clone()]),
        )
        for a, b in [(0.0, 0.0), (1.0, 1.0), (1.0, 0.0), (0.5, 0.5), (0.0, 1 / 3)]:
            old = key.clone()
            with move(ctx, [[7], [1]], (a, b)):
                angle = torch.tensor([6 * a, 6 * (b - 1)])
                expected = torch.stack([angle.cos(), angle.sin()], dim=1)
                torch.testing.assert_close(key[0, 0, [1, 7]], expected, atol=1e-6, rtol=0)
            self.assertTrue(torch.equal(old, key))

    def test_additive_null_and_pair_interaction(self):
        for part in ("matrix", "phase"):
            for interaction in (0.0, 3.0):
                rows = []
                for m, _ in family(part, 230511, 0, 6):
                    s = m["q"] * m["o"]
                    # Shared g(x)=x^2. Only the interaction violates additivity.
                    edits = {}
                    for name, (a, b) in (MATRIX if part == "matrix" else BASIC).items():
                        for kind in ("target", "other"):
                            delta = (
                                1 + a * a - b * b + interaction * a * b if kind == "target" else 0
                            )
                            edits[kind + "_" + name] = dict(
                                margin=s * (delta - 1), kl=0, choice="correct"
                            )
                    rows.append(dict(m, margin=-s, edits=edits, choice="foil"))
                out = summarize(rows, part, metrics)
                self.assertAlmostEqual(out["d0/mean/net_swap"], 2)
                self.assertAlmostEqual(out["d0/mean/raw_D"], interaction / 4)
                if part == "matrix":
                    self.assertAlmostEqual(out["d0/mean/net_I"], interaction)
                    self.assertAlmostEqual(out["d0/mean/net_disjoint_I"], interaction / 3)
                    self.assertAlmostEqual(out["d0/mean/net_mirror"], 3 * interaction / 8)
                else:
                    self.assertEqual(out["d0/mean/target_swap/rescue"], 1)
