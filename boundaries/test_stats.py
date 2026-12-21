"""Check that mapping changes and field contrasts are identifiable."""

from unittest import TestCase
import torch
import run_control  # noqa: F401
from .heads import maps, CELLS, combine, ARMS, FIXED


class TestBoundary(TestCase):
    def test_mapping(self):
        for h in [16, 32]:
            g = 8
            d = maps(h, g)
            self.assertEqual(len(d), len(set(tuple(x.tolist()) for x in d.values())))
            self.assertTrue(torch.equal(d["plus"], torch.arange(h).roll(1)))
            for op, base, slot in [
                ("plus", "within", 0),
                ("inner_within", "within", 1),
                ("edge", "local", 0),
                ("inner", "local", 1),
            ]:
                ix = (d[op] != d[base]).nonzero().flatten()
                self.assertTrue(torch.equal(ix, torch.arange(g) * (h // g) + slot))
                self.assertEqual(
                    int((d[op][ix] // (h // g) != ix // (h // g)).sum()), g
                )
            for i in range(4):
                self.assertEqual(int((d["rand" + str(i)] != d["within"]).sum()), g)

    def test_factorial(self):
        table = {}
        for s, v, o in CELLS:
            f = int(s == "flag")
            t = dict(
                eligible=1,
                prefix="mock",
                alt=0,
                history="q",
                gold="1",
                foil="2",
                F_coverage=1,
                plus_gain=f,
                plus_net=f,
                plus_match_gain=f,
                within_gain=0,
                boundary=f,
                boundary_specific=f,
                near_gain=0,
                far_gain=f,
                boundary_random=f,
                fixed_control=f,
                full_flip=1,
                C_gain=f,
                F_gain=f + 3,
                C_swapped=f + 2,
                F_swapped=f + 1,
                M_gain=f + 3,
            )
            table["wide", s, v, o] = t
        combine(table)
        for s, v, o in CELLS:
            t = table["wide", s, v, o]
            if s == "code":
                self.assertEqual(t["field_gain"], 1)
                self.assertEqual(t["receiver_effect"], 1)
                self.assertEqual(t["donor_effect"], 2)
                self.assertEqual(t["schema_effect"], 1)
                self.assertEqual(t["prefix_effect"], 3)
                self.assertEqual(t["route_interaction"], 0)
            else:
                self.assertNotIn("field_gain", t)

    def test_arms(self):
        self.assertEqual((len(set(ARMS)), len(set(FIXED))), (17, 20))
        with self.assertRaises(ValueError):
            maps(8, 8)
