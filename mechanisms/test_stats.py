"""Synthetic fixtures for algebra, missing data and the paired contrast."""

from itertools import product
import unittest
import numpy as np
from mechanisms.keys import check
from mechanisms.stats import family, effects, assess, interval
from mechanisms.holdout import heldout


def fixture(i):
    rows = []
    for schema, d, s, a, q, v, o in product(
        ("code", "flag"), (0, 3), (1, 2), (0, 1), (1, -1), (1, -1), (1, -1)
    ):
        g, f = ("1", "2") if q * v == 1 else ("2", "1")
        early = q * o == 1
        lost = d == 0 and s == 1
        y = -1 if lost and early else 1
        pre = [1] if schema == "code" else [2]
        rows.append(
            dict(
                schema=schema,
                d=d,
                slot=s,
                alt=a,
                q=q,
                v=v,
                o=o,
                cue="none",
                history=str((a, s, v, o)),
                family=i,
                gold=g,
                foil=f,
                semantic=str(len(rows)),
                prompt_sha=str((i, len(rows))),
                ok=True,
                reason="ok",
                tokens=pre + [int(g)],
                before=1,
                match=schema == "code",
                source="A" if q == 1 else "B",
                natural=[1, 1, 1, 1, y],
                fixed=[1] * 5,
                legacy=[1] * 5,
                choice="correct" if y == 1 else "foil",
                projection=[[q, v, o, q * v]] * 4,
            )
        )
    return rows


class Tests(unittest.TestCase):
    def test_pairs(self):
        rows = fixture(2)
        check(rows, 2, "track")
        meta = dict(settings=dict(part="track", stage="pilot", audit=False), pivot=2)
        f = family(rows, meta)
        self.assertEqual(f["d0/natural/slot_change"], -1)
        self.assertEqual(f["d0/s1/flag/natural/both_to_late"], 1)
        self.assertEqual(f["d0/prefix_bias"], 1)
        rows[0]["gold"] = "8"
        with self.assertRaises(ValueError):
            check(rows, 2, "track")
        with self.assertRaises(ValueError):
            check(rows[:-1], 2, "track")
        for r in rows:
            r["ok"] = False
        self.assertTrue(assess(meta, [family(rows, meta)] * 8, rows))

    def test_readout(self):
        groups = [fixture(i) for i in range(8)]
        out = [{} for _ in groups]
        data = heldout(groups, out, 2)
        self.assertEqual({r["family"] for r in data}, set(range(4, 8)))
        self.assertTrue(all(not z for z in out[:4]))
        self.assertEqual(out[-1]["d0/probe/pivot/source"], 1)
        self.assertEqual(out[-1]["d0/probe/slot_change"], 0)

    def test_factorial(self):
        arms = {}
        tags = []

        def rec(u):
            return dict(choice="correct", kl=0, shift=u)

        for a, b, c in product((1, -1), repeat=3):
            tag = "".join("+" if x == 1 else "-" for x in (a, b, c))
            tags.append(tag)
            for j in ("1", "2", "hold2", "hold3"):
                arms[j + "/" + tag] = rec((0 if j == "hold2" else 2 * a) + 3 * b + 5 * c)
        result = effects(dict(choice="correct", arms=arms, donors=tags), 2, "bridge", [])
        self.assertEqual(result["shift/source_block"], 2)
        self.assertEqual(result["shift/digit_block"], 0)
        self.assertEqual(result["shift/pre/position"], 5)

    def test_joint(self):
        arms = {}
        for name in ("target", "other", "random"):
            for a, b in product((-1, 0, 1), repeat=2):
                if a or b:
                    arms[f"0.02/{name}/{a},{b}"] = dict(choice="correct", kl=0, shift=a - b)
                if a:
                    arms[f"0.02/{name}/clamp{a}"] = dict(
                        choice="correct", kl=0, shift=a * (1 + (name == "target"))
                    )
        r = effects(dict(choice="correct", arms=arms), 2, "joint", [0.02])
        self.assertEqual(r["shift/0.02/target/nonadditive"], 0)
        self.assertEqual(r["shift/0.02/attenuation_vs_other"], 1)
        self.assertEqual(interval(np.ones(32))["ci98_75"], [1.0, 1.0])
