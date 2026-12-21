"""Falsification, end point and reproducibility tests. No checkpoints required."""

import unittest
from copy import deepcopy
import numpy as np
import torch
import run_writepaths  # noqa: F401
from mechanisms.keys import key
from recovery.plan import expected
from .basis import fit, project, orthogonal
from .plan import BITS, STAGES, validate, PATHS
from .report import effects, flatten, specificity, Estimates
from .reversal import mix, cross


class Mechanisms(unittest.TestCase):
    def test_matched_control(self):
        a = dict(
            family=0,
            schema="flag",
            actual=1,
            C1=1.0,
            event="recovered",
            off=True,
            alt=0,
            v=1,
            o=1,
            natural_drop=1,
            edit_drop=0,
            natural_specific=0,
            edit_specific=0,
            natural_drop_C=1.0,
            edit_drop_C=0.0,
        )
        b = dict(a, event="acquired", off=False, C1=1.25, natural_drop=0, v=-1)
        est = Estimates(2)
        m = specificity(
            [a, b, dict(a, C1=1.1), dict(b, family=1), dict(b, C1=2.0)], est
        )
        self.assertEqual(len(m), 1)
        self.assertAlmostEqual(m[0]["gap"], 0.15)
        self.assertEqual(est.finish()["matched_acquired/natural_drop"]["mean"], 1)

    def test_history_splits(self):
        from explorations.design_pairs import family

        histories = set()
        for train, test, first, second in STAGES.values():
            for n, seed in ((train, first), (test, second)):
                for i in range(n):
                    seen = {m["history"] for m, _ in family("layout", seed, i, 6)}
                    self.assertFalse(seen & histories)
                    histories.update(seen)

    def test_factorial(self):
        y = {s: 3 * int(s[0]) - 2 * int(s[1]) + 4 * int(s[0]) * int(s[2]) for s in BITS}
        d = effects(y, ["a", "b", "c"])
        self.assertAlmostEqual(d["a"], -5)
        self.assertAlmostEqual(d["b"], 2)
        self.assertAlmostEqual(d["c"], -2)
        self.assertEqual(d["a_x_c"], 4)
        self.assertAlmostEqual(sum(d[k] for k in "abc"), y["000"] - y["111"])

    def test_projection(self):
        rng = np.random.default_rng(3)
        read = rng.normal(size=(9, 32))
        tasks = [
            {k: rng.normal(size=(3, 2, 32)) for k in ("recovery", "acquired")}
            for _ in range(23)
        ]
        self.assertFalse(fit(tasks[:19], read)[1]["available"])
        b, m = fit(tasks, read)
        self.assertEqual(m["used"], 23)
        u = torch.tensor(b["recovery"][1])
        self.assertTrue(torch.allclose(u @ u.T, torch.eye(4), atol=1e-6))
        self.assertLess(abs(b["recovery"] @ read.T).max(), 1e-6)
        dx = torch.arange(32, dtype=torch.float32)
        p = project(dx, u)
        null = orthogonal(p, u, dx.flip(0))
        self.assertTrue(torch.allclose(project(p, u), p, atol=1e-5))
        self.assertAlmostEqual(float(null.norm()), float(p.norm()), places=4)
        self.assertLess(float(project(null, u).norm()), 1e-5)

    def test_route_factors(self):
        x = torch.tensor([-0.5, 1.0, 0.0])
        y = torch.tensor([1.0, -2.0, 1.0])
        for s in BITS:
            z = mix(x, y, s)
            self.assertAlmostEqual(
                float(z.norm()), float((x, y)[int(s[-1])].norm()), places=5
            )
            self.assertTrue(torch.equal(z[:2].sign(), (x, y)[int(s[0])][:2].sign()))
            self.assertEqual(z[2] == 0, s[1] == "0")
            self.assertTrue(torch.isfinite(mix(x * 0, y * 0, s)).all())
        self.assertTrue(torch.equal(cross(x, y, "00"), x))
        self.assertTrue(torch.equal(cross(x, y, "11"), y))
        self.assertTrue(torch.allclose(cross(x, y, "10"), y * x.norm() / y.norm()))
        self.assertTrue(torch.allclose(cross(x * 0, y, "01"), y))

    def test_missing_arm_and_itt(self):
        batch = []
        for k in expected(0, "natural"):
            if k[1:3] != (0, 1):
                continue
            names = ("schema", "d", "slot", "alt", "q", "v", "o", "cue")
            m = dict(zip(names, k), family=0, history="h", gold="1", foil="0")
            self.assertEqual(key(m), k)
            end = {
                "ok": True,
                "pre": [1],
                "margin": 1,
                "choice": "correct",
                "tokens": [1],
                "mass": 1,
            }
            batch.append(
                dict(
                    meta=m,
                    signature=[[], []],
                    eligible=True,
                    base=[end, end],
                    arms={k: [end, end] for k in PATHS},
                )
            )
        validate(batch, 0, "writes", False)
        broken = deepcopy(batch)
        del broken[0]["arms"]["add001"]
        with self.assertRaises(ValueError):
            validate(broken, 0, "writes", False)
        item = batch[0]
        item["eligible"] = False
        item["base"][0]["ok"] = False
        item["arms"] = {}
        row = flatten(item, "writes")
        self.assertEqual(row["itt_replay"], 0)
        self.assertNotIn("replay_gain", row)


if __name__ == "__main__":
    unittest.main()
