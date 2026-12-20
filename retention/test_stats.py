"""Offline tests. Run with python -m unittest retention.test_stats."""

import unittest
from retention.plan import ARMS
from retention.report import path, factorial, Estimates, record, accumulate, gates


class TestControl(unittest.TestCase):
    def test_cases(self):
        for values, expected in [
            ([1, 1, 1], "maintained"),
            ([1, -1, 1], "recovered"),
            ([1, 1, -1], "lost"),
            ([-1, -1, 1], "acquired"),
            ([-1, 1, -1], "transient"),
            ([-1, 0, -1], "absent"),
        ]:
            x, y, z = values
            r = path({"trajectory": [x, -2, y, 2, z]}, {"trajectory": [1, 3, 1, -2, 1]}, 2, 5)
            self.assertEqual(r["event"], expected)
            self.assertEqual(r["dC"], r["dB"] - r["dAbsR"])
            self.assertEqual(r["dC"], sum(v for k, v in r.items() if k.endswith("_dC")))

    def test_factorial(self):
        # F(h,k) = .5 + 2h - 3k + 7hk, h,k in {-1,+1}.
        def f(h, k):
            return 0.5 + 2 * h - 3 * k + 7 * h * k

        z = factorial(f(1, 1), -f(-1, -1), f(-1, 1), -f(1, -1))
        self.assertEqual(
            [z[k] for k in ("state_effect", "cache_effect", "interaction")], [2, -3, 7]
        )

    def test_cluster_ratio(self):
        e = Estimates(4)
        for i, x in [(0, 1), (0, 1), (1, -1), (2, 0)]:
            e.add(i, "x", x)
        z = e.finish()["x"]
        self.assertEqual((z["families"], z["pairs"], z["mean"]), (3, 4, 0.25))
        self.assertLess(z["valid_draws"], 5000)

    def test_donor_baseline(self):
        self.assertEqual(factorial(-1, -2, -1, -2)["swap_transfer"], 0)
        self.assertEqual(factorial(1, 2, -1, -2)["swap_transfer"], 1)
        self.assertEqual(factorial(1, 2, 1, -2)["swap_transfer"], 0.5)
        self.assertEqual(factorial(-1, -2, 1, 2)["swap_transfer"], -1)

    def test_rescue_abstention(self):
        a = dict(
            family=0,
            schema="code",
            d=0,
            slot=1,
            alt=0,
            v=1,
            o=1,
            history="h",
            choice="foil",
            reason="ok",
            ok=True,
            pre=[1],
            trajectory=[1, 0, 2, 2, -1],
            margin=-1,
            mass=0.7,
            swap={"margin": -1},
            arms={k: dict(margin=1, choice="correct") for k in ARMS},
        )
        b = dict(a, trajectory=[1, 1, 2, 2, 1], choice="correct", margin=1)
        z = record(a, b, dict(pivot=2, layers=5))
        self.assertEqual(z["event"], "lost")
        self.assertEqual(z["near_attn_dC"], -1)
        self.assertEqual(z["near_attn_effectC"], 2)
        self.assertEqual(z["other"], 0)
        self.assertEqual(z["center_early"], 1)
        u = record(dict(a, ok=False, arms={}, choice="invalid"), dict(b, arms={}), {})
        e = Estimates(1)
        for t in (z, u):
            accumulate(e, t)
        data = e.finish()
        self.assertEqual(data["d0/s1/arms/center/net"]["mean"], 0.5)
        self.assertEqual(data["d0/s1/arms/center/P_rescue"]["mean"], 1)

    def test_coverage(self):
        table = {
            (s, d, h): dict(slot=s, d=d, schema=h, eligible=True, invalid=0, candidate=0)
            for s in (1, 2)
            for d in (0, 3)
            for h in ("code", "flag")
        }
        self.assertTrue(gates(table, "native")["behavior_gate"])
        self.assertFalse(gates(table, "shared")["fixed_top_gate"])
        table[1, 3, "code"]["eligible"] = False
        self.assertFalse(gates(table, "native")["behavior_gate"])
