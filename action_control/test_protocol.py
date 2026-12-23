"""Numerical, parsing and paired estimand checks, no model files required."""

import unittest
import torch

from . import learn, phase, report
from .tasks import judge, VIEWS, STAGES
from .study import names


class TestProtocol(unittest.TestCase):
    def test_strict_call(self):
        gold = dict(code="1", flag="2", mark="0")
        text = '<tool_call>{"name":"submit","arguments":{"code":"1","flag":"2","mark":"0"}}</tool_call>'
        self.assertEqual(judge(text, gold, "3")["choice"], "correct")
        self.assertEqual(judge(text.replace('"1"', '"3"'), gold, "3")["choice"], "rival")
        self.assertEqual(judge(text.replace('"2"', '"3"'), gold, "3")["choice"], "other")
        for x in (text + text, text.replace('"1"', '1'), text.replace('"1"', '"1","code":"1"'),
                  "", "prose" + text):
            self.assertEqual(judge(x, gold, "3")["choice"], "invalid")

    def test_seeds_and_arms(self):
        seeds = [i for a in STAGES.values() for i in a[1::2]]
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertNotIn("bridge", names(["3"], {}))
        self.assertNotIn("full", names(["5"], {}))
        self.assertNotIn("phase_neg", names(["4", "5"], {}, True))

    def test_symmetric_policy(self):
        a = torch.tensor([.9, .1]).log()
        b = a.flip(0)
        probes = {k+j: (a, a) for k in (0, -32, 32) for j in (0, -4, 4)}
        self.assertEqual(phase.select(probes, 32, 4)[0], 0)
        for j in (0, -4, 4):
            probes[32+j] = (a, b)
        self.assertEqual(phase.select(probes, 32, 4)[0], 32)
        self.assertEqual(phase.select({k: v[::-1] for k, v in probes.items()}, 32, 4)[0], 32)

    def test_student_support_and_supervision(self):
        good, bad = dict(choice="correct"), dict(choice="rival")
        xy = [(torch.ones(6), torch.ones(2)) for _ in range(2)]
        arms = dict(full=[bad, good], replay=[good, good], bridge=[bad, good])
        rows = learn.examples_from_replay([bad, good], arms, xy, 1)
        self.assertEqual([r["kind"] for r in rows], ["identity"])
        self.assertEqual(learn.fit(rows, 4, 1)[1]["status"], "insufficient_supervision")
        arms["bridge"] = [good, good]
        rows = learn.examples_from_replay([bad, good], arms, xy, 1)
        self.assertEqual(rows[0]["kind"], "full_failure")
        self.assertEqual(float(rows[1]["target"].norm()), 0)
        torch.manual_seed(0)
        data = [dict(kind=kind, family=i, x=torch.randn(12),
                     target=torch.randn(4) if kind != "identity" else torch.zeros(4))
                for i in range(4) for kind in ("full_failure", "identity", "full_success")]
        states, info = learn.fit(data, 100, 2)
        self.assertEqual(info["status"], "low_support")
        self.assertEqual(info["matched_failures"], 2)
        self.assertEqual(len(states), 7)
        self.assertTrue(torch.equal(states["mlp"]["xproj"], states["flow"]["xproj"]))
        for state in states.values():
            y = learn.Student(state).predict(torch.randn(12))
            self.assertEqual(tuple(y.shape), (4,))
            self.assertLessEqual(y.norm().item(), state["cap"].item()+1e-5)

    def test_matched_denominators(self):
        good = dict(choice="correct", flag=True, mark=True)
        bad = dict(choice="rival", flag=True, mark=True)
        other = dict(choice="other", flag=False, mark=True)
        rows = []
        for i in range(2):
            for v in VIEWS:
                meta = dict(family=i, v=1, o=1, view=v, schema="code", source="B")
                base = [bad, good] if v == "back" else [good, good]
                # A wrong clean0 response on side 1 must not count as matched harm.
                private = [good, other] if v in ("clean0", "join") else [good, good]
                rows.append(dict(meta=meta, arms=dict(base=base, private=private),
                                 eligible=True, boundaries=[1, 1], base_cost=[1, 2],
                                 writes_cost=[2, 4], phase_cost=[0, 0], seconds=1))
        result, table = report.summarize(rows, ["base", "private"], 2)
        self.assertEqual(len(table), 20)
        self.assertEqual(result["views"]["back"]["paired"]["private-base"]["ci95"], [1, 1])
        self.assertEqual(result["matched"]["induced_rivals"], 2)
        metrics = result["matched"]["arms"]["private"]
        self.assertEqual((metrics["rescued"], metrics["clean_harm"], metrics["flag_harm"]), (2, 0, 2))
        self.assertIsNone(report.auc([0, 1], [True, True])["auc"])
        self.assertEqual(report.auc([0, 1, 1], [False, False, True])["auc"], 0.75)


if __name__ == "__main__":
    unittest.main()
