"""No model downloads. Check signs, pairing and inferential guards."""

from unittest import TestCase
import torch
import run_control  # noqa: F401
from retention.report import Estimates
from . import gain, layout, separate
from .common import gap, dose_gap
from .design import CELLS
from .report import screens, validate
from join_control import summarize, equal_base


class TestProtocol(TestCase):
    def test_project(self):
        u = torch.tensor([3.0, 0.0, 0.0])
        x = torch.tensor([2.0, 4.0, 5.0])
        y = separate.remove(x, u)
        self.assertEqual(float(u @ y), 0)
        self.assertTrue(torch.equal(y, torch.tensor([0.0, 4.0, 5.0])))

    def test_noise(self):
        z = dict(plus_net=1, minus_net=-1, a_net=0, b_net=-1)
        gap(z, "test", "plus", "minus", "a", "b", ["net"])
        self.assertEqual(z["test_net"], 1)
        self.assertEqual(dose_gap([dict(dose=[1, 0])], [dict(dose=[0, 1])]), 2)

    def test_interchange(self):
        t = {}
        for key in CELLS:
            for i, loc in enumerate(layout.LAYOUTS):
                z = dict(
                    actual=int(i % 2 == 0),
                    both_late=i % 2,
                    middle_R=i,
                    eligible=True,
                    prefix="ok",
                )
                for nm in layout.fixed_names(loc):
                    for f in ["R", "B", "pref", "C"]:
                        z["F_" + nm + "_" + f] = (
                            1 - i if nm in ("joint", "target", "history") else i
                        )
                t[(loc, *key)] = z
        layout.combine(t)
        z = t[("wide", *CELLS[0])]
        self.assertEqual(
            (z["loss"], z["fixed_shift"], z["content_specific"], z["hist_interaction"]),
            (1, 1, 1, 0),
        )

    def test_bad_assignment(self):
        with self.assertRaises(ValueError):
            validate([], 1, dict(settings=dict(study="gain", audit=True)), gain)
        with self.assertRaises(ValueError):
            equal_base({"history": "x"}, {"history": "y"})

    def test_same_task_is_not_more_evidence(self):
        rows = [dict(family=0, value=1)] * 32 + [dict(family=1, value=-1)] * 32
        s = summarize(rows, 2)["assigned/value"]
        self.assertEqual(s["families"], 2)
        self.assertEqual(s["ci95"], [-1.0, 1.0])

    def test_gates(self):
        est = Estimates(64)
        for i in range(64):
            for k in gain.PRIMARY:
                est.add(i, "wide/" + k, 1.0)
            est.add(i, "wide/gain_gap", 0.01)
        metrics = est.finish()

        def label(stage, primary=True, rate=1.0):
            config = dict(
                settings=dict(study="gain", stage=stage, n=64), primary_model=primary
            )
            return screens(est, metrics, config, {"wide/code/treated": rate}, gain)[
                "wide/mediated"
            ]["screen"]

        self.assertEqual(label("validate"), "aligned")
        for status in (
            label("pilot"),
            label("validate", False),
            label("validate", rate=0.94),
        ):
            self.assertEqual(status, "not_evaluable")
        metrics["wide/gain_gap"]["mean"] = 0.11
        self.assertEqual(label("validate"), "not_evaluable")

    def test_frozen_arms(self):
        self.assertEqual(
            (len(gain.ARMS), len(layout.PATCH), len(separate.ARMS)), (24, 18, 28)
        )
        for study in (gain, layout, separate):
            self.assertEqual(len(set(study.PRIMARY)), 4)
            self.assertEqual(len(set(study.ARMS)), len(study.ARMS))
