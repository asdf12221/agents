"""Offline checks for H1-Link. All feature data are synthetic."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from .h1 import CALL, Events, FACTORS, Histories, VARIANTS
from .h1_detector import Detector
from .h1_eval import groups, split_inputs, subset_summary
from .metrics import evaluate


def history(seed, roles=(0, 1, 0, 1, 2, 1, 2, 2, 1)):
    rng = np.random.default_rng(seed)
    context = np.column_stack([np.eye(4)[list(roles)], rng.integers(1, 50, len(roles)),
                               np.full(len(roles), 4), rng.random(len(roles))])
    return dict(context=context.tolist(), state=rng.normal(size=(len(roles), 4, 7)).tolist())


class H1Test(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.train = [history(i) for i in range(12)]
        self.a, self.b = history(21), history(22)
        self.args = SimpleNamespace(epochs=1, device="cpu", k_t=2, k_z=2, alpha=.10, aggregation="soft_margin")

    def test_pairing_and_control(self):
        e = Events.parse(self.a)
        self.assertEqual(e.roles.tolist(), [0, 1, 0, CALL, 2, CALL, 2, 2, 1])
        self.assertEqual(e.partners().tolist(), [-1, -1, -1, 4, 3, 6, 5, -1, -1])
        self.assertEqual(e.partners(True).tolist(), [-1, -1, -1, 6, 5, 4, 3, -1, -1])
        for roles in ((0, 1, 2), (2,), (1, 1), (3,)):
            v = Events.parse(history(32, roles))
            np.testing.assert_array_equal(v.partners(), v.partners(True))
        h = Histories(self.train, [self.a])
        y, c = e.design(h.scaler, "link")
        y0, c0 = e.design(h.scaler, "unlinked")
        np.testing.assert_array_equal(y0, y)
        self.assertEqual(c.shape, c0.shape)
        self.assertTrue((c0[:, 7:] == 0).all())
        self.assertTrue((c[e.partners() < 0, 7:] == 0).all())
        np.testing.assert_allclose(c[3, 7:-1], y[4])
        np.testing.assert_allclose(c[4, 7:-1], y[3])

    def test_held_out_history_cannot_change_scaling(self):
        shifted = deepcopy(self.b)
        shifted["state"][0][0][0] += 1.e5
        shifted["positive"] = [0]
        shifted["digit"] = 3
        h = Histories(self.train, [self.a, self.b])
        j = Histories(self.train, [shifted, dict(self.a, digit=7, answer="x", peers=None)])
        for attr in ("center", "scale"):
            np.testing.assert_array_equal(getattr(h.scaler, attr), getattr(j.scaler, attr))
        for variant in set(VARIANTS + FACTORS):
            x = h.views[0].design(h.scaler, variant)
            y = j.views[1].design(j.scaler, variant)
            for a, b in zip(x, y):
                np.testing.assert_array_equal(a, b)
        for name, values in h.controls().items():
            np.testing.assert_array_equal(values[0], j.controls()[name][1])

    def test_rotation_changes_only_declared_columns(self):
        h = Histories(self.train, [self.a])
        e = h.views[0]
        y, c = e.design(h.scaler, "link")
        _, rot = e.design(h.scaler, "rotated")
        field, text = slice(7, 35), slice(35, 37)
        for key, altered, fixed in (("rotate_state", field, text), ("rotate_text", text, field)):
            z, v = e.design(h.scaler, key)
            np.testing.assert_array_equal(y, z)
            np.testing.assert_array_equal(v[:, :7], c[:, :7])
            np.testing.assert_array_equal(v[:, altered], rot[:, altered])
            np.testing.assert_array_equal(v[:, fixed], c[:, fixed])
            self.assertFalse(np.array_equal(v[:, altered], c[:, altered]))
        _, blank = e.design(h.scaler, "zero_state")
        self.assertTrue((blank[:, field] == 0).all())
        np.testing.assert_array_equal(blank[:, text], c[:, text])
        y0, x0 = e.design(h.scaler, "no_length")
        y1, x1 = e.design(h.scaler, "no_length_rotated")
        np.testing.assert_array_equal(y0, y1)
        self.assertFalse(np.array_equal(x0, x1))

    def test_partner_only_not_self_or_other_history(self):
        h = Histories(self.train, [self.a])
        changed = deepcopy(self.a)
        changed["state"][3][0][0] += 3
        before = h.views[0].design(h.scaler, "link")[1]
        after = Events.parse(changed).design(h.scaler, "link")[1]
        self.assertEqual(np.flatnonzero(np.any(before != after, axis=1)).tolist(), [4])

    def test_feature_controls(self):
        h = Histories(self.train, [self.a])
        no_size, no_state = deepcopy(self.a), deepcopy(self.a)
        for ctx, state in zip(no_size["context"], no_size["state"]):
            ctx[4] += 67
            for layer in state:
                layer[1] += 200
        for state in no_state["state"]:
            for layer in state:
                layer[3] -= 20
        for name, modified in (("no_length", no_size), ("metadata", no_state)):
            a = Events.parse(self.a).design(h.scaler, name)
            b = Events.parse(modified).design(h.scaler, name)
            for u, v in zip(a, b):
                np.testing.assert_array_equal(u, v)

    def test_shapes_scalar_output_and_unseen_roles(self):
        h = Histories(self.train, [self.a, history(21, (3,)), history(22, (2, 2))])
        for variant in VARIANTS:
            scores, info = h.fit_score(variant, 42, self.args)
            self.assertGreater(info["fit_events"], 0)
            for z in scores.values():
                self.assertEqual([a.shape for a in z], [(9, 1), (1, 1), (2, 1)])
                self.assertTrue(np.isfinite(np.concatenate(z)).all())
        self.assertTrue((h.controls()["longest_call"][2] == 0).all())

    def test_reference_fit_is_reproducible(self):
        one = Histories(self.train, [self.a, self.b])
        two = Histories(self.train, [self.b, self.a])
        a = one.fit_score("link", 43, self.args)[0]["link"][0]
        b = two.fit_score("link", 43, self.args)[0]["link"][1]
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)

    def test_single_history_export_matches_evaluation(self):
        sig = dict(controlled=False, model="/data/test", layers=[1, 2, 3, 4], dtype="torch.float32",
                   files={}, model_revision="local", plan_sha="demo", transformers="4.53.3",
                   strip_templates=False)
        self.args.seed = 82
        cal = [history(i+60) for i in range(10)]
        d = Detector.fit(self.train, cal, sig, self.args)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"weights.npz"
            d.save(path)
            loaded = Detector.load(path)
            with self.assertRaises(FileExistsError):
                d.save(path)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            loaded.predict(self.a, signature=dict(sig, layers=[2, 3, 4, 5]))
        with self.assertRaisesRegex(ValueError, "readout"):
            loaded.predict(self.a, signature=dict(sig, controlled=True))
        actual = loaded.predict(self.a, signature=sig, positions=list(range(10, 19)))
        self.assertEqual(actual["message_index"], 10 + actual["top"])
        scores = Histories(self.train, cal + [self.b, self.a]).fit_score(
            "link", self.args.seed, self.args)[0]["link"]
        case = dict(sid="", uid="u", kind="k", positive=[1], clean_pos=list(range(9)),
                    polluted_pos=list(range(10, 19)), polluted={})
        expected = evaluate(scores[:-2], [case], [scores[-2:]], self.args)[0]["polluted"]
        self.assertEqual(actual["order"], expected["order"])
        self.assertEqual(actual["flag"], expected["flag"])
        np.testing.assert_allclose(actual["events"], expected["events"], atol=1e-4, rtol=1e-4)

    def test_equal_calibration_scores_never_trigger(self):
        s = np.ones((3, 1))
        row = dict(uid="u", sid="s", kind="k", positive=[0, 1, 2], clean_pos=[1, 2, 3],
                   polluted_pos=[3, 4, 5], polluted={})
        outcome, = evaluate([s] * 15, [row], [(s, s)], self.args)
        self.assertEqual((outcome["hit1"], outcome["caught"], outcome["false_alarm"]), (1, 0, 0))

    def test_split_groups_and_absent_labels(self):
        r = [dict(sid=str(i//2), uid=str(i), positive=[] if i == 0 else [3], polluted=self.a)
             for i in range(50)]
        sub = groups(r, True)
        self.assertEqual(sorted(sub["dev"] + sub["holdout"]), sub["all"])
        self.assertFalse({r[i]["sid"] for i in sub["dev"]} & {r[i]["sid"] for i in sub["holdout"]})
        rows = [dict(sid="x", uid="x", hit1=None, caught=0, false_alarm=0, detected=0, a=1., b=1.)]
        check = subset_summary({"link": [rows], "peer": [rows]}, [0], 20)
        self.assertEqual(check["n_localizable"], 0)
        self.assertNotIn("hit1", check["link_minus"]["peer"])

    def test_reject_legacy_controlled_and_overlap(self):
        args = SimpleNamespace(cache=".", source=None, target_cal=False, partition="all")
        rows = [dict(sid="x", clean_hash=f"c{i}", split=k) for i, k in enumerate(("fit", "cal", "test"))]
        for sig, error in ((dict(controlled=True), "prefix"),
                           (dict(controlled=True, readout="code_all"), "Overlapping")):
            with patch("experiments.histoflow_four.h1_eval.read_cache",
                       return_value=(rows, {"signature": sig}, {})), \
                    patch("experiments.histoflow_four.h1_eval.compatible"):
                with self.assertRaisesRegex(ValueError, error):
                    split_inputs(args)

    def test_invalid_inputs(self):
        for k in (0, 4):
            v = deepcopy(self.a)
            v["context"][0][k] = -1
            with self.assertRaises(ValueError):
                Events.parse(v)


if __name__ == "__main__":
    unittest.main()
