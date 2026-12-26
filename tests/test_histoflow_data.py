"""Data contract tests, no network or torch required."""
from copy import deepcopy
import unittest

from experiments.histoflow_four.data import context, controlled, normalize, plan, record


class Histories(unittest.TestCase):
    def setUp(self):
        self.train = controlled(12, "fit", 22)
        self.test = controlled(5, "test", 22)

    def test_grouped_disjoint_and_unlabeled_fit(self):
        for item in self.train:
            del item["polluted_context"], item["digit"], item["pollution_type"]
        planned = plan(self.train, self.test, 2)
        sets = {}
        for r in planned:
            self.assertEqual(sets.setdefault(r["sid"], r["split"]), r["split"])
            if r["split"] == "test":
                self.assertEqual(len(r["positive"]), 1)
            else:
                self.assertNotIn("positive", r)
                self.assertNotIn("polluted", r)
        self.assertEqual(len(sets), 17)
        with self.assertRaisesRegex(ValueError, "families overlap"):
            plan(self.train, self.train, 2)

    def test_no_annotation_or_id_as_input(self):
        row = self.test[0]
        before = record(row, True)
        row.update(oracle_meta="secret", digit=100, gold_action="secret",
                   pollution_type="other", polluted_msg_indices=[0])
        row["polluted_context"][0]["tool_call_id"] = "call_a1b2c3d4e5f6"
        self.assertEqual(before, record(row, True))
        a = {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "x"}}]}
        b = deepcopy(a)
        b["tool_calls"][0]["id"] = "b"
        self.assertEqual(normalize(a), normalize(b))

    def test_request_swap_order_and_labels(self):
        a, b, rev, _ = plan(self.train, self.test[:4], 8)[-4:]
        self.assertEqual(a["polluted"]["history"], b["polluted"]["history"])
        self.assertEqual(a["polluted"]["alternate"], b["polluted"]["request"])
        self.assertNotEqual(a["digit"], b["digit"])
        self.assertEqual(a["polluted"]["history"][::-1], rev["polluted"]["history"])
        self.assertEqual(3 - a["positive"][0], rev["positive"][0])

    def test_no_self_peer_and_role_filter(self):
        p = dict(request="read result", history=[
            ("tool", "lookup", "x"), ("tool", "lookup", "y"),
            ("tool", "other", "x"), ("assistant", "", "x")])
        _, neighbors = context(p, [1] * 4)
        self.assertEqual(neighbors, [[1], [0], [0, 1], []])

    def test_missing_target_stays_in_test_and_duplicates_filtered(self):
        tr = deepcopy(self.train)
        tr.append(dict(tr[0], id="extra"))
        r = dict(self.test[0], polluted_context=self.test[0]["original_context"])
        out = plan(tr, [r], 2)
        self.assertEqual(len(out), len(self.train) + 1)
        self.assertEqual(out[-1]["positive"], [])
        with self.assertRaisesRegex(ValueError, "Identical history crosses"):
            plan(tr, [dict(tr[0], id="external", seed_id="held")], 2)
