import unittest
from unittest.mock import patch

from cosmic_loader import CosmicSample
from request_board import collect_request, score_request


class ScriptedBackend:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.calls = []

    def generate(self, system_prompt, user_prompt, images, max_tokens, metadata, **kwargs):
        self.calls.append((metadata["role"], user_prompt, images))
        return next(self.replies)


class TestRequestBoard(unittest.TestCase):
    def setUp(self):
        self.sample = CosmicSample(
            "s", "anchor_recognition", "Which of the following objects is shared?", "A",
            {"A": "private-candidate-one", "B": "private-candidate-two"},
            "answerer-image", "helper-image", "answerer-map", helper_goal="Check your view.")
        self.author = patch("author_dialogue.authors")
        self.author.start().return_value.get_two_agent_task_descriptions.return_value = ("Task A", "Task H")
        self.addCleanup(self.author.stop)

    def test_request_precedes_reply_and_preserves_private_inputs(self):
        b = ScriptedBackend('{"obs":[["chair","white by desk"]],"ask":"Do you see A1?"}',
                            '{"obs":[["chair","white by desk"]],"same_as":[["A1","H1"]],"reply":"A1 is visible."}')
        exchange = collect_request(b, self.sample)
        a, h = b.calls
        self.assertEqual([a[0], h[0]], ["board_request", "board_reply"])
        self.assertEqual(a[2], ["answerer-image", "answerer-map"])
        self.assertIn("private-candidate-one", a[1])
        self.assertEqual(h[2], ["helper-image"])
        self.assertIn("A1 chair: white by desk", h[1])
        self.assertIn("Board ask: Do you see A1?", h[1])
        self.assertNotIn(self.sample.question, h[1])
        self.assertNotIn("private-candidate", h[1])
        self.assertTrue(exchange.diagnostics["reply_accepted"])

    def test_same_as_coalesces_without_overwriting_distinct_instances(self):
        b = ScriptedBackend(
            '{"obs":[["chair","white seat by desk"],["lamp","blue lamp on desk"]],"ask":"Any overlap or other lamps?"}',
            '{"obs":[["seat","white by desk"],["lamp","red lamp at door"]],"same_as":[["A1","H1"]],"reply":"One additional lamp."}')
        exchange = collect_request(b, self.sample)
        crdt, lww, reverse = exchange.replay(True), exchange.replay(False), exchange.replay(False, True)
        self.assertEqual(len(crdt.active_observations()), 4)
        self.assertEqual(crdt.state_hash(), exchange.replay(True, True).state_hash())
        self.assertEqual(crdt.render_board().count("[SHARED"), 1)
        self.assertIn("blue lamp", crdt.render_board())
        self.assertIn("red lamp", crdt.render_board())
        self.assertNotIn("blue lamp", lww.render_board())
        self.assertNotIn("red lamp", reverse.render_board())
        self.assertIn("RESOLVED", reverse.render_board())
        self.assertEqual(lww.render_board().count("[SHARED"), 1)

    def test_bad_or_leaky_ask_uses_targeted_fallback(self):
        self.sample.task = "relative_distance"
        self.sample.question = "Which of the following objects is nearest to the purple lamp?"
        for raw in ["broken JSON", '{"obs":[],"ask":"Options: private-candidate-one or private-candidate-two?"}']:
            b = ScriptedBackend(raw, '{"obs":[],"same_as":[],"reply":"No purple lamp visible."}')
            exchange = collect_request(b, self.sample)
            self.assertFalse(exchange.diagnostics["model_ask_accepted"])
            self.assertIn("near the purple lamp?", b.calls[1][1])
            self.assertNotIn("private-candidate", b.calls[1][1])

    def test_rejects_invalid_and_ambiguous_identity_links(self):
        b = ScriptedBackend(
            '{"obs":[["chair","white by desk"]],"ask":"Do you see A1?"}',
            '{"obs":[["chair","green"],["chair","red"]],"same_as":[["A1","H1"],["A1","H2"],["A2","H7"]],"reply":"Unclear."}')
        exchange = collect_request(b, self.sample)
        self.assertEqual(exchange.diagnostics["same_as_rejected"], 3)
        self.assertEqual(len(exchange.replay(True).active_observations()), 3)
        self.assertNotIn("[SHARED", exchange.replay(True).render_board())
        self.assertFalse(exchange.diagnostics["patch_valid"][1])

    def test_keeps_location_but_discards_option_label_and_repairs_reference(self):
        b = ScriptedBackend(
            '{"obs":[["chair","green seat","left wall"],["lamp","red base","B"]],"ask":"Do you see A3?"}',
            '{"obs":[],"same_as":[],"reply":"Not visible."}')
        exchange = collect_request(b, self.sample)
        self.assertIn("A1 chair: green seat @ left wall", b.calls[1][1])
        self.assertIn("A2 lamp: red base", b.calls[1][1])
        self.assertNotIn(" @ B", b.calls[1][1])
        self.assertNotIn("A3", b.calls[1][1])
        self.assertTrue(exchange.fallback_text)
        self.assertEqual(exchange.diagnostics["answerer_obs"], 2)

    def test_lww_counts_collisions_between_writers_not_within_message(self):
        b = ScriptedBackend(
            '{"obs":[["chair","white by desk"],["chair","green by door"]],"ask":"Any other chair?"}',
            '{"obs":[["lamp","yellow base"]],"same_as":[],"reply":"None."}')
        exchange = collect_request(b, self.sample)
        for reverse in (False, True):
            lww = exchange.replay(False, reverse)
            self.assertEqual(lww.overwrite_count, 0)
            self.assertEqual(set(lww.active_observations()), {"A1", "A2", "H1"})

    def test_crdt_reads_converged_board_once(self):
        b = ScriptedBackend(
            '{"obs":[["chair","white by desk"]],"ask":"Do you see A1?"}',
            '{"obs":[["chair","white by desk"]],"same_as":[["A1","H1"]],"reply":"Yes."}',
            '{"answer":"A"}')
        row = score_request(b, self.sample, collect_request(b, self.sample), "board_crdt_request")
        self.assertEqual([r[0] for r in b.calls], ["board_request", "board_reply", "final_answer"])
        self.assertTrue(row["correct"])
        self.assertEqual(row["pred_reverse"], row["pred"])
        self.assertEqual(row["rendered_pairs"], 1)
        self.assertEqual(row["surviving_obs"], 2)
