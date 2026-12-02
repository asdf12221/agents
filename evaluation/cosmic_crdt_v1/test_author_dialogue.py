"""Regression tests for private input handling and the native author answer path."""
import base64
import copy
import unittest

from author_dialogue import run_author_dialogue
from cosmic_loader import CosmicSample
from runner import MockBackend, run_board_mode


def url(text):
    return "data:image/png;base64," + base64.b64encode(text.encode()).decode()


class RecordingBackend(MockBackend):
    def __init__(self):
        self.chats = []
        self.calls = []

    def generate_history(self, query, metadata):
        self.chats.append((copy.deepcopy(query), metadata))
        return {
            ("nl_turn", "answerer", 1): "ANSWERER AGENT: Where is the yellow shelf?",
            ("nl_turn", "helper", 1): "HELPER AGENT: The yellow shelf is by the doorway.",
            ("nl_turn", "answerer", 2): "ANSWERER AGENT: TERMINATE",
            ("final_answer", "answerer", None): "<ANSWER>B</ANSWER>",
        }[metadata["role"], metadata["agent"], metadata["turn"]]

    def generate(self, system_prompt, user_prompt, images=(), max_tokens=256,
                 json_schema=None, metadata=None):
        self.calls.append((user_prompt, list(images), metadata))
        return super().generate(system_prompt, user_prompt, images, max_tokens, json_schema, metadata)


class TestAuthorDialogue(unittest.TestCase):
    def setUp(self):
        self.sample = CosmicSample(
            "map_sample", "cognitive_mapping", "Is this map of the lab correct?",
            "B", {"A": "Yes", "B": "No"}, url("answerer"), url("helper"), url("map"),
            question_type="map", answerer_goal="Answer the question.", helper_goal="Help your partner.",
        )

    def test_author_native_preserves_private_history_and_early_stop(self):
        b = RecordingBackend()
        row = run_author_dialogue(b, self.sample, native=True)
        self.assertTrue(row["correct"])
        self.assertTrue(row["early_stop"])
        self.assertEqual([meta["agent"] for _, meta in b.chats], ["answerer", "helper", "answerer", "answerer"])
        for query, meta in b.chats:
            content = query["messages"][1]["content"]
            helper = meta["agent"] == "helper"
            images = [p["image_url"]["url"] for p in content if p["type"] == "image_url"]
            self.assertEqual(images, [url("helper")] if helper else [url("answerer"), url("map")])
            self.assertEqual(any(self.sample.question in p.get("text", "") for p in content), not helper)
        self.assertIn("ANSWERER AGENT: Where is the yellow shelf?", str(b.chats[1][0]))
        self.assertIn("HELPER AGENT: The yellow shelf is by the doorway.", str(b.chats[-1][0]))
        self.assertIn("<ANSWER>", b.chats[-1][0]["messages"][-1]["content"])

    def test_aligned_board_helper_does_not_get_question_or_map(self):
        b = RecordingBackend()
        run_board_mode(b, self.sample, use_crdt=True, restrict_helper=True)
        helper = [(prompt, images) for prompt, images, meta in b.calls if meta.get("agent") == "helper"]
        self.assertEqual(len(helper), 2)
        for prompt, images in helper:
            self.assertEqual(images, [url("helper")])
            self.assertNotIn(self.sample.question, prompt)
            self.assertNotIn("Options:", prompt)
