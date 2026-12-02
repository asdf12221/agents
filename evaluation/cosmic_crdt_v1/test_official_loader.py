"""Check the role, map visibility and grading contracts for official COSMIC."""
import unittest

from cosmic_loader import official_sample
from runner import extract_answer


class TestOfficialCosmic(unittest.TestCase):
    def test_agent_two_is_answerer_and_owns_candidate_map(self):
        one, two, candidate = (b"\x89PNG\r\n\x1a\n"+bytes([i]) for i in range(3))
        row = dict(sample_id="map_001", scene_id="scene",
                   user_1_question=None, user_2_question="Is the map correct?",
                   user_1_image={"bytes":one}, user_2_image={"bytes":two},
                   global_map_image={"bytes":candidate},
                   options_user_2=["Yes","No"], user_2_gt_answer_idx=0.0)
        s = official_sample(row, "cognitive_mapping", 3)
        self.assertEqual(s.answerer_role, 2)
        self.assertEqual(s.answer, "A")
        self.assertEqual(s.options, {"A":"Yes","B":"No"})
        self.assertEqual(len(s.images("answerer")), 2)
        self.assertEqual(len(s.images("helper")), 1)
        self.assertEqual(s.images("answerer")[1], s.map_image_b64)
        self.assertNotEqual(s.images("answerer")[0], s.images("helper")[0])
        with self.assertRaisesRegex(ValueError, "candidate map"):
            official_sample(dict(row, global_map_image=None), "cognitive_mapping", 3)

    def test_malformed_output_cannot_get_credit_by_containing_an_option(self):
        opts = {"A":"Red lamp", "B":"Black chair"}
        self.assertEqual(extract_answer('{"rationale":"Both","answer":"Black chair"}', opts), "B")
        self.assertEqual(extract_answer("I cannot answer", opts), "")
        self.assertEqual(extract_answer('{"answer":"Because I cannot tell"}', opts), "")
