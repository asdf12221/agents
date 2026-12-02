"""CPU unit tests for cosmic_crdt_v1 (CRDT ACI laws, monotonic lattices, ownership, LWW vs CRDT)."""

from __future__ import annotations

import json
import random
import unittest

from board import CRDTBoard, Link, LWWBoard, Observation, Query, make_link_id, merge_crdt
from cosmic_loader import build_mock_cosmic_samples
from protocol import apply_patch_to_board, parse_agent_patch
from runner import MockBackend, run_sample


class TestCosmicCRDTv1(unittest.TestCase):
    def test_crdt_aci_laws_under_random_permutations(self):
        base = CRDTBoard(scene_id="s1")
        p1 = parse_agent_patch(
            "answerer", 0,
            json.dumps({"ops": [
                {"op": "obs", "key": "desk", "desc": "brown desk", "loc": "front"},
                {"op": "ask", "to": "helper", "q": "Do you see the desk?"},
            ]}),
        )
        p2 = parse_agent_patch(
            "helper", 0,
            json.dumps({"ops": [
                {"op": "obs", "key": "desk", "desc": "brown desk on right", "loc": "right"},
                {"op": "obs", "key": "chair", "desc": "black chair", "loc": "left"},
            ]}),
        )
        p3 = parse_agent_patch(
            "helper", 1,
            json.dumps({"ops": [
                {"op": "link", "a": "A-r0-0", "b": "H-r0-0", "rel": "same_as", "st": "verified"},
            ]}),
        )
        s1, _ = apply_patch_to_board(base, p1)
        s2, _ = apply_patch_to_board(base, p2)
        s3, _ = apply_patch_to_board(base, p3)
        states = [s1, s2, s3]

        ref = merge_crdt(merge_crdt(s1, s2), s3)
        # Idempotence
        self.assertEqual(ref.state_hash(), merge_crdt(ref, ref).state_hash())
        # Commutativity & Associativity across 30 random orders
        rng = random.Random(7)
        for _ in range(30):
            perm = list(states)
            rng.shuffle(perm)
            cur = perm[0]
            for s in perm[1:]:
                cur = merge_crdt(cur, s)
            self.assertEqual(ref.state_hash(), cur.state_hash())

    def test_monotonic_query_and_link_never_regress(self):
        b_old = CRDTBoard(scene_id="s2")
        b_old.add_or_update_query(Query("Q-1", "answerer", "helper", "See desk?", status="open"))
        lid = make_link_id("A-0", "H-0", "same_as")
        b_old.add_or_update_link(Link(lid, "A-0", "H-0", "same_as", status="proposed"))

        b_new = CRDTBoard(scene_id="s2")
        b_new.add_or_update_query(Query("Q-1", "answerer", "helper", "See desk?", status="resolved", answer="Yes"))
        b_new.add_or_update_link(Link(lid, "A-0", "H-0", "same_as", status="verified"))

        m1 = merge_crdt(b_old, b_new)
        m2 = merge_crdt(b_new, b_old)
        self.assertEqual(m1.state_hash(), m2.state_hash())
        self.assertEqual(m1.queries["Q-1"].status, "resolved")
        self.assertEqual(m1.links[lid].status, "verified")

    def test_retract_ownership_blocks_cross_agent_deletion(self):
        b = CRDTBoard(scene_id="s3")
        b.add_observation(Observation("A-r0-0", "answerer", "chair", "white chair", "front"))
        b.add_observation(Observation("H-r0-0", "helper", "chair", "black chair", "left"))

        bad_patch = parse_agent_patch("helper", 1, json.dumps({"ops": [{"op": "retract", "dots": ["A-r0-0", "H-r0-0"]}]}))
        nxt, stats = apply_patch_to_board(b, bad_patch)
        self.assertEqual(stats["blocked_cross_agent_retract"], 1)
        self.assertIn("A-r0-0", nxt.active_observations())
        self.assertNotIn("H-r0-0", nxt.active_observations())

    def test_lww_overwrites_and_diverges_on_reverse_order_while_crdt_is_invariant(self):
        p_a = parse_agent_patch("answerer", 0, json.dumps({"ops": [{"op": "obs", "key": "chair", "desc": "white chair"}]}))
        p_h = parse_agent_patch("helper", 0, json.dumps({"ops": [{"op": "obs", "key": "chair", "desc": "black chair"}]}))

        lww_fwd, _ = apply_patch_to_board(LWWBoard("s4"), p_a)
        lww_fwd, _ = apply_patch_to_board(lww_fwd, p_h)
        lww_rev, _ = apply_patch_to_board(LWWBoard("s4"), p_h)
        lww_rev, _ = apply_patch_to_board(lww_rev, p_a)
        self.assertNotEqual(lww_fwd.state_hash(), lww_rev.state_hash())
        self.assertEqual(len(lww_fwd.active_observations()), 1)  # one chair lost!

        c_a, _ = apply_patch_to_board(CRDTBoard("s4"), p_a)
        c_h, _ = apply_patch_to_board(CRDTBoard("s4"), p_h)
        c_fwd = merge_crdt(c_a, c_h)
        c_rev = merge_crdt(c_h, c_a)
        self.assertEqual(c_fwd.state_hash(), c_rev.state_hash())
        self.assertEqual(len(c_fwd.active_observations()), 2)  # both chairs preserved!

    def test_end_to_end_four_modes_mock(self):
        samples = build_mock_cosmic_samples()
        backend = MockBackend()
        for mode in ("single_view", "nl_dialogue", "board_lww", "board_crdt", "both_views"):
            res = [run_sample(backend, s, mode=mode) for s in samples]
            self.assertEqual(len(res), 2)
            if mode == "board_crdt":
                self.assertTrue(all(r["order_state_identical"] for r in res))
                self.assertTrue(all(not r["answer_flipped_on_reverse"] for r in res))
                self.assertTrue(all(r["correct"] for r in res))


if __name__ == "__main__":
    unittest.main()
