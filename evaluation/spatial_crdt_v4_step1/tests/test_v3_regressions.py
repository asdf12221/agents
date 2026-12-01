import itertools
import json
import unittest

from spatial_crdt.coordinator import compute_gt_geometry_errors, extract_mcq_letter_strict
from spatial_crdt.crdt_state import EntityObservation, FrameEdge, RelationFactor, SE2Transform, SpatialCRDTState, merge_states
from spatial_crdt.geo_tests import run_geometric_unit_tests
from spatial_crdt.landmark_matcher import match_gt_entities, match_shared_landmarks
from spatial_crdt.patches import parse_patch_text, validate_patch_ops


class TestV3Regressions(unittest.TestCase):
    def test_patch_validation_and_frame_ownership(self):
        ops = [
            ("assert_frame_transform", dict(src_frame="p", dst_frame="r", tx=0, ty=0, yaw_deg=0)),
            ("add_entity", dict(entity_id="cup", frame_id="r", bearing_sector="front", depth_rank=2)),
            ("add_entity", dict(entity_id="desk", frame_id="p", bearing_sector="bogus", depth_rank=2)),
        ]
        patch = parse_patch_text("p", 0, json.dumps(dict(ops=[dict(op=k, args=v) for k, v in ops])))
        typed = validate_patch_ops(patch, "discrete_bearing")
        self.assertEqual([(op.op, op.args["frame_id"]) for op in typed.ops], [("add_entity", "p")])
        self.assertIsNone(extract_mcq_letter_strict('{"answer":"behind"}'))

    def test_relative_yaw_and_local_bearing(self):
        st = SpatialCRDTState("s", "r")
        st.add_frame_edge(FrameEdge("pose", "tool", "p", "r", SE2Transform(3, 2, 90), provenance="gt_oracle"))
        st.add_entity_observation("peer_only", EntityObservation("d", "p", "p", "peer", bearing_sector="left", depth_rank=2))
        self.assertNotIn("peer_only", st.canonical_entity_bearings())
        st.add_entity_observation("red_cube", EntityObservation("c", "r", "r", "red cube", position_xy=(0, 2)))
        errors = compute_gt_geometry_errors(st, dict(gt_camera_poses={
            "r": dict(tx=2, ty=1, yaw_deg=90), "p": dict(tx=0, ty=4, yaw_deg=180)
        }, gt_entity_xy={"red_cube": [0, 1]}))
        self.assertAlmostEqual(errors["xy_rmse_m"], 0.0)
        self.assertAlmostEqual(errors["yaw_mae_deg"], 0.0)

    def test_disconnected_peer_can_have_local_conflict(self):
        st = SpatialCRDTState("s", "r")
        st.add_relation(RelationFactor("a", "p", "p", "cup", "left_of", "desk"))
        st.add_relation(RelationFactor("b", "p", "p", "cup", "right_of", "desk"))
        report = run_geometric_unit_tests(st, expected_agents=("r", "p"))
        self.assertTrue(report.is_disconnected_abstain)
        self.assertEqual(report.status, "FAILED_CONFLICT")
        self.assertTrue(report.should_trigger_repair)

    def test_ambiguous_landmarks_are_not_aliased(self):
        st = SpatialCRDTState("s", "r")
        for eid, peer in (("red_cube_1", "r"), ("red_cube_2", "r"), ("red_cube_other", "p")):
            st.add_entity_observation(eid, EntityObservation(eid, peer, peer, "red cube"))
        self.assertEqual(match_shared_landmarks(st), [])
        self.assertEqual(match_gt_entities(["red_cube_a", "red_cube_b"], {
            "red_cube_1": st.entities["red_cube_1"].active_observations
        }), {})

    def test_colliding_dots_converge_and_reject_other_scene(self):
        states = [SpatialCRDTState("s", "r") for _ in range(3)]
        for st, pred in zip(states, ("left_of", "behind", "right_of")):
            st.add_relation(RelationFactor("collision", "p", "p", "cup", pred, "desk"))
        self.assertEqual(len({merge_states(merge_states(a,b), c).state_hash() for a,b,c in itertools.permutations(states)}), 1)
        with self.assertRaises(ValueError):
            merge_states(states[0], SpatialCRDTState("different", "r"))
