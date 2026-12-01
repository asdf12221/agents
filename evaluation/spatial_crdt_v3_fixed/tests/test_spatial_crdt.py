"""Unit tests for SpatialCRDT v3: provenance-tagged poses, abstention-safe audit, landmark matching, and OpenCV->SE2 math."""

from __future__ import annotations

import itertools
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from spatial_crdt.coordinator import SpatialCRDTCoordinator, extract_mcq_letter_strict
from spatial_crdt.crdt_state import (
    EntityObservation,
    FrameEdge,
    RelationFactor,
    SE2Transform,
    SpatialCRDTState,
    merge_states,
)
from spatial_crdt.datasets import build_synthetic_multiview_dataset, load_mario_jsonl
from spatial_crdt.evaluator import summarize_traces
from spatial_crdt.geo_tests import (
    run_geometric_unit_tests,
    test_frame_cycle_consistency,
    test_metric_and_depth_consistency,
    test_relational_consistency,
)
from spatial_crdt.landmark_matcher import match_entity_id_to_gt, match_shared_landmarks
from spatial_crdt.patches import apply_patch, parse_patch_text
from spatial_crdt.pose_estimator import (
    GTOraclePoseEstimator,
    NonePoseEstimator,
    opencv_extri_to_relative_se2,
)
from spatial_crdt.render_gt_bench import generate_rendered_gt_benchmark
from spatial_crdt.vlm_backend import MockSpatialBackend


class TestSpatialCRDTv3(unittest.TestCase):
    def test_aci_laws_with_provenance_and_landmarks(self) -> None:
        base = SpatialCRDTState(scene_id="s_v3", canonical_frame="agent_0")
        p0 = parse_patch_text(
            "agent_0",
            0,
            json.dumps(
                {
                    "view_summary": "Blue table ahead.",
                    "ops": [
                        {"op": "add_entity", "args": {"entity_id": "blue_table", "label": "blue table", "frame_id": "agent_0", "bearing_sector": "front", "depth_rank": 2}},
                    ],
                }
            ),
        )
        p1 = parse_patch_text(
            "agent_1",
            0,
            json.dumps(
                {
                    "view_summary": "Red cube left of table.",
                    "ops": [
                        {"op": "add_entity", "args": {"entity_id": "table_blue", "label": "blue table", "frame_id": "agent_1", "bearing_sector": "front_left", "depth_rank": 2}},
                        {"op": "add_entity", "args": {"entity_id": "red_cube", "label": "red cube", "frame_id": "agent_1", "bearing_sector": "left", "depth_rank": 1}},
                    ],
                }
            ),
        )
        pose_s = base.copy()
        pose_s.add_frame_edge(
            FrameEdge("vggt:a1->a0", "vggt_geometry", "agent_1", "agent_0", SE2Transform(3.0, 2.5, 90.0), 0.9, provenance="vggt_geometry")
        )
        s0, s1 = apply_patch(base, p0), apply_patch(base, p1)
        hashes = set()
        for perm in itertools.permutations([pose_s, s0, s1]):
            m = merge_states(merge_states(perm[0], perm[1]), perm[2])
            match_shared_landmarks(m)
            hashes.add(m.state_hash())
        self.assertEqual(len(hashes), 1)

    def test_disconnected_abstain_never_forces_yaw_repair(self) -> None:
        st = SpatialCRDTState(scene_id="s_abstain", canonical_frame="agent_0")
        st.add_entity_observation("blue_table", EntityObservation("d0", "agent_0", "agent_0", "blue table", bearing_sector="front", depth_rank=2))
        st.add_entity_observation("red_cube", EntityObservation("d1", "agent_1", "agent_1", "red cube", bearing_sector="left", depth_rank=1))
        # Unverified VLM guess must be ignored when verified_only=True
        st.add_frame_edge(FrameEdge("g0", "agent_1", "agent_1", "agent_0", SE2Transform(0.0, 0.0, -90.0), 0.95, provenance="vlm_guess"))

        rep = run_geometric_unit_tests(st, expected_agents=["agent_0", "agent_1"], verified_only=True)
        self.assertEqual(rep.status, "DISCONNECTED_ABSTAIN")
        self.assertFalse(rep.all_passed)
        self.assertFalse(rep.should_trigger_repair)
        self.assertEqual(len(rep.blind_spot_tasks), 0)

    def test_empty_state_still_insufficient_evidence(self) -> None:
        empty = SpatialCRDTState(scene_id="s_empty", canonical_frame="agent_0")
        rep = run_geometric_unit_tests(empty, expected_agents=["agent_0", "agent_1"], verified_only=True)
        self.assertEqual(rep.status, "INSUFFICIENT_EVIDENCE")
        self.assertTrue(rep.should_trigger_repair)

    def test_landmark_matcher_and_color_guard(self) -> None:
        st = SpatialCRDTState(scene_id="s_lm", canonical_frame="agent_0")
        st.add_entity_observation("red_cube", EntityObservation("d0", "agent_0", "agent_0", "red cube"))
        st.add_entity_observation("red_target_cube", EntityObservation("d1", "agent_1", "agent_1", "red box"))
        st.add_entity_observation("blue_cube", EntityObservation("d2", "agent_1", "agent_1", "blue cube"))
        match_shared_landmarks(st)

        # red_cube and red_target_cube linked, blue_cube NOT linked
        self.assertEqual(st.resolve_entity_id("red_cube"), st.resolve_entity_id("red_target_cube"))
        self.assertNotEqual(st.resolve_entity_id("red_cube"), st.resolve_entity_id("blue_cube"))

        # GT matcher finds red_target_cube cleanly
        cid = match_entity_id_to_gt("red_target_cube", st.canonical_entities())
        self.assertIsNotNone(cid)

    def test_opencv_extrinsics_to_relative_se2(self) -> None:
        # Camera 0 at origin facing +Z (identity)
        R0 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        t0 = [0, 0, 0]
        # Camera 1 at world (X=3.6, Y=0, Z=3.2) facing -X (yaw = +90 deg CCW in planar frame)
        # In OpenCV cam1 frame: +Z_cam1 = -X_world, +X_cam1 = +Z_world, +Y_cam1 = +Y_world
        # Rows of R1 (world->cam1) are cam1 basis vectors in world:
        R1 = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        C1 = [3.6, 0.0, 3.2]
        t1 = [-sum(R1[r][c] * C1[c] for c in range(3)) for r in range(3)]
        tf = opencv_extri_to_relative_se2(R0, t0, R1, t1)
        self.assertAlmostEqual(tf.tx, 3.6, places=2)
        self.assertAlmostEqual(tf.ty, 3.2, places=2)
        self.assertAlmostEqual(tf.yaw_deg, 90.0, places=1)

    def test_gt_oracle_upper_bound_and_entity_coverage(self) -> None:
        samples = build_synthetic_multiview_dataset(num_samples=10, seed=42)
        backend = MockSpatialBackend(inject_hallucination=True)

        # With GT Oracle poses, even crdt_raw gets 0 deg yaw MAE and 100% accuracy & coverage!
        coord_oracle = SpatialCRDTCoordinator(
            backend=backend,
            pose_estimator=GTOraclePoseEstimator(),
            schema_mode="continuous_xy",
            allow_vlm_pose_guess=False,
        )
        traces = [coord_oracle.run_sample(s, mode="spatial_crdt_full") for s in samples]
        summ = summarize_traces(traces)
        self.assertEqual(summ["strict_accuracy"], 1.0)
        self.assertEqual(summ["gt_yaw_mae_deg"], 0.0)
        self.assertEqual(summ["gt_entity_coverage"], 1.0)

        # With NonePoseEstimator (abstain), disconnected frames abstain cleanly without forced repair
        coord_none = SpatialCRDTCoordinator(
            backend=backend,
            pose_estimator=NonePoseEstimator(),
            schema_mode="discrete_bearing",
            allow_vlm_pose_guess=False,
        )
        traces_none = [coord_none.run_sample(s, mode="spatial_crdt_full") for s in samples]
        summ_none = summarize_traces(traces_none)
        self.assertEqual(summ_none["disconnected_abstain_rate"], 1.0)
        self.assertEqual(summ_none["avg_rounds"], 1.0)  # Zero wasted yaw-guess repair rounds!

    def test_rendered_gt_rgb_clean_close(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl_path = generate_rendered_gt_benchmark(tmpdir, num_scenes=2, seed=7)
            samples = load_mario_jsonl(str(jsonl_path), image_root=tmpdir, dataset_name="rendered_gt")
            self.assertEqual(len(samples), 2)
            for s in samples:
                for ag in s.agents:
                    with Image.open(ag.image_paths[0]) as img:
                        self.assertEqual(img.size, (512, 384))


if __name__ == "__main__":
    unittest.main()
