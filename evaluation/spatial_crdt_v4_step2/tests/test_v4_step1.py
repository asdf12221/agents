"""Unit tests for SpatialCRDT v4 (Step-1): dot retraction, decoupled occlusion dispatch, anchor image, compact schema."""

from __future__ import annotations

import json
import unittest
from typing import Any, Dict, List, Optional, Sequence

from spatial_crdt.coordinator import SpatialCRDTCoordinator
from spatial_crdt.crdt_state import RelationFactor, SpatialCRDTState
from spatial_crdt.datasets import AgentObservationInput, MultiAgentSpatialSample
from spatial_crdt.geo_tests import run_geometric_unit_tests
from spatial_crdt.patches import apply_patch, get_patch_json_schema, make_short_task_id, parse_patch_text, validate_patch_ops
from spatial_crdt.pose_estimator import NonePoseEstimator
from spatial_crdt.vlm_backend import BaseVLMBackend


class _RecordingBackend(BaseVLMBackend):
    """Test backend that records prompts/images and exercises compact retraction & occlusion queries."""

    def __init__(self, mode_case: str) -> None:
        self.mode_case = mode_case
        self.calls: List[Dict[str, Any]] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: Sequence[str] = (),
        temperature: float = 0.0,
        max_tokens: int = 512,
        json_schema: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        meta = metadata or {}
        self.calls.append(
            {
                "role": meta.get("role"),
                "agent_id": meta.get("agent_id"),
                "image_paths": list(image_paths),
                "user_prompt": user_prompt,
            }
        )
        role = meta.get("role")
        aid = meta.get("agent_id")

        if self.mode_case == "retract_conflict":
            if role == "patch_round0" and aid == "agent_0":
                return json.dumps(
                    {
                        "s": "Cup and desk visible.",
                        "ops": [
                            {"o": "e", "id": "cup", "b": "F", "d": 1},
                            {"o": "e", "id": "desk", "b": "F", "d": 2},
                            {"o": "r", "a": "cup", "p": "left", "b": "desk"},
                            {"o": "r", "a": "cup", "p": "right", "b": "desk"},
                        ],
                    }
                )
            if role == "patch_round0" and aid == "agent_1":
                return json.dumps(
                    {
                        "s": "Side view of desk.",
                        "ops": [{"o": "e", "id": "desk", "b": "FL", "d": 2}],
                    }
                )
            if role == "patch_repair" and aid == "agent_0":
                # Verify conflicting dot IDs are exposed in the repair prompt!
                assert "agent_0:r0:op2" in user_prompt and "agent_0:r0:op3" in user_prompt
                return json.dumps(
                    {
                        "s": "Cup is strictly left of desk.",
                        "ops": [
                            {"o": "r", "a": "cup", "p": "left", "b": "desk", "rep": ["agent_0:r0:op3"]},
                        ],
                    }
                )
            return json.dumps({"rationale": "Cup is left of desk.", "answer": "A"})

        if self.mode_case == "occlusion_disconnected":
            if role == "patch_round0" and aid == "agent_0":
                return json.dumps(
                    {
                        "s": "Box blocks chair.",
                        "ops": [
                            {"o": "e", "id": "box", "b": "F", "d": 1},
                            {"o": "q", "occ": "box", "tgt": "red_chair", "ask": ["agent_1"]},
                        ],
                    }
                )
            if role == "patch_round0" and aid == "agent_1":
                return json.dumps(
                    {
                        "s": "Side view of room.",
                        "ops": [{"o": "e", "id": "box", "b": "R", "d": 2}],
                    }
                )
            if role == "patch_repair" and aid == "agent_1":
                return json.dumps(
                    {
                        "s": "Red chair is behind box.",
                        "ops": [
                            {"o": "e", "id": "red_chair", "b": "F", "d": 2},
                            {"o": "v", "tid": make_short_task_id("occ", "agent_0", "box", "red_chair"), "st": "seen", "ev": "chair visible behind box"},
                        ],
                    }
                )
            return json.dumps({"rationale": "Peer confirmed red chair.", "answer": "B"})

        return json.dumps({"rationale": "ok", "answer": "A"})


class TestV4Step1Upgrades(unittest.TestCase):
    def test_compact_schema_is_under_budget_and_parses_canonically(self) -> None:
        schema = get_patch_json_schema("discrete_bearing", allow_vlm_pose=False, compact=True)
        self.assertEqual(schema["schema"]["properties"]["ops"]["maxItems"], 6)
        raw = json.dumps(
            {
                "s": "Blue table center, red cube left.",
                "ops": [
                    {"o": "e", "id": "blue_table", "b": "F", "d": 2},
                    {"o": "e", "id": "red_cube", "b": "FL", "d": 1},
                    {"o": "r", "a": "red_cube", "p": "left", "b": "blue_table"},
                ],
            }
        )
        patch = validate_patch_ops(parse_patch_text("agent_0", 0, raw), "discrete_bearing", max_ops=6)
        self.assertTrue(patch.is_compact)
        self.assertEqual(len(patch.ops), 3)
        self.assertEqual(patch.ops[0].op, "add_entity")
        self.assertEqual(patch.ops[0].args["bearing_sector"], "front")
        self.assertEqual(patch.ops[2].args["predicate"], "left_of")
        # 2 agents * ~55 tokens < 200 tokens/question!
        self.assertLess(patch.estimated_tokens() * 2, 160)

    def test_snapshot_exposes_dot_and_repair_actually_retracts_conflict(self) -> None:
        sample = MultiAgentSpatialSample(
            sample_id="s_retract",
            dataset="unit",
            category="conflict",
            question="Where is the cup?",
            options={"A": "Left of desk", "B": "Right of desk"},
            answer="A",
            agents=[
                AgentObservationInput("agent_0", image_paths=["a0.png"]),
                AgentObservationInput("agent_1", image_paths=["a1.png"]),
            ],
        )
        backend = _RecordingBackend("retract_conflict")
        coord = SpatialCRDTCoordinator(
            backend=backend,
            pose_estimator=NonePoseEstimator(),
            compact_patch=True,
            final_include_anchor_image=True,
        )
        trace = coord.run_sample(sample, mode="spatial_crdt_full")
        # Round-0 had 1 conflict; Round-1 retracted agent_0:r0:op3 -> 0 violations!
        self.assertGreaterEqual(trace.num_geo_violations_round0, 1)
        self.assertEqual(trace.num_geo_violations_final, 0)
        self.assertEqual(trace.retracted_relation_dots_count, 1)
        self.assertIn("'dot': 'agent_0:r0:op2'", trace.scene_code)
        # Final verifier received Agent 0's private image (0 peer images)
        final_calls = [c for c in backend.calls if c["role"] == "final_answer"]
        self.assertEqual(final_calls[0]["image_paths"], ["a0.png"])

    def test_occlusion_query_dispatches_even_when_disconnected(self) -> None:
        sample = MultiAgentSpatialSample(
            sample_id="s_occ",
            dataset="unit",
            category="occlusion",
            question="Where is the red chair?",
            options={"A": "Front", "B": "Behind box"},
            answer="B",
            agents=[
                AgentObservationInput("agent_0", image_paths=["a0.png"]),
                AgentObservationInput("agent_1", image_paths=["a1.png"]),
            ],
        )
        backend = _RecordingBackend("occlusion_disconnected")
        coord = SpatialCRDTCoordinator(
            backend=backend,
            pose_estimator=NonePoseEstimator(),
            compact_patch=True,
            dispatch_occlusion_when_disconnected=True,
        )
        trace = coord.run_sample(sample, mode="spatial_crdt_full")
        self.assertEqual(trace.audit_status_round0, "DISCONNECTED_ABSTAIN")
        self.assertEqual(trace.occlusion_queries_dispatched, 1)
        self.assertEqual(trace.rounds_used, 2)
        self.assertIn("'red_chair'", trace.scene_code)


if __name__ == "__main__":
    unittest.main()
