"""Regression & feature tests for SpatialCRDT v4 (Step-2), directly covering `protocol-probes.json`."""

from __future__ import annotations

import json
import unittest
from typing import Any, Dict, List, Optional, Sequence

from spatial_crdt.coordinator import SpatialCRDTCoordinator
from spatial_crdt.crdt_state import EntityObservation, RelationFactor, SpatialCRDTState
from spatial_crdt.datasets import AgentObservationInput, MultiAgentSpatialSample
from spatial_crdt.patches import (
    apply_patch,
    enforce_patch_boundaries,
    get_patch_json_schema,
    make_short_task_id,
    parse_patch_text,
    validate_patch_ops,
)
from spatial_crdt.pose_estimator import NonePoseEstimator
from spatial_crdt.vlm_backend import BaseVLMBackend


class _Step2ProbeBackend(BaseVLMBackend):
    def __init__(self) -> None:
        self.repair_prompts: List[str] = []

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
        role = meta.get("role")
        aid = meta.get("agent_id")
        if role == "patch_round0" and aid == "agent_0":
            return json.dumps(
                {
                    "s": "Storage box blocks green ball.",
                    "ops": [
                        {"o": "e", "id": "front_center_occluding_storage_box", "b": "F", "d": 1},
                        {"o": "r", "a": "front_center_occluding_storage_box", "p": "front", "b": "wall"},
                        {
                            "o": "q",
                            "occ": "front_center_occluding_storage_box",
                            "tgt": "rear_center_hidden_green_ball",
                            "ask": ["agent_1"],
                        },
                    ],
                }
            )
        if role == "patch_round0" and aid == "agent_1":
            return json.dumps(
                {
                    "s": "Side view, wall visible.",
                    "ops": [{"o": "e", "id": "wall", "b": "L", "d": 3}],
                }
            )
        if role == "patch_repair" and aid == "agent_1":
            self.repair_prompts.append(user_prompt)
            tid = make_short_task_id(
                "occ",
                "agent_0",
                "front_center_occluding_storage_box",
                "rear_center_hidden_green_ball",
            )
            # Agent 1 reports not_seen, ALSO tries to hallucinate the unseen ball, retract agent_0's dot,
            # retract a future dot, and close a bogus unassigned tid!
            return json.dumps(
                {
                    "s": "Cannot see green ball from side.",
                    "ops": [
                        {"o": "v", "tid": tid, "st": "not_seen", "ev": "occluded from side too"},
                        {"o": "e", "id": "rear_center_hidden_green_ball", "b": "R", "d": 4},
                        {"o": "x", "dots": ["agent_0:r0:op1", "agent_1:r9:op0"]},
                        {"o": "v", "tid": "occ_deadbeef", "st": "seen", "ev": "bogus"},
                    ],
                }
            )
        return json.dumps({"rationale": "ok", "answer": "A"})


class TestV4Step2Boundaries(unittest.TestCase):
    def test_long_occlusion_entity_names_round_trip_under_48_chars(self) -> None:
        tid = make_short_task_id(
            "occ",
            "agent_0",
            "front_center_occluding_storage_box",
            "rear_center_hidden_green_ball",
        )
        self.assertLessEqual(len(tid), 48)
        self.assertEqual(len(tid), 12)
        closure_raw = json.dumps({"s": "ok", "ops": [{"o": "v", "tid": tid, "st": "seen", "ev": "clear view"}]})
        patch = validate_patch_ops(parse_patch_text("agent_1", 1, closure_raw), "discrete_bearing", max_ops=6)
        self.assertEqual(len(patch.ops), 1)
        self.assertEqual(patch.ops[0].args["task_id"], tid)
        self.assertEqual(patch.ops[0].args["status"], "seen")

    def test_blocks_cross_agent_and_future_dot_retractions(self) -> None:
        st = SpatialCRDTState("s_probe", "agent_0")
        st.add_relation(RelationFactor("agent_0:r0:op0", "agent_0", "agent_0", "cup", "left_of", "desk"))
        raw = json.dumps({"s": "bad retract", "ops": [{"o": "x", "dots": ["agent_0:r0:op0", "agent_1:r2:op0"]}]})
        patch = validate_patch_ops(parse_patch_text("agent_1", 1, raw), "discrete_bearing", max_ops=6)
        filtered, stats = enforce_patch_boundaries(patch, st, allow_cross_agent_retract=False)
        self.assertEqual(stats["blocked_cross_agent_retractions"], 1)
        self.assertEqual(stats["blocked_inactive_retractions"], 1)
        self.assertEqual(len(filtered.ops), 0)

        # Apply filtered patch and confirm peer live relation stays alive & future dot is NOT tombstoned
        after = apply_patch(st, filtered)
        self.assertIn("agent_0:r0:op0", after.active_relations())
        self.assertNotIn("agent_1:r2:op0", after.relation_tombstones)

    def test_end_to_end_scoped_prompt_and_tristate_gating(self) -> None:
        sample = MultiAgentSpatialSample(
            sample_id="s_step2_e2e",
            dataset="unit",
            category="occlusion",
            question="Where is the hidden green ball?",
            options={"A": "Behind box", "B": "Left of box"},
            answer="A",
            agents=[
                AgentObservationInput("agent_0", image_paths=["a0.png"]),
                AgentObservationInput("agent_1", image_paths=["a1.png"]),
            ],
        )
        backend = _Step2ProbeBackend()
        coord = SpatialCRDTCoordinator(
            backend=backend,
            pose_estimator=NonePoseEstimator(),
            compact_patch=True,
            final_include_anchor_image=True,
            dispatch_occlusion_when_disconnected=True,
        )
        trace = coord.run_sample(sample, mode="spatial_crdt_full")

        # 1. Scoped repair prompt did NOT leak agent_0's relation dot!
        self.assertEqual(len(backend.repair_prompts), 1)
        self.assertNotIn("agent_0:r0:op1", backend.repair_prompts[0])

        # 2. Unauthorized cross-agent retraction, future dot, and bogus tid closure were all blocked!
        self.assertEqual(trace.blocked_cross_agent_retractions, 1)
        self.assertEqual(trace.blocked_inactive_retractions, 1)
        self.assertEqual(trace.blocked_unassigned_task_closures, 1)
        self.assertEqual(trace.retracted_relation_dots_count, 0)

        # 3. Tri-state st="not_seen" gated out the hallucinated green ball entity!
        self.assertEqual(trace.occlusion_not_seen_or_uncertain, 1)
        self.assertEqual(trace.gated_out_guess_ops, 1)
        self.assertNotIn("rear_center_hidden_green_ball': {'labels'", trace.scene_code)
        self.assertIn("st=not_seen", trace.scene_code)


if __name__ == "__main__":
    unittest.main()
