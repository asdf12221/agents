"""Multi-agent spatial reasoning dataset adapters (Synthetic, Rendered-GT, MaRiO, VSI-Bench Multi-View)."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class AgentObservationInput:
    """Private egocentric observation assigned to a single agent."""

    agent_id: str
    image_paths: List[str] = field(default_factory=list)
    description: str = ""


@dataclass
class MultiAgentSpatialSample:
    """Unified evaluation sample across Synthetic, Rendered-GT, MaRiO, CoopSR, and VSI-Bench Multi-View."""

    sample_id: str
    dataset: str
    category: str
    question: str
    options: Dict[str, str]
    answer: str
    agents: List[AgentObservationInput]
    scene_gt: Optional[Dict[str, Any]] = None


def _world_to_local(
    wx: float,
    wy: float,
    cam_x: float,
    cam_y: float,
    cam_yaw_deg: float,
) -> Tuple[float, float]:
    dx, dy = wx - cam_x, wy - cam_y
    rad = math.radians(-cam_yaw_deg)
    lx = math.cos(rad) * dx - math.sin(rad) * dy
    ly = math.sin(rad) * dx + math.cos(rad) * dy
    return (round(lx, 4), round(ly, 4))


def build_synthetic_multiview_dataset(
    num_samples: int = 30,
    seed: int = 42,
) -> List[MultiAgentSpatialSample]:
    """Build controllable 2-agent & 3-agent geometric scenes with occlusion and overconfident yaw conflicts."""
    rng = random.Random(seed)
    samples: List[MultiAgentSpatialSample] = []

    rel_options = {
        "A": "left_of",
        "B": "right_of",
        "C": "in_front_of",
        "D": "behind",
    }
    rel_to_opt = {v: k for k, v in rel_options.items()}
    rel_text = {
        "left_of": "To the left of the anchor table",
        "right_of": "To the right of the anchor table",
        "in_front_of": "In front of the anchor table",
        "behind": "Behind the anchor table",
    }

    for idx in range(num_samples):
        n_agents = 3 if idx % 2 == 1 else 2
        true_rel = rng.choice(["left_of", "right_of", "in_front_of", "behind"])
        gt_opt = rel_to_opt[true_rel]
        distractor_rel = {
            "left_of": "right_of",
            "right_of": "left_of",
            "in_front_of": "behind",
            "behind": "in_front_of",
        }[true_rel]
        distractor_opt = rel_to_opt[distractor_rel]

        anchor_xy = (0.0, 2.5)
        occluder_xy = (0.0, 1.4)
        offset_map = {
            "left_of": (-1.8, 0.0),
            "right_of": (1.8, 0.0),
            "in_front_of": (0.0, 1.8),
            "behind": (0.0, -1.8),
        }
        ox, oy = offset_map[true_rel]
        target_xy = (round(anchor_xy[0] + ox, 3), round(anchor_xy[1] + oy, 3))

        pose_a1 = (3.0, 2.5, 90.0)
        pose_a2 = (0.0, 5.5, 180.0)

        a1_anchor = _world_to_local(*anchor_xy, *pose_a1)
        a1_target = _world_to_local(*target_xy, *pose_a1)
        a2_anchor = _world_to_local(*anchor_xy, *pose_a2)
        a2_target = _world_to_local(*target_xy, *pose_a2)

        a0_ops = [
            {
                "op": "add_entity",
                "args": {"entity_id": "anchor_table", "label": "table", "frame_id": "agent_0", "position_xy": list(anchor_xy), "confidence": 0.95},
            },
            {
                "op": "add_entity",
                "args": {"entity_id": "occluder_box", "label": "box", "frame_id": "agent_0", "position_xy": list(occluder_xy), "confidence": 0.9},
            },
            {
                "op": "assert_relation",
                "args": {"subject_id": "occluder_box", "predicate": "occludes", "object_id": "target_chair", "frame_id": "agent_0", "confidence": 0.9},
            },
            {
                "op": "assert_frame_transform",
                "args": {"src_frame": "agent_0", "dst_frame": "agent_1", "tx": -2.5, "ty": 3.0, "yaw_deg": -90.0, "confidence": 0.72},
            },
        ]

        a1_clean_ops = [
            {
                "op": "assert_frame_transform",
                "args": {"src_frame": "agent_1", "dst_frame": "agent_0", "tx": pose_a1[0], "ty": pose_a1[1], "yaw_deg": pose_a1[2], "confidence": 0.9},
            },
            {
                "op": "add_entity",
                "args": {"entity_id": "anchor_table", "label": "table", "frame_id": "agent_1", "position_xy": list(a1_anchor), "confidence": 0.9},
            },
            {
                "op": "add_entity",
                "args": {"entity_id": "target_chair", "label": "chair", "frame_id": "agent_1", "position_xy": list(a1_target), "confidence": 0.95},
            },
        ]

        has_conflict = (idx % 2 == 0)
        a1_corrupted_ops = None
        a1_repair_ops: List[Dict[str, Any]] = []
        if has_conflict:
            a1_corrupted_ops = [
                {
                    "op": "assert_frame_transform",
                    "args": {"src_frame": "agent_1", "dst_frame": "agent_0", "tx": pose_a1[0], "ty": pose_a1[1], "yaw_deg": -90.0, "confidence": 0.92},
                },
                {
                    "op": "add_entity",
                    "args": {"entity_id": "anchor_table", "label": "table", "frame_id": "agent_1", "position_xy": list(a1_anchor), "confidence": 0.9},
                },
                {
                    "op": "add_entity",
                    "args": {"entity_id": "target_chair", "label": "chair", "frame_id": "agent_1", "position_xy": list(a1_target), "confidence": 0.95},
                },
            ]
            a1_repair_ops = [
                {
                    "op": "assert_frame_transform",
                    "args": {
                        "src_frame": "agent_1",
                        "dst_frame": "agent_0",
                        "tx": pose_a1[0],
                        "ty": pose_a1[1],
                        "yaw_deg": pose_a1[2],
                        "confidence": 0.98,
                        "supersedes_dots": ["agent_1:r0:op0"],
                    },
                },
                {
                    "op": "resolve_blind_spot",
                    "args": {"task_id": "cycle2:agent_0:agent_1"},
                },
            ]

        agent_round0_ops: Dict[str, List[Dict[str, Any]]] = {
            "agent_0": a0_ops,
            "agent_1": a1_clean_ops,
        }
        agents = [
            AgentObservationInput(agent_id="agent_0", description="Front camera at origin facing +y; box occludes chair."),
            AgentObservationInput(agent_id="agent_1", description="Side camera at (3.0, 2.5) yaw=+90deg; sees table and chair."),
        ]
        gt_camera_poses: Dict[str, Dict[str, float]] = {
            "agent_0": {"tx": 0.0, "ty": 0.0, "yaw_deg": 0.0},
            "agent_1": {"tx": pose_a1[0], "ty": pose_a1[1], "yaw_deg": pose_a1[2]},
        }

        if n_agents == 3:
            agent_round0_ops["agent_2"] = [
                {
                    "op": "assert_frame_transform",
                    "args": {"src_frame": "agent_2", "dst_frame": "agent_0", "tx": pose_a2[0], "ty": pose_a2[1], "yaw_deg": pose_a2[2], "confidence": 0.9},
                },
                {
                    "op": "add_entity",
                    "args": {"entity_id": "anchor_table", "label": "table", "frame_id": "agent_2", "position_xy": list(a2_anchor), "confidence": 0.9},
                },
                {
                    "op": "add_entity",
                    "args": {"entity_id": "target_chair", "label": "chair", "frame_id": "agent_2", "position_xy": list(a2_target), "confidence": 0.9},
                },
            ]
            agents.append(
                AgentObservationInput(agent_id="agent_2", description="Opposite camera at (0.0, 5.5) yaw=180deg; sees table and chair.")
            )
            gt_camera_poses["agent_2"] = {"tx": pose_a2[0], "ty": pose_a2[1], "yaw_deg": pose_a2[2]}

        samples.append(
            MultiAgentSpatialSample(
                sample_id=f"synth_{idx:03d}",
                dataset="synthetic_multiview",
                category="occlusion_and_relative_pos" if has_conflict else "clean_multi_view",
                question="From agent_0's perspective, where is the target chair relative to the anchor table?",
                options={k: rel_text[v] for k, v in rel_options.items()},
                answer=gt_opt,
                agents=agents,
                scene_gt={
                    "gt_answer": gt_opt,
                    "distractor_answer": distractor_opt,
                    "single_view_answer": distractor_opt,
                    "has_conflict": has_conflict,
                    "gt_camera_poses": gt_camera_poses,
                    "gt_entity_xy": {
                        "anchor_table": list(anchor_xy),
                        "occluder_box": list(occluder_xy),
                        "target_chair": list(target_xy),
                    },
                    "agent_round0_ops": agent_round0_ops,
                    "corrupted_round0_ops": {"agent_1": a1_corrupted_ops} if a1_corrupted_ops else {},
                    "agent_repair_ops": {"agent_1": a1_repair_ops} if a1_repair_ops else {},
                    "geometric_query": {
                        "subject": "target_chair",
                        "object": "anchor_table",
                        "relation_to_option": rel_to_opt,
                    },
                },
            )
        )

    return samples


def load_mario_jsonl(
    jsonl_path: str,
    image_root: Optional[str] = None,
    limit: Optional[int] = None,
    dataset_name: str = "mario",
) -> List[MultiAgentSpatialSample]:
    """Load MaRiO or Rendered-GT JSON/JSONL benchmark samples (preserving optional scene_gt)."""
    path = Path(jsonl_path)
    root = Path(image_root) if image_root else path.parent
    raw_text = path.read_text(encoding="utf-8").strip()
    if raw_text.startswith("["):
        records = json.loads(raw_text)
    else:
        records = [json.loads(line) for line in raw_text.splitlines() if line.strip()]

    samples: List[MultiAgentSpatialSample] = []
    for i, rec in enumerate(records):
        if limit is not None and len(samples) >= limit:
            break
        raw_opts = rec.get("options") or rec.get("choices") or {}
        if isinstance(raw_opts, list):
            letters = ["A", "B", "C", "D", "E", "F"]
            options = {letters[j]: str(v) for j, v in enumerate(raw_opts)}
        else:
            options = {str(k).upper(): str(v) for k, v in raw_opts.items()}

        raw_imgs = rec.get("images") or rec.get("views") or rec.get("image_paths") or []
        agents: List[AgentObservationInput] = []
        for a_idx, img_item in enumerate(raw_imgs):
            if isinstance(img_item, list):
                paths = [str((root / p).resolve()) if not Path(p).is_absolute() else p for p in img_item]
            else:
                p_str = str(img_item)
                paths = [str((root / p_str).resolve()) if not Path(p_str).is_absolute() else p_str]
            agents.append(AgentObservationInput(agent_id=f"agent_{a_idx}", image_paths=paths))

        samples.append(
            MultiAgentSpatialSample(
                sample_id=str(rec.get("id") or rec.get("sample_id") or f"{dataset_name}_{i:04d}"),
                dataset=dataset_name,
                category=str(rec.get("category") or rec.get("task") or "general"),
                question=str(rec["question"]),
                options=options,
                answer=str(rec["answer"]).strip().upper()[0],
                agents=agents,
                scene_gt=rec.get("scene_gt"),
            )
        )
    return samples


def load_vsibench_multiview_jsonl(
    jsonl_path: str,
    frames_root: Optional[str] = None,
    num_agents: int = 2,
    limit: Optional[int] = None,
) -> List[MultiAgentSpatialSample]:
    base = load_mario_jsonl(jsonl_path, image_root=frames_root, limit=limit, dataset_name="vsibench_multiview")
    out: List[MultiAgentSpatialSample] = []
    for s in base:
        all_imgs = [p for ag in s.agents for p in ag.image_paths]
        chunk = max(1, (len(all_imgs) + num_agents - 1) // num_agents)
        new_agents = []
        for a_idx in range(num_agents):
            sub_imgs = all_imgs[a_idx * chunk : (a_idx + 1) * chunk]
            if sub_imgs:
                new_agents.append(AgentObservationInput(agent_id=f"agent_{a_idx}", image_paths=sub_imgs))
        out.append(
            MultiAgentSpatialSample(
                sample_id=s.sample_id,
                dataset="vsibench_multiview",
                category=s.category,
                question=s.question,
                options=s.options,
                answer=s.answer,
                agents=new_agents,
                scene_gt=s.scene_gt,
            )
        )
    return out
