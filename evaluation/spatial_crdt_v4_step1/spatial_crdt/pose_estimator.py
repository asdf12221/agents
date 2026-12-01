"""Pluggable Geometric Pose Estimators for SpatialCRDT v3 (None, GT-Oracle, VGGT-1B, and Pose Cache).

Decouples camera pose estimation from VLM self-reporting (which showed 90 deg MAE in v2):
  - `none`: Emits zero guessed transforms; frames remain explicitly disconnected (DISCONNECTED_ABSTAIN).
  - `gt_oracle`: Uses exact ground-truth extrinsics from `sample.scene_gt["gt_camera_poses"]` to measure upper bound.
  - `vggt`: Runs `facebook/VGGT-1B` (CVPR 2025 Best Paper) on multi-agent RGB images to estimate
            3D camera extrinsics, converts to planar SE(2) relative to `canonical_frame`, and abstains
            when estimates are invalid or below confidence threshold.
  - Supports JSON pose caching (`--pose-cache`) so VGGT runs once per dataset and is reused across all modes.
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .crdt_state import FrameEdge, SE2Transform, normalize_angle_deg
from .datasets import MultiAgentSpatialSample


def opencv_extri_to_relative_se2(
    R_ref: Sequence[Sequence[float]],
    t_ref: Sequence[float],
    R_k: Sequence[Sequence[float]],
    t_k: Sequence[float],
) -> SE2Transform:
    """Convert two OpenCV world-to-camera extrinsics [R|t] (+X right, +Y down, +Z forward)
    into planar SE(2) transform T_{k -> ref} in SpatialCRDT convention (+x right, +y forward, CCW yaw).
    """
    # Camera centers in world: C = -R^T @ t
    def mat_T(M: Sequence[Sequence[float]]) -> List[List[float]]:
        return [[float(M[r][c]) for r in range(3)] for c in range(3)]

    def mat_vec(M: Sequence[Sequence[float]], v: Sequence[float]) -> List[float]:
        return [sum(float(M[r][c]) * float(v[c]) for c in range(3)) for r in range(3)]

    def mat_mul(A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]) -> List[List[float]]:
        return [
            [sum(float(A[r][m]) * float(B[m][c]) for m in range(3)) for c in range(3)]
            for r in range(3)
        ]

    R_ref_T = mat_T(R_ref)
    R_k_T = mat_T(R_k)
    C_ref = [-x for x in mat_vec(R_ref_T, t_ref)]
    C_k = [-x for x in mat_vec(R_k_T, t_k)]

    # Relative translation of camera k expressed in camera ref frame
    dC = [C_k[i] - C_ref[i] for i in range(3)]
    t_rel = mat_vec(R_ref, dC)  # OpenCV ref frame: (X_right, Y_down, Z_forward)
    tx = round(float(t_rel[0]), 4)
    ty = round(float(t_rel[2]), 4)

    # Relative rotation R_{k->ref} = R_ref @ R_k^T; project k's forward axis [0,0,1] into ref (X, Z)
    R_rel = mat_mul(R_ref, R_k_T)
    fwd_x = float(R_rel[0][2])
    fwd_z = float(R_rel[2][2])
    # In SpatialCRDT: +x=right, +y=forward; rotating forward (0, 1) by +90 deg CCW gives (-1, 0) (facing left)
    yaw_deg = normalize_angle_deg(math.degrees(math.atan2(-fwd_x, fwd_z)))
    return SE2Transform(tx=tx, ty=ty, yaw_deg=yaw_deg)


class BasePoseEstimator(ABC):
    """Abstract interface returning verified FrameEdges for a multi-agent sample."""

    source_name: str = "none"

    @abstractmethod
    def estimate_edges(self, sample: MultiAgentSpatialSample) -> List[FrameEdge]:
        """Return verified relative FrameEdges (or empty list to abstain / keep disconnected)."""


class NonePoseEstimator(BasePoseEstimator):
    """Abstention baseline: emits no geometric poses; frames remain disconnected unless verified."""

    source_name = "none"

    def estimate_edges(self, sample: MultiAgentSpatialSample) -> List[FrameEdge]:
        return []


class GTOraclePoseEstimator(BasePoseEstimator):
    """Upper-bound oracle using exact ground-truth extrinsics from `sample.scene_gt["gt_camera_poses"]`."""

    source_name = "gt_oracle"

    def estimate_edges(self, sample: MultiAgentSpatialSample) -> List[FrameEdge]:
        if not sample.scene_gt or not sample.agents:
            return []
        gt_poses = sample.scene_gt.get("gt_camera_poses") or {}
        canon = sample.agents[0].agent_id
        if canon not in gt_poses:
            return []

        ref_p = gt_poses[canon]
        T_ref_to_world = SE2Transform(
            tx=float(ref_p.get("tx", 0.0)),
            ty=float(ref_p.get("ty", 0.0)),
            yaw_deg=float(ref_p.get("yaw_deg", 0.0)),
        )
        T_world_to_ref = T_ref_to_world.inverse()

        edges: List[FrameEdge] = []
        for ag in sample.agents[1:]:
            if ag.agent_id not in gt_poses:
                continue
            p = gt_poses[ag.agent_id]
            T_k_to_world = SE2Transform(
                tx=float(p.get("tx", 0.0)),
                ty=float(p.get("ty", 0.0)),
                yaw_deg=float(p.get("yaw_deg", 0.0)),
            )
            T_k_to_ref = T_world_to_ref.compose(T_k_to_world)
            edges.append(
                FrameEdge(
                    dot=f"pose_oracle:{ag.agent_id}->{canon}",
                    agent_id="pose_oracle",
                    src_frame=ag.agent_id,
                    dst_frame=canon,
                    transform=T_k_to_ref,
                    confidence=1.0,
                    provenance="gt_oracle",
                )
            )
        return edges


class CachedPoseEstimator(BasePoseEstimator):
    """Wraps any PoseEstimator with a persistent JSON cache keyed by `sample_id`."""

    def __init__(self, inner: BasePoseEstimator, cache_path: str) -> None:
        self.inner = inner
        self.source_name = inner.source_name
        self.cache_path = Path(cache_path)
        self._cache: Dict[str, List[Dict[str, Any]]] = {}
        if self.cache_path.exists():
            self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))

    def estimate_edges(self, sample: MultiAgentSpatialSample) -> List[FrameEdge]:
        if sample.sample_id in self._cache:
            return [FrameEdge.from_dict(d) for d in self._cache[sample.sample_id]]
        edges = self.inner.estimate_edges(sample)
        self._cache[sample.sample_id] = [e.to_dict() for e in edges]
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache, indent=2), encoding="utf-8")
        return edges


class VGGTPoseEstimator(BasePoseEstimator):
    """Estimates relative camera SE(2) poses via `facebook/VGGT-1B` (CVPR 2025 Best Paper).

    Requires:
      git clone https://github.com/facebookresearch/vggt.git && pip install -e vggt
    """

    source_name = "vggt_geometry"

    def __init__(
        self,
        checkpoint: str = "facebook/VGGT-1B",
        device: str = "cuda:0",
        min_confidence: float = 0.55,
    ) -> None:
        import torch
        from vggt.models.vggt import VGGT

        self.device = device
        self.min_confidence = min_confidence
        self.dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        self.model = VGGT.from_pretrained(checkpoint).to(device)
        self.model.eval()

    def estimate_edges(self, sample: MultiAgentSpatialSample) -> List[FrameEdge]:
        import torch
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        # Collect first representative RGB view per agent
        agent_ids: List[str] = []
        image_paths: List[str] = []
        for ag in sample.agents:
            if ag.image_paths:
                agent_ids.append(ag.agent_id)
                image_paths.append(ag.image_paths[0])

        if len(image_paths) < 2:
            return []

        images = load_and_preprocess_images(image_paths).to(self.device)
        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=self.dtype):
                preds = self.model(images)
                pose_enc = preds["pose_enc"]
                extrinsic, _ = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])

        # extrinsic shape: (1, N, 3, 4)
        ext_np = extrinsic[0].float().cpu().numpy()
        if any(math.isnan(float(x)) or math.isinf(float(x)) for x in ext_np.flatten()):
            return []

        canon = agent_ids[0]
        R0 = ext_np[0, :, :3]
        t0 = ext_np[0, :, 3]
        edges: List[FrameEdge] = []

        for idx in range(1, len(agent_ids)):
            aid = agent_ids[idx]
            Rk = ext_np[idx, :, :3]
            tk = ext_np[idx, :, 3]
            tf = opencv_extri_to_relative_se2(R0, t0, Rk, tk)
            # Confidence heuristic from VGGT point/depth confidence if present
            conf = 0.85
            if "depth_conf" in preds:
                try:
                    dc = float(preds["depth_conf"][0, idx].float().mean().item())
                    conf = max(0.1, min(0.99, dc / (1.0 + dc)))
                except Exception:
                    conf = 0.85
            if conf < self.min_confidence:
                # Abstain rather than injecting low-confidence pose
                continue
            edges.append(
                FrameEdge(
                    dot=f"vggt:{aid}->{canon}",
                    agent_id="vggt_geometry",
                    src_frame=aid,
                    dst_frame=canon,
                    transform=tf,
                    confidence=round(conf, 4),
                    provenance="vggt_geometry",
                )
            )
        return edges
