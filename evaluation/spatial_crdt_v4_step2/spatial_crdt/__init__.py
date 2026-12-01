"""SpatialCRDT: CRDT-backed executable 3D scene state for multi-agent spatial reasoning."""

from .crdt_state import (
    BlindSpotTask,
    EntityNode,
    FrameEdge,
    RelationFactor,
    SE2Transform,
    SpatialCRDTState,
    merge_states,
)
from .geo_tests import (
    GeometricAuditReport,
    GeometricTestResult,
    run_geometric_unit_tests,
)
from .patches import SpatialPatch, apply_patch, parse_patch_text

__all__ = [
    "BlindSpotTask",
    "EntityNode",
    "FrameEdge",
    "RelationFactor",
    "SE2Transform",
    "SpatialCRDTState",
    "merge_states",
    "GeometricAuditReport",
    "GeometricTestResult",
    "run_geometric_unit_tests",
    "SpatialPatch",
    "apply_patch",
    "parse_patch_text",
]
