"""SpatialCRDT v4 (Step-1) Multi-Agent Coordinator.

Builds directly on `spatial_crdt_v3_fixed` with 4 surgical, single-factor-ablatable upgrades:
  1. `final_include_anchor_image=True`: Canonical Agent 0 retains its own private RGB image at final
     readout (0 bytes cross-agent transfer), matching the visual entry point across single_view,
     nl_debate, and CRDT modes.
  2. Relation `dot` exposure in scene snapshots & conflict prompts so Round-1 repair can actually
     retract conflicting relations (`supersedes_dots`/`rep` or `retract_relation_dots`/`x`).
  3. `dispatch_occlusion_when_disconnected=True`: Explicit `report_occlusion` peer queries dispatch
     even when `audit_r0.status == "DISCONNECTED_ABSTAIN"`, without ever forcing yaw guesses.
  4. `compact_patch=True`: Ultra-compact xgrammar wire schema (`{"s": ..., "ops": [max 6]}`) targeting
     <200 tokens/question while expanding transparently into canonical CRDT ops.
"""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .crdt_state import SE2Transform, SpatialCRDTState, merge_states, normalize_angle_deg, xy_to_bearing_sector
from .datasets import MultiAgentSpatialSample
from .geo_tests import GeometricAuditReport, run_geometric_unit_tests
from .landmark_matcher import match_gt_entities, match_shared_landmarks
from .patches import (
    SpatialPatch,
    apply_patch,
    enforce_patch_boundaries,
    get_final_answer_json_schema,
    get_patch_json_schema,
    parse_patch_text,
    validate_patch_ops,
)
from .pose_estimator import BasePoseEstimator, NonePoseEstimator
from .vlm_backend import BaseVLMBackend

PATCH_PROMPT_CONTINUOUS = """You are a spatial perception code-agent observing a scene from your own egocentric camera.
Output ONLY a compact JSON object with keys "view_summary" (<= 1 sentence) and "ops" (at most 10 concise operations).
Allowed ops:
- {"op": "add_entity", "args": {"entity_id": str, "label": str, "frame_id": str, "position_xy": [x_m, y_m], "confidence": float}}
- {"op": "link_alias", "args": {"entity_a": str, "entity_b": str}}
- {"op": "assert_relation", "args": {"subject_id": str, "predicate": "left_of|right_of|in_front_of|behind|above|below|occludes|distance_m", "object_id": str, "frame_id": str, "confidence": float, "value": null_or_float}}
- {"op": "retract_relation_dots", "args": {"dots": [str]}}
- {"op": "report_occlusion", "args": {"occluder_id": str, "target_id": str, "ask_agents": [str]}}
- {"op": "resolve_blind_spot", "args": {"task_id": str}}
Use descriptive color+object entity_ids (e.g. "blue_table", "red_cube"). Do NOT guess camera extrinsics if uncalibrated."""

PATCH_PROMPT_DISCRETE = """You are a spatial perception code-agent observing a scene from an egocentric camera.
Output ONLY a compact JSON object with keys "view_summary" (<= 1 sentence) and "ops" (at most 10 concise operations).
Allowed ops:
- {"op": "add_entity", "args": {"entity_id": str, "label": str, "frame_id": str, "bearing_sector": "front|front_left|left|back_left|back|back_right|right|front_right", "depth_rank": 1_to_5, "confidence": float}}
- {"op": "link_alias", "args": {"entity_a": str, "entity_b": str}}
- {"op": "assert_relation", "args": {"subject_id": str, "predicate": "left_of|right_of|in_front_of|behind|above|below|occludes|closer_than", "object_id": str, "frame_id": str, "confidence": float}}
- {"op": "retract_relation_dots", "args": {"dots": [str]}}
- {"op": "report_occlusion", "args": {"occluder_id": str, "target_id": str, "ask_agents": [str]}}
- {"op": "resolve_blind_spot", "args": {"task_id": str}}
Use descriptive color+object entity_ids (e.g. "blue_table", "red_cube") and depth_rank 1=closest..5=farthest. Do NOT guess camera extrinsics."""

PATCH_PROMPT_COMPACT_DISCRETE = """You are an egocentric spatial code-agent. Output ONLY compact JSON: {"s": "<=120 char view summary", "ops": [1..6 ops]}.
Op tags:
- {"o":"e","id":"blue_table","b":"F|FL|L|BL|B|BR|R|FR","d":1..5} (entity; d=1 closest..5 farthest)
- {"o":"r","a":"obj1","p":"left|right|front|behind|above|below|occ|closer","b":"obj2"} (optional "rep":["dot"] to replace wrong dot)
- {"o":"q","occ":"box","tgt":"chair","ask":["agent_1"]} (ask peer about occluded target)
- {"o":"x","dots":["agent_0:r0:op1"]} (retract wrong relation dot)
- {"o":"v","tid":"occ_xxxx","st":"seen|not_seen|uncertain","ev":"short evidence"} (verify blind-spot; use not_seen/uncertain if unsure—do NOT guess!)
- {"o":"l","a":"id1","b":"id2"} (link alias)
Report ONLY question-relevant objects/relations. Keep JSON minimal."""

PATCH_PROMPT_COMPACT_CONTINUOUS = """You are an egocentric spatial code-agent. Output ONLY compact JSON: {"s": "<=120 char view summary", "ops": [1..6 ops]}.
Op tags:
- {"o":"e","id":"blue_table","xy":[x_m,y_m]}
- {"o":"r","a":"obj1","p":"left|right|front|behind|above|below|occ|closer","b":"obj2"} (optional "rep":["dot"] to replace wrong dot)
- {"o":"q","occ":"box","tgt":"chair","ask":["agent_1"]}
- {"o":"x","dots":["agent_0:r0:op1"]}
- {"o":"v","tid":"task_id"}
- {"o":"l","a":"id1","b":"id2"}
Report ONLY question-relevant objects/relations. Keep JSON minimal."""

FINAL_SYSTEM_PROMPT = (
    "You are a spatial reasoning verifier. Output ONLY a JSON object with keys "
    '"rationale" (1 short sentence) and "answer" (single uppercase option letter such as "A", "B", "C", or "D").'
)


def extract_mcq_letter_strict(text: str, valid_options: Sequence[str] = ("A", "B", "C", "D")) -> Optional[str]:
    valid_set = {v.upper() for v in valid_options}
    cleaned = text.strip()
    if not cleaned:
        return None
    try:
        m_json = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m_json:
            obj = json.loads(m_json.group(0))
            if isinstance(obj, dict) and "answer" in obj:
                value = obj["answer"]
                ans = value.strip().upper() if isinstance(value, str) else None
                return ans if ans in valid_set else None
    except Exception:
        pass
    patterns = [
        r"^\s*(?:Final )?Answer\s*[:\-]\s*\(?([A-F])\)?[.)]?\s*$",
        r'"answer"\s*:\s*"([A-F])"',
        r"^\s*\(?([A-F])\)?[\.\)]?\s*$",
    ]
    matches = {x.upper() for pat in patterns for x in re.findall(pat, cleaned, flags=re.IGNORECASE | re.MULTILINE)}
    return next(iter(matches)) if len(matches) == 1 and matches <= valid_set else None


def format_options(options: Dict[str, str]) -> str:
    return "\n".join(f"{k}. {v}" for k, v in sorted(options.items()))


def compute_gt_geometry_errors(
    state: SpatialCRDTState,
    scene_gt: Optional[Dict[str, Any]],
    verified_only: bool = True,
) -> Dict[str, Optional[float]]:
    if not scene_gt:
        return {"yaw_mae_deg": None, "xy_rmse_m": None, "bearing_acc": None, "entity_coverage": None}

    yaw_errors: List[float] = []
    gt_poses = scene_gt.get("gt_camera_poses") or {}
    ref = gt_poses.get(state.canonical_frame, {})
    world_to_ref = SE2Transform(ref.get("tx", 0.0), ref.get("ty", 0.0), ref.get("yaw_deg", 0.0)).inverse()
    pred_tfs = state.compute_canonical_frame_transforms(verified_only=verified_only)
    for aid, gt_pose in gt_poses.items():
        if aid == state.canonical_frame or aid not in pred_tfs:
            continue
        gt_yaw = world_to_ref.yaw_deg + float(gt_pose["yaw_deg"])
        yaw_errors.append(abs(normalize_angle_deg(pred_tfs[aid].yaw_deg - gt_yaw)))

    gt_xy_map = scene_gt.get("gt_entity_xy") or {}
    canon_ents = state.canonical_entities()
    pred_xy_map = state.canonical_entity_positions(verified_only=verified_only)
    pred_bearings = state.canonical_entity_bearings(verified_only=verified_only)

    xy_sq_errs: List[float] = []
    bearing_hits: List[float] = []
    matched_count = 0

    matches = match_gt_entities(gt_xy_map, canon_ents)
    for gt_eid, matched_cid in matches.items():
        gt_xy = gt_xy_map[gt_eid]
        matched_count += 1
        gx, gy = world_to_ref.transform_point(float(gt_xy[0]), float(gt_xy[1]))
        if matched_cid in pred_xy_map:
            px, py = pred_xy_map[matched_cid]
            xy_sq_errs.append((px - gx) ** 2 + (py - gy) ** 2)
        if matched_cid in pred_bearings:
            gt_sec = xy_to_bearing_sector(gx, gy)
            bearing_hits.append(1.0 if pred_bearings[matched_cid][0] == gt_sec else 0.0)

    coverage = (matched_count / len(gt_xy_map)) if gt_xy_map else None
    return {
        "counts": dict(pose_expected=max(0, len(gt_poses) - 1), pose_evaluated=len(yaw_errors),
                       yaw_abs_sum=sum(yaw_errors), xy_evaluated=len(xy_sq_errs), xy_sq_sum=sum(xy_sq_errs),
                       bearing_evaluated=len(bearing_hits), bearing_hit=int(sum(bearing_hits)),
                       entity_expected=len(gt_xy_map), entity_matched=matched_count, gt_matches=matches),
        "yaw_mae_deg": round(sum(yaw_errors) / len(yaw_errors), 3) if yaw_errors else None,
        "xy_rmse_m": round(math.sqrt(sum(xy_sq_errs) / len(xy_sq_errs)), 4) if xy_sq_errs else None,
        "bearing_acc": round(sum(bearing_hits) / len(bearing_hits), 4) if bearing_hits else None,
        "entity_coverage": round(coverage, 4) if coverage is not None else None,
    }


@dataclass
class RunTrace:
    sample_id: str
    mode: str
    schema_mode: str
    pose_source: str
    predicted_answer: Optional[str]
    ground_truth: str
    correct: bool
    missing_answer: bool
    comm_tokens: int
    rounds_used: int
    audit_status_round0: str
    audit_status_final: str
    geo_consistent: bool
    order_invariant: Optional[bool] = None
    num_geo_violations_round0: int = 0
    num_geo_violations_final: int = 0
    parse_statuses_round0: List[str] = field(default_factory=list)
    total_ops_final: int = 0
    retracted_relation_dots_count: int = 0
    occlusion_queries_dispatched: int = 0
    occlusion_verified_seen: int = 0
    occlusion_not_seen_or_uncertain: int = 0
    blocked_cross_agent_retractions: int = 0
    blocked_inactive_retractions: int = 0
    blocked_unassigned_task_closures: int = 0
    gated_out_guess_ops: int = 0
    wire_bytes_total: int = 0
    yaw_mae_deg: Optional[float] = None
    xy_rmse_m: Optional[float] = None
    bearing_acc: Optional[float] = None
    entity_coverage: Optional[float] = None
    scene_code: str = ""
    audit_round0: Optional[Dict[str, Any]] = None
    geometry_counts: Dict[str, Any] = field(default_factory=dict)
    applied_pose_edges: List[Dict[str, Any]] = field(default_factory=list)
    audit_final: Optional[Dict[str, Any]] = None


class SpatialCRDTCoordinator:
    """Orchestrates SpatialCRDT v4 (Step-1) with clean single-factor ablation switches."""

    def __init__(
        self,
        backend: BaseVLMBackend,
        pose_estimator: Optional[BasePoseEstimator] = None,
        schema_mode: str = "discrete_bearing",
        allow_vlm_pose_guess: bool = False,
        compact_patch: bool = True,
        final_include_anchor_image: bool = True,
        dispatch_occlusion_when_disconnected: bool = True,
        max_repair_rounds: int = 1,
        max_patch_tokens: int = 512,
        retry_on_bad_patch: bool = True,
        verify_order_invariance: bool = True,
        seed: int = 42,
    ) -> None:
        self.backend = backend
        self.pose_estimator = pose_estimator or NonePoseEstimator()
        self.schema_mode = schema_mode
        self.allow_vlm_pose_guess = allow_vlm_pose_guess
        self.compact_patch = compact_patch
        self.final_include_anchor_image = final_include_anchor_image
        self.dispatch_occlusion_when_disconnected = dispatch_occlusion_when_disconnected
        self.max_repair_rounds = max_repair_rounds
        self.max_patch_tokens = max_patch_tokens
        self.retry_on_bad_patch = retry_on_bad_patch
        self.verify_order_invariance = verify_order_invariance
        self.rng = random.Random(seed)

    @property
    def verified_only(self) -> bool:
        return not self.allow_vlm_pose_guess

    def run_sample(self, sample: MultiAgentSpatialSample, mode: str = "spatial_crdt_full") -> RunTrace:
        if mode == "single_view":
            return self._run_single_view(sample)
        if mode == "centralized_concat":
            return self._run_centralized_concat(sample)
        if mode == "nl_debate":
            return self._run_nl_debate(sample)
        if mode == "crdt_raw":
            return self._run_spatial_crdt(sample, run_audit=False, enable_repair=False)
        if mode == "crdt_audit_only":
            return self._run_spatial_crdt(sample, run_audit=True, enable_repair=False)
        if mode == "spatial_crdt_full":
            return self._run_spatial_crdt(sample, run_audit=True, enable_repair=True)
        raise ValueError(f"Unknown mode: {mode}")

    def _ask_final_mcq(
        self,
        sample: MultiAgentSpatialSample,
        user_prompt: str,
        image_paths: Sequence[str],
        mode: str,
        crdt_state: Optional[SpatialCRDTState] = None,
    ) -> Optional[str]:
        valid_opts = sorted(sample.options.keys())
        resp = self.backend.generate(
            system_prompt=FINAL_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            image_paths=image_paths,
            max_tokens=256,
            json_schema=get_final_answer_json_schema(valid_opts),
            metadata={
                "role": "final_answer",
                "mode": mode,
                "crdt_state": crdt_state,
                "scene_gt": sample.scene_gt,
            },
        )
        return extract_mcq_letter_strict(resp, valid_opts)

    def _run_single_view(self, sample: MultiAgentSpatialSample) -> RunTrace:
        a0 = sample.agents[0]
        prompt = f"Question: {sample.question}\nOptions:\n{format_options(sample.options)}"
        pred = self._ask_final_mcq(sample, prompt, a0.image_paths, mode="single_view")
        return RunTrace(
            sample_id=sample.sample_id,
            mode="single_view",
            schema_mode=self.schema_mode,
            pose_source=self.pose_estimator.source_name,
            predicted_answer=pred,
            ground_truth=sample.answer,
            correct=(pred == sample.answer),
            missing_answer=(pred is None),
            comm_tokens=0,
            rounds_used=0,
            audit_status_round0="SKIPPED",
            audit_status_final="SKIPPED",
            geo_consistent=False,
        )

    def _run_centralized_concat(self, sample: MultiAgentSpatialSample) -> RunTrace:
        all_imgs = [p for ag in sample.agents for p in ag.image_paths]
        view_notes = "\n".join(
            f"- {ag.agent_id}: {ag.description or f'{len(ag.image_paths)} image(s)'}"
            for ag in sample.agents
        )
        prompt = (
            f"All agent views are provided in order:\n{view_notes}\n\n"
            f"Question: {sample.question}\nOptions:\n{format_options(sample.options)}"
        )
        pred = self._ask_final_mcq(sample, prompt, all_imgs, mode="centralized_concat")
        return RunTrace(
            sample_id=sample.sample_id,
            mode="centralized_concat",
            schema_mode=self.schema_mode,
            pose_source=self.pose_estimator.source_name,
            predicted_answer=pred,
            ground_truth=sample.answer,
            correct=(pred == sample.answer),
            missing_answer=(pred is None),
            comm_tokens=max(0, len(sample.agents) - 1) * 512,
            rounds_used=1,
            audit_status_round0="SKIPPED",
            audit_status_final="SKIPPED",
            geo_consistent=False,
        )

    def _run_nl_debate(self, sample: MultiAgentSpatialSample) -> RunTrace:
        transcript: List[str] = []
        comm_tokens = 0
        wire_bytes = 0
        for r in range(2):
            for ag in sample.agents:
                history = "\n".join(transcript) if transcript else "(no messages yet)"
                prompt = (
                    f"You are {ag.agent_id}. Question: {sample.question}\n"
                    f"Options:\n{format_options(sample.options)}\n"
                    f"Prior team messages:\n{history}\n"
                    f"Share your spatial observation in 2 concise sentences."
                )
                msg = self.backend.generate(
                    system_prompt="You are a collaborative spatial reasoning agent.",
                    user_prompt=prompt,
                    image_paths=ag.image_paths,
                    max_tokens=256,
                    metadata={"role": "nl_debate_turn", "agent_id": ag.agent_id, "round": r, "scene_gt": sample.scene_gt},
                )
                transcript.append(f"[{ag.agent_id} r{r}]: {msg}")
                b_len = len(msg.encode("utf-8"))
                wire_bytes += b_len
                comm_tokens += max(1, (b_len + 3) // 4)
        anchor_imgs = sample.agents[0].image_paths if self.final_include_anchor_image else ()
        img_note = "You are Agent 0 (your own camera image is attached).\n" if anchor_imgs else ""
        final_prompt = (
            f"{img_note}Team discussion:\n" + "\n".join(transcript) + "\n\n"
            f"Question: {sample.question}\nOptions:\n{format_options(sample.options)}"
        )
        pred = self._ask_final_mcq(sample, final_prompt, anchor_imgs, mode="nl_debate")
        return RunTrace(
            sample_id=sample.sample_id,
            mode="nl_debate",
            schema_mode=self.schema_mode,
            pose_source=self.pose_estimator.source_name,
            predicted_answer=pred,
            ground_truth=sample.answer,
            correct=(pred == sample.answer),
            missing_answer=(pred is None),
            comm_tokens=comm_tokens,
            wire_bytes_total=wire_bytes,
            rounds_used=2,
            audit_status_round0="SKIPPED",
            audit_status_final="SKIPPED",
            geo_consistent=False,
            order_invariant=False,
        )

    def _emit_patch_with_retry(
        self,
        agent_id: str,
        round_idx: int,
        user_prompt: str,
        image_paths: Sequence[str],
        metadata: Dict[str, Any],
    ) -> SpatialPatch:
        use_compact = self.compact_patch and not self.allow_vlm_pose_guess
        if use_compact:
            sys_prompt = PATCH_PROMPT_COMPACT_CONTINUOUS if self.schema_mode == "continuous_xy" else PATCH_PROMPT_COMPACT_DISCRETE
            max_ops = 6
        else:
            sys_prompt = PATCH_PROMPT_CONTINUOUS if self.schema_mode == "continuous_xy" else PATCH_PROMPT_DISCRETE
            max_ops = 10

        schema = get_patch_json_schema(self.schema_mode, self.allow_vlm_pose_guess, compact=use_compact)
        if self.allow_vlm_pose_guess:
            sys_prompt = sys_prompt.rsplit("Do NOT guess camera extrinsics", 1)[0] + (
                "Legacy diagnostic: an assert_frame_transform may estimate yaw from your local frame into the team frame. "
                "Use zero translation and yaw in multiples of 45 degrees for discrete_bearing."
            )
        raw = self.backend.generate(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            image_paths=image_paths,
            max_tokens=self.max_patch_tokens,
            json_schema=schema,
            metadata=metadata,
        )
        patch = parse_patch_text(agent_id=agent_id, round_idx=round_idx, text=raw)
        patch = validate_patch_ops(patch, self.schema_mode, self.allow_vlm_pose_guess, max_ops=max_ops)
        if self.retry_on_bad_patch and (patch.parse_status in ("truncated", "empty") or len(patch.ops) == 0):
            retry_prompt = user_prompt + "\nIMPORTANT: Keep JSON under 4 concise operations total."
            raw2 = self.backend.generate(
                system_prompt=sys_prompt,
                user_prompt=retry_prompt,
                image_paths=image_paths,
                max_tokens=self.max_patch_tokens,
                json_schema=schema,
                metadata=metadata,
            )
            patch2 = parse_patch_text(agent_id=agent_id, round_idx=round_idx, text=raw2)
            patch2 = validate_patch_ops(patch2, self.schema_mode, self.allow_vlm_pose_guess, max_ops=max_ops)
            if patch2.ops and (patch2.parse_status == "valid_json" or len(patch2.ops) > len(patch.ops)):
                return patch2
        return patch

    @staticmethod
    def _build_scoped_repair_context(
        state: SpatialCRDTState,
        agent_id: str,
        tasks: Sequence[Any],
    ) -> str:
        """Minimal scoped repair context: only target entities and `agent_id`'s OWN active relations/dots."""
        target_ents = sorted({state.resolve_entity_id(e) for t in tasks for e in t.entities})
        own_rels = [
            f"  ({state.resolve_entity_id(r.subject_id)!r}, {r.predicate!r}, {state.resolve_entity_id(r.object_id)!r}, dot={dot!r})"
            for dot, r in state.active_relations().items()
            if r.agent_id == agent_id
        ]
        own_ents = [
            f"  {cid!r}: bearing={o.bearing_sector}, depth_rank={o.depth_rank}"
            for cid, obs_list in sorted(state.canonical_entities().items())
            for o in obs_list
            if o.agent_id == agent_id
        ]
        lines = [
            f"TARGET_ENTITIES = {target_ents!r}",
            "YOUR_OWN_ENTITIES = [",
            *(own_ents or ["  # none"]),
            "]",
            "YOUR_OWN_ACTIVE_RELATIONS (you may ONLY retract your own dot IDs listed here) = [",
            *(own_rels or ["  # none"]),
            "]",
        ]
        return "\n".join(lines)

    def _run_spatial_crdt(
        self,
        sample: MultiAgentSpatialSample,
        run_audit: bool = True,
        enable_repair: bool = True,
    ) -> RunTrace:
        canonical_frame = sample.agents[0].agent_id
        expected_agents = [ag.agent_id for ag in sample.agents]
        base_state = SpatialCRDTState(scene_id=sample.sample_id, canonical_frame=canonical_frame)

        # 1. Inject verified geometric poses from pluggable pose_estimator
        pose_edges = self.pose_estimator.estimate_edges(sample)
        if self.schema_mode == "continuous_xy":
            pose_edges = [edge for edge in pose_edges if not edge.provenance.startswith("vggt")]
        pose_state = base_state.copy()
        for edge in pose_edges:
            pose_state.add_frame_edge(edge)

        # 2. Parallel egocentric Patch emission
        round0_states: List[SpatialCRDTState] = []
        parse_statuses: List[str] = []
        comm_tokens = 0
        wire_bytes = 0
        boundary_totals: Dict[str, int] = {
            "blocked_cross_agent_retractions": 0,
            "blocked_inactive_retractions": 0,
            "blocked_unassigned_task_closures": 0,
            "occlusion_verified_seen": 0,
            "occlusion_not_seen_or_uncertain": 0,
            "gated_out_guess_ops": 0,
        }
        for ag in sample.agents:
            user_prompt = (
                f"You are {ag.agent_id}. Team anchor is {canonical_frame}.\n"
                f"Question: {sample.question}\nOptions:\n{format_options(sample.options)}\n"
                f"Emit a compact SpatialPatch JSON describing key landmarks, question-relevant objects, "
                f"and local spatial relations or occlusions."
            )
            patch = self._emit_patch_with_retry(
                agent_id=ag.agent_id,
                round_idx=0,
                user_prompt=user_prompt,
                image_paths=ag.image_paths,
                metadata={
                    "role": "patch_round0",
                    "agent_id": ag.agent_id,
                    "schema_mode": self.schema_mode,
                    "compact": self.compact_patch,
                    "scene_gt": sample.scene_gt,
                },
            )
            parse_statuses.append(patch.parse_status)
            wire_bytes += patch.wire_bytes()
            comm_tokens += patch.estimated_tokens()
            patch, bstats0 = enforce_patch_boundaries(
                patch,
                base_state,
                allowed_task_ids=set(),
                allow_cross_agent_retract=False,
            )
            for k, v in bstats0.items():
                boundary_totals[k] += v
            round0_states.append(apply_patch(base_state, patch))

        # 3. Deterministic CRDT Join
        merged = pose_state
        for st in round0_states:
            merged = merge_states(merged, st)

        # 4. Deterministic shared landmark correspondence
        match_shared_landmarks(merged)

        order_invariant: Optional[bool] = None
        if self.verify_order_invariance and len(round0_states) >= 2:
            perm = [pose_state] + list(round0_states)
            self.rng.shuffle(perm)
            alt = perm[0]
            for st in perm[1:]:
                alt = merge_states(alt, st)
            match_shared_landmarks(alt)
            order_invariant = (merged.state_hash() == alt.state_hash())

        audit_r0: GeometricAuditReport = run_geometric_unit_tests(
            merged,
            expected_agents=expected_agents,
            schema_mode=self.schema_mode,
            verified_only=self.verified_only,
        )
        rounds_used = 1
        occlusion_queries_dispatched = 0

        # 5. Decoupled Round-1 Repair / Occlusion Query Dispatch:
        #    - Triggers on FAILED_CONFLICT or INSUFFICIENT_EVIDENCE (never yaw-guess on DISCONNECTED_ABSTAIN)
        #    - ALSO triggers when explicit `report_occlusion` queries exist (decoupled from DISCONNECTED_ABSTAIN!)
        has_open_occ = self.dispatch_occlusion_when_disconnected and bool(merged.open_blind_spots())
        if run_audit and enable_repair and (audit_r0.should_trigger_repair or has_open_occ):
            if audit_r0.should_trigger_repair:
                for task in audit_r0.blind_spot_tasks:
                    merged.add_blind_spot(task)

            for r_idx in range(1, self.max_repair_rounds + 1):
                open_tasks = merged.open_blind_spots()
                if not open_tasks:
                    break
                agent_map = {ag.agent_id: ag for ag in sample.agents}
                queried_agents: Dict[str, List[Any]] = {}
                for task in open_tasks:
                    targets = [aid for aid in task.target_agents if aid in agent_map]
                    if task.kind == "occlusion_query":
                        m_rep = re.match(r"Agent\s+(\S+)\s+reports", task.question)
                        reporter = m_rep.group(1) if m_rep else ""
                        peer_targets = [aid for aid in targets if aid != reporter]
                        if not peer_targets:
                            peer_targets = [aid for aid in expected_agents if aid != reporter]
                        targets = peer_targets
                        if targets:
                            occlusion_queries_dispatched += 1
                    for aid in targets:
                        queried_agents.setdefault(aid, []).append(task)

                if not queried_agents:
                    break
                rounds_used += 1
                for aid, assigned_tasks in sorted(queried_agents.items()):
                    ag = agent_map[aid]
                    q_lines = [f"[{t.task_id}] {t.question}" for t in assigned_tasks]
                    scoped_ctx = self._build_scoped_repair_context(merged, aid, assigned_tasks)
                    repair_prompt = (
                        f"You are {aid}. Resolve ONLY your assigned queries below:\n"
                        + "\n".join(q_lines)
                        + "\n\n"
                        + scoped_ctx
                        + "\n\nRules: (1) Only retract YOUR OWN active dot IDs listed above; NEVER retract another agent's dot. "
                        + "(2) For occlusion queries, emit v with tid and st='seen'|'not_seen'|'uncertain' + short ev; "
                        + "ONLY add target entities/relations if st='seen' in YOUR image."
                    )
                    patch = self._emit_patch_with_retry(
                        agent_id=aid,
                        round_idx=r_idx,
                        user_prompt=repair_prompt,
                        image_paths=ag.image_paths,
                        metadata={
                            "role": "patch_repair",
                            "agent_id": aid,
                            "round": r_idx,
                            "schema_mode": self.schema_mode,
                            "compact": self.compact_patch,
                            "open_tasks": [t.to_dict() for t in assigned_tasks],
                            "scene_gt": sample.scene_gt,
                        },
                    )
                    wire_bytes += patch.wire_bytes()
                    comm_tokens += patch.estimated_tokens()
                    assigned_map = {t.task_id: t for t in assigned_tasks}
                    patch, bstats = enforce_patch_boundaries(
                        patch,
                        merged,
                        allowed_task_ids=set(assigned_map.keys()),
                        dispatched_tasks=assigned_map,
                        allow_cross_agent_retract=False,
                    )
                    for k, v in bstats.items():
                        boundary_totals[k] += v
                    merged = merge_states(merged, apply_patch(base_state, patch))

                derived = [k for k in merged.alias_records if k[2] == "semantic_landmark_match"]
                for key in derived:
                    merged.alias_records.pop(key)
                    if not any(k[:2] == key[:2] for k in merged.alias_records):
                        merged.alias_links.discard(key[:2])
                match_shared_landmarks(merged)
                next_audit = run_geometric_unit_tests(
                    merged, expected_agents=expected_agents, schema_mode=self.schema_mode, verified_only=self.verified_only
                )
                if not next_audit.should_trigger_repair and not merged.open_blind_spots():
                    break

        audit_final = run_geometric_unit_tests(
            merged, expected_agents=expected_agents, schema_mode=self.schema_mode, verified_only=self.verified_only
        )
        scene_code = merged.to_python_scene_code(verified_only=self.verified_only, expected_agents=expected_agents)

        if run_audit:
            audit_block = (
                f"Geometric Audit Status: {audit_final.status} "
                f"(violations={audit_final.num_violations})\n\n"
            )
            mode_name = "spatial_crdt_full" if enable_repair else "crdt_audit_only"
        else:
            audit_block = ""
            mode_name = "crdt_raw"

        # Canonical Agent 0 retains its own private image (0 cross-agent image transmission!)
        anchor_imgs = sample.agents[0].image_paths if self.final_include_anchor_image else ()
        img_note = (
            f"You are {canonical_frame} (your own camera image is attached; peer views are summarized below without sharing raw peer images).\n"
            if anchor_imgs
            else ""
        )
        final_prompt = (
            f"{img_note}Merged SpatialCRDT Executable Scene State:\n```python\n{scene_code}\n```\n\n"
            f"{audit_block}"
            f"Question: {sample.question}\n"
            f"Options:\n{format_options(sample.options)}"
        )
        pred = self._ask_final_mcq(sample, final_prompt, anchor_imgs, mode=mode_name, crdt_state=merged)
        gt_errs = compute_gt_geometry_errors(merged, sample.scene_gt, verified_only=self.verified_only)

        return RunTrace(
            sample_id=sample.sample_id,
            mode=mode_name,
            schema_mode=self.schema_mode,
            pose_source=self.pose_estimator.source_name,
            predicted_answer=pred,
            ground_truth=sample.answer,
            correct=(pred == sample.answer),
            missing_answer=(pred is None),
            comm_tokens=comm_tokens,
            wire_bytes_total=wire_bytes,
            rounds_used=rounds_used,
            audit_status_round0=audit_r0.status if run_audit else "SKIPPED",
            audit_status_final=audit_final.status if run_audit else "SKIPPED",
            geo_consistent=audit_final.all_passed,
            order_invariant=order_invariant,
            num_geo_violations_round0=audit_r0.num_violations,
            num_geo_violations_final=audit_final.num_violations,
            parse_statuses_round0=parse_statuses,
            total_ops_final=merged.total_active_ops(),
            retracted_relation_dots_count=len(merged.relation_tombstones),
            occlusion_queries_dispatched=occlusion_queries_dispatched,
            occlusion_verified_seen=boundary_totals["occlusion_verified_seen"],
            occlusion_not_seen_or_uncertain=boundary_totals["occlusion_not_seen_or_uncertain"],
            blocked_cross_agent_retractions=boundary_totals["blocked_cross_agent_retractions"],
            blocked_inactive_retractions=boundary_totals["blocked_inactive_retractions"],
            blocked_unassigned_task_closures=boundary_totals["blocked_unassigned_task_closures"],
            gated_out_guess_ops=boundary_totals["gated_out_guess_ops"],
            yaw_mae_deg=gt_errs["yaw_mae_deg"],
            xy_rmse_m=gt_errs["xy_rmse_m"],
            bearing_acc=gt_errs["bearing_acc"],
            entity_coverage=gt_errs["entity_coverage"],
            scene_code=scene_code,
            audit_round0=audit_r0.summary_dict(),
            applied_pose_edges=[e.to_dict() for e in pose_edges],
            geometry_counts=gt_errs.get("counts", {}),
            audit_final=audit_final.summary_dict(),
        )
