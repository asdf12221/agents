"""Matched compact-Patch controls for the frozen SpatialCRDT v4 archive."""
from dataclasses import replace
import json
import math


LEGACY_GATE_VERSION = "question-evidence-abcd-v1"
GATE_VERSION = "question-evidence-abcd-logodds-v2"
GATE_SCORE = "candidate_one_vs_rest_log_odds"
GATE_SYSTEM = "Classify the relevance of a proposed local observation to the task. Output exactly A, B, C, or D."


def load_gate_calibration(calibration, model, tokenizer_sha256, *, legacy=False):
    version = LEGACY_GATE_VERSION if legacy else GATE_VERSION
    thresholds = calibration.get("thresholds", {})
    if (calibration.get("version") != version or calibration.get("model") != model
        or calibration.get("tokenizer_sha256") != tokenizer_sha256
        or (not legacy and calibration.get("score_type") != GATE_SCORE)
        or set(thresholds) != {"A", "B"}
        or not all(type(v) in (int, float) and math.isfinite(v) for v in thresholds.values())):
        raise ValueError("Calibration is incompatible with this gate score or model")
    return thresholds


def allow_strict_repair(audit_status):
    """Only an audited geometry conflict can authorize strict Round-1."""
    return audit_status == "FAILED_CONFLICT"


def gate_prompt(question, label):
    return (f"Task: {question}\nObserved object or landmark: {label}\n"
            "A. Direct evidence or target object.\nB. Indirect but useful spatial clue.\n"
            "C. Unrelated object.\nD. Generic background or no useful evidence.\nAnswer:")


def match_lww_identities(base, arrivals):
    """Run the common landmark matcher on identity candidates only."""
    identities = base.copy()
    for local in arrivals:
        for node in local.entities.values():
            for obs in node.active_observations:
                identities.add_entity_observation(node.entity_id, obs)
        for alias in local.alias_records.values():
            identities.add_alias_link(alias)
    from spatial_crdt.landmark_matcher import match_shared_landmarks
    match_shared_landmarks(identities)
    return identities


def last_write(base, identities, arrivals):
    """Ordered assignment to ordinary receiver maps, with no join or tombstones."""
    entities, relations = {}, {}
    overwrites = {"entity_overwrites": 0, "relation_overwrites": 0}
    families = {"left_of":"horizontal", "right_of":"horizontal", "in_front_of":"depth", "behind":"depth",
                "above":"height", "below":"height", "closer_than":"range"}
    out = base.copy()
    for alias in identities.alias_records.values():
        out.add_alias_link(alias)
    for local in arrivals:
        for node in local.entities.values():
            for obs in sorted(node.active_observations, key=lambda o: int(o.dot.rpartition(":op")[-1])):
                key = identities.resolve_entity_id(node.entity_id)
                overwrites["entity_overwrites"] += key in entities
                entities[key] = obs
        for r in sorted(local.active_relations().values(), key=lambda r: int(r.dot.rpartition(":op")[-1])):
            a, b = identities.resolve_entity_id(r.subject_id), identities.resolve_entity_id(r.object_id)
            # Relative directions in different camera frames are different facts.
            frame = "*" if r.predicate == "distance_m" else r.frame_id
            pair = tuple(sorted((a,b))) if r.predicate in families or r.predicate == "distance_m" else (a,b)
            key = (frame, pair, families.get(r.predicate, r.predicate))
            overwrites["relation_overwrites"] += key in relations
            relations[key] = r
        out.agent_summaries.update(local.agent_summaries)
        for task in local.open_blind_spots():
            out.add_blind_spot(task)
    # The common serializer receives only the single surviving value for each key.
    for entity_id, obs in entities.items():
        out.add_entity_observation(entity_id, obs)
    for rel in relations.values():
        out.add_relation(rel)
    return out, overwrites


def filter_patch(patch, question, score, thresholds):
    from spatial_crdt.patches import COMPACT_BEARING_MAP, COMPACT_PRED_MAP
    rev_bearing = {v:k for k,v in COMPACT_BEARING_MAP.items()}
    rev_pred = {v:k for k,v in COMPACT_PRED_MAP.items()}
    labels = {o.args["entity_id"]: o.args["label"] for o in patch.ops if o.op=="add_entity"}
    evidence = {}
    for key, label in labels.items():
        values = score(GATE_SYSTEM, gate_prompt(question, label))
        winner = max(values, key=values.get)
        evidence[key] = (winner, values[winner], winner in thresholds and values[winner] >= thresholds[winner])
    kept = {o.args["entity_id"] for o in patch.ops if o.op == "add_entity"
            and evidence[o.args["entity_id"]][2] and o.args.get("bearing_sector") in rev_bearing
            and isinstance(o.args.get("depth_rank"), int)}
    ops, compact = [], []
    for op in patch.ops:
        a = op.args
        if op.op=="add_entity" and a["entity_id"] in kept and a.get("bearing_sector") in rev_bearing and isinstance(a.get("depth_rank"), int):
            item = {"o":"e", "id":a["entity_id"], "b":rev_bearing[a["bearing_sector"]], "d":a["depth_rank"]}
        elif op.op=="assert_relation" and a.get("predicate") in rev_pred and {a["subject_id"], a["object_id"]} <= kept:
            item = {"o":"r", "a":a["subject_id"], "b":a["object_id"], "p":rev_pred[a["predicate"]]}
        elif op.op=="link_alias" and {a["entity_a"], a["entity_b"]} <= kept:
            item = {"o":"l", "a":a["entity_a"], "b":a["entity_b"]}
        else:
            continue
        ops.append(op)
        compact.append(item)
    # The unfiltered local summary cannot bypass the gate.
    wire = json.dumps({"s":"", "ops":compact}, ensure_ascii=False, separators=(",", ":"))
    return replace(patch, ops=ops, view_summary="", raw_text=wire), evidence


def run_control(co, sample, mode, collected, thresholds):
    from spatial_crdt.coordinator import RunTrace, format_options
    from spatial_crdt.crdt_state import SpatialCRDTState, merge_states
    from spatial_crdt.landmark_matcher import match_shared_landmarks
    from spatial_crdt.patches import apply_patch
    ids = [a.agent_id for a in sample.agents]
    if [p.agent_id for p, _ in collected] != ids:
        raise ValueError("Round-0 Patch delivery inventory differs")
    base = SpatialCRDTState(scene_id=sample.sample_id, canonical_frame=ids[0])
    state = base.copy()
    for edge in co.pose_estimator.estimate_edges(sample):
        state.add_frame_edge(edge)
    reports, arrivals = [], []
    for proposed, event in collected:
        patch = proposed
        if mode == "commcp_gate":
            patch, evidence = filter_patch(patch, sample.question, co.backend.generate_score, thresholds)
            event = dict(event, raw=patch.raw_text, effective_ops=[o.to_dict() for o in patch.ops],
                         proposed_raw=proposed.raw_text, gate=evidence, cache_hit=True)
            if not patch.ops:
                event = dict(event, no_upload=True)
        else:
            event = dict(event, cache_hit=True)
        co.backend.calls.append(event)
        reports.append(patch)
        local = apply_patch(base, patch)
        if mode in ("lww_overwrite", "lww_reverse", "crdt_raw_reverse"):
            arrivals.append(local)
        else:
            state = merge_states(state, local)
    diag = {}
    if mode in ("lww_overwrite", "lww_reverse"):
        identities = match_lww_identities(state, arrivals)
        rev, _ = last_write(state, identities, arrivals[::-1])
        state, diag = last_write(state, identities, arrivals)
        diag["entity_slots_changed_under_reverse"] = sum(
            [o.dot for o in v] != [o.dot for o in rev.canonical_entities().get(k, ())]
            for k,v in state.canonical_entities().items())
        diag["relation_slots_changed_under_reverse"] = len(set(state.active_relations())-set(rev.active_relations()))
        if mode == "lww_reverse":
            state = rev
    elif mode == "crdt_raw_reverse":
        forward = state.copy()
        for local in arrivals:
            forward = merge_states(forward, local)
        for local in reversed(arrivals):
            state = merge_states(state, local)
        for candidate in (forward, state):
            match_shared_landmarks(candidate)
        diag["state_hash_equal"] = forward.state_hash() == state.state_hash()
        diag["scene_code_equal"] = forward.to_python_scene_code(
            verified_only=co.verified_only, expected_agents=ids) == state.to_python_scene_code(
            verified_only=co.verified_only, expected_agents=ids)
    else:
        match_shared_landmarks(state)
    scene = state.to_python_scene_code(verified_only=co.verified_only, expected_agents=ids)
    # Same final prompt as CRDT Raw; the reader gets no method-specific instruction.
    prompt = (f"You are {ids[0]} (your own camera image is attached; peer views are summarized below without sharing raw peer images).\n"
              f"Merged SpatialCRDT Executable Scene State:\n```python\n{scene}\n```\n\n"
              f"Question: {sample.question}\nOptions:\n{format_options(sample.options)}")
    pred = co._ask_final_mcq(sample, prompt, sample.agents[0].image_paths, mode=mode, crdt_state=state)
    trace = RunTrace(sample_id=sample.sample_id, mode=mode, schema_mode=co.schema_mode,
                     pose_source=co.pose_estimator.source_name, predicted_answer=pred, ground_truth=sample.answer,
                     correct=pred==sample.answer, missing_answer=pred is None, rounds_used=1,
                     comm_tokens=sum(p.estimated_tokens() for p in reports if mode!="commcp_gate" or p.ops),
                     wire_bytes_total=sum(p.wire_bytes() for p in reports if mode!="commcp_gate" or p.ops),
                     audit_status_round0="SKIPPED", audit_status_final="SKIPPED", geo_consistent=False,
                     parse_statuses_round0=[p.parse_status for p in reports], total_ops_final=state.total_active_ops(),
                     scene_code=scene)
    return trace, diag
