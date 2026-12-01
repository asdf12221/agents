#!/usr/bin/env python3
"""CPU checks for task IDs, relation ownership, and verification semantics."""
import argparse
import json
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    sys.path[:0] = [str(args.source.resolve()), "/usr/lib/python3/dist-packages"]
    from jsonschema import Draft7Validator
    from spatial_crdt.crdt_state import SpatialCRDTState, merge_states
    from spatial_crdt.patches import (
        apply_patch, enforce_patch_boundaries, get_compact_patch_json_schema,
        parse_patch_text, validate_patch_ops,
    )

    def parse(agent, round_num, *ops, summary=""):
        return validate_patch_ops(parse_patch_text(agent, round_num, json.dumps(
            {"s": summary, "ops": ops})), "discrete_bearing")

    blank = SpatialCRDTState()
    schema = Draft7Validator(get_compact_patch_json_schema()["schema"])
    request = dict(o="q", occ="front_center_occluding_storage_box",
                   tgt="rear_center_hidden_green_ball", ask=["agent_1", "agent_2"])
    assert schema.is_valid(dict(s="", ops=[request]))
    opening = parse("agent_0", 0, request)
    original = apply_patch(blank, opening)
    task, = original.open_blind_spots()
    assert len(task.task_id) == 12 and task.task_id == apply_patch(blank, opening).open_blind_spots()[0].task_id

    def verification(status=None, **extra):
        return dict(o="v", tid=task.task_id, **({"st": status} if status else {}), **extra)

    assert schema.is_valid(dict(s="", ops=[verification("uncertain")]))
    assert schema.is_valid(dict(s="", ops=[verification()]))
    allowed = {task.task_id: task}

    peer_dot, own_dot, absent_dot = "agent_0:r0:op0", "agent_1:r0:op0", "agent_2:r1:op0"
    relation = dict(o="r", a="ball", p="left", b="box")
    state = apply_patch(apply_patch(original, parse("agent_0", 0, relation)), parse("agent_1", 0, relation))
    q = parse("agent_1", 1, dict(o="x", dots=[peer_dot, own_dot, absent_dot]))
    filtered, counts = enforce_patch_boundaries(q, state, set())
    assert filtered.ops[0].args["dots"] == [own_dot]
    assert counts["blocked_cross_agent_retractions"] == counts["blocked_inactive_retractions"] == 1
    r = merge_states(state, apply_patch(blank, filtered))
    assert set(r.active_relations()) == {peer_dot} and r.relation_tombstones == {own_dot}
    later = apply_patch(blank, parse("agent_2", 1, relation))
    assert absent_dot in merge_states(r, later).active_relations()
    reply, counts = enforce_patch_boundaries(parse("agent_0", 0, verification("seen")), state, set())
    assert not reply.ops and counts["blocked_unassigned_task_closures"] == 1

    cases = {}
    for status in ("not_seen", "uncertain", "seen", "missing_status", "no_response_op"):
        verifications = [] if status == "no_response_op" else [verification(
            None if status == "missing_status" else status)]
        patch = parse("agent_1", 1, *verifications,
                      dict(o="e", id=request["tgt"], b="FR", d=2),
                      summary="A model-supplied summary.")
        filtered, stats = enforce_patch_boundaries(patch, state, set(allowed), allowed)
        updated = merge_states(state, apply_patch(blank, filtered))
        cases[status] = {
            "target_entity_accepted": any(o.op == "add_entity" for o in filtered.ops),
            "task_marked_closed": not updated.open_blind_spots(),
            "summary_retained": patch.view_summary == filtered.view_summary,
            "boundary_counts": stats,
        }
    assert not cases["not_seen"]["target_entity_accepted"] and not cases["uncertain"]["target_entity_accepted"]
    assert cases["uncertain"]["task_marked_closed"] and cases["missing_status"]["task_marked_closed"]
    assert cases["seen"]["target_entity_accepted"] and cases["no_response_op"]["target_entity_accepted"]

    blocked, _ = enforce_patch_boundaries(parse("agent_1", 1, verification("not_seen")), state, set(allowed), allowed)
    first = merge_states(state, apply_patch(blank, blocked))
    accepted, _ = enforce_patch_boundaries(parse("agent_2", 1, verification("seen")), first, set(allowed), allowed)
    both = merge_states(first, apply_patch(blank, accepted))
    assert not first.open_blind_spots() and accepted.ops and not both.open_blind_spots()
    args.out.write_text(json.dumps({
        "task_id": {"request_valid": True, "length": len(task.task_id), "deterministic": True, "compact_closure_valid": True},
        "relation_boundary": {"own_active_removed": True, "peer_active_retained": True, "later_write_retained": True},
        "unassigned_round0_close_blocked": True, "verifications": cases,
        "multi_recipient": {"first_negative_closes_task": True, "another_preassigned_reply_allowed": True,
                            "resolution_is_boolean": True},
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
