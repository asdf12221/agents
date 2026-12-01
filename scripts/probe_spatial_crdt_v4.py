#!/usr/bin/env python3
"""Exercise task-ID round trips and inspect relation tombstone behavior on CPU."""
import argparse
from pathlib import Path
import json
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    sys.path[:0] = [str(args.source.resolve()), "/usr/lib/python3/dist-packages"]
    from jsonschema import Draft7Validator
    from spatial_crdt.crdt_state import SpatialCRDTState, merge_states
    from spatial_crdt.patches import apply_patch, get_patch_json_schema, parse_patch_text

    def parse(agent, rnd, *ops):
        return parse_patch_text(agent, rnd, json.dumps(dict(s="", ops=ops)))

    schema = Draft7Validator(get_patch_json_schema("discrete_bearing", compact=True)["schema"])

    def check(op):
        return schema.is_valid(dict(s="", ops=[op]))

    base = SpatialCRDTState()
    request = dict(o="q", occ="front_center_occluding_storage_box", tgt="rear_center_hidden_green_ball", ask=["agent_1"])
    assert check(request)
    task = apply_patch(base, parse("agent_0", 0, request)).open_blind_spots()[0]
    closure = dict(o="v", tid=task.task_id)
    assert not check(closure)
    assert check(dict(o="v", tid="occ:agent_0:box:ball"))

    peer = apply_patch(base, parse("agent_1", 0, dict(o="r", a="ball", p="l", b="box")))
    dot = "agent_1:r0:op0"
    future = "agent_2:r1:op0"
    assert dot in peer.active_relations(), peer.to_dict()
    retract = dict(o="x", dots=[dot, future])
    assert check(retract)
    state = merge_states(peer, apply_patch(base, parse("agent_0", 1, retract)))
    assert not state.active_relations() and state.relation_tombstones == {dot, future}
    new = apply_patch(base, parse("agent_2", 1, dict(o="r", a="box", p="l", b="ball")))
    assert future in new.active_relations()
    assert future not in merge_states(state, new).active_relations()
    args.out.write_text(json.dumps({
        "task_round_trip": {"request_valid": True, "server_task_id": task.task_id, "server_task_id_length": len(task.task_id),
                            "closure_schema_valid": False, "short_control_valid": True},
        "retraction": {"schema_valid": True, "peer_live_relation_removed": True, "future_dot_tombstoned": True,
                       "future_write_suppressed": True}
    }, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
