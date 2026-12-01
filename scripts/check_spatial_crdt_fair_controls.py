#!/usr/bin/env python3
"""Directed replay check for the two QA controls."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"evaluation/spatial_crdt_v4_step2"))
from spatial_crdt.crdt_state import SpatialCRDTState, merge_states
from spatial_crdt.patches import apply_patch, parse_patch_text
from spatial_crdt_v4_comparison import filter_patch, last_write, match_lww_identities


def main():
    base = SpatialCRDTState()

    def build(agent, eid, frame, rel, bearing):
        raw = dict(s="Local summary", ops=[dict(o="e", id=eid, b=bearing, d=1),
                   dict(o="e", id="blue_door", b="F", d=2), dict(o="r", a=eid, b="blue_door", p=rel)])
        patch = parse_patch_text(agent, 0, json.dumps(raw))
        patch.ops[-1].args["frame_id"] = frame
        return patch

    a = build("agent_0", "red_chair", "agent_0", "left", "L")
    b = build("agent_1", "chair_red", "agent_0", "right", "R")
    c = build("agent_2", "red_chair", "agent_2", "left", "L")
    arrivals = [apply_patch(base, p) for p in (a, b, c)]
    identities = match_lww_identities(base, arrivals)
    assert identities.resolve_entity_id("chair_red") == identities.resolve_entity_id("red_chair")
    forward, n = last_write(base, identities, arrivals)
    reverse, k = last_write(base, identities, arrivals[::-1])
    assert n == k == {"entity_overwrites": 4, "relation_overwrites": 1}
    assert {r.frame_id: r.agent_id for r in forward.active_relations().values()} == {
        "agent_0": "agent_1", "agent_2": "agent_2"}
    assert {r.frame_id: r.agent_id for r in reverse.active_relations().values()} == {
        "agent_0": "agent_0", "agent_2": "agent_2"}
    assert merge_states(*arrivals[:2]) == merge_states(*arrivals[:2][::-1])

    def score(system, prompt):
        return dict(A=.95, B=.02, C=.01, D=.01) if "red chair" in prompt else dict(A=.01, B=.02, C=.95, D=.01)

    gated, _ = filter_patch(a, "Where is the chair?", score, dict(A=.8, B=.6))
    assert gated.view_summary == "" and len(gated.ops) == 1 and "blue_door" not in gated.raw_text
    assert parse_patch_text(gated.agent_id, gated.round_idx, gated.raw_text).ops == gated.ops
    print("LWW order sensitivity and frame isolation; CRDT commutativity; gated wire round trip: OK")


if __name__ == "__main__":
    main()
