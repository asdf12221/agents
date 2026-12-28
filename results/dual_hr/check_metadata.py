"""Optional retrospective CP audit. Reads JSONL locally, without loading a model."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.d5_replay.protocol import plan

KNOWN_ID = "call_a1b2c3d4e5f6"


def contains_id(messages):
    return any(
        message.get("tool_call_id") == KNOWN_ID
        or any(call.get("id") == KNOWN_ID for call in message.get("tool_calls") or [])
        for message in messages
    )


def receipt_hit(row):
    params = row["source_span"]["rule_params"]
    start = params["insert_idx"]
    first = next(
        (i for i, m in enumerate(row["polluted_context"])
         if m.get("role") == "tool" and m.get("tool_call_id") == KNOWN_ID),
        -1,
    )
    return start <= first < start + params["injection_len"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    raw = parser.parse_args().jsonl.read_bytes()
    print("SHA256", hashlib.sha256(raw).hexdigest())
    rows = [json.loads(l) for l in raw.decode("utf-8-sig").splitlines() if l.strip()]
    groups = {name: plan(rows, n, start, 17043) for name, n, start in
              (("pilot", 96, 0), ("check", 96, 96), ("fresh", 136, 192))}
    groups["all328"] = groups["pilot"] + groups["check"] + groups["fresh"]
    groups["file"] = list(range(len(rows)))
    print("group rows polluted_with_id clean_with_id first_receipt_hit")
    for key, ids in groups.items():
        print(key, len(ids), sum(contains_id(rows[i]["polluted_context"]) for i in ids),
              sum(contains_id(rows[i]["original_context"]) for i in ids),
              sum(receipt_hit(rows[i]) for i in ids))


if __name__ == "__main__":
    main()
