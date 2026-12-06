"""Audit literal argument mentions in official BFCL v4 multi-turn records."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def load(path):
    with path.open() as stream:
        return {row["id"]: row for row in map(json.loads, stream) if row is not None}


def present(value, transcript):
    return bool(re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", transcript, re.I))


def audit_data(cases, targets):
    assert targets.keys() == cases.keys()
    counts = Counter()
    for key, gold in targets.items():
        turns = cases[key]["question"]
        calls = gold["ground_truth"]
        assert len(turns) == len(calls)
        earlier = []
        for index, (messages, tools) in enumerate(zip(turns, calls)):
            current = "\n".join(str(m["content"]) for m in messages if m["role"] == "user")
            for action in tools:
                call = ast.parse(action, mode="eval").body
                assert isinstance(call, ast.Call)
                if index == 0:
                    continue
                for val in [*call.args, *(keyword.value for keyword in call.keywords)]:
                    if not isinstance(val, ast.Constant) or not isinstance(val.value, str):
                        continue
                    value = val.value.strip()
                    if len(value) < 3:
                        continue
                    if present(value, current):
                        counts["current_user"] += 1
                    elif present(value, "\n".join(earlier)):
                        counts["earlier_user_only"] += 1
                    else:
                        counts["never_literal_in_user_turns"] += 1
            earlier.append(current)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = {}
    for category in ("base", "long_context"):
        query = args.datasets/f"_{category}.json"
        target = args.datasets/f"possible_answer_{category}.json"
        questions, labels = load(query), load(target)
        report[category] = {
            "cases": len(questions),
            "query_sha256": hashlib.sha256(query.read_bytes()).hexdigest(),
            "ground_truth_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "later_turn_literal_string_arguments": audit_data(questions, labels),
        }
    report["interpretation"] = "User-string occurrence heuristic. Absence is not evidence for tool provenance."
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
