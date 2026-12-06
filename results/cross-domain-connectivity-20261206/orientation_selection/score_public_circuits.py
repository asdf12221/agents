import json
from pathlib import Path

root = Path(__file__).parent
rows = [json.loads(row) for row in (root / "public_circuits.jsonl").read_text().splitlines()]
assert len(rows) == 48 and len({row["id"] for row in rows}) == 48
def correct(row, arm):
    logits = row["logits"][arm]
    return row["labels"][max(range(len(logits)), key=logits.__getitem__)] == row["truth"]
results = {
    "n": len(rows),
    "zero_shot_reformatted": True,
    "source": "https://github.com/princeton-vl/vlmtunnel/tree/main/datasets/circuits-singlecolor/with_fs",
    "archive_sha256": "a62766fd5d4fb32f2a5babb0dce250bff22ac35c9b6f3416e2bed021f9675fc5",
    "arms": {arm: {
        "correct": sum(correct(row, arm) for row in rows),
        "wins_vs_native": sum(correct(row, arm) and not correct(row, "0") for row in rows),
        "losses_vs_native": sum(not correct(row, arm) and correct(row, "0") for row in rows),
    } for arm in rows[0]["logits"]}
}
(root / "public_circuits_summary.json").write_text(json.dumps(results, indent=2) + "\n")
print(json.dumps(results))
