import json
from pathlib import Path

root = Path(__file__).parent
rows = [json.loads(row) for row in (root / "observation_order.jsonl").read_text().splitlines()]
assert len(rows) == 144 and len({(row["seed"],row["pinned"]) for row in rows}) == 144
report = {}
for label, group in (
    ("latest_all", [r for r in rows if not r["pinned"]]),
    ("latest_evidence_first", [r for r in rows if not r["pinned"] and r["seed"] % 2 == 0]),
    ("latest_evidence_last", [r for r in rows if not r["pinned"] and r["seed"] % 2 == 1]),
    ("pinned", [r for r in rows if r["pinned"]]),
):
    report[label] = {
        "n": len(group),
        "correct": {arm: sum(r["guess"][arm] == r["truth"] for r in group) for arm in rows[0]["guess"]},
    }
(root / "observation_order_summary.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
