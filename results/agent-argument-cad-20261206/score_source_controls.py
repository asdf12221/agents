import json
from pathlib import Path

root = Path(__file__).parent
rows = [json.loads(row) for row in (root / "source_controls.jsonl").read_text().splitlines()]
assert len(rows) == 144 and len({(row["seed"],row["pinned"]) for row in rows}) == 144
arms = rows[0]["guess"].keys()
report = {}
for label, group in (("latest", [r for r in rows if not r["pinned"]]),
                     ("pinned", [r for r in rows if r["pinned"]])):
    report[label] = {
        "n": len(group),
        **{arm: {"correct": sum(r["guess"][arm] == r["truth"] for r in group),
                 "wins_vs_full": sum(r["guess"][arm] == r["truth"] != r["guess"]["full"]
                                     for r in group),
                 "losses_vs_full": sum(r["guess"][arm] != r["truth"] == r["guess"]["full"]
                                       for r in group)} for arm in arms}
    }
(root / "source_controls_summary.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
