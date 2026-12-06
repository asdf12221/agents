import json
from pathlib import Path
from statistics import mean

here = Path(__file__).parent
data = [json.loads(row) for row in (here/"decoder_patch.jsonl").read_text().splitlines()]
assert len(data) == 36
pairs = {}
for observation in data:
    vals = observation["scores"]
    key = lambda r: (r["encoder_target_top"], r["decoder_target_top"], r["strength"])
    target = {key(row): row["margin"] for row in vals["target_cut"]}
    decoy = {key(row): row["margin"] for row in vals["irrelevant_cut"]}
    for arm in target:
        pairs.setdefault(arm, []).append((target[arm], decoy[arm]))
report = []
for (src, dst, strength), vals in sorted(pairs.items()):
    report.append({
        "encoder": "upper" if src else "lower",
        "decoder": "upper" if dst else "lower",
        "strength": strength,
        "both_correct": sum(t <= 0 < d for t, d in vals),
        "critical_correct": sum(t <= 0 for t, _ in vals),
        "irrelevant_correct": sum(d > 0 for _, d in vals),
        "separation": round(mean(d-t for t, d in vals), 3),
        "auc": round(sum(d>t for _,d in vals for t,_ in vals)/len(vals)**2, 3)
    })
(here/"decoder_patch_summary.json").write_text(json.dumps(report, indent=2)+"\n")
print(json.dumps(report))
