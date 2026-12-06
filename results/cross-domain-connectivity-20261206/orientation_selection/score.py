import json
from pathlib import Path
from math import comb
data = [json.loads(row) for row in Path(__file__).with_name("predictions.jsonl").read_text().splitlines()]
assert len(data) == 72
keys = data[0]["scores"]["target_cut"].keys()
def both(row, method):
    return row["scores"]["target_cut"][method] <= 0 < row["scores"]["irrelevant_cut"][method]
def metrics(rows):
    return {method: {
        "both": sum(both(row, method) for row in rows),
        "target_cut": sum(row["scores"]["target_cut"][method] <= 0 for row in rows),
        "irrelevant_cut": sum(row["scores"]["irrelevant_cut"][method] > 0 for row in rows)
    } for method in keys}
def comparison(reference):
    win = sum(both(row, "target_bottom") and not both(row, reference) for row in data)
    loss = sum(both(row, reference) and not both(row, "target_bottom") for row in data)
    p = min(1, 2 * sum(comb(win + loss, k) for k in range(min(win, loss) + 1)) / (2 ** (win + loss)))
    return {"win": win, "loss": loss, "mcnemar_exact_p": p}
res = {"n": len(data), "all": metrics(data), "by_gap": {
    gap: metrics([row for row in data if row["gap"] == gap]) for gap in (5, 13, 29)
}, "paired": {ref: comparison(ref) for ref in ("native", "mean", "max_confidence")}}
Path(__file__).with_name("summary.json").write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps(res["all"]))
