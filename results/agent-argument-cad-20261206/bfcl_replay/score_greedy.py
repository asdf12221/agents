import json
from collections import defaultdict
from pathlib import Path

root=Path(__file__).parent
keys=lambda r:(r["id"],r["turn"],r["step"],r["tool"])
sampled={keys(r):r for p in (root/"base_mbr.jsonl",root/"long_context_mbr.jsonl") for r in map(json.loads,p.open())}
greedy={keys(r):r for r in map(json.loads,(root/"greedy_calls.jsonl").open())}
assert len(greedy)==len(sampled)==112 and greedy.keys()==sampled.keys()
def eq(x,y):
    return json.dumps(x,sort_keys=True)==json.dumps(y,sort_keys=True)
result=defaultdict(lambda:defaultdict(int))
for key, r in greedy.items():
    truth=r["truth"]
    s=sampled[key]
    assert eq(s["truth"],truth)
    g=eq(r["candidate"],truth)
    m=eq(s["selected"]["mbr"],truth)
    for split in (r["split"],"combined"):
        result[split]["n"]+=1
        result[split]["greedy"]+=g
        result[split]["mbr"]+=m
        result[split]["mbr_wins"]+=m and not g
        result[split]["greedy_wins"]+=g and not m
        result[split]["greedy_valid"]+=r["candidate"] is not None
(root/"greedy_comparison_summary.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result))
