"""Score equal-budget argument schema order experiments."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

root=Path(__file__).parent
def key(r):
    return r["id"],r["turn"],r["step"]
def canon(x):
    return json.dumps(x,sort_keys=True)
def correct(candidate,row):
    return canon(candidate)==canon(row["truth"])
def oracle(row):
    return any(correct(x,row) for x in row["pool"])
def report(rows):
    return {"n":len(rows),
            "any_valid":sum(any(x is not None for x in r["pool"]) for r in rows),
            "mean_unique_valid":mean(len({canon(x) for x in r["pool"] if x is not None}) for r in rows),
            "oracle":sum(map(oracle,rows)),
            "whole_vote":sum(correct(r["selected"]["whole_vote"],r) for r in rows),
            "mbr":sum(correct(r["selected"]["mbr"],r) for r in rows),
            "sample_tokens_mean":mean(sum(r["token_count"]) for r in rows),
            "samples_reaching_144":sum(sum(n==144 for n in r["token_count"]) for r in rows)}
by_mode={m:{key(r):r for r in map(json.loads,(root/f"{m}_schema_order.jsonl").open())}
         for m in ("repeat","permuted")}
a,b=by_mode.values()
assert len(a)==48 and b.keys()==a.keys()
for k in a:
    assert canon(a[k]["truth"])==canon(b[k]["truth"])
report_out={m:report(list(rs.values())) for m,rs in by_mode.items()}
report_out["pairs"]={}
for field,check in (("oracle", oracle),("whole_vote",lambda r:correct(r["selected"]["whole_vote"],r)),
                    ("mbr",lambda r:correct(r["selected"]["mbr"],r))):
    report_out["pairs"][field]={
       "permutation_wins":sum(check(b[k]) and not check(a[k]) for k in a),
       "repetition_wins":sum(check(a[k]) and not check(b[k]) for k in a)}
(root/"schema_order_summary.json").write_text(json.dumps(report_out,indent=2)+"\n")
print(json.dumps(report_out))
