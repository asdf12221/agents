"""Compare format validity, candidate support, and chosen calls at K=8."""
from collections import Counter, defaultdict
import json
from pathlib import Path

root=Path(__file__).parent
files={
  "fixed_schema":"repeat_schema_order.jsonl","shuffled_schema":"permuted_schema_order.jsonl",
  "hot_fixed_schema":"hot_schema_order.jsonl","fixed_first_key":"fixed_first_key.jsonl",
  "varied_first_key":"varied_first_key.jsonl",
}
data={name:{(r["id"],r["turn"],r["step"]):r for r in map(json.loads,(root/file).open())}
    for name,file in files.items()}
native=data["fixed_schema"]
assert len(native)==48 and all(rs.keys()==native.keys() for rs in data.values())
def eq(a,b):
  return json.dumps(a,sort_keys=True)==json.dumps(b,sort_keys=True)
def correct(row):
  return eq(row["selected"]["mbr"],row["truth"])
def any_valid(row):
  return any(v is not None for v in row["pool"])
def oracle(row):
  return any(eq(v,row["truth"]) for v in row["pool"])
report={}
for arm, rows in data.items():
  assert all(eq(r["truth"],native[k]["truth"]) and len(r["pool"])==8 for k,r in rows.items())
  report[arm]={
    "any_valid":sum(map(any_valid,rows.values())),
    "oracle":sum(map(oracle,rows.values())),
    "mbr":sum(map(correct,rows.values())),
    "whole_vote":sum(eq(r["selected"]["whole_vote"],r["truth"]) for r in rows.values()),
    "all_8_max_cap":sum(all(n==(140 if "first_key" in arm else 144) for n in r["token_count"]) for r in rows.values()),
  }
comparisons={}
for a,b in (("shuffled_schema","fixed_schema"),("shuffled_schema","hot_fixed_schema"),
             ("varied_first_key","fixed_first_key")):
  a_rows,b_rows=data[a],data[b]
  pair={}
  for name,fn in (("oracle",oracle),("mbr",correct)):
    forward=[k for k in native if fn(a_rows[k]) and not fn(b_rows[k])]
    backward=[k for k in native if fn(b_rows[k]) and not fn(a_rows[k])]
    pair[name]={"wins":len(forward),"losses":len(backward),
                "wins_where_reference_has_valid":sum(any_valid(b_rows[k]) for k in forward),
                "wins_by_tool":dict(Counter(a_rows[k]["tool"] for k in forward))}
  comparisons[a+"_vs_"+b]=pair
summary={"cases":len(native),"root_scenarios":len({k[0].rsplit("_",1)[-1] for k in native}),
         "metrics":report,"comparisons":comparisons}
(root/"call_order_controls_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary))
