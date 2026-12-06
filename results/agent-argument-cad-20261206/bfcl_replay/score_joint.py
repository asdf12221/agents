from collections import defaultdict
import json
from pathlib import Path

root=Path(__file__).parent
rows=list(map(json.loads,(root/"joint_predictions.jsonl").open()))
lookup=defaultdict(dict)
for r in rows:
    key=tuple(r["key"])
    arms=lookup[key]
    truth,guess=arms.setdefault(r["arm"],({},{}))
    truth.update(r["fields"])
    guess.update(r["guess"])
assert len(lookup)*4==len(rows)
result={}
for label, pairs in (("base",[v for k,v in lookup.items() if "_base_" in k[0]]),
                     ("long_context",[v for k,v in lookup.items() if "_long_context_" in k[0]])):
    result[label]={arm:{
        "n":len(pairs),
        "both":sum(arms[arm][0]==arms[arm][1] for arms in pairs),
        "arg_matches":sum(sum(guess.get(k)==v for k,v in truth.items()) for truth,guess in (arms[arm] for arms in pairs)),
    } for arm in ("independent","joint","joint_bind")}
(root/"joint_summary.json").write_text(json.dumps(result,indent=2)+"\n")
print(result)
