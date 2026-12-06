import json
from pathlib import Path
from collections import defaultdict
from statistics import mean
import random

root=Path(__file__).parent


def canon(obj):
    return json.dumps(obj,sort_keys=True)


def exact(value,truth):
    return canon(value)==canon(truth)


def field_acc(value,truth):
    return sum(k in value and exact(value[k],v) for k,v in truth.items()) / len(truth) if value else 0


def outcome(rows):
    result={"n":len(rows), "mean_unique_valid":mean(len({canon(x) for x in r["pool"] if x is not None}) for r in rows),
            "oracle":sum(any(exact(x,r["truth"]) for x in r["pool"]) for r in rows),
            "valid_pool_contains_call":sum(any(x is not None for x in r["pool"]) for r in rows)}
    for arm in rows[0]["selected"]:
        result[arm]={
            "whole":sum(exact(r["selected"][arm],r["truth"]) for r in rows),
            "mean_field_accuracy":mean(field_acc(r["selected"][arm],r["truth"]) for r in rows),
            "assembled_unseen":sum(r["selected"][arm] is not None and
                                   not any(exact(x,r["selected"][arm]) for x in r["pool"]) for r in rows),
        }
    return result


def paired(rows):
    by_task=defaultdict(list)
    for r in rows:
        scores=[int(exact(r["selected"][x],r["truth"])) for x in ("mbr","whole_vote")]
        by_task[r["id"].rsplit("_",1)[-1]].append(scores[0]-scores[1])
    groups=list(by_task.values())
    rng=random.Random(772)
    draws=[]
    for i in range(3000):
        boot=rng.choices(groups,k=len(groups))
        draws.append(sum(sum(x) for x in boot)/sum(map(len,boot)))
    draws.sort()
    return {"clusters":len(groups),"delta":mean(x for g in groups for x in g),"ci95":[draws[74],draws[2924]]}


splits={name:list(map(json.loads,(root/f"{name}_mbr.jsonl").open())) for name in ("base","long_context")}
assert all(len(x)==56 for x in splits.values())
all_rows=[x for rs in splits.values() for x in rs]
res={**{s:outcome(v) for s,v in splits.items()},"combined":outcome(all_rows),
     "mbr_vs_whole_vote":paired(all_rows)}
(root/"call_mbr_summary.json").write_text(json.dumps(res,indent=2)+"\n")
print(json.dumps(res))
