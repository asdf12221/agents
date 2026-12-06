"""Aggregate paired BFCL replay evaluation, clustering by underlying scenario."""
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean


def score(rows):
    return {arm:{
        "n":len(group),
        "correct":sum(u["correct"] for u in group),
        "support":sum(u["support"] for u in group),
        "correct_given_support":sum(u["correct"] and u["support"] for u in group),
        "mean_prompt_tokens":round(mean(u["tokens"] for u in group),1),
    } for arm, group in partition(rows,"arm").items()}


def partition(rows, key):
    grouped=defaultdict(list)
    for row in rows:
        grouped[row[key]].append(row)
    return grouped


def effects(rows, ref):
    lookup=defaultdict(dict)
    for r in rows:
        ident=(r["id"],r["turn"],r["step"],r["field"])
        lookup[ident][r["arm"]]=r["correct"]
    by_task=defaultdict(list)
    for key,correct in lookup.items():
        by_task[key[0].rsplit("_",1)[-1]].append(int(correct["schema"])-int(correct[ref]))
    groups=list(by_task.values())
    rng=random.Random(1147)
    draws=[]
    for i in range(4000):
        sampled=rng.choices(groups,k=len(groups))
        draws.append(sum(sum(a) for a in sampled)/sum(map(len,sampled)))
    draws.sort()
    changes=[i for group in groups for i in group]
    return {"clusters":len(groups),"delta":mean(changes),"ci95":[draws[99],draws[3899]],
            "wins":changes.count(1),"losses":changes.count(-1)}


def main():
    root=Path(__file__).parent
    rows=[]
    expected={"base":167,"long_context":161}
    for split, count in expected.items():
        arm_rows=[json.loads(l) for l in (root/f"{split}_predictions.jsonl").open()]
        assert len(arm_rows)==count*4
        rows.extend(arm_rows)
    res={"combined":score(rows),"by_split":{name:score(group) for name,group in partition(rows,"split").items()},
         "schema_effect":{arm:effects(rows,arm) for arm in ("recent","bm25","full_40")}}
    (root/"argument_eval_summary.json").write_text(json.dumps(res,indent=2)+"\n")
    print(json.dumps(res))


if __name__=="__main__":
    main()
