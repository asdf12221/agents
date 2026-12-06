import json
from pathlib import Path
from statistics import mean
import random

root=Path(__file__).parent
rows=list(map(json.loads,(root/"predictions.jsonl").open()))
assert len(rows)==96 and len({u["table_id"] for u in rows})==96
arms=tuple(rows[0]["first"])
def correct(row,placement,method):
    scores=row[placement][method]
    return max(range(len(scores)),key=scores.__getitem__)==row["answer"]
def both(row,arm):
    return correct(row,"first",arm) and correct(row,"last",arm)
main={arm:{
        "first_correct":sum(correct(row,"first",arm) for row in rows),
        "last_correct":sum(correct(row,"last",arm) for row in rows),
        "correct_on_both":sum(both(row,arm) for row in rows),
        "only_one_correct":sum(correct(row,"first",arm)!=correct(row,"last",arm) for row in rows),
    } for arm in arms}
paired={}
for arm in arms[1:]:
    d=[int(both(row,arm))-int(both(row,"native")) for row in rows]
    rng=random.Random(941)
    stats=sorted(mean(rng.choices(d,k=len(d))) for _ in range(4000))
    paired[arm]={"delta_vs_native":mean(d),"ci95":[stats[99],stats[3899]]}
res={"n_unique_tables":len(rows),"metrics":main,"paired_effects":paired,
     "condition":"Public test tables, known return column, one matching row, at least four options."}
(root/"summary.json").write_text(json.dumps(res,indent=2)+"\n")
print(json.dumps(res))
