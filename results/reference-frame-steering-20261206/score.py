"""Score dev-selected reference-frame interventions on held-out scene pairs."""
from collections import Counter
import json
from pathlib import Path
import random
from statistics import mean
import sys


def correct(view,method):
    scores=view["logits"][method]
    return int(scores[1]>scores[0])==view["answer"]


def metrics(rows,method):
    outcomes=[[correct(view,method) for view in row["views"]] for row in rows]
    return {"pairs":len(outcomes),"both_correct":sum(all(x) for x in outcomes),
            "questions":sum(map(len,outcomes)),"correct":sum(sum(x) for x in outcomes)}


def rank_dev(rows,methods):
    best=max(methods,key=lambda name:(metrics(rows,name)["both_correct"],metrics(rows,name)["correct"]))
    return best


def compare(rows,method,ref):
    flags=[(all(correct(v,method) for v in r["views"]),
            all(correct(v,ref) for v in r["views"])) for r in rows]
    differences=[int(x)-int(y) for x,y in flags]
    rng=random.Random(20261206)
    boot=sorted(mean(rng.choices(differences,k=len(differences))) for _ in range(6000))
    return {"pair_wins":differences.count(1),"pair_losses":differences.count(-1),
            "pair_delta":mean(differences),"bootstrap_95":[boot[149],boot[5849]],
            "question_repairs":sum(correct(v,method) and not correct(v,ref)
                                   for r in rows for v in r["views"]),
            "question_regressions":sum(correct(v,ref) and not correct(v,method)
                                      for r in rows for v in r["views"])}


def main():
    root=Path(sys.argv[1])
    rows=[json.loads(line) for path in sorted(root.glob("predictions-*.jsonl"))
          for line in path.read_text().splitlines() if line]
    dev=[r for r in rows if r["partition"]=="dev"]
    test=[r for r in rows if r["partition"]=="test"]
    assert len(rows)==len({r["id"] for r in rows})==120
    assert len(dev)==24 and len(test)==96
    assert Counter(r["category"] for r in test)=={
        "orientation_in_front_of":48,"orientation_on_the_left":48}
    methods=list(rows[0]["views"][0]["logits"])
    assert all(len(r["views"])==2 and all(list(v["logits"])==methods for v in r["views"])
               for r in rows)
    pcd=rank_dev(dev,[name for name in methods if name.startswith("pcd_")])
    steering=rank_dev(dev,[name for name in methods if name.startswith("steer_")])
    report={"dev_selected":{"pcd":pcd,"steering":steering},
            "dev":{method:metrics(dev,method) for method in methods},
            "heldout":{method:metrics(test,method) for method in methods},
            "heldout_by_relation":{cat:{m:metrics([r for r in test if r["category"]==cat],m)
                                   for m in ("vanilla","paraphrase_mean",pcd,steering)}
                                   for cat in sorted({r["category"] for r in test})},
            "paired_comparison":{"steering_vs_vanilla":compare(test,steering,"vanilla"),
                                 "steering_vs_pcd":compare(test,steering,pcd),
                                 "steering_vs_paraphrase_mean":compare(test,steering,"paraphrase_mean")}}
    (root/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:{m:report[k][m] for m in ("vanilla","paraphrase_mean",pcd,steering)}
                      for k in ("dev","heldout")} | {"selected":report["dev_selected"],
                     "paired_comparison":report["paired_comparison"]}))


if __name__=="__main__":
    main()

