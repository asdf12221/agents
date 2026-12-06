from pathlib import Path
import json
import sys


def load(path):
    return list(map(json.loads, path.read_text().splitlines()))


def records(rows, include_swap):
    for row in rows:
        for swap in (False, True) if include_swap else (False,):
            suffix = "_swap" if swap else ""
            top = row["target_top"] != swap
            for arm in ("irrelevant_cut", "target_cut"):
                truth = (arm == "irrelevant_cut") != swap
                item = row["predictions"][arm+suffix]
                yield top, truth, item["margin_yes_minus_no"]


def fit(data):
    values = [score for _, _, score in data]
    thresholds = sorted(set(values+[min(values)-1, 0]))
    return max(thresholds, key=lambda cut:
               (sum((score>cut)==label for _, label, score in data), -abs(cut)))


def report(data, cut):
    good = [score for _,label,score in data if label]
    bad = [score for _,label,score in data if not label]
    return {"n":len(data),
            "accuracy":sum((score>cut)==label for _,label,score in data)/len(data),
            "true_positive_rate":sum(score>cut for score in good)/len(good),
            "false_positive_rate":sum(score>cut for score in bad)/len(bad),
            "auc":sum((g>b)+.5*(g==b) for g in good for b in bad)/(len(good)*len(bad))}


d=Path(sys.argv[1])
dev=list(records(load(d/"predictions.jsonl"),False))
test=list(records(load(d/"role_swap/predictions.jsonl"),True))
overall_cut=fit(dev)
out={"same_threshold":report(test,overall_cut),"same_threshold_value":overall_cut}
for label,top in (("top",True),("bottom",False)):
    selected=[r for r in test if r[0]==top]
    threshold=fit([r for r in dev if r[0]==top])
    out[label]={"raw":report(selected,0),"calibrated":report(selected,threshold),"threshold":threshold}
rows=load(d/"token_selection/predictions.jsonl")
token_summary={}
for method in next(iter(rows))["scores"]["intact"]:
    arms = [{name: score[method] for name,score in row["scores"].items()} for row in rows]
    token_summary[method] = {
        "n":len(arms),
        "tokens":arms[0]["intact"]["visual_tokens"],
        "intact":sum(a["intact"]["said_connected"] for a in arms),
        "unrelated_cut":sum(a["irrelevant_cut"]["said_connected"] for a in arms),
        "target_cut":sum(not a["target_cut"]["said_connected"] for a in arms),
        "paired":sum(a["irrelevant_cut"]["said_connected"] and not a["target_cut"]["said_connected"] for a in arms),
        "avg_margin_change":sum(a["irrelevant_cut"]["margin"]-a["target_cut"]["margin"] for a in arms)/len(arms),
    }
(d/"methodology_audit.json").write_text(json.dumps(out,indent=2)+"\n")
(d/"token_selection/summary.json").write_text(json.dumps(token_summary,indent=2)+"\n")
print(json.dumps({"response_criterion":out,"token_budget":token_summary},indent=2))
