"""Inspect same-call argument interference after evidence retrieval."""
from collections import Counter,defaultdict
import json
from pathlib import Path


def main():
    root=Path(__file__).parent
    predictions={
        (r["id"],r["turn"],r["step"],r["field"]):r
        for split in ("base","long_context")
        for r in map(json.loads,(root/f"{split}_predictions.jsonl").open())
        if r["arm"]=="bm25"
    }
    groups=defaultdict(list)
    for key, prediction in predictions.items():
        groups[key[:-1]].append(prediction)
    report={}
    for label, rows in (("base",[a for a in groups.values() if a[0]["split"]=="base"]),
                        ("long_context",[a for a in groups.values() if a[0]["split"]=="long_context"])):
        metrics=Counter()
        examples=[]
        for group in rows:
            if len(group)!=2 or len({str(r["truth"]).casefold() for r in group})!=2:
                continue
            a,b=group
            crossed_a=str(b["truth"]).casefold()==a["prediction"]
            crossed_b=str(a["truth"]).casefold()==b["prediction"]
            both=a["correct"] and b["correct"]
            metrics.update({"pairs":1,"both_exact":int(both),"field_copies_sibling":int(crossed_a or crossed_b),
                            "pair_swapped":int(crossed_a and crossed_b),
                            "both_same_output":int(a["prediction"]==b["prediction"])})
            examples.append({"id":a["id"],"tool":a["tool"],"fields":[a["field"],b["field"]],
                             "step":a["step"],"turn":a["turn"],"exact":both,
                             "copies_sibling":crossed_a or crossed_b,"swapped":crossed_a and crossed_b})
        report[label]={"metrics":dict(metrics),"pairs":examples}
    (root/"paired_slots_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v["metrics"] for k,v in report.items()}))


if __name__=="__main__":
    main()
