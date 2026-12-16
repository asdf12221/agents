"""M9/10: aggregate paired binary predictions across training seeds before bootstrap."""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from evidence import contrast
from core_common import holm_bonferroni


def audit(paths,reps=10000):
    by_arm=defaultdict(list)
    reference=None
    for path in paths:
        records=json.loads(path.read_text(encoding="utf8"))
        if reference is None: reference=set(records)
        if set(records)!=reference or "vanilla" not in records: raise ValueError("inconsistent arms")
        for arm,rows in records.items():
            data={}
            for r in rows:
                k=(str(r["sample_id"]),str(r["seed_id"]),r["view"])
                if k in data: raise ValueError("duplicate")
                data[k]=r
            by_arm[arm].append(data)
    base=by_arm.pop("vanilla")
    keys=set(base[0])
    if not keys or any(keys!=set(d) for data in [base,*by_arm.values()] for d in data):
        raise ValueError("unpaired records")
    if any(len({d[k]["beh_acc"] for d in base})>1 for k in keys):
        raise ValueError("Vanilla behavior differs between training seeds")
    pairs=sorted({k[:2] for k in keys})
    if len(set(i for i,g in pairs))!=len(pairs) or keys!={(i,g,v) for i,g in pairs for v in ("clean","polluted")}:
        raise ValueError("missing views or inconsistent seed mapping")
    groups=[g for _,g in pairs]
    out={}
    for arm,runs in by_arm.items():
        stats={}; effects=[]
        for v in ("clean","polluted"):
            index=[(i,g,v) for i,g in pairs]
            diff=np.array([[r[k]["beh_acc"]-b[k]["beh_acc"] for k in index] for r,b in zip(runs,base)])
            effects.append(diff.mean(0))
            stats[v]={"delta":contrast(effects[-1],groups,reps),
                "mean_harm":float((diff<0).mean()),"mean_repair":float((diff>0).mean()),
                "per_run_delta":diff.mean(1).tolist()}
        stats["net"]={str(pi):contrast((1-pi)*effects[0]+pi*effects[1],groups,reps)
                      for pi in (.01,.05,.1,.2,.3,.5,.8,1.)}
        out[arm]=stats
    if len(set(groups))>1:
        ps=holm_bonferroni([x["polluted"]["delta"]["p_two_sided"] for x in out.values()])
        for v,p in zip(out.values(),ps): v["polluted"]["adjusted_p"]=float(p)
    return {"files":[str(p) for p in paths],"n_samples":len(pairs),"n_groups":len(set(groups)),"arms":out}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--paths",nargs="+",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    r=audit(a.paths)
    with a.out.open("x",encoding="utf8") as f: json.dump(r,f,indent=2)
