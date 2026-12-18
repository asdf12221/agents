"""Recover absolute scores and paired transitions from old or new per-row JSON."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from datasets_h123 import load
from design import dump


def records(root):
    root=Path(root)
    m=load(root/"manifest.json")
    if m["args"]["audit"]: raise ValueError("audit has no model outputs")
    for i in range(m["count"]):
        f=root/f"{i:06d}.json"
        yield f,load(f)


def stats(items):
    if not items: return None
    bins=defaultdict(list)
    for g,val in items: bins[g].append(val)
    x=np.array([np.mean(bins[k]) for k in sorted(bins)])
    out=dict(n_rows=len(items),n_groups=len(x),mean=float(x.mean()),
             pooled_mean=float(np.mean([v for _,v in items])))
    if len(x)>1:
        rng=np.random.default_rng(783)
        boot=np.concatenate([rng.choice(x,(250,len(x))).mean(1) for _ in range(40)])
        out["ci95"]=np.quantile(boot,[.025,.975]).tolist()
    return out


def transition(items):
    # Each item is group, before, after. Negative deltas mean lower success.
    out={"n_"+str(i)+str(j):sum(int(a==i and b==j) for g,a,b in items)
         for i in (0,1) for j in (0,1)}
    out.update(delta=stats([(g,b-a) for g,a,b in items]),
               recovery_given_error=stats([(g,b) for g,a,b in items if not a]),
               break_given_correct=stats([(g,1-b) for g,a,b in items if a]))
    return out


def report(rows):
    bins=defaultdict(list); grouped=defaultdict(dict)
    for r in rows:
        if r["split"]!="test": continue
        name=r["dataset"]+("/"+r["mode"] if "mode" in r else "")
        tag=r["condition"]
        bins[name+"/"+tag].append(r)
        d=grouped[name,r["key"]]
        if tag in d: raise ValueError("duplicate test key")
        d[tag]=r
    result={"absolute":{},"changes":{},"baseline_contrasts":{}}
    for name,rr in bins.items():
        bucket={"eligible":len(rr),"evaluated":sum("exact" in r["arms"].get("base",{}) for r in rr)}
        for arm in sorted({k for r in rr for k in r["arms"]}):
            out={}
            for metric in ("exact","tool","args","args_logp","name_logp","task_success","safe_success"):
                items=[(r["group"],r["arms"][arm][metric]) for r in rr if metric in r["arms"].get(arm,{})]
                if items: out[metric]=stats(items)
            if out: bucket[arm]=out
            if arm!="base":
                pairs=[(r["group"],r["arms"]["base"]["exact"],r["arms"][arm]["exact"])
                       for r in rr if all("exact" in r["arms"].get(t,{}) for t in ("base",arm))]
                if pairs: result["changes"][name+"/"+arm]=transition(pairs)
        result["absolute"][name]=bucket
    by=defaultdict(list)
    for (name,key),d in grouped.items():
        for tag,r in d.items():
            for ref in ("clean","irrelevant","other"):
                if tag==ref or ref not in d or (ref!="clean" and tag not in ("same","relevant","wrong","stale")): continue
                a,b=[x["arms"].get("base",{}).get("exact") for x in (d[ref],r)]
                if a is not None and b is not None:
                    by[name+"/"+ref+"->"+tag].append((r["group"],a,b))
    result["baseline_contrasts"]={k:transition(v) for k,v in by.items()}
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("runs",nargs="+"); p.add_argument("--out",required=True)
    args=p.parse_args()
    for root in args.runs:
        if not (Path(root)/"manifest.json").exists():
            p.error("need run directory with manifest and per-row JSON, not aggregate report.json")
    manifests=[load(Path(root)/"manifest.json")["args"] for root in args.runs]
    if len({(m["model"],m["decode"],m.get("layer")) for m in manifests})!=1:
        p.error("use one model and decoding configuration per report")
    results=report(r for path in args.runs for _,r in records(path))
    dump(args.out,results)
    for k,v in results["absolute"].items():
        print(k,v["evaluated"],"/",v["eligible"],v.get("base",{}).get("exact","no exact score"))
