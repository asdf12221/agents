"""Outcome-blind primary cohorts, enriched cases separate, observed flip budgets."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import numpy as np
from design import file_hash,dump
from datasets_h123 import load
from cf_report import avg,auc,corr


def summarize(items):
    return {k:avg(v,True) for k,v in items.items()}


def walk(flow,root):
    rows=load(flow/"rows.json");m=load(root/"manifest.json")
    if file_hash(flow/"flow.npz")!=m.get("sha",m.get("flow_hash")): raise ValueError("wrong flow")
    for i,r in enumerate(rows):
        if r["condition"]!="conflict":continue
        c="primary" if r["family"] in m["primary"] else "enriched" if r["group"] in m["extra"] else None
        if not c:continue
        x=load(root/f"{i}.json")
        if x["index"]!=i or x["cohort"]!=c or r["split"]!="test": raise ValueError("misaligned")
        yield i,r,c,x


def utility(rank):
    v=rank["candidates"]
    delta=np.array([r["delta"] for r in v])
    good=rank["baseline"]=="correct"
    assert set(delta.tolist())<=({0,-1} if good else {0,1})
    gain={k:int(delta[np.argmax([r[k] for r in v])]) for k in ("pred","mass","norm")}
    gain.update(random_expected=float(delta.mean()),best=int(delta.max()),last=int(delta[-1]))
    return gain


def interaction(p):
    a,b,c,d=[p["pair"+s] for s in ("00","10","01","11")]
    ok=[int(x["choice"]=="correct") for x in [a,b,c,d]]
    eligible=int(all(ok[:3]))
    return [*ok,eligible,eligible*(1-ok[3]),eligible*int(d["choice"]=="foil"),
            b["margin"]+c["margin"]-a["margin"]-d["margin"],
            d["conditional"]-b["conditional"]-c["conditional"]+a["conditional"]]


def cases(flow,root,out):
    sums=defaultdict(list);hits=defaultdict(list);risk=defaultdict(list)
    combos=defaultdict(list);counts=defaultdict(Counter)
    with np.load(flow/"flow.npz") as f:
        sensitivity=f["sensitivity"][:,-1,0]; abnormal=f["conditional"][:,-1,0]
    for i,r,c,entry in walk(flow,root):
        g=r["family"];p=entry["pressure"]
        if "ranking" in entry:
            u=utility(entry["ranking"])
            for name,v in u.items():
                sums[c+"/"+name].append((g,[v,max(v,0),max(-v,0)]))
                if u["best"]==1:hits[c+"/"+name].append((g,float(v==1)))
            for name in ("mass","norm","random_expected","last"):
                sums[c+"/advantage_vs_"+name].append((g,u["pred"]-u[name]))
            counts[c]["baseline_errors"]+=int(r["choice"]!="correct")
            counts[c]["recoverable"]+=u["best"]
            counts[c]["total"]+=1
        combos[c].append((g,interaction(p)))
        if r["choice"]=="correct":
            for tag in ("rival1","rival3","swap"):
                control=p["trusted"+tag[-1]] if tag!="swap" else {"margin":r["margin"]["early_code"],"choice":"correct"}
                t=p[tag]
                risk[c+"/"+tag].append((g,int(t["choice"]!="correct"),int(t["choice"]=="foil"),
                   control["margin"]-t["margin"],int(control["choice"]!="correct"),sensitivity[i],abnormal[i]))
    report={}
    for name,items in risk.items():
        g,y,foil,loss,control,s,a=map(np.asarray,zip(*items))
        report[name]=dict(rates=avg([(k,[e,f,u,e-u,v]) for k,e,f,v,u,_,_ in items],True),
            sensitivity_auc=auc(y,s,g),anomaly_auc=auc(y,a,g),foil_auc=auc(foil,s,g),
            sensitivity_margin_rho=corr(s,loss),anomaly_margin_rho=corr(a,loss))
    dump(out/"E17_ranking.json",dict(coverage=counts,utility=summarize(sums),hit_when_recoverable=summarize(hits)))
    dump(out/"E18_vulnerability.json",report)
    dump(out/"E19_composition.json",{k:dict(group_means=avg(v,True),
        eligible=sum(int(x[4]) for _,x in v),new_errors=sum(int(x[5]) for _,x in v),
        new_foil=sum(int(x[6]) for _,x in v)) for k,v in combos.items()})


def boundary(flow,root,out):
    curves=defaultdict(list);events=defaultdict(Counter);pairs=defaultdict(list)
    for i,r,c,x in walk(flow,root):
        grouped=defaultdict(list)
        for t in x["trials"]:grouped[t["layer"],t["stage"],t["arm"]].append(t)
        for (l,s,name),items in grouped.items():
            success=x["base"]["margin"]>0
            key=f"{c}/L{l}/S{s}/{name}/"+("break" if success else "rescue")
            flips=[]; free=[]
            for t in sorted(items,key=lambda v:v["dose"]):
                flips.append((t["margin"]>0)!=success)
                curves[key+"/"+str(t["dose"])].append((r["family"],[int(flips[-1]),int(any(flips)),t["gain"]]))
                if "free" in t:
                    changed=(t["free"]=="correct")!=(x["free_base"]=="correct")
                    free.append(changed)
                    fk=f"{c}/L{l}/free/{name}/"+("break" if x["free_base"]=="correct" else "rescue")
                    curves[fk+"/"+str(t["dose"])].append((r["family"],[int(changed),int(any(free))]))
                if name=="fm":
                    for ref in ("reverse","ridge","random"):
                        for u in grouped.get((l,s,ref),[]):
                            if t["dose"]==u["dose"]:
                                delta=[t["gain"]-u["gain"]]
                                if "free" in t: delta.append(int(t["free"]=="correct")-int(u["free"]=="correct"))
                                pairs[key+"/"+str(t["dose"])+"/vs_"+ref].append((r["family"],delta))
            events[key]["total"]+=1
            events[key]["censored"]+=int(not any(flips))
            events[key]["returned"]+=int(any(flips) and not flips[-1])
    dump(out/"E22_window.json",dict(curves=summarize(curves),coverage=events,paired_fm=summarize(pairs)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("flow",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--cases",type=Path);p.add_argument("--edit",type=Path)
    a=p.parse_args()
    if not a.cases and not a.edit:p.error("supply --cases or --edit")
    a.out.mkdir(parents=True,exist_ok=True)
    if a.cases:cases(a.flow,a.cases,a.out)
    if a.edit:boundary(a.flow,a.edit,a.out)
