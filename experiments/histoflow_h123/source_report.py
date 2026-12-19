"""Family-paired actor and source contrasts. Does not import a learned detector."""
import argparse,itertools,json,csv
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np


def read(f):return json.loads(f.read_text(encoding="utf8"))


def summary(items,B=5000):
    if not items:return None
    groups=defaultdict(list)
    for g,v in items:groups[g].append(v)
    x=np.asarray([np.mean(v,axis=0) for _,v in sorted(groups.items())],dtype=float)
    result=dict(n=len(items),families=len(x),mean=x.mean(0).tolist())
    if len(x)>1:
        rng=np.random.default_rng(438)
        draws=np.concatenate([x[rng.integers(len(x),size=(125,len(x)))].mean(1) for _ in range(B//125)])
        result["ci95"]=np.quantile(draws,[.025,.975],axis=0).tolist()
    return result


def components(a):
    # Rows are requested target, competing target, requested other, competing other.
    t,r,u,m=np.asarray(a)[:4]
    return np.stack([(t+r-u-m)/2,(t+u-r-m)/2,t-r-u+m,t-r,r-m])


def signal(item):
    code,flag=[np.array(item[k]["series"]) for k in ("code","flag")]
    gap=components(code)-components(flag)
    main=components(code)
    output={k:float(v) for k,v in zip(("entity","source","interaction","target_preference","rival_entity"),gap[:,-1])}
    output.update(margin=item["code"]["margin"],route_margin=item["route_margin"],route_exact=item["route_exact"],
        tool_exact=int(item["choice"]=="correct"),foil=int(item["choice"]=="foil"),
        write_increase=float(code[1,-1]-code[1,0]),
        excess_increase=float(main[4,-1]-main[4,0]),
        mass_field=float((components(code[4:])-components(flag[4:]))[3,-1]))
    return output


def factorial(arms):
    # Y is the preference for digit originally at source 1, in a fixed coordinate frame.
    sums=Counter()
    for (q,v,o),item in arms.items():
        y=q*v*item["code"]["margin"]
        for name,x in zip(("digit","query","source","order","binding","query_order","recency","three_way"),
                          (1,q,v,o,q*v,q*o,-v*o,q*v*o)):
            sums[name]+=x*y/8
    return dict(sums)


def analyze(root):
    settings=read(root/"manifest.json")["settings"]
    if settings["audit"]:raise ValueError("audit-only directory")
    data=defaultdict(list);patterns=defaultdict(Counter);table=[]
    coverage=Counter()
    for i in range(settings["n"]):
        rows=read(root/f"{i:05d}.json")["rows"]
        expected=32 if settings["factorial"] else 8
        if len(rows)!=expected:raise ValueError("partial block")
        family=[]
        for d in range(4):
            arms={(r["q"],r["v"],r["o"]):r for r in rows if r["d"]==d}
            pair=[arms[q,1,1] for q in (1,-1)]
            if pair[0]["history"]!=pair[1]["history"]:raise ValueError("unpaired history")
            a,b=pair
            if d and a["history"]!=history:raise ValueError("different history by depth")
            history=a["history"]
            choices=(a["choice"],b["choice"])
            patterns[d][{("correct","correct"):"both_correct",("foil","foil"):"both_reversed",
                ("correct","foil"):"always_first",("foil","correct"):"always_last"}.get(choices,"other_invalid")]+=1
            events=[]
            for r in pair:
                h=signal(r);events.append(h)
                record=dict(family=i,depth=d,query=r["q"],requested_source=r["source"],choice=r["choice"],**h)
                series=[np.array(r[k]["series"]) for k in ("code","flag")]
                for name,x in zip(("code","flag"),series):
                    data[f"depth{d}/time/{name}"].append((i,components(x)))
                    data[f"depth{d}/layers/{name}"].append((i,components(np.asarray(r[name]["depth"]).T)))
                coverage["rows"]+=1
                if "natural" in r:
                    x=components(r["natural"]["series"])[3]
                    stat=[x[0],x[-1],x[-1]-x[0],int(x[0]<0<x[-1]),int(x[0]>0>x[-1])]
                    for key in ("all",f"d{d}/q{r['q']}"):
                        data[f"natural/{key}/"+r["choice"]].append((i,stat))
                    record.update(natural_pre=float(x[0]),natural_end=float(x[-1]),prefix=r["prefix_hash"])
                    coverage["natural"]+=1
                coverage["replay_drift"]+=int(r.get("replay_drift",False))
                if "exposure" in r:
                    near,far=[v["code"] for v in r["exposure"]]
                    # Margin loss = log p(gold) loss + log p(foil) gain.
                    effect=[far["margin"]-near["margin"],far["gold_logp"]-near["gold_logp"],near["foil_logp"]-far["foil_logp"]]
                    data[f"exposure/d{d}"].append((i,effect))
                table.append(record)
            u={k:float(np.mean([e[k] for e in events])) for k in events[0]}
            u["last_bias"]=(events[1]["margin"]-events[0]["margin"])/2
            u["weakest_margin"]=min(e["margin"] for e in events)
            if len(arms)==8:
                for k,x in factorial(arms).items():u["factor_"+k]=x
            family.append(u)
            for key,val in u.items():data[f"depth{d}/"+key].append((i,val))
        for key in family[0]:
            v=[r[key] for r in family]
            data["direct_minus_chain/"+key].append((i,v[0]-v[-1]))
            data["depth_slope/"+key].append((i,float(np.dot(v,[-1.5,-.5,.5,1.5])/5)))
        data["direct_minus_chain/source_vs_entity"].append((i,
            family[0]["source"]-family[3]["source"]-family[0]["entity"]+family[3]["entity"]))
    results={"settings":settings,"coverage":coverage,"patterns":patterns,"estimates":{k:summary(v) for k,v in data.items()}}
    (root/"summary.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    with (root/"paired.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*(x.keys() for x in table))))
        w.writeheader();w.writerows(table)
    print(coverage)
    for k in ("entity","source","target_preference","interaction","margin","tool_exact","source_vs_entity"):
        print(k,results["estimates"]["direct_minus_chain/"+k])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path)
    analyze(p.parse_args().root)
