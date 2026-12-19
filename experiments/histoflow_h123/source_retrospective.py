"""Descriptive contrasts from committed reports; optional within-family reanalysis of old trace caches."""
import argparse,json,csv
from pathlib import Path
import numpy as np
from source_report import components,summary,read
from collections import defaultdict


def existing(root,out):
    rows=[]
    for f in sorted(root.glob("*/*/reports/E07_prefix.json")):
        data=read(f);ev=read(f.with_name("E08_recruitment.json"))
        for mode in ("copy","mapped"):
            v=np.array(ev[mode]["mean"])
            e,s,k,_,_=components(v)
            effects=[data[mode+"/"+level]["mean"][-1] for level in ("direct","similar","route","chain")]
            rows.append([f.parents[2].name,f.parents[1].name,mode,data[mode]["families"],*effects,
                         effects[0]-effects[-1],effects[2]-effects[-1],e[2],s[2],k[2],
                         np.exp(v[1,2]-v[3,2])])
    if not rows:raise ValueError("expected results/counterflow containing model/run/reports")
    with out.open("w",encoding="utf-8-sig",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(["model","run","task","families","direct","similar","one_hop","three_hops",
                    "direct_minus_three","one_minus_three","entity_gain","source_gain","interaction_gain",
                    "rival_vs_other_growth_ratio"])
        w.writerows(rows)
    print("report rows",len(rows))


def cached(root,out):
    rows=read(root/"flow"/"rows.json")
    bins=defaultdict(list);paired=defaultdict(dict);natural=defaultdict(list)
    for r in rows:
        if r["split"]!="test" or r["condition"]!="conflict":continue
        group=r["family"];label=r["mode"]+"/"+r["level"]
        with np.load(root/"trace"/(r["file"]+".npz")) as f:
            def curve(key):
                v=f[key].clip(1e-12).astype(float)
                return components(np.log(v[len(v)//2:]).mean(0))
            diff=np.mean([curve(s+"_code")[:,-1]-curve(s+"_flag")[:,-1] for s in ("early","late")],axis=0)
            bins[label].append((group,diff))
            paired[group,r["mode"],r["side"]][r["level"]]=diff
            if "natural" in f:
                p=curve("natural")[3]
                values=[p[0],p[-1],p[-1]-p[0],float(p[0]<0<p[-1]),float(p[0]>0>p[-1])]
                natural[label+"/"+r["choice"]].append((group,values))
                natural[r["mode"]+"/"+r["choice"]].append((group,values))
    for (g,mode,side),z in paired.items():
        if "chain" not in z:continue
        for ref in ("similar","route","direct"):
            if ref in z:bins[mode+"/"+ref+"_minus_chain"].append((g,z[ref]-z["chain"]))
    if not bins:raise ValueError("no test conflicts")
    result={"field":{k:summary(v) for k,v in bins.items()},"natural":{k:summary(v) for k,v in natural.items()}}
    out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("out",type=Path);p.add_argument("--cached",action="store_true")
    a=p.parse_args();a.out.parent.mkdir(parents=True,exist_ok=True)
    (cached if a.cached else existing)(a.root,a.out)
