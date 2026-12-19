"""Per-example check on old saved maps. Never choose a layer using the analyzed outcome."""
from pathlib import Path
import argparse
from collections import defaultdict
import numpy as np
from source_report import summary,read
from design import dump


def calculate(grid,flow,out,anchor):
    rows=read(flow/"rows.json");meta=read(grid/"E15_E16_summary.json")
    n=meta["layers"]
    if anchor is None:anchor={27:20,35:24}[n]
    if not 0<=anchor<n-1:raise ValueError("invalid anchor")
    t=meta["tokens"];same=[i for i,s in enumerate(t[:-1]) if s==t[-1]]
    if not same:raise ValueError("no punctuation match")
    strict=set(meta["effective_rows"]);data=defaultdict(list)
    for i,r in enumerate(rows):
        if r["split"]!="test" or r["condition"]!="conflict":continue
        with np.load(grid/f"{i}_maps.npz") as z:
            a,b=z["to_contrast"],z["to_control"]
            k=anchor
            contrast=a[k,-1]-a[k,same].mean()
            control=b[k,-1]-b[k,same].mean()
            entry=[a[k,-1],a[k+1,-1],a[k+1,-1]-a[k,-1],int(a[k,-1]<0<a[k+1,-1]),
                   contrast,control,contrast-control,int(a[k,-1]==a.min())]
        labels=["all",r["mode"],r["mode"]+"/"+r["level"]]
        if i in strict:labels.extend(["strict/"+r["choice"],"strict/"+r["choice"]+"/side"+str(r["side"])])
        for tag in labels:data[tag].append((r["family"],entry))
    dump(out,dict(anchor=anchor,punctuation=same,estimates={k:summary(v) for k,v in data.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("grid",type=Path);p.add_argument("flow",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--anchor",type=int)
    a=p.parse_args();calculate(a.grid,a.flow,a.out,a.anchor)
