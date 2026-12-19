"""Matched recovery across models. Compare the same tasks, including failures."""
from pathlib import Path
import argparse,itertools
import numpy as np
from datasets_h123 import load
from design import dump
from cf_report import avg,classify


def data(root):
    f=root/"flow"
    rows=load(f/"rows.json")
    cfg=load(f/"config.json")
    manifest=load(Path(cfg["manifest"]["screen"])/"manifest.json")
    at,test,_=classify(rows)
    with np.load(f/"flow.npz") as z:
        score=z["conditional"][:,:,-1]
    cal=[i for i,r in enumerate(rows) if r["split"]=="cal" and r["condition"]=="agree"]
    score=(score-score[cal].mean(0))/score[cal].std(0).clip(1e-6)
    result={}
    for i in test:
        r=rows[i];a=score[i];inc=np.diff(a)
        key=r["family"],r["group"],r["side"]
        ok=all(rows[at(i,k)]["choice"]=="correct" for k in ("agree","missing","other"))
        result[key]=(ok,np.array([a[0],a.max(),a[-1],inc.clip(min=0).sum(),(-inc).clip(min=0).sum(),
                                   a.max()-a[-1],float(r["choice"]=="correct")]))
    return cfg["manifest"]["model"],manifest["design"]["sha256"],result


def compare(a,b,tol):
    name1,sha1,x=a;name2,sha2,y=b
    if sha1!=sha2 or x.keys()!=y.keys():raise ValueError("require matching input and test split")
    pairs=list(x)
    controls=[k for k in pairs if x[k][0] and y[k][0]]
    matched=[k for k in controls if abs(x[k][1][0]-y[k][1][0])<=tol]
    def stats(keys):return avg([(k[0],y[k][1]-x[k][1]) for k in keys],True)
    return dict(first=name1,second=name2,rows=[len(pairs),len(controls),len(matched)],
                all_pairs=stats(pairs),common_controls=stats(controls),matched=stats(matched))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("roots",type=Path,nargs="+");p.add_argument("--out",required=True)
    p.add_argument("--tol",type=float,default=.25)
    a=p.parse_args()
    if len(a.roots)<2 or a.tol<0:p.error("provide >=2 run roots and a nonnegative tolerance")
    models=[data(r) for r in a.roots]
    dump(a.out,dict(tolerance=a.tol,columns=["initial","peak","terminal","growth","recovery","peak_drop","accuracy"],
        second_minus_first=[compare(x,y,a.tol) for x,y in itertools.combinations(models,2)]))
