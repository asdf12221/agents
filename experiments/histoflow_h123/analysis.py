import json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from design import dump


def summary(x,groups,B=10000):
    bins=defaultdict(list)
    if len(x)!=len(groups): raise ValueError("length mismatch")
    for v,g in zip(x,groups): bins[g].append(v)
    a=np.array([np.mean(v) for v in bins.values()])
    if not np.isfinite(a).all(): raise ValueError("nonfinite statistic")
    out=dict(n_groups=len(a),mean=float(a.mean()))
    if len(a)<2: return out
    rng=np.random.default_rng(783)
    bs=rng.choice(a,(B,len(a))).mean(1)
    null=(rng.choice([-1,1],(B,len(a)))*a).mean(1)
    out.update(ci95=np.quantile(bs,[.025,.975]).tolist(),
               p=float((1+(abs(null)>=abs(a.mean())).sum())/(B+1)))
    return out


def analyze(fit,cal,x,y,b,rows):
    group=[r["group"] for r in rows]
    tests={}
    def record(key,v): tests[key]=summary(v,group)
    def unit(x): return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
    clean,poll,blank=x,y,b
    # Center and learn a subspace using only fit states.
    def last(t): return unit(t[:,-1,:-1])
    center=last(fit).mean(0)
    _,s,V=np.linalg.svd(last(fit)-center,full_matrices=False)
    k=int(np.searchsorted(np.cumsum(s*s),.90*(s@s))+1)
    U=V[:k].T
    R=np.linalg.qr(np.random.default_rng(431).normal(size=U.shape))[0]
    def off(t,basis=U):
        a=last(t)-center
        return np.linalg.norm(a-a@basis@basis.T,axis=1)
    scale=max(off(cal).std(),1e-9)
    record("H1",(off(y)-off(b))/scale)
    record("H1_vs_clean",(off(y)-off(x))/scale)
    record("H1_random_adjusted",((off(y)-off(b))-(off(y,R)-off(b,R)))/scale)
    record("H1_heldout_variance_advantage",off(x,R)**2-off(x)**2)
    # Clean-only diagonal standardization. Freeze thresholds on calibration.
    def turn(t,order):
        z=unit(t[:,order,:-1])
        step=np.diff(z,axis=1)
        d=unit(step)
        return np.column_stack([np.linalg.norm(step,axis=-1),
            (d[:,1:]*d[:,:-1]).sum(-1)])
    order=np.arange(x.shape[1])
    perm=np.random.default_rng(213).permutation(order)
    def scores(fn):
        f=fn(fit)
        def raw(t):
            return np.mean(((fn(t)-f.mean(0))/f.std(0).clip(1e-6))**2,axis=1)
        ref=raw(cal)
        vals=[raw(t) for t in (x,y,b)]
        cutoff=np.quantile(ref,.95,method="higher")
        return [(v>cutoff).astype(float) for v in vals]
    methods=dict(depth=lambda t:turn(t,order),last=last,
        shuffled=lambda t:turn(t,perm),norm=lambda t:t[:,:,-1])
    for i in order: methods[f"layer_{i+1}"]=lambda t,i=i:unit(t[:,i,:-1])
    diffs={}
    for name,fn in methods.items():
        c,p,n=scores(fn)
        diffs[name]=p-n
        for tag,v in zip(("clean","polluted","placebo"),(c,p,n)):
            record(name+"_"+tag,v)
    for name in methods:
        if name!="depth": record("depth_minus_"+name,diffs["depth"]-diffs[name])
    record("H2",diffs["depth"]-diffs["last"])
    record("depth_gap",diffs["depth"])
    for field in ("schema","kind","pairs","same_tool","domain"):
        for val in sorted(set(r[field] for r in rows),key=str):
            sel=np.array([r[field]==val for r in rows])
            for tag,v in [("off",(off(y)-off(b))/scale),("depth",diffs["depth"])]:
                tests[f"{tag}/{field}={val}"]=summary(v[sel],np.array(group)[sel],2000)
    causal=[r for r in rows if r["effects"]]
    if causal:
        group=[r["group"] for r in causal]
        for key in ("args","name"):
            def arm(cond,name):
                return np.array([r["effects"][cond][name][key] for r in causal])
            record(key+"_harm",arm("clean","base")-arm("polluted","base"))
            contrast={}
            for cond in ("polluted","placebo"):
                gain={a:arm(cond,a)-arm(cond,"base") for a in ("call","receipt","both","rotate","sham")}
                for a,v in gain.items(): record(key+"_"+cond+"_"+a,v)
                record(key+"_"+cond+"_interaction",gain["both"]-gain["call"]-gain["receipt"])
                contrast[cond]=gain["both"]-gain["rotate"]
                record(key+"_"+cond+"_vs_rotate",contrast[cond])
            record("H3" if key=="args" else "H3_name",contrast["polluted"]-contrast["placebo"])
    primary=sorted([k for k in ("H1","H2","H3") if k in tests and "p" in tests[k]],
                   key=lambda k:tests[k]["p"])
    adj=0.
    for i,key in enumerate(primary):
        adj=max(adj,min(1.,tests[key]["p"]*(3-i)))
        tests[key]["holm_p"]=adj
    return dict(rank90=k,dimension=int(U.shape[0]),cal_off_sd=float(scale),tests=tests)


def main(root):
    m=json.loads((root/"manifest.json").read_text(encoding="utf8"))
    if m["args"]["audit"]: raise ValueError("audit only")
    def read(part):
        rows=[]; states=defaultdict(list)
        for i,ident in enumerate(m["split"][part]):
            f=root/part/f"{i:05d}"
            row=json.loads(f.with_suffix(".json").read_text(encoding="utf8"))
            assert row["id"]==ident
            rows.append(row)
            with np.load(f.with_suffix(".npz")) as a:
                for k in a.files: states[k].append(a[k])
        return rows,{k:np.array(v,dtype=float) for k,v in states.items()}
    rows,t=read("test")
    out=analyze(read("fit")[1]["clean"],read("cal")[1]["clean"],
                t["clean"],t["polluted"],t["placebo"],rows)
    dump(root/"results.json",out)
    lines=["# HistoFlow H1–H3",f"\nPCA rank (90%) {out['rank90']} / {out['dimension']}\n",
           "| Metric | Groups | Mean | 95% CI | p | Holm p |","|---|---:|---:|---|---:|---:|"]
    for k,v in out["tests"].items():
        lines.append(f"| {k} | {v['n_groups']} | {v['mean']:.5g} | {v.get('ci95','')} | {v.get('p','')} | {v.get('holm_p','')} |")
        if k in ("H1","H2","H3"): print(k,v)
    (root/"report.md").write_text("\n".join(lines),encoding="utf8")

if __name__=="__main__": main(Path(sys.argv[1]))
