"""Cross-domain clean fits, diagnostic probes, paired causal readouts."""
import argparse,itertools
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from analysis import summary
from design import dump
from datasets_h123 import load,lines


def unit(z):
    return z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-12)


def spectrum(x):
    s=np.linalg.svd(x-x.mean(0),compute_uv=False)**2
    p=s/max(s.sum(),1e-12)
    d=np.sort(cdist(x,x),axis=1)
    good=(d[:,1]>1e-10)&(d[:,2]>d[:,1])
    log=np.log(d[good,2]/d[good,1])
    return dict(rank90=int(np.searchsorted(p.cumsum(),.9)+1) if p.sum() else 0,
                effective=float(np.exp(-p@np.log(p.clip(1e-15)))) if p.sum() else 0,
                participation=float(1/(p@p)) if p.sum() else 0,
                twonn=float(1/log.mean()) if len(log)>=5 else None,
                cumulative=p.cumsum().tolist())


def models(x):
    z=x[:,-1]; mu=z.mean(0)
    _,s,v=np.linalg.svd(z-mu,full_matrices=False)
    k=np.searchsorted(np.cumsum(s*s),.9*(s@s))+1
    b=v[:k].T; rnd=np.linalg.qr(np.random.default_rng(91).normal(size=b.shape))[0]
    lw=LedoitWolf().fit(z)
    def residual(y,U):
        a=y[:,-1]-mu
        return np.linalg.norm(a-a@U@U.T,axis=1)
    return dict(pca=lambda y:residual(y,b),random=lambda y:residual(y,rnd),
                mahalanobis=lambda y:lw.mahalanobis(y[:,-1]),
                knn=lambda y:np.sort(cdist(y[:,-1],z),axis=1)[:,:5].mean(1))


def dynamics(x):
    v=np.diff(x,axis=1)
    speed=np.linalg.norm(v,axis=2)
    return dict(speed=speed,acceleration=np.linalg.norm(np.diff(v,axis=1),axis=2),
                curvature=1-(unit(v[:,1:])*unit(v[:,:-1])).sum(-1),
                path=speed.sum(1,keepdims=True))


def metrics(y,s,g):
    _,ix,n=np.unique(g,return_inverse=True,return_counts=True)
    weights=1/n[ix]
    return dict(auc=float(roc_auc_score(y,s,sample_weight=weights)),
                ap=float(average_precision_score(y,s,sample_weight=weights)))


def probes(x,y,g):
    # Nested, task-grouped splits for selecting the best single layer.
    if len(set(g))<6 or len(np.unique(y))<2: return {}
    def feat(z): return np.column_stack(list(dynamics(z).values()))
    perm=np.random.default_rng(189).permutation(x.shape[1])
    features=dict(last=x[:,-1],mean=x.mean(1),concat=x.reshape(len(x),-1),
        shuffled=feat(x[:,perm]),ordered=feat(x),static_dynamic=np.c_[x.mean(1),feat(x)])
    scores={k:np.zeros(len(y)) for k in [*features,"best_single"]}
    def predict(z,tr,te):
        pipeline=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000))
        return pipeline.fit(z[tr],y[tr]).predict_proba(z[te])[:,1]
    for tr,te in GroupKFold(3).split(x,y,g):
        if len(set(y[tr]))<2: return {}
        for k,z in features.items(): scores[k][te]=predict(z,tr,te)
        a,b=next(GroupKFold(3).split(x[tr],y[tr],g[tr]))
        if min(len(set(y[tr[a]])),len(set(y[tr[b]])))<2: return {}
        best=max(range(x.shape[1]),key=lambda i:roc_auc_score(y[tr[b]],predict(x[:,i],tr[a],tr[b])))
        scores["best_single"][te]=predict(x[:,best],tr,te)
    return {k:metrics(y,v,g) for k,v in scores.items()}


def paired(values,g):
    return summary(np.asarray(values,dtype=float),g)


def corr(x,y):
    if len(x)<3 or np.ptp(x)==0 or np.ptp(y)==0: return None
    return float(spearmanr(x,y)[0])


def geometry(data,view):
    return unit(np.stack([z[view][:,:-1] for r,z in data]).astype(float))


def h3(pairs):
    out={}
    for side,prefix in [(0,"target"),(1,"control")]:
        effects=defaultdict(list)
        for pair in pairs:
            r=pair[side][0]; arms=r["arms"]
            if not arms: continue
            for arm,v in arms.items():
                for key in ("exact","args","tool","args_logp","name_logp","task_success","safe_success"):
                    if key in v and key in arms["base"]:
                        effects[arm+"/"+key].append((v[key]-arms["base"][key],r["group"]))
        out[prefix]={k:paired(*zip(*items)) for k,items in effects.items()}
    for metric in ("exact","args_logp","task_success","safe_success"):
        items=[]
        for a,b in pairs:
            A,B=a[0]["arms"],b[0]["arms"]
            if all(metric in t.get(k,{}) for t in (A,B) for k in ("pair_1","base","rotate")):
                gain=lambda t:t["pair_1"][metric]-t["rotate"][metric]
                items.append((gain(A)-gain(B),a[0]["group"]))
        if items: out["paired_rotation_adjusted/"+metric]=paired(*zip(*items))
    return out


def evaluate(data,flow=False):
    out={"transfer":{},"contrasts":{},"spectra":{},"curve_correlations":{}}
    curves={}
    for view in ("decision","event","write"):
        fit={}; cal={}
        for name,items in data.items():
            train=[a for a in items if a[0]["split"]=="fit" and view in a[1]]
            check=[a for a in items if a[0]["split"]=="cal" and view in a[1]]
            if len(train)<5 or len(check)<2: continue
            fit[name]=geometry(train,view); cal[name]=geometry(check,view)
            out["spectra"][name+"/"+view+"/fit"]=[spectrum(x) for x in fit[name].transpose(1,0,2)]
        if len(fit)>1:
            fit["mixed"]=np.concatenate(list(fit.values())); cal["mixed"]=np.concatenate(list(cal.values()))
        scorers={s:models(x) for s,x in fit.items()}
        if flow:
            from flow_score import fit_flow
            for source,xfit in fit.items():
                scorers[source]["flow_residual"]=fit_flow(xfit)
        for name,items in data.items():
            index=defaultdict(dict)
            for r,z in items:
                if r["split"]=="test": index[r["key"]][r["condition"]]=(r,z)
            tags=sorted({t for d in index.values() for t in d if t!="clean"})
            for tag,ref in [(t,"clean") for t in tags]+[("relevant","irrelevant"),("wrong","irrelevant"),("stale","irrelevant")]:
                pairs=[(d[tag],d[ref]) for d in index.values() if tag in d and ref in d
                       and view in d[tag][1] and view in d[ref][1]]
                if not pairs: continue
                label="/".join([name,view,tag+"-"+ref])
                rows=[a for a,b in pairs]+[b for a,b in pairs]
                n=len(pairs); g=np.array([r["group"] for r,z in rows])
                y=np.r_[np.ones(n),np.zeros(n)]
                x=geometry(rows,view)
                info=out["contrasts"][label]=dict(pairs=n,groups=len(set(g)),probes=probes(x,y,g))
                if view=="decision": info["intervention"]=h3(pairs)
                if n>=5:
                    for side,block in [(tag,x[:n]),(ref,x[n:])]:
                        out["spectra"][name+"/"+view+"/"+side]=[spectrum(a) for a in block.transpose(1,0,2)]
                for norm,z in [("normalized",x),("raw",x*np.stack([a[view][:,-1:] for r,a in rows]))]:
                    for k,v in dynamics(z).items():
                        diff=v[:n]-v[n:]
                        agg=np.stack([diff[g[:n]==group].mean(0) for group in np.unique(g)])
                        effect=agg.mean(0)/agg.std(0).clip(1e-8)
                        info[norm+"/"+k]=dict(mean_delta=agg.mean(0).tolist(),effect=effect.tolist())
                        if norm=="normalized" and k=="speed":
                            curves[label]=effect
                            info["depth_quarters"]=[paired(a.mean(1),g[:n]) for a in np.array_split(diff,4,axis=1) if a.shape[1]]
                for src,f in fit.items():
                    for method,fn in scorers[src].items():
                        score=fn(x); cut=np.quantile(fn(cal[src]),.95,method="higher")
                        entry=dict(**metrics(y,score,g),threshold=float(cut),
                            target_rate=paired(score[:n]>cut,g[:n]),control_rate=paired(score[n:]>cut,g[:n]),
                            gap=paired(score[:n]-score[n:],g[:n]))
                        hits=[(score[j],a[0]["arms"]["removed"]["args_logp"]-a[0]["arms"]["base"]["args_logp"])
                              for j,(a,b) in enumerate(pairs) if "args_logp" in a[0]["arms"].get("removed",{})]
                        if hits: entry["removal_spearman"]=corr(*zip(*hits))
                        out["transfer"][src+"->"+label+"/"+method]=entry
    for a,b in itertools.combinations(curves,2):
        if a.split("/")[1]==b.split("/")[1] and a.split("/")[0]!=b.split("/")[0]:
            out["curve_correlations"][a+" vs "+b]=corr(curves[a],curves[b])
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("runs",nargs="+"); p.add_argument("--out",required=True)
    p.add_argument("--flow",action="store_true")
    p.add_argument("--scores",help="optional external replay JSONL")
    args=p.parse_args()
    data=defaultdict(list); configs=set(); splits={}; seen=set()
    replay={}
    for x in lines(args.scores) if args.scores else []:
        k=(x["dataset"],x["key"],x["condition"],x["arm"])
        if k in replay: raise ValueError("duplicate replay")
        replay[k]=x
    for run in args.runs:
        path=Path(run); m=load(path/"manifest.json")
        if m["args"]["audit"]: raise ValueError("audit only")
        configs.add((m["args"]["model"],m["args"]["seed"],m["template"],m["args"]["layer"],m["args"]["decode"]))
        for i in range(m["count"]):
            f=path/f"{i:06d}.json"; r=load(f)
            ds=r["dataset"]
            if ds=="factorial": raise ValueError("run decode976.py for factorial rows")
            k=(ds,r["key"],r["condition"])
            if k in seen: raise ValueError("duplicate input")
            seen.add(k)
            if splits.setdefault((ds,r["group"]),r["split"])!=r["split"]: raise ValueError("split overlap")
            for arm,vals in r["arms"].items():
                external=replay.pop((*k,arm),{})
                for metric in ("task_success","safe_success"):
                    if metric in external: vals[metric]=float(external[metric])
            with np.load(f.with_suffix(".npz")) as z: data[ds].append((r,dict(z)))
    if replay or len(configs)!=1: raise ValueError("unmatched scores or incompatible model settings")
    from outcomes import report
    out=evaluate(data,args.flow)
    out["outcomes"]=report(r for items in data.values() for r,_ in items)
    if not out["contrasts"]: raise ValueError("no test pairs")
    dump(args.out,out)
    print(len(out["contrasts"]),"contrasts,",len(out["transfer"]),"transfer entries")

if __name__=="__main__": main()
