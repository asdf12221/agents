"""Grouped diagnostic probes. All features precede the first answer token."""
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from outcomes import stats
from transfer import dynamics,unit


def contrast(z,position):
    a=[]
    for field in ("mass","norm"):
        def stream(s): return np.log(z[position+"_"+s+"_"+field].astype(float).clip(1e-10))
        a.extend([stream("rival")-stream("trusted"),stream("matched")-stream("trusted")])
    return np.stack(a)


def score(y,p,g):
    keys,idx,n=np.unique(g,return_inverse=True,return_counts=True)
    weights=1/n[idx]
    return dict(auc=float(roc_auc_score(y,p,sample_weight=weights)),
                brier=stats(list(zip(g,(p-y)**2))))


def crossfit(x,clean,comp,meta,y,g,flow,clean_groups=None):
    if clean_groups is None: clean_groups=g
    # The fold assignment is by original task, across loads and source swaps.
    folds=list(GroupKFold(3).split(x,y,g))
    if any(len(set(y[tr]))<2 for tr,te in folds): return {"status":"single_class_training_fold"}
    static=np.column_stack([meta,x[:,-1]])
    def traj(z): return np.column_stack(list(dynamics(z).values()))
    perm=np.random.default_rng(719).permutation(x.shape[1])
    designs=dict(position=meta,static=static,ordered=np.c_[static,traj(x)],
                 shuffled=np.c_[static,traj(x[:,perm])],concat=np.c_[meta,x.reshape(len(x),-1)],
                 source=np.c_[meta,comp.reshape(len(x),-1)])
    pred={k:np.zeros(len(y)) for k in designs}
    normal={"pca_residual":np.zeros(len(y))}
    if flow: normal["flow_residual"]=np.zeros(len(y))
    for tr,te in folds:
        assert not set(g[tr])&set(g[te])
        for name,data in designs.items():
            est=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000))
            pred[name][te]=est.fit(data[tr],y[tr]).predict_proba(data[te])[:,1]
        # All agreement examples, excluding the held-out groups including their other loads.
        train_clean=clean[~np.isin(clean_groups,g[te])]
        ref=train_clean[:,-1]; mu=ref.mean(0)
        _,s,v=np.linalg.svd(ref-mu,full_matrices=False)
        rank=int(np.searchsorted(np.cumsum(s*s),.9*(s@s))+1)
        u=v[:rank].T
        def residual(z):
            h=z[:,-1]-mu
            return np.linalg.norm(h-h@u@u.T,axis=1)
        cal=residual(train_clean)
        normal["pca_residual"][te]=(residual(x[te])-cal.mean())/max(cal.std(),1e-6)
        if flow:
            from flow_score import fit_flow
            scorer=fit_flow(train_clean)
            cal=scorer(train_clean)
            normal["flow_residual"][te]=(scorer(x[te])-cal.mean())/max(cal.std(),1e-6)
    result=dict(status="ok",probes={k:score(y,p,g) for k,p in pred.items()})
    _,index,count=np.unique(g,return_inverse=True,return_counts=True)
    result["clean_fit_auc"]={k:float(roc_auc_score(y,p,sample_weight=1/count[index])) for k,p in normal.items()}
    for name,ref in (("ordered","static"),("ordered","shuffled"),("source","position"),("concat","static")):
        delta=(pred[ref]-y)**2-(pred[name]-y)**2
        result[name+"_over_"+ref]=stats(list(zip(g,delta)))
    # A high aggregate AUC may reflect position alone. Check ranking within design strata.
    result["within_strata"]={}
    for key in sorted(set(map(tuple,meta[:,:2]))):
        keep=(meta[:,:2]==key).all(1)
        out=dict(total=int(keep.sum()),errors=int(y[keep].sum()))
        if len(set(y[keep]))==2:
            out["auc"]={k:float(roc_auc_score(y[keep],p[keep])) for k,p in {**normal,**pred}.items()}
        result["within_strata"][str(key)]=out
    result["predictions"]=[dict(group=str(g[i]),load=int(meta[i,0]),side=int(meta[i,1]),
        foil=int(y[i]),scores={k:float(v[i]) for k,v in {**pred,**normal}.items()}) for i in range(len(y))]
    return result


def diagnostics(keys,by,files,qualified,flow):
    # Only consider exact gold vs exact competitor, never malformed or third-value answers.
    usable=[k for k in qualified if by[k]["conflict"]["arms"]["base"]["choice"] in ("correct","foil")]
    out={"profiles":{}}
    for label in ("correct","foil","other"):
        subset=[k for k in qualified if by[k]["conflict"]["arms"]["base"]["choice"]==label]
        if not subset: continue
        curves=[]
        for k in subset:
            with np.load(files[k,"conflict"]) as z:
                curves.append(np.stack([contrast(z,v) for v in ("decision","value")]))
        ids=np.array([k[0] for k in subset]); curves=np.stack(curves)
        out["profiles"][label]=dict(n=len(ids),groups=len(set(ids)),
            layer_means=np.mean([curves[ids==g].mean(0) for g in set(ids)],axis=0).tolist())
    y=np.array([int(by[k]["conflict"]["arms"]["base"]["choice"]=="foil") for k in usable])
    g=np.array([k[0] for k in usable])
    out["groups_per_class"]={str(c):len(set(g[y==c])) for c in (0,1)}
    if min(out["groups_per_class"].values())<10:
        out.update(status="insufficient_groups_per_class")
        return out
    decision=[];clean=[];comp=[];meta=[]
    for k in usable:
        r=by[k]["conflict"]
        with np.load(files[k,"conflict"]) as z:
            decision.append(z["decision"][:,:-1])
            comp.append(contrast(z,"decision"))
        meta.append([r["load"],r["side"],r["slot"],int(r["authority"]=="A"),r["load"]*r["side"]])
    for k in keys:
        with np.load(files[k,"agree"]) as a: clean.append(a["decision"][:,:-1])
    out.update(crossfit(unit(np.array(decision,float)),unit(np.array(clean,float)),
                        np.array(comp),np.array(meta),y,g,flow,np.array([k[0] for k in keys])))
    return out


def original_probe(origin,root,keys,by,files,qualified):
    """Fit exactly the original probe family on old groups only, then freeze."""
    from datasets_h123 import load
    from decode976 import features
    a,b=[load(Path(d)/"manifest.json") for d in (origin,root)]
    if a["template"]!=b["template"] or any(a["args"][k]!=b["args"][k] for k in ("model","seed")):
        raise ValueError("need same checkpoint path, template and projection seed")
    table,groups=features(origin,"controlled")
    if set(groups)&{k[0] for k in keys}: raise ValueError("source overlap")
    X=[]; labels=[]
    for (g,mode,q,tag),(r,z) in table.items():
        if tag!="clean":
            X.append(z["decision"].ravel())
            labels.append(int(tag=="relevant"))
    est=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000)).fit(X,labels)
    scores={}
    for tag in ("conflict","other","agree","missing"):
        x=[]
        for k in keys:
            with np.load(files[k,tag]) as z:
                x.append(unit(z["decision"][:,:-1].astype(float)).ravel())
        scores[tag]=est.predict_proba(x)[:,1]
    out={"source_groups":len(groups)}
    for ref in ("other","agree","missing"):
        out["conflict_minus_"+ref]=stats([(k[0],a-b) for k,a,b in zip(keys,scores["conflict"],scores[ref])])
        out["auc_vs_"+ref]=float(roc_auc_score(np.repeat([1,0],len(keys)),np.r_[scores["conflict"],scores[ref]]))
    selected=set(qualified)
    pairs=[(int(by[k]["conflict"]["arms"]["base"]["choice"]=="foil"),p,k[0])
           for k,p in zip(keys,scores["conflict"]) if k in selected and
           by[k]["conflict"]["arms"]["base"]["choice"]!="other"]
    counts=[len(set(g for y,p,g in pairs if y==c)) for c in (0,1)]
    out["correct_foil_groups"]=counts
    out["foil_auc"]=float(roc_auc_score([y for y,p,g in pairs],[p for y,p,g in pairs])) if min(counts)>=10 else None
    return out
