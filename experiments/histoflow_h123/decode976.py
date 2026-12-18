"""Interrogate a frozen, out-of-fold decision probe. Never use gold as a feature."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold,LeaveOneGroupOut
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from outcomes import records,stats,report
from design import dump
from datasets_h123 import load


def features(root,ds):
    tables={}
    for f,r in records(root):
        if r["split"]!="test": continue
        if r["dataset"]!=ds: raise ValueError("expected "+ds)
        k=(r["group"],r.get("mode","original"),r["query"],r["condition"])
        if k in tables: raise ValueError("duplicate cell")
        with np.load(f.with_suffix(".npz")) as z:
            x={}
            for view in ("decision","event","write"):
                v=z[view][:,:-1].astype(float)
                if not np.isfinite(v).all(): raise ValueError("nonfinite states")
                x[view]=v/np.linalg.norm(v,axis=1,keepdims=True).clip(1e-12)
            x["norm"]=z["decision"][:,-1].astype(float)
        tables[k]=(r,x)
    tags=["relevant","irrelevant","clean"] if ds=="controlled" else ["same","other","clean"]
    modes=["original"] if ds=="controlled" else ["active","passive"]
    groups=list(dict.fromkeys(k[0] for k in tables))
    cells=[(g,mode,q,tag) for mode in modes for tag in tags for g in groups for q in (0,1)]
    if set(cells)!=set(tables): raise ValueError("incomplete counterfactual blocks")
    for key,(r,_) in tables.items():
        g,mode,q,tag=key
        if r["world"]!={tags[0]:q,tags[1]:1-q,"clean":None}[tag]: raise ValueError("label mismatch")
        if r["length"]!=tables[g,mode,q,"clean"][0]["length"]: raise ValueError("unequal lengths")
    return tables,np.array(groups)


def values(t,keys,view):
    return np.stack([t[k][1][view] for k in keys])


def clf(rank=None):
    steps=[StandardScaler()]
    if rank: steps.append(PCA(n_components=rank,svd_solver="randomized",random_state=123))
    return make_pipeline(*steps,LogisticRegression(C=.1,max_iter=1000))


def auc(y,p):
    if len(np.unique(y))<2: return None
    return float(roc_auc_score(y,p))


def summarize(y,s,g):
    assert len(s)==len(y) and np.isfinite(s).all()
    n=len(s)//2
    if not np.array_equal(g[:n],g[n:]): raise ValueError("unpaired")
    delta=s[:n]-s[n:]
    return dict(auc=auc(y,s),paired_win=stats(list(zip(g[:n],.5+.5*np.sign(delta)))),
                score_gap=stats(list(zip(g[:n],delta))))


def run(ctl,fact=None):
    t,groups=features(ctl,"controlled")
    if len(groups)<6: raise ValueError("at least six test groups needed")
    keys=[(g,"original",q,tag) for tag in ("relevant","irrelevant") for g in groups for q in (0,1)]
    n=len(keys)//2
    y=np.repeat([1,0],n); g=np.array([k[0] for k in keys])
    folds=list(GroupKFold(3).split(y,y,g))
    def predict(x,cv=folds,labels=y,rank=None):
        s=np.full(len(y),np.nan)
        for tr,te in cv:
            if set(g[tr])&set(g[te]): raise ValueError("source leakage")
            s[te]=clf(rank).fit(x[tr],labels[tr]).predict_proba(x[te])[:,1]
        return s
    z=values(t,keys,"decision")
    X=z.reshape(len(y),-1)
    base=predict(X)
    result={"concat":summarize(y,base,g)}
    for name,v in [("last",z[:,-1]),("mean",z.mean(1)),("norm",values(t,keys,"norm")),
                   ("event",values(t,keys,"event")),("write",values(t,keys,"write"))]:
        result[name]=summarize(y,predict(v.reshape(len(y),-1)),g)
    # Compare equal-dimensional PCA features, fitted inside each training fold.
    rank=min(64,z.shape[-1],min(len(a) for a,b in folds)-1)
    for name,v in [("last",z[:,-1]),("concat",X)]:
        result[name+"_pca_"+str(rank)]=summarize(y,predict(v,rank=rank),g)
    domain=np.array([t[k][0]["domain"] for k in keys])
    if len(set(domain))>1:
        p=predict(X,LeaveOneGroupOut().split(y,y,domain))
        result["heldout_domain"]={d:auc(y[domain==d],p[domain==d]) for d in set(domain)}
    rng=np.random.default_rng(42)
    null=[]
    for _ in range(10):
        flip=dict(zip(groups,rng.integers(2,size=len(groups))))
        labels=y^np.array([flip[a] for a in g])
        null.append(auc(labels,predict(X,labels=labels)))
    result["group_flip_null_auc"]=null
    # History alone and query alone are paired to opposite labels by construction.
    lookup={k:float(v) for k,v in zip(keys,base)}
    result["same_history_query_swap"]=stats([(a,lookup[a,"original",q,"relevant"]-
        lookup[a,"original",1-q,"irrelevant"]) for a in groups for q in (0,1)])
    result["same_history_win"]=stats([(a,float(.5+.5*np.sign(lookup[a,"original",q,"relevant"]-
        lookup[a,"original",1-q,"irrelevant"]))) for a in groups for q in (0,1)])
    errors=[]; scores=[]; ids=[]; harm=[]
    for j,key in enumerate(keys[:n]):
        a,mode,q,_=key
        vals=[t[a,mode,q,tag][0]["arms"].get("base",{}).get("exact")
              for tag in ("clean","relevant","irrelevant")]
        if None in vals: continue
        clean,relevant,other=vals
        errors.append(1-relevant); scores.append(base[j]); ids.append(a)
        if clean and other: harm.append((1-relevant,base[j]))
    result["within_relevant"]={"evaluated":len(errors),"errors":int(sum(errors)),
        "groups":len(set(ids)),"error_auc":auc(errors,scores),"clean_and_other_correct":len(harm),
        "selective_failures":int(sum(a for a,b in harm)),
        "selective_failure_auc":auc([a for a,b in harm],[b for a,b in harm])}
    result["absolute"]=report(r for r,_ in t.values())
    result["oof"]=[dict(group=k[0],query=k[2],condition=k[3],score=lookup[k]) for k in keys]
    if not fact: return result
    m1,m2=[load(Path(d)/"manifest.json") for d in (ctl,fact)]
    if m1["template"]!=m2["template"] or any(m1["args"][k]!=m2["args"][k] for k in ("model","seed","decode")):
        raise ValueError("different extraction settings")
    ft,gg=features(fact,"factorial")
    if set(groups)!=set(gg): raise ValueError("use matching --n and --seed")
    p={}
    for tr,te in folds:
        # Train only on original templates. Never fit on factorial data.
        model=clf().fit(X[tr],y[tr])
        hold=set(g[te])
        kk=[k for k in ft if k[0] in hold]
        pred=model.predict_proba(values(ft,kk,"decision").reshape(len(kk),-1))[:,1]
        p.update(dict(zip(kk,pred)))
    # Positive controls are trained anew on factorial rows, with identical held-out groups.
    # Never conflate these AUCs with transfer of the original 0.976 direction.
    result["factorial_refit"]={}
    for name,pos,neg in [
        ("active_same_other",("active","same"),("active","other")),
        ("passive_same_other",("passive","same"),("passive","other")),
        ("same_active_passive",("active","same"),("passive","same")),
        ("other_active_passive",("active","other"),("passive","other"))]:
        kk=[(a,m,q,tag) for m,tag in (pos,neg) for a in groups for q in (0,1)]
        z2=values(ft,kk,"decision").reshape(len(kk),-1)
        result["factorial_refit"][name]=summarize(y,predict(z2),g)
    interaction=[]; behavior=[]
    for mode in ("active","passive"):
        s=np.array([p[a,mode,q,"same" if tag=="relevant" else "other"] for a,_,q,tag in keys])
        result[mode]=summarize(y,s,g)
        for field in ("red","blue"):
            idx=[j for j,(a,_,q,_) in enumerate(keys) if ft[a,mode,q,"same"][0]["changed_field"]==field]
            result[mode][field+"_changed_auc"]=auc(y[idx],s[idx])
        for tag in ("same","other"):
            result[mode][tag+"_vs_clean"]=stats([(a,p[a,mode,q,tag]-p[a,mode,q,"clean"])
                                              for a in groups for q in (0,1)])
    for a in groups:
        for q in (0,1):
            kk=[(a,mode,q,tag) for mode in ("active","passive") for tag in ("same","other")]
            weights=np.array([1,-1,-1,1])
            interaction.append((a,float(weights@[p[k] for k in kk])))
            ok=[ft[k][0]["arms"].get("base",{}).get("exact") for k in kk]
            if None not in ok: behavior.append((a,float(-weights@ok)))
    result["field_interaction"]=stats(interaction)
    result["error_interaction"]=stats(behavior)
    result["factorial_outcomes"]=report(r for r,_ in ft.values())
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("controlled"); parser.add_argument("--factorial")
    parser.add_argument("--out",required=True)
    args=parser.parse_args()
    result=run(args.controlled,args.factorial)
    dump(args.out,result)
    for key in ("concat","event","write","within_relevant","active","passive","field_interaction","error_interaction"):
        if key in result: print(key,result[key])
