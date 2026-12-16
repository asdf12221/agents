"""M2, M3 and M5. Run on cached events. No model weights are needed."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
import torch
from core_common import (assemble_canonical_features, load_v3_cache, read_rows,
    split_by_seed_id, evaluate_detector_full, paired_bootstrap_ci, build_audit_manifest)
from flow_v4_models import FactorizedHistoFlowV4, fisher_conformal_fusion, zscore_fuse


def contrast(values, groups, reps=10000):
    if not len(groups): return {"n":0}
    out=paired_bootstrap_ci(values,np.zeros(len(values)),groups,n_resamples=reps)
    if out["n_units"]<2:
        for k in ("ci_low","ci_high","p_two_sided"): out[k]=None
    return {"n":len(groups),**out}


def tool(m):
    calls=m.get("tool_calls") or []
    if not isinstance(calls,list): calls=[]
    return str(m.get("name") or ",".join(str((c.get("function") or c).get("name",""))
        for c in calls if isinstance(c,dict)))


def group_indices(cache):
    index=defaultdict(list)
    for i,(sid,v) in enumerate(zip(cache["te_sample_ids"],cache["te_views"])):
        index[str(sid),str(v)].append(i)
    return index


def by_message(cache,rows):
    index=group_indices(cache)
    for sid,g,row in rows:
        for v,key in [("clean","original_context"),("polluted","polluted_context")]:
            messages=row[key]
            keep=[j for j,m in enumerate(messages) if m["role"].strip().lower()!="system"]
            ix=index[sid,v]
            if not ix or len(ix)!=len(keep) or set(cache["te_seed_ids"][ix].astype(str))!={g}:
                raise ValueError(f"unaligned events for {sid} {v}")
            yield sid,g,v,messages,keep,ix


def match_events(c,rows):
    # Match within the same task, without inspecting any activation for matching.
    controls={}
    pairs=[]
    eligible=0
    for sid,g,v,msgs,keep,ix in by_message(c,rows):
        pool=[]
        for pos,(j,i) in enumerate(zip(keep,ix)):
            m=msgs[j]
            length=len(str(m.get("content",""))+str(m.get("tool_calls") or ""))
            role=m["role"].lower().strip()
            if role not in ("assistant","tool","function"): continue
            item=(role,tool(m),np.log1p(length),pos/max(len(ix)-1,1),i,j)
            if v=="clean": pool.append(item)
            elif c["te_labels"][i]==1:
                eligible+=1
                candidates=[]
                for q in controls[sid]:
                    dl,dp=abs(q[2]-item[2]),abs(q[3]-item[3])
                    if q[:2]==item[:2] and dl<=np.log(2) and dp<=.25:
                        candidates.append((dl+dp,q))
                if candidates:
                    _,best=min(candidates)
                    controls[sid].remove(best)
                    pairs.append(dict(sid=sid,group=g,role=role,tool=item[1],poll=i,clean=best[4],
                                      poll_msg=j,clean_msg=best[5],log_length_gap=float(item[2]-best[2]),
                                      position_gap=float(item[3]-best[3])))
        if v=="clean": controls[sid]=pool
    return eligible,pairs


def shifts(c,rows,reps):
    eligible,pairs=match_events(c,rows)
    out={"eligible":eligible,"matched":len(pairs),"pairs":pairs,"blocks":{}}
    if not pairs: return out
    tr,blks,_=assemble_canonical_features(c,"tr","36d")
    te=assemble_canonical_features(c,"te","36d")[0]
    z=(te-tr.mean(0))/np.maximum(tr.std(0),1e-5)
    a=[p["poll"] for p in pairs]
    b=[p["clean"] for p in pairs]
    groups=[p["group"] for p in pairs]
    for key,idx in zip(["structural","dynamic","semantic","acceleration","internal"],
                       blks+[list(range(26,31)),list(range(14,36))]):
        energy=np.sqrt(np.mean(z[:,idx]**2,axis=1))
        d=energy[a]-energy[b]
        out["blocks"][key]={**contrast(d,groups,reps),
            "paired_win":float(np.mean((d>0)+.5*(d==0))),
            "standardized_effect":float(d.mean()/d.std()) if d.std()>0 else None,
            "wasserstein_1d":float(np.mean(abs(np.sort(energy[a])-np.sort(energy[b]))))}
    out["features"]=[contrast(z[a,k]-z[b,k],groups,reps) for k in range(36)]
    return out


def inputs(c,p,mode):
    x,blocks,_=assemble_canonical_features(c,p,"36d")
    if mode=="internal":
        x=x[:,14:]
        blocks=[list(range(17)),list(range(17,22))]
    return x,blocks,c[p+"_ctx_origin"].astype("f"),c[p+"_ctx_current"].astype("f"),c[p+"_traj_keys"].astype(str).tolist()


def context(t,arm):
    x,blocks,o,q,keys=t
    if arm=="none": o=q=np.zeros_like(o)
    if arm=="origin": q=o
    if arm=="current": o=q
    return x,o,q,keys


def train_branch(train,cal,arm,seed,device,epochs,steps,kind,mask):
    x,o,q,keys=context(train,arm)
    simple=kind=="joint_residual"
    model=FactorizedHistoFlowV4([list(range(x.shape[1]))] if simple else train[1],
            x.shape[1],o.shape[1],use_copula=kind=="point",use_causal_seq=kind=="seq",
            seed=seed,device=device,epochs=epochs)
    model.fit(x,o,q,keys)
    def comp(t):
        return model.score_components(*context(t,arm),include_nll=not simple,n_steps=steps)
    ref=[col[mask] for col in comp(cal)]
    def score(t):
        return fisher_conformal_fusion(comp(t),ref)[0]
    return score,score(cal)[mask]


def ridge_score(t):
    """Same information as the two contexts, but a linear mean and shared covariance."""
    x,_,o,q,_=t
    context=np.column_stack((o,q)).astype(float)
    mu,scale=context.mean(0),np.maximum(context.std(0),1e-5)
    def design(co,cq):
        return np.column_stack((np.ones(len(co)),(np.column_stack((co,cq))-mu)/scale))
    z=design(o,q)
    beta=np.linalg.solve(z.T@z+np.eye(z.shape[1]),z.T@x)
    err=x-z@beta
    cov=err.T@err/len(err)
    diag=np.maximum(np.diag(cov),1e-6)
    precision=np.linalg.inv(.9*cov+.1*np.diag(diag))
    def score(other):
        y,_,a,b,_=other
        diff=y-design(a,b)@beta
        return ((diff@precision)*diff).sum(1)
    return score


def fit_views(c,arm,seed,device,epochs,steps,mode="36d"):
    train,cal=[inputs(c,p,mode) for p in ("tr","cal")]
    mask,_=split_by_seed_id(c["cal_seed_ids"],seed=42)
    if arm=="ridge": return ridge_score(train)
    if arm=="joint_residual":
        return train_branch(train,cal,"dual",seed,device,epochs,steps,"joint_residual",mask)[0]
    point,p0=train_branch(train,cal,arm,seed,device,epochs,steps,"point",mask)
    seq,s0=train_branch(train,cal,arm,seed+101,device,epochs,steps,"seq",mask)
    return lambda t:zscore_fuse(point(t),p0,seq(t),s0)


def semantic_pairs(score,c,mode,rows,reps):
    # Variants are encoded with a common train-fitted PCA basis. Score the
    # same receipt in the same row order, sharing the Monte Carlo draws.
    ix=group_indices(c)
    field=inputs(c,"te",mode)
    variants=defaultdict(dict)
    for row in rows:
        k=row["pair_id"]
        ids=ix[str(row["id"]),"clean"]
        if not ids or len(ids)!=len(row["original_context"]): raise ValueError("bad pair cache")
        variants[k][row["variant"]]=(ids,row["receipt_index"],str(row["seed_id"]))
    values={}
    for v in ("match","paraphrase","near","mismatch"):
        take=[]; targets=[]; groups=[]; keys=[]
        for k,d in variants.items():
            ids,j,g=d[v]
            if (len(ids),j,g)!=(len(d["match"][0]),*d["match"][1:]): raise ValueError(k)
            targets.append(len(take)+j)
            take+=ids
            keys.extend([str(k)]*len(ids))
            groups.append(g)
        x,b,o,q,_=field
        values[v]=score((x[take],b,o[take],q[take],keys))[targets]
    out={}
    for v in ("paraphrase","near","mismatch"):
        gap=values[v]-values["match"]
        out[v]={**contrast(gap,groups,reps),"win":float(np.mean((gap>0)+.5*(gap==0)))}
    out["near_minus_paraphrase"]=contrast(values["near"]-values["paraphrase"],groups,reps)
    out["paired_scores"]={k:v.tolist() for k,v in values.items()}
    return out


def run(c,args):
    out={"manifest":build_audit_manifest(exp_name="HistoFlow evidence",cache_path=args.cache,
        seeds=args.seeds,extra={"epochs":args.epochs,"steps":args.steps,"mode":args.mode})}
    if args.pairs:
        import os
        os.environ["TEST_JSONL"]=str(args.pairs)
        paired=load_v3_cache(args.pair_cache)
        for p in ("tr","cal"):
            for key in ("base_v2","ctx_current","ctx_origin","f_r3_5","sample_ids"):
                a,b=c[p+"_"+key],paired[p+"_"+key]
                if not (np.array_equal(a,b) if key=="sample_ids" else np.allclose(a,b,atol=1e-4)):
                    raise ValueError("Different fitted feature basis. Use identical extraction settings: "+key)
        rows=[r for _,_,r in read_rows(args.pairs)]
    if not args.no_match:
        out["M2"]=shifts(c,read_rows(args.data),args.reps)
    test=inputs(c,"te",args.mode)
    seeds=dict(zip(c["te_sample_ids"].astype(str),c["te_seed_ids"].astype(str)))
    out["M3_M5"]={}
    if args.pairs:
        from make_controls import validate
        validate(rows)
    for sd in args.seeds:
        run={}
        for arm in args.arms:
            score=fit_views(c,arm,sd,args.device,args.epochs,args.steps,args.mode)
            s=score(test)
            ev=evaluate_detector_full(s,c["te_labels"],c["te_sample_ids"],c["te_views"],c["te_pollution_types"])
            run[arm]=ev
            if args.pairs:
                ev["semantic"]=semantic_pairs(score,paired,args.mode,rows,args.reps)
            np.save(args.out/f"{args.mode}_{arm}_{sd}.npy",s)
            print(sd,arm,"Hit@1",round(ev["hit1"],4),flush=True)
        if "dual" in run:
            h=run["dual"]["per_sid_hit1"]
            for a,v in run.items():
                if a=="dual": continue
                ref=v["per_sid_hit1"]
                v["dual_minus_arm"]=contrast([h[k]-ref[k] for k in h],[seeds[k] for k in h],args.reps)
        out["M3_M5"][str(sd)]=run
        (args.out/"evidence.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf8")
    return out


if __name__=="__main__":
    import os
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--pairs",type=Path)
    p.add_argument("--pair-cache",type=Path)
    p.add_argument("--mode",choices=["internal","36d"],default="36d")
    p.add_argument("--epochs",type=int,default=140)
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--reps",type=int,default=10000)
    p.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    p.add_argument("--no-match",action="store_true")
    arms=["none","origin","current","dual","joint_residual","ridge"]
    p.add_argument("--arms",nargs="+",choices=arms,default=arms)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=p.parse_args()
    if bool(args.pairs)!=bool(args.pair_cache): p.error("supply both semantic inputs")
    os.environ["TEST_JSONL"]=str(args.data)
    args.out.mkdir(parents=True,exist_ok=False)
    run(load_v3_cache(args.cache),args)
