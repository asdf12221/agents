"""Independent endpoints. Inference unit is the full task family."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from design import dump,file_hash
from datasets_h123 import load


def avg(items,ci=False):
    groups=defaultdict(list)
    for g,x in items:groups[g].append(x)
    if not groups:return None
    a=np.array([np.mean(groups[g],axis=0) for g in sorted(groups)])
    v=dict(families=len(a),mean=a.mean(axis=0).tolist())
    if ci and len(a)>1:
        rng=np.random.default_rng(81)
        samples=np.concatenate([a[rng.integers(len(a),size=(200,len(a)))].mean(1) for _ in range(25)])
        v["ci95"]=np.quantile(samples,[.025,.975],axis=0).tolist()
    return v


def cosine(a,b):
    return (a*b).sum(-1)/np.maximum(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1),1e-12)


def auc(y,x,g):
    counts=[len(set(g[y==c])) for c in (0,1)]
    if min(counts)<10: return dict(families_by_class=counts,auc=None)
    _,ix,n=np.unique(g,return_inverse=True,return_counts=True)
    return dict(families_by_class=counts,auc=float(roc_auc_score(y,x,sample_weight=1/n[ix])))


def classify(rows):
    d={(r["group"],r["side"],r["condition"]):i for i,r in enumerate(rows)}
    def at(i,tag,flip=0):
        r=rows[i];return d[r["group"],r["side"]^flip,tag]
    keep=[i for i,r in enumerate(rows) if r["condition"]=="conflict" and r["split"]=="test"]
    def valid(i):
        return all(rows[at(i,t)]["choice"]=="correct" for t in ("agree","missing","other"))
    selected=[i for i in keep if valid(i) and rows[i]["choice"] in ("correct","foil")]
    return at,keep,selected


def descriptive(rows,keep,selected):
    counts=defaultdict(Counter)
    for i in keep:
        r=rows[i]
        for key in ("all",r["level"]+"/"+r["mode"]):
            counts[key][r["choice"]]+=1;counts[key]["total"]+=1
            if i in selected:counts[key]["qualified_"+r["choice"]]+=1
    return dict(counts)


def analyze(flow):
    rows=load(flow/"rows.json");cfg=load(flow/"config.json")
    with np.load(flow/"flow.npz") as f:z=dict(f)
    trace=Path(cfg["trace"])
    at,keep,selected=classify(rows)
    group=np.array([r["family"] for r in rows])
    out={"E00_screen":descriptive(rows,keep,set(selected))}
    out["E00_screen"]["test_families"]=len(set(group[keep]))
    out["E00_screen"]["effective_failure_families"]=len(set(group[i] for i in selected if rows[i]["choice"]=="foil"))
    cal=np.array([r["condition"]=="agree" and r["split"]=="cal" for r in rows])
    def calibrated(k):
        x=z[k];return (x-x[cal].mean(0))/x[cal].std(0).clip(1e-5)
    loss=calibrated("conditional")
    transition=calibrated("transition")
    # Layers vary within the same stage; stages are prompt, intermediate, value prefix.
    keys=["conditional_gap","transition_gap","knn_gap","ridge_gap","conditional","blind"]
    def aggregate(indices,fn,ci=False):return avg([(group[i],fn(i)) for i in indices],ci)
    y=np.array([int(rows[i]["choice"]=="foil") for i in selected])
    out["E01_misbinding"]={k:{label:auc(y,z[k][selected,l,s],group[selected])
        for label,l,s in (("prompt",-1,0),("middle",-1,1),("value",-1,2))} for k in keys}
    out["E02_direction"]={}
    out["E03_recovery"]={}
    out["E04_switching"]={}
    out["E05_transition"]={}
    out["E06_joint"]={}
    out["E14_forecast"]={}
    for estimator in ("fm","linear"):
        for stat in ("alignment","error"):
            key=estimator+"_"+stat
            out["E14_forecast"][key]={
                "paired_conflict_minus_agree":aggregate(keep,lambda i:z[key][i]-z[key][at(i,"agree")],True),
                "by_choice":{label:aggregate([i for i in selected if rows[i]["choice"]==label],lambda i:z[key][i],True)
                             for label in ("correct","foil")}}
    out["E07_prefix"]={}
    families=defaultdict(dict)
    for i in keep:
        r=rows[i];families[(group[i],r["level"],r["side"])][r["mode"]]=i
    out["E07_copy_vs_map"]={}
    for k in ["early_code","early_flag","late_code","late_flag"]:
        diffs=[]
        for (fam,level,side),pair in families.items():
            def read_ratio(index):
                with np.load(trace/(rows[index]["file"]+".npz")) as f:
                    x=f[k].astype(float).clip(1e-12)
                    return float(np.log(x[len(x)//2:,0,-1]/x[len(x)//2:,1,-1]).mean())
            diffs.append((fam,read_ratio(pair["copy"])-read_ratio(pair["mapped"])))
        out["E07_copy_vs_map"][k]=avg(diffs,True)
    out["E08_recruitment"]={}
    out["E09_capacity"]={}
    out["E10_instability"]={}
    def margin(i):return rows[i]["margin"]["early_code"]
    # Compare model-predicted direction with a real, identical-history selector flip.
    for name in ("conditional_dir","transition_dir","ridge_dir"):
        out["E02_direction"][name]=aggregate(keep,lambda i:cosine(z[name][i],z["z"][i]-z["z"][at(i,"conflict",1)]),True)
    out["E02_clean_repair"]={}
    for key in ("conditional_repair","transition_repair"):
        out["E02_clean_repair"][key]=aggregate(keep,lambda i:cosine(z[key][i],z["z"][at(i,"agree")]-z["z"][i]),True)
    # Continuous scores and sensitivity remain measurable when there are no greedy failures.
    margin_losses=[margin(at(i,"missing"))-margin(i) for i in keep]
    out["E10_continuous"]={}
    for name in ("conditional","sensitivity","transition","conditional_gap"):
        out["E10_continuous"][name]=[corr(z[name][keep,-1,s],margin_losses) for s in range(3)]
    for tag in ("correct","foil","other","invalid"):
        ix=[i for i in selected if rows[i]["choice"]==tag]
        if not ix:continue
        out["E03_recovery"][tag]=aggregate(ix,lambda i:loss[i],True)
        out["E04_switching"][tag]=aggregate(ix,lambda i:z["conditional_gap"][i],True)
        out["E05_transition"][tag]=aggregate(ix,lambda i:transition[i],True)
        def capacity(i):
            a=loss[i,:,-1]
            inc=np.diff(a)
            return [max(a),a[-1],sum(inc.clip(min=0)),sum((-inc).clip(min=0)),max(a)-a[-1]]
        out["E09_capacity"][tag]=aggregate(ix,capacity,True)
    # Pair on initial severity without reusing controls. Report coverage, including zero matches.
    matched=[]; used=set()
    correct=[i for i in selected if rows[i]["choice"]=="correct"]
    for i in selected:
        if rows[i]["choice"]!="foil":continue
        candidates=[j for j in correct if j not in used and group[j]!=group[i] and
            all(rows[i][key]==rows[j][key] for key in ("side","mode","level"))]
        if not candidates:continue
        j=min(candidates,key=lambda j:abs(loss[i,0,-1]-loss[j,0,-1]))
        if abs(loss[i,0,-1]-loss[j,0,-1])>.25:continue
        used.add(j)
        matched.append((group[i],[loss[i,0,-1]-loss[j,0,-1],loss[i,-1,-1]-loss[j,-1,-1],
                          (loss[j,0,-1]-loss[j,-1,-1])-(loss[i,0,-1]-loss[i,-1,-1])]))
    out["E03_matched"]=dict(pairs=len(matched),contrast=avg(matched))
    out["E04_crossings"]={}
    for label in ("correct","foil"):
        ix=[i for i in selected if rows[i]["choice"]==label]
        def crossings(i):
            gap=z["conditional_gap"][i,:,-1]
            return [float(gap[0]>0),float(gap[-1]>0),int(gap[0]<=0 and gap[-1]>0),
                    int(gap[0]>0 and gap[-1]<=0),int(np.count_nonzero(np.diff(gap>0)))]
        out["E04_crossings"][label]=aggregate(ix,crossings,True)
    for name in ("margin","conditional","transition"):
        def joint(i):
            def f(k):
                j=at(i,k)
                return -margin(j) if name=="margin" else float(z[name][j,-1,-1])
            return f("joint")-f("other")-f("conflict")+f("agree")
        out["E06_joint"][name]=aggregate(keep,joint,True)
    curves=defaultdict(list); raw=defaultdict(list);natural=defaultdict(list)
    for i in keep:
        r=rows[i]
        with np.load(trace/(r["file"]+".npz")) as f:
            def ratio(k):
                w=f[k].astype(float).clip(1e-12);l=w.shape[0]//2
                return np.log(w[l:,0]/w[l:,1]).mean(0)
            v=[ratio(k) for k in ("early_code","early_flag","late_code","late_flag")]
            last=[float(a[-1]) for a in v]
            assert len(v[0])==len(v[1]) and len(v[2])==len(v[3])
            a,b,c,d=last
            for cohort in [r["mode"],r["mode"]+"/"+r["level"]]:
                curves[cohort].append((group[i],[v[0][0],a,b,c,d,a-b,c-d,(a-b+c-d)/2]))
            if "natural" in f:
                natural[r["mode"]+"/"+r["choice"]].append((group[i],[ratio("natural")[0],ratio("natural")[-1]]))
            w=f["early_code"].astype(float).clip(1e-12)
            log=np.log(w[len(w)//2:]).mean(0)
            raw[r["mode"]].append((group[i],np.c_[log[:,0],log[:,-1],log[:,-1]-log[:,0]]))
    out["E07_prefix"]={k:avg(v,True) for k,v in curves.items()}
    out["E07_natural"]={k:avg(v,True) for k,v in natural.items()}
    out["E08_recruitment"]={k:avg(v,True) for k,v in raw.items()}
    # Stability proxy and calibration-free ablation: single-stage conditions vs time variation.
    for name,v in [("sensitivity",z["sensitivity"][selected,-1,0]),("peak",loss[selected,:,-1].max(1)),("terminal",loss[selected,-1,-1]),
                   ("transition",transition[selected,-1,-1]),("trajectory_sd",loss[selected,:,-1].std(1))]:
        out["E10_instability"][name]=auc(y,v,group[selected])
    # Continuous outcomes do not require class balance.
    out["margin_loss"]=aggregate(keep,lambda i:margin(at(i,"missing"))-margin(i),True)
    return out


def corr(x,y):
    if len(x)<3 or np.ptp(x)==0 or np.ptp(y)==0:return None
    return float(spearmanr(x,y)[0])


def edits(flow,root):
    meta=load(root/"manifest.json");rows=load(flow/"rows.json")
    if file_hash(flow/"flow.npz")!=meta["flow_hash"]:raise ValueError("wrong fitted model")
    results=defaultdict(list); thresholds=defaultdict(list);predict=defaultdict(list)
    expected=[i for i,r in enumerate(rows) if r["condition"]=="conflict" and
              (r["family"] in meta["primary"] or r["group"] in meta["extra"])]
    with np.load(flow/"flow.npz") as z:loss=z["sensitivity"]
    load_cached_layers=load(flow/"config.json")["manifest"]["layers"]
    for i in expected:
        r=load(root/f"{i}.json");g=r["family"]; cohort=r["cohort"]
        per=defaultdict(list)
        for t in r["trials"]:
            key=f'{cohort}/L{t["layer"]}/S{t["stage"]}/{t["arm"]}'
            bin_id=key+"/"+str(t["dose"])
            item=[t["gain"],int(t["margin"]>0)-int(r["base"]["margin"]>0)]
            if "free" in t:
                item.extend([int(t["free"]=="correct")-int(r["free_base"]=="correct"),
                             int(t["free"]=="correct" and r["free_base"]!="correct"),
                             int(t["free"]!="correct" and r["free_base"]=="correct")])
            results[bin_id].append((g,item))
            per[key].append(t)
            if t["arm"]=="suppress":
                predict[bin_id].append([t["predicted_alignment"],t["gain"]])
        for key,trials in per.items():
            changes=[t["dose"] for t in trials if (t["margin"]>0)!=(r["base"]["margin"]>0)]
            thresholds[key].append((g,min(changes) if changes else None,loss[i,load_cached_layers.index(trials[0]["layer"]),trials[0]["stage"]]))
    budget={}
    for k,items in thresholds.items():
        vals=[v for g,v,x in items if v is not None]
        budget[k]=dict(total=len(items),crossings=len(vals),right_censored=len(items)-len(vals),
            minimum_tested_median=float(np.median(vals)) if vals else None,
            risk_rho=corr([x for g,v,x in items],[int(v is not None) for g,v,x in items]))
    return {"E11_steering":{k:avg(v,True) for k,v in results.items()},
            "E12_benefit":{k:dict(n=len(v),rho=corr(*zip(*v))) for k,v in predict.items()},
            "E13_reversibility":budget}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("flow",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--edits",type=Path)
    args=p.parse_args()
    result=analyze(args.flow)
    if args.edits:result.update(edits(args.flow,args.edits))
    args.out.mkdir(exist_ok=True,parents=True)
    for k,v in result.items():dump(args.out/(k+".json"),v)
    print(result["E00_screen"])
