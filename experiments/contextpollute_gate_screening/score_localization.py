"""Evaluate only token localization and clean false alarms. No behavioral metrics."""
from pathlib import Path
import sys
import numpy as np
import json
from screen_data import OUT,TEST,VAL,VIEWS,digest,load_data,rows,save
from cross_baselines_core import compute_span_prf

FULL={"r2_attn_only","r2_attn_minus_entity","r2_attn_entity_conflict","r5_phase_grad","r7_logit_lens",
      "r11_circuit","wed_locator","wed_gated","d3_locator","d3_gated"}
AUX={"r1_initial","r12_unprotected","r13_mismatch"}


def counts(rec,indices):
    if len(set(indices))!=len(indices) or any(type(i)!=int or not 0<=i<len(rec["units"]) for i in indices):
        raise ValueError("Invalid localized unit indices")
    selected=[rec["units"][i] for i in indices]
    return compute_span_prf(selected,rec["gold"])


def score(matrix):
    tp,p,g,trig,clean,n=matrix.T
    return 100*np.stack([tp/np.maximum(p,1),tp/np.maximum(g,1),2*tp/np.maximum(p+g,1),
                         trig/n,clean/n],axis=-1)


def summarize(group,data,names):
    # Same bootstrap draws for every method and both views in a cohort.
    seed=np.asarray([str(s["seed_id"]) for s in data[::2]])
    clusters,gi=np.unique(seed,return_inverse=True)
    rng=np.random.default_rng(1221)
    weights=rng.multinomial(len(clusters),np.full(len(clusters),1/len(clusters)),size=10000).astype(float)
    scores={}
    for arm in sorted(names):
        agg=np.zeros((len(clusters),6))
        for i,(p,c) in enumerate(zip(data[::2],data[1::2])):
            if p["sample_id"]!=c["sample_id"] or (p["view"],c["view"])!=VIEWS:
                raise ValueError("Broken pair")
            pred=p["selected"][arm]
            clean=c["selected"][arm]
            counts(c,clean)
            agg[gi[i]]+=(*counts(p,pred),int(bool(pred)),int(bool(clean)),1)
        resolved=score(np.vstack((agg.sum(axis=0),weights @ agg)))
        scores[arm]=resolved
    records=[]
    base="d3_gated" if "d3_gated" in names else None
    for arm,vals in scores.items():
        metrics={}
        for j,key in enumerate(["precision_pct","recall_pct","f1_pct","polluted_trigger_pct","clean_fp_pct"]):
            vs=vals[:,j]
            metrics[key]=round(float(vs[0]),5)
            metrics[key+"_ci95"]=[round(float(x),5) for x in np.percentile(vs[1:],[2.5,97.5])]
            if base and key in ("f1_pct","clean_fp_pct"):
                diff=vs-scores[base][:,j]
                metrics[key+"_vs_d3_pp"]=[round(float(x),5) for x in (diff[0],*np.percentile(diff[1:],[2.5,97.5]))]
        records.append(dict(cohort=group,arm=arm,pairs=len(seed),seeds=len(clusters),**metrics))
        print(group,arm,"pairs",len(seed),"F1",metrics["f1_pct"],"Clean FP",metrics["clean_fp_pct"])
    return records


def validate(cached_only=False):
    audit=json.loads((OUT/"input_audit.json").read_text())
    if any(audit[k]!=digest(p) for k,p in [("test_sha256",TEST),("val_sha256",VAL),
                ("targets_sha256",OUT/"targets.jsonl"),("cached_sha256",OUT/"cached_initial.jsonl")]):
        raise ValueError("Changed input")
    _,test=load_data()
    data=rows(OUT/"targets.jsonl")
    raw=rows(OUT/"cached_initial.jsonl")
    old={(s["sample_id"],s["view"]):s["selected"] for s in raw}
    ids=[(r["id"],v,r["provenance"]["seed_id"]) for r in test for v in VIEWS]
    if [(s["sample_id"],s["view"],s["seed_id"]) for s in data]!=ids or len(old)!=len(raw):
        raise ValueError("Unaligned inputs")
    if not cached_only:
        from locate import contract
        signature=contract()
        found={}
        for i in range(4):
            shard=rows(OUT/f"shards/locator.{i}.jsonl")
            if [(s["sample_id"],s["view"],s["seed_id"]) for s in shard] != [
                    (r["id"],v,r["provenance"]["seed_id"]) for r in test[i::4] for v in VIEWS]:
                raise ValueError(f"Incomplete shard {i}")
            for s in shard:
                k=s["sample_id"],s["view"]
                expected=FULL|({"r8_schema_guard"} if k in old else set())
                if (s["contract"]!=signature or s["prefill_calls"]!=1 or s["generated_tokens"]!=0
                        or set(s["selected"])!=expected or k in found):
                    raise ValueError("Non-localization result or incompatible checkpoint")
                found[k]=s
    subset=[]
    for r in data:
        k=r["sample_id"],r["view"]
        if bool(r["gold"])!=(r["view"]=="polluted"):
            raise ValueError("Wrong gold assignment")
        r["selected"]={}
        if not cached_only:
            s=found[k]
            if s["length"]!=r["length"] or s["n_units"]!=len(r["units"]):
                raise ValueError("Token alignment")
            r["selected"].update(s["selected"])
        if k in old:
            if set(old[k])!=AUX:
                raise ValueError("Invalid cached arms")
            r["selected"].update(old[k])
            subset.append(r)
    if len(subset)!=len(raw) or len(subset)!=audit["cached_pairs"]*2:
        raise ValueError("Unpaired cache")
    if cached_only:
        if subset:
            save(OUT/"cached_diagnostic.json",summarize("cached",subset,AUX))
        return
    report=summarize("held_out",data,FULL)
    if subset:
        report+=summarize("cached",subset,AUX|{"r8_schema_guard","d3_gated","wed_gated"})
    save(OUT/"localization.json",report)
    save(OUT/"verified.json",dict(pairs=600,views=1200,seed_clusters=328,generated_tokens=0,
         prefill_calls=1200,cached_name_pairs=len(subset)//2,bootstrap=10000,contract=signature))
    print("PASS 1200 localization-only views, no generated tokens")


if __name__=="__main__":
    validate("--cached-only" in sys.argv)
