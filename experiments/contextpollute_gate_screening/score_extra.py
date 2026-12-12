"""Pair the five diagnostics with the verified 600-example baseline cohort."""
from screen_data import OUT,VIEWS,TEST,VAL,rows,digest,save,load_data
from score_localization import summarize,counts,FULL
from extra_worker import ROOT,SHARDS,signature,read_screen,frozen,ARMS
from locate import contract
import json


def main():
    val,test=load_data()
    sig=signature()
    frozen(sig)
    baseline=json.loads((OUT/"verified.json").read_text())
    audit=json.loads((OUT/"input_audit.json").read_text())
    if (baseline["contract"]!=contract() or baseline["views"]!=1200 or baseline["generated_tokens"]!=0
            or audit["targets_sha256"]!=digest(OUT/"targets.jsonl") or digest(TEST)!=audit["test_sha256"]
            or digest(VAL)!=audit["val_sha256"]):
        raise ValueError("Original screening protocol mismatch")
    base={}
    extra={}
    for i in range(SHARDS):
        for s in rows(OUT/f"shards/locator.{i}.jsonl"):
            key=s["sample_id"],s["view"],s["seed_id"]
            if key in base or s["contract"]!=baseline["contract"] or s["generated_tokens"]!=0:
                raise ValueError("Bad baseline record")
            base[key]=s
        for s in read_screen(test,i,sig,True):
            key=s["sample_id"],s["view"],s["seed_id"]
            if key in extra:
                raise ValueError("Duplicate additional record")
            extra[key]=s
    pairs=rows(OUT/"targets.jsonl")
    expected=[(r["id"],v,r["provenance"]["seed_id"]) for r in test for v in VIEWS]
    if [(r["sample_id"],r["view"],r["seed_id"]) for r in pairs]!=expected or set(expected)!=set(extra) or set(base)!=set(extra):
        raise ValueError("Incomplete cohort")
    for k,r in zip(expected,pairs):
        s=extra[k]
        if s["length"]!=r["length"] or s["n_units"]!=len(r["units"]):
            raise ValueError("Different localization boundaries")
        r["selected"]=dict(base[k]["selected"],**s["selected"])
        for name in ARMS:
            counts(r,s["selected"][name])
    report=summarize("held_out",pairs,FULL|set(ARMS))
    previous=json.loads((OUT/"localization.json").read_text())
    if [r for r in report if r["arm"] in FULL]!=[r for r in previous if r["cohort"]=="held_out"]:
        raise ValueError("Inconsistent baseline bootstrap")
    save(ROOT/"localization.json",report+[r for r in previous if r["cohort"]=="cached"])
    save(ROOT/"verified.json",dict(views=len(extra),pairs=600,seed_clusters=328,bootstrap=10000,arms=list(ARMS),
         signature=sig,generated_tokens=0,r3_target="validation tool name gain proxy",r6_target="unprotected echo",
         diagnostics={v:{name:sum(s[name] for s in extra.values() if s["view"]==v)
           for name in ("r4_disagree","r6_disagree","r6_aged_wins","r10_flip","full_context_prefills",
                        "no_history_prefills","teacher_forced_branches","r10_steps")} for v in VIEWS}))
    print("PASS all additional routes and paired baselines")


if __name__=="__main__":
    main()
