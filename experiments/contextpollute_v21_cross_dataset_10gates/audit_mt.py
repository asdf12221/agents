"""Only official BFCL state scores count. Trigger rate uses successful requests, not dialogue count."""
import numpy as np
from joint_config import ROOT,CATS,save,digest,rows,json
from mt_protocol import check_category,records
from mt_report import B,SEED,paired

def count_requests(dest,mode,n_cases=200):
    attempts={}
    for r in rows(dest/"trace.jsonl"):
        if r["mode"]!=mode or type(r["triggered"])!=bool or (mode=="vanilla" and r["triggered"]):
            raise ValueError("Trace mixed modes or invalid trigger")
        attempts.setdefault(r["id"],{}).setdefault(r["attempt"],{})[r["step"]]=r
    totals={}
    for cat in CATS:
        hits=[]
        for rec in records(dest,cat,n_cases):
            tokens=[int(n) for turn in rec["input_token_count"] for n in turn]
            # After a restart only retain the last request sequence for the committed result.
            steps=list(attempts[rec["id"]].values())[-1]
            if not tokens or sorted(steps)!=list(range(1,len(tokens)+1)) or [steps[j+1]["prompt_tokens"] for j in range(len(tokens))]!=tokens:
                raise ValueError("Unmatched trace "+rec["id"])
            hits.extend(steps.values())
        n=len(hits)
        triggered=sum(r["triggered"] for r in hits)
        eligible=sum(r["n_hist_tool_units"]>0 for r in hits)
        totals[cat]=dict(requests=n,triggered=triggered,trigger_pct=100*triggered/n,with_history=eligible,
                  with_history_trigger_pct=100*sum(r["triggered"] for r in hits if r["n_hist_tool_units"])/eligible if eligible else None)
    return totals

def check_arm(dest,mode):
    cats={cat:check_category(dest,cat)[0] for cat in CATS}
    stats=count_requests(dest,mode)
    for cat in CATS:
        cats[cat].update(stats[cat])
    gap=cats[CATS[1]]["trigger_pct"]-cats[CATS[0]]["trigger_pct"]
    report=dict(mode=mode,categories=cats,n=400,correct=sum(c["correct"] for c in cats.values()),
          long_minus_base_trigger_pp=gap,trace_sha256=digest(dest/"trace.jsonl"))
    save(dest/"verified.json",report)
    return report

def summarize(tag,arms,meta):
    folder=ROOT/tag/"bfcl"
    res=dict(tag=tag,arms={},paired={},clusters=200,bootstrap=B)
    sets={"all":list(range(200)),**{k:meta[k] for k in ("equal_question","equal_question_state")}}
    for name in arms:
        dest=folder/name
        summary=check_arm(dest,name)
        res["arms"][name]=summary
        ok=[]
        for cat in CATS:
            _,bad=check_category(dest,cat)
            ok.append([int(f"{cat}_{i}" not in bad) for i in range(200)])
        scores=np.asarray(ok,dtype=np.int8)
        if int(scores.sum())!=summary["correct"]: raise ValueError("Official mismatch")
        if name=="vanilla":
            vanilla=scores
        res["paired"][name]={}
        for label,ids in sets.items():
            n=len(ids)
            if not n: continue
            idx=np.random.default_rng(SEED).integers(0,n,size=(B,n))
            d=(scores-vanilla)[:,ids]
            report={cat:dict(accuracy_pct=float(100*scores[j,ids].mean()),**paired(d[j],idx))
                    for j,cat in enumerate(CATS)}
            # Difference-in-differences, same scenario indices in both subsets.
            gap=d[1]-d[0]
            report["long_minus_base_gain_pp"]=float(100*gap.mean())
            report["gain_gap_ci95_pp"]=np.percentile(100*gap[idx].mean(1),[2.5,97.5]).tolist()
            res["paired"][name][label]=report
    save(folder/"verified.json",res)
    return res
