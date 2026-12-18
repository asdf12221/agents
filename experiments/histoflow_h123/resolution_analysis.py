"""Group-level contrasts, rescue and collateral damage. Old caches require no GPU."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from design import dump
from datasets_h123 import load
from outcomes import records,stats,transition
from resolution_data import TAGS


def metric(rows,fn):
    return stats([(r["group"],float(fn(r))) for r in rows])


def arm(r,k="base"): return r["arms"][k]


def absolute(rows):
    return dict(exact=metric(rows,lambda r:arm(r)["exact"]),
        foil=metric(rows,lambda r:arm(r)["choice"]=="foil"),
        other_error=metric(rows,lambda r:arm(r)["choice"]=="other"),
        margin=metric(rows,lambda r:arm(r)["margin"]),
        hit_limit=sum(arm(r)["hit_limit"] for r in rows))


def load_blocks(root):
    m=load(Path(root)/"manifest.json")
    by=defaultdict(dict); files={}
    for f,r in records(root):
        if r["dataset"]!="switch": raise ValueError("use --legacy for old runs")
        k=(r["group"],r["load"],r["side"])
        tag=r["condition"]
        if tag in by[k]: raise ValueError("duplicate cell")
        expected={"base"}
        if r["group"] in m["selected"]: expected.update(("sham","matched","rotate","rival","trusted"))
        if set(r["arms"])!=expected: raise ValueError("missing intervention arm")
        if "sham" in expected and arm(r)!=arm(r,"sham"): raise ValueError("sham failed")
        by[k][tag]=r
        files[k,tag]=f.with_suffix(".npz")
    groups=sorted(set(k[0] for k in by))
    if len(groups)!=m["design"]["n"]: raise ValueError("incomplete groups")
    keys=[(g,n,s) for g in groups for n in m["design"]["loads"] for s in (0,1)]
    if set(by)!=set(keys) or any(set(v)!=set(TAGS) for v in by.values()): raise ValueError("incomplete blocks")
    return keys,by,files


def prior(root):
    by=defaultdict(dict)
    for f,r in records(root):
        if r["split"]!="test": continue
        if r["dataset"] not in ("controlled","context","factorial"): raise ValueError("unexpected dataset")
        label=r["dataset"]+("/"+r["mode"] if "mode" in r else "")
        by[label,r["key"]][r["condition"]]=r
    out={}
    for name in sorted({k[0] for k in by}):
        tag,ref={"context":("polluted",None),"controlled":("relevant","irrelevant"),
                 "factorial":("same","other")}[name.split("/")[0]]
        blocks=[v for (n,k),v in by.items() if n==name]
        complete=[d for d in blocks if all("exact" in d[t]["arms"].get("base",{})
                    for t in (["clean",tag,ref] if ref else ["clean",tag]))]
        info=out[name]=dict(eligible=len(blocks),decoded=len(complete))
        if not complete: continue
        info["clean_to_conflict"]=transition([(d[tag]["group"],arm(d["clean"])["exact"],
                                            arm(d[tag])["exact"]) for d in complete])
        rows=[d for d in complete if arm(d["clean"])["exact"] and (not ref or arm(d[ref])["exact"])]
        for success,title in [(1,"resolved"),(0,"failed")]:
            subset=[d for d in rows if arm(d[tag])["exact"]==success]
            info[title]=dict(rows=len(subset),groups=len(set(d[tag]["group"] for d in subset)),
                arg_logp_delta=stats([(d[tag]["group"],arm(d[tag])["args_logp"]-arm(d[ref or "clean"])["args_logp"])
                    for d in subset if all("args_logp" in arm(d[k]) for k in [tag,ref or "clean"])]))
    return out


def effects(keys,by):
    cases=[by[k] for k in keys]
    out={"conditions":{t:absolute([d[t] for d in cases]) for t in TAGS}}
    def paired(fn,subset=cases):
        return stats([(d["conflict"]["group"],float(fn(d))) for d in subset])
    for ref in TAGS[:-1]:
        out["conflict_minus_"+ref]=dict(
            excess_error=paired(lambda d:arm(d[ref])["exact"]-arm(d["conflict"])["exact"]),
            margin_loss=paired(lambda d:arm(d[ref])["margin"]-arm(d["conflict"])["margin"]),
            transitions=transition([(d[ref]["group"],arm(d[ref])["exact"],arm(d["conflict"])["exact"])
                                   for d in cases]))
    return out


def h3(rows):
    out={}
    for name in ("rival","matched","rotate","trusted","sham"):
        pairs=[(r["group"],arm(r)["exact"],arm(r,name)["exact"]) for r in rows]
        out[name]=transition(pairs)
        out[name]["margin_gain"]=metric(rows,lambda r:arm(r,name)["margin"]-arm(r)["margin"])
    for control in ("matched","rotate","trusted"):
        out["rival_minus_"+control]=dict(
            exact=metric(rows,lambda r:arm(r,"rival")["exact"]-arm(r,control)["exact"]),
            margin=metric(rows,lambda r:arm(r,"rival")["margin"]-arm(r,control)["margin"]))
    return out


def analyze(root,flow=False,original=None):
    from resolution_probes import diagnostics
    keys,by,files=load_blocks(root)
    out={"all":effects(keys,by),"strata":{}}
    for load_n,side in sorted({k[1:] for k in keys}):
        out["strata"][f"load{load_n}_trusted_{'first' if side==0 else 'last'}"]=effects(
            [k for k in keys if k[1:]==(load_n,side)],by)
    pairs=[(by[k]["conflict"],by[k[0],k[1],1]["conflict"]) for k in keys if k[2]==0]
    patterns=Counter()
    for a,b in pairs:
        # Foil and gold switch roles when the requested source changes.
        choices=(arm(a)["choice"],arm(b)["choice"])
        patterns[{("correct","correct"):"both_correct",("correct","foil"):"always_first",
                  ("foil","correct"):"always_last",("foil","foil"):"both_reversed"}.get(choices,"other_error")]+=1
    out["same_history_switch"]=dict(counts=patterns,
        recency_error_gap=stats([(a["group"],arm(b)["exact"]-arm(a)["exact"]) for a,b in pairs]),
        recency_margin_gap=stats([(a["group"],arm(b)["margin"]-arm(a)["margin"]) for a,b in pairs]))
    # Subtract the missing-source contrast to distinguish a wrong value from fewer correct cues.
    out["recency_by_conflict"]={}
    for n in sorted({k[1] for k in keys}):
        tasks=[(by[k],by[k[0],k[1],1]) for k in keys if k[1]==n and k[2]==0]
        def loss(d,field): return arm(d["missing"])[field]-arm(d["conflict"])[field]
        out["recency_by_conflict"][str(n)]={field:stats([(a["agree"]["group"],loss(a,field)-loss(b,field))
            for a,b in tasks]) for field in ("exact","margin")}
    qualified=[k for k in keys if all(arm(by[k][t])["exact"] for t in TAGS[:-1])]
    out["qualified"]=dict(total=len(keys),eligible=len(qualified),
        distinct_groups=len(set(k[0] for k in qualified)),
        choices=Counter(arm(by[k]["conflict"])["choice"] for k in qualified))
    selected=[k for k in keys if "rival" in by[k]["conflict"]["arms"]]
    if selected:
        out["interventions"]={tag:h3([by[k][tag] for k in selected]) for tag in TAGS}
        out["interventions"]["conflict_specific_gain"]=stats([
            (k[0],(arm(by[k]["conflict"],"rival")["exact"]-arm(by[k]["conflict"])["exact"])-
                   (arm(by[k]["agree"],"rival")["exact"]-arm(by[k]["agree"])["exact"])) for k in selected])
    if original:
        from resolution_probes import original_probe
        out["original_probe"]=original_probe(original,root,keys,by,files,qualified)
    out["diagnostics"]=diagnostics(keys,by,files,qualified,flow)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--out",required=True)
    p.add_argument("--legacy",action="store_true")
    p.add_argument("--flow",action="store_true")
    p.add_argument("--original",help="optional previous controlled cache directory")
    args=p.parse_args()
    result=prior(args.root) if args.legacy else analyze(args.root,args.flow,args.original)
    dump(args.out,result)
    if args.legacy: print(result)
    else:
        print(result["qualified"],result["same_history_switch"]["counts"])
        print("conflict - missing",result["all"]["conflict_minus_missing"]["excess_error"])
        print("probes",result["diagnostics"]["status"])
