"""Only complete OOD runs qualify. No BFCL feedback in selection."""
from joint_config import ROOT,MODELS,digest,json,STAGES,N,order_digest
from mt_inputs import freeze

def shortlist(report):
    p,c=(report["views"][k] for k in ("polluted","clean"))
    dropped=report.get("stopped",{})
    active=report.get("completed",list(p))
    if (set(p)!=set(c) or len(p)!=30 or not active or active[0]!="vanilla" or len(set(active))!=len(active)
            or set(active)&set(dropped) or set(active)|set(dropped)!=set(p)):
        raise ValueError("Incomplete OOD coverage")
    total=0
    for k in p:
        n=N if k in active else dropped[k]["n"]
        if (k in dropped and (n not in STAGES[:-1] or not dropped[k]["reason"])) or p[k]["n"]!=n or c[k]["n"]!=n:
            raise ValueError("Missing scores or invalid stop")
        total+=2*n
    if report.get("n_scores",total)!=total:
        raise ValueError("Score count")
    order=sorted(active[1:],key=lambda k:(-p[k]["behavior"],-c[k]["behavior"],k))
    good=[k for k in order if p[k]["behavior"]>p["vanilla"]["behavior"]
          and c[k]["behavior"]>=c["vanilla"]["behavior"]]
    return dict(arms=["vanilla"]+good[:3],eligible=good,
                rule="full 600 only; polluted > vanilla and clean >= vanilla; sort polluted desc, clean desc, arm ID asc")

def lock_selection():
    plans={}
    table=["model,method,polluted_pct,clean_pct,delta_polluted_pp,delta_clean_pp,clean_safe,eligible,bfcl"]
    cuts=["model,method,n_pairs,reason,polluted_delta_pp,clean_delta_pp,polluted_p_upper,clean_p_upper,skipped_scores"]
    for tag in MODELS:
        f=ROOT/tag/"ood/verified.json"
        report=json.loads(f.read_text())
        pick=shortlist(report)
        if report["tag"]!=tag or pick!=report["selection"] or report["order_sha256"]!=order_digest():
            raise ValueError("Bad screen")
        for name,h in report["source_shards"].items():
            if digest(f.parent/name)!=h:
                raise ValueError("Source changed")
        plans[tag]=dict(**pick,verified_sha256=digest(f),scores=report["n_scores"])
        for name,score in [["vanilla",0.]]+report["weighted_ranking"]:
            p,c=(report["views"][v][name] for v in ("polluted","clean"))
            if p["n"]!=N or c["n"]!=N:
                raise ValueError("Partial result in ranking")
            table.append(",".join(map(str,[tag,name,p["behavior"]/6,c["behavior"]/6,p["delta_pp"],
                c["delta_pp"],score,int(name in pick["eligible"]),int(name in pick["arms"])])))
        for name,stop in report["stopped"].items():
            n=stop["n"]
            d=json.loads((f.parent/f"stage{n}/decision.json").read_text())["decisions"][name]
            p,c=(d["views"][v] for v in ("polluted","clean"))
            cuts.append(",".join(map(str,[tag,name,n,"+".join(stop["reason"]),p["delta_pp"],c["delta_pp"],
                                          p["p_upper"],c["p_upper"],2*(N-n)])))
    freeze(ROOT/"selection.json",plans)
    for name,lines in (("clean_safe",table),("early_stopped",cuts)):
        (ROOT/(name+".csv")).write_text("\n".join(lines)+"\n")
    return plans
