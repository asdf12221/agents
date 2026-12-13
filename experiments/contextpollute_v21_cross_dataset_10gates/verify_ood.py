"""Audit every completed view and re-derive every stop from its matched prefix."""
import sys
from joint_config import (DATA,MODELS,ROOT,LIMIT,signature,rows,Path,digest,batch,
                          wave_config,order_digest,STAGES,N,VIEWS,RULE)
from run_v21_10gates_eval import resolve_arms,score_prediction,_seed_cluster_bootstrap_ci
from run_contextpollute_gated_eval import load_official_metrics,parse_action_compat
from stopping import advance
from mt_inputs import freeze

def stats(items,full):
    n=len(items)
    delta=[x[0] for x in items]
    result=dict(n=n,behavior=sum(a["behavior_correct"] for _,_,a in items),
                vanilla_behavior=sum(a["behavior_correct"]-d for d,_,a in items),
                tool_correct=sum(a["tool_name_correct"] for _,_,a in items),
                arg_exact_given_tool=sum(a["arg_exact_match"] for _,_,a in items if a["tool_name_correct"]),
                triggers=sum(a["triggered"] for _,_,a in items),delta_pp=100*sum(delta)/n,
                wins=delta.count(1),losses=delta.count(-1),ties=delta.count(0))
    if full and n==N:
        result["ci95_pp"]=list(_seed_cluster_bootstrap_ci(delta,[s for _,s,_ in items]))
    return result

def verify(tag,until=N):
    data=rows(DATA)
    arms=resolve_arms("all")
    if tag not in MODELS or until not in STAGES or len(arms)!=30 or len(set(arms))!=30:
        raise ValueError("Invalid screen")
    if len({x["provenance"]["seed_id"] for x in data})!=328:
        raise ValueError("Wrong OOD split")
    folder=ROOT/tag/"ood"
    metrics=load_official_metrics(Path("third_party/Contextpollute"))
    checksums={}
    values={v:{a:[] for a in arms} for v in VIEWS}
    stopped={}
    active=arms
    total=0
    for end in STAGES:
        group=batch(data,end)
        cfg=wave_config(signature(MODELS[tag],DATA,active,4,LIMIT),end)
        start=folder/f"stage{end}"
        for i in range(4):
            path=start/f"shards/ood600.shard{i}.jsonl"
            records=rows(path)
            checksums[str(path.relative_to(folder))]=digest(path)
            expected=[(r,v) for r in group[i::4] for v in VIEWS]
            if len(records)!=len(expected):
                raise ValueError(f"Missing {tag} {end} shard rows: {i}")
            for (r,v),rec in zip(expected,records):
                if ((r["id"],v,r["provenance"]["seed_id"])!=(rec["id"],rec["view"],rec["seed_id"])
                        or list(rec["arms"])!=active or cfg!=rec["config"]):
                    raise ValueError("Invalid ID, view, seed, signature or surviving arms")
                baseline=rec["arms"]["vanilla"]
                for name,a in rec["arms"].items():
                    scored=score_prediction(metrics,parse_action_compat,a["pred_text"],r)
                    if any(scored[k]!=a[k] for k in scored):
                        raise ValueError(f"Official mismatch: {i} {name}")
                    if (name=="vanilla" and a["triggered"]) or (not a["triggered"] and a["pred_text"]!=baseline["pred_text"]):
                        raise ValueError(f"Untriggered arm diverged: {name}")
                    # Only keep the compact scored fields for earlier stages.
                    values[v][name].append((scored["behavior_correct"]-baseline["behavior_correct"],
                                            rec["seed_id"],dict(scored,triggered=a["triggered"])))
                    total+=1
        views={v:{a:stats(items,end==N) for a,items in values[v].items()} for v in VIEWS}
        if any(views[v][a]["n"]!=end for v in VIEWS for a in active):
            raise ValueError("Unmatched pairs")
        if end!=N:
            decision=advance(active,end,views)
            decision.update(tag=tag,order_sha256=order_digest(),rule=RULE,
                            source_shards=dict(checksums),cumulative_scores=total)
            f=start/"decision.json"
            freeze(f,decision)
            checksums[str(f.relative_to(folder))]=digest(f)
            for a in decision["stopped"]:
                stopped[a]=dict(n=end,reason=decision["decisions"][a]["reason"])
            active=decision["keep"]
            print("PASS",tag,end,"dropped",decision["stopped"],"active",len(active),flush=True)
            if end==until:
                return decision
    from selection import shortlist
    report=dict(tag=tag,n_pairs=N,n_scores=total,saved_scores=2*N*len(arms)-total,seed_clusters=328,
             bootstrap=10000,source_shards=checksums,views=views,stopped=stopped,completed=active,
             order_sha256=order_digest(),rule=RULE)
    scores={k:views["polluted"][k]["delta_pp"]+2*min(0.,views["clean"][k]["delta_pp"]) for k in active[1:]}
    report["weighted_ranking"]=[list(x) for x in sorted(scores.items(),key=lambda p:-p[1])]
    report["selection"]=shortlist(report)
    freeze(folder/"verified.json",report)
    print("PASS",tag,total,"scores, skipped",report["saved_scores"],"selected",report["selection"]["arms"],flush=True)
    return report

if __name__=="__main__":
    verify(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else N)
