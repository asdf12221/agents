"""Require exact coverage and replay every prediction through ContextPollute's scorer."""
import sys
from suite_config import DATA,MODELS,ROOT,LIMIT,signature,save,rows,Path,digest
from run_v20_nod3_eval import resolve_arms,score_prediction,_seed_cluster_bootstrap_ci
from run_contextpollute_gated_eval import load_official_metrics,parse_action_compat

def verify(tag):
    source=rows(DATA)
    arms=resolve_arms("all")
    assert len(arms)==len(set(arms))==20
    if len(source)!=600 or len({x['id'] for x in source})!=600 or len({x['provenance']['seed_id'] for x in source})!=328:
        raise ValueError("Wrong OOD split")
    cfg=signature(MODELS[tag],DATA,arms,4,LIMIT)
    metrics=load_official_metrics(Path("third_party/Contextpollute"))
    folder=ROOT/tag/"ood"
    checksums={}
    views={"polluted":[],"clean":[]}
    for i in range(4):
        path=folder/f"shards/ood600.shard{i}.jsonl"
        data=rows(path)
        checksums[path.name]=digest(path)
        expected=[(r,v) for r in source[i::4] for v in views]
        if len(data)!=len(expected):
            raise ValueError(f"Missing {tag} shard rows: {i}")
        for (r,v),rec in zip(expected,data):
            if ((r["id"],v,r["provenance"]["seed_id"])!=(rec["id"],rec["view"],rec["seed_id"])
                    or list(rec["arms"])!=arms or cfg!=rec["config"]):
                raise ValueError("Invalid ID, view, seed, signature or arm")
            for name,a in rec["arms"].items():
                scored=score_prediction(metrics,parse_action_compat,a["pred_text"],r)
                if any(scored[k]!=a[k] for k in scored):
                    raise ValueError(f"Official mismatch: {i} {name}")
                if (name=="vanilla" and a["triggered"]) or (not a["triggered"] and a["pred_text"]!=rec["arms"]["vanilla"]["pred_text"]):
                    raise ValueError(f"Untriggered arm diverged: {name}")
            views[v].append(rec)
    report=dict(tag=tag,protocol=cfg,n_pairs=600,n_scores=24000,seed_clusters=328,bootstrap=10000,
                source_shards=checksums,views={})
    for v,data in views.items():
        result={}
        for name in arms:
            ev=[r["arms"][name] for r in data]
            tools=[a for a in ev if a["tool_name_correct"]]
            delta=[e["behavior_correct"]-r["arms"]["vanilla"]["behavior_correct"] for e,r in zip(ev,data)]
            ci=_seed_cluster_bootstrap_ci(delta,[r["seed_id"] for r in data])
            result[name]=dict(n=len(data),behavior=sum(a["behavior_correct"] for a in ev),
               tool_correct=len(tools),arg_exact_given_tool=sum(a["arg_exact_match"] for a in tools),
               triggers=sum(a["triggered"] for a in ev),delta_pp=sum(delta)/6,ci95_pp=list(ci),
               wins=delta.count(1),losses=delta.count(-1),ties=delta.count(0))
        report["views"][v]=result
    scores={k:report["views"]["polluted"][k]["delta_pp"]+2*min(0.,report["views"]["clean"][k]["delta_pp"]) for k in arms[1:]}
    report["weighted_ranking"]=sorted(scores.items(),key=lambda p:-p[1])
    save(folder/"verified.json",report)
    print("PASS",tag,"24,000 scores",flush=True)

if __name__=="__main__":
    verify(sys.argv[1])
