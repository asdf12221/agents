"""F3: compare frozen-source and target-clean calibration on held-out target seeds."""
from pathlib import Path
import argparse
import json
import numpy as np
from core_common import evaluate_conformal_deployment,evaluate_detector_full,split_by_seed_id,sha256_file,load_v3_cache


def evaluate(cache,score,source,frac):
    groups=cache["te_seed_ids"].astype(str)
    views=cache["te_views"].astype(str)
    ids=cache["te_sample_ids"].astype(str)
    target,held=split_by_seed_id(groups,frac_a=frac,seed=127)
    target &= views=="clean"
    if not target.any() or set(views[held])!={"clean","polluted"}:
        raise ValueError("require target clean calibration and held-out paired views")
    if set(ids[held & (views=="clean")])!=set(ids[held & (views=="polluted")]):
        raise ValueError("unpaired target data")
    calc=evaluate_conformal_deployment(score[target],groups[target],views[target],score[held],groups[held],views[held])
    frozen={}
    for name,info in source.items():
        result=dict(threshold=info["threshold"],feasible=info["feasible"])
        for v in ("clean","polluted"):
            m=held & (views==v)
            mx={}
            for g,s in zip(groups[m],score[m]): mx[g]=max(mx.get(g,-np.inf),float(s))
            result[v+"_trigger_rate"]=float(np.mean(np.array(list(mx.values()))>info["threshold"])) if info["feasible"] else None
        frozen[name]=result
    metrics=evaluate_detector_full(score[held],cache["te_labels"][held],ids[held],views[held],cache["te_pollution_types"][held])
    return dict(calibration_groups=sorted(set(groups[target])),evaluation_groups=sorted(set(groups[held])),
                frozen=frozen,recalibrated=calc,heldout=metrics)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--scores",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--fraction",type=float,default=.3)
    args=p.parse_args()
    if not 0<args.fraction<1: p.error("invalid split")
    cache=load_v3_cache(args.cache)
    report=json.loads((args.scores/"module_a_36d_summary.json").read_text(encoding="utf8"))
    if report["manifest"]["cache_sha256"]!=sha256_file(args.cache): raise ValueError("cache mismatch")
    scores=np.load(args.scores/f"module_a_36d_seed{args.seed}.npz")
    result={k:evaluate(cache,scores[k],v["conformal"],args.fraction)
            for k,v in report["per_seed"][str(args.seed)].items()}
    with args.out.open("x",encoding="utf8") as f: json.dump(result,f,indent=2)
