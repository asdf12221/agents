"""Audit v19 records using held-out official evaluation and cluster-aware paired contrasts."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

from run_wed_locator_plus_d5 import ARMS, paired_bootstrap, evaluate_prediction, verify_bundle, summarize_v19

ROOT = Path("third_party/Contextpollute")
MODEL = Path("models/Qwen3-8B")
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"contextpollute_dual_gate_v3"))
from run_contextpollute_gated_eval import load_official_metrics, parse_action_compat, select_polluted_units


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s]


def splits():
    val, test = (rows(ROOT/"data"/fname) for fname in ("val.jsonl", "test_ood_600.jsonl"))
    def seeds(data):
        return {r["provenance"]["seed_id"] for r in data}
    if len(val)!=1121 or len(test)!=600 or len({s["id"] for s in test})!=600 or len(seeds(test))!=328 or seeds(val)&seeds(test):
        raise ValueError("Wrong split or seed overlap")
    print("PASS non-overlap: validation 1121, test 600, test clusters 328")
    return test


def validate(folder, bundle_path, n, limit):
    data = splits()[:limit or None]
    bundle=torch.load(bundle_path, map_location="cpu", weights_only=True)
    verify_bundle(bundle, MODEL, json.loads((MODEL/"config.json").read_text())["hidden_size"])
    if not n:
        print("PASS Qwen3-8B v3 bundle",bundle["decision_layer"],bundle["receipt_layer"])
        return
    sha=hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    ref={r["sample_id"]:r["arms"] for r in rows(Path("results/contextpollute_v11_clean_causal_qwen8b/ood600.jsonl"))}
    metrics=load_official_metrics(ROOT)
    recs=[]
    first=None
    for i in range(n):
        shard=rows(folder/f"shards/ood600.shard{i}.jsonl")
        expected=[(s["id"],v,s["provenance"]["seed_id"]) for s in data[i::n] for v in ("polluted","clean")]
        if [(r["sample_id"],r["view"],r["seed_id"]) for r in shard]!=expected:
            raise ValueError(f"ID, view or seed mismatch shard {i}")
        for r in shard:
            cfg=r["config"]
            params=[cfg[k] for k in ("model","cpu_pilot","bundle_sha256","call_threshold","tau","margin",
                                      "max_masked_units","delta_pos","gamma_suppress","d5_start_layer_frac","max_new_tokens","max_prefix_tokens")]
            if params!=[str(MODEL),False,sha,.5,.55,.08,2,-4096,.85,.15,192,36]:
                raise ValueError("Wrong experiment configuration")
            if first is None:
                first=cfg
            if first!=cfg or set(r["arms"])!=set(ARMS):
                raise ValueError("Mixed configurations or arms")
            if not 0<=r["p_call"]<=1 or any(not 0<=p<=1 or not 0<=s[0]<s[1]<r["prompt_tokens"] for s,p,_ in r["scores"]):
                raise ValueError("Malformed locator output")
            sel=select_polluted_units([(s,p) for s,p,_ in r["scores"]],threshold=.55, margin_over_median=.08,max_masked_units=2)
            if r["p_call"]<.5:
                sel=[]
            if [[s,p] for s,p in sel]!=r["selected"]:
                raise ValueError("Gate does not match v3 selection")
        recs.extend(shard)
    order={s["id"]:i for i,s in enumerate(data)}
    recs.sort(key=lambda r:(order[r["sample_id"]], r["view"]=="clean"))
    mismatch=[]
    keys=("behavior_correct","decision_correct","arg_exact_match","tool_name_correct")
    for r in recs:
        sid=r["sample_id"]
        raw=r["arms"]["vanilla"]["output"]
        for a,ev in r["arms"].items():
            if ev["triggered"] != int(bool(r["selected"]) and a!="vanilla") or (not r["selected"] and ev["output"]!=raw):
                raise ValueError("Intervention on unselected units")
            score=evaluate_prediction(metrics,data[order[sid]],ev["output"],parse_action_compat)
            if any(score[k]!=ev[k] for k in keys):
                raise ValueError("Inconsistent official evaluation")
        other=ref[sid]["original_vanilla" if r["view"]=="clean" else "polluted_vanilla"]["eval"]
        if any(bool(other[k])!=r["arms"]["vanilla"][k] for k in keys):
            mismatch.append([sid,r["view"]])
    (folder/"baseline_diff.json").write_text(json.dumps(mismatch))
    print("v11 vanilla differences:",len(mismatch),"/",len(recs))
    if len(mismatch) > len(recs)*.02:
        raise ValueError("Vanilla drift > 2%, inspect raw records")
    summary=summarize_v19(recs,ARMS,"v19 WED / Qwen3-8B")
    audit=[]
    for v in ("polluted","clean"):
        sub=[r for r in recs if r["view"]==v]
        seeds=[r["seed_id"] for r in sub]
        d5ref="original_d3_d5_neg4096" if v=="clean" else "d3_d5_neg4096"
        hits={a:[int(r["arms"][a]["behavior_correct"]) for r in sub] for a in ARMS}
        hits["v11_d3_d5"]=[int(ref[r["sample_id"]][d5ref]["eval"]["behavior_correct"]) for r in sub]
        for a,h in hits.items():
            contrasts={}
            for baseline,b in hits.items():
                if baseline==a or baseline not in ("vanilla","wed_gate_soft_v","wed_gate_d5_neg4096","v11_d3_d5"):
                    continue
                ci=paired_bootstrap(b,h,seeds)
                contrasts[baseline]=dict(delta_ci_pp=[round(100*x,5) for x in ci],
                                          win=sum(x<y for x,y in zip(b,h)),loss=sum(x>y for x,y in zip(b,h)))
            trigger=sum(r["arms"][a]["triggered"] for r in sub) if a in ARMS else None
            audit.append(dict(view=v,arm=a,n=len(sub),correct=sum(h),triggers=trigger,contrasts=contrasts))
    (folder/"paired.json").write_text(json.dumps(audit,indent=2))
    (folder/"ood600.summary.txt").write_text(summary+"\n")
    tmp=folder/"merged.tmp"
    tmp.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in recs))
    tmp.replace(folder/"ood600.jsonl")


if __name__=="__main__":
    if len(sys.argv)==1:
        splits()
    else:
        validate(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
