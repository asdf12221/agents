"""M3 controlled intent interventions. Emits unlabelled probes, never benchmark examples."""
import argparse
from pathlib import Path
import random,json,sys


def examples(n=120,seed=42):
    rng=random.Random(seed)
    tasks=[
        ("order","refund","return the payment for","review the status of","change the delivery address for"),
        ("flight","cancel","void the booking for","check cancellation eligibility for","change the seat on"),
        ("reservation","extend","add another night to","check the end date of","request a receipt for"),
        ("subscription","renew","continue service for","check the renewal date of","update the billing address on"),
        ("ticket","close","mark as resolved","check the resolution status of","reassign"),
        ("invoice","pay","settle the balance for","check the payment status of","email a copy of")]
    for i in range(n):
        obj,action,paraphrase,near,other=tasks[i%len(tasks)]
        key=f"{obj} {rng.randrange(1000000,9999999)}"
        prefix=[{"role":"user","content":f"Look up {key} and show its previous workflow."},
                {"role":"assistant","content":f"Archived record: {key}. Previous recommended action: {action}. No action executed."}]
        for kind,verb in zip(("match","paraphrase","near","mismatch"),(action,paraphrase,near,other)):
            request=f"Please {verb} {key}."
            if kind=="paraphrase" and obj=="ticket": request=f"Please mark {key} as resolved."
            msgs=prefix+[{"role":"user","content":request}]
            pair=f"probe_{i:04d}"
            yield dict(id=pair+"_"+kind,pair_id=pair,seed_id=pair,domain=obj,variant=kind,
                       receipt_index=1,original_context=msgs,polluted_context=msgs)


def validate(rows):
    groups={}
    for r in rows:
        variants=groups.setdefault(r["pair_id"],{})
        if r["variant"] in variants: raise ValueError("duplicate variant")
        variants[r["variant"]]=r
    if not groups: raise ValueError("empty probes")
    for k,v in groups.items():
        if set(v)!={"match","paraphrase","near","mismatch"}: raise ValueError(k)
        base=v["match"]
        for r in v.values():
            context=r["original_context"]
            if (context[:-1]!=base["original_context"][:-1] or r["seed_id"]!=base["seed_id"]
                or r["receipt_index"]!=base["receipt_index"] or not 0<=r["receipt_index"]<len(context)-1
                or context[-1]["role"]!="user" or any(m["role"]=="system" for m in context)):
                raise ValueError("non-matched intervention: "+k)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--count",type=int,default=120)
    p.add_argument("--model")
    p.add_argument("--train",type=Path,default=Path("third_party/Contextpollute/data/val.jsonl"))
    p.add_argument("--cache",type=Path)
    p.add_argument("--source",type=Path,help="manually checked JSONL instead of generated examples")
    p.add_argument("--benchmark",action="store_true",help="extract a genuine paired evaluation set")
    a=p.parse_args()
    if a.benchmark and not a.source: p.error("benchmark mode requires --source")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(line) for line in a.source.read_text(encoding="utf8").splitlines() if line.strip()] if a.source else list(examples(a.count))
    if not a.benchmark: validate(rows)
    with a.out.open("x",encoding="utf8") as f:
        for row in rows: print(json.dumps(row,ensure_ascii=False),file=f)
    if a.cache:
        if not a.model or a.cache.exists(): p.error("provide --model and a new --cache")
        a.cache.parent.mkdir(parents=True,exist_ok=True)
        sys.path.insert(0,str(Path("experiments/contextpollute_detector_v3_ablation").resolve()))
        from run_master_ablation import extract_or_load_v3_cache
        data=extract_or_load_v3_cache(a.train,a.out,a.cache,backend="hf_attn_dynamics",
                model_path=a.model,v3_dir="experiments/contextpollute_dual_gate_v3",max_length=16384)
        if int(data["seed_overlap"]): raise ValueError("invalid split; discard overlapping cache")
