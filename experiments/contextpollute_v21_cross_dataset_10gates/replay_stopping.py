"""Replay frozen historical single-view contrasts. Never modifies the experiment queue."""
from pathlib import Path
import json,random,hashlib
from collections import Counter
from stopping import CUTOFF,N,STAGES,RULE,tail_upper

def replay(path,version,tag,reps):
    rr=[json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s.strip()]
    keys=[r["sample_id"] for r in rr]
    if version=="v10":
        # Older files concatenate four 150-row blocks with local IDs.
        # Contrast within a single record; never join these IDs across files.
        if [int(k) for k in keys]!=list(range(150))*4:
            raise ValueError("Unexpected historical block format")
        keys=[(i//150,k) for i,k in enumerate(keys)]
    if len(rr)!=N or len(set(keys))!=N:
        raise ValueError("Incomplete history")
    arms=rr[0]["arms"]
    rng=random.Random(20261212)
    indices=list(range(N))
    orders=[rng.sample(indices,STAGES[-2]) for _ in range(reps)]
    for arm in arms:
        if arm in ("original_vanilla","polluted_vanilla"):
            continue
        clean=arm.startswith("original_")
        base="original_vanilla" if clean else "polluted_vanilla"
        def success(r,k):
            return int(r["arms"][k]["eval"]["behavior_correct"])
        diff=[success(r,arm)-success(r,base) for r in rr]
        sizes=Counter()
        for order in orders:
            w=l=prev=0
            for n in STAGES[:-1]:
                batch=[diff[i] for i in order[prev:n]]
                w+=batch.count(1)
                l+=batch.count(-1)
                prev=n
                if tail_upper(n,w,l,int(not clean))<CUTOFF:
                    sizes[n]+=1
                    break
            else:
                sizes[N]+=1
        yield dict(version=version,model=tag,arm=arm,view="clean" if clean else "polluted",
                   full_delta_pp=round(sum(diff)/6,4),full_pass=sum(diff)>=int(not clean),
                   stop_pct=round(100*(1-sizes[N]/reps),2),sample_counts={n:sizes[n] for n in STAGES},
                   mean_n=sum(n*v for n,v in sizes.items())/reps)

def main(root,reps=1000):
    records=[]
    files={}
    sources=[(root/f"contextpollute_v10_aligned_{tag}/ood600_v10_aligned.jsonl","v10",tag)
             for tag in ("qwen4b","hermes3_8b","qwen8b","llama31_8b")]
    sources.append((root/"contextpollute_v11_clean_causal_qwen8b/ood600.jsonl","v11","qwen8b"))
    for p,version,tag in sources:
        files[p.relative_to(root).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
        records+=list(replay(p,version,tag,reps))
    return dict(rule=RULE,sources=files,replays=reps,permutation_seed=20261212,
          contrasts=len(records),pass_contrasts=sum(r["full_pass"] for r in records),
          false_stops=sum(reps-r["sample_counts"][N] for r in records if r["full_pass"]),
          note="Each contrast represents one view only. v10 uses block and local ID, always paired within record. No estimate of GPU time.",records=records)

if __name__=="__main__":
    print(json.dumps(main(Path("results")),indent=2))
