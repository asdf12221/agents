"""Read-only progress. Report skipped and computed scores separately."""
from joint_config import ROOT,MODELS,CATS,json,STAGES,N
from mt_protocol import records
import fcntl

def main():
    p=ROOT/"queue.lock"
    if p.exists():
        with p.open() as f:
            try:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                print("dispatcher stopped")
            except BlockingIOError:
                print("dispatcher active")
    plan=ROOT/"selection.json"
    print(ROOT)
    for tag in MODELS:
        ds=ROOT/tag/"ood"
        active=30
        total=saved=seen=pairs=0
        for end in STAGES:
            wave=ds/f"stage{end}"
            files=[wave/f"shards/ood600.shard{i}.jsonl" for i in range(4)]
            sizes=[sum(1 for l in f.open() if l.endswith("\n")) if f.exists() else 0 for f in files]
            total+=active*sum(sizes)
            seen+=sum(sizes)
            pairs+=sum(k//2 for k in sizes)
            print(tag,"through",end,"shards",sizes,"arms incl baseline",active)
            if end==N: break
            f=wave/"decision.json"
            if not f.exists(): break
            d=json.loads(f.read_text())
            for a in d["stopped"]:
                x=d["decisions"][a]
                print("  STOP",a,end,"+".join(x["reason"]),
                      {k:round(r["delta_pp"],2) for k,r in x["views"].items()})
            active=len(d["keep"])
            saved+=len(d["stopped"])*2*(N-end)
        print(tag,"OOD",seen,"/1200 views",pairs,"pairs","scores",total,"skipped",saved,
              "max left",36000-total-saved,"verified",(ds/"verified.json").exists())
        if not plan.exists():
            print("BFCL selection pending")
            continue
        for arm in json.loads(plan.read_text())[tag]["arms"]:
            dest=ROOT/tag/"bfcl"/arm
            print(tag,arm,[len(records(dest,c)) for c in CATS],"/400","graded",(dest/"verified.json").exists())
    print("complete",(ROOT/"verified.json").exists())
if __name__=="__main__":
    main()
