"""Read-only progress. Counts committed views and unique official BFCL dialogs."""
from suite_config import ROOT,MODELS,MT_ARMS
from mt_status import locked
from mt_protocol import CATS,records
from gpu_slots import available
import json

def main():
    print("v20", "active" if locked(ROOT/"queue.lock") else "inactive",
          "verified",(ROOT/"verified.json").exists(),"GPU free MiB",available())
    for tag in MODELS:
        root=ROOT/tag
        seen=set()
        bad=0
        count=[0]*4
        for i in range(4):
            path=root/"ood/shards"/f"ood600.shard{i}.jsonl"
            if not path.exists():
                continue
            with path.open() as f:
                for line in f:
                    try:
                        r=json.loads(line)
                        k=(r["id"],r["view"])
                        if k in seen or len(r["arms"])!=20 or r["config"]["smoke"] or k[1] not in ("polluted","clean"):
                            raise ValueError("Unexpected record")
                        seen.add(k)
                        count[i]+=1
                    except (KeyError,ValueError):
                        bad+=1
        n=sum(v=="clean" and (sid,"polluted") in seen for sid,v in seen)
        print(tag,"OOD",len(seen),"/1200",count,"paired",n,"invalid",bad,"verified",(root/"ood/verified.json").exists())
        for a in MT_ARMS:
            dest=root/"bfcl"/a
            print(tag,a,[len(records(dest,c)) for c in CATS],"verified",(dest/"verified.json").exists())
    if (ROOT/"queue.log").is_file():
        print("\n".join((ROOT/"queue.log").read_text().splitlines()[-4:]))

if __name__=="__main__":
    main()
