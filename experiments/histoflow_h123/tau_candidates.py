"""Inventory tau2 historical observations for task-specific replay review."""
import argparse,json
from datasets_h123 import canonical,load


def candidates(result):
    for sim in result["simulations"]:
        m=sim.get("messages") or []
        for stop,msg in enumerate(m):
            if msg.get("role")!="assistant" or len(msg.get("tool_calls") or [])!=1: continue
            prefix=canonical(m[:stop])
            if not prefix or prefix[-1]["role"]!="user": continue
            for i,t in enumerate(prefix):
                if i<1 or t["role"]!="tool" or len(prefix[i-1].get("tool_calls") or [])!=1: continue
                yield dict(run=sim["id"],task_id=sim["task_id"],stop=stop,receipt=i,
                    original=t["content"],request=prefix[-1]["content"],variants={},
                    gold=None,reviewed=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("results"); p.add_argument("out")
    a=p.parse_args()
    with open(a.out,"x",encoding="utf8") as f:
        for r in candidates(load(a.results)): f.write(json.dumps(r,ensure_ascii=False)+"\n")
