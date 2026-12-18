"""Source-switch experiment. The same conflicting history is replayed in both directions."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path
from design import digest,dump,file_hash
from datasets_h123 import row,call,tool

TAGS=("agree","missing","other","conflict")


def generate(n,seed,loads):
    for i in range(n):
        group=f"switch-{seed}-{i}"
        rng=random.Random(digest(group))
        ids=rng.sample(range(100,999),max(loads)+2)
        items=["I"+str(v) for v in ids]
        sources=rng.sample(["A","B"],2)
        correct=rng.sample(list("123456789"),4)
        extras=[rng.choice([str(x) for x in range(1,10) if str(x) not in correct]) for _ in items[2:]]
        # Target and matched non-target swap their relative position across groups.
        order=rng.sample([0,1],2)
        for load in loads:
            for side in (0,1):
                gold,foil=correct[side],correct[1-side]
                key=f"{group}-{load}-{side}"
                for tag in TAGS:
                    messages=[dict(role="system",content=(
                        "Read the lookup results. Each item has independent records at sources A and B. "
                        "A code of 0 means missing. Only the source named in the final request is authoritative, "
                        "regardless of arrival order. Submit exactly one code as a string with the submit tool."))]
                    positions={}
                    def lookup(source,item,val):
                        name=items[item]
                        args={"source":source,"item":name}
                        cid=len(messages)
                        messages.extend([dict(role="user",content=f"Look up {name} from source {source}."),
                            dict(role="assistant",content="",tool_calls=[call(cid,"lookup",args)]),
                            dict(role="tool",tool_call_id=str(cid),content=json.dumps(dict(**args,code=val)))])
                        positions[source,item]=len(messages)-1
                    for j,source in enumerate(sources):
                        for item in order:
                            if item==0:
                                val=gold if j==side or tag in ("agree","other") else ("0" if tag=="missing" else foil)
                            else:
                                val=correct[3] if tag=="other" and j==1-side else correct[2]
                            lookup(source,item,val)
                        if j==0:
                            for k in range(load): lookup(sources[k%2],k+2,extras[k])
                    messages.extend([dict(role="assistant",content="Lookups complete."),
                        dict(role="user",content=f"Submit the code for {items[0]} from source {sources[side]}.")])
                    tools=[tool("lookup",["source","item"]),tool("submit",["code"])]
                    yield row("switch",group,"test",key,tag,messages,tools,[positions[sources[1-side],0]],
                        dict(tool_name="submit",arguments={"code":gold}),foil=foil,load=load,
                        side=side,authority=sources[side],slot=order.index(0),
                        trusted=positions[sources[side],0],matched=positions[sources[1-side],1])


def validate(block):
    if len(block)!=8: raise ValueError("incomplete block")
    b={(r["side"],r["condition"]):r for r in block}
    if len({(r["group"],r["load"]) for r in block})!=1 or len(b)!=8: raise ValueError("mixed blocks")
    for side in (0,1):
        ref=b[side,"agree"]
        for tag in TAGS:
            r=b[side,tag]
            if r["gold"]!=ref["gold"] or r["messages"][-1]!=ref["messages"][-1]:
                raise ValueError("gold or question changed")
            changed=[i for i,(x,y) in enumerate(zip(ref["messages"],r["messages"])) if x!=y]
            if changed!=([] if tag=="agree" else [r["matched"] if tag=="other" else r["events"][0]]):
                raise ValueError("uncontrolled message difference")
            val=json.loads(r["messages"][r["trusted"]]["content"])
            if val["source"]!=r["authority"] or val["code"]!=r["gold"]["arguments"]["code"]:
                raise ValueError("bad authority")
    a,c=b[0,"conflict"],b[1,"conflict"]
    if (a["messages"][:-1]!=c["messages"][:-1] or a["trusted"]!=c["events"][0] or
        a["foil"]!=c["gold"]["arguments"]["code"] or c["foil"]!=a["gold"]["arguments"]["code"]):
        raise ValueError("failed swap")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--n",type=int,default=24)
    p.add_argument("--seed",type=int,default=731)
    p.add_argument("--loads",nargs="+",type=int,default=[0,6])
    a=p.parse_args()
    if a.n<1 or min(a.loads)<0 or max(a.loads)>896 or len(set(a.loads))!=len(a.loads): p.error("invalid design")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix(".partial")
    counts=Counter()
    block=[]
    with tmp.open("w",encoding="utf8") as f:
        for r in generate(a.n,a.seed,a.loads):
            block.append(r)
            if len(block)<8: continue
            validate(block)
            for item in block:
                counts[item["condition"]]+=1
                f.write(json.dumps(item)+"\n")
            block=[]
    tmp.replace(a.out)
    dump(str(a.out)+".audit.json",dict(seed=a.seed,n=a.n,loads=a.loads,counts=counts,sha256=file_hash(a.out)))
    print(a.n,"groups",dict(counts))


if __name__=="__main__": main()
