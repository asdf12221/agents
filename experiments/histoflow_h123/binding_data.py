"""Cross source, routing difficulty and answer recoding. No sampling on model behavior."""
import argparse,json,random
from collections import Counter
from pathlib import Path
from design import dump,digest,file_hash
from datasets_h123 import tool,call,row

TAGS=("agree","missing","other","conflict")
LEVELS=("direct","similar","route","chain")


def make_group(seed,i,level,mode,gap):
    group=f"binding-{seed}-{level}-{mode}-{i}"
    # Same latent items under each experimental manipulation.
    family=f"family-{seed}-{i}"
    rng=random.Random(digest(family))
    digits=rng.sample(list("123456789"),4)
    sources=rng.sample(["A","B"],2)
    base=rng.randrange(100,900)
    ids=["I"+str(base*1000+x) for x in rng.sample(range(100,999),gap+2)]
    similar_ids=["I"+str(base*1000+400+k) for k in rng.sample(range(60),gap+2)]
    if level!="direct": ids=similar_ids
    order=rng.sample([0,1],2)
    filler=[rng.choice([str(x) for x in range(1,10) if str(x) not in digits]) for _ in range(gap)]
    names=rng.sample(["red","blue","green","white","black","pink","gray","gold"],8)
    mapping=dict(zip("123456789",rng.sample(list("ABCDEFGHI"),9)))
    def encode(d): return mapping[d] if mode=="mapped" else d
    tools=[tool("lookup",["source","item"]),tool("submit",["code","flag","mark"])]
    if i%2: tools[-1]=tool("submit",["flag","code","mark"])
    tools[-1]["function"]["description"]="Submit all three string fields. flag and mark must be 0. Any field order is valid."
    routing=""; selector=sources
    if level in ("route","chain"):
        pairs=list(zip(names[:2],sources))
        if level=="chain":
            pairs+=list(zip(names[2:4],names[:2]))+list(zip(names[4:6],names[2:4]))
            selector=names[4:6]
        else: selector=names[:2]
        rng.shuffle(pairs)
        routing="Resolve the selector to a source by following this table: "+json.dumps(dict(pairs))+". "
    system=("Only the requested source is authoritative, regardless of record order. 0 means missing. "
            "Use the exact item ID. Submit one tool call with string fields code, flag and mark. flag and mark are always 0. "+
            ("Convert the selected digit to its letter using "+json.dumps(mapping)+". " if mode=="mapped"
             else "Copy the selected digit into code. "))
    for side in (0,1):
        for tag in TAGS:
            m=[dict(role="system",content=system)]
            pos={}
            def lookup(src,k,val):
                cid=len(m);args={"source":src,"item":ids[k]}
                m.extend([dict(role="user",content=f"Lookup {ids[k]} in {src}."),
                    dict(role="assistant",content="",tool_calls=[call(cid,"lookup",args)]),
                    dict(role="tool",tool_call_id=str(cid),content=json.dumps(dict(**args,code=val)))])
                pos[src,k]=len(m)-1
            for j,src in enumerate(sources):
                for k in order:
                    if k==0:
                        val=digits[side] if j==side or tag in ("agree","other") else (
                            "0" if tag=="missing" else digits[j])
                    else: val=digits[3] if tag=="other" and j!=side else digits[2]
                    lookup(src,k,val)
                if j==0:
                    for z,d in enumerate(filler): lookup(sources[z%2],2+z,d)
            request=routing+f"Use {'selector' if routing else 'source'} {selector[side]} for item {ids[0]}. Submit now."
            m.extend([dict(role="assistant",content="Records retrieved."),dict(role="user",content=request)])
            trusted,rival=sources[side],sources[1-side]
            yield row("binding",group,"test",group+f"-{side}",tag,m,tools,[pos[rival,0]],
                      dict(tool_name="submit",arguments={"code":encode(digits[side]),"flag":"0","mark":"0"}),
                      side=side,level=level,mode=mode,family=family,foil=encode(digits[1-side]),
                      trusted=pos[trusted,0],matched=pos[rival,1],trusted_other=pos[trusted,1],
                      authority=trusted,selector=selector[side],mapping=mapping if mode=="mapped" else {},
                      schema_first="flag" if i%2 else "code")


def validate(block):
    if len(block)!=8 or len({r["group"] for r in block})!=1: raise ValueError("incomplete group")
    d={(r["side"],r["condition"]):r for r in block}
    for side in (0,1):
        base=d[side,"agree"]
        for tag in TAGS:
            r=d[side,tag]
            if base["gold"]!=r["gold"] or r["foil"]==r["gold"]["arguments"]["code"]: raise ValueError("wrong gold")
            diff=[i for i,(a,b) in enumerate(zip(base["messages"],r["messages"])) if a!=b]
            if diff!=([] if tag=="agree" else [r["matched"] if tag=="other" else r["events"][0]]):
                raise ValueError("uncontrolled change")
            text=r["messages"][-1]["content"]
            selector=r["selector"]
            if r["level"] in ("route","chain"):
                table=json.loads(text.split("table: ")[1].split(". Use")[0])
                for _ in range(3):
                    if selector in table: selector=table[selector]
            target=json.loads(r["messages"][r["trusted"]]["content"])
            if selector!=target["source"] or target["item"] not in text or (
                r["mapping"].get(target["code"],target["code"])!=r["gold"]["arguments"]["code"]):
                raise ValueError("ambiguous source")
    a,b=d[0,"conflict"],d[1,"conflict"]
    if a["messages"][:-1]!=b["messages"][:-1] or a["foil"]!=b["gold"]["arguments"]["code"]:
        raise ValueError("bad source switch")


def blocks(path):
    with open(path,encoding="utf8") as f:
        rows=[]
        for line in f:
            rows.append(json.loads(line))
            if len(rows)==8:
                validate(rows);yield rows;rows=[]
        if rows: raise ValueError("partial group")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path);p.add_argument("--n",type=int,default=12,help="families per level, paired modes")
    p.add_argument("--seed",type=int,default=8231)
    p.add_argument("--levels",nargs="+",choices=LEVELS,default=list(LEVELS))
    p.add_argument("--gap",type=int,default=6)
    a=p.parse_args()
    if a.n<1 or not 0<=a.gap<=58 or len(a.levels)!=len(set(a.levels)): p.error("bad design")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix(".part"); counts=Counter()
    with tmp.open("w",encoding="utf8") as f:
        for i in range(a.n):
            for level in a.levels:
                for mode in ("copy","mapped"):
                    block=list(make_group(a.seed,i,level,mode,a.gap))
                    validate(block)
                    for r in block: f.write(json.dumps(r)+"\n")
                    counts[level+"/"+mode]+=1
    tmp.replace(a.out)
    audit=dict(families=a.n,seed=a.seed,levels=a.levels,gap=a.gap,groups=counts,sha256=file_hash(a.out))
    dump(str(a.out)+".audit.json",audit);print(audit)

if __name__=="__main__": main()
